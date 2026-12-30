"""Train one run of the vocabulary/capacity ablation, corpus prep to checkpoint."""

import argparse
import json
import math
import os
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

# model.py lives with the implementation post, which documents the architecture
# these configs instantiate. Scripts here are run by path, so the sibling folder
# has to go on sys.path before the import.
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parent.parent
        / "2026-12-27-implementation-of-femtochat"
    ),
)
from model import GPT, GPTConfig
from sample import sample_now

# tokenizer.py lives with the TinyStories post, which documents the corpus
# format these bins are written in. Scripts here are run by path, so the
# sibling folder has to go on sys.path before the import.
sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "2026-12-23-the-tinystories-corpus")
)
from tokenizer import WordTokenizer


class RunConfig(NamedTuple):
    vocab_size: int
    emb_dim: int
    n_heads: int
    n_layers: int
    steps: int


# The four runs of the ablation, then the two scaling runs. Everything else
# about a run is a constant below. "baseline" is the run REPORT.md records, the
# reference the other three are measured against.
CONFIGS: dict[str, RunConfig] = {
    "baseline": RunConfig(
        vocab_size=1_000, emb_dim=8, n_heads=2, n_layers=4, steps=10_000
    ),
    "vocab": RunConfig(
        vocab_size=4_000, emb_dim=8, n_heads=2, n_layers=4, steps=10_000
    ),
    "params": RunConfig(
        vocab_size=1_000, emb_dim=128, n_heads=8, n_layers=6, steps=10_000
    ),
    "both": RunConfig(
        vocab_size=4_000, emb_dim=128, n_heads=8, n_layers=6, steps=10_000
    ),
    # Derived in 2027-01-03-scaling-and-training-the-first-iteration-of-femtochat: an hour of
    # this machine buys 2,923,135 parameters and 58,462,709 tokens. The two runs
    # hold everything but the vocabulary fixed, so they differ in one thing.
    #
    # They read different input directories. V=4000 needs
    # FEMTOCHAT_INPUT_DIR=.../femtochat/input/v4000, or prepare() rebuilds the
    # V=1000 bins in place and the four runs above stop being reproducible.
    "scaling-v1000": RunConfig(
        vocab_size=1_000, emb_dim=192, n_heads=4, n_layers=6, steps=7_137
    ),
    "scaling-v4000": RunConfig(
        vocab_size=4_000, emb_dim=192, n_heads=4, n_layers=6, steps=7_137
    ),
    # The next size up, derived the same way over a larger corpus: 25% of the
    # TinyStories train split, one epoch. Needs BOTH overrides, because a new
    # MAX_STORIES rebuilds DATA_DIR:
    #   FEMTOCHAT_INPUT_DIR=$PWD/femtochat/input/v1000-530k \
    #   FEMTOCHAT_MAX_STORIES=530000 train.py --config scaling-530k
    "scaling-530k": RunConfig(
        vocab_size=1_000, emb_dim=256, n_heads=4, n_layers=7, steps=13_849
    ),
    # head_dim 64 and one depth further. The 3-hour budget asked for 6,172,719
    # parameters at head_dim 70, outside the 24-64 range the throughput sweep
    # timed, so this uses the nearest shape inside it: 6,607,360 parameters,
    # 132,147,200 tokens at 20 per parameter, 16,131 steps, 3.32 h predicted.
    # The slice is 29% of the train split, so one pass nearly covers the tokens.
    # Needs BOTH overrides, for the same reason as scaling-530k:
    #   FEMTOCHAT_INPUT_DIR=$PWD/femtochat/input/v1000-620k \
    #   FEMTOCHAT_MAX_STORIES=620000 train.py --config scaling-620k
    "scaling-620k": RunConfig(
        vocab_size=1_000, emb_dim=256, n_heads=4, n_layers=8, steps=16_131
    ),
}

# Overridable so a later post can train on a larger slice without touching the
# corpus the runs above are measured against. It is part of the cache key in
# meta.json, so a different value rebuilds DATA_DIR in place.
MAX_STORIES = int(os.environ.get("FEMTOCHAT_MAX_STORIES", "200000"))

BATCH_SIZE = 64
LR = 3e-3
SAMPLE_EVERY = 2_000
SEED = 123

CTX_LEN = 128
DROP_RATE = 0.1
PROMPT = "Once upon a time"

SCRIPT_DIR = Path(__file__).resolve().parent
# The corpus is shared by every post and lives beside the post folders, not
# inside one; output is per-post and stays where the script is.
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR.parent / "input"))
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
DATA_DIR = INPUT_DIR / "tinystories-dataset"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

WARMUP_STEPS = 100

LOG_EVERY = 25
PRINT_EVERY = 250


def _load_split(split: str) -> Iterable[dict[str, str]]:
    # Not streaming: the parquet shards download once into the HuggingFace
    # cache, where streaming would issue one HTTP request per story.
    dataset = load_dataset("roneneldan/TinyStories", split=split)
    rows = dataset.select(range(min(MAX_STORIES, len(dataset))))
    # datasets ships no py.typed and leaves __iter__ unannotated, so a row is
    # inferred from the __getitem__ overloads, which union into dict | list.
    # Every row really is a dict, and the cast is erased at runtime.
    return cast(Iterable[dict[str, str]], rows)


def _encode(tokenizer: WordTokenizer, texts: Iterable[str]) -> np.ndarray:
    chunks = [np.array(tokenizer.encode(text), dtype=np.uint16) for text in texts]
    return np.concatenate(chunks)


def prepare(preset: RunConfig) -> WordTokenizer:
    vocab_size = preset.vocab_size
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    vocab_path = DATA_DIR / "vocab.json"
    train_path = DATA_DIR / "train.bin"
    val_path = DATA_DIR / "val.bin"
    meta_path = DATA_DIR / "meta.json"

    # The bins are only valid for the vocabulary they were built with, so
    # meta.json records what that was and any disagreement rebuilds them.
    cached = (vocab_path, train_path, val_path, meta_path)
    if all(path.exists() for path in cached):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            # Written last and not atomically, so a crash mid-write can leave it
            # unreadable. That is "no usable cache", not a hard stop.
            meta = None
        if meta is None:
            print(f"Rebuilding bins in {DATA_DIR}: meta.json is unreadable")
        elif (
            meta.get("vocab_size") == vocab_size
            and meta.get("max_stories") == MAX_STORIES
        ):
            print(f"Using cached bins in {DATA_DIR}")
            return WordTokenizer.load(vocab_path)
        else:
            print(
                f"Rebuilding bins in {DATA_DIR}: cached {meta.get('max_stories')} stories "
                f"at vocab_size {meta.get('vocab_size')}, "
                f"wanted {MAX_STORIES} at {vocab_size}"
            )
    else:
        print(f"Rebuilding bins in {DATA_DIR}")

    train_rows = _load_split("train")
    val_rows = _load_split("validation")

    # Built from the train split alone, so no validation text can leak in.
    tokenizer = WordTokenizer.build(
        (row["text"] for row in train_rows), vocab_size=vocab_size
    )
    tokenizer.save(vocab_path)

    train_tokens = _encode(tokenizer, (row["text"] for row in train_rows))
    val_tokens = _encode(tokenizer, (row["text"] for row in val_rows))
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)
    # Last, because the cache test is a presence check over all four files: a
    # crash before the bins land must not leave meta.json claiming them.
    meta_path.write_text(
        json.dumps({"max_stories": MAX_STORIES, "vocab_size": vocab_size})
    )

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Train tokens: {len(train_tokens)}")
    print(f"Val tokens: {len(val_tokens)}")
    return tokenizer


def load_tokens(split: str) -> np.memmap:
    return np.memmap(DATA_DIR / f"{split}.bin", dtype=np.uint16, mode="r")


def get_batch(split: str, batch_size: int, ctx_len: int) -> tuple[Tensor, Tensor]:
    tokens = load_tokens(split)
    # The -1 keeps the last window's target inside the array.
    starts = np.random.randint(0, len(tokens) - ctx_len - 1, size=batch_size)
    x = np.stack([tokens[start : start + ctx_len] for start in starts])
    y = np.stack([tokens[start + 1 : start + ctx_len + 1] for start in starts])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))


def build_model(preset: RunConfig) -> GPT:
    config = GPTConfig(
        vocab_size=preset.vocab_size,
        ctx_len=CTX_LEN,
        emb_dim=preset.emb_dim,
        n_heads=preset.n_heads,
        n_layers=preset.n_layers,
        drop_rate=DROP_RATE,
    )
    return GPT(config).to(DEVICE)


def get_lr(step: int, total: int, base_lr: float, min_lr: float) -> float:
    # Linear warmup, then cosine decay. Warmup is here because starting at the
    # full rate spikes the loss early on.
    if step < WARMUP_STEPS:
        return base_lr * (step + 1) / WARMUP_STEPS
    decay_ratio = (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS)
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (base_lr - min_lr)


def evaluate_loss(model: GPT, x: Tensor, y: Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    model.train()
    return loss.item()


def print_loss_line(step: int, train_loss: float, val_loss: float) -> None:
    print(f"step {step:5d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")


def log_step(
    step: int,
    model: GPT,
    writer: SummaryWriter,
    train_loss: float,
    grad_norm: float,
    val_x: Tensor,
    val_y: Tensor,
) -> None:
    val_loss = evaluate_loss(model, val_x, val_y)
    writer.add_scalar("train/loss", train_loss, step)
    writer.add_scalar("train/grad_norm", grad_norm, step)
    writer.add_scalar("val/loss", val_loss, step)
    if step % PRINT_EVERY == 0:
        print_loss_line(step, train_loss, val_loss)


def train(preset: RunConfig, label: str) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # prepare() has already written the vocabulary beside the bins.
    tokenizer = WordTokenizer.load(DATA_DIR / "vocab.json")
    model = build_model(preset)
    ctx_len = model.config.ctx_len
    min_lr = LR / 10

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1
    )
    writer = SummaryWriter(OUTPUT_DIR / "tensorboard" / label)

    # Drawn once and reused, so val/loss is comparable from step to step.
    val_x, val_y = get_batch("val", BATCH_SIZE, ctx_len)
    val_x, val_y = val_x.to(DEVICE), val_y.to(DEVICE)

    print(
        f"Training {label} on {DEVICE} for {preset.steps} steps"
        f" -> {OUTPUT_DIR / 'tensorboard' / label}"
    )
    # Only read if the loop body never runs. Bound as a tensor rather than a
    # float so the loop can rebind it without an .item(), which would
    # synchronise MPS on every step instead of only the logged ones.
    loss = torch.tensor(float("nan"))
    for step in range(preset.steps):
        lr = get_lr(step, preset.steps, LR, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch("train", BATCH_SIZE, ctx_len)
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        # Returns the norm it measured, which is the pre-clip one -- the number
        # worth watching for spikes.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % LOG_EVERY == 0:
            log_step(
                step=step,
                model=model,
                writer=writer,
                train_loss=loss.item(),
                grad_norm=grad_norm.item(),
                val_x=val_x,
                val_y=val_y,
            )

        if step % SAMPLE_EVERY == 0:
            print(f"--- sample ---\n{sample_now(model, tokenizer, PROMPT)}\n")

    # Throwaway: nothing resumes from this, it is here so the run leaves a
    # model behind.
    ckpt_path = OUTPUT_DIR / f"{label}.pt"
    torch.save(model.state_dict(), ckpt_path)

    final_val_loss = evaluate_loss(model, val_x, val_y)
    print_loss_line(preset.steps - 1, loss.item(), final_val_loss)
    print(f"Saved checkpoint to {ckpt_path}")
    writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one run of the ablation.")
    parser.add_argument(
        "--config",
        choices=list(CONFIGS),
        default="baseline",
        help="which ablation run to train; writes to output/tensorboard/<config>/",
    )
    args = parser.parse_args()

    preset = CONFIGS[args.config]
    prepare(preset)
    train(preset, args.config)


if __name__ == "__main__":
    main()
