import argparse
import json
import math
import os
import random
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from model import GPT, GPTConfig
from sample import sample_now
from tokenizer import WordTokenizer
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

# --- the configs -----------------------------------------------------------
# The four runs of the vocabulary/capacity ablation. Order is
# (vocab_size, emb_dim, n_heads, n_layers); everything else about a run is a
# constant below. "baseline" is the run REPORT.md records, kept as the
# reference point the other three are measured against.
CONFIGS: dict[str, tuple[int, int, int, int]] = {
    "baseline": (1_000, 8, 2, 4),
    "vocab": (4_000, 8, 2, 4),
    "params": (1_000, 128, 8, 6),
    "both": (4_000, 128, 8, 6),
}

# --- the corpus ------------------------------------------------------------
# The bins are not keyed on their own contents: meta.json records the vocabulary
# size and story count they were built with, and prepare() rebuilds them
# automatically whenever either value disagrees.
MAX_STORIES = 200_000

# --- the run ---------------------------------------------------------------
STEPS = 10_000
BATCH_SIZE = 64
LR = 3e-3
SAMPLE_EVERY = 2_000
SEED = 123

# --- the model -------------------------------------------------------------
CTX_LEN = 128
DROP_RATE = 0.1
PROMPT = "Once upon a time"

SCRIPT_DIR = Path(__file__).resolve().parent
# The corpus is shared by every post and lives beside the post folders, not
# inside one, so it is the one path that climbs out of SCRIPT_DIR. Output is
# per-post and stays where the script is.
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR.parent / "input"))
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
DATA_DIR = INPUT_DIR / "TinyStories"

# This script only ever runs locally, on the M1 (mps) -- or on CPU elsewhere.
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Linear warmup for this many steps, then cosine decay to min_lr at STEPS.
WARMUP_STEPS = 100

# TensorBoard every LOG_EVERY steps, a printed line every PRINT_EVERY. The
# print is the sparser of the two because it is meant to be read, not plotted.
LOG_EVERY = 25
PRINT_EVERY = 250


def _load_split(split: str):
    # Not streaming: the parquet shards are downloaded once into the HuggingFace
    # cache, and every later read is local. Streaming would issue one HTTP
    # request per story, which is far too slow for a 200k-story run.
    dataset = load_dataset("roneneldan/TinyStories", split=split)
    return dataset.select(range(min(MAX_STORIES, len(dataset))))


def _encode(tokenizer: WordTokenizer, texts: Iterable[str]) -> np.ndarray:
    chunks = [np.array(tokenizer.encode(text), dtype=np.uint16) for text in texts]
    return np.concatenate(chunks)


def prepare(preset: tuple[int, int, int, int]) -> WordTokenizer:
    vocab_size = preset[0]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    vocab_path = DATA_DIR / "vocab.json"
    train_path = DATA_DIR / "train.bin"
    val_path = DATA_DIR / "val.bin"
    meta_path = DATA_DIR / "meta.json"

    # The bins are only valid for the vocabulary they were built with, so
    # meta.json records what they were built at and anything else rebuilds them.
    cached = (vocab_path, train_path, val_path, meta_path)
    if all(path.exists() for path in cached):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            # meta.json is written last and not atomically, so a crash mid-write
            # can leave it truncated or unreadable. That is "no usable cache",
            # not a hard stop: falling through to the rebuild below keeps the
            # guard's own bookkeeping from becoming the abort it exists to
            # prevent.
            meta = None
        if meta is None:
            print(f"Rebuilding bins in {DATA_DIR}: meta.json is unreadable")
        elif meta.get("vocab_size") == vocab_size and meta.get("max_stories") == MAX_STORIES:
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

    train_dataset = _load_split("train")
    val_dataset = _load_split("validation")

    # The vocabulary is built from the train split alone, so no validation text
    # can leak into it.
    tokenizer = WordTokenizer.build(
        (row["text"] for row in train_dataset), vocab_size=vocab_size
    )
    tokenizer.save(vocab_path)

    train_tokens = _encode(tokenizer, (row["text"] for row in train_dataset))
    val_tokens = _encode(tokenizer, (row["text"] for row in val_dataset))
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)
    # Last, because the cache test is a presence check over all four files:
    # written earlier, a crash before the bins landed would leave meta.json
    # claiming bins still built with the old vocabulary.
    meta_path.write_text(
        json.dumps({"max_stories": MAX_STORIES, "vocab_size": vocab_size})
    )

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Train tokens: {len(train_tokens)}")
    print(f"Val tokens: {len(val_tokens)}")
    return tokenizer


def load_tokens(split: str) -> np.ndarray:
    return np.memmap(DATA_DIR / f"{split}.bin", dtype=np.uint16, mode="r")


def get_batch(split: str, batch_size: int, ctx_len: int) -> tuple[Tensor, Tensor]:
    tokens = load_tokens(split)
    # The -1 keeps the last window's target inside the array.
    starts = np.random.randint(0, len(tokens) - ctx_len - 1, size=batch_size)
    x = np.stack([tokens[start : start + ctx_len] for start in starts])
    y = np.stack([tokens[start + 1 : start + ctx_len + 1] for start in starts])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))


def build_model(preset: tuple[int, int, int, int]) -> GPT:
    vocab_size, emb_dim, n_heads, n_layers = preset
    config = GPTConfig(
        vocab_size=vocab_size,
        ctx_len=CTX_LEN,
        emb_dim=emb_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        drop_rate=DROP_RATE,
    )
    return GPT(config).to(DEVICE)


def get_lr(step: int, total: int, base_lr: float, min_lr: float) -> float:
    # Linear warmup, then cosine decay. Warmup is here because the ablation
    # post found that starting at the full rate spikes the loss early on.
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one run of the ablation.")
    parser.add_argument(
        "--config",
        choices=list(CONFIGS),
        default="baseline",
        help="which ablation run to train; writes to output/tensorboard/<config>/",
    )
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def train(preset: tuple[int, int, int, int], label: str) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # prepare() has already written the vocabulary beside the bins, so this
    # reads the cache rather than rebuilding anything.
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
        f"Training {label} on {DEVICE} for {STEPS} steps"
        f" -> {OUTPUT_DIR / 'tensorboard' / label}"
    )
    for step in range(STEPS):
        lr = get_lr(step, STEPS, LR, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch("train", BATCH_SIZE, ctx_len)
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        # clip_grad_norm_ returns the norm it measured, which is the pre-clip
        # one -- that is the number worth watching for spikes.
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
    print_loss_line(STEPS - 1, loss.item(), final_val_loss)
    print(f"Saved checkpoint to {ckpt_path}")
    writer.close()


if __name__ == "__main__":
    args = parse_args()
    preset = CONFIGS[args.config]
    prepare(preset)
    train(preset, args.config)
