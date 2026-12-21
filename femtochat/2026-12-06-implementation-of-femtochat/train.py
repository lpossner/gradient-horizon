import argparse
import json
import math
import os
import random
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from model import GPT, GPTConfig
from tokenizer import WordTokenizer
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

SCRIPT_DIR = Path(__file__).resolve().parent
# The corpus is shared by every post and lives beside the post folders, not
# inside one, so it is the one path that climbs out of SCRIPT_DIR. Output is
# per-post and stays where the script is.
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR.parent / "input"))
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
DATA_DIR = INPUT_DIR / "TinyStories"  # vocab.json, meta.json, train.bin, val.bin

# This script only ever runs locally, on the M1 (mps) -- or on CPU elsewhere.
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Linear warmup for this many steps, then cosine decay to min_lr at --steps.
WARMUP_STEPS = 100

# TensorBoard every LOG_EVERY steps, a printed line every PRINT_EVERY. The
# print is the sparser of the two because it is meant to be read, not plotted.
LOG_EVERY = 25
PRINT_EVERY = 250


def _load_split(split: str, max_stories: int | None):
    # Not streaming: the parquet shards are downloaded once into the HuggingFace
    # cache, and every later read is local. Streaming would issue one HTTP
    # request per story, which is far too slow for a 200k-story run.
    dataset = load_dataset("roneneldan/TinyStories", split=split)
    if max_stories is not None:
        dataset = dataset.select(range(min(max_stories, len(dataset))))
    return dataset


def _encode(tokenizer: WordTokenizer, texts: Iterable[str]) -> np.ndarray:
    chunks = [np.array(tokenizer.encode(text), dtype=np.uint16) for text in texts]
    return np.concatenate(chunks)


def prepare(max_stories: int | None = None, rebuild: bool = False) -> WordTokenizer:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = DATA_DIR / "meta.json"
    vocab_path = DATA_DIR / "vocab.json"
    train_path = DATA_DIR / "train.bin"
    val_path = DATA_DIR / "val.bin"

    # The bins are only valid for the vocabulary they were built with, so a
    # different --max-stories means a different vocabulary and a stale cache.
    if not rebuild and all(
        path.exists() for path in (meta_path, vocab_path, train_path, val_path)
    ):
        meta = json.loads(meta_path.read_text())
        if meta["max_stories"] == max_stories:
            print(f"Using cached bins in {DATA_DIR} (max_stories={max_stories})")
            return WordTokenizer.load(vocab_path)

    print(f"Rebuilding bins in {DATA_DIR} (max_stories={max_stories})")
    train_dataset = _load_split("train", max_stories)
    val_dataset = _load_split("validation", max_stories)

    # The vocabulary is built from the train split alone, so no validation text
    # can leak into it.
    tokenizer = WordTokenizer.build(
        (row["text"] for row in train_dataset), vocab_size=512
    )
    tokenizer.save(vocab_path)

    train_tokens = _encode(tokenizer, (row["text"] for row in train_dataset))
    val_tokens = _encode(tokenizer, (row["text"] for row in val_dataset))
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    meta_path.write_text(
        json.dumps({"max_stories": max_stories, "vocab_size": tokenizer.vocab_size})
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


def build_model(vocab_size: int) -> GPT:
    config = GPTConfig(
        vocab_size=vocab_size,
        ctx_len=128,
        emb_dim=8,
        n_heads=2,
        n_layers=4,
        drop_rate=0.1,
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
    # Eval mode turns dropout off and no_grad skips the graph, so the number
    # depends on the weights and the batch alone.
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    model.train()
    return loss.item()


def generate(
    model: GPT,
    tokenizer: WordTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
) -> str:
    # The model cannot forward a zero-length sequence, so an empty prompt is an
    # error rather than a silently empty result.
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("Prompt must encode to at least one token.")

    # Naive and O(T^2) per token: every step re-forwards the whole prefix. A KV
    # cache is deferred to a later stage, and at ctx 128 this is imperceptible.
    ctx_len = model.config.ctx_len
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # pos_emb is a fixed-size nn.Embedding(ctx_len, emb_dim), so a
            # sequence longer than ctx_len has no position to sit in.
            if len(ids) > ctx_len:
                break
            x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
            logits = model(x)[0, -1] / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                cutoff = torch.topk(logits, k).values[-1]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            ids.append(torch.multinomial(probs, num_samples=1).item())

    return tokenizer.decode(ids)


def train(args: argparse.Namespace) -> None:
    # Seeded before the model is built, so the init and every batch drawn below
    # are reproducible.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # prepare() has already written the vocabulary beside the bins, so this
    # reads the cache rather than rebuilding anything.
    tokenizer = WordTokenizer.load(DATA_DIR / "vocab.json")
    model = build_model(tokenizer.vocab_size)
    ctx_len = model.config.ctx_len
    min_lr = args.lr / 10

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    # One directory per run, so a directory means exactly one run and
    # make_figures.py can point at a specific one. Writing every invocation
    # into a shared tensorboard/ would merge the runs into a single stream
    # whose steps repeat and jump backwards.
    run_dir = OUTPUT_DIR / "tensorboard" / f"run-{time.strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(run_dir)
    print(f"TensorBoard run: {run_dir}")

    # Drawn once and reused, so val/loss is comparable from step to step.
    val_x, val_y = get_batch("val", args.batch_size, ctx_len)
    val_x, val_y = val_x.to(DEVICE), val_y.to(DEVICE)

    print(f"Training on {DEVICE} for {args.steps} steps.")
    for step in range(args.steps):
        lr = get_lr(step, args.steps, args.lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch("train", args.batch_size, ctx_len)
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
            val_loss = evaluate_loss(model, val_x, val_y)
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/grad_norm", grad_norm.item(), step)
            writer.add_scalar("val/loss", val_loss, step)
            if step % PRINT_EVERY == 0:
                print(
                    f"step {step:5d} | train loss {loss.item():.4f} "
                    f"| val loss {val_loss:.4f}"
                )

        # Dropout off for the sample, then straight back to training: the next
        # iteration assumes the model is in train mode.
        if step % args.sample_every == 0:
            model.eval()
            sample = generate(model, tokenizer, "Once upon a time", max_new_tokens=100)
            model.train()
            print(f"--- sample ---\n{sample}\n")

    # Throwaway: nothing resumes from this, it is here so the run leaves a
    # model behind.
    ckpt_path = OUTPUT_DIR / "ckpt.pt"
    torch.save(model.state_dict(), ckpt_path)

    final_val_loss = evaluate_loss(model, val_x, val_y)
    print(
        f"step {args.steps - 1:5d} | train loss {loss.item():.4f} "
        f"| val loss {final_val_loss:.4f}"
    )
    print(f"Saved checkpoint to {ckpt_path}")
    writer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a toy GPT on TinyStories.")
    parser.add_argument(
        "--max-stories",
        type=int,
        default=None,
        help="cap each split at this many stories (default: the full split)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="rebuild the tokenized bins even if the cache matches",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="build the bins and stop, without training",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--sample-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare(max_stories=args.max_stories, rebuild=args.rebuild)
    if args.prepare_only:
        raise SystemExit(0)
    train(args)
