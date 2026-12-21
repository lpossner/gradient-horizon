import argparse
import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tokenizer import WordTokenizer
from torch import Tensor

SCRIPT_DIR = Path(__file__).resolve().parent
# The corpus is shared by every post and lives beside the post folders, not
# inside one, so it is the one path that climbs out of SCRIPT_DIR. Output is
# per-post and stays where the script is.
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR.parent / "input"))
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
DATA_DIR = INPUT_DIR / "TinyStories"  # vocab.json, meta.json, train.bin, val.bin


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
    # The training loop lands here in the next step.
