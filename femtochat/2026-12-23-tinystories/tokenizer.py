"""The word-level tokenizer: words and single punctuation marks, the rest <unk>."""

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Self

UNK_TOKEN = "<unk>"

# A token made up entirely of punctuation, e.g. "," or "!".
_PUNCT_PATTERN = re.compile(r"[^\w\s]+")
# One token per match: a run of word characters, or a single punctuation mark.
_SPLIT_PATTERN = re.compile(r"\w+|[^\w\s]")


def split_tokens(text: str) -> list[str]:
    return _SPLIT_PATTERN.findall(text.lower())


class WordTokenizer:
    vocab: list[str]
    vocab_size: int
    unk_id: int
    token_to_id: dict[str, int]

    def __init__(self, vocab: list[str]) -> None:
        self.vocab = list(vocab)
        self.vocab_size = len(self.vocab)
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        self.unk_id = self.token_to_id[UNK_TOKEN]

    @classmethod
    def build(cls, texts: Iterable[str], vocab_size: int = 512) -> Self:
        counts = Counter(token for text in texts for token in split_tokens(text))
        # Descending count, ties alphabetically, so the vocabulary is
        # deterministic. UNK_TOKEN is appended last, so unk_id == vocab_size - 1.
        ranked = sorted(counts, key=lambda token: (-counts[token], token))
        return cls(ranked[: vocab_size - 1] + [UNK_TOKEN])

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls(json.loads(Path(path).read_text())["vocab"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.vocab}))

    def encode(self, text: str) -> list[int]:
        return [
            self.token_to_id.get(token, self.unk_id) for token in split_tokens(text)
        ]

    def decode(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        for token_id in ids:
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(
                    f"Token id {token_id} outside range({self.vocab_size})"
                )
            token = self.vocab[token_id]
            # Punctuation hugs the token before it, and the first token never
            # gets a leading space.
            if parts and not _PUNCT_PATTERN.fullmatch(token):
                parts.append(" ")
            parts.append(token)
        return "".join(parts)


if __name__ == "__main__":
    corpus = [
        (
            "Once upon a time there was a little girl named Lily who lived with "
            "her mother in a small wooden house near the edge of a dark forest."
        ),
        (
            "Every morning she walked down the winding path to the wide river, "
            "carrying a basket of warm bread, and her brown dog Max ran happily "
            "beside her."
        ),
        (
            "One afternoon a great storm arrived, the wind howled through the "
            "tall trees, cold rain hammered the roof, and the whole sky turned a "
            "deep angry grey."
        ),
    ]
    tokenizer = WordTokenizer.build(corpus, vocab_size=64)
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    sentence = "the little girl saw a zeppelin"
    ids = tokenizer.encode(sentence)
    print(f"Encoded: {ids}")
    print(f"Decoded: {tokenizer.decode(ids)}")
