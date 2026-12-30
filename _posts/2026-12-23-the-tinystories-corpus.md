---
title: "The TinyStories corpus"
date: 2026-12-23
categories: []
tags: []
description: "The synthetic corpus Femtochat trains on and the tokenizer that operates at the word level."
---

## Introduction
This post is about the TinyStories corpus that I use for my first implementation of **Femtochat** and how it is tokenized.

## The TinyStories corpus
TinyStories is a synthetic corpus of short stories, generated with GPT-3.5 and GPT-4 by Eldan and Li in [their 2023 paper][tinystories-paper]. It is suited for small models that can be trained on one GPU and are able to generate coherent answers in English. This is what makes the corpus a useful testbed for **Femtochat**. I use the [Hugging Face release][hf-dataset], `roneneldan/TinyStories`, and take at most 200,000 stories from each of its train and validation splits.

## The word-level tokenizer
The [tokenizer][tokenizer-source] is word-level. It lowercases the text and splits it into words and single punctuation marks. For this it uses regular expressions:

```python
_PUNCT_PATTERN = re.compile(r"[^\w\s]+")
_SPLIT_PATTERN = re.compile(r"\w+|[^\w\s]")


def split_tokens(text: str) -> list[str]:
    return _SPLIT_PATTERN.findall(text.lower())
```

`_SPLIT_PATTERN` matches a run of word characters or a single punctuation mark and `_PUNCT_PATTERN` matches a token that is nothing but punctuation. The first builds the vocabulary and encodes text, the second is what the decoder uses to decide which tokens hug the one before them. The vocabulary is built from the train split alone and holds the most frequent tokens, with `<unk>` appended last.

The training of the tokenizer is implemented in a `build` method that counts the matches of `_SPLIT_PATTERN`, ranks them by descending count and assigns natural numbers as token ids:

```python
@classmethod
def build(cls, texts: Iterable[str], vocab_size: int = 512) -> Self:
    counts = Counter(token for text in texts for token in split_tokens(text))
    # Descending count, ties alphabetically, so the vocabulary is
    # deterministic. UNK_TOKEN is appended last, so unk_id == vocab_size - 1.
    ranked = sorted(counts, key=lambda token: (-counts[token], token))
    return cls(ranked[: vocab_size - 1] + [UNK_TOKEN])
```

The five most frequent tokens are `.`, `the`, `and`, `,`, and `to`.

## The tokenized corpus
Preparing the corpus writes the tokens as `uint16` into binary files. At 200,000 stories, the corpus is 42,810,972 train tokens and 4,534,219 validation tokens.

[tinystories-paper]: https://arxiv.org/abs/2305.07759
[hf-dataset]: https://huggingface.co/datasets/roneneldan/TinyStories
[tokenizer-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-23-the-tinystories-corpus/tokenizer.py
