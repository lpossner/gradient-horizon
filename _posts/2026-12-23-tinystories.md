---
title: "The TinyStories corpus"
date: 2026-12-23
categories: []
tags: []
description: "The synthetic corpus Femtochat trains on, and the word-level tokenizer that turns it into bins."
---

## Introduction
Every number in this series is measured on the same corpus. This post is about where it comes from and what it looks like once it has been tokenized.

## The corpus
TinyStories is a synthetic dataset of short stories that only use words a typical three- or four-year-old understands, generated with GPT-3.5 and GPT-4 by Eldan and Li in [their 2023 paper][tinystories-paper]. The restriction is the point. A model small enough to train on one GPU can still learn fluent, grammatical English from stories written this way, which is what makes the corpus a useful testbed for **Femtochat**.

I use the [HuggingFace release][hf-dataset], `roneneldan/TinyStories`, and take at most 200,000 stories from each of its train and validation splits. The raw parquet files stay in the HuggingFace cache. Only the tokenized bins are written into `femtochat/input/`.

## The tokenizer
The [tokenizer][tokenizer-source] is word-level. It lowercases the text and splits it into words and single punctuation marks, so a full stop is a token of its own and `Once upon a time` becomes four tokens.

The vocabulary is built from the train split alone, so the validation split never informs it. It holds the 999 most frequent tokens, with ties broken alphabetically, and `<unk>` is appended last. The five most frequent tokens are `.`, `the`, `and`, `,` and `to`.

## The bins
Preparing the corpus writes four files into `femtochat/input/TinyStories/`. `vocab.json` holds the vocabulary, `train.bin` and `val.bin` hold the token ids as `uint16`, and `meta.json` records the story cap and the vocabulary size. The cache is keyed on both of those, so asking for a different vocabulary rebuilds the bins rather than reusing them.

At 200,000 stories the corpus is 42,810,972 train tokens and 4,534,219 validation tokens.

The vocabulary size changes which words become `<unk>`, not how many tokens there are. The same 42,810,972 tokens come out at a vocabulary of 1,000 and at one of 4,000. A cross entropy in nats per token is therefore not comparable between the two, because the tokens are not the same units.

## Closing
That is the whole corpus. Everything after this post is a model trying to predict the next one of those 42,810,972 tokens.

[tinystories-paper]: https://arxiv.org/abs/2305.07759
[hf-dataset]: https://huggingface.co/datasets/roneneldan/TinyStories
[tokenizer-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-23-tinystories/tokenizer.py
