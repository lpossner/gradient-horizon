---
title: "The TinyStories corpus"
date: 2026-12-23
categories: []
tags: []
description: "The synthetic corpus Femtochat trains on and the word-level tokenizer that operates on it."
---

## Introduction
This post is about the TinyStories dataset that we use for our first implementation of **Femtochat** and how it is tokenized.

## The TinyStories corpus
TinyStories is a synthetic dataset of short stories, generated with GPT-3.5 and GPT-4 by Eldan and Li in [their 2023 paper][tinystories-paper]. It is suited for small models that can be trained on one GPU and are able to generate coherent text in English. This is what makes the corpus a useful testbed for **Femtochat**. I use the [HuggingFace release][hf-dataset], `roneneldan/TinyStories`, and take at most 200,000 stories from each of its train and validation splits.

## The word-level tokenizer
The [tokenizer][tokenizer-source] is word-level. It lowercases the text and splits it into words and single punctuation marks. The vocabulary is built from the train split alone and holds the 999 most frequent tokens, with `<unk>` appended last. The five most frequent tokens are `.`, `the`, `and`, `,` and `to`.

## The tokenized dataset
Preparing the corpus writes the tokens as `uint16` into binary files. At 200,000 stories the corpus is 42,810,972 train tokens and 4,534,219 validation tokens.

[tinystories-paper]: https://arxiv.org/abs/2305.07759
[hf-dataset]: https://huggingface.co/datasets/roneneldan/TinyStories
[tokenizer-source]: https://github.com/lpossner/gradient-horizon/blob/main/femtochat/2026-12-23-tinystories/tokenizer.py
