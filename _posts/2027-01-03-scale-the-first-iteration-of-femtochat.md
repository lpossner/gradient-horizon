---
title: "Scale the first iteration of Femtochat"
date: 2027-01-03
categories: []
tags: []
description: "Deriving Femtochat's next size, token count and vocabulary from the Chinchilla scaling laws and the vocabulary scaling law, against a fixed compute budget."
math: true
---

## Introduction
Femtochat's decoder is implemented and it trains. What it has never had is a size.

The implementation runs at 12,528 parameters on TinyStories, small enough that a full run finishes in nine minutes. That was the point of it. It proved the code learns and gave every later change something to measure against, and it was never meant to be the model the introduction post promised, one that follows simple instructions and answers coherently. It plateaus after about a thousand steps because it has nowhere left to go, not because anything is broken.

This post gives it a size. I fix a wall-clock budget for a run on this laptop and derive from two papers how many parameters the model should have, how many tokens it should see, and how large its vocabulary should be. Then I spend the budget and compare what happens against what the papers predicted.

The papers are [Chinchilla][chinchilla-paper] for the trade-off between parameters and training tokens, and [Scaling Laws with Vocabulary][vocab-law-paper] for the vocabulary size. Neither is applied as written. Chinchilla's fit spans 70 million to about 16 billion parameters and this model will land near three million, so the derivation extrapolates more than an order of magnitude below the smallest model the fit ever saw. The vocabulary law's fit is narrower still. The post has to keep saying so, and it does.

## A time budget is not a compute budget
Both papers express their results in FLOPs. What I have is an hour.

The obvious move is to convert one into the other once: measure the machine's throughput, multiply by the budget, and solve. That move is wrong here, and the reason earns its own section because everything after it depends on the number it produces.

The cost of one training step is about $6ND$, where $N$ is the parameter count and $D$ the number of tokens in the batch. That part is conventional and both papers use it. What is not conventional is assuming the machine turns those FLOPs into wall clock at a rate that does not depend on $N$. It does depend on $N$, and not only on $N$.

That sounds like a detail. It is the difference between a derivation and a guess, so before deriving anything I measure it.

[chinchilla-paper]: https://arxiv.org/abs/2203.15556
[vocab-law-paper]: https://arxiv.org/abs/2407.13623
