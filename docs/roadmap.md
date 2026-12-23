# Technical AI roadmap: getting ahead of SOTA (late 2026)

Date: 2026-12-23
Status: active. Supersedes the 2026-11-15 femtochat roadmap, which is folded in
below as the concrete work inside each phase.

## What this document is

The curriculum is the roadmap. **femtochat is the one project that carries it** —
the same model, the same eval set, from Phase 1 through Phase 4, so every new
layer has to prove a measurable improvement over the previous one.

The previous roadmap's stages survive as the work items inside the phases; its
hardware constraints, decided calls and open questions are preserved, rewritten
where the curriculum contradicts them (see Scope).

**How to read a paper.** Not cover to cover. Read the core equation, the
architecture diagram, and the ablation table.

**Three execution rules.**

- **One project carries the roadmap.** femtochat, and one eval set.
- **Papers on demand.** Do not open a phase by reading ten papers. Hit the
  bottleneck in code first, then read the specific paper that solves it.
- **Publish each milestone.** A short technical post or README per phase, backed
  by actual numbers, loss curves and benchmark tables. The author writes these;
  femtochat supplies the numbers and the figures.

## The project that carries it

femtochat is a from-scratch, educational reimplementation of nanochat. Today it
pretrains and nothing else: one `train.py`, a GPT on a FineWeb-edu sample, and
validation loss as the only quality signal. It is carried through tokenizer,
pretraining, SFT, chat inference, evaluation and RL, so it becomes a small chat
model that can be talked to and measured.

**Canonical model: 84.2M parameters.** 768 dim, 12 heads, 10 layers, 1024
context, 16k vocab, tied embeddings, head_dim 64. GPT-2 small minus the vocab and
two layers, at 126 tokens/param against the 10.6B corpus. ~3.9 GiB of 16 GiB per
T4. See Constraints for the divergent copies this resolves.

**Why it is the right vehicle.** Each pipeline stage is a separate, individually
explainable piece, and the ablation capability already exists — one flag per
ablation, one entry in `sweep.py`, one matched control, behind `REPORT.md`. That
is precisely the instrumentation the phases ask for ("compare two learning-rate
schedules", "compare two tokenizer vocabulary sizes", "before/after VRAM"), so
the curriculum's ablations run on rails that are already built.

## Timeline

13 weeks from 2026-12-23. Phase 0 is time-boxed with a hard stop.

| Phase | Weeks | Dates | femtochat work | Exit artifact |
|---|---|---|---|---|
| 0 Pretraining lab | Days 1–7 | Dec 23–30 | Stages 0–2; `REPORT.md` re-runs at 84M | One logged run, clean curves, a note on what broke |
| 1 Agentic workflows | 2–3 | Dec 31 – Jan 13 | The deferred tool-use runtime; Stage 1's reserved tokens | Repo automating a real workflow, every tool call and token cost logged |
| 2 Evals & reliability | 4–5 | Jan 14–27 | Stage 5, plus a judge harness over the Phase 1 agent | Eval script + tracing view that catches regressions |
| 3 Adaptation & post-training | 6–9 | Jan 28 – Feb 24 | Stages 3 and 6 | Finetuned checkpoint + benchmark table (accuracy, latency, cost) |
| 4 Inference & kernels | 10–13 | Feb 25 – Mar 24 | Stage 4, serving, Stage 8 | Benchmark notebook: before/after VRAM and tokens/sec |

**Runs in parallel, not in the table:** the full pretrain (Stage 7) is a ~42 h
background obligation that spans roughly two weeks of Kaggle quota. It starts as
soon as Phase 2 proves the pipeline end to end, and is expected to land during
Phase 3 or 4. This is the old roadmap's hybrid sequencing, kept intact: spend the
quota once, at the end, on a pipeline already proven against a short run.

## Phase 0 — The Pretraining Lab (Days 1–7, hard stop)

*Objective: strip away the black box of autoregressive training and optimization
stability before touching higher-leverage layers.*

**Mechanics to inspect**

- **Tokenization:** BPE vocabulary sizing, bits-per-byte compression, and how
  poor token boundaries wreck arithmetic and code.
- **Architecture internals:** pre-norm with RMSNorm, RoPE, SwiGLU vs. GeLU MLPs,
  GQA for reducing KV memory later, and attention sinks — why the first token
  accumulates disproportionate attention mass.
- **Optimization & stability:** warmup + cosine decay, weight-decay exclusion on
  norms and biases, gradient clipping, mixed precision (`bf16`/`fp16` dynamic
  scaling), and hybrid optimizers (Muon vs. AdamW).
- **Data curation:** why filtering and deduplicating web text beats scaling raw
  token count.

**Ablations to run**

1. Two learning-rate schedules or warmup lengths, to observe stability and loss
   spikes.
2. Two tokenizer vocabulary sizes, on compression ratio and validation loss.
3. Raw token boundaries and validation-loss plateaus.

**Exit artifact.** One logged run (wandb) with clean train/val curves and a short
note on what broke and why. Hard stop after 7 days.

**femtochat.** Stage 0 (capture the live Kaggle notebook and the tokenizer
notebook into git; merge the three training-script copies into one) and Stage 1
(finalize the tokenizer) are the prerequisites that make the logged run real.
Stage 2 is the logged run: ~500M tokens, ~2 h on 2×T4, a weak but genuine base
model at the real architecture. The ablations run through `sweep.py`; ablation 2
is already rehearsed at toy scale by the vocabulary/capacity ablation in
`docs/plans/2026-12-22-vocab-and-capacity-ablation.md`.

**Papers**

- **Chinchilla** (*Training Compute-Optimal Large Language Models*, Hoffmann et
  al., 2022) — the compute-optimal trade-off between parameter count $N$ and
  token count $D$.
- **RoFormer** (*Enhanced Transformer with Rotary Position Embedding*, Su et al.,
  2021) — the relative position encoding math.
- **Attention Sinks / StreamingLLM** (*Efficient Streaming Language Models with
  Attention Sinks*, Xiao et al., 2023) — a key failure mode in autoregressive
  decoding.
- **2026 check:** *A Unified View of Attention and Residual Sinks* (COLM 2026
  Spotlight).

## Phase 1 — Agentic Workflows & Context Engineering (Weeks 2–3)

*Objective: build deterministic, debuggable software loops around stochastic
models without heavy orchestration wrappers.*

**Mechanics to inspect**

- **Context management:** rolling windows, structured scratchpads, tool-result
  truncation, hierarchical memory admission — deciding what gets written to
  persistent state vs. dropped.
- **Structured execution:** constrained decoding / JSON schema enforcement, strict
  tool-calling contracts, idempotent tool design, retry/backoff on malformed
  output.
- **Multi-step loop control:** explicit stop conditions, step budgets, state
  machines, and separating **planning** from **execution** and **verification**.

**What to build.** A bare-metal tool-calling agent loop in pure Python, no heavy
orchestration frameworks, executing a bounded multi-step workflow end to end with
error handling and retry logic.

**Exit artifact.** One working repository that automates a real workflow and logs
every intermediate tool call and token cost.

**femtochat.** This is femtochat's tool-use runtime, pulled forward from "named
but not designed" to a Phase 1 deliverable. The decoder half is deliberately
*not* a modelling problem: at inference an executor evaluates the expression and
forces the result back in as tokens, so the model never computes anything. Stage
1 already ships the `<|python_start|>`/`<|python_end|>` and
`<|output_start|>`/`<|output_end|>` token pairs *reserved and untrained* for
exactly this, so no checkpoint surgery is needed on a model that costs a week of
quota. The executor, the sandbox and the loop are the deliverable; the model
learns the *format* later, in Phase 3's SFT.

**Papers**

- **ReAct** (*Synergizing Reasoning and Acting in Language Models*, Yao et al.,
  2022) — the foundational thought-action-observation loop.
- **Toolformer** (*Language Models Can Teach Themselves to Use Tools*, Schick et
  al., 2023) — when and how models decide to invoke an external tool.
- **Reflexion** (*Language Agents with Verbal Reinforcement Learning*, Shinn et
  al., 2023) — self-critique stored in episodic memory instead of weight updates.

## Phase 2 — Evals & Production Reliability (Weeks 4–5)

*Objective: turn prompt and system engineering into an empirical feedback loop
where every change yields a measurable delta.*

**Mechanics to inspect**

- **Evaluation design:** separating verifiable/deterministic checks (unit tests,
  AST diffs, regex/exact match) from rubric-based LLM-as-a-Judge grading.
- **Judge calibration:** mitigating position, verbosity and self-preference bias;
  computing agreement (Cohen's $\kappa$ or F1) between the judge and a small
  human-labeled golden set.
- **Failure taxonomy & tracing:** tagging failures by stage — retrieval miss, bad
  tool call, schema violation, hallucination, reasoning error — rather than
  staring at one aggregate accuracy number.

**What to build.** A repeatable, CI-style eval harness over the Phase 1 agent (or
a RAG pipeline) with 30–50 realistic test cases. Every prompt, model or retrieval
change outputs exact pass/fail deltas before it merges.

**Exit artifact.** An automated eval script + tracing view that catches
regressions and quantifies cost-per-task.

**femtochat.** Stage 5 is the model-quality half: bits-per-byte on the base
checkpoint, ARC-Easy and MMLU on the SFT checkpoint, scored by chat-style letter
argmax rather than few-shot ICL, with the 4-way baseline printed next to every
accuracy. Two Stage 5 facts carry over because the harness cannot be built
without them: `token_bytes` must be *generated* (a per-token byte length tensor,
0 for specials, from raw token bytes — not a decode round-trip), and GSM8K and
HumanEval are not meaningful at 84M and are not in the suite. The Phase 2
addition is the judge/tracing layer over the agent, which Stage 5 does not
otherwise have.

**Papers**

- **Judging LLM-as-a-Judge** (Zheng et al., 2023) — the bias taxonomy (position,
  verbosity, self-enhancement) and pairwise vs. single-answer grading.
- **G-Eval** (*NLG Evaluation using GPT-4 with Better Human Alignment*, Liu et
  al., 2023) — chain-of-thought rubric scoring.
- **2026 check:** *Autorubric: A Unifying Framework for Rubric-Based LLM
  Evaluation on Non-Verifiable Tasks* (COLM 2026).

## Phase 3 — Model Adaptation & Post-Training (Weeks 6–9)

*Objective: master the exact mechanisms that produce modern reasoning models, and
beat large APIs on narrow tasks at lower unit cost.*

**Mechanics to inspect**

- **SFT & parameter efficiency:** why high-signal curated data — and targeted
  repetition on long-CoT traces — beats sheer volume; the low-rank matrix math in
  LoRA/QLoRA (rank $r$, scaling $\alpha$, which target modules to adapt).
- **Preference alignment vs. RLVR:**
  - **PPO/RLHF:** four models in memory (policy, reference, reward, value), the
    clipped objective, and the KL penalty $\beta$ against reward over-optimization.
  - **DPO:** eliminates the reward model and the RL loop by reparameterizing the
    closed-form RLHF optimum into a direct supervised loss on preference pairs.
    The hazard is offline distribution shift.
  - **GRPO:** drops the value model by sampling $G$ outputs per prompt and
    normalizing advantages as $(r_i - \text{mean})/\text{std}$. Paired with
    **verifiable rewards (RLVR)** — unit tests, exact math answers — this is what
    drives modern reasoning training without learned reward hacking.

**What to build.** Take a small open-weight base or instruct model, adapt it to
one narrow task from the Phase 2 eval suite, and run a head-to-head benchmark
against a large proprietary API.

**Exit artifact.** A finetuned checkpoint and a benchmark table comparing
accuracy, latency and serving cost.

**femtochat.** Stage 3 (SFT) and Stage 6 (RL) are this phase. The mask
convention is nanochat's: `1` for assistant tokens, `0` for user turns, system
text, specials and tool output, masked positions becoming `-1` in the targets.
Data is SmolTalk + MMLU + GSM8K, with GSM8K kept for tool-call *format* —
`<|python_start|>expr<|python_end|><|output_start|>result<|output_end|>` — which
is what gives Phase 1's runtime a model that can drive it.

Stage 6's reward choice is already RLVR: 84M cannot touch GSM8K, so a zero reward
on every rollout collapses the advantage to zero and nothing trains. The reward
is **exact match on a multiple-choice letter** — gradeable from text with no
calculator, reusing the Stage 5 harness, landing around 30–40% after SFT.
Measured accuracy must land in the 20–70% band before RL; outside it, the
advantage collapses again and a templated task with a tunable difficulty knob
gives direct control over the pass rate. Report the pre-RL baseline on the same
task and sample count so a regression is visible.

**Open call here.** Whether the Phase 3 "small open-weight model" is femtochat's
own checkpoint or an external one. femtochat is the natural candidate once
Stage 8 has run; an external instruct model is the cheaper route to the
API head-to-head.

**Papers**

- **InstructGPT** (*Training language models to follow instructions with human
  feedback*, Ouyang et al., 2022) — the classic SFT → RM → PPO pipeline.
- **LoRA** (*Low-Rank Adaptation of Large Language Models*, Hu et al., 2021) and
  **QLoRA** (Dettmers et al., 2023).
- **DPO** (*Direct Preference Optimization*, Rafailov et al., 2023) — the
  one-page derivation canceling the partition function $Z(x)$.
- **DeepSeekMath** (Shao et al., 2024) — introduces GRPO.
- **DeepSeek-R1** (*Incentivizing Reasoning Capability in LLMs via Reinforcement
  Learning*, 2025) — how RLVR on base models induces emergent chain-of-thought.

## Phase 4 — Inference Efficiency & Kernel Engineering (Weeks 10–13)

*Objective: master the hardware reality that dictates SOTA serving costs — the
move from compute-bound to memory-bandwidth-bound execution.*

**Mechanics to inspect**

- **Prefill vs. decode regimes:** prefill processes the prompt in parallel
  (typically compute-bound); decode generates one token per step while reloading
  all weights and the KV cache from HBM (typically memory-bandwidth-bound).
- **Memory & serving optimizations:** KV cache footprint math
  ($2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}}
  \times \text{seq\_len} \times \text{bytes}$), PagedAttention (virtual memory
  paging for KV blocks), continuous batching, speculative decoding.
- **Quantization & KV compression:** weight quantization (INT4/INT8/FP8) vs. KV
  cache quantization/compression — aggressive KV quantization can induce
  *alignment collapse* on long-context reasoning if outliers are mishandled.
- **GPU kernel fundamentals:** the HBM/SRAM bandwidth gap, tiling, memory
  coalescing, kernel fusion (fewer HBM round-trips for RMSNorm, Softmax, RoPE),
  and custom **Triton** kernels guided by Nsight Compute profiling.

**What to build**

1. Profile the decoder's prefill vs. decode phases to pinpoint VRAM and
   wall-clock bottlenecks.
2. Implement KV caching and test quantized serving (vLLM, or a minimal custom
   script).
3. Write one fused kernel in Triton (RMSNorm or Softmax), verify numerical parity
   against PyTorch, benchmark throughput.

**Exit artifact.** A reproducible benchmark notebook documenting before/after
VRAM usage and tokens per second.

**femtochat.** Stage 4 is the KV cache. Today `sample_ids` re-runs a full forward
pass over the whole context for every generated token — O(T²) per token, O(T³)
per response; invisible at 50-token samples, dominant for multi-turn chat. Build
the cache, a chat loop and a CLI, keep the naive path as the reference
implementation, and pin the cached path against it: same weights, same prompt,
identical tokens. Step 3 is the one phase deliverable with no femtochat home —
T4 is SM 7.5, so FA3 is unavailable and fused-kernel work is a standalone
artifact, not a change to the trained model.

**Papers**

- **FlashAttention** (Dao et al., 2022) & **FlashAttention-2** (Dao, 2023) —
  tiling and online softmax to keep intermediate attention matrices in SRAM.
- **PagedAttention / vLLM** (Kwon et al., 2023) — non-contiguous KV cache memory
  management.
- **Speculative Decoding** (Leviathan et al., 2023) — a tiny draft model
  verifying multiple tokens in one parallel forward pass.
- **2025–2026 check:** *TritonForge* (profiling-guided Triton kernel
  optimization) and *AutoTriton* / RL-for-Triton-kernels work.

## Scope: studied vs. implemented

The previous roadmap's non-goals listed "any frontier technique: Muon, FP8, FA3,
MoE, multi-token prediction" and settled that GQA, QK-norm, RMSNorm, Muon and
FA3 were "all skipped — none pay for themselves at this size." The curriculum
contradicts that list, so it is rewritten rather than annotated. The distinction
that survives is **studied and ablated vs. built into the trained checkpoint**:

- **Implemented in femtochat:** GRPO with verifiable rewards, SFT data curation,
  KV caching, quantized serving (Phase 4), the tool-use runtime (Phase 1), the
  judge/tracing eval layer (Phase 2).
- **Ablated, not shipped:** Muon vs. AdamW, vocabulary size, warmup length,
  tokenizer boundaries. These change the trained model, so under Phase 0 they are
  single-variable ablations through `sweep.py` with a matched control — the
  project's existing experiment discipline, which is also its strongest asset.
  Muon stays an ablation and does not become the trainer's optimizer.
- **Read, not built:** MoE, multi-token prediction, FA3 (unavailable on SM 7.5 in
  any case), DPO and PPO/RLHF (read for the derivation and the four-model
  accounting; femtochat's RL path is GRPO/RLVR).

**Non-goals.**

- Matching nanochat's capability or speed. This is the humbler version.
- MoE and multi-token prediction — no phase covers them.
- Distributed training beyond the single-node 2-GPU case.
- A web UI, or an OpenAI-compatible API. (A serving stack is *no longer* a
  non-goal: quantized serving is Phase 4 work.)
- The author's blog posts. The curriculum requires publishing each milestone;
  femtochat supplies the numbers and figures, the author writes the prose.

**Anti-goals.** These would make the project a failure even if it worked:

- **A chat model that cannot be evaluated.** If "it works" means eyeballing
  samples, the RL and reasoning stages have no foundation.
- **Losing the ablation capability.** If new stages make single-variable
  experiments harder to run, the project has traded away its strongest asset —
  and that asset is now load-bearing for Phase 0.
- **Divergent copies of the training harness.** Device/AMP/DDP/checkpoint logic
  lives in one place; model architecture may vary per post. The current state is
  worse than two copies: there are three, at different model sizes (see
  Constraints).
- **Paper-reading as avoidance.** The execution rule is code first, then the
  paper that solves the bottleneck. A phase that produced a reading list and no
  logged run has failed it.
- **Unverifiable claims.** Every phase's result must be a number, reproducible
  from a command.
- **Architecture churn in the trained model.** Changing the model that gets
  trained, to make it more interesting, is a failure mode, not progress — every
  such change invalidates the checkpoint and the results measured on it. A post
  artifact written for reading is not this: it produces no checkpoint and is not
  a second model in the pipeline.

## Constraints

**Hardware.** Kaggle 2×T4, 30 h/week quota. T4 is Turing (SM 7.5): no bf16 tensor
cores, no FA3 (needs SM 80+). fp16 with a GradScaler is required, and SDPA is the
only attention path. Local development is an M1 Mac via MPS, which cannot fit the
production config.

**Session limits.** A full pretraining run (~42 h at 35 TFLOPS) exceeds a single
Kaggle session. Checkpoint-and-resume must work across a session boundary, which
is what the Kaggle script's wandb-artifact fallback exists for. Currently
untested.

**Data.** Kaggle has the full FineWeb-edu sample-10BT: 14.51 GB compressed,
~10.6B tokens. The local copy is a 2% subset (200M tokens). Full-scale runs are
Kaggle-only. Verify the Kaggle artifact with a decompressed byte count rather
than the gzip ISIZE field — ISIZE is modulo 2³² and describes only the last
member if the file is a multi-member concatenation.

**Model — 84.2M parameters.** 768 dim, 12 heads, 10 layers, 1024 context, 16k
vocab, tied embeddings, head_dim 64. Trained at 126 tokens/param against the
10.6B corpus, the over-training ratio a chat model wants. ~3.9 GiB of 16 GiB per
T4.

**The trained model is not changed** except for the tokenizer additions in
Stage 1 and the logit softcap. This is what keeps the "studied and ablated"
category above from turning into churn. Post artifacts may present a different
architecture: the implementation post's `model.py` is a self-contained classical
GPT-2 — bias on, dropout 0.1, unconditional residual-scale init — written to be
read rather than to produce this checkpoint. It is a second implementation, not a
second model in the pipeline, and the two are not expected to match numerically.

**Tokenizer.** The tokenizer training script lives in a *separate Kaggle
notebook*, not in this repo, so the encoding is not reproducible from version
control. This is a real risk — the tokenizer determines `vocab_size`, which
determines model shape — and it is a Phase 0 prerequisite.

The current encoding has one special token (`eot`). Chat and tool tokens change
`vocab_size`, which changes the shape of `tok_emb` and `out_head`, so they must
be added *before* the full pretrain. Same for context length: `pos_emb` is
`nn.Embedding(ctx_len, emb_dim)`, baked into the weights and not raisable
afterwards without retraining.

**Stage 1 detail — the four special-token pairs.** All four ship now, following
nanochat's set:

```
<|user_start|>  <|user_end|>
<|assistant_start|>  <|assistant_end|>
<|python_start|>  <|python_end|>
<|output_start|>  <|output_end|>
```

`vocab_size` 16384 → 16392. Tool *use* was deferred in the old roadmap; the
curriculum now puts the runtime in Phase 1, but the tokens still ship at Phase 0
for the reason they always did: adding them later means retraining, and the cost
is 8 embedding rows (+6,144 params).

**The python/output tokens ship reserved and untrained.** Nothing in pretraining
gives them a training signal: FineWeb contains no code, and pretraining emits only
`eot` — the same situation nanochat is in. They are inert rows at random init, not
a capability. The point of shipping them at Phase 0 is that Phase 1's runtime and
Phase 3's tool-format SFT can use them without checkpoint surgery on a model that
cost a week of quota.

The existing BPE merges are kept and the specials appended — merges are
independent of specials, and embeddings are randomized for a fresh pretrain
anyway. No BPE retraining, existing token ids stay valid, and the pre-tokenized
Kaggle corpus remains usable.

Context length: 1024, unchanged. Raising it to 2048 costs ~16% more compute;
decide before the full pretrain, not now.

### Three divergent configs, and which is canonical

The single biggest source of confusion in the current repo, and unresolved — it
is Phase 0 work:

| Where | Config | Params |
|---|---|---|
| Local `train.py`, `full` profile | 384d / 6h / 8L / ctx 512 | 20.9M |
| Committed Kaggle notebook | 512d / 8h / 12L / ctx 1024 | 46.7M |
| **Live Kaggle notebook (canonical)** | **768d / 12h / 10L / ctx 1024** | **84.2M** |

The live notebook is newer than both committed artifacts and is the config this
plan targets. The local `full` profile's own comment says it was shrunk to fit
16 GB of MPS memory.

**Consequence for `REPORT.md`.** Its findings — "clipping does nothing under
Adam", "warmup not clipping prevents the spike", "weight tying is worth
nothing" — were measured on a 20.9M model. They are hypotheses at 84M, not
established results, and Phase 0 is where the ones that matter get re-run at the
target size. Ablations 1 and 3 in Phase 0 *are* those re-runs.

## Environments

The 84M config does not fit the 16 GB M1 (the 20.9M profile already OOM'd it).

| Phase | Kaggle 2×T4 | Local M1 |
|---|---|---|
| 0 (Stage 0–1) | yes | yes |
| 0 (Stage 2, short pretrain) | yes | no |
| 1–3 | yes | no |
| 4 | yes | no |

Local development of Phases 3–4 uses the `dry` config (128d/4h/4L/ctx 256) for
correctness, not for results. "Runs in both environments" means the same script
runs in both, not that every phase fits in both.

## Phase 0's Stage 0 and Stage 1, in detail

The two stages that unblock everything else, since every later phase depends on a
canonical script and a frozen tokenizer.

1. **Capture the live Kaggle notebook into git.** It is newer than the committed
   copy and is the source of the 84M config. Until it is committed, every merge
   targets a stale version.
2. **Capture the tokenizer notebook into git.** It lives outside the repo, so the
   encoding is currently unreproducible.
3. **Merge the training scripts into one file.** The copies have complementary
   strengths; neither is a superset:

| | local `train.py` | Kaggle script |
|---|---|---|
| Ablation switches | 15 | none |
| DDP | explicitly not | correct, with `no_sync` |
| fp16 GradScaler | no (bf16 hardcoded) | yes |
| `torch.compile` | no | yes |
| wandb resume fallback | no | yes |
| Device / AMP dtype | hardcoded MPS/bf16 | hardcoded CUDA/fp16 |

The merged script keeps all 15 ablation flags and detects the rest from hardware:
device (`cuda` → `mps` → `cpu`), AMP dtype (bf16 on SM 80+, fp16 on SM 75 with
GradScaler, fp32 on CPU/MPS), `torch.compile` off on MPS. DDP stays optional and
is a no-op at world size 1. The Kaggle notebook becomes a thin wrapper that
writes the repository's script and runs it, rather than embedding a copy — which
is what stops the fork recurring.

**Resume semantics.** Weights + optimizer + step is the bar. The existing
`repeat_loader(skip_batches=...)` replays a shuffled loader and does not
reproduce the same token stream across a session, so exact stream continuation is
explicitly out of scope — document it as approximate rather than claiming
reproducibility.

**Stage 1's "done when":** the tokenizer round-trips a conversation to ids and
back, and a test asserts every special token is a single id.

## Sequencing and structure

### Hybrid sequencing, retained

**Horizontal** (full pretrain first, then everything against the finished model)
spends weeks before anything can be talked to and forces tokenizer decisions after
the quota is gone. **Vertical** (whole pipeline thin on a toy, then repeat at
scale) gives fast feedback but toy numbers are meaningless, and a 4-layer model
may not reproduce fp16/depth-dependent bugs. **Hybrid** — short pretrain, full
pipeline against it, full pretrain last — is what both the old roadmap and the
curriculum's phase order require, so it is kept: the integration failures
(loss-mask alignment, special-token handling, KV cache correctness, resume across
sessions) cost a week of quota and surface against real weights but not against a
toy.

### Structure A, retained

**A. Evolve in place** — add stages beside `train.py`, reusing the model as-is.
Cheapest, but `train.py` is 1274 LOC and ablation flags thread through the
architecture (`GPT(config, args)`, `TransformerBlock(config, args)`); each new
stage inherits that coupling. **B. Restructure into a minimal core with
experiments as overlays** — cleanest pedagogy, discards working code and
re-litigates a module split already tried and reverted in `cfd3385`. **C. New
repo** — cleanest of all, discards `REPORT.md` and the sweep harness.

**Chosen: A, with one addition.** Keep the current file layout and the ablation
flags exactly as they are; add new stages as sibling scripts. The structural
change is a single shared training script usable in both environments, replacing
the local/Kaggle fork. B and C optimize for a tidiness the project does not need
at the cost of the artifact that makes it valuable.

## Stage reference

The old roadmap's stages, kept as the work-item index the phases point at.

| Stage | Work | Phase |
|---|---|---|
| 0 | One training script, one canonical tokenizer | 0 |
| 1 | Finalize the tokenizer (4 special pairs, ctx 1024) | 0 |
| 2 | Short pretrain, ~500M tokens, ~2 h | 0 |
| 3 | SFT — conversation data, loss mask, chat format | 3 |
| 4 | Chat inference — KV cache, chat loop, CLI | 4 |
| 5 | Evaluation — bpb, ARC-Easy, MMLU, with baselines | 2 |
| 6 | RL — GRPO-style, MC-letter exact-match reward | 3 |
| 7 | Full pretrain, ~10.6B tokens, ~42 h | cross-phase |
| 8 | Re-run SFT, eval and RL against the good base model | 3/4 |

Stage-level "done when" criteria carry over unchanged: Stage 2 — validation loss
falls, samples are English, the checkpoint resumes from a mid-run save. Stage 3 —
SFT loss falls on assistant tokens only, and a held-out conversation renders with
the mask visibly correct. Stage 4 — cached and naive generation produce identical
token sequences, and a conversation can be held over the CLI. Stage 5 — one
command prints bpb, ARC-Easy and MMLU with baselines. Stage 6 — mean reward rises
above the pre-RL baseline, measured the same way. Stage 7 — the run completes
across a session boundary without losing progress, and bpb beats the short run's.

## Decisions

### Decided by the author

- The curriculum is the roadmap; femtochat is the one project carrying it.
- Simpler educational nanochat, extended through RL and the eval suite.
- Experiment structure stays exactly as it is: ablation flags, `sweep.py`,
  matched controls.
- Hybrid sequencing.
- Tool use is in scope at Phase 1, as the runtime; the model's tool-format SFT
  lands at Phase 3.
- Model sized for a reasonable chat model; must run on 2×T4 on Kaggle.
- The tokenizer training script lives in a separate Kaggle notebook.
- Reasoning, then VLM/world models, are named but not designed.
- The author writes the blog posts.

### Calls made here, correctable

- **84M (768/12/10/ctx 1024) is canonical.** It is the live Kaggle notebook's
  config and the only one already run. The committed notebook (46.7M) and local
  `full` (20.9M) are stale.
- **Phases are anchored to dates** (13 weeks from 2026-12-23), with Phase 0 hard
  stopped at 7 days.
- **The full pretrain is a cross-phase obligation**, started once Phase 2 proves
  the pipeline rather than gated at the end of a phase.
- **Structure A with a unified script.** New stages as sibling files; one
  training script for both environments; the Kaggle notebook becomes a wrapper.
- **The trained model is unchanged** except tokenizer additions and the logit
  softcap. Post artifacts may present a different architecture — the
  implementation post's `model.py` is a standalone classical GPT-2 for reading,
  not the trained checkpoint.
- **Logit softcap added** — cheap insurance under fp16, and nanochat uses it.
- **All four special-token pairs ship at Phase 0**, with the python/output pair
  *reserved and untrained*, so Phase 1's runtime and Phase 3's SFT need no
  checkpoint surgery.
- **Context stays 1024.**
- **RL reward is MC letter exact-match**, with a synthetic dial if the pass rate
  lands outside 20–70%.
- **Stage 5 uses chat-style letter argmax**, not few-shot ICL.
- **Resume = weights + optimizer + step**, stream continuation explicitly
  approximate.
- **Gradient clipping kept but understood as inert.** `REPORT.md` measured that
  clipping a globally-rescaled gradient does not change Adam's step size. The real
  fp16 protection is the GradScaler.
- **Muon, GQA, RMSNorm and FP8 are studied and ablated, not shipped.** Muon stays
  a Phase 0 ablation and does not become the trainer's optimizer. FA3 is
  unavailable on SM 7.5 and is read only.
- **GSM8K kept in SFT** for tool-call format, now feeding Phase 1's runtime.
- **DPO and PPO/RLHF are read only**; femtochat's alignment path is GRPO/RLVR.

## Open decisions

None blocking.

- Context length, 1024 vs. 2048, deferred until just before the full pretrain —
  it is baked into `pos_emb`.
- Whether Phase 3 adapts femtochat's own checkpoint or an external small
  instruct model.
- Whether the remaining 2026-check papers are real and current. Phase 0's is
  verified (arXiv:2601.22966, COLM 2026); Autorubric and the TritonForge /
  AutoTriton pair in Phases 2 and 4 are reproduced as given and are unchecked.

## Left to the builder

- How the merged script detects environment and paths, and how the Kaggle
  notebook invokes it.
- Whether Stage 0's device/AMP/DDP/checkpoint logic becomes a shared module the
  new stages import, or each stage re-implements it. The former is preferred —
  otherwise the "divergent copies" anti-goal is relocated rather than retired.
- The SFT data mixture and its proportions.
- KV cache layout, and the test that pins it to the naive path.
- Eval harness structure and how results are recorded.
- Test strategy per stage. `tests/` was deleted in `cfd3385`; restoring tests
  alongside new stages is expected but the shape is open.
- Whether `REPORT.md`, the sweep logs, and `figures/` get committed (currently
  untracked).
- Whether to re-run any of `REPORT.md`'s findings at 84M before relying on them
  (Phase 0's ablations 1 and 3 assume yes).
