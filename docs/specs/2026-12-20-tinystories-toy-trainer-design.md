# Training the toy GPT on TinyStories

Date: 2026-12-20
Status: design, pending approval
Post: `_posts/2026-12-06-implementation-of-femtochat.md`

## Intent

The implementation post explains `model.py` — a self-contained GPT-2 written to
be read. Today it is never trained: `train.py` builds the model and stops. A
reader has no evidence the implementation actually learns anything.

This adds the smallest honest thing that closes that loop: train the toy model
on TinyStories with a word-level tokenizer, and show the loss curve and the
samples it produces.

**Why TinyStories.** It is the dataset built for exactly this — simple English,
small vocabulary, designed so that tiny models produce coherent text. A toy
model on FineWeb-edu would emit noise and prove nothing.

**Why now.** It is the payoff the post is missing, and it is a prerequisite for
the tokenizer arc the author has planned: word-level now, `tiktoken` BPE next,
a hand-trained BPE later. Each step needs a working training loop to measure
against.

## Goals

- The toy `GPT` trains on TinyStories and visibly learns: loss falls, samples
  become English.
- The tokenizer is simple enough to read in full and explains itself.
- The training script stays short enough to inline into the post via
  `{% include_source %}` — it is post content, not just a script.
- One command reproduces the run.

## Non-goals

- Any result that matters. This is a toy; the numbers are illustrative.
- Beating, matching, or informing the 84M pipeline model.
- A good tokenizer. Word-level is a deliberate stepping stone to BPE.
- Kaggle. This runs locally on MPS only.

## Anti-goals

- **Becoming a second model in the pipeline.** The roadmap is explicit that this
  post's `model.py` is a reading artifact. The checkpoint this produces is
  throwaway, lives in gitignored `output/`, and nothing downstream reads it.
- **Touching the pipeline.** No changes to the ablation harness, the FineWeb
  corpus, the tokenizer notebook, or the 84M config.
- **A script too long to read.** If `train.py` grows past what belongs in a
  blog post, the post has lost its point.

## Constraints

- Reuses `model.py` unmodified. `GPT(GPTConfig(...))`,
  `forward(in_idx[B,T]) → logits[B,T,V]`.
- `datasets` 4.5.0 is already a dependency; `polars`, `dask` and `mlcroissant`
  are not and will not be added.
- The corpus is gitignored, like FineWeb: `femtochat/input/TinyStories/`.
- Device is MPS, falling back to CPU.
- Scripts resolve `input/` and `output/` from their own location, per the repo
  convention, overridable with `FEMTOCHAT_INPUT_DIR` / `FEMTOCHAT_OUTPUT_DIR`.

## Approaches

### Tokenizer

| | vocab | 128 tokens of context | code |
|---|---|---|---|
| char | ~70–90 distinct chars | ~25 words — letter n-grams | `sorted(set(text))` |
| **word (chosen)** | 512 = top 511 + `<unk>` | ~128 words — real sentences | `Counter` + vocab JSON |
| byte | 256, fixed | ~100 words — worse than char | `text.encode()` |

Word-level chosen: it lands `vocab_size` exactly on the 512 already in the
config, it is the only option where a 128-token window is worth anything, and it
is where you first feel *why* subword tokenization exists — which is the next
post's subject. Char and byte are simpler but waste the context window.

### Corpus handling

**Chosen: load once, cache the tokenized array to disk.** `train.py` reads the
parquet through `datasets`, builds the vocab from the train split, tokenizes
both splits, and writes `input/TinyStories/{train,val}.bin` (uint16) plus
`vocab.json`. Later runs memmap the bins.

The alternative — a separate `prepare_data.py` — mirrors the real pipeline's
shape (pre-tokenize → `.bin` → memmap) but adds a file for a toy. The
alternative at the other end — tokenize in memory every run — is simplest but
re-tokenizes ~2M stories on every start. Caching inside `train.py` gets both at
the cost of about five lines.

## Design

Two files in `femtochat/xxxx-xx-xx-implementation-of-femtochat/`:

**`tokenizer.py`** — `WordTokenizer`, ~50 lines.

- `build(texts)` counts tokens, keeps the top 511 as ids 0–510, `<unk>` = 511.
- Split is `re.findall(r"\w+|[^\w\s]", text)` — words and standalone
  punctuation. Whitespace-splitting is simpler but leaves punctuation glued to
  words, roughly doubling the distinct forms and pushing the UNK rate to
  ~10–15% at a 511-word budget.
- `encode(str) → list[int]`, `decode(list[int]) → str`, `save`/`load` to JSON.
- Decode does not put a space before punctuation, so the round-trip is readable.

**`train.py`** — the training loop, kept short.

- Config: `vocab_size=512`, `ctx_len=128`, `emb_dim=8`, `n_heads=2`,
  `n_layers=4`, `drop_rate=0.1` — the existing toy config with `ctx_len` raised.
- Random windows of 128 tokens, batch 64, AdamW lr 3e-3 with cosine decay,
  grad clip 1.0, seeded.
- Logs loss to `output/tensorboard/`, prints a sample from a fixed prompt every
  N steps, saves a throwaway checkpoint to `output/`.
- `--max-stories` caps the corpus for fast iteration; default is the full split.
- Naive generation (no KV cache) — fine at ctx 128, and the roadmap defers the
  cache to Stage 4.

**`make_figures.py`** — loss curve from the tensorboard events to
`output/figures/loss.png`, then `bash tools/sync_kaggle.sh figures` copies it to
`assets/img/femtochat/xxxx-xx-xx-implementation-of-femtochat/`.

## Calls made here, correctable

- **Word-level, ctx 128** — the author's decision.
- **`emb_dim` stays 8.** At 8 dimensions the residual stream is very narrow and
  the model will land somewhere near a word-level Markov chain. That is an
  honest toy result and worth showing, but it is the knob to raise first if the
  samples are disappointing.
- **Caching inside `train.py`** rather than a separate prepare script.
- **Regex split** rather than whitespace split.
- **The post folder should lose its `xxxx-xx-xx-` prefix.** The post file
  already exists, so by the repo convention the folder is now
  `2026-12-06-implementation-of-femtochat`. This changes the paths in the post's
  `{% include_source %}` tags, so it is a rename to do deliberately, not
  incidentally.

## Left to the builder

- Whether `make_figures.py` shows anything beyond the loss curve.
- Exact sampling prompt and cadence.
- Whether a `REPORT.md` is warranted, or the samples belong in the post alone.
- Whether to keep the tokenized bins across runs or regenerate them.
