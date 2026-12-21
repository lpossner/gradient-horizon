# Toy GPT on TinyStories Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the toy `GPT` from `model.py` on TinyStories with a word-level tokenizer, producing a loss curve and samples for the implementation post.

**Architecture:** Two modules in the post folder. `tokenizer.py` builds a 512-entry word vocabulary from the train split. `train.py` loads TinyStories through `datasets`, caches the tokenized corpus as `uint16` bins, then trains on random 128-token windows and samples from a fixed prompt. `make_figures.py` renders the loss curve from TensorBoard events.

**Tech Stack:** Python 3.11, torch (MPS), numpy, `datasets` 4.5.0, TensorBoard, matplotlib. No new dependencies.

**Spec:** `docs/specs/2026-12-20-tinystories-toy-trainer-design.md`

## Global Constraints

- Python 3.11 and the project venv. Commands run as `femtochat/.venv/bin/python <path>` from the repo root.
- No new dependencies — `datasets`, `torch`, `numpy`, `tensorboard` and `matplotlib` are already in `femtochat/pyproject.toml`.
- **No tests.** Per `CLAUDE.md`, verification is running the real command. Every task below verifies by running the thing, not by a test suite.
- `model.py` is **not modified**. It is imported as-is.
- Scripts resolve their paths from `Path(__file__).resolve().parent` — never `Path.cwd()`, never a bare relative path. The two roots are asymmetric, deliberately: `OUTPUT_DIR = SCRIPT_DIR / "output"` is per-post, because the `sync_kaggle.sh figures` glob is `femtochat/*/output/figures`; `INPUT_DIR = SCRIPT_DIR.parent / "input"` is the shared corpus at `femtochat/input/`, the only one of the two that `.gitignore` covers. Both are overridable with `FEMTOCHAT_INPUT_DIR` / `FEMTOCHAT_OUTPUT_DIR`.
- Corpus and cached bins live under `femtochat/input/TinyStories/` (gitignored).
- Figures are generated, never hand-edited: `make_figures.py` → `output/figures/` → `bash tools/sync_kaggle.sh figures` → `assets/img/femtochat/<folder>/`.
- Toy config, verbatim: `vocab_size` = the tokenizer's, `ctx_len=128`, `emb_dim=8`, `n_heads=2`, `n_layers=4`, `drop_rate=0.1`.
- Device: `mps` if `torch.backends.mps.is_available()`, else `cpu`.
- The post folder is `femtochat/2026-12-06-implementation-of-femtochat/` after Task 1.

## Review Focus

Failure modes the spec implies but never names. Each one gets a verification step in the task that owns the code.

1. **An unseen token.** A word outside the vocabulary must encode to `<unk>` and decode back to the literal `<unk>` — never raise, never fall off the end of the id range.
2. **Punctuation spacing.** `"hello, world!"` must survive a round-trip unchanged. Decode must not emit `"hello , world !"`, and a leading punctuation token must not produce a leading space.
3. **A corpus smaller than the vocab budget.** Building from a handful of tokens must yield a vocabulary shorter than 512, and `vocab_size` must follow the vocabulary rather than being forced to 512.
4. **Bins outliving the vocabulary.** Changing `--max-stories` changes the vocabulary but not the cached bins, so training would read ids the vocabulary no longer means. The cache must be invalidated when the vocab is rebuilt.
5. **A window running off the end.** The final position in a split leaves fewer than `ctx_len` tokens; batch sampling must not return a short `x`/`y` pair.

---

### Task 1: Rename the post folder

The post file already exists, so by the repo convention the folder loses its `xxxx-xx-xx-` placeholder. Doing it first means no later task creates files it then has to move.

**Files:**
- Move: `femtochat/xxxx-xx-xx-implementation-of-femtochat/` → `femtochat/2026-12-06-implementation-of-femtochat/`
- Modify: `_plugins/include_source.rb:6` (the example path in the plugin's comment)

**Interfaces:**
- Produces: the path `femtochat/2026-12-06-implementation-of-femtochat/`, which every later task writes into.

- [ ] **Step 1: Move the folder**

```bash
git mv femtochat/xxxx-xx-xx-implementation-of-femtochat femtochat/2026-12-06-implementation-of-femtochat
```

- [ ] **Step 2: Update the example path in the `include_source` comment**

Line 6 of `_plugins/include_source.rb` reads
`#   {% include_source femtochat/xxxx-xx-xx-implementation-of-femtochat/model.py python %}`.
Change the path to `femtochat/2026-12-06-implementation-of-femtochat/model.py`.

- [ ] **Step 3: Verify nothing points at the old path**

```bash
grep -rn "xxxx-xx-xx-implementation" . \
  | grep -v "^\./\.git/" | grep -v "^\./\.superpowers/"
```

Expected: exactly two hits, both benign — `docs/specs/2026-12-20-tinystories-toy-trainer-design.md` (the design record) and `docs/plans/2026-12-21-tinystories-toy-trainer.md` (this plan, which quotes the old path in this step). Any hit under `femtochat/` or `_plugins/` means a path was missed.

- [ ] **Step 4: Verify the site still builds**

Run: `bash tools/test.sh`
Expected: production build completes and htmlproofer reports no broken links.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "Rename the implementation post folder off its placeholder prefix"
```

---

### Task 2: `WordTokenizer`

**Files:**
- Create: `femtochat/2026-12-06-implementation-of-femtochat/tokenizer.py`

**Interfaces:**
- Consumes: nothing.
- Produces (later tasks rely on these exact names):
  - `UNK_TOKEN: str = "<unk>"`
  - `split_tokens(text: str) -> list[str]`
  - `WordTokenizer.build(texts: Iterable[str], vocab_size: int = 512) -> WordTokenizer`
  - `WordTokenizer.load(path: str | Path) -> WordTokenizer`
  - `.vocab: list[str]`, `.vocab_size: int`, `.unk_id: int`
  - `.encode(text: str) -> list[int]`
  - `.decode(ids: Iterable[int]) -> str`
  - `.save(path: str | Path) -> None`

- [ ] **Step 1: Implement `tokenizer.py`**

`split_tokens` is `re.findall(r"\w+|[^\w\s]", text.lower())` — words and standalone punctuation, lowercased.

`build` counts tokens over every string in `texts`, sorts by descending count with ties broken alphabetically (so the vocabulary is deterministic), keeps the top `vocab_size - 1`, and appends `UNK_TOKEN` as the final id. `vocab_size` is `len(self.vocab)` — when the corpus holds fewer distinct tokens than the budget, the vocabulary is simply shorter (Review Focus 3).

`encode` maps each token through a `{token: id}` dict, sending anything absent to `unk_id`. `decode` joins tokens with a single space, except that a token which is entirely punctuation gets no preceding space, and the first token never gets a leading space (Review Focus 2). Ids outside `range(vocab_size)` raise `ValueError`.

`save`/`load` use JSON: `{"vocab": [...]}`.

Add a `__main__` block in the style of `model.py`'s: build from two or three inline sentences at `vocab_size=64`, print `vocab_size`, and print a round-trip of a sentence containing one unseen word.

- [ ] **Step 2: Verify the round-trip and the review-focus cases**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
from tokenizer import UNK_TOKEN, WordTokenizer

tok = WordTokenizer.build(["the cat sat on the mat", "a dog ran"], vocab_size=8)
assert tok.vocab_size == 8, tok.vocab_size                      # budget honoured
assert tok.unk_id == 7
assert tok.vocab[-1] == UNK_TOKEN

# Focus 1: an unseen word round-trips as <unk>, ids stay in range.
enc = tok.encode("the cat flew a zeppelin")
assert all(0 <= i < tok.vocab_size for i in enc), enc
assert tok.decode(enc) == "the cat <unk> a <unk>", tok.decode(enc)
assert tok.decode([tok.unk_id]) == UNK_TOKEN

# Focus 3: a tiny corpus yields a vocabulary shorter than the budget.
small = WordTokenizer.build(["hi"], vocab_size=512)
assert small.vocab_size == 2, small.vocab_size

# Focus 2: punctuation spacing survives. Needs its own vocabulary -- the
# eight-word one above has no punctuation in it, so "hello" and "," would
# both encode to <unk> and the round-trip would prove nothing.
punct = WordTokenizer.build(["hello, world! . hi"], vocab_size=64)
assert punct.decode(punct.encode("hello, world!")) == "hello, world!"
assert punct.decode(punct.encode(". hi")) == ". hi"

print("ok")
PY
```

Expected: `ok`.

- [ ] **Step 3: Verify the `__main__` demo runs**

Run: `femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/tokenizer.py`
Expected: prints a vocabulary size near 64 and a readable round-trip containing `<unk>`.

- [ ] **Step 4: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/tokenizer.py
git commit -m "Add a word-level tokenizer for the toy model"
```

---

### Task 3: TinyStories to tokenized bins

**Files:**
- Create: `femtochat/2026-12-06-implementation-of-femtochat/train.py`

**Interfaces:**
- Consumes: `WordTokenizer` from Task 2.
- Produces:
  - `SCRIPT_DIR`, `INPUT_DIR`, `OUTPUT_DIR`, `DATA_DIR` — `DATA_DIR` is `INPUT_DIR / "TinyStories"`
  - `prepare(max_stories: int | None = None, rebuild: bool = False) -> WordTokenizer`
  - `load_tokens(split: str) -> np.ndarray` — a `uint16` memmap over `train.bin` / `val.bin`
  - `get_batch(split: str, batch_size: int, ctx_len: int) -> tuple[Tensor, Tensor]`
  - argparse flags: `--max-stories`, `--rebuild`, `--prepare-only`, plus `--steps`, `--batch-size`, `--lr`, `--sample-every`, `--seed` used from Task 4 on.

- [ ] **Step 1: Write the paths, the corpus prep and the batch sampler**

Paths, resolved from the script's own location per the global constraints:

```python
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = Path(os.environ.get("FEMTOCHAT_INPUT_DIR", SCRIPT_DIR / "input"))
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
DATA_DIR = INPUT_DIR / "TinyStories"          # vocab.json, meta.json, train.bin, val.bin
```

`prepare` loads `load_dataset("roneneldan/TinyStories", split=...)` for `train` and `validation` — **not** `streaming=True`. Streaming fetches one row per HTTP request (~0.08 s per story, measured), which would make Task 7's 200k-story run take hours; the non-streaming path downloads the parquet shards once into the HuggingFace cache and then iterates locally. Take at most `max_stories` rows from each split when given. The raw parquet lives in the HuggingFace cache, not in `input/` — only the tokenized bins belong under `femtochat/input/TinyStories/`.

It builds one `WordTokenizer` from the train texts only — the validation split must not inform the vocabulary — then writes `vocab.json`, `train.bin`, `val.bin` (as `np.uint16`) and `meta.json` holding `{"max_stories": ..., "vocab_size": ...}`.

Cache rule (Review Focus 4): on entry, if `meta.json` exists, `max_stories` matches the requested value, and both bins are present, load and return without touching the network. Rebuild when `--rebuild` is passed, when the meta is missing, or when `max_stories` differs. Print which path was taken.

`get_batch` picks `batch_size` random offsets uniformly from `range(len(tokens) - ctx_len - 1)` — the `- 1` is what keeps the final window in range (Review Focus 5) — and returns `x` and `y` as `torch.long` tensors of shape `[batch_size, ctx_len]`, with `y` the same window shifted by one.

- [ ] **Step 2: Verify prep writes and reuses the cache**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/train.py \
  --prepare-only --max-stories 2000
```

Expected: downloads the parquet on first run, then prints the vocabulary size and the train/val token counts. Confirm the four files exist under `femtochat/input/TinyStories/`.

- [ ] **Step 3: Verify the cache is reused, then invalidated on a changed corpus**

Re-run the same command. Expected: prints that it is using the cache and finishes in seconds without downloading.

Then run it with `--max-stories 1000`. Expected: prints that it is rebuilding, and `meta.json` now reports `max_stories: 1000` (Review Focus 4).

- [ ] **Step 4: Verify the batch sampler never steps off the end**

```bash
femtochat/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
import train

import json, pathlib
tokens = train.load_tokens("train")
vocab_size = json.loads(
    pathlib.Path(train.DATA_DIR, "meta.json").read_text()
)["vocab_size"]
for _ in range(200):
    x, y = train.get_batch("train", batch_size=4, ctx_len=128)
    assert x.shape == y.shape == (4, 128), (x.shape, y.shape)
    assert int(x.max()) < vocab_size and int(y.max()) < vocab_size
    assert int(x.min()) >= 0
print("ok", len(tokens), "tokens, vocab", vocab_size)
PY
```

Expected: `ok <token count> tokens, vocab <size>`, with no short window and no id out of range.

- [ ] **Step 5: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/train.py
git commit -m "Load TinyStories and cache it as tokenized bins"
```

---

### Task 4: Training loop

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/train.py`

**Interfaces:**
- Consumes: `prepare`, `load_tokens`, `get_batch` from Task 3; `GPT`, `GPTConfig` from `model.py`.
- Produces:
  - `build_model(vocab_size: int) -> GPT`
  - `get_lr(step: int, total: int, base_lr: float, min_lr: float) -> float`
  - `train(args) -> None`

- [ ] **Step 1: Implement `build_model`, `get_lr` and `train`**

`build_model` returns `GPT(GPTConfig(vocab_size=vocab_size, ctx_len=128, emb_dim=8, n_heads=2, n_layers=4, drop_rate=0.1))` and moves it to the device chosen under the global constraints.

`get_lr` is linear warmup over the first 100 steps to `base_lr`, then cosine decay to `min_lr = base_lr / 10` at `total`. Warmup is included because the ablation post found its absence produces an early loss spike, and it costs three lines to avoid.

`train` uses AdamW (`lr` from the schedule, `betas=(0.9, 0.95)`, `weight_decay=0.1`), gradient clipping at 1.0 (`torch.nn.utils.clip_grad_norm_`), and a `SummaryWriter(OUTPUT_DIR / "tensorboard")`. Rules: every 25 steps, log `train/loss` on a freshly sampled batch, `train/grad_norm` as the pre-clip norm, and `val/loss` on a fixed batch drawn once at startup; every 250 steps, evaluate and print. Save a throwaway checkpoint to `OUTPUT_DIR / "ckpt.pt"` at the end and print the loss values.

Flag defaults, which are what the spec pins: `--steps 2000`, `--batch-size 64`, `--lr 3e-3`, `--sample-every 500`, `--seed 123`. Every run seeds `torch`, `numpy` and `random` from `--seed` before the model is built.

TensorBoard tags `train/loss`, `val/loss`, `train/grad_norm` are the contract Task 6 reads — do not rename them.

The `__main__` block parses the flags and calls `prepare` then `train`.

- [ ] **Step 2: Verify a short run trains and logs**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/train.py \
  --steps 200 --max-stories 2000
```

Expected: step lines with loss falling from roughly `ln(512) ≈ 6.2` toward the 4.x range over 200 steps, `val/loss` printed, and a checkpoint written to `output/ckpt.pt`.

- [ ] **Step 3: Verify the event file exists and carries the three tags**

```bash
femtochat/.venv/bin/python - <<'PY'
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator("femtochat/2026-12-06-implementation-of-femtochat/output/tensorboard")
ea.Reload()
tags = ea.Tags()["scalars"]
print(sorted(tags))
assert {"train/loss", "val/loss"} <= set(tags), tags
assert len(ea.Scalars("train/loss")) > 5
PY
```

Expected: a sorted tag list containing `train/loss` and `val/loss`, and no assertion error.

- [ ] **Step 4: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/train.py
git commit -m "Train the toy GPT on TinyStories"
```

---

### Task 5: Sampling

**Files:**
- Modify: `femtochat/2026-12-06-implementation-of-femtochat/train.py`

**Interfaces:**
- Consumes: `build_model` from Task 4; `WordTokenizer.decode` from Task 2.
- Produces: `generate(model: GPT, tokenizer: WordTokenizer, prompt: str, max_new_tokens: int, temperature: float = 0.8, top_k: int | None = 40) -> str`

- [ ] **Step 1: Implement `generate` and wire it into the loop**

`generate` encodes the prompt, then loops: forward the full sequence, divide the last-position logits by `temperature`, keep the top `top_k` logits (set the rest to `-inf` when `top_k` is set), softmax, multinomial-sample one id, append. Return `tokenizer.decode` of the generated ids. The prompt must be at least one token long — raise `ValueError` on an empty encode — and the loop must `break` rather than forward a sequence longer than `ctx_len`, since `pos_emb` is a fixed-size `nn.Embedding`.

The loop is naive and O(T²) per token. That is deliberate: the roadmap defers a KV cache to Stage 4, and at ctx 128 it is imperceptible.

In `train`, every `--sample-every` steps call `generate` on the fixed prompt `"Once upon a time"` with `max_new_tokens=100`, guarded by `model.eval()` … `model.train()`.

- [ ] **Step 2: Verify samples are produced and decode cleanly**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/train.py \
  --steps 400 --max-stories 2000 --sample-every 200
```

Expected: at least two `--- sample ---` blocks, each starting with `Once upon a time` followed by 100 generated tokens of English words and punctuation. The text will be nonsense at 400 steps; what is being checked here is that it is *well-formed* text, not good text.

- [ ] **Step 3: Verify the empty-prompt guard**

```bash
femtochat/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
import train
tok = train.prepare(max_stories=2000)
model = train.build_model(tok.vocab_size)
try:
    train.generate(model, tok, "", max_new_tokens=5)
except ValueError:
    print("ok")
else:
    raise SystemExit("empty prompt did not raise")
PY
```

Expected: `ok`.

- [ ] **Step 4: Verify generation past the context window does not crash**

```bash
femtochat/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "femtochat/2026-12-06-implementation-of-femtochat")
import train
tok = train.prepare(max_stories=2000)
model = train.build_model(tok.vocab_size)
out = train.generate(model, tok, "Once upon a time", max_new_tokens=400)
print(len(out.split()), "words")
PY
```

Expected: prints a word count and exits cleanly. `max_new_tokens=400` exceeds `ctx_len=128`, so this exercises the length guard.

- [ ] **Step 5: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/train.py
git commit -m "Sample from the toy model during training"
```

---

### Task 6: Loss curve figure

**Files:**
- Create: `femtochat/2026-12-06-implementation-of-femtochat/make_figures.py`

**Interfaces:**
- Consumes: `output/tensorboard/` events written by Task 4.
- Produces: `output/figures/loss.png` and, after the sync step, `assets/img/femtochat/2026-12-06-implementation-of-femtochat/loss.png`.

- [ ] **Step 1: Write `make_figures.py`**

Follow the existing `femtochat/xxxx-xx-xx-pretraining-ablations-of-femtochat/make_figures.py` — same `matplotlib.use("Agg")` first, same design-token palette (it is a light-mode palette; the PNGs are served as drawn, so do not add dark-mode variants), same `SCRIPT_DIR`-relative path resolution, same `EventAccumulator(..., size_guidance={"scalars": 100000})` load, same `style()`/`panel()`/`finish()` helpers.

One figure: `train/loss` and `val/loss` on one panel against step, `val/loss` drawn with markers. Write to `FIGURES_DIR / "loss.png"` at `dpi=160`. Print the destination path, as the ablation script does.

- [ ] **Step 2: Verify the figure is produced**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/make_figures.py
ls -l femtochat/2026-12-06-implementation-of-femtochat/output/figures/loss.png
```

Expected: prints the figures directory, and `ls` finds a non-empty PNG.

- [ ] **Step 3: Verify the site copy is synced**

```bash
bash tools/sync_kaggle.sh figures
ls -l assets/img/femtochat/2026-12-06-implementation-of-femtochat/loss.png
```

Expected: the sync reports the post folder, and the asset exists. Open it and confirm both curves are legible and the loss is falling.

- [ ] **Step 4: Commit**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/make_figures.py \
        assets/img/femtochat/2026-12-06-implementation-of-femtochat/loss.png
git commit -m "Plot the toy model's loss curve"
```

---

### Task 7: The real run

Everything so far has been verified on `--max-stories 2000`. This task produces the run the post actually cites.

**Files:**
- Modify: none. Produces artifacts under `output/` (gitignored) and refreshes `output/figures/loss.png`.

- [ ] **Step 1: Run the full corpus**

```bash
cd /Users/lpossner/Projects/lpossner.github.io/gradient-horizon
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/train.py \
  --max-stories 200000 --sample-every 2000
```

Pick `--steps` so the run covers a few epochs of the tokenized corpus and finishes within an hour on MPS; read the token count Task 3 printed and do not choose blind. Expected: loss falls well below the 2000-story run's floor, and the late samples are recognizably TinyStories-shaped.

- [ ] **Step 2: Regenerate and re-sync the figure**

```bash
femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/make_figures.py
bash tools/sync_kaggle.sh figures
```

Expected: `loss.png` regenerated from the full run's events at both locations.

- [ ] **Step 3: Record the numbers**

Capture, for the post: final `train/loss` and `val/loss`, the vocabulary size, the token counts for both splits, wall-clock time, and two or three generated samples at different points in the run. `val/loss` trailing `train/loss` by more than a little is the signal that the corpus was too small — note it if so rather than hiding it.

- [ ] **Step 4: Commit the regenerated figure**

```bash
git add femtochat/2026-12-06-implementation-of-femtochat/output/figures/loss.png \
        assets/img/femtochat/2026-12-06-implementation-of-femtochat/loss.png
git commit -m "Regenerate the loss curve from the full run"
```

---

## Left open

- Whether a `REPORT.md` is warranted, or the samples live only in the post — the design leaves this to the builder.
- The exact `--steps` for Task 7, which depends on the corpus size Task 3 reports.
- Whether the tokenized bins are kept between runs. The default is to keep them; the design notes regeneration is cheap.
