"""Run every config of the vocabulary/capacity ablation as its own process.

Launch it with the project venv -- the runs are spawned with `sys.executable`,
so whichever interpreter starts this script is the one that trains three times
over, and this script refuses to start under any other:

    femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/sweep.py

Before it spawns anything it checks that each config's corpus root can hold
that config's vocabulary. A root whose recorded vocabulary size disagrees would
be rebuilt in place by train.py's `prepare()`, silently overwriting a corpus
another run's events are the record of, so a mismatch stops the sweep instead.

`--dry-run` prints each run's argv, environment and paths, and spawns nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

POST_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = POST_DIR / "train.py"

# parents[0] is this post's folder, parents[1] is femtochat/, parents[2] is the
# repo root. parents[3] is a directory ABOVE the repo -- prepare() would mkdir
# a whole corpus there rather than fail.
REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_ROOT = REPO_ROOT / "femtochat" / "input"
OUTPUT_DIR = POST_DIR / "output"
VENV_ROOT = REPO_ROOT / "femtochat" / ".venv"

# V=1000 and V=4000 cannot share bins, so each vocabulary gets its own root.
# FEMTOCHAT_INPUT_DIR is the PARENT of TinyStories -- train.py appends the name.
RUNS: list[dict] = [
    {"label": "baseline", "input_dir": INPUT_ROOT},
    {"label": "vocab", "input_dir": INPUT_ROOT / "v4000"},
    # Shares the baseline's root deliberately: the two configs are both
    # V=1000, and this root's bins predate the meta.json guard, so this
    # config's first run rebuilds them once. That is safe and costs a few
    # minutes -- WordTokenizer.build is deterministic, so the rebuild
    # reproduces the 42,810,972 train tokens the baseline's events were
    # trained on -- and it writes the meta.json the root was missing, leaving
    # the cache warm for every later run.
    {"label": "params", "input_dir": INPUT_ROOT},
    {"label": "both", "input_dir": INPUT_ROOT / "v4000"},
]

# The one run the trainer did with no flag, back when it had no flag. Its
# events were moved to output/tensorboard/baseline/ and are the only record of
# that run -- MPS is not bit-reproducible, so a rerun is a different run.
# Skipped while those events are present; see main().
ALREADY_RUN = frozenset({"baseline"})


def refuse(message: str) -> None:
    """Report a pre-flight problem and stop before anything is spawned."""
    print(f"Refusing to run: {message}", file=sys.stderr)
    sys.exit(1)


def check_interpreter() -> None:
    # Every run inherits this process's interpreter. Started under any other
    # one, the sweep trains three runs that are compared against a baseline
    # trained in a different environment.
    if Path(sys.prefix).resolve() == VENV_ROOT.resolve():
        return
    refuse(
        f"this interpreter is {sys.executable}, inside {Path(sys.prefix).resolve()}, "
        f"not the project venv at {VENV_ROOT}. Launch the sweep as "
        f"{VENV_ROOT / 'bin' / 'python'} {Path(__file__).resolve()}"
    )


def config_vocab_sizes() -> dict[str, int]:
    # Read from train.CONFIGS rather than copied into RUNS: a config's
    # vocabulary size changing is the very thing the root check guards
    # against, and a copy would keep checking the superseded number. Imported
    # here rather than at module scope so that check_interpreter() has already
    # run -- under the wrong python this import fails inside torch, and that
    # message is not the one a reader needs.
    import train

    return {label: preset[0] for label, preset in train.CONFIGS.items()}


def effective_output_dir() -> Path:
    value = os.environ.get("FEMTOCHAT_OUTPUT_DIR")
    if value is None:
        return OUTPUT_DIR
    # Absolute for the same reason the input root is: train.py never resolves
    # it, and the dry run below has to name the directory a run will really
    # write into rather than one it might have.
    if not Path(value).is_absolute():
        refuse(f"FEMTOCHAT_OUTPUT_DIR={value!r} is not absolute")
    return Path(value)


def event_files(output_dir: Path, label: str) -> list[Path]:
    return sorted((output_dir / "tensorboard" / label).glob("events.out.tfevents.*"))


def build_env(run: dict) -> dict[str, str]:
    env = os.environ.copy()
    # Absolute and one level above the corpus: train.py feeds this straight
    # into Path() without resolving it, so a relative value would resolve
    # against the caller's cwd instead of this script's location.
    env["FEMTOCHAT_INPUT_DIR"] = str(run["input_dir"])
    # FEMTOCHAT_OUTPUT_DIR is deliberately left alone. The label already
    # separates the runs -- train.py writes output/tensorboard/<label>/ and
    # output/<label>.pt -- and the figures stay where git tracks them.
    return env


def build_argv(label: str) -> list[str]:
    return [sys.executable, str(TRAIN_SCRIPT), "--config", label]


def recorded_vocab_size(root: Path) -> int | None:
    """The vocabulary size a root's corpus was built at, or None if it is cold.

    prepare() keys its rebuild on meta.json, so read that record first; a root
    built before the guard existed carries no meta.json and is read from
    vocab.json instead. Reading the two the other way round would let this
    check pass a root prepare() then rebuilds in place -- exactly what it
    exists to prevent.

    An unreadable record is treated as absent rather than fatal. meta.json is
    written last and not atomically, so a crash mid-write can truncate it while
    vocab.json sits intact -- the same crash prepare() tolerates -- and a check
    that raised there would hard-stop the sweep on the very crash it is meant
    to survive. Falling back to the intact vocab.json still names the size the
    root holds, which is what the check needs.
    """
    corpus_dir = root / "TinyStories"
    meta_path = corpus_dir / "meta.json"
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text())["vocab_size"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    vocab_path = corpus_dir / "vocab.json"
    if vocab_path.exists():
        try:
            return len(json.loads(vocab_path.read_text())["vocab"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return None


def root_problem(run: dict, vocab_size: int, shared_size: int | None) -> str | None:
    """Why this config must not be pointed at this root, or None if it may.

    The safe mapping rests on a config's vocabulary size matching the size
    prepare() reads from the root -- meta.json, or vocab.json for a root that
    predates the guard. Nothing else states that mapping, so a root the two
    disagree on is rebuilt in place by prepare(), overwriting a corpus that
    another run's events are the record of.
    """
    input_dir = run["input_dir"]
    if not input_dir.is_absolute():
        return (
            f"{run['label']}: input_dir {input_dir!r} is not absolute, so train.py "
            f"would resolve it against the caller's cwd rather than this script's "
            f"location"
        )
    found = recorded_vocab_size(input_dir)
    if found is None:
        # A cold root: prepare() builds it at this config's size, so there is
        # nothing yet for that size to disagree with.
        return None
    if found == vocab_size:
        return None
    corpus_dir = input_dir / "TinyStories"
    # The V=1000 configs share INPUT_ROOT, so a size that already lives there
    # has no v{n} sibling to move to; naming one would send a reader in search
    # of a root no config uses. Only a size the shared root does not serve gets
    # the sibling hint.
    if vocab_size == shared_size:
        remedy = (
            f"the shared root {INPUT_ROOT} (there is no v{vocab_size} root: "
            f"V={vocab_size} lives at INPUT_ROOT itself) or move {corpus_dir} "
            f"aside first, if a rebuild is really what you want"
        )
    else:
        remedy = (
            f"a root of its own ({INPUT_ROOT / f'v{vocab_size}'}, beside the "
            f"existing roots) or move {corpus_dir} aside first, if a rebuild is "
            f"really what you want"
        )
    return (
        f"{run['label']}: {input_dir} holds a corpus built at vocab_size {found}, "
        f"and this config is vocab_size {vocab_size}. train.py would rebuild those "
        f"bins in place, overwriting a corpus that another run's events are the "
        f"record of. Give this config {remedy}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="also run 'baseline', whose events are already in place",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print each run's argv and environment without spawning it",
    )
    return parser.parse_args()


def main() -> None:
    # A sweep is read from a pipe: it runs for hours and gets tee'd into a
    # log. Buffered, this script's own lines would all flush at exit, so the
    # headers and the summary would land after the output they describe.
    # Guarded because a replaced stdout need not be a TextIOWrapper, and the
    # runner must not die before it has spawned anything.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args()
    check_interpreter()
    output_dir = effective_output_dir()
    sizes = config_vocab_sizes()
    # The size the shared INPUT_ROOT serves: the configs pointing there are the
    # ones whose size has no v{n} root of its own (both V=1000), so a refusal
    # at that size must name INPUT_ROOT rather than a sibling no config uses.
    shared_size = next(
        (sizes[run["label"]] for run in RUNS if run["input_dir"] == INPUT_ROOT), None
    )

    baseline_events = event_files(output_dir, "baseline")
    if args.include_baseline and baseline_events:
        # SummaryWriter appends. These events are the only record of the
        # baseline, MPS is not bit-reproducible, and a second file in that
        # directory is a directory make_figures.py then refuses -- so the
        # original would drop out of the figure without leaving the disk.
        refuse(
            f"--include-baseline would append a second run to "
            f"{baseline_events[0].parent}, which already holds "
            f"{len(baseline_events)} event file(s): "
            f"{', '.join(path.name for path in baseline_events)}. Move that file "
            f"aside first, if reproducing the baseline is what you want"
        )

    runs: list[dict] = []
    for run in RUNS:
        label = run["label"]
        if args.include_baseline or label not in ALREADY_RUN:
            runs.append(run)
        elif baseline_events:
            print(
                f"Skipping {label!r}: its events are already in "
                f"{output_dir / 'tensorboard' / label}. Pass --include-baseline "
                f"to reproduce it."
            )
        else:
            # The skip is earned by there being a record to preserve. Without
            # one the reference point is missing, so this run supplies it.
            print(
                f"Running {label!r} after all: there are no events in "
                f"{output_dir / 'tensorboard' / label} to preserve."
            )
            runs.append(run)

    problems = [
        problem
        for run in runs
        if (problem := root_problem(run, sizes[run["label"]], shared_size)) is not None
    ]
    if problems:
        refuse(
            "these configs do not match their corpus root, so nothing was spawned:"
            "\n" + "\n".join(f"  - {problem}" for problem in problems)
        )

    if args.dry_run:
        for run in runs:
            label = run["label"]
            print(f"\n=== {label} (dry run, not spawned) ===")
            print(" ".join(build_argv(label)))
            env = build_env(run)
            print(f"FEMTOCHAT_INPUT_DIR={env['FEMTOCHAT_INPUT_DIR']}")
            # Printed so its absence is visible rather than assumed: the label
            # already sends this run to its own tensorboard directory.
            print(f"FEMTOCHAT_OUTPUT_DIR={env.get('FEMTOCHAT_OUTPUT_DIR', '<unset>')}")
            # The parent root and the DATA_DIR train.py derives from it, since
            # the second is the path a wrong first one corrupts.
            print(f"input root:  {run['input_dir']}")
            print(f"corpus:      {run['input_dir'] / 'TinyStories'}")
            print(f"writes:      {output_dir / 'tensorboard' / label}")
            print(f"checkpoint:  {output_dir / f'{label}.pt'}")
        return

    print(f"Running {len(runs)} configs: {', '.join(run['label'] for run in runs)}")

    results: list[tuple[str, bool]] = []
    for run in runs:
        label = run["label"]
        argv = build_argv(label)
        print(f"\n=== {label} ===")
        print(" ".join(argv))
        # A failure stops this run, not the sweep: the other two are
        # independent and the summary at the end names what was lost. Hence
        # check=False -- the return code is collected, not raised on.
        proc = subprocess.run(argv, env=build_env(run), check=False)
        ok = proc.returncode == 0
        results.append((label, ok))
        if not ok:
            print(f"!!! run {label!r} failed with exit code {proc.returncode}, continuing")

    print("\n=== sweep summary ===")
    for label, ok in results:
        print(f"{'OK  ' if ok else 'FAIL'}  {label}")

    num_failed = sum(1 for _, ok in results if not ok)
    if num_failed:
        print(f"\n{num_failed}/{len(results)} runs failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
