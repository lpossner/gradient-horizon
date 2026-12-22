"""Run every config of the vocabulary/capacity ablation as its own process.

Launch it with the project venv -- the runs are spawned with
`sys.executable`, so whichever interpreter starts this script is the one that
trains:

    femtochat/.venv/bin/python femtochat/2026-12-06-implementation-of-femtochat/sweep.py

`--dry-run` prints each run's argv and resolved environment and spawns
nothing; that is the cheap check on the corpus roots below.
"""

import argparse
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

# V=1000 and V=4000 cannot share bins, so each vocabulary gets its own root.
# FEMTOCHAT_INPUT_DIR is the PARENT of TinyStories -- train.py appends the name.
RUNS: list[dict] = [
    {"label": "baseline", "input_dir": INPUT_ROOT},
    {"label": "vocab", "input_dir": INPUT_ROOT / "v4000"},
    {"label": "params", "input_dir": INPUT_ROOT},
    {"label": "both", "input_dir": INPUT_ROOT / "v4000"},
]

# One run of the trainer with no flag, back when that was the only way to
# start it, is the baseline the other three are measured against. Its events
# were moved to output/tensorboard/baseline/ and are the only record of that
# run -- MPS is not bit-reproducible, so a rerun is a different run. Skip it
# by default rather than spend ten minutes and a fresh event file on it.
ALREADY_RUN = frozenset({"baseline"})


def build_env(run: dict) -> dict[str, str]:
    input_dir = run["input_dir"]
    # Absolute and one level above the corpus: train.py feeds this straight
    # into Path() without resolving it, so a relative value would resolve
    # against the caller's cwd, and a root one level off would put the V=4000
    # bins where the V=1000 baseline's already are. Neither fails loudly, so
    # the check is here, where every spawn and the dry run both pass.
    assert input_dir.is_absolute(), (
        f"{run['label']}: input_dir must be absolute, got {input_dir!r}"
    )
    env = os.environ.copy()
    env["FEMTOCHAT_INPUT_DIR"] = str(input_dir)
    # FEMTOCHAT_OUTPUT_DIR is deliberately left alone. The label already
    # separates the runs -- train.py writes output/tensorboard/<label>/ and
    # output/<label>.pt -- and the figures stay where git tracks them.
    return env


def build_argv(label: str) -> list[str]:
    return [sys.executable, str(TRAIN_SCRIPT), "--config", label]


def select_runs(include_baseline: bool) -> list[dict]:
    if include_baseline:
        return list(RUNS)
    return [run for run in RUNS if run["label"] not in ALREADY_RUN]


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
    sys.stdout.reconfigure(line_buffering=True)

    args = parse_args()
    runs = select_runs(args.include_baseline)
    selected = {run["label"] for run in runs}

    for run in RUNS:
        label = run["label"]
        if label not in selected:
            print(
                f"Skipping {label!r}: already run, its events are in "
                f"{OUTPUT_DIR / 'tensorboard' / label}. "
                f"Pass --include-baseline to run it again."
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
            # Names the parent root and the DATA_DIR train.py derives from it,
            # since the second is the path a wrong first one corrupts.
            print(f"input root:  {run['input_dir']}")
            print(f"corpus:      {run['input_dir'] / 'TinyStories'}")
            print(f"writes:      {OUTPUT_DIR / 'tensorboard' / label}")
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
