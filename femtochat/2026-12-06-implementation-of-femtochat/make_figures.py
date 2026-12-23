"""Render the toy model's loss curves from the TensorBoard event files.

train.py writes each run of the vocabulary/capacity ablation into its own
directory, output/tensorboard/<label>/, so a run is selected by label rather
than there being a single directory to read. Each of those directories must
still hold exactly one run, since two would be merged into a single misleading
curve whose steps repeat and run backwards.
"""

import argparse
import os
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from train import CONFIGS

# --- design tokens (dataviz reference palette, light mode) --------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
AQUA = "#1baf7a"
VIOLET = "#4a3aa7"
RED = "#e34948"

# Resolved from this script's own location, so it runs from anywhere: reads
# the event files from output/ and writes the plots to output/figures/.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
TB = OUTPUT_DIR / "tensorboard"
FIGURES_DIR = OUTPUT_DIR / "figures"


class Run(NamedTuple):
    """Where one run's events live and the colour it draws in."""

    directory: str
    color: str


# One ordered structure per train.CONFIGS key: label -> event subdirectory
# under TB plus the colour that label draws in. It is the single source for
# --run's choices, load()'s directory and the ablation figure's drawing order,
# so a run cannot be accepted by --run while being silently dropped from the
# comparison, and the four curves keep the same colour between redraws.
RUNS: dict[str, Run] = {
    "baseline": Run("baseline", BLUE),
    "vocab": Run("vocab", AQUA),
    "params": Run("params", VIOLET),
    "both": Run("both", RED),
}

# RUNS and train.CONFIGS are two literals naming the same run set, so assert
# they agree at import: a config added to one alone is otherwise accepted by
# `train.py --config` and silently missing from the figures, or vice versa.
# Comparing the key sets (rather than rebuilding RUNS from CONFIGS) keeps the
# per-run directory and colour, which train.py has no reason to know.
assert set(RUNS) == set(CONFIGS), (
    "make_figures.RUNS and train.CONFIGS disagree: "
    f"only in RUNS: {sorted(set(RUNS) - set(CONFIGS))}; "
    f"only in CONFIGS: {sorted(set(CONFIGS) - set(RUNS))}"
)


def load(label: str) -> dict:
    """Every scalar tag in one run, as step/value lists."""
    path = TB / RUNS[label].directory
    # SummaryWriter appends a new event file per run rather than overwriting
    # one, and EventAccumulator merges every file in the directory -- so two
    # runs here would be plotted as a single curve whose steps repeat and run
    # backwards. A directory with none is a run that has not happened yet.
    # Neither is something to plot, and neither fails loudly on its own.
    events = sorted(path.glob("events.out.tfevents.*"))
    if not events:
        raise FileNotFoundError(
            f"no event files for run '{label}' in {path}; "
            f"create them with train.py --config {label}"
        )
    if len(events) > 1:
        raise ValueError(
            f"{len(events)} event files for run '{label}' in {path}, which would "
            "be plotted as one merged curve. Delete all but the one you want to "
            "plot:\n  " + "\n  ".join(p.name for p in events)
        )
    ea = EventAccumulator(str(path), size_guidance={"scalars": 100000})
    ea.Reload()
    return {
        tag: ([e.step for e in ea.Scalars(tag)], [e.value for e in ea.Scalars(tag)])
        for tag in ea.Tags()["scalars"]
    }


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=11, pad=9)
    ax.set_xlabel("step", color=INK_2, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)


def finish(fig, series_count):
    """Title row + one legend row under it, then trim the layout."""
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.02, 0.925),
        frameon=False,
        fontsize=8.5,
        ncol=min(series_count, 6),
        labelcolor=INK_2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.86])


def panel(ax, title, log=False, val=False):
    style(ax, title)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(("validation loss" if val else title.split(" (")[0].lower()), color=INK_2, fontsize=9)


def label_ends(ax, entries):
    """Name each curve's final value at its own end, in its own colour.

    A label sits at the x its curve actually reached, so a run stopped early is
    not given the value it never got to. Curves that converge on the same
    plateau would overprint their labels, so each is pushed up in data space
    until it clears the one below; the x-limit is widened to make room.
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * 0.05
    placed = []
    for label, x, y, color in sorted(entries, key=lambda entry: entry[2]):
        top = y
        # Walk the already-placed labels: each one pushes this label up just
        # enough to clear it. A monotonic pass rather than a while loop, since
        # comparing a subtracted difference to gap can round and never settle.
        for previous in placed:
            if top < previous + gap:
                top = previous + gap
        placed.append(top)
        ax.text(x, top, f" {label} {y:.2f}", color=color, fontsize=8, va="center", ha="left")
    ax.set_xlim(x0, x1 + (x1 - x0) * 0.18)
    ax.set_ylim(y0, max(y1, placed[-1] + gap * 0.6))


def loss_fig(label):
    """The published single-run curve: train and validation loss for one run."""
    data = load(label)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    panel(ax, "Loss")
    for tag, name, color, markers in (
        ("train/loss", "train", BLUE, False),
        ("val/loss", "validation", RED, True),
    ):
        steps, vals = data[tag]
        ax.plot(
            steps,
            vals,
            color=color,
            linewidth=1.7,
            label=name,
            marker="o" if markers else None,
            markersize=3.5,
            solid_capstyle="round",
        )
    finish(fig, 2)
    fig.savefig(FIGURES_DIR / "loss.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"read {TB / RUNS[label].directory}")


def ablation_fig():
    """Every run's validation loss on one linear axis, in RUNS order."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    panel(ax, "Validation loss", val=True)
    entries = []
    for label, run in RUNS.items():
        steps, vals = load(label)["val/loss"]
        ax.plot(steps, vals, color=run.color, linewidth=1.7, label=label, solid_capstyle="round")
        entries.append((label, steps[-1], vals[-1], run.color))
    label_ends(ax, entries)
    finish(fig, len(RUNS))
    fig.savefig(FIGURES_DIR / "ablation.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"read {len(RUNS)} runs under {TB}: " + ", ".join(RUNS))


def main():
    parser = argparse.ArgumentParser(description="Render the toy model's loss curves.")
    parser.add_argument(
        "--run",
        choices=list(RUNS),
        default=None,
        help="run to write to figures/loss.png; with no flags at all this is 'both'",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="draw the all-runs comparison to figures/ablation.png; alone, it writes only that figure",
    )
    args = parser.parse_args()

    # The single-run curve is the one the post and assets/ reference under the
    # name loss.png, so it always writes there. With no flags at all, both
    # figures are produced; --ablation on its own produces just the comparison.
    write_loss = args.run is not None or not args.ablation
    write_ablation = args.ablation or args.run is None

    os.makedirs(FIGURES_DIR, exist_ok=True)
    if write_loss:
        loss_fig(args.run or "both")
    if write_ablation:
        ablation_fig()


if __name__ == "__main__":
    main()
    print(f"figures written to {FIGURES_DIR}")
