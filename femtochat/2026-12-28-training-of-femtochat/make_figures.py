"""Render the toy model's loss curves from the TensorBoard event files."""

import argparse
import os
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from train import CONFIGS

# The dataviz reference palette, light mode.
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

# Resolved from this script's own location, so it runs from anywhere: reads the
# event files from output/ and writes the plots to output/figures/.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
TB = OUTPUT_DIR / "tensorboard"
FIGURES_DIR = OUTPUT_DIR / "figures"


class Run(NamedTuple):
    """Where one run's events live and the colour it draws in."""

    directory: str
    color: str


# Every run train.py can produce, so a config cannot exist in one file and not
# the other. Which figure a run belongs to is a separate question, answered by
# the two groups below.
RUNS: dict[str, Run] = {
    "baseline": Run("baseline", BLUE),
    "vocab": Run("vocab", AQUA),
    "params": Run("params", VIOLET),
    "both": Run("both", RED),
    "scaling-v1000": Run("scaling-v1000", AQUA),
    "scaling-v4000": Run("scaling-v4000", VIOLET),
    "scaling-530k": Run("scaling-530k", RED),
    "scaling-620k": Run("scaling-620k", BLUE),
}

# RUNS and train.CONFIGS are two literals naming the same run set, so assert
# they agree at import: a config in one alone is otherwise accepted by
# `train.py --config` and silently missing from the figures, or vice versa.
assert set(RUNS) == set(CONFIGS), (
    "make_figures.RUNS and train.CONFIGS disagree: "
    f"only in RUNS: {sorted(set(RUNS) - set(CONFIGS))}; "
    f"only in CONFIGS: {sorted(set(CONFIGS) - set(RUNS))}"
)

# The four ablation runs, and the three scaling runs the post plots. Groups
# rather than one list because ablation_fig() draws the whole set it is given:
# adding a run to RUNS alone would put three more curves on a published figure.
ABLATION_RUNS: tuple[str, ...] = ("baseline", "vocab", "params", "both")
SCALING_RUNS: tuple[str, ...] = (
    "scaling-v1000",
    "scaling-530k",
    "scaling-620k",
)

# Trained, recorded and in neither figure: the scaling post holds the
# vocabulary fixed, so its V=4000 arm has nothing to be drawn against.
UNPLOTTED_RUNS: tuple[str, ...] = ("scaling-v4000",)

assert set(ABLATION_RUNS) | set(SCALING_RUNS) | set(UNPLOTTED_RUNS) == set(RUNS), (
    "a run belongs to no figure: "
    f"{sorted(set(RUNS) - set(ABLATION_RUNS) - set(SCALING_RUNS) - set(UNPLOTTED_RUNS))}"
)
assert not set(ABLATION_RUNS) & set(SCALING_RUNS), (
    f"a run belongs to two figures: {sorted(set(ABLATION_RUNS) & set(SCALING_RUNS))}"
)
assert not set(UNPLOTTED_RUNS) & (set(ABLATION_RUNS) | set(SCALING_RUNS)), (
    f"a run is both plotted and unplotted: "
    f"{sorted(set(UNPLOTTED_RUNS) & (set(ABLATION_RUNS) | set(SCALING_RUNS)))}"
)


def load(label: str) -> dict[str, tuple[list[int], list[float]]]:
    """Every scalar tag in one run, as step/value lists."""
    path = TB / RUNS[label].directory
    # SummaryWriter appends rather than overwrites, and EventAccumulator merges
    # every file in the directory, so two runs here would be plotted as a single
    # curve whose steps repeat and run backwards.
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


def style(ax: Axes, title: str) -> None:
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


def finish(fig: Figure, series_count: int) -> None:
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


def panel(ax: Axes, title: str, log: bool = False, val: bool = False) -> None:
    style(ax, title)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(
        ("validation loss" if val else title.split(" (")[0].lower()),
        color=INK_2,
        fontsize=9,
    )


def label_ends(ax: Axes, entries: list[tuple[str, int, float, str]]) -> None:
    """Name each curve's final value at its own end, in its own colour.

    Curves that converge on the same plateau would overprint their labels, so
    each is pushed up in data space until it clears the one below.
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * 0.05
    placed = []
    for label, x, y, color in sorted(entries, key=lambda entry: entry[2]):
        top = y
        # A monotonic pass rather than a while loop, since comparing a
        # subtracted difference to gap can round and never settle.
        for previous in placed:
            top = max(top, previous + gap)
        placed.append(top)
        ax.text(
            x, top, f" {label} {y:.2f}", color=color, fontsize=8, va="center", ha="left"
        )
    ax.set_xlim(x0, x1 + (x1 - x0) * 0.18)
    ax.set_ylim(y0, max(y1, placed[-1] + gap * 0.6))


def loss_fig(label: str) -> None:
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


def comparison_fig(labels: tuple[str, ...], title: str, path: Path) -> None:
    """Several runs' validation loss on one linear axis, in the given order."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    panel(ax, title, val=True)
    entries = []
    for label in labels:
        run = RUNS[label]
        steps, vals = load(label)["val/loss"]
        ax.plot(
            steps,
            vals,
            color=run.color,
            linewidth=1.7,
            label=label,
            solid_capstyle="round",
        )
        entries.append((label, steps[-1], vals[-1], run.color))
    label_ends(ax, entries)
    finish(fig, len(labels))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"read {len(labels)} runs under {TB}: " + ", ".join(labels))


def ablation_fig() -> None:
    """The published four-run comparison."""
    comparison_fig(ABLATION_RUNS, "Validation loss", FIGURES_DIR / "ablation.png")


def scaling_fig() -> None:
    """The three V=1000 configs: the one-hour run, then the two larger ones.

    A separate file from loss.png, which is published with the baseline curve.
    """
    comparison_fig(SCALING_RUNS, "Validation loss", FIGURES_DIR / "scaling.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the toy model's loss curves.")
    parser.add_argument(
        "--run",
        choices=list(RUNS),
        default=None,
        help="run to write to figures/loss.png; with no flags at all this is 'scaling-620k'",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="draw the all-runs comparison to figures/ablation.png; alone, it writes only that figure",
    )
    parser.add_argument(
        "--scaling",
        action="store_true",
        help="draw the three plotted configs to figures/scaling.png; alone, it writes only that figure",
    )
    args = parser.parse_args()

    # The single-run curve is the one the post and assets/ reference under the
    # name loss.png, so it always writes there -- and with no flags it is the
    # run the scaling post ends on, which is the curve it publishes. With no
    # flags at all, both figures are produced; any flag narrows that to what was
    # asked for, so naming one figure never silently rewrites another.
    flagged = args.ablation or args.scaling or args.run is not None
    write_loss = args.run is not None or not flagged
    write_ablation = args.ablation or not flagged
    write_scaling = args.scaling

    os.makedirs(FIGURES_DIR, exist_ok=True)
    if write_loss:
        loss_fig(args.run or "scaling-620k")
    if write_ablation:
        ablation_fig()
    if write_scaling:
        scaling_fig()

    print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
