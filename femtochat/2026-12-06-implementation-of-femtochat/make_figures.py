"""Render the toy model's loss curve from one run's TensorBoard event files.

Usage: make_figures.py [run]

`run` is a run directory under output/tensorboard/ (a bare name like
run-20261221-152830, or a path). With no argument the newest run is plotted.
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- design tokens (dataviz reference palette, light mode) --------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
RED = "#e34948"

# Resolved from this script's own location, so it runs from anywhere: reads
# the event files from output/ and writes the plots to output/figures/.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
TB = OUTPUT_DIR / "tensorboard"
FIGURES_DIR = OUTPUT_DIR / "figures"


def resolve_run(arg: str | None) -> Path:
    """The run directory to plot.

    train.py gives every invocation its own run-<timestamp>/ subdirectory, so
    one directory is exactly one run and pointing the EventAccumulator at it
    cannot merge two. With no argument, take the newest run.

    Newest is by directory name, not mtime: the name *is* the timestamp, so
    it still orders correctly after the tree has been copied or restored,
    whereas every directory created in one batch shares an mtime.
    """
    if arg is None:
        # glob (not iterdir) so a missing tensorboard/ is the same clear error
        # as an empty one rather than a bare "no such file or directory".
        runs = [path for path in TB.glob("*/") if path.is_dir()]
        if not runs:
            raise FileNotFoundError(f"no runs in {TB}")
        return max(runs, key=lambda path: path.name)

    # A bare run name is relative to tensorboard/; a path that exists is taken
    # as given, so both `make_figures.py run-20261221-152830` and a full path
    # work.
    path = Path(arg)
    if not path.is_dir():
        path = TB / path
    if not path.is_dir():
        raise FileNotFoundError(f"no such run: {path}")
    return path


def load(path: Path) -> dict:
    """Every scalar tag in one run, as step/value lists."""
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


def main():
    parser = argparse.ArgumentParser(
        description="Render one run's loss curve from its TensorBoard events."
    )
    parser.add_argument(
        "run",
        nargs="?",
        help="run directory under output/tensorboard/ (default: the newest)",
    )
    args = parser.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    run_dir = resolve_run(args.run)
    data = load(run_dir)

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    panel(ax, "Loss")
    for tag, label, color, markers in (
        ("train/loss", "train", BLUE, False),
        ("val/loss", "validation", RED, True),
    ):
        steps, vals = data[tag]
        ax.plot(
            steps,
            vals,
            color=color,
            linewidth=1.7,
            label=label,
            marker="o" if markers else None,
            markersize=3.5,
            solid_capstyle="round",
        )
    finish(fig, 2)
    fig.savefig(FIGURES_DIR / "loss.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"read {run_dir.name}")


if __name__ == "__main__":
    main()
    print(f"figures written to {FIGURES_DIR}")
