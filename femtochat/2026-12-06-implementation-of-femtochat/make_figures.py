"""Render the toy model's loss curve from the TensorBoard event files.

train.py writes every run into output/tensorboard/ directly, so there is one
directory to read and nothing to select between -- but it has to hold exactly
one run, since two would be merged into a single misleading curve.
"""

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
    os.makedirs(FIGURES_DIR, exist_ok=True)
    # SummaryWriter appends a new event file per run rather than overwriting
    # one, and EventAccumulator merges every file in the directory -- so two
    # runs here would be plotted as a single curve whose steps repeat and run
    # backwards. A fresh clone has none at all. Neither is something to plot,
    # and neither fails on its own.
    events = sorted(TB.glob("events.out.tfevents.*"))
    if not events:
        raise FileNotFoundError(f"no events in {TB}, run train.py first")
    if len(events) > 1:
        raise ValueError(
            f"{len(events)} runs in {TB}, which would be plotted as one merged "
            "curve. Delete all but the one you want to plot:\n  "
            + "\n  ".join(path.name for path in events)
        )
    data = load(TB)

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
    print(f"read {TB}")


if __name__ == "__main__":
    main()
    print(f"figures written to {FIGURES_DIR}")
