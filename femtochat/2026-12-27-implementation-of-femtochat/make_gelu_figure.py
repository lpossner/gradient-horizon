"""Plot model.py's GELU activation to output/figures/gelu.png."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from model import GELU

# The dataviz reference palette, light mode, as in make_figures.py.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"

# Resolved from this script's own location, so it runs from anywhere.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
FIGURES_DIR = OUTPUT_DIR / "figures"


def main() -> None:
    # The module's own GELU rather than a re-typed formula, so the figure
    # cannot drift from the function train.py runs.
    x = torch.linspace(-5.0, 5.0, 1001)
    y = GELU()(x).numpy()

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    ax.set_title("GELU activation", color=INK, fontsize=11, pad=9)
    ax.set_xlabel("x", color=INK_2, fontsize=9)
    ax.set_ylabel("GELU(x)", color=INK_2, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)

    # The curve crosses zero, and without this line the y axis reads as if it
    # started there.
    ax.axhline(0.0, color=AXIS, linewidth=1.0)
    ax.plot(x, y, color=BLUE, linewidth=1.7, solid_capstyle="round")

    # The dip is the one feature of the curve a reader cannot read off the
    # axes, so it is the one point labelled.
    index = int(y.argmin())
    trough = (float(x[index]), float(y[index]))
    ax.plot(
        *trough,
        marker="o",
        color=BLUE,
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
    )
    ax.annotate(
        f"minimum {trough[1]:.2f} at x = {trough[0]:.2f}",
        xy=trough,
        xytext=(trough[0] + 0.5, trough[1] - 0.3),
        color=INK_2,
        fontsize=8.5,
        arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 1.0},
    )

    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(FIGURES_DIR / "gelu.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
