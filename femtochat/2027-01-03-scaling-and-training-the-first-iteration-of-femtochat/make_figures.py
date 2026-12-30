"""Render the throughput fit and the twenty timing points behind it."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

# The dataviz reference palette, light mode.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
RED = "#e34948"

# Resolved from this script's own location, so it runs from anywhere: reads the
# sweep's timings from throughput.json and writes to output/figures/.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("FEMTOCHAT_OUTPUT_DIR", SCRIPT_DIR / "output"))
FIT_PATH = SCRIPT_DIR / "throughput.json"
FIGURES_DIR = OUTPUT_DIR / "figures"

# The band the fit is worth: the residuals cluster by width and reach 10.5%,
# so a wall-clock prediction from it carries about this much either way.
BAND = 0.10

# The run the post ends on, `scaling-620k` in the training post's train.py: its
# shape is d=256, L=8 and it averaged 13,274 s of logged wall time over 16,131
# steps, read from output/tensorboard/scaling-620k. The fit was drawn from
# depth-6 models, so this point has two things the fit cannot see.
RUN_PARAMS = 6_607_360
RUN_SECONDS_PER_STEP = 0.8231


def load() -> tuple[float, float, list[dict], list[dict]]:
    """The fit's coefficients, its twenty measured points and their allocations.

    `points` and `allocations` are parallel and both twenty long; the checks are
    what keeps that true if the sweep is ever re-run.
    """
    sweep = json.loads(FIT_PATH.read_text())
    allocations, points = sweep["allocations"], sweep["points"]
    if len(allocations) != len(points):
        raise ValueError(
            f"{FIT_PATH} holds {len(allocations)} allocations and "
            f"{len(points)} measurements, which are timed one for one"
        )
    for allocation, point in zip(allocations, points):
        if allocation["params"] != point["params"]:
            raise ValueError(
                f"{FIT_PATH}'s allocations and points are no longer in the same "
                f"order: {allocation['params']} against {point['params']}"
            )
    return sweep["c"], sweep["p"], points, allocations


def step_time(params: float, c: float, p: float) -> float:
    """The fit: seconds per step for a model of this many parameters."""
    return c * params**p


def style(ax: Axes, title: str) -> None:
    ax.set_title(title, color=INK, fontsize=11, pad=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)


def fit_fig() -> None:
    """Step time against parameters, log-log, with the fit through the points."""
    c, p, points, allocations = load()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    style(ax, "Step time against the number of parameters")
    ax.set_xscale("log")
    ax.set_yscale("log")

    # The line stops at the run's own size: that is the far end the derivation
    # uses, and drawing it further would show an extrapolation nothing reads.
    lo, hi = 700_000, RUN_PARAMS
    line_x = [lo * (hi / lo) ** (i / 200) for i in range(201)]
    line_y = [step_time(n, c, p) for n in line_x]
    ax.fill_between(
        line_x,
        [y * (1 - BAND) for y in line_y],
        [y * (1 + BAND) for y in line_y],
        color=BLUE,
        alpha=0.12,
        linewidth=0,
        zorder=1,
        label=f"the fit, ±{BAND:.0%}",
    )
    ax.plot(
        line_x,
        line_y,
        color=BLUE,
        linewidth=1.7,
        zorder=3,
        label=f"fit  {c:.2e} · N^{p:.4f}",
    )

    widths = sorted({(a["params"], a["emb_dim"]) for a in allocations})
    ax.set_xticks([n for n, _ in widths])
    ax.set_xticklabels([f"d={d}\n{n / 1e6:.2f}M" for n, d in widths])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.scatter(
        [pt["params"] for pt in points],
        [pt["seconds_per_step"] for pt in points],
        s=34,
        facecolor=INK_2,
        edgecolor=SURFACE,
        linewidth=0.7,
        zorder=4,
        label=f"measured, {len(points)} points",
    )
    ax.scatter(
        [RUN_PARAMS],
        [RUN_SECONDS_PER_STEP],
        s=70,
        facecolor=RED,
        edgecolor=SURFACE,
        linewidth=1.0,
        zorder=5,
        label="the run this post ends on",
    )
    over = RUN_SECONDS_PER_STEP / step_time(RUN_PARAMS, c, p) - 1
    ax.annotate(
        f"d=256, L=8\n{RUN_SECONDS_PER_STEP:.2f} s/step, {over:+.0%}",
        xy=(RUN_PARAMS, RUN_SECONDS_PER_STEP),
        xytext=(11, 0),
        textcoords="offset points",
        color=INK_2,
        fontsize=8,
        va="center",
        ha="left",
    )

    ax.set_xlabel("parameters", color=INK_2, fontsize=9)
    ax.set_ylabel("seconds per step", color=INK_2, fontsize=9)
    ax.set_xlim(lo, hi * 1.55)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.02, 0.955),
        frameon=False,
        fontsize=8.5,
        ncol=2,
        labelcolor=INK_2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.81])

    fig.savefig(FIGURES_DIR / "time-vs-n.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"read {FIT_PATH}")
    print(f"  fit     {c:.6e} * N^{p:.4f}, drawn over {lo:,.0f} to {hi:,.0f} parameters")
    print(f"  points  {len(points)} measured, {points[0]['params']:,} to "
          f"{max(pt['params'] for pt in points):,} parameters")
    print(f"  run     {RUN_PARAMS:,} at {RUN_SECONDS_PER_STEP:.4f} s/step, "
          f"{over:+.1%} over the fit's {step_time(RUN_PARAMS, c, p):.4f}")


def main() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fit_fig()
    print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
