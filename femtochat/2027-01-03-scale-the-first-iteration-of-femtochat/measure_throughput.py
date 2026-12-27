"""Time two allocations of each of ten compute budgets, and fit the result."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

# model.py lives with the implementation post, which documents the architecture
# these shapes instantiate. Scripts here are run by path, so the sibling folder
# has to go on sys.path before the import.
sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parent.parent
        / "2026-12-27-implementation-of-femtochat"
    ),
)
from model import GPT, GPTConfig

SCRIPT_DIR = Path(__file__).resolve().parent
FIT_PATH = SCRIPT_DIR / "throughput.json"

# The trainer's own geometry, so a measured step is a step it would take.
CTX_LEN = 128
BATCH_SIZE = 64
VOCAB_SIZE = 1_000
DROP_RATE = 0.1
TOKENS_PER_STEP = BATCH_SIZE * CTX_LEN

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Depth and head count are held fixed and only width varies. That is not
# tidiness: a first sweep that let depth vary too fitted a power law with a 26%
# worst residual, because (160, 6) at 2.04M parameters runs 42% slower per step
# than (192, 4) at 2.00M. Throughput is a function of shape as much as of size,
# and a fit over both measures neither.
FIXED_DEPTH = 6
N_HEADS = 4

# Ten budgets, each spent two ways: the narrow model of a pair trains on roughly
# twice the tokens of the wide one, for the same 6ND FLOPs. So a pair is the
# experiment -- equal compute, unequal wall clock -- and it is also where the
# twenty timing points come from.
#
# The widths bracket the derived target, and the floor of 20 steps is why the
# family stops at 256: a wider model cannot be given a timable number of steps
# at the smallest budget without abandoning equal FLOPs within the pair.
PAIRS: list[tuple[int, int]] = [(96, 128), (128, 192), (160, 224), (192, 256)]
NUM_BUDGETS = 10
MIN_STEPS = 20
WIDTHS: list[int] = sorted({width for pair in PAIRS for width in pair})


class Shape(NamedTuple):
    emb_dim: int
    n_heads: int
    n_layers: int


class Allocation(NamedTuple):
    """One way of spending one budget."""

    flops: float
    emb_dim: int
    params: int
    tokens: int
    steps: int
    predicted_seconds: float


class Point(NamedTuple):
    params: int
    seconds_per_step: float
    gflops: float
    residual: float


class Fit(NamedTuple):
    c: float
    p: float
    residuals: list[float]


def build(shape: Shape) -> GPT:
    config = GPTConfig(
        vocab_size=VOCAB_SIZE,
        ctx_len=CTX_LEN,
        emb_dim=shape.emb_dim,
        n_heads=shape.n_heads,
        n_layers=shape.n_layers,
        drop_rate=DROP_RATE,
    )
    return GPT(config).to(DEVICE)


def params_of(shape: Shape) -> int:
    torch.manual_seed(0)
    # numel() dedupes the weight-tied embedding, which state_dict() would not.
    return sum(p.numel() for p in build(shape).parameters())


def _batch() -> tuple[Tensor, Tensor]:
    x = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, CTX_LEN), device=DEVICE)
    return x, torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, CTX_LEN), device=DEVICE)


def _sync() -> None:
    if DEVICE.type == "mps":
        torch.mps.synchronize()


def schedule(fit: Fit, max_minutes: float) -> list[Allocation]:
    """Ten budgets, each spent two ways, cycling through the four width pairs."""
    narrowest, widest = WIDTHS[0], WIDTHS[-1]
    narrow_params = params_of(Shape(narrowest, N_HEADS, FIXED_DEPTH))
    seconds_per_step = fit.c * narrow_params**fit.p
    # The fit is in seconds per step; a budget is in FLOPs, so this is the one
    # place the two units meet.
    flops_per_second = 6 * narrow_params * TOKENS_PER_STEP / seconds_per_step

    # The smallest budget is the one at which the widest model still gets
    # MIN_STEPS; the largest is where the narrowest model takes --max-minutes.
    smallest = (
        MIN_STEPS * 6 * params_of(Shape(widest, N_HEADS, FIXED_DEPTH)) * TOKENS_PER_STEP
    )
    largest = max_minutes * 60 * flops_per_second
    ratio = (largest / smallest) ** (1 / (NUM_BUDGETS - 1))

    out = []
    for index in range(NUM_BUDGETS):
        flops = smallest * ratio**index
        for width in PAIRS[index % len(PAIRS)]:
            params = params_of(Shape(width, N_HEADS, FIXED_DEPTH))
            steps = max(MIN_STEPS, round(flops / (6 * params) / TOKENS_PER_STEP))
            out.append(
                Allocation(
                    flops=flops,
                    emb_dim=width,
                    params=params,
                    tokens=steps * TOKENS_PER_STEP,
                    steps=steps,
                    predicted_seconds=steps * fit.c * params**fit.p,
                )
            )
    return out


def time_allocation(allocation: Allocation, warmup: int, repeats: int) -> float:
    torch.manual_seed(0)
    shape = Shape(allocation.emb_dim, N_HEADS, FIXED_DEPTH)
    model = build(shape)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1
    )

    for _ in range(warmup):
        x, y = _batch()
        loss = torch.nn.functional.cross_entropy(
            model(x).view(-1, VOCAB_SIZE), y.view(-1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # The minimum over repeats, not the mean. Two runs of the earlier sweep
    # disagreed by 8.7% on the fitted exponent, and the drift was one-sided:
    # every source of interference on a shared GPU makes a step slower, never
    # faster, so the fastest observation is the least polluted one.
    best = float("inf")
    for _ in range(repeats):
        _sync()
        start = time.perf_counter()
        for _ in range(allocation.steps):
            x, y = _batch()
            loss = torch.nn.functional.cross_entropy(
                model(x).view(-1, VOCAB_SIZE), y.view(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        _sync()
        best = min(best, (time.perf_counter() - start) / allocation.steps)
    return best


def fit_power_law(points: list[Point]) -> Fit:
    params = np.log(np.array([p.params for p in points], dtype=float))
    seconds = np.log(np.array([p.seconds_per_step for p in points], dtype=float))
    p, log_c = np.polyfit(params, seconds, 1)
    c = float(np.exp(log_c))
    residuals = [
        (c * point.params**p - point.seconds_per_step) / point.seconds_per_step
        for point in points
    ]
    return Fit(c=c, p=float(p), residuals=residuals)


def load_fit() -> Fit:
    """The previous sweep's fit, used only to plan the schedule before measuring.

    Planning needs a rough seconds-per-step and nothing else, so a stale fit is
    fine here; the run replaces it with the twenty measured points.
    """
    saved = json.loads(FIT_PATH.read_text())
    return Fit(c=saved["c"], p=saved["p"], residuals=[])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=3.0,
        help="cap on the longest single run; sets the largest budget",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="timed blocks per allocation; the fastest is kept, see time_allocation",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print the schedule and its predicted cost without running it",
    )
    args = parser.parse_args()

    plan = schedule(load_fit(), args.max_minutes)
    total = sum(a.predicted_seconds for a in plan)
    print(
        f"{len(plan)} allocations across {NUM_BUDGETS} budgets on {DEVICE}; "
        f"predicted {total / 60:.1f} min\n"
    )
    print("      flops   d     params      tokens    steps   predicted")
    for allocation in plan:
        print(
            f"  {allocation.flops:9.2e}  {allocation.emb_dim:3d}  "
            f"{allocation.params:>10,}  {allocation.tokens:>10,}  "
            f"{allocation.steps:>7,}  {allocation.predicted_seconds:8.1f}s"
        )
    if args.plan:
        return

    print()
    points = []
    for allocation in plan:
        seconds_per_step = time_allocation(allocation, args.warmup, args.repeats)
        gflops = 6 * allocation.params * TOKENS_PER_STEP / seconds_per_step / 1e9
        points.append(Point(allocation.params, seconds_per_step, gflops, 0.0))
        actual = seconds_per_step * allocation.steps
        print(
            f"  {allocation.flops:9.2e}  d={allocation.emb_dim:3d}  "
            f"{allocation.params:>10,}  {actual:8.1f}s actual  "
            f"({actual / allocation.predicted_seconds:5.2f}x predicted)  "
            f"{gflops:6.1f} GFLOPS"
        )

    fit = fit_power_law(points)
    print("\nparams          ms/step   GFLOPS   residual")
    for point, residual in zip(points, fit.residuals, strict=True):
        print(
            f"{point.params:>12,}  {point.seconds_per_step * 1e3:8.1f}  "
            f"{point.gflops:7.1f}  {residual * 100:+7.2f}%"
        )
    print(f"\nfit: seconds_per_step = {fit.c:.6e} * params^{fit.p:.4f}")
    print(f"worst residual: {max(abs(r) for r in fit.residuals) * 100:.2f}%")

    FIT_PATH.write_text(
        json.dumps(
            {
                "c": fit.c,
                "p": fit.p,
                "points": [point._asdict() for point in points],
                "allocations": [allocation._asdict() for allocation in plan],
                "residuals": fit.residuals,
                "warmup": args.warmup,
                "repeats": args.repeats,
            },
            indent=2,
        )
    )
    print(f"wrote {FIT_PATH}")


if __name__ == "__main__":
    main()
