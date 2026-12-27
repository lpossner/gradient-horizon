"""Derive a model size, token count and vocabulary from a wall-clock budget."""

import argparse
from pathlib import Path
from typing import NamedTuple

from measure_throughput import (
    BATCH_SIZE,
    CTX_LEN,
    FIXED_DEPTH,
    N_HEADS,
    Shape,
    load_fit,
)

SCRIPT_DIR = Path(__file__).resolve().parent

# Chinchilla's headline heuristic: model size and training tokens should double
# together, so D = 20N and C = 6ND collapses to C = 120N^2.
CHINCHILLA_TOKENS_PER_PARAM = 20
CHINCHILLA_FLOP_COEFFICIENT = 6 * CHINCHILLA_TOKENS_PER_PARAM

# Tao et al., "Scaling Laws with Vocabulary", Approach 2:
# N_v^opt = N_v^0 * (N_nv / N_nv^0)^gamma.
TAO_GAMMA = 0.83
TAO_N_NV_0 = 33e6

# The paper states N_v^0 only inside a figure, so it is calibrated here from its
# validation point instead: N_nv = 2.87e9 with V_opt = 35_000 at d = 3072 gives
# N_v = 1.075e8, and Approach 2's own relation then places N_v^0 at
# 1.075e8 / (2.87e9 / 33e6)^0.83 = 2.64e6, i.e. V_opt ~ 5.2e3 at the reference
# model's assumed d = 512. Every assumption in that chain is in this comment
# because the number below is the derivation's softest input.
TAO_N_V_0 = 2.64e6

CORPUS_TRAIN_TOKENS = 42_810_972
TOKENS_PER_STEP = BATCH_SIZE * CTX_LEN


class Derivation(NamedTuple):
    flops: float
    params: int
    tokens: int
    steps: int
    epochs: float
    vocab_params: float
    non_vocab_params: float
    optimal_vocab: int


def solve_budget(fit, seconds: float) -> tuple[int, int, float]:
    """Solve the budget for the size it buys, in closed form.

    The FLOP count C = 6ND does not depend on the machine: D tokens cost 6ND
    whatever the clock. Wall clock does, because a step takes c*N^p seconds:

        t = (D / TOKENS_PER_STEP) * c * N^p,  and D = 20N

    so t = (20c / TOKENS_PER_STEP) * N^(p+1). With p at 0.47 rather than 1, time
    grows as N^1.47, which is the whole reason throughput has to be measured:
    assuming a constant FLOP/s rate would be assuming p = 1 and would overstate
    the size this budget buys.
    """
    params = (seconds * TOKENS_PER_STEP / (CHINCHILLA_TOKENS_PER_PARAM * fit.c)) ** (
        1 / (fit.p + 1)
    )
    tokens = CHINCHILLA_TOKENS_PER_PARAM * params
    flops = 6 * params * tokens
    return round(params), round(tokens), flops


def solve_vocab_params(n_total: int, n_v0: float) -> tuple[float, float]:
    """Iterate N_v = N_v^0 * ((N - N_v)/N_nv^0)^gamma to a fixed point.

    Seeded near zero rather than at N_v^0: with a large N_v^0 the seed alone can
    exceed the total parameter count, which makes the base of the power negative
    and the whole thing complex. The map's derivative here is about -0.1, so
    where it starts does not change where it lands.
    """
    n_v = 1.0
    for _ in range(200):
        base = (n_total - n_v) / TAO_N_NV_0
        # Failing loudly beats returning the seed and calling it an answer.
        assert base > 0, f"no fixed point below {n_total:,}: N_v reached {n_v:,.0f}"
        n_v = n_v0 * base**TAO_GAMMA
    return n_v, n_total - n_v


def pick_shape(n_non_vocab: float, n_heads: int, n_layers: int) -> Shape:
    """Search integer widths for the shape whose 12*L*d^2 is closest.

    Depth and head count are not searched: they are the family the throughput
    was measured on, and staying inside it is what keeps the fit's error at the
    ~5% it shows at this width rather than the ~10% it shows elsewhere.
    """
    best: tuple[float, int] | None = None
    for width in range(n_heads, 513, n_heads):
        error = abs(12 * n_layers * width * width - n_non_vocab) / n_non_vocab
        if best is None or error < best[0]:
            best = (error, width)
    assert best is not None, "no shape found"
    return Shape(emb_dim=best[1], n_heads=n_heads, n_layers=n_layers)


def derive(fit, hours: float) -> Derivation:
    params, tokens, flops = solve_budget(fit, hours * 3600)
    n_v, n_nv = solve_vocab_params(params, TAO_N_V_0)
    shape = pick_shape(n_nv, N_HEADS, FIXED_DEPTH)
    steps = round(tokens / TOKENS_PER_STEP)
    return Derivation(
        flops=flops,
        params=params,
        tokens=tokens,
        steps=steps,
        epochs=tokens / CORPUS_TRAIN_TOKENS,
        vocab_params=n_v,
        non_vocab_params=n_nv,
        optimal_vocab=round(n_v / shape.emb_dim),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hours",
        type=float,
        default=1.0,
        help="wall-clock budget for one training run",
    )
    args = parser.parse_args()

    # A budget of zero has no derivation, and a negative one has no meaning;
    # saying so beats returning a model of six parameters.
    if args.hours <= 0:
        parser.error(f"--hours must be positive, got {args.hours}")

    try:
        fit = load_fit()
    except FileNotFoundError:
        parser.error(
            "no throughput.json beside this script -- run measure_throughput.py first"
        )

    result = derive(fit, args.hours)

    print(f"throughput: seconds_per_step = {fit.c:.6e} * params^{fit.p:.4f}")
    print(f"budget: {args.hours} h\n")
    print(f"  flops            {result.flops:,.3e}")
    print(f"  parameters       {result.params:,.0f}")
    print(f"  tokens           {result.tokens:,.0f}")
    print(f"  steps at {TOKENS_PER_STEP:,} tokens/step   {result.steps:,}")
    print(f"  epochs over {CORPUS_TRAIN_TOKENS:,}   {result.epochs:.2f}")

    shape = pick_shape(result.non_vocab_params, N_HEADS, FIXED_DEPTH)
    achieved = 12 * shape.n_layers * shape.emb_dim**2
    print("\nvocabulary law")
    print(f"  N_v^opt          {result.vocab_params:,.0f} parameters")
    print(f"  N_nv             {result.non_vocab_params:,.0f} parameters")
    print(f"  V^opt at d={shape.emb_dim}     {result.optimal_vocab:,} tokens")
    print(
        f"  nearest shape    d={shape.emb_dim} L={shape.n_layers} gives "
        f"{achieved:,} non-vocabulary parameters, "
        f"{(achieved - result.non_vocab_params) / result.non_vocab_params * 100:+.2f}%"
    )

    # N_v^0 is calibrated rather than read off the paper, so the band matters
    # more than the point estimate.
    print("\n  V across N_v^0 x 0.5, x 1, x 2:")
    for scale in (0.5, 1.0, 2.0):
        n_v, _ = solve_vocab_params(result.params, TAO_N_V_0 * scale)
        print(
            f"    {scale:3.1f}x  N_v {n_v:>12,.0f}  V {round(n_v / shape.emb_dim):>7,}"
        )

    print(
        f"\nheld fixed across the two runs: d={shape.emb_dim} L={shape.n_layers} "
        f"n_heads={shape.n_heads} steps={result.steps:,}"
    )
    print("\nRunConfig lines for train.py:")
    for vocab in (1_000, 4_000):
        print(
            f"    RunConfig(vocab_size={vocab:,}, emb_dim={shape.emb_dim}, "
            f"n_heads={shape.n_heads}, n_layers={shape.n_layers}, steps={result.steps:,})"
        )


if __name__ == "__main__":
    main()
