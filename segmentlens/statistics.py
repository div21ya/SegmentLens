from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

from scipy.stats import binomtest

from .models import Interval


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> Interval:
    if not 0 <= successes <= trials or trials < 1:
        raise ValueError("successes must be between zero and trials; trials must be positive")
    p = successes / trials
    z2 = z * z
    denominator = 1 + z2 / trials
    centre = (p + z2 / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials)) / denominator
    return Interval(max(0.0, centre - half), min(1.0, centre + half))


def exact_mcnemar_p_value(old_correct: Sequence[bool], new_correct: Sequence[bool]) -> float:
    if len(old_correct) != len(new_correct):
        raise ValueError("paired outcomes must have equal length")
    old_right_new_wrong = sum(old and not new for old, new in zip(old_correct, new_correct))
    old_wrong_new_right = sum(not old and new for old, new in zip(old_correct, new_correct))
    discordant = old_right_new_wrong + old_wrong_new_right
    if discordant == 0:
        return 1.0
    return float(binomtest(old_right_new_wrong, discordant, 0.5, alternative="two-sided").pvalue)


def binomial_lower_tail(successes: int, trials: int, probability: float) -> float:
    """P[X <= successes] for X~Binomial(trials, probability)."""
    if not 0 <= successes <= trials or not 0 <= probability <= 1:
        raise ValueError("invalid binomial inputs")
    # scipy evaluates the binomial CDF stably, even for the 10k+ row real audit sets.
    return float(binomtest(successes, trials, probability, alternative="less").pvalue)


def paired_bootstrap_interval(
    items: Sequence[object],
    baseline_metric: Callable[[Sequence[object]], float],
    candidate_metric: Callable[[Sequence[object]], float],
    samples: int,
    seed: int,
) -> Interval:
    if not items:
        return Interval(0.0, 0.0)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(samples):
        draw = [items[rng.randrange(len(items))] for _ in items]
        deltas.append(candidate_metric(draw) - baseline_metric(draw))
    deltas.sort()
    return Interval(_quantile(deltas, 0.025), _quantile(deltas, 0.975))


def bootstrap_interval(
    items: Sequence[object], metric: Callable[[Sequence[object]], float], samples: int, seed: int
) -> Interval:
    """Percentile bootstrap interval for one metric evaluated on examples."""
    if not items:
        return Interval(0.0, 0.0)
    rng = random.Random(seed)
    estimates = [metric([items[rng.randrange(len(items))] for _ in items]) for _ in range(samples)]
    estimates.sort()
    return Interval(_quantile(estimates, 0.025), _quantile(estimates, 0.975))


def _quantile(values: Sequence[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (position - low)


def adjust_p_values(p_values: Sequence[float], method: str) -> list[float]:
    if any(not 0 <= value <= 1 for value in p_values):
        raise ValueError("p-values must be between zero and one")
    count = len(p_values)
    if count == 0:
        return []
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [0.0] * count
    if method == "holm":
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, min(1.0, (count - rank) * p_values[index]))
            adjusted[index] = running
    elif method in {"bh", "by"}:
        factor = sum(1 / i for i in range(1, count + 1)) if method == "by" else 1.0
        running = 1.0
        for rank in range(count - 1, -1, -1):
            index = order[rank]
            running = min(running, min(1.0, factor * count * p_values[index] / (rank + 1)))
            adjusted[index] = running
    else:
        raise ValueError("unknown correction method")
    return adjusted
