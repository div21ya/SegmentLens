import random

from segmentlens.statistics import wilson_interval


def test_wilson_interval_is_bounded_and_contains_observed_rate() -> None:
    rng = random.Random(2026)
    for _ in range(500):
        trials = rng.randint(1, 10_000)
        successes = rng.randint(0, trials)
        interval = wilson_interval(successes, trials)
        assert 0 <= interval.lower <= successes / trials <= interval.upper <= 1


def test_wilson_empirical_coverage_is_close_to_nominal() -> None:
    rng = random.Random(2026)
    true_rate, trials, repeats = 0.8, 30, 2_000
    covered = 0
    for _ in range(repeats):
        successes = sum(rng.random() < true_rate for _ in range(trials))
        interval = wilson_interval(successes, trials)
        covered += interval.lower <= true_rate <= interval.upper
    assert 0.92 <= covered / repeats <= 0.98
