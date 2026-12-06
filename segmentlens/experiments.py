"""Reproducible fault-injection experiments for measuring gate power and false alarms."""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

from .audit import run_audit
from .models import Prediction
from .policy import Policy
from .statistics import wilson_interval


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    sample_size: int
    fault_fraction: float
    repetitions: int
    blocks: int

    @property
    def rate(self) -> float:
        return self.blocks / self.repetitions

    @property
    def rate_ci(self):
        """95% Wilson interval for the estimated power or false-alarm rate."""
        return wilson_interval(self.blocks, self.repetitions)


def inject_recall_regression(
    predictions: list[Prediction], label: str, fraction: float, seed: int
) -> list[Prediction]:
    """Flip a known share of currently correct candidate predictions for one true class.

    Labels and baseline predictions remain untouched, so this represents a controlled
    candidate-model regression rather than a data mutation.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between zero and one")
    eligible = [index for index, p in enumerate(predictions) if p.truth == label and p.candidate == label]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    count = round(len(eligible) * fraction)
    alternatives = sorted({p.truth for p in predictions if p.truth != label})
    if count and not alternatives:
        raise ValueError("fault injection needs at least two labels")
    mutated = list(predictions)
    for index in eligible[:count]:
        mutated[index] = replace(mutated[index], candidate=alternatives[0])
    return mutated


def estimate_detection_rate(
    predictions: list[Prediction], policy: Policy, label: str, fraction: float, repetitions: int = 200
) -> float:
    detections = 0
    for seed in range(repetitions):
        data = inject_recall_regression(predictions, label, fraction, policy.random_seed + seed) if fraction else predictions
        result = run_audit(data, policy)
        detections += result.verdict == "FAIL"
    return detections / repetitions


def run_power_experiment(
    predictions: list[Prediction], policy: Policy, label: str, sample_sizes: list[int],
    fault_fractions: list[float], repetitions: int = 100, bootstrap_samples: int = 200,
) -> list[ExperimentResult]:
    """Estimate clean-run false alarms (fault=0) and injected-fault detection power.

    Each replication is a different without-replacement sample of real held-out
    examples. The baseline is copied into candidate for a clean control, then a
    known fraction of real candidate predictions is degraded for fault conditions.
    """
    if any(size > len(predictions) or size < 2 for size in sample_sizes):
        raise ValueError("sample sizes must be between two and the available row count")
    results: list[ExperimentResult] = []
    experiment_policy = replace(policy, bootstrap_samples=bootstrap_samples)
    for sample_size in sample_sizes:
        for fault_fraction in fault_fractions:
            blocks = 0
            for repetition in range(repetitions):
                rng = random.Random(policy.random_seed + repetition + sample_size * 10_000)
                subset = rng.sample(predictions, sample_size)
                control = [replace(row, candidate=row.baseline) for row in subset]
                audited = inject_recall_regression(control, label, fault_fraction,
                                                   policy.random_seed + repetition) if fault_fraction else control
                blocks += run_audit(audited, experiment_policy).verdict == "FAIL"
            results.append(ExperimentResult(sample_size, fault_fraction, repetitions, blocks))
    return results
