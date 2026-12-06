from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Prediction:
    """One paired prediction on a fixed evaluation example."""

    example_id: str
    truth: str
    baseline: str | None
    candidate: str
    segment: str | None = None
    confidence: float | None = None
    # `confidence` is always the probability assigned to `candidate`, not the
    # probability of one fixed binary class. That makes top-label calibration valid.


@dataclass(frozen=True, slots=True)
class Interval:
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    label: str
    support: int
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    precision_ci: Interval
    recall_ci: Interval


@dataclass(frozen=True, slots=True)
class Comparison:
    label: str
    support: int
    baseline_recall: float
    candidate_recall: float
    recall_delta: float
    delta_ci: Interval
    raw_p_value: float
    adjusted_p_value: float | None
    decision: str


@dataclass(frozen=True, slots=True)
class SliceFinding:
    label: str
    segment: str
    support: int
    candidate_recall: float
    recall_ci: Interval
    raw_p_value: float
    adjusted_p_value: float | None
    decision: str


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


@dataclass(frozen=True, slots=True)
class EvidenceNeed:
    """Targeted labels needed to resolve an uncertain policy rule."""

    label: str
    metric: str
    current_support: int
    threshold: float
    estimate: float
    interval: Interval
    additional_examples: int
    priority: float
    rationale: str
