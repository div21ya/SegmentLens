from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from statistics import mean

from .models import (
    CalibrationBin,
    ClassMetrics,
    Comparison,
    EvidenceNeed,
    Interval,
    Prediction,
    SliceFinding,
)
from .policy import Policy
from .statistics import (
    adjust_p_values,
    binomial_lower_tail,
    bootstrap_interval,
    exact_mcnemar_p_value,
    paired_bootstrap_interval,
    wilson_interval,
)

APP_VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class AuditResult:
    mode: str
    app_version: str
    policy_version: str
    policy_hash: str
    dataset_hash: str
    canonical_hash: str
    labels: tuple[str, ...]
    candidate_metrics: tuple[ClassMetrics, ...]
    comparisons: tuple[Comparison, ...]
    slices: tuple[SliceFinding, ...]
    macro_f1: float
    macro_f1_ci: Interval
    weighted_f1: float
    balanced_accuracy: float
    mcc: float
    ece: float | None
    brier_score: float | None
    calibration_bins: tuple[CalibrationBin, ...]
    evidence_plan: tuple[EvidenceNeed, ...]
    verdict: str
    blocking_reasons: tuple[str, ...]


def run_audit(predictions: list[Prediction], policy: Policy, raw_bytes: bytes | None = None) -> AuditResult:
    _validate_predictions(predictions)
    mode = "comparative" if all(p.baseline is not None for p in predictions) else "standalone"
    baseline_labels = {p.baseline for p in predictions if p.baseline is not None}
    labels = tuple(sorted({p.truth for p in predictions} | baseline_labels | {p.candidate for p in predictions}))
    candidate_metrics = tuple(_per_class_metrics(predictions, labels, "candidate"))
    comparisons = tuple(_comparisons(predictions, labels, policy)) if mode == "comparative" else ()
    slices = tuple(_slice_findings(predictions, labels, policy))
    blocks = _blocking_reasons(candidate_metrics, comparisons, policy)
    evidence_plan = tuple(_evidence_plan(candidate_metrics, policy))
    macro_f1_ci = bootstrap_interval(
        predictions,
        lambda rows: _macro_f1(list(rows), labels, "candidate"),
        policy.bootstrap_samples,
        policy.random_seed,
    )
    return AuditResult(
        mode=mode,
        app_version=APP_VERSION,
        policy_version=policy.version,
        policy_hash=hashlib.sha256(json.dumps(asdict(policy), sort_keys=True).encode("utf-8")).hexdigest(),
        dataset_hash=hashlib.sha256(raw_bytes or _canonical_bytes(predictions)).hexdigest(),
        canonical_hash=hashlib.sha256(_canonical_bytes(predictions)).hexdigest(),
        labels=labels,
        candidate_metrics=candidate_metrics,
        comparisons=comparisons,
        slices=slices,
        macro_f1=mean(metric.f1 for metric in candidate_metrics),
        macro_f1_ci=macro_f1_ci,
        weighted_f1=sum(metric.f1 * metric.support for metric in candidate_metrics) / len(predictions),
        balanced_accuracy=mean(metric.recall for metric in candidate_metrics),
        mcc=_multiclass_mcc(predictions, labels),
        ece=_expected_calibration_error(predictions),
        brier_score=_brier_score(predictions),
        calibration_bins=tuple(_calibration_bins(predictions)),
        evidence_plan=evidence_plan,
        verdict=("FAIL" if _must_fail(blocks, policy)
                 else "NEEDS_EVIDENCE" if evidence_plan else "PASS"),
        blocking_reasons=tuple(blocks),
    )


def _per_class_metrics(predictions: list[Prediction], labels: tuple[str, ...], field: str) -> list[ClassMetrics]:
    values: list[ClassMetrics] = []
    for label in labels:
        tp = sum(p.truth == label and getattr(p, field) == label for p in predictions)
        fp = sum(p.truth != label and getattr(p, field) == label for p in predictions)
        fn = sum(p.truth == label and getattr(p, field) != label for p in predictions)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        values.append(ClassMetrics(label, tp + fn, tp, fp, fn, precision, recall, f1,
                                  wilson_interval(tp, tp + fp) if tp + fp else wilson_interval(0, 1),
                                  wilson_interval(tp, tp + fn) if tp + fn else Interval(0.0, 1.0)))
    return values


def _macro_f1(predictions: list[Prediction], labels: tuple[str, ...], field: str) -> float:
    return mean(metric.f1 for metric in _per_class_metrics(predictions, labels, field))


def _comparisons(predictions: list[Prediction], labels: tuple[str, ...], policy: Policy) -> list[Comparison]:
    pending: list[tuple[str, int, float, float, float, object, float]] = []
    for index, label in enumerate(labels):
        subset = [p for p in predictions if p.truth == label]
        if len(subset) < policy.min_support:
            continue
        old = [p.baseline == label for p in subset]
        new = [p.candidate == label for p in subset]
        old_recall, new_recall = mean(old), mean(new)
        interval = paired_bootstrap_interval(
            subset,
            lambda rows, value=label: mean(p.baseline == value for p in rows),
            lambda rows, value=label: mean(p.candidate == value for p in rows),
            policy.bootstrap_samples,
            policy.random_seed + index,
        )
        pending.append((label, len(subset), old_recall, new_recall, new_recall - old_recall,
                        interval, exact_mcnemar_p_value(old, new)))
    adjusted = adjust_p_values([item[-1] for item in pending], policy.correction)
    result: list[Comparison] = []
    for item, p_adj in zip(pending, adjusted):
        label, support, old_recall, new_recall, delta, interval, raw = item
        regression = interval.upper < -policy.regression_margin and p_adj <= policy.alpha
        result.append(Comparison(label, support, old_recall, new_recall, delta, interval, raw, p_adj,
                                 "REGRESSED" if regression else "NO_MATERIAL_REGRESSION"))
    return result


def _slice_findings(predictions: list[Prediction], labels: tuple[str, ...], policy: Policy) -> list[SliceFinding]:
    groups: dict[tuple[str, str], list[Prediction]] = defaultdict(list)
    for prediction in predictions:
        if prediction.segment:
            groups[(prediction.truth, prediction.segment)].append(prediction)
    pending: list[tuple[str, str, int, float, object, float]] = []
    for (label, segment), subset in sorted(groups.items()):
        if len(subset) < policy.min_support:
            continue
        successes = sum(p.candidate == label for p in subset)
        recall = successes / len(subset)
        min_recall, _, _ = policy.thresholds_for(label)
        pending.append((label, segment, len(subset), recall, wilson_interval(successes, len(subset)),
                        binomial_lower_tail(successes, len(subset), min_recall), min_recall))
    adjusted = adjust_p_values([item[-2] for item in pending], "bh")
    return [SliceFinding(label, segment, support, recall, interval, raw, p_adj,
                         "SUSPECT" if interval.upper < min_recall and p_adj <= policy.alpha else "OK")
            for (label, segment, support, recall, interval, raw, min_recall), p_adj in zip(pending, adjusted)]


def _blocking_reasons(metrics: tuple[ClassMetrics, ...], comparisons: tuple[Comparison, ...], policy: Policy) -> list[str]:
    blocks: list[str] = []
    for metric in metrics:
        if metric.support < policy.min_support:
            continue
        min_recall, min_precision, min_f1 = policy.thresholds_for(metric.label)
        failures = []
        if metric.recall_ci.upper < min_recall:
            failures.append("recall")
        if metric.precision_ci.upper < min_precision:
            failures.append("precision")
        if metric.f1 < min_f1:
            failures.append("f1")
        if failures:
            blocks.append(f"{metric.label}: below policy for {', '.join(failures)}")
    blocks.extend(f"{comparison.label}: material paired recall regression" for comparison in comparisons
                  if comparison.decision == "REGRESSED")
    return blocks


def _must_fail(blocks: list[str], policy: Policy) -> bool:
    """Critical classes always block; other blocks follow the policy allowance."""
    if not blocks:
        return False
    critical_prefixes = tuple(f"{label}:" for label in policy.critical_classes)
    return len(blocks) > policy.max_blocking_findings or any(reason.startswith(critical_prefixes) for reason in blocks)


def _evidence_plan(metrics: tuple[ClassMetrics, ...], policy: Policy) -> list[EvidenceNeed]:
    """Rank missing evidence without claiming that more labels will fix a failure."""
    needs: list[EvidenceNeed] = []
    for metric in metrics:
        min_recall, min_precision, _ = policy.thresholds_for(metric.label)
        if metric.support < policy.min_support:
            needs.append(EvidenceNeed(
                metric.label, "support", metric.support, float(policy.min_support), metric.recall,
                metric.recall_ci, policy.min_support - metric.support, 2 / max(metric.support, 1),
                "Minimum class support is not met; label representative examples of this true class.",
            ))
            continue
        for name, estimate, interval, threshold in (
            ("recall", metric.recall, metric.recall_ci, min_recall),
            ("precision", metric.precision, metric.precision_ci, min_precision),
        ):
            if interval.lower <= threshold <= interval.upper:
                required = _additional_examples_for_decision(metric.support, estimate, threshold, policy)
                proximity = 1 - min(1.0, abs(estimate - threshold))
                needs.append(EvidenceNeed(
                    metric.label, name, metric.support, threshold, estimate, interval, required,
                    (1 + proximity) / metric.support,
                    f"{name} interval crosses the policy bar; collect representative labels for this class.",
                ))
    return sorted(needs, key=lambda item: (-item.priority, item.label, item.metric))


def _additional_examples_for_decision(support: int, estimate: float, threshold: float, policy: Policy) -> int:
    """Planning estimate assuming the observed rate remains approximately stable."""
    if estimate == threshold:
        return policy.evidence_max_additional_examples
    for additional in range(1, policy.evidence_max_additional_examples + 1):
        trials = support + additional
        interval = wilson_interval(round(estimate * trials), trials)
        if estimate > threshold and interval.lower > threshold:
            return additional
        if estimate < threshold and interval.upper < threshold:
            return additional
    return policy.evidence_max_additional_examples


def _multiclass_mcc(predictions: list[Prediction], labels: tuple[str, ...]) -> float:
    matrix = Counter((p.truth, p.candidate) for p in predictions)
    total = len(predictions)
    trace = sum(matrix[label, label] for label in labels)
    row_sums = [sum(matrix[label, other] for other in labels) for label in labels]
    column_sums = [sum(matrix[other, label] for other in labels) for label in labels]
    numerator = trace * total - sum(row * column for row, column in zip(row_sums, column_sums))
    denominator = ((total * total - sum(value * value for value in column_sums)) *
                   (total * total - sum(value * value for value in row_sums))) ** 0.5
    return numerator / denominator if denominator else 0.0


def _expected_calibration_error(predictions: list[Prediction], bins: int = 15) -> float | None:
    rows = [p for p in predictions if p.confidence is not None]
    if not rows:
        return None
    return sum(item.count / len(rows) * abs(item.accuracy - item.mean_confidence)
               for item in _calibration_bins(predictions, bins))


def _calibration_bins(predictions: list[Prediction], bins: int = 15) -> list[CalibrationBin]:
    rows = [p for p in predictions if p.confidence is not None]
    result: list[CalibrationBin] = []
    for bucket in range(bins):
        lower, upper = bucket / bins, (bucket + 1) / bins
        grouped = [p for p in rows if lower <= p.confidence < upper or (bucket == bins - 1 and p.confidence == 1)]
        if grouped:
            result.append(CalibrationBin(lower, upper, len(grouped),
                                         mean(p.confidence for p in grouped if p.confidence is not None),
                                         mean(p.candidate == p.truth for p in grouped)))
    return result


def _brier_score(predictions: list[Prediction]) -> float | None:
    rows = [p for p in predictions if p.confidence is not None]
    if not rows:
        return None
    return mean((p.confidence - float(p.candidate == p.truth)) ** 2 for p in rows if p.confidence is not None)


def _canonical_bytes(predictions: list[Prediction]) -> bytes:
    rows = [{"example_id": p.example_id, "truth": p.truth, "baseline": p.baseline,
             "candidate": p.candidate, "segment": p.segment, "confidence": p.confidence}
            for p in sorted(predictions, key=lambda p: p.example_id)]
    return json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _validate_predictions(predictions: list[Prediction]) -> None:
    if not predictions:
        raise ValueError("at least one prediction is required")
    ids = [p.example_id for p in predictions]
    if any(not example_id for example_id in ids):
        raise ValueError("example_id values are required")
    if len(ids) != len(set(ids)):
        raise ValueError("example_id values must be unique")
    baseline_presence = {p.baseline is not None for p in predictions}
    if len(baseline_presence) != 1:
        raise ValueError("baseline predictions must be supplied for every row or omitted for every row")
    for p in predictions:
        if not p.truth or not p.candidate:
            raise ValueError("truth and candidate labels are required")
        if p.confidence is not None and not 0 <= p.confidence <= 1:
            raise ValueError("confidence must be between zero and one")
