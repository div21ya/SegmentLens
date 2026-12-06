from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Policy:
    """Versioned, explicit gate policy. Unknown fields are rejected on load."""

    version: str = "1.0" #Name/version of the policy
    min_recall: float = 0.80 #Minimum acceptable ability to find real examples of a class
    min_precision: float = 0.70 #Minimum acceptable correctness when predicting a class
    min_f1: float = 0.75 #Minimum balance of precision and recall
    min_support: int = 30 #Minimum number of real examples for a class
    regression_margin: float = 0.02 #Smallest candidate decline
    alpha: float = 0.05 #Statistical false-alarm target
    correction: str = "holm" #Holm, BH, or BY correction method
    max_blocking_findings: int = 0 #Number of non-critical issues allowed
    bootstrap_samples: int = 2000
    random_seed: int = 2026
    critical_classes: tuple[str, ...] = field(default_factory=tuple) #Classes that must never have a blocking finding
    class_thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    evidence_max_additional_examples: int = 100_000

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError("policy version is required")
        for name in ("min_recall", "min_precision", "min_f1", "alpha"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 <= self.regression_margin < 1:
            raise ValueError("regression_margin must be in [0, 1)")
        if self.min_support < 1 or self.bootstrap_samples < 100 or self.evidence_max_additional_examples < 1:
            raise ValueError("min_support must be positive and bootstrap_samples must be at least 100")
        if self.correction not in {"holm", "bh", "by"}:
            raise ValueError("correction must be holm, bh, or by")
        for label, thresholds in self.class_thresholds.items():
            if not label or set(thresholds) - {"min_recall", "min_precision", "min_f1"}:
                raise ValueError("class_thresholds contain an invalid label or metric")
            if any(not 0 <= value <= 1 for value in thresholds.values()):
                raise ValueError("class threshold values must be between 0 and 1")

    def thresholds_for(self, label: str) -> tuple[float, float, float]:
        override = self.class_thresholds.get(label, {})
        return (override.get("min_recall", self.min_recall),
                override.get("min_precision", self.min_precision),
                override.get("min_f1", self.min_f1))

    @classmethod
    def from_json(cls, path: Path) -> Policy:
        data = json.loads(path.read_text(encoding="utf-8"))
        allowed = set(cls.__dataclass_fields__)
        extra = set(data) - allowed
        if extra:
            raise ValueError(f"unknown policy fields: {', '.join(sorted(extra))}")
        if "critical_classes" in data:
            data["critical_classes"] = tuple(data["critical_classes"])
        return cls(**data)
