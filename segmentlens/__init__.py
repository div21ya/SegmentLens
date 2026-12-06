"""SegmentLens: reproducible statistical release gates for classifiers."""

from .audit import AuditResult, run_audit
from .policy import Policy

__all__ = ["AuditResult", "Policy", "run_audit"]
