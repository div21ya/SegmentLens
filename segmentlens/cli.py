from __future__ import annotations

import argparse
from pathlib import Path

from .audit import run_audit
from .io import read_predictions
from .policy import Policy
from .report import write_html, write_json
from .storage import AuditStore


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(prog="segmentlens", description="Statistical classification release gate")
    value.add_argument("input", type=Path, help="candidate predictions CSV; add baseline_prediction for comparison")
    value.add_argument("--policy", type=Path, help="versioned JSON policy")
    value.add_argument("--json-out", type=Path, default=Path("segmentlens-audit.json"))
    value.add_argument("--html-out", type=Path, default=Path("segmentlens-audit.html"))
    value.add_argument("--database", type=Path, default=Path("segmentlens-history.sqlite"),
                       help="SQLite audit history path; use --no-store to disable")
    value.add_argument("--no-store", action="store_true", help="do not save an immutable audit snapshot")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        policy = Policy.from_json(args.policy) if args.policy else Policy()
        predictions, raw = read_predictions(args.input)
        result = run_audit(predictions, policy, raw)
        write_json(result, args.json_out)
        write_html(result, args.html_out)
        audit_id = None if args.no_store else AuditStore(args.database).save(result)
    except (OSError, ValueError) as exc:
        print(f"segmentlens error: {exc}")
        return 2
    print(f"SegmentLens verdict: {result.verdict}")
    for item in result.evidence_plan:
        print(f"Evidence needed: {item.label} {item.metric}; ~{item.additional_examples} additional labels")
    print(f"JSON report: {args.json_out}")
    print(f"HTML report: {args.html_out}")
    if audit_id is not None:
        print(f"Stored audit snapshot: {audit_id} ({args.database})")
    # CI must not treat an inconclusive gate as permission to deploy.
    return 0 if result.verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
