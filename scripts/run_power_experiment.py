"""Measure SegmentLens false alarms and detection power on real paired predictions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from segmentlens.experiments import run_power_experiment
from segmentlens.io import read_predictions
from segmentlens.policy import Policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-data SegmentLens fault-injection evaluation")
    parser.add_argument("input", type=Path)
    parser.add_argument("--policy", type=Path, default=Path("policy.regression-evaluation.json"),
                        help="evaluation policy; absolute-quality thresholds are disabled by default")
    parser.add_argument("--label", default="yes", help="true class to degrade")
    parser.add_argument("--output", type=Path, default=Path("data/power_results.csv"))
    parser.add_argument("--repetitions", type=int, default=100)
    args = parser.parse_args()
    predictions, _ = read_predictions(args.input)
    policy = Policy.from_json(args.policy)
    sizes = [size for size in (500, 1000, 2000) if size <= len(predictions)]
    results = run_power_experiment(predictions, policy, args.label, sizes, [0.0, 0.05, 0.10, 0.20],
                                   repetitions=args.repetitions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["sample_size", "fault_fraction", "repetitions", "blocks", "rate", "rate_ci_lower", "rate_ci_upper", "measure"])
        writer.writeheader()
        for result in results:
            writer.writerow({"sample_size": result.sample_size, "fault_fraction": result.fault_fraction,
                             "repetitions": result.repetitions, "blocks": result.blocks, "rate": result.rate,
                             "rate_ci_lower": result.rate_ci.lower, "rate_ci_upper": result.rate_ci.upper,
                             "measure": "false_alarm_rate" if result.fault_fraction == 0 else "detection_power"})
    print(f"Wrote {len(results)} experiment settings to {args.output}")


if __name__ == "__main__":
    main()
