"""Command-line wrapper around SegmentLens's controlled model runner."""
from __future__ import annotations

import argparse
from pathlib import Path

from segmentlens.runner import SUPPORTED_MODELS, train_and_export


def main() -> None:
    parser = argparse.ArgumentParser(description="Train approved baseline/candidate models and write paired predictions")
    parser.add_argument("input", type=Path, help="labelled CSV")
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/paired_predictions.csv"))
    parser.add_argument("--baseline", choices=sorted(SUPPORTED_MODELS), default="logistic_regression")
    parser.add_argument("--candidate", choices=sorted(SUPPORTED_MODELS), default="random_forest")
    parser.add_argument("--id-column")
    parser.add_argument("--segment-column")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    args = parser.parse_args()
    run = train_and_export(args.input, args.output, args.target, args.baseline, args.candidate,
                           args.id_column, args.segment_column, args.test_fraction)
    print(f"Trained {run.baseline_name} vs {run.candidate_name}; exported {run.test_rows} paired rows to {run.output_path}")


if __name__ == "__main__":
    main()
