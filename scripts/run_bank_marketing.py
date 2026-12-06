"""Create paired, real-world predictions from UCI Bank Marketing data.

The script downloads only from the official UCI static URL, keeps the raw archive
outside version control, uses the chronological source order for a temporal split,
and emits SegmentLens's paired-input CSV. No synthetic rows or labels are created.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

DATASET_URL = "https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip"
CSV_FILENAME = "bank-additional-full.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare a real UCI Bank Marketing audit dataset")
    parser.add_argument("--output", type=Path, default=Path("data/paired_bank_marketing.csv"))
    parser.add_argument("--test-fraction", type=float, default=0.25)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0 < args.test_fraction < 0.5:
        raise SystemExit("--test-fraction must be between zero and 0.5")
    try:
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as exc:
        raise SystemExit("Install real-data dependencies: python -m pip install -e '.[real-data]'") from exc

    print("Downloading UCI Bank Marketing data from the official source…")
    with urlopen(DATASET_URL, timeout=60) as response:
        archive = response.read()
    # UCI distributes one outer archive containing `bank-additional.zip`.
    with zipfile.ZipFile(io.BytesIO(archive)) as outer:
        inner = outer.read("bank-additional.zip")
    with zipfile.ZipFile(io.BytesIO(inner)) as zipped:
        matches = [name for name in zipped.namelist() if name.endswith(CSV_FILENAME)]
        if len(matches) != 1:
            raise RuntimeError(f"expected exactly one {CSV_FILENAME} in UCI's inner archive")
        with zipped.open(matches[0]) as file:
            frame = pd.read_csv(file, sep=";")

    # `duration` is only known after a call and leaks the target in a pre-call model.
    # It is intentionally excluded to make this a credible deployment-like example.
    target = frame.pop("y")
    features = frame.drop(columns=["duration"])
    split = round(len(frame) * (1 - args.test_fraction))
    train_x, test_x = features.iloc[:split], features.iloc[split:]
    train_y, test_y = target.iloc[:split], target.iloc[split:]
    categorical = list(train_x.select_dtypes(include="object").columns)
    numeric = [column for column in train_x.columns if column not in categorical]
    transform = ColumnTransformer([
        ("categorical", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                   ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ("numeric", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ])

    def train(class_weight: str | None):
        return Pipeline([("prepare", transform), ("model", LogisticRegression(max_iter=2000, class_weight=class_weight))]).fit(train_x, train_y)

    baseline = train(None)
    candidate = train("balanced")
    candidate_predictions = candidate.predict(test_x)
    probabilities = candidate.predict_proba(test_x)
    # SegmentLens expects confidence in the label actually predicted, rather than
    # P("yes") for every row.  This is essential for valid top-label calibration.
    class_index = {label: index for index, label in enumerate(candidate.classes_)}
    candidate_confidence = [probabilities[index, class_index[label]] for index, label in enumerate(candidate_predictions)]
    output = pd.DataFrame({
        "id": [str(value) for value in test_x.index],
        "y_true": test_y.to_numpy(),
        "baseline_prediction": baseline.predict(test_x),
        "candidate_prediction": candidate_predictions,
        "segment": test_x["job"].astype(str).to_numpy(),
        "candidate_confidence": candidate_confidence,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output):,} real paired predictions to {args.output}")
    print("Segment uses customer job. The temporal split preserves the source ordering.")


if __name__ == "__main__":
    main()
