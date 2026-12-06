"""Controlled scikit-learn model runner that produces SegmentLens paired CSVs.

This module intentionally trains only named built-in estimators. It never loads
arbitrary user-supplied pickle/joblib files, which would be unsafe on a server.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ModelRun:
    baseline_name: str
    candidate_name: str
    target_column: str
    segment_column: str | None
    train_rows: int
    test_rows: int
    output_path: Path


SUPPORTED_MODELS = {"logistic_regression", "random_forest", "hist_gradient_boosting"}


def train_and_export(
    input_path: Path,
    output_path: Path,
    target_column: str,
    baseline_name: str = "logistic_regression",
    candidate_name: str = "random_forest",
    id_column: str | None = None,
    segment_column: str | None = None,
    test_fraction: float = 0.25,
    seed: int = 2026,
) -> ModelRun:
    """Train two approved estimators and export paired held-out predictions."""
    if baseline_name not in SUPPORTED_MODELS or candidate_name not in SUPPORTED_MODELS:
        raise ValueError(f"supported models: {', '.join(sorted(SUPPORTED_MODELS))}")
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between zero and 0.5")
    try:
        import pandas as pd
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        raise ValueError("install real-data dependencies: python -m pip install -e '.[real-data]'") from exc

    frame = pd.read_csv(input_path)
    if target_column not in frame:
        raise ValueError(f"target column not found: {target_column}")
    if id_column and id_column not in frame:
        raise ValueError(f"id column not found: {id_column}")
    if segment_column and segment_column not in frame:
        raise ValueError(f"segment column not found: {segment_column}")
    frame = frame.dropna(subset=[target_column]).reset_index(drop=True)
    if frame[target_column].nunique() < 2:
        raise ValueError("target needs at least two classes")
    ids = frame[id_column].astype(str) if id_column else frame.index.astype(str)
    features = frame.drop(columns=[column for column in (target_column, id_column) if column])
    train_x, test_x, train_y, test_y, _train_ids, test_ids = train_test_split(
        features, frame[target_column].astype(str), ids, test_size=test_fraction, random_state=seed,
        stratify=frame[target_column].astype(str),
    )
    baseline = _build_model(baseline_name, seed).fit(train_x, train_y)
    candidate = _build_model(candidate_name, seed).fit(train_x, train_y)
    candidate_prediction = candidate.predict(test_x)
    probabilities = candidate.predict_proba(test_x)
    positions = {value: index for index, value in enumerate(candidate.classes_)}
    confidence = [probabilities[index, positions[value]] for index, value in enumerate(candidate_prediction)]
    output = pd.DataFrame({
        "id": test_ids.to_numpy(), "y_true": test_y.to_numpy(),
        "baseline_prediction": baseline.predict(test_x), "candidate_prediction": candidate_prediction,
        "candidate_confidence": confidence,
    })
    if segment_column:
        output["segment"] = test_x[segment_column].astype(str).to_numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return ModelRun(baseline_name, candidate_name, target_column, segment_column, len(train_x), len(test_x), output_path)


def _build_model(name: str, seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    # The column selectors execute when the Pipeline is fit, after the input is known.
    categorical = lambda data: list(data.select_dtypes(include="object").columns)
    numeric = lambda data: list(data.select_dtypes(exclude="object").columns)
    encode = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    transformer = ColumnTransformer([
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", encode)]), categorical),
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ])
    estimators = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=250, random_state=seed),
    }
    return Pipeline([("prepare", transformer), ("model", estimators[name])])
