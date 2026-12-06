from __future__ import annotations

import csv
from pathlib import Path

from .models import Prediction

REQUIRED_COLUMNS = {"id", "y_true", "candidate_prediction"}


def read_predictions(path: Path) -> tuple[list[Prediction], bytes]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("input must be UTF-8 encoded CSV") from exc
    reader = csv.DictReader(text.splitlines())
    fields = set(reader.fieldnames or [])
    missing = REQUIRED_COLUMNS - fields
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
    predictions: list[Prediction] = []
    for number, row in enumerate(reader, start=2):
        try:
            confidence = _float_or_none(row.get("candidate_confidence"))
            predictions.append(Prediction(
                example_id=(row.get("id") or "").strip(),
                truth=(row.get("y_true") or "").strip(),
                baseline=(row.get("baseline_prediction") or "").strip() or None,
                candidate=(row.get("candidate_prediction") or "").strip(),
                segment=(row.get("segment") or "").strip() or None,
                confidence=confidence,
            ))
        except ValueError as exc:
            raise ValueError(f"invalid value at CSV row {number}: {exc}") from exc
    return predictions, raw


def _float_or_none(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    return float(value)
