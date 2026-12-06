"""FastAPI adapter around the SegmentLens audit engine.

The API deliberately accepts data, not serialized Python models.  Upload limits and
schema validation are enforced before reaching the statistical core.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .audit import run_audit
from .io import read_predictions
from .models import Prediction
from .policy import Policy
from .storage import AuditStore

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class PredictionPayload(BaseModel):
    id: str
    y_true: str
    baseline_prediction: str | None = None
    candidate_prediction: str
    segment: str | None = None
    candidate_confidence: float | None = Field(default=None, ge=0, le=1)

    def to_domain(self) -> Prediction:
        return Prediction(self.id, self.y_true, self.baseline_prediction, self.candidate_prediction,
                          self.segment, self.candidate_confidence)


class AuditRequest(BaseModel):
    predictions: list[PredictionPayload] = Field(min_length=1)
    policy: dict[str, Any] | None = None


def create_app(database_path: Path | None = None) -> FastAPI:
    app = FastAPI(title="SegmentLens API", version="0.1.0", description="Statistical ML release-gate service")
    configured_path = Path(os.environ.get("SEGMENTLENS_DATABASE_PATH", "runtime/segmentlens-history.sqlite"))
    store = AuditStore(database_path or configured_path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/audits")
    def recent_audits(limit: int = 20) -> list[dict[str, object]]:
        if not 1 <= limit <= 100:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
        return store.recent(limit)

    @app.post("/audits")
    def audit(request: AuditRequest) -> dict[str, object]:
        try:
            policy = Policy(**(request.policy or {}))
            result = run_audit([item.to_domain() for item in request.predictions], policy)
            audit_id = store.save(result)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"audit_id": audit_id, "result": asdict(result)}

    @app.post("/audits/upload")
    async def audit_upload(file: UploadFile = File(...)) -> dict[str, object]:  # noqa: B008 - FastAPI dependency marker
        if file.content_type not in {"text/csv", "application/csv", "application/vnd.ms-excel", None}:
            raise HTTPException(status_code=415, detail="upload must be a CSV file")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="CSV exceeds 20 MiB limit")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "upload.csv"
            path.write_bytes(data)
            try:
                predictions, raw = read_predictions(path)
                result = run_audit(predictions, Policy(), raw)
                audit_id = store.save(result)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"audit_id": audit_id, "result": asdict(result)}

    return app


app = create_app()
