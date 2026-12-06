"""SQLite persistence for immutable, reproducible audit snapshots."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .audit import AuditResult


class AuditStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS audit_events (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    canonical_hash TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    policy_hash TEXT NOT NULL,
                    app_version TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    UNIQUE(dataset_hash, policy_hash, app_version, created_at)
                )"""
            )

    def save(self, result: AuditResult) -> int:
        self.initialize()
        payload = json.dumps(asdict(result), sort_keys=True, separators=(",", ":"))
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO audit_events
                   (created_at, dataset_hash, canonical_hash, policy_version, policy_hash, app_version, verdict, result_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   """,
                (datetime.now(UTC).isoformat(), result.dataset_hash, result.canonical_hash, result.policy_version,
                 result.policy_hash, result.app_version, result.verdict, payload),
            )
            row = connection.execute(
                "SELECT last_insert_rowid()",
            ).fetchone()
        assert row is not None
        return int(row[0])

    def recent(self, limit: int = 20) -> list[dict[str, object]]:
        self.initialize()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT audit_id, created_at, dataset_hash, policy_version, verdict FROM audit_events "
                "ORDER BY audit_id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"audit_id": row[0], "created_at": row[1], "dataset_hash": row[2],
                 "policy_version": row[3], "verdict": row[4]}
                for row in rows]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection
