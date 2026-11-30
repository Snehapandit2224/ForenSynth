"""Run store: every stage's result, every round, every trace record. Append-only.

Replaces v1's memory_store (audit §3). Results are stored as JSON with their stage and round,
so any round can be compared with the previous one (convergence, flip detection).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, case_id TEXT, case_version INTEGER, created_at TEXT, manifest TEXT);
CREATE TABLE IF NOT EXISTS results (
  run_id TEXT, round INTEGER, stage TEXT, created_at TEXT, payload TEXT,
  PRIMARY KEY (run_id, round, stage));
CREATE TABLE IF NOT EXISTS trace (
  run_id TEXT, seq INTEGER, payload TEXT, PRIMARY KEY (run_id, seq));
CREATE TRIGGER IF NOT EXISTS results_no_update BEFORE UPDATE ON results
  BEGIN SELECT RAISE(ABORT, 'results are append-only'); END;
CREATE TRIGGER IF NOT EXISTS trace_no_update BEFORE UPDATE ON trace
  BEGIN SELECT RAISE(ABORT, 'trace is append-only'); END;
"""


class RunStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as c:
            c.executescript(_SCHEMA)

    def fresh_run_id(self, prefix: str) -> str:
        """Every execution is its own run: prefix-r1, prefix-r2, ... (results are append-only)."""
        with sqlite3.connect(self.db_path) as c:
            n = c.execute("SELECT COUNT(*) FROM runs WHERE run_id LIKE ?", (f"{prefix}-r%",)).fetchone()[0]
        return f"{prefix}-r{n + 1}"

    def start_run(self, run_id: str, case_id: str, case_version: int, manifest: Dict[str, Any]) -> None:
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?)",
                      (run_id, case_id, case_version, datetime.now(timezone.utc).isoformat(),
                       json.dumps(manifest, sort_keys=True, default=str)))

    def put(self, run_id: str, round_: int, stage: str, payload: Any) -> None:
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO results VALUES (?,?,?,?,?)",
                      (run_id, round_, stage, datetime.now(timezone.utc).isoformat(),
                       json.dumps(payload, sort_keys=True, default=str)))

    def get(self, run_id: str, round_: int, stage: str) -> Optional[Any]:
        with sqlite3.connect(self.db_path) as c:
            row = c.execute("SELECT payload FROM results WHERE run_id=? AND round=? AND stage=?",
                            (run_id, round_, stage)).fetchone()
        return json.loads(row[0]) if row else None

    def rounds(self, run_id: str, stage: str) -> List[int]:
        with sqlite3.connect(self.db_path) as c:
            rows = c.execute("SELECT round FROM results WHERE run_id=? AND stage=? ORDER BY round",
                             (run_id, stage)).fetchall()
        return [r[0] for r in rows]

    def add_trace(self, run_id: str, records: List[Dict[str, Any]]) -> None:
        with sqlite3.connect(self.db_path) as c:
            start = c.execute("SELECT COALESCE(MAX(seq), -1) FROM trace WHERE run_id=?", (run_id,)).fetchone()[0] + 1
            for i, r in enumerate(records):
                c.execute("INSERT INTO trace VALUES (?,?,?)",
                          (run_id, start + i, json.dumps(r, sort_keys=True, default=str)))

    def trace(self, run_id: str) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as c:
            rows = c.execute("SELECT payload FROM trace WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        return [json.loads(r[0]) for r in rows]
