"""Read one case's run from the pipeline's SQLite database, read-only. No pipeline code is imported."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _j(text):
    try:
        return json.loads(text) if text else None
    except (TypeError, ValueError):
        return None


@dataclass
class Round:
    round: int
    critique_version: Optional[str]
    er: dict
    tl: dict
    roles: dict
    critique: Optional[dict] = None


@dataclass
class Run:
    case_id: str
    db: str
    observations: dict = field(default_factory=dict)       # obs_id -> raw observation
    rounds: list = field(default_factory=list)             # Round, in order
    critiques: dict = field(default_factory=dict)          # critique_version -> output
    decisions: list = field(default_factory=list)          # Showrunner outputs, in order
    trails: list = field(default_factory=list)
    agent_runs: list = field(default_factory=list)         # pipeline_runs rows
    agent_outputs: dict = field(default_factory=dict)      # agent -> latest full output
    report: Optional[dict] = None
    kept_index: int = -1

    @property
    def kept(self) -> Round:
        return self.rounds[self.kept_index]


def load(db_path: str, case_id: str) -> Run:
    if not Path(db_path).is_file():
        raise FileNotFoundError(db_path)
    con = sqlite3.connect(f"file:{Path(db_path).resolve().as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def rows(sql, *args):
        return con.execute(sql, args).fetchall() if sql.split(" FROM ")[1].split()[0] in tables else []

    run = Run(case_id=case_id, db=str(db_path))
    for r in rows("SELECT obs_id, raw_json FROM observations WHERE case_id=? ORDER BY id", case_id):
        run.observations[r["obs_id"]] = _j(r["raw_json"]) or {}
    for r in rows("SELECT full_json FROM critique_runs WHERE case_id=? ORDER BY id", case_id):
        c = _j(r["full_json"]) or {}
        if c.get("critique_version"):
            run.critiques[c["critique_version"]] = c
    run.decisions = [d for d in (_j(r["full_json"]) for r in
                                 rows("SELECT full_json FROM showrunner_runs WHERE case_id=? ORDER BY id", case_id)) if d]
    for r in rows("SELECT round, critique_version, er_json, tl_json, roles_json FROM round_results "
                  "WHERE case_id=? ORDER BY round", case_id):
        run.rounds.append(Round(r["round"], r["critique_version"], _j(r["er_json"]) or {}, _j(r["tl_json"]) or {},
                                _j(r["roles_json"]) or {}, run.critiques.get(r["critique_version"])))
    if not run.rounds:                     # an older run without round snapshots: its latest outputs as one round
        latest = lambda t: next((_j(r["full_json"]) for r in rows(
            f"SELECT full_json FROM {t} WHERE case_id=? ORDER BY rowid DESC LIMIT 1", case_id)), None) or {}
        tl = latest("timeline_runs")
        if tl:
            crit = next(iter(reversed(run.critiques.values())), None)
            run.rounds.append(Round(1, crit and crit.get("critique_version"), latest("er_runs"), tl,
                                    latest("roles_runs"), crit))
    kept = (run.decisions[-1].get("final_versions") or {}).get("critique") if run.decisions else None
    run.kept_index = next((i for i, r in enumerate(run.rounds) if kept and r.critique_version == kept),
                          len(run.rounds) - 1)
    for r in rows("SELECT agent, run_label, steps_json, calls_json, created_at FROM reasoning_trails "
                  "WHERE case_id=? ORDER BY id", case_id):
        run.trails.append({"agent": r["agent"], "label": r["run_label"], "steps": _j(r["steps_json"]) or [],
                           "calls": _j(r["calls_json"]) or [], "created_at": r["created_at"]})
    for r in rows("SELECT agent, action, version, duration_sec, status, meta_json, ran_at FROM pipeline_runs "
                  "WHERE case_id=? ORDER BY id", case_id):
        run.agent_runs.append({k: r[k] for k in r.keys()} | {"meta": _j(r["meta_json"])})
    for table, agent in (("er_runs", "er"), ("timeline_runs", "timeline"), ("critique_runs", "critique"),
                         ("roles_runs", "roles")):
        out = [(_j(r["full_json"]) or {}) for r in rows(f"SELECT full_json FROM {table} WHERE case_id=? ORDER BY rowid", case_id)]
        if out:
            run.agent_outputs[agent] = out
    for r in rows("SELECT agent, full_json FROM extractor_runs WHERE case_id=? ORDER BY id", case_id):
        run.agent_outputs.setdefault(r["agent"], []).append(_j(r["full_json"]) or {})
    rep = rows("SELECT model_json FROM reports WHERE case_id=? ORDER BY rowid DESC LIMIT 1", case_id)
    run.report = _j(rep[0]["model_json"]) if rep else None
    con.close()
    if not run.rounds:
        raise ValueError(f"{case_id}: no timeline in {db_path} - has the case been run?")
    return run


def evidence_of(run: Run, obs_ids) -> list[str]:
    return sorted({run.observations.get(o, {}).get("evidence_id") for o in obs_ids or []} - {None})
