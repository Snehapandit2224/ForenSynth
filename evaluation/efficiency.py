"""Computational cost of a run, per agent and end to end, from what the pipeline already records.

  calls, cache hits / misses, failed answers (retried or given up), models actually used    reasoning trails
  model fallbacks and escalations                                                        trail steps / router notes
  execution time                                                                pipeline_runs, agent outputs
  input / reasoning / output / cached tokens, quota consumption                       the quota ledger
  correction rounds, execution profile (batched or not)                         round snapshots, Critique output
A figure the run did not record is N/A, never 0. Tokens come from the shared ledger, limited to this run's time
window (first to last recorded call).
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from .common import NA


def _epoch(text) -> Optional[float]:
    try:
        return time.mktime(datetime.fromisoformat(str(text).replace(" ", "T")[:19]).timetuple())
    except (TypeError, ValueError):
        return None


def evaluate(run, ledger_path: Optional[str] = None) -> dict:
    agents = defaultdict(lambda: {"calls": 0, "cache_hits": 0, "cache_misses": 0, "failed_answers": 0,
                                  "models": Counter(), "fallbacks_or_escalations": 0, "time_sec": None})
    stamps = []
    for t in run.trails:
        a = agents[t["agent"]]
        for c in t["calls"]:
            a["calls"] += 1
            a["cache_hits" if c.get("from_cache") else "cache_misses"] += 1
            a["failed_answers"] += not c.get("ok", True)
            if c.get("model"):
                a["models"][str(c["model"])] += 1
            if c.get("at"):
                stamps.append(_epoch(c["at"]))
        for s in t["steps"]:
            text = json.dumps(s, ensure_ascii=False).lower()
            a["fallbacks_or_escalations"] += any(w in text for w in ("fallback", "escalat", "fell back", "credential pool"))
    for r in run.agent_runs:
        if r.get("duration_sec") is not None:
            a = agents[r["agent"]]
            a["time_sec"] = round((a["time_sec"] or 0) + float(r["duration_sec"]), 2)
    for name, outs in run.agent_outputs.items():
        a = agents[name]
        for o in outs:
            t = o.get("total_time_sec") or o.get("total_processing_time_sec")
            if t is not None and a["time_sec"] is None:
                a["time_sec"] = round(float(t), 2)
    tokens = _ledger(ledger_path, min(filter(None, stamps), default=None), max(filter(None, stamps), default=None))
    per_agent = {}
    for name, a in sorted(agents.items()):
        tk = tokens["per_agent"].get(name) if tokens else None
        per_agent[name] = {**{k: v for k, v in a.items() if k != "models"}, "models": dict(a["models"]),
                           "tokens": tk or NA}
    crit = next(iter(reversed(run.critiques.values())), {}) if run.critiques else {}
    s = [x for x in stamps if x]
    return {"per_agent": per_agent,
            "total": {"calls": sum(a["calls"] for a in agents.values()),
                      "cache_hits": sum(a["cache_hits"] for a in agents.values()),
                      "failed_answers": sum(a["failed_answers"] for a in agents.values()),
                      "tokens": tokens["total"] if tokens else NA,
                      "wall_time_sec": round(max(s) - min(s), 1) if len(s) > 1 else NA},
            "correction_rounds": len(run.rounds),
            "execution_profile": crit.get("execution_profile"),
            "quota_note": None if tokens else "no quota ledger given or no entries in this run's time window"}


def _ledger(path: Optional[str], start: Optional[float], end: Optional[float]) -> Optional[dict]:
    if not path or not Path(path).is_file() or start is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    per = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0, "reasoning": 0, "cached": 0, "total": 0})
    by_group = Counter()
    for group, g in data.items():
        if not isinstance(g, dict):
            continue
        for ev in g.get("events", []):
            ts, tok, agent = ev[0], ev[1], ev[2] if len(ev) > 2 else ""
            if not (start - 120 <= ts <= end + 120):
                continue
            d = ev[3] if len(ev) > 3 and isinstance(ev[3], dict) else {}
            p = per[agent or "unknown"]
            p["calls"] += 1
            p["total"] += int(tok)
            for k in ("input", "output", "reasoning", "cached"):
                p[k] += int(d.get(k) or 0)
            by_group[group] += int(tok)
    if not per:
        return None
    total = {k: sum(p[k] for p in per.values()) for k in ("calls", "input", "output", "reasoning", "cached", "total")}
    return {"per_agent": dict(per), "total": total, "quota_by_group": dict(by_group)}
