"""Human-reviewed decisions, stored for reproducible evaluation.

A decision is bound to the exact prediction it judged (a fingerprint of its content), the ground-truth version
(a hash of the converted ground truth) and the evaluation config hash. If any of the three changed, the decision
is not applied and is listed as stale, so a changed prediction never inherits an old judgment.

File: a JSON list of {"kind", "pred", "gt", "decision", "gt_version", "config", "reviewer", "date", "note"}.
  kind=event     decision: full | partial | none | duplicate | over_segment
  kind=support   decision: supports | does_not_support          (a citation's semantic support)
  kind=rubric    decision: pass | fail                           (a borderline rubric check)
  kind=uncertainty decision: abstained | asserted | not_addressed
The review queue the evaluator writes has the same shape with decision null: fill in and pass with --reviews.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Optional

from .common import sha

DECISIONS = {"event": {"full", "partial", "none", "duplicate", "over_segment"},
             "support": {"supports", "does_not_support"},
             "rubric": {"pass", "fail"},
             "uncertainty": {"abstained", "asserted", "not_addressed"}}


def fingerprint(*parts) -> str:
    return sha([p if not isinstance(p, (set, frozenset)) else sorted(p) for p in parts])


class Reviews:
    def __init__(self, path: Optional[str], gt_version: str, config_hash: str):
        self.gt_version, self.config_hash = gt_version, config_hash
        self.applied, self.stale, self._by = [], [], {}
        self.queue: list[dict] = []
        if path and Path(path).is_file():
            for d in json.loads(Path(path).read_text(encoding="utf-8")):
                if d.get("decision") is None:
                    continue
                if d.get("decision") not in DECISIONS.get(d.get("kind"), set()):
                    raise ValueError(f"review {d}: unknown decision")
                if d.get("gt_version") != gt_version or d.get("config") != config_hash:
                    self.stale.append({**d, "why": "ground truth or config changed"})
                    continue
                self._by[(d["kind"], d["pred"], d.get("gt"))] = d

    def extend(self, decisions: list[dict]) -> None:
        """Add decisions (e.g. the optional judge's) without overriding a human decision for the same item."""
        for d in decisions:
            if d.get("decision") in DECISIONS.get(d.get("kind"), set()):
                self._by.setdefault((d["kind"], d["pred"], d.get("gt")), d)

    def get(self, kind: str, pred: str, gt: Optional[str] = None) -> Optional[str]:
        d = self._by.get((kind, pred, gt))
        if d and d not in self.applied:
            self.applied.append(d)
        return d["decision"] if d else None

    def ask(self, kind: str, pred: str, gt: Optional[str], context: dict) -> None:
        if (kind, pred, gt) not in self._by and not any(
                (q["kind"], q["pred"], q["gt"]) == (kind, pred, gt) for q in self.queue):
            self.queue.append({"kind": kind, "pred": pred, "gt": gt, "decision": None, "gt_version": self.gt_version,
                               "config": self.config_hash, "reviewer": None, "date": None, "note": None,
                               "context": context})

    def unused(self, seen_preds: set) -> list:
        """Decisions about predictions that no longer exist (the prediction changed): stale, not applied."""
        return [{**d, "why": "prediction changed"} for (k, p, g), d in self._by.items()
                if k == "event" and p not in seen_preds]

    def write_queue(self, path: str) -> Optional[str]:
        if not self.queue:
            return None
        Path(path).write_text(json.dumps(self.queue, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def today() -> str:
    return date.today().isoformat()
