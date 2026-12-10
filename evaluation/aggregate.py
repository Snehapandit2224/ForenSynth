"""Combine per-case evaluations: per-case table, macro averages (mean over cases, N/A left out) and micro
averages (pooled counts), overall and separately for text-only and multimodal cases, with class supports.
With five cases this is a preliminary case study, not evidence of general performance; the output says so.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import f1, mean, ratio

HEADLINE = {
    "event_f1_strict": ("events", "strict", "f1"), "event_f1_relaxed": ("events", "relaxed", "f1"),
    "event_recall_strict": ("events", "strict", "recall"), "unsupported_rate": ("events", "unsupported_rate"),
    "ordering_accuracy": ("temporal", "ordering_accuracy"), "e2e_temporal_recall": ("temporal", "end_to_end_recall"),
    "temporal_relation_f1": ("temporal", "relations", "f1"), "mae_sec": ("temporal", "mae_sec"),
    "er_pairwise_f1": ("er", "pairwise", "f1"), "er_bcubed_f1": ("er", "bcubed", "f1"),
    "event_entity_f1": ("event_entity", "persons", "f1"), "claims_macro_f1": ("claims", "overall", "macro_f1"),
    "contradiction_f1": ("claims", "contradiction", "f1"), "roles_macro_f1": ("roles", "macro_f1"),
    "causal_f1": ("causal", "direction", "f1"), "grounding": ("grounding", "grounding_deterministic"),
    "uncertainty_accuracy": ("uncertainty", "accuracy"),
}


def _get(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _micro(reps: list[dict]) -> dict:
    ev = [r["final"]["events"]["counts"] for r in reps]
    full = sum(c["full"] for c in ev)
    D = sum(c["precision_denominator"] for c in ev)
    G = sum(c["gt_eligible"] for c in ev)
    t = [r["final"]["temporal"] for r in reps]
    correct = sum(round((x["ordering_accuracy"] or 0) * x["pairs"]["establishable_matched"]) for x in t)
    est_m = sum(x["pairs"]["establishable_matched"] for x in t)
    est = sum(x["pairs"]["establishable"] for x in t)
    pw = [r["final"]["er"]["pairwise"] or {} for r in reps]
    tp, npred, ngold = (sum(p.get(k) or 0 for p in pw) for k in ("tp", "predicted", "gold"))
    rows = [row for r in reps for row in r["final"]["claims"]["rows"]
            if r["final"]["claims"]["groups"].get(row["group"], {}).get("macro_f1") is not None]
    p, rc = ratio(full, D), ratio(full, G)
    erp, err = ratio(tp, npred), ratio(tp, ngold)
    return {"event_precision_strict": p, "event_recall_strict": rc, "event_f1_strict": f1(p, rc),
            "ordering_accuracy": ratio(correct, est_m), "e2e_temporal_recall": ratio(correct, est),
            "er_pairwise_f1": f1(erp, err), "claim_accuracy": ratio(sum(r["gold"] == r["pred"] for r in rows), len(rows))}


def _supports(reps):
    out = {}
    for r in reps:
        for name, block in (("claims", r["final"]["claims"]["overall"] or {}), ("roles", r["final"]["roles"])):
            for cls, v in (block.get("classes") or {}).items():
                out.setdefault(name, {}).setdefault(cls, 0)
                out[name][cls] += v["support"]
    return out


def aggregate(paths: list[str]) -> dict:
    reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    per_case = [{"case_id": r["meta"]["case_id"], "case_type": r["meta"]["case_type"],
                 **{k: _get(r["final"], v) for k, v in HEADLINE.items()},
                 "rubric": (r.get("rubric") or {}).get("score")} for r in reps]
    groups = {"all": reps, **{t: [r for r in reps if r["meta"]["case_type"] == t] for t in ("text-only", "multimodal")}}
    out = {"cases": len(reps), "note": "preliminary case-study evaluation; too few cases to claim general performance",
           "config_hashes": sorted({r["meta"]["config_hash"] for r in reps}), "per_case": per_case,
           "macro": {}, "micro": {}, "class_support": _supports(reps)}
    for name, rs in groups.items():
        if rs:
            out["macro"][name] = {k: mean([_get(r["final"], v) for r in rs]) for k, v in HEADLINE.items()}
            out["micro"][name] = _micro(rs)
    if len(out["config_hashes"]) > 1:
        out["warning"] = "cases were scored with different configs: not comparable"
    return out


def compare_runs(paths: list[str]) -> list[dict]:
    """Cost and quality side by side, e.g. batched vs unbatched runs of the same case."""
    rows = []
    for p in paths:
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        e = r["efficiency"]
        tok = e["total"]["tokens"] or {}
        rows.append({"file": Path(p).name, "case_id": r["meta"]["case_id"], "profile": e.get("execution_profile"),
                     "calls": e["total"]["calls"], "tokens": tok.get("total") if tok else None,
                     "cache_hits": e["total"]["cache_hits"], "rounds": e["correction_rounds"],
                     "wall_time_sec": e["total"]["wall_time_sec"],
                     "event_f1_relaxed": r["final"]["events"]["relaxed"]["f1"],
                     "ordering_accuracy": r["final"]["temporal"]["ordering_accuracy"]})
    return rows
