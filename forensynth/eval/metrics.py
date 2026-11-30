"""Metrics (§11.3). Answer keys are read here and only here (I12).

Key format (JSON): people {pid: {mentions: ["S01:name", ...]}}, identity_links [{a, b, same:
true|false|"undetermined"}], events [{type, sources, time_range}], recorders {rid: {true_offset}},
expected_findings [kind, ...]. See examples/demo_case.py.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from forensynth import times


def _prf(tp: int, n_pred: int, n_gold: int) -> Dict[str, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def moment_scores(events: Sequence[Dict[str, Any]], cards: Dict[str, Dict[str, Any]], key: Dict[str, Any]) -> Dict[str, float]:
    """A predicted event matches a key event when the type is the same, they share a source,
    and (when both are timed) their time windows overlap. One-to-one, greedy by shared sources."""
    gold = key.get("events", [])
    preds = [e for e in events if e.get("event_type") not in ("other", "out_of_scope")]
    pairs = []
    for i, e in enumerate(preds):
        psrc = {cards[c]["source_id"] for c in e["card_ids"] if c in cards}
        for j, g in enumerate(gold):
            if e["event_type"] != g["type"]:
                continue
            shared = psrc & set(g.get("sources", []))
            if not shared or not _overlap(e, g):
                continue
            pairs.append((len(shared), i, j))
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            tp += 1
    return _prf(tp, len(preds), len(gold))


def _overlap(e: Dict[str, Any], g: Dict[str, Any]) -> bool:
    if not e.get("start") or not e.get("end") or not g.get("time_range"):
        return True
    lo, hi = (times.parse_datetime(x) for x in g["time_range"])
    s = times.parse_datetime(e["start"][0])
    f = times.parse_datetime(e["end"][1])
    return s <= hi and f >= lo


def b_cubed(mention_entity: Dict[str, str], key: Dict[str, Any]) -> Dict[str, float]:
    gold = {m: pid for pid, p in key.get("people", {}).items() for m in p.get("mentions", [])}
    ms = [m for m in gold if m in mention_entity]
    if not ms:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mentions_scored": 0}
    p_sum = r_sum = 0.0
    for m in ms:
        pred_c = {x for x in ms if mention_entity[x] == mention_entity[m]}
        gold_c = {x for x in ms if gold[x] == gold[m]}
        inter = len(pred_c & gold_c)
        p_sum += inter / len(pred_c)
        r_sum += inter / len(gold_c)
    p, r = p_sum / len(ms), r_sum / len(ms)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "mentions_scored": len(ms)}


def identity_links_scores(mention_entity: Dict[str, str], links: Sequence[Dict[str, Any]], key: Dict[str, Any]) -> Dict[str, Any]:
    """Abstention credit (I10): on an `undetermined` pair, NOT merging is a justified abstention
    and merging is an overclaim."""
    out = {"correct": 0, "wrong": 0, "justified_abstentions": 0, "overclaims": 0, "missing": 0}
    for g in key.get("identity_links", []):
        a, b = g["a"], g["b"]
        if a not in mention_entity or b not in mention_entity:
            out["missing"] += 1
            continue
        merged = mention_entity[a] == mention_entity[b]
        if g["same"] == "undetermined":
            out["justified_abstentions" if not merged else "overclaims"] += 1
        elif merged == bool(g["same"]):
            out["correct"] += 1
        else:
            out["wrong"] += 1
    return out


def offset_scores(offsets: Sequence[Dict[str, Any]], key: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for rid, spec in key.get("recorders", {}).items():
        o = next((x for x in offsets if x["recorder_id"] == rid), None)
        true = float(spec["true_offset"])
        if o is None or o.get("lo") is None or o.get("hi") is None:
            out[rid] = {"status": o["status"] if o else "absent", "covered": None, "error_s": None}
            continue
        mid = o["chosen"] if o.get("chosen") is not None else (o["lo"] + o["hi"]) / 2
        out[rid] = {"status": o["status"], "covered": o["lo"] - 1e-6 <= true <= o["hi"] + 1e-6,
                    "error_s": round(abs(mid - true), 2), "range": [o["lo"], o["hi"]]}
    return out


def finding_scores(findings: Sequence[Dict[str, Any]], key: Dict[str, Any]) -> Dict[str, Any]:
    expected = set(key.get("expected_findings", []))
    got = {f["kind"] for f in findings}
    ignore = {"processing_failure", "duplicate_evidence", "recording_gap", "prompted_only",
              "losing_explanation_review", "missing_expected_step", "first_report_detail_not_seen"}
    false_alarms = sorted(k for k in got - expected - ignore
                          if any(f["kind"] == k and f["severity"] in ("blocking", "major") for f in findings))
    return {"caught": sorted(expected & got), "missed": sorted(expected - got), "false_alarms": false_alarms,
            "recall": round(len(expected & got) / len(expected), 4) if expected else None}
