"""Temporal reasoning metrics.

Ground-truth relations between eligible events (occurred, reconstructable), for each pair (a, b) in key order:
  from times      instants with uncertainty [lo, hi]: before if hi_a < lo_b; simultaneous if both exact and equal
                  (within simultaneous_sec); otherwise UNDETERMINED by the times. With durations on both: before /
                  after / simultaneous / overlaps (during and contains count as overlaps).
  explicit        relations from the key or the overlay; `unknowable` marks a pair the evidence cannot order.
  implied         transitive closure of before (through simultaneous groups), NetworkX.
Establishable pairs: a definite relation and not unknowable. Undetermined pairs (not annotated, times do not
settle them) are left out entirely and counted.

System relations come only from the timeline's asserted BEFORE / SIMULTANEOUS edges and their closure (never
from display order or bare timestamps), between the primary predictions matched to the two events.

    ordering accuracy  = correct / establishable pairs with both events matched   (no relation = incorrect)
    end-to-end recall  = correct / all establishable pairs                        (unmatched events = incorrect)
    relation P/R/F1    : asserted = definite system relations between matched events (including pairs the
                         ground truth marks unknowable: an unsupported definite order is a false positive);
                         P = correct asserted / asserted, R = correct / establishable matched pairs;
                         also per relation type (before, after, simultaneous, overlaps)
    MAE                = mean |t_pred - [lo, hi]| (0 inside the interval) over matched events with both times
    accuracy@tol       = share with error <= tol, over events whose ground-truth precision is <= tol (else N/A)
    temporal IoU       = |pred ∩ gt| / |pred ∪ gt| for events with a duration in both (else N/A)
"""
from __future__ import annotations

from itertools import combinations

import networkx as nx

from .common import NA, f1, mean, parse_time, prf, ratio, tz_of

TYPES = ("before", "after", "simultaneous", "overlaps")
FLIP = {"before": "after", "after": "before", "simultaneous": "simultaneous", "overlaps": "overlaps",
        "during": "contains", "contains": "during", "unknowable": "unknowable"}


def _interval(e, tz):
    lo = parse_time(e.time.earliest or e.time.point, tz)
    hi = parse_time(e.time.latest or e.time.point, tz)
    return lo, hi


def gold_relations(gt, cfg: dict) -> tuple[dict, dict, int]:
    """{(a, b): relation} for establishable pairs, {(a, b): 'unknowable'|'undetermined'} for the rest, and how
    many relations were implied by transitivity."""
    tz = tz_of(gt.timezone or "")
    ev = [e for e in gt.events if e.occurred != "no" and e.reconstructable != "none"]
    idx = {e.event_id: i for i, e in enumerate(gt.events)}
    eps = cfg["temporal"]["simultaneous_sec"]
    rel, unknown = {}, {}

    def put(a, b, r):
        if idx[a] > idx[b]:
            a, b, r = b, a, FLIP[r]
        if r in ("during", "contains"):
            r = "overlaps"
        rel[(a, b)] = r

    for a, b in combinations(ev, 2):
        if a.duration and b.duration:
            s1, e1, s2, e2 = (parse_time(x, tz) for x in (a.duration.start, a.duration.end, b.duration.start, b.duration.end))
            if None not in (s1, e1, s2, e2):
                put(a.event_id, b.event_id, "before" if e1 <= s2 else "after" if e2 <= s1 else
                    "simultaneous" if (s1, e1) == (s2, e2) else "overlaps")
                continue
        (lo1, hi1), (lo2, hi2) = _interval(a, tz), _interval(b, tz)
        if None in (lo1, hi1, lo2, hi2):
            continue
        exact = lo1 == hi1 and lo2 == hi2 and (a.time.precision_sec or 1) <= 1 and (b.time.precision_sec or 1) <= 1
        if hi1 < lo2 and not (exact and abs((lo2 - hi1).total_seconds()) <= eps):
            put(a.event_id, b.event_id, "before")
        elif hi2 < lo1 and not (exact and abs((lo1 - hi2).total_seconds()) <= eps):
            put(a.event_id, b.event_id, "after")
        elif exact and abs((lo1 - lo2).total_seconds()) <= eps:
            put(a.event_id, b.event_id, "simultaneous")
    eligible = {e.event_id for e in ev}
    for r in gt.temporal:
        if r.a in eligible and r.b in eligible:
            if r.relation == "unknowable":
                key = (r.a, r.b) if idx[r.a] < idx[r.b] else (r.b, r.a)
                rel.pop(key, None)
                unknown[key] = "unknowable"
            else:
                put(r.a, r.b, r.relation)
    implied = {k: v for k, v in _closure(rel, idx).items() if k not in rel and k not in unknown}
    rel.update(implied)
    for a, b in combinations(sorted(eligible, key=idx.get), 2):
        if (a, b) not in rel and (a, b) not in unknown:
            unknown[(a, b)] = "undetermined"
    return rel, unknown, len(implied)


def _closure(rel: dict, idx: dict) -> dict:
    """Implied before/after/simultaneous relations: closure of before through simultaneous groups."""
    uf = nx.Graph()
    uf.add_nodes_from({x for k in rel for x in k})
    uf.add_edges_from(k for k, r in rel.items() if r == "simultaneous")
    group = {n: min(c, key=idx.get) for c in nx.connected_components(uf) for n in c}
    g = nx.DiGraph()
    g.add_nodes_from(set(group.values()))
    for (a, b), r in rel.items():
        if r == "before":
            g.add_edge(group[a], group[b])
        elif r == "after":
            g.add_edge(group[b], group[a])
    out = {}
    if not nx.is_directed_acyclic_graph(g):
        return out
    reach = {n: nx.descendants(g, n) for n in g}
    nodes = sorted(group, key=idx.get)
    for a, b in combinations(nodes, 2):
        ga, gb = group[a], group[b]
        if ga == gb:
            out[(a, b)] = "simultaneous"
        elif gb in reach[ga]:
            out[(a, b)] = "before"
        elif ga in reach[gb]:
            out[(a, b)] = "after"
    return out


def predicted_relation_fn(tl: dict):
    """f(pred_a, pred_b) -> before | after | simultaneous | None, from the timeline's asserted edges only."""
    edges = (tl.get("timeline_graph") or {}).get("edges") or []
    sim = nx.Graph()
    for e in edges:
        if "kind" not in e and str(e.get("relation", "")).upper() == "SIMULTANEOUS":
            sim.add_edge(e["source"], e["target"])
    for e in tl.get("events", []):
        for other in e.get("same_moment_as") or []:
            sim.add_edge(e["event_id"], other)
    group = {n: min(c) for c in nx.connected_components(sim) for n in c}
    gid = lambda n: group.get(n, n)
    g = nx.DiGraph()
    for e in edges:
        if "kind" not in e and str(e.get("relation", "")).upper() == "BEFORE":
            g.add_edge(gid(e["source"]), gid(e["target"]))
    reach = {n: nx.descendants(g, n) for n in g}

    def rel(a, b):
        ga, gb = gid(a), gid(b)
        if ga == gb:
            return "simultaneous"
        ab, ba = gb in reach.get(ga, ()), ga in reach.get(gb, ())
        if ab and ba:
            return "conflict"
        return "before" if ab else "after" if ba else None
    return rel


def evaluate(gt, al, tl: dict, cfg: dict) -> dict:
    gold, unknown, n_implied = gold_relations(gt, cfg)
    pred_rel = predicted_relation_fn(tl)
    matched = al.pred_of_gt
    correct_matched, wrong, correct_pairs = 0, [], []
    est_matched = 0
    asserted = tp = 0
    per = {t: {"tp": 0, "pred": 0, "gold": 0} for t in TYPES}
    unsupported_assertions = []
    universe = list(gold.items()) + [(k, v) for k, v in unknown.items() if v == "unknowable"]
    for (a, b), g in universe:
        if a not in matched or b not in matched:
            continue
        p = pred_rel(matched[a], matched[b])
        definite = p in ("before", "after", "simultaneous")
        if g == "unknowable":
            if definite:
                asserted += 1
                per[p]["pred"] += 1
                unsupported_assertions.append({"a": a, "b": b, "gold": g, "pred": p})
            continue
        est_matched += 1
        per[g]["gold"] += 1
        if definite:
            asserted += 1
            per[p]["pred"] += 1
        if p == g:
            correct_matched += 1
            correct_pairs.append([a, b])
            tp += 1
            per[g]["tp"] += 1
        else:
            wrong.append({"a": a, "b": b, "gold": g, "pred": p or "no relation",
                          "pred_events": [matched[a], matched[b]]})
    rel_prf = prf(tp, asserted, est_matched)
    times = _timestamps(gt, al, cfg)
    return {
        "ordering_accuracy": ratio(correct_matched, est_matched),
        "end_to_end_recall": ratio(correct_matched, len(gold)),
        "relations": rel_prf,
        "relations_by_type": {t: prf(v["tp"], v["pred"], v["gold"]) for t, v in per.items()},
        "pairs": {"establishable": len(gold), "establishable_matched": est_matched,
                  "unknowable": sum(1 for v in unknown.values() if v == "unknowable"),
                  "undetermined_excluded": sum(1 for v in unknown.values() if v == "undetermined"),
                  "implied_by_transitivity": n_implied},
        "incorrect_relations": wrong,
        "correct_pairs": correct_pairs,
        "unsupported_definite_assertions": unsupported_assertions,
        **times,
    }


def _timestamps(gt, al, cfg: dict) -> dict:
    tz = tz_of(gt.timezone or "")
    events = {e.event_id: e for e in gt.events}
    errs, rows, ious = [], [], []
    for gid, pid in al.pred_of_gt.items():
        e, p = events[gid], al.preds[pid]
        if e.occurred == "no" or e.reconstructable == "none":
            continue
        lo, hi = _interval(e, tz)
        if p.time and lo and hi:
            err = 0.0 if lo <= p.time <= hi else min(abs((p.time - lo).total_seconds()), abs((p.time - hi).total_seconds()))
            prec = max(e.time.precision_sec or 1.0, (hi - lo).total_seconds())
            errs.append((err, prec))
            rows.append({"gt": gid, "pred": pid, "error_sec": round(err, 1), "gt_precision_sec": prec})
        d = p.raw.get("duration") or {}
        ps, pe = parse_time(d.get("start"), tz), parse_time(d.get("end"), tz)
        if e.duration and ps and pe:
            gs, ge = parse_time(e.duration.start, tz), parse_time(e.duration.end, tz)
            inter = max(0.0, (min(pe, ge) - max(ps, gs)).total_seconds())
            union = (max(pe, ge) - min(ps, gs)).total_seconds()
            ious.append(inter / union if union > 0 else 1.0)
    acc = {}
    for tol in cfg["temporal"]["tolerances_sec"]:
        usable = [err for err, prec in errs if prec <= tol]
        acc[f"{tol}s"] = {"accuracy": ratio(sum(1 for x in usable if x <= tol), len(usable)), "events": len(usable)}
    srt = sorted(e for e, _ in errs)
    return {"mae_sec": mean([e for e, _ in errs]),
            "median_error_sec": NA if not srt else srt[len(srt) // 2],
            "accuracy_within": acc, "timestamp_rows": rows,
            "temporal_iou": mean(ious), "temporal_iou_events": len(ious)}
