"""Align predicted events with ground-truth events, independent of wording, fixed event categories and order.

Pair score (each feature in [0, 1]; a feature the ground truth cannot provide is left out and the weights
renormalised):
    semantic          cosine similarity of the descriptions (MiniLM)
    participants      share of the ground-truth participants the prediction names (through the entity alignment)
    evidence          share of the ground-truth evidence items the prediction cites
    objects_location  share of the ground-truth object and place words the prediction mentions
A negation mismatch ("did not enter" vs "entered") vetoes the pair. Embedding similarity alone never makes a
full match: full also needs semantic >= its own floor, participants >= 0.5 and at least one shared evidence item
(when the ground truth has them).

Timestamps never block a match: they only add a tie-break (at most time_tiebreak_max) to the assignment, so a
repeated action matches its own occurrence. Order is never used.

Steps: (1) one-to-one assignment (Hungarian, SciPy) of pairs scoring at least `partial`; (2) each left-over
prediction is a duplicate (near-identical to the prediction already matched to that event), an over-segment
(another part of an already-matched event: one-to-many), a further match (an event still unmatched), or else
unsupported (no evidence behind it, or an allegation presented as observed) or incorrect; (3) a matched
prediction that also fully covers a still-unmatched event under-segments it (many-to-one).
Pairs near a threshold go to the review queue; stored human decisions override the automatic class.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .common import hungarian, negated, overlap, parse_time, tokens, tz_of
from .reviews import Reviews, fingerprint


@dataclass
class PredEvent:
    id: str
    text: str
    persons: set
    roles: dict
    evidence: set
    time: object
    negated: bool
    supported: bool
    basis: str
    raw: dict
    fp: str


@dataclass
class EventAlignment:
    matches: list = field(default_factory=list)          # {pred, gt, cls, score, features, forced}
    duplicates: list = field(default_factory=list)       # {pred, gt, of}
    over_segments: list = field(default_factory=list)    # {pred, gt}
    under_segments: list = field(default_factory=list)   # {pred, gt}: gt also covered by pred matched elsewhere
    unsupported: list = field(default_factory=list)      # pred ids
    incorrect: list = field(default_factory=list)        # pred ids
    missing: list = field(default_factory=list)          # gt ids
    ambiguous: list = field(default_factory=list)
    preds: dict = field(default_factory=dict)            # pred id -> PredEvent
    gt_of_pred: dict = field(default_factory=dict)       # pred id -> gt id (matches and over-segments)
    pred_of_gt: dict = field(default_factory=dict)       # gt id -> primary pred id


def pred_events(tl: dict, observations: dict, entity_to_person: dict, case_tz) -> dict:
    out = {}
    for e in tl.get("events", []):
        obs = [observations.get(o, {}) for o in e.get("obs_ids", [])]
        evidence = {o.get("evidence_id") for o in obs} - {None}
        has_support = bool(evidence or [q for q in e.get("evidence_quotes") or [] if q])
        alleged_as_fact = bool(e.get("fir_only")) and e.get("basis") == "observed"
        types = " ".join(t.lower() for t in e.get("event_types") or [e.get("event_type") or ""] if t and t != "OTHER")
        text = f"{e.get('content', '')} {types}".strip()
        persons = {entity_to_person[x] for x in e.get("people") or [e.get("entity_id")] if x in entity_to_person}
        roles = {entity_to_person[x]: r for x, r in (e.get("people_roles") or {}).items() if x in entity_to_person}
        out[e["event_id"]] = PredEvent(
            e["event_id"], text, persons, roles, evidence, parse_time(e.get("timestamp"), case_tz),
            bool(e.get("denial")) or negated(e.get("content", "")), has_support and not alleged_as_fact,
            e.get("basis") or "unknown", e,
            fingerprint(e.get("content"), sorted(e.get("obs_ids", [])), sorted(evidence), e.get("timestamp")))
    return out


def align(gt, tl: dict, observations: dict, entity_to_person: dict, sim, cfg: dict, reviews: Reviews) -> EventAlignment:
    c = cfg["event_alignment"]
    tz = tz_of(gt.timezone or "")
    preds = pred_events(tl, observations, entity_to_person, tz)
    P, G = list(preds.values()), list(gt.events)
    out = EventAlignment(preds=preds)
    if not P or not G:
        out.missing = [g.event_id for g in G]
        out.incorrect = [p.id for p in P if p.supported]
        out.unsupported = [p.id for p in P if not p.supported]
        return out
    S = sim.matrix([p.text for p in P], [g.description for g in G])
    gtime = [parse_time(g.time.point or g.time.earliest, tz) for g in G]
    gpart = [{x.person_id for x in g.participants} for g in G]
    gev = [{r.evidence_id for r in g.evidence} for g in G]
    gobj = [tokens(" ".join(g.objects + [g.location or ""])) for g in G]
    gneg = [negated(g.description) for g in G]

    def feats(i, j):
        p = P[i]
        f = {"semantic": S[i][j],
             "participants": overlap(p.persons, gpart[j]),
             "evidence": overlap(p.evidence, gev[j]),
             "objects_location": overlap(tokens(p.text + " " + str(p.raw.get("location") or "")), gobj[j])}
        w = {k: c["weights"][k] for k, v in f.items() if v is not None}
        score = 0.0 if p.negated != gneg[j] else sum(c["weights"][k] * f[k] for k in w) / sum(w.values())
        return round(score, 4), f

    def classify(score, f):
        full, part = c["full"], c["partial"]
        if (score >= full["score"] and f["semantic"] >= full["semantic"]
                and (f["participants"] is None or f["participants"] >= full["participants"])
                and (f["evidence"] is None or f["evidence"] >= full["evidence"])):
            return "full"
        if score >= part["score"] and f["semantic"] >= part["semantic"]:
            return "partial"
        return "none"

    F = [[feats(i, j) for j in range(len(G))] for i in range(len(P))]
    forced = {}
    A = []
    for i, p in enumerate(P):
        row = []
        for j, g in enumerate(G):
            score = F[i][j][0]
            d = reviews.get("event", p.fp, g.event_id)
            if d in ("full", "partial"):
                forced[(i, j)], score = d, 1.0
            elif d == "none":
                forced[(i, j)], score = d, 0.0
            if p.time and gtime[j]:
                score += c["time_tiebreak_max"] * math.exp(-abs((p.time - gtime[j]).total_seconds()) / c["time_tiebreak_scale_sec"])
            row.append(score)
        A.append(row)

    margin = c["ambiguous_margin"]
    near = lambda s: any(abs(s - t) < margin for t in (c["partial"]["score"], c["full"]["score"]))
    matched_p, matched_g = {}, {}
    for i, j in hungarian(A, c["partial"]["score"]):
        score, f = F[i][j]
        cls = forced.get((i, j)) or classify(score, f)
        if cls == "none":
            continue
        matched_p[i], matched_g[j] = j, i
        out.matches.append({"pred": P[i].id, "gt": G[j].event_id, "cls": cls, "score": score, "features": f,
                            "forced": (i, j) in forced})
        if (i, j) not in forced and near(score):
            out.ambiguous.append({"pred": P[i].id, "gt": G[j].event_id, "auto": cls, "score": score})
            reviews.ask("event", P[i].fp, G[j].event_id, {"pred": P[i].text, "gt": G[j].description, "auto": cls,
                                                          "score": score, "features": f})

    pp = {}
    def psim(i, k):
        if (i, k) not in pp:
            pp[(i, k)] = sim.pair(P[i].text, P[k].text)
        return pp[(i, k)]

    for i, p in enumerate(P):
        if i in matched_p:
            continue
        cands = [(F[i][j][0], j) for j in range(len(G))
                 if forced.get((i, j)) != "none" and classify(*F[i][j]) != "none"]
        if not cands:
            best = max(F[i][j][0] for j in range(len(G)))
            if near(best):
                j = max(range(len(G)), key=lambda j: F[i][j][0])
                out.ambiguous.append({"pred": p.id, "gt": G[j].event_id, "auto": "none", "score": best})
                reviews.ask("event", p.fp, G[j].event_id, {"pred": p.text, "gt": G[j].description, "auto": "none",
                                                          "score": best, "features": F[i][j][1]})
            (out.unsupported if not p.supported else out.incorrect).append(p.id)
            continue
        _, j = max(cands)
        d = reviews.get("event", p.fp, G[j].event_id)
        if j not in matched_g and d not in ("duplicate", "over_segment"):
            score, f = F[i][j]
            matched_p[i], matched_g[j] = j, i
            out.matches.append({"pred": p.id, "gt": G[j].event_id, "cls": d if d in ("full", "partial") else classify(score, f),
                                "score": score, "features": f, "forced": d is not None})
            continue
        k = matched_g.get(j)
        same_obs = k is not None and set(p.raw.get("obs_ids", [])) <= set(P[k].raw.get("obs_ids", []))
        if d == "duplicate" or (d is None and k is not None and (same_obs or psim(i, k) >= c["duplicate_semantic"])):
            out.duplicates.append({"pred": p.id, "gt": G[j].event_id, "of": P[k].id if k is not None else None})
        else:
            out.over_segments.append({"pred": p.id, "gt": G[j].event_id})
            out.gt_of_pred[p.id] = G[j].event_id

    for i, j in matched_p.items():
        out.gt_of_pred[P[i].id] = G[j].event_id
        out.pred_of_gt[G[j].event_id] = P[i].id
    covered = {}
    for j, g in enumerate(G):
        if j in matched_g:
            continue
        best = max(((F[i][j][0], i) for i in matched_p if F[i][j][0] >= c["under_segment_score"]
                    and classify(*F[i][j]) != "none"), default=None)
        if best:
            covered[g.event_id] = P[best[1]].id
            out.under_segments.append({"pred": P[best[1]].id, "gt": g.event_id})
    out.missing = [g.event_id for j, g in enumerate(G) if j not in matched_g and g.event_id not in covered]
    return out
