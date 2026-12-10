"""Map the system's entities to ground-truth people through mentions, never through literal ids.

A ground-truth mention is one person in one evidence item (person, evidence_id, description). Inside each
evidence item the system's ER mentions are assigned to the ground-truth mentions one-to-one (Hungarian) by name
and description similarity. A ground-truth mention the system never produced stays in the evaluation as a unit
with no system entity (it is not dropped), so missing mentions lower ER recall.

Keys without evidence references (text scenarios) are matched by alias: a system mention whose name fuzzy-matches
a person's name or account alias is that person's mention.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

from rapidfuzz import fuzz

from .common import hungarian
from .schema import GroundTruth


@dataclass
class Unit:
    gold: str                       # ground-truth person id
    sys: Optional[str]              # system entity id, None if the system has no mention for it
    evidence_id: Optional[str]
    description: str
    sys_mention: Optional[str] = None
    score: float = 0.0


@dataclass
class EntityAlignment:
    units: list = field(default_factory=list)
    entity_to_person: dict = field(default_factory=dict)
    extra_mentions: list = field(default_factory=list)      # system person mentions matching no ground truth
    by_mention: dict = field(default_factory=dict)          # system mention id -> Unit


def system_mentions(er: dict) -> list[dict]:
    ent_of = {m: e["entity_id"] for e in er.get("canonical_entities", []) for m in e.get("mention_ids", [])}
    types = {e["entity_id"]: e.get("entity_type") for e in er.get("canonical_entities", [])}
    out = []
    for m in (er.get("identity_graph") or {}).get("mentions", []):
        described = " ".join(str(x) for x in (m.get("described") or []) + (m.get("looks") or []))
        out.append({"mention_id": m["mention_id"], "evidence_id": m.get("file"), "entity": ent_of.get(m["mention_id"]),
                    "name": m.get("name") or m.get("label") or "", "text": f"{m.get('label', '')} {described}".strip(),
                    "type": m.get("entity_type") or types.get(ent_of.get(m["mention_id"]))})
    if not out:                    # no identity graph: one mention per (entity, evidence label)
        for e in er.get("canonical_entities", []):
            for i, lab in enumerate(e.get("labels") or [[None, e.get("primary_alias", "")]]):
                ev, text = (lab + [None, ""])[:2] if isinstance(lab, list) else (None, str(lab))
                out.append({"mention_id": f"{e['entity_id']}#{i}", "evidence_id": ev, "entity": e["entity_id"],
                            "name": text or e.get("primary_alias", ""), "text": text or "", "type": e.get("entity_type")})
    return out


def _score(sys_m: dict, name: str, desc: str, sim) -> float:
    by_name = fuzz.token_set_ratio(sys_m["name"].lower(), name.lower()) / 100 if sys_m["name"] and name else 0.0
    by_desc = fuzz.token_set_ratio(sys_m["name"].lower(), desc.lower()) / 100 if sys_m["name"] and desc else 0.0
    by_meaning = sim.pair(sys_m["text"] or sys_m["name"], f"{desc} {name}".strip()) if sim else 0.0
    return max(by_name, by_desc, by_meaning)


def align(gt: GroundTruth, er: dict, sim, cfg: dict) -> EntityAlignment:
    cut, alias_cut = cfg["entity_alignment"]["min_score"], cfg["entity_alignment"]["alias_fuzzy"]
    sys_ms = system_mentions(er)
    out = EntityAlignment()
    used = set()
    with_evidence = any(m.evidence_id for p in gt.people for m in p.mentions)
    if with_evidence:
        gold_by_ev = defaultdict(list)
        for p in gt.people:
            for m in p.mentions:
                gold_by_ev[m.evidence_id].append((p, m))
        sys_by_ev = defaultdict(list)
        for m in sys_ms:
            sys_by_ev[m["evidence_id"]].append(m)
        for ev, golds in gold_by_ev.items():
            cands = sys_by_ev.get(ev, [])
            matrix = [[_score(s, p.name, m.description, sim) for s in cands] for p, m in golds]
            pairs = dict(hungarian(matrix, cut)) if cands else {}
            for gi, (p, m) in enumerate(golds):
                si = pairs.get(gi)
                s = cands[si] if si is not None else None
                u = Unit(p.person_id, s["entity"] if s else None, ev, m.description,
                         s["mention_id"] if s else None, matrix[gi][si] if s else 0.0)
                out.units.append(u)
                if s:
                    used.add(s["mention_id"])
                    out.by_mention[s["mention_id"]] = u
    else:
        seen = set()
        for s in sys_ms:
            best, best_pid = 0, None
            for p in gt.people:
                for m in p.mentions:
                    r = fuzz.token_set_ratio(s["name"].lower(), m.description.lower())
                    if r > best:
                        best, best_pid = r, p.person_id
            if best >= alias_cut:
                u = Unit(best_pid, s["entity"], s["evidence_id"], s["name"], s["mention_id"], best / 100)
                out.units.append(u)
                out.by_mention[s["mention_id"]] = u
                used.add(s["mention_id"])
                seen.add(best_pid)
        for p in gt.people:
            if p.person_id not in seen:
                out.units.append(Unit(p.person_id, None, None, p.name))
    out.extra_mentions = [m for m in sys_ms if m["mention_id"] not in used and m.get("type") in (None, "person")]
    votes = defaultdict(Counter)
    for u in out.units:
        if u.sys:
            votes[u.sys][u.gold] += 1
    out.entity_to_person = {e: c.most_common(1)[0][0] for e, c in votes.items()}
    return out


def entity_for(alignment: EntityAlignment, sys_ms: list[dict], evidence_id: Optional[str], description: str,
               sim, cut: float) -> Optional[str]:
    """The system entity holding the mention best matching (evidence_id, description), for rubric identity checks."""
    cands = [m for m in sys_ms if evidence_id is None or m["evidence_id"] == evidence_id]
    scored = [(_score(m, "", description, sim), m) for m in cands]
    best = max(scored, key=lambda x: x[0], default=(0, None))
    return best[1]["entity"] if best[1] and best[0] >= cut else None
