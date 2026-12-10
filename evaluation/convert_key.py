"""Read an existing answer key (never modified) into the gt-1 schema, plus an optional human overlay.

Two key formats exist:
  designed case  (cases_design/<case>/answer_keys/*_answer_key_with_scoring.json): people with mentions per
                 evidence item, events with participants / time / evidence, causes, claims, unknowables, rubric
  text scenario  (scenarios/answer_keys/*.json): people, account aliases, key events in order, accepted claim
                 labels and roles

What the keys lack (reconstructability, basis, time uncertainty, durations, unknowable orders, locators) is
added by an overlay file a human writes; template() makes an empty one. Nothing is guessed: an unannotated field
stays None and the report says so.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from .common import load_config, precision_of, sha
from .schema import (CausalRelation, Claim, Duration, Event, EvidenceRef, ExpectedUncertainty, GroundTruth,
                     Mention, Participant, Person, TemporalRelation, TimeSpec)


def load(key_path: str, overlay_path: Optional[str] = None, manifest_path: Optional[str] = None,
         cfg: Optional[dict] = None) -> GroundTruth:
    cfg = cfg or load_config()
    raw_text = Path(key_path).read_text(encoding="utf-8-sig")
    key = json.loads(raw_text)
    if "events" in key and "people" in key and isinstance(key["people"], dict):
        data = _designed(key, cfg)
    elif "key_events_in_order" in key:
        data = _scenario(key)
    else:
        raise ValueError(f"{key_path}: unknown answer-key format")
    data["source"] = {"key": Path(key_path).name, "key_sha": sha(raw_text)}
    if manifest_path:
        man = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
        data["modalities"] = sorted({e.get("modality") for e in man.get("evidence", []) if e.get("modality")})
        data["timezone"] = data.get("timezone") or man.get("timezone")
    if overlay_path:
        ov_text = Path(overlay_path).read_text(encoding="utf-8-sig")
        _apply_overlay(data, json.loads(ov_text))
        data["source"].update({"overlay": Path(overlay_path).name, "overlay_sha": sha(ov_text)})
    else:
        data["warnings"].append("no annotation overlay: reconstructability, time uncertainty and unknowable orders "
                                "are not annotated (every event counted as reconstructable, every time as exact)")
    return GroundTruth(**data)


def _designed(key: dict, cfg: dict) -> dict:
    people = [Person(person_id=pid, name=p.get("name", pid), kind=p.get("kind", "person"),
                     roles=[p["role"]] if p.get("role") else [],
                     mentions=[Mention(evidence_id=e, description=d) for e, d in (p.get("appears_as") or {}).items()])
              for pid, p in key["people"].items()]
    role_of = {p.person_id: (p.roles[0] if p.roles else None) for p in people}
    events = [Event(event_id=e["event_id"], description=e.get("what", ""), event_type=e.get("event_type"),
                    participants=[Participant(person_id=w, role=role_of.get(w)) for w in e.get("who", [])],
                    evidence=[EvidenceRef(evidence_id=x) for x in e.get("evidence", [])],
                    time=TimeSpec(point=e.get("time"), precision_sec=precision_of(e.get("time"))))
              for e in key["events"]]
    non_causal = set(cfg.get("non_causal_kinds", []))
    causal = [CausalRelation(source=c["from"], target=c["to"], kind=c["kind"])
              for c in key.get("causes", []) if c.get("kind") not in non_causal]
    temporal = [TemporalRelation(a=c["from"], b=c["to"], relation="before", note=f"key cause kind '{c['kind']}'")
                for c in key.get("causes", []) if c.get("kind") in non_causal]
    scoring = key.get("scoring") or {}
    claims = [Claim(claim_id=f"F{i}", text=c["claim"], group="fir", labels=[c["truth"]])
              for i, c in enumerate(key.get("fir_claims", []), 1)]
    claims += [Claim(claim_id=f"S{i}", text=c["claim"], group="statements", labels=[c["truth"]])
               for i, c in enumerate(scoring.get("statement_claims", []), 1)]
    eo = scoring.get("expected_output") or {}
    return {"case_id": key["case_id"], "timezone": scoring.get("timezone"), "modalities": [],
            "people": people, "events": events, "temporal": temporal, "causal": causal, "claims": claims,
            "uncertainty": [ExpectedUncertainty(fact=u["fact"], expected=u["expected"])
                            for u in scoring.get("unknowable_from_evidence", [])],
            "label_synonyms": eo.get("label_synonyms") or {},
            "rubric": ({k: eo[k] for k in ("traps", "must_not_flag", "total_weight", "matching", "label_synonyms")
                        if k in eo} or None),
            "warnings": []}


def _scenario(key: dict) -> dict:
    people, by_name = [], {}

    def person(name: str, role: Optional[str] = None) -> Person:
        if name not in by_name:
            by_name[name] = Person(person_id=f"P{len(by_name) + 1}", name=name, roles=[role] if role else [],
                                   mentions=[Mention(description=name)])
            people.append(by_name[name])
        return by_name[name]

    for entry in key.get("people", []):
        m = re.match(r"^(.*?)\s*\((.*)\)\s*$", entry)
        person(m.group(1) if m else entry, m.group(2) if m else None)
    for name, accepted in (key.get("roles") or {}).items():
        person(name).roles = list(accepted)
    for alias, name in (key.get("accounts") or {}).items():
        for a in alias.split(" / "):
            if name in by_name or not name.startswith("a "):
                person(name).mentions.append(Mention(description=a.strip()))
    # the key's notes in brackets (times, caveats) are notes for a human, not part of what happened
    events = [Event(event_id=f"K{i}", description=re.sub(r"\s*\([^()]*\)", "", t).strip() or t, order_index=i)
              for i, t in enumerate(key.get("key_events_in_order", []), 1)]
    temporal = [TemporalRelation(a=events[i].event_id, b=events[i + 1].event_id, relation="before",
                                 note="key lists events in order") for i in range(len(events) - 1)]
    claims = [Claim(claim_id=f"C{i}", text=t, labels=list(labels))
              for i, (t, labels) in enumerate((key.get("claims") or {}).items(), 1)]
    return {"case_id": key["case_id"], "modalities": [], "people": people, "events": events, "temporal": temporal,
            "causal": [], "claims": claims, "uncertainty": [], "label_synonyms": {}, "rubric": None,
            "warnings": ["text-scenario key: no event times, participants or evidence references "
                         "(time, citation and event-entity metrics are N/A)"]}


def _apply_overlay(data: dict, ov: dict) -> None:
    if ov.get("case_id") and ov["case_id"] != data["case_id"]:
        raise ValueError(f"overlay is for {ov['case_id']}, not {data['case_id']}")
    by_id = {e.event_id: e for e in data["events"]}
    for eid, a in (ov.get("events") or {}).items():
        e = by_id.get(eid)
        if e is None:
            raise ValueError(f"overlay: unknown event {eid}")
        for f in ("occurred", "basis", "reconstructable", "confirmed", "location"):
            if a.get(f) is not None:
                setattr(e, f, a[f])
        if a.get("objects"):
            e.objects = list(a["objects"])
        t = a.get("time") or {}
        if any(t.get(k) is not None for k in ("earliest", "latest", "precision_sec")):
            e.time = TimeSpec(point=e.time.point, earliest=t.get("earliest"), latest=t.get("latest"),
                              precision_sec=t.get("precision_sec", e.time.precision_sec))
        if a.get("duration"):
            e.duration = Duration(**a["duration"])
        for ev_id, loc in (a.get("evidence_locators") or {}).items():
            ref = next((r for r in e.evidence if r.evidence_id == ev_id), None)
            if ref is None:
                e.evidence.append(EvidenceRef(evidence_id=ev_id, locator=loc))
            else:
                ref.locator = loc
    data["temporal"] += [TemporalRelation(**r) for r in ov.get("temporal", [])]
    data["uncertainty"] += [ExpectedUncertainty(**u) for u in ov.get("uncertainty", [])]
    if ov.get("modalities"):
        data["modalities"] = ov["modalities"]


def template(gt: GroundTruth) -> dict:
    """An empty overlay for a human annotator: every field null until they fill it in."""
    return {
        "case_id": gt.case_id,
        "_instructions": (
            "Fill in what the answer key does not say. occurred: yes|no|unknown (what actually happened). "
            "basis: observed|inferred|reported|alleged (how the evidence supports it). reconstructable: "
            "full|partial|none (can the supplied evidence establish it). confirmed: true for confirmed case facts. "
            "time: earliest/latest give the uncertainty of WHEN; duration gives how long it LASTED. "
            "evidence_locators: {evidence_id: quote, 'mm:ss-mm:ss' segment/interval, or log row}. "
            "temporal: add {a, b, relation: unknowable} for pairs the evidence cannot order, or explicit "
            "before/simultaneous/overlaps relations. Leave null what you do not know."),
        "events": {e.event_id: {"description": e.description, "occurred": None, "basis": None,
                                "reconstructable": None, "confirmed": None,
                                "time": {"earliest": None, "latest": None, "precision_sec": None},
                                "duration": None, "objects": [], "location": None, "evidence_locators": {}}
                   for e in gt.events},
        "temporal": [],
        "uncertainty": [],
    }
