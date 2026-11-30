"""Report and scene (§6.9), built from graph facts.

Every sentence comes from a fact with evidence ids, worded with the fixed level phrases; the
sentence checker then verifies each sentence against the facts and drops any that don't map
(I9). Labels are neutral ("Person A"). No sentence states an identity above its link level
(§5.4). The scene is a schematic demonstrative aid, never a substitute for the evidence.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from forensynth import levels
from forensynth.critique import CritiqueResult
from forensynth.er.resolver import ERResult
from forensynth.models import Card, ReviewQuestion
from forensynth.timeline.build import TimelineResult, role_said

DISCLAIMER = ("This report organises evidence for an investigator. It states how strongly the evidence supports "
              "each point; it does not decide guilt. The scene is illustrative: a demonstrative aid, not a "
              "substitute for the evidence.")


@dataclass
class Fact:
    fact_id: str
    kind: str
    sentence: str
    evidence_ids: List[str]


@dataclass
class Report:
    facts: List[Fact]
    markdown: str
    dropped: List[str] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)


def _t(dt: Optional[datetime]) -> str:
    return dt.strftime("%H:%M:%S") if dt else "?"


def _window(w) -> str:
    if not w:
        return "time not established"
    a, b = w
    return f"at {_t(a)}" if (b - a).total_seconds() < 1 else f"between {_t(a)} and {_t(b)}"


def _offset_words(o) -> str:
    if o.status == "reference":
        return f"{o.recorder_id}: reference clock"
    if o.lo is None or o.hi is None:
        return f"{o.recorder_id}: clock offset not established ({o.status})"
    lo, hi = -o.hi, -o.lo                         # ahead = negative offset
    if abs(lo) < 0.5 and abs(hi) < 0.5:
        return f"{o.recorder_id} agrees with the reference time ({o.status}, {o.support} shared event(s))"
    if lo >= 0:
        span = f"runs {lo:.0f}-{hi:.0f} s ahead" if hi - lo >= 1 else f"runs {lo:.0f} s ahead"
    elif hi <= 0:
        span = f"runs {-hi:.0f}-{-lo:.0f} s behind" if hi - lo >= 1 else f"runs {-hi:.0f} s behind"
    else:
        span = f"is within {max(abs(lo), abs(hi)):.0f} s of the reference"
    return f"{o.recorder_id} {span} ({o.status}, {o.support} shared event(s))"


def build_facts(cards: Sequence[Card], er: ERResult, tl: TimelineResult, cr: CritiqueResult,
                questions: Sequence[ReviewQuestion], provenance: Dict[str, object]) -> List[Fact]:
    ents = {e.entity_id: e for e in er.entities}
    facts: List[Fact] = []
    disputed = set()
    if tl.unresolved and len(tl.hypotheses) > 1:
        a, b = set(map(tuple, tl.hypotheses[0].links_on)), set(map(tuple, tl.hypotheses[1].links_on))
        disputed = {c for k in a ^ b for c in k}
    for e in tl.events:
        actor = next((p for p in e.participants if p.part == "actor"), None)
        who = ents[actor.entity_id].label if actor else "unidentified"
        ilvl = actor.identity_level if actor else "ID0"
        what = "did something outside the case schema" if e.event_type == "other" else e.event_type.replace("_", " ")
        text = levels.statement(f"{what} {_window(e.start)}", e.level, who, ilvl)
        extras = []
        if disputed & set(e.card_ids):
            extras.append("this grouping belongs to the leading explanation only: unresolved, see the questions")
        if actor and actor.role_hint and actor.identity_level not in ("ID0", "ID1"):
            extras.append(f"described as '{actor.role_hint}' in {actor.role_source.split('.')[0]}")
        if e.attributions:
            a = e.attributions[0]
            extras.append(f"inferred ({a.level}): most likely {ents[a.entity_id].label}, {a.reason}")
        if e.prompted_only:
            extras.append("seen only when the examiner was told what to look for")
        if e.fit_only:
            extras.append("grouped only because the times fit")
        if e.contradicted:
            extras.append("some of its sources are contradicted")
        sentence = text[0].upper() + text[1:] + (". " + "; ".join(extras) if extras else "") + "."
        facts.append(Fact(f"F-{e.event_id}", "event", sentence, e.card_ids))
    for o in tl.offsets:
        facts.append(Fact(f"F-clock-{o.recorder_id}", "clock", _offset_words(o) + ".",
                          sorted(c.card_id for c in cards if c.event_time and c.event_time.recorder_id == o.recorder_id)[:5] or [o.recorder_id]))
    for eid, roles in sorted(tl.described_roles.items()):
        if eid in ents:
            said = "; ".join(role_said(r) for r in roles)
            facts.append(Fact(f"F-roles-{eid}", "identity",
                              f"{ents[eid].label} is described as {said} (stated by those sources, not concluded).",
                              [r["card_id"] for r in roles]))
    for lk in er.links:
        if lk.status in ("accepted", "possible"):
            words = levels.IDENTITY_WORDS[lk.level]
            facts.append(Fact(f"F-id-{lk.a}|{lk.b}", "identity", f"{lk.a} and {lk.b}: {words} ({lk.level}).",
                              sorted({c for ev in lk.evidence for c in ev.card_ids}) or [lk.a, lk.b]))
    for cl in tl.claims:
        facts.append(Fact(f"F-{cl.claim_id}", "claim", f"Claim {cl.claim_id} ({cl.detail or 'statement'}): {cl.status}.",
                          [cl.card_id]))
    for f in cr.findings:
        facts.append(Fact(f"F-{f.finding_id}", "finding", f"[{f.severity}] {f.kind.replace('_', ' ')}: {f.detail}.",
                          f.evidence_ids))
    for q in questions:
        state = f"answered: {q.answer}" if q.answer else "unresolved: no answer yet"
        facts.append(Fact(f"F-{q.question_id}", "question", f"{q.question} ({state}). {q.reason}.", q.evidence_ids))
    for k, v in provenance.items():
        facts.append(Fact(f"F-prov-{k}", "provenance", f"{k}: {v}.", ["run"]))
    return facts


def check_sentences(facts: Sequence[Fact], known_ids: set) -> List[str]:
    """I9: a sentence survives only if every evidence id it cites exists."""
    bad = []
    for f in facts:
        if not f.evidence_ids or any(e not in known_ids for e in f.evidence_ids):
            bad.append(f.fact_id)
    return bad


def render(case_id: str, facts: List[Fact], known_ids: set) -> Report:
    dropped = check_sentences(facts, known_ids)
    kept = [f for f in facts if f.fact_id not in dropped]
    sections = [("event", "Timeline"), ("clock", "Clocks"), ("identity", "People and identity links"),
                ("claim", "Claims and their status"), ("finding", "Findings"), ("question", "Questions for a reviewer"),
                ("provenance", "Method and provenance")]
    lines = [f"# Evidence report: {case_id}", "", f"_{DISCLAIMER}_", ""]
    for kind, title in sections:
        part = [f for f in kept if f.kind == kind]
        if not part:
            continue
        lines += [f"## {title}", ""]
        lines += [f"- {f.sentence} `[{', '.join(f.evidence_ids)}]`" for f in part]
        lines.append("")
    lines += ["## Level scale", ""] + [f"- {k}: {v}" for k, v in reversed(list(levels.EVENT_WORDS.items()))]
    md = "\n".join(lines) + "\n"
    stats = {"sentences": len(facts), "unsupported_dropped": len(dropped),
             "unsupported_rate": (len(dropped) / len(facts)) if facts else 0.0}
    return Report(facts=kept, markdown=md, dropped=dropped, stats=stats)


def scene_svg(tl: TimelineResult, er: ERResult) -> str:
    """Schematic: one lane per location, events as boxes over their solved time windows."""
    timed = [e for e in tl.events if e.start and e.end]
    if not timed:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="60"><text x="10" y="30">No timed events.</text></svg>'
    t0 = min(e.start[0] for e in timed)
    t1 = max(e.end[1] for e in timed)
    span = max(1.0, (t1 - t0).total_seconds())
    lanes = sorted({e.location_id or "unplaced" for e in timed})
    W, lane_h, left = 900, 70, 140
    H = 60 + lane_h * len(lanes)
    ents = {e.entity_id: e.label for e in er.entities}

    def x(dt):
        return left + (W - left - 20) * (dt - t0).total_seconds() / span
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11">',
           f'<text x="10" y="18" font-size="12">Illustrative schematic (demonstrative aid, not evidence). '
           f'{html.escape(_t(t0))} to {html.escape(_t(t1))}</text>']
    for i, lane in enumerate(lanes):
        y = 40 + i * lane_h
        out.append(f'<text x="10" y="{y + 25}">{html.escape(lane)}</text>')
        out.append(f'<line x1="{left}" y1="{y + lane_h - 5}" x2="{W - 20}" y2="{y + lane_h - 5}" stroke="#ccc"/>')
    for e in timed:
        y = 40 + lanes.index(e.location_id or "unplaced") * lane_h
        x0, x1 = x(e.start[0]), max(x(e.start[0]) + 4, x(e.end[1]))
        actor = next((p for p in e.participants if p.part == "actor"), None)
        label = ents.get(actor.entity_id, "?") if actor and actor.identity_level != "ID0" else "unidentified"
        dash = ' stroke-dasharray="4,3"' if (e.attributions or e.fit_only or e.level in ("E1", "E2")) else ""
        out.append(f'<rect x="{x0:.1f}" y="{y + 8}" width="{x1 - x0:.1f}" height="30" fill="#dde8f5" stroke="#36c"{dash}/>')
        out.append(f'<text x="{x0 + 2:.1f}" y="{y + 50}">{html.escape(e.event_id)} {html.escape(e.event_type)} '
                   f'({e.level}) {html.escape(label)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def known_evidence_ids(cards: Sequence[Card], sources: Sequence[str]) -> set:
    ids = {c.card_id for c in cards} | set(sources) | {"run"}
    for c in cards:
        if c.event_time:
            ids.add(c.event_time.recorder_id)
    return ids | {f"{c.source_id}:{c.mention}" for c in cards} | \
        {f"{c.source_id}:{p.mention}" for c in cards for p in c.participants}
