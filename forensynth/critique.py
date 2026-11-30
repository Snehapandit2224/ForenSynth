"""Critique agent (§6.6): meaning-level and story-level problems only.

Hard rules (identity, time feasibility) belong to the checkers; their findings are passed
through, never re-derived. Every finding cites evidence ids or it is dropped; duplicates are
removed by (kind, evidence set).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field

from forensynth.agents.base import AgentContext
from forensynth.er.resolver import ERResult
from forensynth.llm import LLMOutputInvalid, LLMUnavailable
from forensynth.models import Card, Finding
from forensynth.prompts import prompt
from forensynth.schemas import CaseSchema
from forensynth.timeline.build import TimelineResult, role_said

HUMAN_KINDS = {"unresolved_explanations", "fused_group", "human_answer_clash"}


class _Meaning(BaseModel):
    model_config = ConfigDict(extra="ignore")
    findings: List[Dict] = Field(default_factory=list)


@dataclass
class CritiqueResult:
    findings: List[Finding]
    reexamine_pairs: List[Tuple[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def blocking(self) -> List[Finding]:
        return [f for f in self.findings if f.severity == "blocking"]


def _f(fid, kind, sev, ev, detail) -> Finding:
    return Finding(finding_id=fid, kind=kind, severity=sev, evidence_ids=sorted(set(ev)), detail=detail,
                   raised_by="critique")


def critique(ctx: AgentContext, cards: Sequence[Card], er: ERResult, tl: TimelineResult, schema: CaseSchema,
             upstream: Sequence[Finding], people_counts: Dict[str, int]) -> CritiqueResult:
    index = {c.card_id: c for c in cards}
    out: List[Finding] = list(upstream) + list(er.findings) + list(tl.findings)
    notes: List[str] = []

    for cl in tl.claims:                                   # statements against evidence
        if cl.status == "contradicted" and cl.card_id in index:
            ev = next((e for e in tl.events if e.event_id == cl.about_event), None)
            out.append(_f(f"stmt:{cl.claim_id}", "statement_contradicted", "major",
                          [cl.card_id] + (ev.card_ids if ev else []),
                          f"'{index[cl.card_id].grounding.quote}' is contradicted: {cl.detail}"))
        if cl.claim_id.startswith("FR") and cl.status != "supported":
            out.append(_f(f"fr:{cl.claim_id}", "first_report_claim_unsupported", "minor", [cl.card_id],
                          f"first-report claim not backed by other evidence: {cl.detail}"))

    for e in tl.events:                                    # head-counts
        stated = [index[c].count for c in e.card_ids if c in index and index[c].count]
        if not stated:
            continue
        observed = [index[c] for c in e.card_ids if c in index and index[c].basis == "observed"]
        observed_actors = len({(c.source_id, c.mention) for c in observed})       # per footage, who did it
        per_clip = max((sum(1 for c in observed if c.source_id == s) for s in {c.source_id for c in observed}), default=0)
        visible = max((people_counts[c.source_id] for c in observed if c.source_id in people_counts), default=None)
        for n in stated:
            if visible is not None and n > visible:
                out.append(_f(f"count:{e.event_id}", "head_count_mismatch", "major", e.card_ids,
                              f"a source says {n} people; at most {visible} were in view in the footage"))
            elif observed and n > per_clip:
                out.append(_f(f"count:{e.event_id}", "head_count_mismatch", "major", e.card_ids,
                              f"a source says {n} people; the footage shows {per_clip} doing this "
                              f"({observed_actors} sighting(s) across clips)"))

    serious = {et.name for et in schema.event_types if et.serious}
    for e in tl.events:
        if e.event_type in serious and e.level in ("E1", "E2"):
            out.append(_f(f"single:{e.event_id}", "single_source_serious", "major", e.card_ids,
                          f"'{e.event_type}' rests on a single source or the first report only ({e.level})"))
        if e.prompted_only:
            out.append(_f(f"prompted:{e.event_id}", "prompted_only", "minor", e.card_ids,
                          "found only when the examiner was told what to look for"))
    for c in cards:                                       # checklist answers seen only when prompted
        if "prompted_only" in c.flags:
            out.append(_f(f"prompted:{c.card_id}", "prompted_only", "minor", [c.card_id],
                          f"{c.description}: seen only when the examiner was told what to look for"))

    if len(tl.hypotheses) > 1 and not tl.unresolved:      # review the losing explanations
        win, lose = tl.hypotheses[0], tl.hypotheses[1]
        ev = sorted({c for k in lose.links_off + win.links_off for c in k}) or [tl.events[0].card_ids[0]]
        out.append(_f("rivals:review", "losing_explanation_review", "minor", ev,
                      f"{win.hypothesis_id} chosen over {lose.hypothesis_id}: scores {win.score} vs {lose.score} "
                      "(contradicted cards, extra events, non-zero offsets, suggested offsets)"))

    labels = {e.entity_id: e.label for e in er.entities}
    for eid, roles in sorted(tl.described_roles.items()):  # a person described in conflicting roles
        names = {r["role_name"] for r in roles if r["role_name"]}
        for a, b in schema.role_conflicts:
            if a in names and b in names:
                said = "; ".join(role_said(r) for r in roles if r["role_name"] in (a, b))
                out.append(_f(f"roles:{eid}:{a}|{b}", "role_clash", "major", [r["card_id"] for r in roles],
                              f"{labels.get(eid, eid)} is described as {said}. Roles are never identity evidence: "
                              "check whether these are one person, or whether a role is wrong"))

    out += _meaning_pass(ctx, tl, index, notes)

    reexamine = []
    actor_mentions = {f"{index[c].source_id}:{index[c].mention}" for e in tl.events if e.level in ("E4", "E5")
                      for c in e.card_ids if c in index}
    for lk in er.links:
        if lk.status == "possible" and (lk.a in actor_mentions or lk.b in actor_mentions):
            reexamine.append(tuple(sorted((lk.a, lk.b))))

    seen_keys: Set[Tuple[str, Tuple[str, ...]]] = set()
    unique = []
    for f in out:
        k = (f.kind, tuple(f.evidence_ids))
        if k not in seen_keys:
            seen_keys.add(k)
            unique.append(f)
    return CritiqueResult(findings=unique, reexamine_pairs=sorted(set(reexamine)), notes=notes)


def _meaning_pass(ctx: AgentContext, tl: TimelineResult, index, notes) -> List[Finding]:
    if not ctx.llm.available:
        return []
    pv, system = prompt("critique.meaning")
    lines = [f"{e.event_id} {e.event_type} ({e.level}) cards {e.card_ids}" for e in tl.events]
    lines += [f"card {cid}: {c.description} [quote: {c.grounding.quote or 'frames'}]" for cid, c in sorted(index.items())]
    try:
        res = ctx.llm.call("critique.meaning", pv, system, "\n".join(lines), kind="reasoning", script_key="timeline",
                           schema=_Meaning)
    except (LLMUnavailable, LLMOutputInvalid) as e:
        notes.append(f"meaning-level pass not run ({e})")
        return []
    out = []
    for i, f in enumerate(_Meaning.model_validate(res.data).findings, start=1):
        ev = [x for x in f.get("evidence_ids", []) if x in index]
        if not ev:
            notes.append(f"dropped an uncited meaning finding: {f.get('detail')!r}")
            continue
        sev = f.get("severity") if f.get("severity") in ("major", "minor") else "minor"
        out.append(_f(f"meaning:{i}", "meaning_contradiction", sev, ev, str(f.get("detail", ""))))
    return out
