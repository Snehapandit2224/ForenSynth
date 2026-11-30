"""Timeline agent (§6.5): cards + identities -> events in order, with honest times.

T1 times are already ranges on recorder clocks (field agents). T3 proposes same-moment links;
T2+T4 is one STN with recorder offsets as variables; rival explanations are ranked with the
suggested-offset rule; T5 labels events with evidence levels and tests claims. Post-solve
checks run on the solved windows. Expected order from the schema never creates an edge (I11).
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
from pydantic import BaseModel, Field

from forensynth import levels
from forensynth.agents.base import HUMAN_CLOCK, AgentContext
from forensynth.er.resolver import ERResult
from forensynth.models import (Attribution, Card, Claim, Constraint, Edge, Event, EventParticipant, Finding,
                               Hypothesis, OffsetEstimate, ReviewOption, ReviewQuestion)
from forensynth.schemas import CaseSchema
from forensynth.textutil import QUOTE_MATCH_THRESHOLD, quote_overlap
from forensynth.timeline.moments import MomentLink, candidates, is_event_card
from forensynth.timeline.network import build_network, off_var, rival_explanations
from forensynth.timeline.solver import BIG

_BASIS_RANK = {"observed": 3, "reported": 2, "inferred": 1, "claimed": 0}


class TimelineResult(BaseModel):
    events: List[Event]
    claims: List[Claim]
    offsets: List[OffsetEstimate]
    hypotheses: List[Hypothesis]
    unresolved: bool
    unresolved_reason: str
    edges: List[Edge]
    findings: List[Finding]
    review_questions: List[ReviewQuestion] = Field(default_factory=list)
    unplaced_cards: List[str] = Field(default_factory=list)
    out_of_scope_cards: List[str] = Field(default_factory=list)
    reference: Optional[str] = None
    relative_times: bool = False
    links: List[Dict] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)
    graph: Dict = Field(default_factory=dict)
    # entity id -> roles sources state about that person: [{role, role_name, card_id, source_id}]
    described_roles: Dict[str, List[Dict[str, Optional[str]]]] = Field(default_factory=dict)


def _priority(card_index: Dict[str, Card]):
    """Lower = weaker; the weakest card in a clash is the one marked contradicted."""
    def key(cid: str):
        c = card_index[cid]
        width = (c.event_time.hi - c.event_time.lo).total_seconds() if c.event_time else BIG
        return (_BASIS_RANK.get(c.basis, 0), -width, cid)
    return key


def _window(res, var_s: str, var_f: str, origin: datetime):
    if not res.feasible or var_s not in res.bounds:
        return None, None
    s_lo, s_hi = res.bounds[var_s]
    f_lo, f_hi = res.bounds[var_f]
    def dt(x):
        return origin + timedelta(seconds=x)
    return (dt(s_lo), dt(s_hi)), (dt(f_lo), dt(f_hi))


def build_timeline(ctx: AgentContext, cards: List[Card], er: ERResult, schema: CaseSchema,
                   constraints: Sequence[Constraint], brief=None) -> TimelineResult:
    th = ctx.cfg.thresholds
    index = {c.card_id: c for c in cards}
    notes: List[str] = []
    findings: List[Finding] = []
    links, lnotes, near_misses = candidates(ctx, cards, er, schema)
    notes += lnotes
    for nm in near_misses:
        if nm.kind == "whole_hours":
            hours = round(nm.gap_s / 1800.0) / 2.0
            findings.append(Finding(
                finding_id=f"clockerr:{nm.a}|{nm.b}", kind="possible_clock_error", severity="major",
                evidence_ids=[nm.a, nm.b],
                detail=(f"these look like the same act by compatible people but are about {hours:g} hours apart on "
                        "different clocks: a recorder may be set to the wrong timezone, AM/PM or daylight-saving "
                        "time. Check the recorder settings; if confirmed, record a declared offset in case.yaml"),
                raised_by="time_solver"))
            continue
        findings.append(Finding(
            finding_id=f"clash:{nm.a}|{nm.b}", kind="time_clash", severity="major", evidence_ids=[nm.a, nm.b],
            detail=(f"these look like the same act by compatible people but are {nm.gap_s:.0f} s apart, "
                    f"{nm.beyond_s:.0f} s more than clock error can explain: two separate acts, or a timing problem"),
            raised_by="time_solver"))
    disputed = {tuple(sorted(c.targets[:2])) for c in constraints if c.kind == "disputed_link" and len(c.targets) >= 2}

    solver_on = ctx.cfg.on("solver")
    if not solver_on:
        links = []                              # without the solver nothing can be grouped
        notes.append("solver off (ablation): raw times, no clocks, no grouping")
    net = build_network(cards, ctx.recorders, links, th.tau_same_moment_s,
                        offsets_on=ctx.cfg.on("offsets") and solver_on)
    notes += net.notes
    decided = [c for c in constraints if c.kind == "accept_hypothesis" and c.origin == "human"]
    if solver_on:
        rv = rival_explanations(net, links, disputed, th.max_disputed_links, ctx.cfg.on("rival_explanations"),
                                _priority(index))
        res, chosen = rv.solution, rv.chosen
        unresolved, reason, contradicted = rv.unresolved, rv.reason, set(rv.contradicted_cards)
        hyps, clashes = rv.ranked, rv.clashes
        links_on = set(chosen.links_on)
        if decided:                              # a reviewer's answer settles the explanation
            from forensynth.timeline.network import offsets_report, solve_hypothesis
            forced = [tuple(k) for k in decided[-1].payload.get("links_on", [])]
            res2, status2, _ = solve_hypothesis(net, forced, contradicted)
            if res2.feasible:
                res, links_on = res2, set(forced)
                chosen = Hypothesis(hypothesis_id="H-reviewer", links_on=sorted(forced),
                                    links_off=sorted(set(net.link_constraints) - set(forced)), feasible=True,
                                    offsets=offsets_report(net, res2, status2), contradicted_cards=sorted(contradicted))
                unresolved, reason = False, "explanation chosen by a reviewer"
                hyps = [chosen] + [h for h in hyps if h.links_on != chosen.links_on]
            else:
                findings.append(Finding(finding_id="human-clash:explanation", kind="human_answer_clash",
                                        severity="blocking", evidence_ids=sorted({c for k in forced for c in k}) or ["none"],
                                        detail="the reviewer's chosen explanation clashes with the evidence: reopened",
                                        raised_by="time_solver"))
    else:                                       # ablation: raw times, no clocks, no clashes
        from forensynth.timeline.network import solve_hypothesis
        res, status, _ = solve_hypothesis(net, [], set(), fix_offsets=False)
        chosen = Hypothesis(hypothesis_id="H-raw", links_on=[], links_off=[], feasible=res.feasible)
        unresolved, reason, contradicted, hyps, clashes, links_on = False, "solver off (ablation)", set(), [chosen], [], set()

    for clash in clashes:
        cids = sorted({t for c in clash for t in c.tags if t in index})
        if cids:
            findings.append(Finding(finding_id=f"clash:{'|'.join(cids)[:80]}", kind="time_clash", severity="major",
                                    evidence_ids=cids, detail="these times cannot all be true together: "
                                    + "; ".join(sorted(c.cid for c in clash)), raised_by="time_solver"))

    # ---------------- events: cards joined by the chosen explanation's links
    parent = {c.card_id: c.card_id for c in cards}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in sorted(links_on):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: Dict[str, List[Card]] = {}
    unplaced, out_scope = [], []
    claim_cards: List[Card] = []
    for c in sorted(cards, key=lambda c: c.card_id):
        if c.absent is not None:
            continue
        if c.speech_act in ("denied", "claim_about_witnesses", "hypothetical", "question"):
            claim_cards.append(c)
            continue
        if c.event_type == "out_of_scope":
            out_scope.append(c.card_id)
            continue
        groups.setdefault(find(c.card_id), []).append(c)
    fit_only_keys = {lk.key for lk in links if lk.fit_only}
    events: List[Event] = []
    origin = net.origin
    for root, members in groups.items():
        mids = [m.card_id for m in members]
        fit = any(k in fit_only_keys for k in links_on if k[0] in mids and k[1] in mids)
        lvl, informants, prompted = levels.event_level(members, ctx.sources, fit_only=fit)
        timed = [m for m in members if m.event_time is not None and m.card_id not in contradicted]
        start = end = None
        if timed and res.feasible:
            wins = [_window(res, f"s:{m.card_id}", f"f:{m.card_id}", origin) for m in timed]
            wins = [w for w in wins if w[0]]
            if wins:
                start = (max(w[0][0] for w in wins), min(w[0][1] for w in wins))
                end = (max(w[1][0] for w in wins), min(w[1][1] for w in wins))
                if start[0] > start[1]:
                    start = (min(w[0][0] for w in wins), max(w[0][1] for w in wins))
                if end[0] > end[1]:
                    end = (min(w[1][0] for w in wins), max(w[1][1] for w in wins))
        elif not timed:
            unplaced += [m.card_id for m in members if m.event_time is None]
        counts = Counter(m.event_type or "other" for m in members)    # compatible types: the commonest, then by name
        etype = min(counts, key=lambda t: (-counts[t], t))
        basis = max((m.basis for m in members), key=lambda b: _BASIS_RANK.get(b, 0))
        parts = _participants(members, er)
        loc = Counter(m.location_id for m in members if m.location_id).most_common(1)
        events.append(Event(event_id="", event_type=etype, card_ids=sorted(mids), participants=parts, start=start,
                            end=end, level=lvl, basis=basis, independent_informants=informants,
                            prompted_only=prompted, fit_only=fit,
                            contradicted=any(m in contradicted for m in mids),
                            location_id=loc[0][0] if loc else None))
    events.sort(key=lambda e: (e.start[0] if e.start else datetime.max.replace(tzinfo=origin.tzinfo), e.card_ids[0]))
    for i, e in enumerate(events, start=1):
        e.event_id = f"E{i:02d}"

    _attribute(events, er)
    stated_roles = _stated_roles_by_entity(cards, er, schema)
    claims = _claims(claim_cards, events, er, brief, index, stated_roles)
    findings += _post_checks(events, schema, ctx, er)
    edges = _edges(events, er, links, links_on, cards)
    review = []
    if unresolved and solver_on:
        review.append(_review_question(hyps, reason, index))
        findings.append(Finding(finding_id="unresolved:explanations", kind="unresolved_explanations",
                                severity="blocking", evidence_ids=sorted({c for h in hyps for k in h.links_off for c in k}) or sorted(index)[:1],
                                detail=reason, raised_by="timeline"))
    result = TimelineResult(events=events, claims=claims, offsets=chosen.offsets, hypotheses=hyps,
                            unresolved=unresolved, unresolved_reason=reason, edges=edges, findings=findings,
                            review_questions=review, unplaced_cards=sorted(unplaced), out_of_scope_cards=out_scope,
                            reference=net.reference, relative_times=net.pseudo_reference,
                            links=[{"a": lk.a, "b": lk.b, "fit_only": lk.fit_only, "reason": lk.reason,
                                    "on": lk.key in links_on} for lk in links], notes=notes)
    result.described_roles = stated_roles
    result.graph = nx.node_link_data(_graph(result))
    return result


def _stated_roles_by_entity(cards: List[Card], er: ERResult, schema: CaseSchema) -> Dict[str, List[Dict]]:
    """Every role a source states about a person, kept with its source. Not a conclusion."""
    out: Dict[str, List[Dict]] = {}
    for c in sorted(cards, key=lambda c: c.card_id):
        for mention, role in sorted(c.described_roles.items()):
            eid = er.mention_entity.get(f"{c.source_id}:{mention}")
            if not eid:
                continue
            name, by = schema.role_of(role), "alias"
            if name is None and c.mapped_roles.get(mention):
                name, by = c.mapped_roles[mention], "model"
            out.setdefault(eid, []).append({"role": role, "role_name": name, "mapped_by": by if name else None,
                                            "card_id": c.card_id, "source_id": c.source_id})
    return out


def role_said(r: Dict) -> str:
    """How a stated role is quoted: the source's own words, plus the model's reading when no alias matched."""
    said = f"'{r['role']}' in {r['source_id']}"
    return said + (f" (read as {r['role_name']} by the model)" if r.get("mapped_by") == "model" else "")


def _participants(members: List[Card], er: ERResult) -> List[EventParticipant]:
    """Actors are taken from the strongest cards first (observed before reported before claimed).
    Cards grouped as one moment may name different, unlinked people: grouping is not identity
    (I4), so each actor then carries the identity level of the link between them (§5.4)."""
    seen: Dict[str, EventParticipant] = {}
    first_card: Dict[str, str] = {}
    members = sorted(members, key=lambda c: (-_BASIS_RANK.get(c.basis, 0), c.card_id))
    for m in members:
        pairs = [(m.mention, "actor")] + [(p.mention, p.part) for p in m.participants]
        for mention, part in pairs:
            key = f"{m.source_id}:{mention}"
            eid = er.mention_entity.get(key)
            if eid is None:
                continue
            ent = next(e for e in er.entities if e.entity_id == eid)
            lvl = "ID3"
            if len(ent.mentions) > 1:
                lv = [lk.level for lk in er.links if lk.status == "accepted" and (lk.a in ent.mentions and lk.b in ent.mentions)]
                lvl = levels.weakest(lv) if lv else "ID2"
            if mention.startswith("unknown#"):
                lvl = "ID0"
            if eid not in seen or (part == "actor" and seen[eid].part != "actor"):
                prev = seen.get(eid)
                seen[eid] = EventParticipant(entity_id=eid, part=part, identity_level=lvl,
                                             role_hint=prev.role_hint if prev else None,
                                             role_source=prev.role_source if prev else None)
                first_card.setdefault(eid, m.card_id)
            role = m.described_roles.get(mention)
            if role and not seen[eid].role_hint:          # a role a source states, with that source
                seen[eid].role_hint, seen[eid].role_source = role, m.card_id
    # unknown actors (a log entry, "someone") are compatible with anyone: not a second person
    actors = [p for p in seen.values() if p.part == "actor" and p.identity_level != "ID0"]
    if len(actors) > 1:
        ent_mentions = {e.entity_id: set(e.mentions) for e in er.entities}
        for p in actors:
            levels_to_others = []
            for q in actors:
                if q is p:
                    continue
                best = "ID0"
                for lk in er.links:
                    if lk.status in ("accepted", "possible") and (
                            (lk.a in ent_mentions[p.entity_id] and lk.b in ent_mentions[q.entity_id]) or
                            (lk.b in ent_mentions[p.entity_id] and lk.a in ent_mentions[q.entity_id])):
                        best = max(best, lk.level)
                levels_to_others.append(best)
            p.identity_level = levels.weakest([p.identity_level, max(levels_to_others)])
    order = {m.card_id: i for i, m in enumerate(members)}
    return sorted(seen.values(), key=lambda p: (p.part != "actor", order.get(first_card.get(p.entity_id), 0),
                                               p.entity_id))


def _attribute(events: List[Event], er: ERResult) -> None:
    """§6.4.5: an act whose actor is unidentified, inside the presence window of exactly one
    identified person at the same place, is attributed to them as INFERRED (level E2)."""
    identified = {e.entity_id for e in er.entities if len(e.mentions) > 1 or e.identity_cues}
    presence: Dict[Tuple[str, Optional[str]], List[Tuple[datetime, datetime]]] = {}
    for ev in events:
        if not ev.start or not ev.end:
            continue
        for p in ev.participants:
            if p.entity_id in identified and p.identity_level != "ID0":
                presence.setdefault((p.entity_id, ev.location_id), []).append((ev.start[0], ev.end[1]))
    spans = {k: (min(a for a, _ in v), max(b for _, b in v)) for k, v in presence.items()}
    for ev in events:
        actor = next((p for p in ev.participants if p.part == "actor"), None)
        if not ev.start or not ev.end or (actor and actor.identity_level != "ID0"):
            continue
        inside = sorted(ent for (ent, loc), (a, b) in spans.items()
                        if loc == ev.location_id and a <= ev.start[0] and ev.end[1] <= b)
        if len(inside) == 1:
            ev.attributions.append(Attribution(entity_id=inside[0], level="E2",
                                               reason="the only identified person present at that place then"))


def _claims(claim_cards: List[Card], events: List[Event], er: ERResult, brief, index,
            roles: Dict[str, List[Dict]]) -> List[Claim]:
    out = []
    label = {e.entity_id: e.label for e in er.entities}
    for c in claim_cards:
        status, about, detail = "untested", None, ""
        if c.speech_act == "claim_about_witnesses":
            # Being in view is not being a witness: a lookout is in view too. Others present only
            # make the claim unresolved; it is contradicted when a source states one of them is a witness.
            speaker = er.mention_entity.get(f"{c.source_id}:{c.mention}")
            seen = [(e, p.entity_id) for e in events if e.level in ("E4", "E5") for p in e.participants
                    if p.identity_level != "ID0" and p.entity_id != speaker]
            named = [(e, eid) for e, eid in seen
                     if any(r["role_name"] == "witness" for r in roles.get(eid, []))]
            if named:
                e, eid = named[0]
                said = next(r for r in roles[eid] if r["role_name"] == "witness")
                status, about = "contradicted", e.event_id
                detail = f"{label.get(eid, eid)} is in view in {e.event_id} and is described as {role_said(said)}"
            elif seen:
                people = sorted({eid for _, eid in seen})
                status, about = "unresolved", seen[0][0].event_id
                detail = (f"{len(people)} other person(s) in view ({', '.join(label.get(x, x) for x in people)}); "
                          "no source says any of them was a witness")
        elif c.speech_act == "denied":
            speaker = er.mention_entity.get(f"{c.source_id}:{c.mention}")
            hits = [e for e in events if e.event_type == c.event_type and e.level in ("E4", "E5")
                    and any(p.entity_id == speaker for p in e.participants)]
            if hits:
                status, about = "contradicted", hits[0].event_id
                detail = "the denied act is observed with the same person"
        out.append(Claim(claim_id=f"C:{c.card_id}", card_id=c.card_id, about_event=about, status=status, detail=detail))
    if brief is not None:
        fr = set(brief.first_report_ids)
        for i, cl in enumerate(brief.claims_to_test, start=1):
            # every first-report card whose quote overlaps the claim's quote (a claim may span sentences)
            scored = sorted(((-quote_overlap(cl.quote, c.grounding.quote), cid) for cid, c in index.items()
                             if c.source_id in fr and (not cl.source_id or c.source_id == cl.source_id)
                             and c.grounding.quote and cl.quote), key=lambda t: t)
            matched = [cid for neg, cid in scored if -neg >= QUOTE_MATCH_THRESHOLD]
            evs = [e for cid in matched for e in events if cid in e.card_ids]
            backed = [e for e in evs if any(index[x].source_id not in fr for x in e.card_ids)]
            ev = (backed or evs or [None])[0]
            status = "supported" if backed else "untested"
            card = matched[0] if matched else None
            out.append(Claim(claim_id=f"FR{i}", card_id=card or (sorted(fr)[0] if fr else "none"),
                             about_event=ev.event_id if ev else None, status=status, detail=cl.claim))
    return out


def _post_checks(events: List[Event], schema: CaseSchema, ctx: AgentContext, er: ERResult) -> List[Finding]:
    out = []
    label = {e.entity_id: e.label for e in er.entities}
    locs = ctx.bundle.locations
    by_entity: Dict[str, List[Event]] = {}
    for e in events:
        for p in e.participants:
            if p.part == "actor" and p.identity_level != "ID0":
                by_entity.setdefault(p.entity_id, []).append(e)
    for ent, evs in sorted(by_entity.items()):
        for i, a in enumerate(evs):
            for b in evs[i + 1:]:
                if not (a.start and b.start and a.location_id and b.location_id) or a.location_id == b.location_id:
                    continue
                travel = locs.get(a.location_id).travel_s.get(b.location_id) if a.location_id in locs else None
                if travel is None and b.location_id in locs:
                    travel = locs[b.location_id].travel_s.get(a.location_id)
                if travel is None:
                    continue
                gap_ab = (b.start[1] - a.end[0]).total_seconds()
                gap_ba = (a.start[1] - b.end[0]).total_seconds()
                if gap_ab < travel and gap_ba < travel:
                    out.append(Finding(finding_id=f"twoplaces:{a.event_id}|{b.event_id}", kind="two_places_at_once",
                                       severity="major", evidence_ids=a.card_ids + b.card_ids,
                                       detail=f"{label.get(ent, ent)} cannot be at {a.location_id} and {b.location_id} so close in time",
                                       raised_by="timeline"))
        for x, y in schema.expected_order:
            ex = [e for e in evs if e.event_type == x]
            ey = [e for e in evs if e.event_type == y]
            for e1 in ex:
                for e2 in ey:
                    if e1.start and e2.end and e2.end[1] < e1.start[0]:
                        out.append(Finding(finding_id=f"order:{e1.event_id}|{e2.event_id}", kind="expected_order_reversed",
                                           severity="minor", evidence_ids=e1.card_ids + e2.card_ids,
                                           detail=f"{y} happened before {x}, unlike the usual order (a flag, not an edge)",
                                           raised_by="timeline"))
            if ey and not ex:
                out.append(Finding(finding_id=f"gap:{ent}:{x}", kind="missing_expected_step", severity="minor",
                                   evidence_ids=ey[0].card_ids,
                                   detail=f"nothing shows '{x}' although '{y}' is evidenced for {label.get(ent, ent)}",
                                   raised_by="timeline"))
    return out


def _edges(events: List[Event], er: ERResult, links: List[MomentLink], links_on: Set, cards) -> List[Edge]:
    out = []
    for e in events:
        for cid in e.card_ids:
            out.append(Edge(kind="supported_by", src=e.event_id, dst=cid))
        for p in e.participants:
            out.append(Edge(kind="performed_by" if p.part == "actor" else "participant", src=e.event_id,
                            dst=p.entity_id, attrs={"part": p.part, "identity_level": p.identity_level}))
        for a in e.attributions:
            out.append(Edge(kind="inferred", src=e.event_id, dst=a.entity_id, attrs={"reason": a.reason}))
    for lk in links:
        out.append(Edge(kind="same_moment", src=lk.a, dst=lk.b,
                        attrs={"on": lk.key in links_on, "fit_only": lk.fit_only}))
    for il in er.links:
        if il.status in ("accepted", "possible"):
            out.append(Edge(kind="same_entity", src=il.a, dst=il.b, attrs={"level": il.level, "status": il.status}))
    timed = [e for e in events if e.start and e.end]
    for a in timed:
        for b in timed:
            if a is not b and a.end[1] <= b.start[0]:
                out.append(Edge(kind="temporal", src=a.event_id, dst=b.event_id, attrs={"relation": "before"}))
    return out


def _review_question(hyps: List[Hypothesis], reason: str, index) -> ReviewQuestion:
    opts = []
    common = set.intersection(*(set(map(tuple, h.links_on)) for h in hyps[:3])) if hyps else set()
    for h in hyps[:3]:
        mine = set(map(tuple, h.links_on)) - common
        others = set().union(*(set(map(tuple, o.links_on)) for o in hyps[:3] if o is not h)) - common - mine
        parts = [f"{a} and {b} are the same moment" for a, b in sorted(mine)]
        parts += [f"{a} and {b} are separate moments" for a, b in sorted(others)]
        recs = ", ".join(f"{o.recorder_id}: {_offset_phrase(o)}" for o in h.offsets if o.status != "reference")
        opts.append(ReviewOption(label=h.hypothesis_id,
                                 consequences=f"{'; '.join(parts) or 'no difference in grouping'}. Clocks: {recs or 'n/a'}",
                                 constraint=Constraint(kind="accept_hypothesis", targets=[f"{a}|{b}" for a, b in h.links_on] or ["none"],
                                                       origin="human", payload={"links_on": h.links_on})))
    ev = sorted({c for h in hyps for k in h.links_off for c in k})
    return ReviewQuestion(question_id="Q-explanations", question="Which explanation fits the evidence?",
                          evidence_ids=ev or sorted(index)[:1], options=opts, reason=reason)


def _offset_phrase(o: OffsetEstimate) -> str:
    if o.lo is None or o.hi is None:
        return f"offset not established ({o.status})"
    if abs(o.lo) < 0.5 and abs(o.hi) < 0.5:
        return f"agrees with the reference ({o.status})"
    if o.hi <= 0:
        return f"runs {-o.hi:.0f}-{-o.lo:.0f} s ahead ({o.status})"
    if o.lo >= 0:
        return f"runs {o.lo:.0f}-{o.hi:.0f} s behind ({o.status})"
    return f"within {max(abs(o.lo), abs(o.hi)):.0f} s of the reference ({o.status})"


def _graph(r: TimelineResult) -> nx.DiGraph:
    g = nx.DiGraph()
    for e in r.events:
        g.add_node(e.event_id, kind="event", event_type=e.event_type, level=e.level)
    for ed in r.edges:
        g.add_edge(ed.src, ed.dst, kind=ed.kind, **{k: str(v) for k, v in ed.attrs.items()})
    return g
