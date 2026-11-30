"""T2+T4: one network for clocks and order (§6.5.3), and rival explanations (§6.5.4)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Set, Tuple

from forensynth.agents.base import HUMAN_CLOCK
from forensynth.models import Card, Hypothesis, OffsetEstimate, Recorder
from forensynth.timeline.moments import MomentLink
from forensynth.timeline.solver import BIG, Z, SolveResult, TConstraint, fix_zero_if_allowed, solve


PRECISE_S = 60.0   # a shared event supports an offset only if both readings are this precise


def off_var(recorder_id: str) -> str:
    return Z if recorder_id == HUMAN_CLOCK else f"o:{recorder_id}"


@dataclass
class Network:
    origin: datetime
    base: List[TConstraint]                       # readings, durations, offset bounds
    link_constraints: Dict[Tuple[str, str], List[TConstraint]]
    reference: Optional[str]
    pseudo_reference: bool
    recorders: Dict[str, Recorder]
    card_recorder: Dict[str, str]
    card_width: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def seconds(self, dt: datetime) -> float:
        return (dt - self.origin).total_seconds()


def build_network(cards: Sequence[Card], recorders: Dict[str, Recorder], links: Sequence[MomentLink],
                  tau: float, offsets_on: bool = True) -> Network:
    timed = [c for c in cards if c.event_time is not None]
    origin = min((c.event_time.lo for c in timed), default=datetime.now().astimezone())
    used = sorted({c.event_time.recorder_id for c in timed} - {HUMAN_CLOCK})
    notes: List[str] = []
    ref = next((r for r in sorted(recorders) if recorders[r].is_reference and r in used), None)
    pseudo = False
    if ref is None and used:
        counts = {r: sum(1 for c in timed if c.event_time.recorder_id == r) for r in used}
        ref = sorted(used, key=lambda r: (-counts[r], r))[0]
        pseudo = True
        notes.append(f"no network-synced recorder: times are relative to {ref}'s clock")
    base: List[TConstraint] = []
    for r in used:
        rec = recorders.get(r) or Recorder(recorder_id=r)
        v = off_var(r)
        if r == ref:
            base.append(TConstraint(f"ref:{r}", Z, v, 0.0, 0.0))
        elif not offsets_on:
            base.append(TConstraint(f"offsets_off:{r}", Z, v, 0.0, 0.0))
        else:
            base.append(TConstraint(f"maxoff:{r}", Z, v, -rec.max_abs_offset, rec.max_abs_offset))
            if rec.declared_offset is not None:
                base.append(TConstraint(f"declared:{r}", Z, v, rec.declared_offset - 2.0, rec.declared_offset + 2.0,
                                        soft=True, tags=(r,)))
    card_rec: Dict[str, str] = {}
    card_width: Dict[str, float] = {}
    for c in timed:
        r = c.event_time.recorder_id
        card_rec[c.card_id] = r
        card_width[c.card_id] = (c.event_time.hi - c.event_time.lo).total_seconds()
        lo = (c.event_time.lo - origin).total_seconds()
        hi = (c.event_time.hi - origin).total_seconds()
        o = off_var(r)
        s, f = f"s:{c.card_id}", f"f:{c.card_id}"
        base.append(TConstraint(f"read_s:{c.card_id}", o, s, lo, hi, tags=(c.card_id,)))
        base.append(TConstraint(f"read_f:{c.card_id}", o, f, lo, hi, tags=(c.card_id,)))
        dmin, dmax = c.duration_s if c.duration_s else (0.0, max(0.0, hi - lo))
        base.append(TConstraint(f"dur:{c.card_id}", s, f, dmin, dmax, tags=(c.card_id,)))
    link_cons: Dict[Tuple[str, str], List[TConstraint]] = {}
    for lk in links:
        if lk.a in card_rec and lk.b in card_rec:
            link_cons[lk.key] = [
                TConstraint(f"same_s:{lk.a}|{lk.b}", f"s:{lk.b}", f"s:{lk.a}", -tau, tau, tags=(lk.a, lk.b, "link")),
                TConstraint(f"same_f:{lk.a}|{lk.b}", f"f:{lk.b}", f"f:{lk.a}", -tau, tau, tags=(lk.a, lk.b, "link"))]
    return Network(origin=origin, base=base, link_constraints=link_cons, reference=ref, pseudo_reference=pseudo,
                   recorders=recorders, card_recorder=card_rec, card_width=card_width, notes=notes)


def _anchored_to_true_time(net: Network, r: str) -> bool:
    rec = net.recorders.get(r)
    return r == net.reference or bool(rec and rec.sync == "network" and not net.pseudo_reference)


def offset_status(net: Network, links_on: Sequence[Tuple[str, str]]) -> Dict[str, Tuple[str, int, Optional[str]]]:
    """Per recorder: (status, support, relative_to), from the links switched on in ONE explanation.
    Network-synced recorders are tied to true time (status reference). Support counts shared
    events with precise readings on both sides (vague times barely constrain a clock)."""
    used = sorted({r for r in net.card_recorder.values() if r != HUMAN_CLOCK})
    adj: Dict[str, Dict[str, int]] = {r: {} for r in used}
    for a, b in links_on:
        ra, rb = net.card_recorder.get(a), net.card_recorder.get(b)
        precise = net.card_width.get(a, 1e9) <= PRECISE_S and net.card_width.get(b, 1e9) <= PRECISE_S
        if ra and rb and ra != rb and HUMAN_CLOCK not in (ra, rb) and precise:
            adj[ra][rb] = adj[ra].get(rb, 0) + 1
            adj[rb][ra] = adj[rb].get(ra, 0) + 1
    anchors = [r for r in used if _anchored_to_true_time(net, r)]

    def reach(skip: Optional[str]) -> Set[str]:
        seen: Set[str] = set()
        stack = [a for a in anchors if a != skip]
        while stack:
            x = stack.pop()
            if x in seen or x == skip:
                continue
            seen.add(x)
            stack += list(adj[x])
        return seen
    comp = reach(None)
    out = {}
    for r in used:
        if r in anchors:
            out[r] = ("reference", 0, None)
        elif r in comp:
            # support only from recorders anchored WITHOUT going through r itself
            independent = reach(r)
            support = sum(n for other, n in adj[r].items() if other in independent)
            out[r] = ("established" if support >= 2 else "suggested", support, None)
        elif adj[r]:
            out[r] = ("relative_only", sum(adj[r].values()), sorted(adj[r])[0])
        else:
            out[r] = ("unconstrained", 0, None)
    return out


_STATUS_ORDER = {"reference": 0, "established": 1, "suggested": 2, "relative_only": 3, "unconstrained": 4}


def solve_hypothesis(net: Network, links_on: Sequence[Tuple[str, str]], excluded_cards: Set[str],
                     fix_offsets: bool = True) -> Tuple[SolveResult, Dict[str, Tuple[str, int, Optional[str]]], List[TConstraint]]:
    cons = [c for c in net.base if not (set(c.tags) & excluded_cards)]
    for k in links_on:
        if k[0] not in excluded_cards and k[1] not in excluded_cards:
            cons += net.link_constraints.get(k, [])
    status = offset_status(net, links_on)
    if not fix_offsets:
        return solve(cons), status, cons
    order = sorted(status, key=lambda r: (_STATUS_ORDER[status[r][0]], r))
    order = [off_var(r) for r in order if status[r][0] != "relative_only"]
    cons2, res, _ = fix_zero_if_allowed(cons, order)
    return res, status, cons2


def offsets_report(net: Network, res: SolveResult, status) -> List[OffsetEstimate]:
    out = []
    for r, (st, support, rel) in sorted(status.items()):
        lo, hi = res.bounds.get(off_var(r), (-BIG, BIG)) if res.feasible else (None, None)
        chosen = 0.0 if (lo is not None and abs(lo) < 1e-6 and abs(hi) < 1e-6) else None
        out.append(OffsetEstimate(recorder_id=r, lo=None if lo is None or lo <= -BIG / 2 else round(lo, 3),
                                  hi=None if hi is None or hi >= BIG / 2 else round(hi, 3), chosen=chosen,
                                  status=st, support=support, relative_to=rel))
    return out


@dataclass
class RivalResult:
    chosen: Hypothesis
    ranked: List[Hypothesis]
    unresolved: bool
    reason: str
    contradicted_cards: List[str]
    clashes: List[List[TConstraint]]
    solution: SolveResult
    status: Dict[str, Tuple[str, int, Optional[str]]]


def _base_contradictions(net: Network, card_priority) -> Tuple[Set[str], List[List[TConstraint]]]:
    """If the cards' own readings clash (no links involved), mark the weakest card in each
    clash contradicted and exclude it from timing. Nothing is deleted (I1)."""
    excluded: Set[str] = set()
    clashes = []
    for _ in range(50):
        res, _, _ = solve_hypothesis(net, [], excluded, fix_offsets=False)
        if res.feasible:
            break
        clashes.append(res.clash)
        involved = sorted({t for c in res.clash for t in c.tags if t in net.card_recorder})
        if not involved:
            break
        excluded.add(min(involved, key=card_priority))
    return excluded, clashes


def rival_explanations(net: Network, links: Sequence[MomentLink], disputed_from_critique: Set[Tuple[str, str]],
                       max_disputed: int, rivals_on: bool, card_priority) -> RivalResult:
    excluded, clashes = _base_contradictions(net, card_priority)
    all_keys = sorted(lk.key for lk in links if lk.key in net.link_constraints)
    res_all, _, _ = solve_hypothesis(net, all_keys, excluded, fix_offsets=False)
    disputed: Set[Tuple[str, str]] = {k for k in disputed_from_critique if k in all_keys}
    if not res_all.feasible:
        clashes.append(res_all.clash)
        for c in res_all.clash:
            if "link" in c.tags:
                disputed.add((c.tags[0], c.tags[1]))
    # links in a clash with no other cause: find more clash sets until feasible
    guard = 0
    while True:
        on = [k for k in all_keys if k not in disputed]
        r, _, _ = solve_hypothesis(net, on, excluded, fix_offsets=False)
        if r.feasible or guard > 20:
            break
        guard += 1
        new = {(c.tags[0], c.tags[1]) for c in r.clash if "link" in c.tags}
        if not new:
            break
        clashes.append(r.clash)
        disputed |= new
    fixed_on = [k for k in all_keys if k not in disputed]
    fit_only = {lk.key for lk in links if lk.fit_only}
    disputed_l = sorted(disputed)
    if len(disputed_l) > max_disputed:
        disputed_l = disputed_l[:max_disputed]
    subsets = [()] if not disputed_l else \
        [s for n in range(len(disputed_l), -1, -1) for s in combinations(disputed_l, n)]
    hyps: List[Tuple[Hypothesis, SolveResult, dict]] = []
    for i, sub in enumerate(subsets):
        on = fixed_on + list(sub)
        res, status, _ = solve_hypothesis(net, on, excluded)
        if not res.feasible:
            continue
        off = [k for k in disputed_l if k not in sub]
        nonzero = sum(1 for r, (st, _, _) in status.items()
                      if st != "reference" and res.bounds.get(off_var(r), (0, 0)) != (0.0, 0.0))
        suggested = sum(1 for st, _, _ in status.values() if st == "suggested")
        h = Hypothesis(hypothesis_id=f"H{i + 1}", links_on=sorted(on), links_off=off, feasible=True,
                       score=(len(excluded), len(off), nonzero, suggested), contradicted_cards=sorted(excluded),
                       offsets=offsets_report(net, res, status))
        hyps.append((h, res, status))
    if not hyps:                                  # cannot happen unless base is infeasible
        res, status, _ = solve_hypothesis(net, [], excluded)
        h = Hypothesis(hypothesis_id="H0", links_on=[], links_off=all_keys, feasible=res.feasible,
                       contradicted_cards=sorted(excluded))
        return RivalResult(h, [h], True, "no feasible explanation", sorted(excluded), clashes, res, status)
    hyps.sort(key=lambda t: (t[0].score, t[0].hypothesis_id))
    top, top_res, top_status = hyps[0]
    unresolved, reason = False, "single explanation"
    if rivals_on and len(hyps) > 1:
        second = hyps[1][0]
        if second.score[:2] == top.score[:2]:
            unresolved, reason = True, "two explanations explain the evidence equally well"
    ranked = [h for h, _, _ in hyps[:3]]
    if rivals_on and not unresolved:
        sugg = [r for r, (st, _, _) in top_status.items() if st == "suggested"]
        _, _, cons = solve_hypothesis(net, top.links_on, excluded, fix_offsets=False)
        # the suggested recorders whose offset cannot be zero in the leading explanation
        culprits = [r for r in sugg if not solve(cons + [TConstraint(f"force0:{r}", Z, off_var(r), 0.0, 0.0)]).feasible]
        if culprits:
            # The win rests on one shared event. Build the rival: those recorders' links off.
            support = [k for k in top.links_on
                       if net.card_recorder.get(k[0]) in culprits or net.card_recorder.get(k[1]) in culprits]
            alt_on = [k for k in top.links_on if k not in support]
            alt_res, alt_status, _ = solve_hypothesis(net, alt_on, excluded)
            if alt_res.feasible:
                unresolved = True
                reason = (f"the leading explanation rests on a clock offset supported by a single shared "
                          f"event ({', '.join(culprits)}); the explanation without that link fits too")
                top = top.model_copy(update={"depends_on_suggested": True})
                alt = Hypothesis(hypothesis_id=f"{top.hypothesis_id}-alt", links_on=sorted(alt_on),
                                 links_off=sorted(set(top.links_off) | set(support)), feasible=True,
                                 score=(len(excluded), len(top.links_off) + len(support), 0, 0),
                                 contradicted_cards=sorted(excluded),
                                 offsets=offsets_report(net, alt_res, alt_status))
                ranked = [top, alt] + [h for h in ranked[1:] if h.links_on != alt.links_on][:1]
    if fit_only & set(top.links_on):
        reason += "; some grouped cards fit in time only"
    ranked[0] = top
    return RivalResult(top, ranked, unresolved, reason, sorted(excluded), clashes, top_res, top_status)
