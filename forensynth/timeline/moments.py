"""T3: same-moment candidates (§6.5.2). Which cards describe the same happening?

A candidate needs the same event type and actors that don't contradict each other. Links whose
actors are both identified but not linked by any identity evidence are kept only as `fit_only`
(the solver can show they fit, but nothing says they are the same act). The LLM may decline a
candidate; it never accepts one on its own: the solver decides.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict

from forensynth.agents.base import AgentContext
from forensynth.er.resolver import ERResult

from forensynth.models import Card
from forensynth.prompts import prompt
from forensynth.schemas import CaseSchema

NON_EVENT_ACTS = ("question", "hypothetical", "denied", "claim_about_witnesses")
NON_EVENT_TYPES = ("other", "out_of_scope", None)


@dataclass(frozen=True)
class MomentLink:
    a: str                 # card ids, a < b
    b: str
    fit_only: bool
    reason: str

    @property
    def key(self) -> Tuple[str, str]:
        return (self.a, self.b)


class _Same(BaseModel):
    model_config = ConfigDict(extra="ignore")
    same: bool = True
    reason: str = ""


def is_event_card(c: Card) -> bool:
    return c.absent is None and c.speech_act not in NON_EVENT_ACTS and c.event_type not in NON_EVENT_TYPES


def _identified(er: ERResult, key: str) -> bool:
    eid = er.mention_entity.get(key)
    ent = next((e for e in er.entities if e.entity_id == eid), None)
    return bool(ent and not key.split(":", 1)[1].startswith("unknown#") and
                (len(ent.mentions) > 1 or ent.identity_cues))


def _link_level(er: ERResult, a: str, b: str) -> Optional[str]:
    pair = tuple(sorted((a, b)))
    best = None
    for lk in er.links:
        if tuple(sorted((lk.a, lk.b))) == pair and lk.status in ("accepted", "possible"):
            if best is None or lk.level > best:
                best = lk.level
    return best


@dataclass(frozen=True)
class NearMiss:
    """Two cards that look like the same act by compatible people, but cannot be the same moment
    even at the widest clock offsets. Reported, never silently dropped:
    - kind "near_miss": just beyond what clocks explain (how a double exit on one recorder surfaces)
    - kind "whole_hours": on different clocks, about a whole number of half-hours apart: the
      signature of a recorder set to the wrong timezone, AM/PM or daylight-saving time."""
    a: str
    b: str
    gap_s: float
    beyond_s: float
    kind: str = "near_miss"


def whole_half_hours(gap_s: float, tolerance_s: float, max_hours: float = 26.0) -> Optional[float]:
    """The number of hours if `gap_s` is within `tolerance_s` of a whole number of half-hours
    (at least one hour, at most `max_hours`), else None. 5.5 h covers India's UTC offset."""
    if gap_s < 3600 - tolerance_s or gap_s > max_hours * 3600 + tolerance_s:
        return None
    k = round(gap_s / 1800.0)
    if k >= 2 and abs(gap_s - k * 1800.0) <= tolerance_s:
        return k / 2.0
    return None


def candidates(ctx: AgentContext, cards: List[Card], er: ERResult,
               schema: Optional[CaseSchema] = None) -> Tuple[List[MomentLink], List[str], List[NearMiss]]:
    def same_kind(x: Card, y: Card) -> bool:
        return schema.compatible(x.event_type, y.event_type) if schema else x.event_type == y.event_type

    notes: List[str] = []
    near: List[NearMiss] = []
    if not ctx.cfg.on("same_moment"):
        return [], ["same-moment grouping off (ablation)"], near
    evs = sorted((c for c in cards if is_event_card(c) and c.event_time is not None), key=lambda c: c.card_id)
    tau = ctx.cfg.thresholds.tau_same_moment_s
    window = ctx.cfg.thresholds.near_miss_window_s
    out: List[MomentLink] = []
    dropped_time = 0
    for i, a in enumerate(evs):
        for b in evs[i + 1:]:
            if a.source_id == b.source_id or not same_kind(a, b):
                continue
            gap, slack = _gap_and_slack(a, b, ctx, tau)
            if gap > slack:                                # cannot fit even at the widest clock offsets
                dropped_time += 1
                if not _link(a, b, er).fit_only:
                    other_clock = a.event_time.recorder_id != b.event_time.recorder_id
                    hours = whole_half_hours(gap, 2 * tau + 30.0) if other_clock else None
                    if hours is not None:
                        near.append(NearMiss(a=a.card_id, b=b.card_id, gap_s=round(gap, 1),
                                             beyond_s=round(gap - slack, 1), kind="whole_hours"))
                    elif gap - slack <= window:
                        near.append(NearMiss(a=a.card_id, b=b.card_id, gap_s=round(gap, 1),
                                             beyond_s=round(gap - slack, 1)))
                continue
            out.append(_link(a, b, er))
    if dropped_time:
        notes.append(f"{dropped_time} pair(s) dropped before asking: too far apart even at maximum clock offsets")
    by_id = {c.card_id: c for c in evs}
    out = _one_per_source(out, by_id)                      # nearest match per source, before asking

    if ctx.llm.available and out:                          # batching fix: one call per event type
        pv, system = prompt("moment.propose")
        by_type: Dict[str, List[MomentLink]] = {}
        for lk in out:
            et = by_id[lk.a].event_type
            by_type.setdefault(schema.type_group(et) if schema else et, []).append(lk)
        answers: Dict[str, Optional[dict]] = {}
        for etype in sorted(by_type):
            items = [(f"{lk.a}|{lk.b}", f"card {lk.a}: {by_id[lk.a].description}  VERSUS  card {lk.b}: "
                      f"{by_id[lk.b].description}") for lk in by_type[etype]]
            answers.update(ctx.llm.call_batch("moment.propose", pv, system,
                                              f"Pairs of '{etype}' cards from different sources:", items,
                                              item_schema=_Same))
        kept = []
        for lk in out:
            ans = answers.get(f"{lk.a}|{lk.b}")
            if ans is not None and not ans["same"]:
                notes.append(f"{lk.a}/{lk.b}: model says not the same happening")
                continue
            kept.append(lk)                                # no answer: the solver decides
        out = kept
    return out, notes, near


def _gap_and_slack(a: Card, b: Card, ctx: AgentContext, tau: float) -> Tuple[float, float]:
    """(seconds between the two readings, seconds the clocks could explain). Cards on the same
    recorder share one offset, so clock error explains nothing between them."""
    def offset(c: Card) -> float:
        rec = ctx.recorders.get(c.event_time.recorder_id)
        return rec.max_abs_offset if rec else 0.0          # the human clock has no offset
    gap = max(0.0, (b.event_time.lo - a.event_time.hi).total_seconds(),
              (a.event_time.lo - b.event_time.hi).total_seconds())
    same_clock = a.event_time.recorder_id == b.event_time.recorder_id
    slack = (0.0 if same_clock else offset(a) + offset(b)) + 2 * tau
    return gap, slack


def _link(a: Card, b: Card, er: ERResult) -> MomentLink:
    ka, kb = f"{a.source_id}:{a.mention}", f"{b.source_id}:{b.mention}"
    ea, eb = er.mention_entity.get(ka), er.mention_entity.get(kb)
    same_entity = ea is not None and ea == eb
    level = _link_level(er, ka, kb)
    either_unidentified = not _identified(er, ka) or not _identified(er, kb)
    fit_only = not (same_entity or either_unidentified or level in ("ID1", "ID2", "ID3"))
    if same_entity:
        reason = "same entity"
    elif either_unidentified:
        reason = "an actor is unidentified"
    elif level:
        reason = f"actors linked at {level}"
    else:
        reason = "fits in time only"
    return MomentLink(a=a.card_id, b=b.card_id, fit_only=fit_only, reason=reason)


def _mid(c: Card) -> float:
    return (c.event_time.lo.timestamp() + c.event_time.hi.timestamp()) / 2


def _one_per_source(links: List[MomentLink], cards: Dict[str, Card]) -> List[MomentLink]:
    """A card can be the same happening as at most one card of each other source: keep the
    nearest in time (one clip moment is not two different log entries)."""
    best: Dict[Tuple[str, str], MomentLink] = {}
    for lk in links:
        for this, other in ((lk.a, lk.b), (lk.b, lk.a)):
            slot = (this, cards[other].source_id)
            gap = abs(_mid(cards[this]) - _mid(cards[other]))
            cur = best.get(slot)
            if cur is None:
                best[slot] = lk
            else:
                cur_other = cur.b if cur.a == this else cur.a
                if gap < abs(_mid(cards[this]) - _mid(cards[cur_other])):
                    best[slot] = lk
    keep = {lk.key for lk in links
            if best.get((lk.a, cards[lk.b].source_id)) == lk and best.get((lk.b, cards[lk.a].source_id)) == lk}
    return [lk for lk in links if lk.key in keep]
