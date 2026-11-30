"""Entity Resolution agent (§6.4): the LLM proposes, the identity checker decides.

Output: soft clusters (accepted links >= ID2), possible links (ID1, never merged), accounts as
their own entities, groups with counts, and findings. Attribution (an act linked to the only
person present) is added by the Timeline, never here (§6.4.5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field

from forensynth.agents.base import AgentContext
from forensynth.er.identity import MentionInfo, add_name, appearance_tokens, cannot_link, verify

from forensynth.models import Card, Constraint, Entity, Finding, IdentityLink
from forensynth.prompts import prompt
from forensynth.textutil import normalize_email, normalize_phone


_FAR = datetime(9999, 1, 1, tzinfo=timezone.utc)


class _Proposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    decision: str = "unsure"
    evidence: List[Dict[str, str]] = Field(default_factory=list)


@dataclass
class ERResult:
    entities: List[Entity]
    links: List[IdentityLink]
    mention_entity: Dict[str, str]
    findings: List[Finding] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def entity_of(self, source_id: str, mention: str) -> Optional[str]:
        return self.mention_entity.get(f"{source_id}:{mention}")


def mention_key(source_id: str, mention: str) -> str:
    return f"{source_id}:{mention}"


def collect_mentions(ctx: AgentContext, cards: List[Card], voices: Dict[str, dict]) -> Dict[str, MentionInfo]:
    infos: Dict[str, MentionInfo] = {}

    def get(sid: str, m: str) -> MentionInfo:
        k = mention_key(sid, m)
        if k not in infos:
            infos[k] = MentionInfo(key=k, source_id=sid, source_kind=ctx.sources[sid].kind, mention=m)
            email, phone = normalize_email(m), normalize_phone(m) if any(ch.isdigit() for ch in m) else None
            if email:
                infos[k].emails.add(email)
            if phone:
                infos[k].phones.add(phone)
        return infos[k]

    for c in sorted(cards, key=lambda c: c.card_id):
        if c.absent is not None:
            continue
        info = get(c.source_id, c.mention)
        info.card_ids.append(c.card_id)
        cues = c.identity_cues
        if cues.get("name"):
            add_name(info, cues["name"])
        if cues.get("phone"):
            p = normalize_phone(cues["phone"])
            if p:
                info.phones.add(p)
        if cues.get("email"):
            e = normalize_email(cues["email"])
            if e:
                info.emails.add(e)
        info.appearance |= appearance_tokens(cues)
        vref = cues.get("voice")
        if vref and vref in voices:
            info.voice = voices[vref].get("embedding")
            info.speech_s = float(voices[vref].get("speech_s") or 0.0)
            info.voice_diarized = bool(voices[vref].get("diarized", True))
        for p in c.participants:
            pi = get(c.source_id, p.mention)
            if c.card_id not in pi.card_ids:
                pi.card_ids.append(c.card_id)
    return infos


def _appearance_counts(infos: Dict[str, MentionInfo]) -> Tuple[Dict[str, int], int]:
    with_app = [i for i in infos.values() if i.appearance]
    counts: Dict[str, int] = {}
    for i in with_app:
        for t in i.appearance:
            counts[t] = counts.get(t, 0) + 1
    return counts, len(with_app)


def _candidates(infos: Dict[str, MentionInfo]) -> List[Tuple[str, str]]:
    keys = sorted(infos)
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            A, B = infos[a], infos[b]
            if A.source_id == B.source_id and A.source_kind in ("video", "audio"):
                continue
            if A.placeholder and B.placeholder:
                continue
            if (A.phones & B.phones) or (A.emails & B.emails) or (A.names & B.names) \
                    or (A.voice and B.voice) or len(A.appearance & B.appearance) >= 2:
                out.append((a, b))
    return out


class _UF:
    def __init__(self, keys):
        self.p = {k: k for k in keys}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def members(self, x) -> List[str]:
        r = self.find(x)
        return sorted(k for k in self.p if self.find(k) == r)

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def resolve(ctx: AgentContext, cards: List[Card], voices: Dict[str, dict],
            constraints: List[Constraint], impossible_pairs: Optional[Set[Tuple[str, str]]] = None) -> ERResult:
    th = ctx.cfg.thresholds
    infos = collect_mentions(ctx, cards, voices)
    app_counts, n_app = _appearance_counts(infos)
    must_not = {tuple(sorted(c.targets[:2])) for c in constraints if c.kind == "must_not_merge" and len(c.targets) >= 2}
    must = [tuple(sorted(c.targets[:2])) for c in constraints if c.kind == "must_merge" and len(c.targets) >= 2]
    reexamine = {tuple(sorted(c.targets[:2])) for c in constraints if c.kind == "reexamine_pair"}
    links: List[IdentityLink] = []
    findings: List[Finding] = []
    notes: List[str] = []
    uf = _UF(infos)
    pv, system = prompt("er.propose")
    checker_on = ctx.cfg.on("identity_checker")

    def group_blocked(a: str, b: str) -> Optional[str]:
        for x in uf.members(a):
            for y in uf.members(b):
                why = cannot_link(infos[x], infos[y], must_not, impossible_pairs)
                if why:
                    return f"{x} / {y}: {why}"
        return None

    pairs = sorted(set(_candidates(infos) + sorted(p for p in reexamine if p[0] in infos and p[1] in infos)))

    # Pairs the model cannot change are decided without asking (batching fix): with no verified
    # identity cue, or ruled out by a cannot-link rule, the checker rejects whatever is proposed.
    # With the checker off (ablation) every pair is asked: the model alone decides then.
    decided: Dict[Tuple[str, str], str] = {}
    to_ask: List[Tuple[str, str]] = []
    for a, b in pairs:
        A, B = infos[a], infos[b]
        if checker_on:
            why = cannot_link(A, B, must_not, impossible_pairs)
            if why:
                decided[(a, b)] = f"cannot-link: {why}"
                continue
            if verify(A, B, app_counts, n_app, th.voice_similarity, th.voice_min_speech_s,
                      th.appearance_min_overlap).level == "ID0":
                decided[(a, b)] = "no verified identity cue"
                continue
        to_ask.append((a, b))
    proposals: Dict[str, Optional[dict]] = {}
    if ctx.llm.available and to_ask:
        proposals = ctx.llm.call_batch(
            "er.propose", pv, system, "Pairs of mentions from different evidence items:",
            [(f"{a}|{b}", _summary(infos[a], infos[b])) for a, b in to_ask], item_schema=_Proposal,
            kind="reasoning")
        missing = sum(1 for k in proposals.values() if k is None)
        if missing:
            notes.append(f"{missing} pair(s) got no proposal: the checker evaluates their cues directly")

    for a, b in pairs:
        A, B = infos[a], infos[b]
        if (a, b) in decided:
            links.append(IdentityLink(a=a, b=b, level="ID0", status="rejected", reason=decided[(a, b)]))
            continue
        cited: Optional[Set[str]] = None
        decision = "same"
        prop = proposals.get(f"{a}|{b}")
        if prop is not None:
            decision = prop["decision"]
            cited = {e.get("type", "") for e in prop["evidence"]}
        if decision != "same":
            links.append(IdentityLink(a=a, b=b, level="ID0", status="rejected", origin="proposal",
                                      reason=f"proposal: {decision}"))
            continue
        if not checker_on:                         # ablation: accept proposals as proposed
            uf.union(a, b)
            links.append(IdentityLink(a=a, b=b, level="ID2", status="accepted", origin="proposal",
                                      reason="identity checker off (ablation)"))
            continue
        v = verify(A, B, app_counts, n_app, th.voice_similarity, th.voice_min_speech_s,
                   th.appearance_min_overlap, cited)
        if v.level in ("ID2", "ID3"):
            blocked = group_blocked(a, b)
            if blocked:
                links.append(IdentityLink(a=a, b=b, level=v.level, status="rejected", evidence=v.evidence,
                                          reason=f"cannot-link: {blocked}"))
                continue
            uf.union(a, b)
            links.append(IdentityLink(a=a, b=b, level=v.level, status="accepted", evidence=v.evidence, reason=v.reason))
        elif v.level == "ID1":
            links.append(IdentityLink(a=a, b=b, level="ID1", status="possible", evidence=v.evidence, reason=v.reason))
        else:
            links.append(IdentityLink(a=a, b=b, level="ID0", status="rejected", reason="no verified identity cue"))

    for a, b in must:                               # human answers
        if a in infos and b in infos:
            blocked = group_blocked(a, b)
            if blocked:
                findings.append(Finding(finding_id=f"human-clash:{a}|{b}", kind="human_answer_clash",
                                        severity="blocking", evidence_ids=sorted(set(infos[a].card_ids + infos[b].card_ids)),
                                        detail=f"a reviewer's must_merge clashes with {blocked}: question reopened",
                                        raised_by="identity_checker"))
            else:
                uf.union(a, b)
                links.append(IdentityLink(a=a, b=b, level="ID3", status="accepted", origin="human",
                                          reason="reviewer's answer"))

    findings += _split_conflicts(infos, uf)
    entities, mention_entity = _entities(infos, uf, cards)
    return ERResult(entities=entities, links=links, mention_entity=mention_entity, findings=findings, notes=notes)


def _summary(A: MentionInfo, B: MentionInfo) -> str:
    def one(m: MentionInfo) -> str:
        return (f"({m.source_kind} {m.source_id}) '{m.mention}': names {sorted(m.names)}, accounts "
                f"{sorted(m.phones | m.emails)}, appearance {sorted(m.appearance)}, voice "
                f"{'yes' if m.voice else 'no'} ({m.speech_s:.0f}s of speech)")
    return f"{one(A)}  VERSUS  {one(B)}"


def _split_conflicts(infos, uf) -> List[Finding]:
    """Split step (checker-splitter idea): a group holding two different full names or two
    different accounts is reported, since the group may fuse two people."""
    out = []
    roots = sorted({uf.find(k) for k in infos})
    for r in roots:
        members = uf.members(r)
        if len(members) < 2:
            continue
        names = set().union(*(infos[m].full_names for m in members))
        phones = set().union(*(infos[m].phones for m in members))
        if len(names) > 1 or len(phones) > 1:
            cards = sorted({c for m in members for c in infos[m].card_ids})
            out.append(Finding(finding_id=f"fused:{r}", kind="fused_group", severity="blocking", evidence_ids=cards,
                               detail=f"one group holds different names {sorted(names)} or numbers {sorted(phones)}",
                               raised_by="identity_checker"))
    return out


def _entities(infos, uf, cards) -> Tuple[List[Entity], Dict[str, str]]:
    first_seen = {}
    order = {c.card_id: i for i, c in enumerate(sorted(cards, key=lambda c: (c.event_time.lo if c.event_time else c.report_time.lo if c.report_time else _FAR, c.card_id)))}
    for k, info in infos.items():
        first_seen[k] = min((order.get(c, 10 ** 9) for c in info.card_ids), default=10 ** 9)
    groups: Dict[str, List[str]] = {}
    for k in infos:
        groups.setdefault(uf.find(k), []).append(k)
    ordered = sorted(groups.values(), key=lambda ms: (min(first_seen[m] for m in ms), min(ms)))
    entities, mapping = [], {}
    person_n = 0
    for i, ms in enumerate(ordered, start=1):
        ms = sorted(ms)
        # an account entity: every mention IS an address or number (an email author, a sender id)
        is_account = all(normalize_email(infos[m].mention) == infos[m].mention.lower()
                         or normalize_phone(infos[m].mention) for m in ms)
        counts = [c.count for c in cards if c.mention in {infos[m].mention for m in ms} and c.count and c.count > 1]
        etype = "account" if is_account else ("group" if counts else "person")
        if etype == "person":
            person_n += 1
            label = f"Person {_letters(person_n)}"
        else:
            label = f"{etype.capitalize()} {i}"
        cues: Dict[str, List[str]] = {}
        for m in ms:
            for name in sorted(infos[m].names):
                cues.setdefault("name_key", []).append(name)
            for p in sorted(infos[m].phones | infos[m].emails):
                cues.setdefault("account", []).append(p)
        eid = f"ent{i:03d}"
        entities.append(Entity(entity_id=eid, type=etype, mentions=ms, identity_cues=cues,
                               count=max(counts) if counts else None, label=label))
        for m in ms:
            mapping[m] = eid
    return entities, mapping


def _letters(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s
