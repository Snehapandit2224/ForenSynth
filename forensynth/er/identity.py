"""Identity checker (§6.4.3). Deterministic: re-verifies every identity cue itself.

R1 evidence must be a real identity cue, re-verified here; merges need ID2 or more
R2 cannot-link: two people in the same clip or recording; a human must_not_merge; travel
   between places impossible in the solved time windows
R3 whole-group check: R2 is applied to every pair of the merged group
R4 timing, co-presence, same-moment links and roles are never identity evidence (I4)
R5 distinctiveness: appearance cues count by how rare they are among this case's mentions
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from forensynth.models import IdentityEvidence
from forensynth.textutil import name_key, tokens

APPEARANCE_FIELDS = ("top", "bottom", "headwear", "face", "carried", "build", "other", "clothing")
_STOP = {"a", "an", "the", "and", "with", "of", "in", "on", "wearing", "carrying", "dark", "light",
         "person", "man", "woman", "young", "old", "medium", "shirt", "pants", "colour", "color"}


@dataclass
class MentionInfo:
    key: str                         # "<source_id>:<mention>"
    source_id: str
    source_kind: str
    mention: str
    card_ids: List[str] = field(default_factory=list)
    names: Set[str] = field(default_factory=set)        # name keys
    full_names: Set[str] = field(default_factory=set)   # name keys with >= 2 tokens
    phones: Set[str] = field(default_factory=set)
    emails: Set[str] = field(default_factory=set)
    appearance: Set[str] = field(default_factory=set)   # content tokens
    voice: Optional[List[float]] = None
    speech_s: float = 0.0
    voice_diarized: bool = True          # False: the recording's speakers were not separated

    @property
    def placeholder(self) -> bool:
        return self.mention.startswith("unknown#")


def cosine(a: List[float], b: List[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den else 0.0


def appearance_tokens(cues: Dict[str, str]) -> Set[str]:
    out: Set[str] = set()
    for k, v in cues.items():
        if k in APPEARANCE_FIELDS and v:
            out |= {t for t in tokens(v) if t not in _STOP and len(t) > 2}
    return out


def add_name(info: MentionInfo, name: str) -> None:
    k = name_key(name)
    if not k:
        return
    info.names.add(k)
    if len(k.split()) >= 2:
        info.full_names.add(k)


@dataclass
class Verdict:
    level: str
    evidence: List[IdentityEvidence]
    strong: int
    weak: int
    reason: str


def distinctive(token: str, counts: Dict[str, int], n_with_appearance: int) -> bool:
    """R5: a cue is distinctive when few OTHER mentions in the case share it. The pair being
    compared is excluded, so two sightings of one person don't make their own cues common.
    With fewer than two other described people there is nothing to compare against, so no cue
    counts as distinctive."""
    if n_with_appearance - 2 < 2:
        return False
    others = max(0, counts.get(token, 0) - 2)
    return others / max(1, n_with_appearance - 2) <= 0.34


def verify(a: MentionInfo, b: MentionInfo, counts: Dict[str, int], n_with_appearance: int, voice_thr: float,
           voice_min_s: float, min_overlap: int, cited: Optional[Set[str]] = None) -> Verdict:
    """Re-verify identity cues between two mentions. `cited`: the evidence types a proposal
    relied on; only those count (R1). None means: count every verified cue."""
    ev: List[IdentityEvidence] = []
    strong_types: Set[str] = set()
    weak_types: Set[str] = set()
    cards = sorted(set(a.card_ids) | set(b.card_ids))

    def ok(t: str) -> bool:
        return cited is None or t in cited or (t == "name" and "self_identification" in cited)

    acct = (a.phones & b.phones) | (a.emails & b.emails)
    if acct and ok("account"):
        ev.append(IdentityEvidence(type="account", card_ids=cards, detail=f"same account: {sorted(acct)}"))
        strong_types.add("account")
    shared_full = a.full_names & b.full_names
    shared_names = a.names & b.names
    if shared_full and ok("name"):
        ev.append(IdentityEvidence(type="name", card_ids=cards, detail=f"same full name: {sorted(shared_full)}"))
        strong_types.add("name")
    elif shared_names and ok("name"):
        ev.append(IdentityEvidence(type="name", card_ids=cards, detail=f"same single name: {sorted(shared_names)}"))
        weak_types.add("name")
    if a.voice and b.voice and ok("voice"):
        sim = cosine(a.voice, b.voice)
        if sim >= voice_thr:
            separated = a.voice_diarized and b.voice_diarized
            enough = a.speech_s >= voice_min_s and b.speech_s >= voice_min_s and separated
            ev.append(IdentityEvidence(type="voice", card_ids=cards,
                                       detail=f"voice similarity {sim:.2f}; speech {a.speech_s:.0f}s/{b.speech_s:.0f}s"
                                       + ("" if separated else "; speakers not separated (weak)")))
            (strong_types if enough else weak_types).add("voice")
    shared_app = a.appearance & b.appearance
    if shared_app and ok("appearance"):
        rare = sorted(t for t in shared_app if distinctive(t, counts, n_with_appearance))
        if len(rare) >= 3:
            strong_types.add("appearance")
        elif len(shared_app) >= min_overlap:
            weak_types.add("appearance")
        if len(shared_app) >= min_overlap or len(rare) >= 3:
            ev.append(IdentityEvidence(type="appearance", card_ids=cards,
                                       detail=f"shared appearance {sorted(shared_app)}; distinctive {rare}"))
    strong, weak = len(strong_types), len(weak_types - strong_types)
    if strong >= 2:
        level = "ID3"
    elif strong == 1:
        level = "ID2"
    elif weak:
        level = "ID1"
    else:
        level = "ID0"
    reason = f"strong cues {sorted(strong_types)}, weak cues {sorted(weak_types - strong_types)}"
    return Verdict(level=level, evidence=ev, strong=strong, weak=weak, reason=reason)


def cannot_link(a: MentionInfo, b: MentionInfo, must_not: Set[Tuple[str, str]],
                impossible: Optional[Set[Tuple[str, str]]] = None) -> Optional[str]:
    """R2. Returns the reason two mentions cannot be one person, or None."""
    if a.source_id == b.source_id and a.source_kind in ("video", "audio") and a.mention != b.mention:
        return f"two different people in the same {a.source_kind} ({a.source_id})"
    pair = tuple(sorted((a.key, b.key)))
    if pair in must_not:
        return "a must_not_merge constraint"
    if impossible and pair in impossible:
        return "travel between their places is impossible in the solved time windows"
    return None
