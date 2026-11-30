"""Reasoning-side records: identity links, events, claims, edges, findings, constraints,
hypotheses, review questions and trace records (proposal §4.5-4.10)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import Field, model_validator

from forensynth.models.core import Model

IdentityLevelName = Literal["ID0", "ID1", "ID2", "ID3"]
EventLevelName = Literal["E1", "E2", "E3", "E4", "E5"]
OffsetStatus = Literal["reference", "established", "suggested", "unconstrained", "relative_only"]


class IdentityEvidence(Model):
    type: Literal["name", "account", "voice", "appearance", "self_identification", "other"]
    card_ids: List[str]
    detail: str = ""


class IdentityLink(Model):
    a: str            # mention key "<source_id>:<mention>"
    b: str
    level: IdentityLevelName
    status: Literal["accepted", "possible", "rejected"]
    evidence: List[IdentityEvidence] = Field(default_factory=list)
    reason: str = ""
    origin: Literal["checker", "proposal", "human"] = "checker"


class EventParticipant(Model):
    entity_id: str
    part: str
    role_hint: Optional[str] = None
    role_source: Optional[str] = None     # card id the hint came from
    identity_level: IdentityLevelName = "ID3"  # weakest link joining this participant's mentions


class Attribution(Model):
    entity_id: str
    reason: str
    level: EventLevelName = "E2"


class Event(Model):
    event_id: str
    event_type: str
    card_ids: List[str]
    participants: List[EventParticipant] = Field(default_factory=list)
    start: Optional[Tuple[datetime, datetime]] = None   # earliest, latest (true time)
    end: Optional[Tuple[datetime, datetime]] = None
    level: EventLevelName = "E2"
    basis: Literal["observed", "reported", "claimed", "inferred"] = "observed"
    independent_informants: List[str] = Field(default_factory=list)
    prompted_only: bool = False
    fit_only: bool = False
    contradicted: bool = False
    attributions: List[Attribution] = Field(default_factory=list)
    location_id: Optional[str] = None
    notes: List[str] = Field(default_factory=list)


class Claim(Model):
    claim_id: str
    card_id: str
    about_event: Optional[str] = None
    status: Literal["supported", "contradicted", "untested", "unresolved"] = "untested"
    detail: str = ""


class Edge(Model):
    kind: Literal["performed_by", "participant", "supported_by", "same_moment", "same_entity",
                  "used_by", "reads_clock", "contradicts", "temporal", "causal", "expected_before",
                  "inferred"]
    src: str
    dst: str
    attrs: Dict[str, Any] = Field(default_factory=dict)


class Finding(Model):
    finding_id: str
    kind: str
    severity: Literal["blocking", "major", "minor"]
    evidence_ids: List[str]
    detail: str
    raised_by: str

    @model_validator(mode="after")
    def _cited(self) -> "Finding":
        if not self.evidence_ids:
            raise ValueError("a finding must cite evidence ids")
        return self


ConstraintKind = Literal["must_merge", "must_not_merge", "fix_offset", "accept_hypothesis",
                         "evidence_unreliable", "reexamine_pair", "disputed_link"]


class Constraint(Model):
    """Append-only (I7). Targets are cards, mentions, sources, recorders or link sets: never
    event ids, which change between rounds (§4.8)."""
    kind: ConstraintKind
    targets: List[str]
    origin: Literal["checker", "planner", "human"]
    case_version: int = 1
    reason: str = ""
    payload: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _no_event_ids(self) -> "Constraint":
        if any(t.startswith("event:") for t in self.targets):
            raise ValueError("constraints may not reference event ids")
        return self

    def key(self) -> Tuple[str, Tuple[str, ...]]:
        return self.kind, tuple(sorted(self.targets))


class OffsetEstimate(Model):
    recorder_id: str
    lo: Optional[float]         # seconds, true = reading + offset; None = unbounded
    hi: Optional[float]
    chosen: Optional[float]
    status: OffsetStatus
    support: int = 0
    relative_to: Optional[str] = None   # for relative_only groups


class Hypothesis(Model):
    hypothesis_id: str
    links_on: List[Tuple[str, str]]
    links_off: List[Tuple[str, str]]
    feasible: bool
    score: Tuple[int, int, int, int] = (0, 0, 0, 0)
    contradicted_cards: List[str] = Field(default_factory=list)
    offsets: List[OffsetEstimate] = Field(default_factory=list)
    depends_on_suggested: bool = False


class ReviewOption(Model):
    label: str
    consequences: str
    constraint: Optional[Constraint] = None


class ReviewQuestion(Model):
    question_id: str
    question: str
    evidence_ids: List[str]
    options: List[ReviewOption]
    reason: str
    answer: Optional[str] = None
    answered_by: Optional[str] = None
    answered_at: Optional[datetime] = None
    reasoning: Optional[str] = None
    case_version: int = 1


class TraceRecord(Model):
    stage: str
    kind: Literal["llm_call", "checker", "planner", "human", "note"]
    detail: Dict[str, Any] = Field(default_factory=dict)
