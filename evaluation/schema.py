"""The ground-truth schema (gt-1), validated with Pydantic.

Actual occurrence, evidence basis, reconstructability and confirmation are separate fields, not one status:
an event can have happened (occurred=yes), be known only from an allegation (basis=alleged) and so be only
partly reconstructable. Timestamp uncertainty (TimeSpec) is kept apart from how long the event lasted (Duration).

Existing answer keys are never edited: convert_key.py reads them into this schema, and the annotations they lack
come from a separate overlay file written by a human (see convert_key.template()).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Occurred = Literal["yes", "no", "unknown"]
Basis = Literal["observed", "inferred", "reported", "alleged", "unknown"]
Reconstructable = Literal["full", "partial", "none"]
TemporalKind = Literal["before", "after", "simultaneous", "overlaps", "during", "contains", "unknowable"]


class Mention(BaseModel):
    evidence_id: Optional[str] = None      # None: an alias known only by name (keys without evidence references)
    description: str


class Person(BaseModel):
    person_id: str
    name: str
    kind: str = "person"
    roles: list[str] = Field(default_factory=list)     # accepted roles; the first is the reference label
    mentions: list[Mention] = Field(default_factory=list)


class EvidenceRef(BaseModel):
    evidence_id: str
    locator: Optional[str] = None          # quote, transcript segment, clip interval or log row (overlay)
    note: Optional[str] = None


class TimeSpec(BaseModel):
    """When it happened, as precisely as the ground truth knows: a point and/or an uncertainty interval."""
    point: Optional[str] = None
    earliest: Optional[str] = None
    latest: Optional[str] = None
    precision_sec: Optional[float] = None


class Duration(BaseModel):
    """How long the event itself lasted (not uncertainty)."""
    start: str
    end: str


class Participant(BaseModel):
    person_id: str
    role: Optional[str] = None


class Event(BaseModel):
    event_id: str
    description: str
    event_type: Optional[str] = None       # informative only: alignment never depends on a fixed type list
    participants: list[Participant] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    location: Optional[str] = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    time: TimeSpec = Field(default_factory=TimeSpec)
    duration: Optional[Duration] = None
    occurred: Occurred = "yes"             # what actually happened
    basis: Basis = "unknown"               # how the evidence supports it
    reconstructable: Optional[Reconstructable] = None   # None: not annotated (counted as reconstructable, flagged)
    confirmed: bool = False                # a confirmed case fact
    order_index: Optional[int] = None      # keys that give only an order


class TemporalRelation(BaseModel):
    a: str
    b: str
    relation: TemporalKind
    note: Optional[str] = None


class CausalRelation(BaseModel):
    source: str
    target: str
    kind: str


class Claim(BaseModel):
    claim_id: str
    text: str
    group: str = "claims"                  # fir | statements | claims
    labels: list[str]                      # accepted labels, first = reference


class ExpectedUncertainty(BaseModel):
    fact: str
    expected: str


class GroundTruth(BaseModel):
    schema_version: Literal["gt-1"] = "gt-1"
    case_id: str
    timezone: Optional[str] = None
    modalities: list[str] = Field(default_factory=list)
    source: dict = Field(default_factory=dict)          # which key (and overlay) it came from, with hashes
    people: list[Person] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    temporal: list[TemporalRelation] = Field(default_factory=list)
    causal: list[CausalRelation] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    uncertainty: list[ExpectedUncertainty] = Field(default_factory=list)
    label_synonyms: dict = Field(default_factory=dict)
    rubric: Optional[dict] = None                       # a key's own weighted checks, if it has them
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _references(self):
        events = {e.event_id for e in self.events}
        people = {p.person_id for p in self.people}
        for e in self.events:
            for p in e.participants:
                if p.person_id not in people:
                    raise ValueError(f"event {e.event_id}: unknown participant {p.person_id}")
        for r in self.temporal:
            if r.a not in events or r.b not in events:
                raise ValueError(f"temporal relation {r.a}-{r.b}: unknown event")
        for c in self.causal:
            if c.source not in events or c.target not in events:
                raise ValueError(f"causal relation {c.source}->{c.target}: unknown event")
        return self

    @property
    def multimodal(self) -> bool:
        return len(set(self.modalities) - {"fir"}) > 1 or bool(set(self.modalities) & {"audio", "video"})

    def person(self, pid: str) -> Optional[Person]:
        return next((p for p in self.people if p.person_id == pid), None)
