"""Evidence-side records: sources, recorders, entities and observation cards (proposal §4.1-4.4).

Names deliberately avoid v1's `derived_from` and `informant` (proposal §4): a source's origin is
`informant_id`, and copies are `depends_on`.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from forensynth import SCHEMA_VERSION
from forensynth.models.manifest import RecorderKind, SourceKind, SyncKind


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    schema_version: str = SCHEMA_VERSION


# ---------------------------------------------------------------- locker records

class Recorder(Model):
    recorder_id: str
    kind: RecorderKind = "unknown"
    sync: SyncKind = "unknown"
    timezone: str = "Asia/Kolkata"
    max_abs_offset: float = 86400.0
    is_reference: bool = False
    known: bool = True                   # False: implied because a source named no recorder
    declared_offset: Optional[float] = None
    declared_by: Optional[str] = None
    method: Optional[str] = None


class Location(Model):
    location_id: str
    description: str = ""
    travel_s: Dict[str, float] = Field(default_factory=dict)


class Gap(Model):
    start_s: float
    end_s: float
    reason: str


class Coverage(Model):
    """What a source could have shown. Absence counts only where coverage_ok (I6)."""
    field_of_view: Optional[str] = None
    recording_gaps: List[Gap] = Field(default_factory=list)
    not_examined: List[Gap] = Field(default_factory=list)
    recording: bool = True


class Timing(Model):
    """Video: the container clock and the overlay clock, and whether they agree (§6.1)."""
    container_duration_s: Optional[float] = None
    fps: Optional[float] = None
    overlay_readings: List[Tuple[float, str]] = Field(default_factory=list)  # (clip seconds, text)
    overlay_start: Optional[datetime] = None
    overlay_consistent: Optional[bool] = None
    note: str = ""


class Source(Model):
    source_id: str
    path: str
    kind: SourceKind
    sha256: str
    size_bytes: int
    fingerprint: Optional[str] = None
    recorder_id: str
    camera_id: Optional[str] = None
    location_id: Optional[str] = None
    informant_id: str
    depends_on: List[str] = Field(default_factory=list)
    received_from: Optional[str] = None
    received_at: Optional[datetime] = None
    start_time: Optional[datetime] = None
    language: Optional[str] = None
    meta: Dict[str, Any] = Field(default_factory=dict)
    coverage: Coverage = Field(default_factory=Coverage)
    timing: Timing = Field(default_factory=Timing)
    notes: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------- cards

TimeBasis = Literal["clock_overlay", "explicit", "relative", "vague", "window", "before_report",
                    "clip_relative", "unreliable", "unknown"]
Basis = Literal["observed", "reported", "claimed", "inferred"]
SpeechAct = Literal["asserted", "denied", "question", "hypothetical", "quoted",
                    "claim_about_witnesses"]
Part = Literal["actor", "target", "speaker", "author", "described", "present"]
PassTag = Literal["A", "B", "A+B"]


class TimeRange(Model):
    """A range on one recorder's clock. lo == hi for a precise reading."""
    lo: datetime
    hi: datetime
    basis: TimeBasis
    recorder_id: str
    text: Optional[str] = None       # the words or overlay the time came from
    anchor: Optional[str] = None     # for relative times: what it is relative to

    @model_validator(mode="after")
    def _ordered(self) -> "TimeRange":
        if self.hi < self.lo:
            raise ValueError("time range hi is before lo")
        if self.lo.tzinfo is None or self.hi.tzinfo is None:
            raise ValueError("time ranges must be timezone-aware")
        return self


class Participant(Model):
    mention: str
    part: Part


class Grounding(Model):
    quote: Optional[str] = None
    char_span: Optional[Tuple[int, int]] = None
    frames_s: List[float] = Field(default_factory=list)   # seconds into the clip
    segment_s: Optional[Tuple[float, float]] = None       # seconds into the recording

    @model_validator(mode="after")
    def _something(self) -> "Grounding":
        if not (self.quote or self.frames_s or self.segment_s):
            raise ValueError("a card must be grounded in a quote, frames or a recording segment")
        return self


class Absent(Model):
    item: str
    answer: Literal["present", "absent", "cant_tell"]
    coverage_ok: bool


class ExtractorInfo(Model):
    agent: str
    model_id: Optional[str] = None
    prompt_version: Optional[str] = None
    call_hash: Optional[str] = None


class Card(Model):
    """One fact from one source (§4.4)."""
    card_id: str
    source_id: str
    pass_: PassTag = Field("A", alias="pass")
    mention: str                      # main actor as named in this source; placeholders unique per card
    participants: List[Participant] = Field(default_factory=list)
    speech_act: SpeechAct = "asserted"
    quoted_by: Optional[str] = None
    description: str
    event_type: Optional[str] = None  # set by the labelling step; "other" / "out_of_scope"
    count: Optional[int] = None
    event_time: Optional[TimeRange] = None
    report_time: Optional[TimeRange] = None
    duration_s: Optional[Tuple[float, float]] = None
    location_id: Optional[str] = None
    basis: Basis = "observed"
    absent: Optional[Absent] = None
    identity_cues: Dict[str, str] = Field(default_factory=dict)
    grounding: Grounding
    extractor: ExtractorInfo
    flags: List[str] = Field(default_factory=list)   # e.g. "prompted_only", "possible_injection"
    # roles a source STATES ("the accused", "a witness"): mention -> the words as written. Never
    # inferred from behaviour, never identity evidence (I4); shown with their source.
    described_roles: Dict[str, str] = Field(default_factory=dict)
    # mention -> schema role name, proposed by the labelling model for a stated phrase that no schema
    # alias matches ("someone passing by" -> witness). Accepted only if the role is in the schema;
    # always shown as the model's reading, never as an alias match.
    mapped_roles: Dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------- entities

EntityType = Literal["person", "group", "account", "device", "vehicle"]


class Entity(Model):
    entity_id: str
    type: EntityType = "person"
    mentions: List[str]                       # "<source_id>:<mention>" keys
    identity_cues: Dict[str, List[str]] = Field(default_factory=dict)
    count: Optional[int] = None               # groups
    label: str = ""                           # neutral display label, e.g. "Person A"
