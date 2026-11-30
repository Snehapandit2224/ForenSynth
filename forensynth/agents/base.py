"""What every agent receives and returns."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from forensynth.config import Config
from forensynth.llm import LLMClient
from forensynth.manifest import Bundle
from forensynth.models import Card, Finding, Recorder, Source, TimeRange, Timing

HUMAN_CLOCK = "human"    # times people state: estimates of true time, uncertainty in the range width


@dataclass
class AgentContext:
    cfg: Config
    llm: LLMClient
    bundle: Bundle
    sources: Dict[str, Source]
    recorders: Dict[str, Recorder]
    brief: Optional[Any] = None          # CaseBrief, set after the Case Brief runs
    video_llm: Optional[LLMClient] = None
    video_fallback_llm: Optional[LLMClient] = None
    video_switched: Optional[str] = None  # why the case switched to the fallback video model

    def __post_init__(self) -> None:
        if self.video_llm is None:
            self.video_llm = LLMClient(self.cfg.video_llm, reasoning=False) if self.cfg.video_llm else self.llm
        if self.video_fallback_llm is None and self.cfg.video_fallback_llm:
            self.video_fallback_llm = LLMClient(self.cfg.video_fallback_llm, reasoning=False)

    @property
    def tz(self) -> str:
        return self.bundle.timezone

    def active_video_llm(self) -> LLMClient:
        """The one video model for this case: the fallback once the case has switched."""
        if self.video_switched and self.video_fallback_llm is not None:
            return self.video_fallback_llm
        return self.video_llm

    def all_traces(self) -> List[Dict[str, Any]]:
        seen, out = set(), []
        for client in (self.llm, self.video_llm, self.video_fallback_llm):
            if client is not None and id(client) not in seen:
                seen.add(id(client))
                out += client.trace
        return out


@dataclass
class AgentOutput:
    cards: List[Card] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    timing: Dict[str, Timing] = field(default_factory=dict)          # source_id -> video timing
    voices: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # "<sid>:<speaker>" -> {embedding, speech_s}
    transcripts: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    people_counts: Dict[str, int] = field(default_factory=dict)      # source_id -> max people in a frame

    def extend(self, other: "AgentOutput") -> "AgentOutput":
        self.cards += other.cards
        self.findings += other.findings
        self.notes += other.notes
        self.timing.update(other.timing)
        self.voices.update(other.voices)
        self.transcripts.update(other.transcripts)
        self.people_counts.update(other.people_counts)
        return self


class LLMParticipant(BaseModel):
    model_config = ConfigDict(extra="ignore")
    mention: str
    part: str = "described"


class LLMCard(BaseModel):
    """What a describing model returns for one card. Extra keys are ignored; checked fields are
    re-derived by code (basis, placeholders, times)."""
    model_config = ConfigDict(extra="ignore")
    mention: str = "unknown"
    participants: List[LLMParticipant] = Field(default_factory=list)
    speech_act: str = "asserted"
    quoted_by: Optional[str] = None
    description: str
    quote: Optional[str] = None
    time_text: Optional[str] = None
    time_iso: Optional[str] = None
    time_lo_iso: Optional[str] = None
    time_hi_iso: Optional[str] = None
    time_basis: str = "unknown"
    count: Optional[int] = None
    identity_cues: Dict[str, str] = Field(default_factory=dict)
    described_roles: Dict[str, str] = Field(default_factory=dict)
    segment: Optional[Tuple[float, float]] = None      # audio: seconds into the recording
    start_s: Optional[float] = None                     # video: seconds into the clip
    end_s: Optional[float] = None


class LLMCards(BaseModel):
    model_config = ConfigDict(extra="ignore")
    cards: List[LLMCard] = Field(default_factory=list)


PLACEHOLDERS = {"unknown", "unknown_person", "someone", "a person", "person", "unidentified", "man",
                "woman", "unknown man", "unknown woman", "n/a", "none", ""}

SPEECH_ACTS = {"asserted", "denied", "question", "hypothetical", "quoted", "claim_about_witnesses"}
PARTS = {"actor", "target", "speaker", "author", "described", "present"}


def stated_roles(raw_roles: Dict[str, str], source_text: str, rename) -> Dict[str, str]:
    """Keep a role only if its words appear in the source (a role is stated, never inferred).
    `rename` maps the model's mention to the card's mention (placeholders made unique)."""
    from forensynth.textutil import norm
    text = norm(source_text)
    out = {}
    for mention, role in (raw_roles or {}).items():
        role = (role or "").strip()
        if mention and role and norm(role) in text:
            out[rename(mention)] = role
    return out


def card_id(source_id: str, i: int, pass_: str = "A") -> str:
    return f"{source_id}.{pass_}{i:03d}"


def failure(source_id: str, agent: str, err: Exception) -> Finding:
    return Finding(finding_id=f"fail:{agent}:{source_id}", kind="processing_failure", severity="major",
                   evidence_ids=[source_id], detail=f"{agent} could not process {source_id}: {err}",
                   raised_by=agent)


def point_range(dt: datetime, eps_s: float, basis: str, recorder_id: str, text: Optional[str] = None) -> TimeRange:
    return TimeRange(lo=dt - timedelta(seconds=eps_s), hi=dt + timedelta(seconds=eps_s), basis=basis,
                     recorder_id=recorder_id, text=text)
