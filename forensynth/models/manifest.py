"""Input contract: the case bundle's case.yaml (proposal §4.0, I15).

Only case_id, manifest_version and each source's path and kind are required. Every optional
field has a fallback, applied by forensynth.manifest.load_bundle, which also records a
"not supplied" note for each fallback used.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceKind = Literal["video", "audio", "email", "sms", "chat", "statement", "first_report",
                     "machine_log", "other"]
RecorderKind = Literal["dvr", "phone", "mail_server", "terminal", "telecom", "unknown"]
SyncKind = Literal["network", "manual", "unknown"]

SUPPORTED_MANIFEST_VERSIONS = ("1",)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecorderDecl(_Strict):
    id: str
    kind: RecorderKind = "unknown"
    sync: SyncKind = "unknown"
    timezone: Optional[str] = None
    format: Optional[str] = None            # e.g. "24h", "12h", "dmy"
    declared_offset: Optional[float] = None  # seconds; true = reading + offset
    declared_by: Optional[str] = None
    method: Optional[str] = None             # how the offset was measured


class LocationDecl(_Strict):
    id: str
    description: str = ""
    travel_s: Dict[str, float] = Field(default_factory=dict)  # minimum seconds to other locations


class SourceDecl(_Strict):
    path: str
    kind: SourceKind
    id: Optional[str] = None
    start_time: Optional[datetime] = None
    recorder_id: Optional[str] = None
    camera_id: Optional[str] = None
    location_id: Optional[str] = None
    informant_id: Optional[str] = None
    depends_on: List[str] = Field(default_factory=list)
    received_from: Optional[str] = None
    received_at: Optional[datetime] = None
    language: Optional[str] = None
    meta: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("path")
    @classmethod
    def _inside_bundle(cls, v: str) -> str:
        p = v.replace("\\", "/")
        if p.startswith("/") or ":" in p.split("/")[0] or ".." in p.split("/"):
            raise ValueError(f"source path must be relative and inside the bundle: {v!r}")
        return p


class Manifest(_Strict):
    manifest_version: str
    case_id: str
    timezone: Optional[str] = None
    domain_hint: Optional[str] = None
    case_window: Optional[Tuple[datetime, datetime]] = None
    sources: List[SourceDecl] = Field(min_length=1)
    recorders: List[RecorderDecl] = Field(default_factory=list)
    locations: List[LocationDecl] = Field(default_factory=list)

    @field_validator("manifest_version")
    @classmethod
    def _version(cls, v: str) -> str:
        if str(v) not in SUPPORTED_MANIFEST_VERSIONS:
            raise ValueError(f"manifest_version {v!r} not supported (supported: {SUPPORTED_MANIFEST_VERSIONS})")
        return str(v)

    @model_validator(mode="after")
    def _references(self) -> "Manifest":
        ids = [s.id for s in self.sources if s.id]
        if len(ids) != len(set(ids)):
            raise ValueError("source ids must be unique")
        known = set(ids)
        for s in self.sources:
            for d in s.depends_on:
                if d not in known:
                    raise ValueError(f"source {s.id or s.path} depends_on unknown source {d!r}")
        rec_ids = [r.id for r in self.recorders]
        if len(rec_ids) != len(set(rec_ids)):
            raise ValueError("recorder ids must be unique")
        loc_ids = {loc.id for loc in self.locations}
        for s in self.sources:
            if s.location_id and self.locations and s.location_id not in loc_ids:
                raise ValueError(f"source {s.id or s.path} uses unknown location {s.location_id!r}")
        return self
