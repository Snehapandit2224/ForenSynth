"""Evidence locker (§6.1): chain of custody and the facts everything else relies on. No AI.

Tables live in the shared SQLite file and are write-once (I1): triggers refuse UPDATE and
DELETE. Adding evidence creates a new case version; nothing is ever changed in place.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from forensynth import media
from forensynth.manifest import Bundle
from forensynth.models import Coverage, Finding, Gap, Location, Recorder, Source, Timing

LOCKER_TABLES = ("case_versions", "sources", "recorders", "locations")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS case_versions (
  case_id TEXT, version INTEGER, created_at TEXT, content_hash TEXT, notes TEXT,
  PRIMARY KEY (case_id, version));
CREATE TABLE IF NOT EXISTS sources (
  case_id TEXT, version INTEGER, source_id TEXT, sha256 TEXT, record TEXT,
  PRIMARY KEY (case_id, version, source_id));
CREATE TABLE IF NOT EXISTS recorders (
  case_id TEXT, version INTEGER, recorder_id TEXT, record TEXT,
  PRIMARY KEY (case_id, version, recorder_id));
CREATE TABLE IF NOT EXISTS locations (
  case_id TEXT, version INTEGER, location_id TEXT, record TEXT,
  PRIMARY KEY (case_id, version, location_id));
"""


def _triggers() -> str:
    out = []
    for t in LOCKER_TABLES:
        for op in ("UPDATE", "DELETE"):
            out.append(f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} BEFORE {op} ON {t} "
                       f"BEGIN SELECT RAISE(ABORT, 'evidence locker is write-once'); END;")
    return "\n".join(out)


@dataclass
class LockerResult:
    case_id: str
    version: int
    sources: Dict[str, Source]
    recorders: Dict[str, Recorder]
    locations: Dict[str, Location]
    findings: List[Finding] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


class Locker:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA + _triggers())

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    # ------------------------------------------------------------------ register
    def register(self, bundle: Bundle) -> LockerResult:
        case_id = bundle.manifest.case_id
        sources: Dict[str, Source] = {}
        findings: List[Finding] = []
        notes = list(bundle.notes)
        seen_fp: Dict[str, str] = {}

        for decl in bundle.sources:
            path = bundle.path(decl)
            sha = media.sha256_file(path)
            src = Source(
                source_id=decl.id, path=decl.path, kind=decl.kind, sha256=sha, size_bytes=path.stat().st_size,
                recorder_id=decl.recorder_id or f"R_{decl.id}", camera_id=decl.camera_id,
                location_id=decl.location_id, informant_id=decl.informant_id or decl.id,
                depends_on=list(decl.depends_on), received_from=decl.received_from,
                received_at=decl.received_at, start_time=decl.start_time, language=decl.language,
                meta=dict(decl.meta))
            self._inspect(path, src, findings)
            fp = src.fingerprint or sha
            if fp in seen_fp:
                first = seen_fp[fp]
                if first not in src.depends_on:
                    src.depends_on.append(first)
                src.notes.append(f"same content as {first}: marked as depending on it")
                findings.append(Finding(finding_id=f"dup:{src.source_id}", kind="duplicate_evidence",
                                        severity="minor", evidence_ids=[first, src.source_id],
                                        detail=f"{src.source_id} has the same content as {first}",
                                        raised_by="locker"))
            else:
                seen_fp[fp] = src.source_id
            sources[src.source_id] = src

        content_hash = hashlib.sha256(json.dumps(
            {"manifest": bundle.manifest.model_dump(mode="json"),
             "sha": sorted((s.source_id, s.sha256) for s in sources.values())}, sort_keys=True).encode()).hexdigest()
        version = self._store(case_id, content_hash, sources, bundle.recorders, bundle.locations, notes)
        return LockerResult(case_id=case_id, version=version, sources=sources, recorders=dict(bundle.recorders),
                            locations=dict(bundle.locations), findings=findings, notes=notes)

    def _inspect(self, path: Path, src: Source, findings: List[Finding]) -> None:
        suffix = path.suffix.lower()
        try:
            if src.kind == "video":
                info = media.video_info(path)
                src.meta.update({k: info[k] for k in ("fps", "frames", "width", "height", "duration_s")})
                src.timing = Timing(container_duration_s=info["duration_s"], fps=info["fps"],
                                    note="overlay not yet read (video agent or OCR)")
                gaps = media.container_gaps(info["stamps"], info["fps"])
                src.coverage = Coverage(recording_gaps=[Gap(start_s=a, end_s=b, reason="container timestamp gap")
                                                        for a, b in gaps])
                src.fingerprint = media.video_fingerprint(path)
                if gaps:
                    findings.append(Finding(finding_id=f"gap:{src.source_id}", kind="recording_gap",
                                            severity="minor", evidence_ids=[src.source_id],
                                            detail=f"{len(gaps)} gap(s) in frame timestamps", raised_by="locker"))
            elif src.kind == "audio" and suffix == ".wav":
                info = media.wav_info(path)
                src.meta.update({"rate": info["rate"], "channels": info["channels"],
                                 "duration_s": info["duration_s"]})
                src.fingerprint = media.audio_fingerprint(path)
            elif src.kind in ("video", "audio"):
                src.notes.append(f"{suffix} metadata not read (only .wav and OpenCV-readable video)")
            else:
                src.fingerprint = media.text_fingerprint(path.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:                    # recorded, never silent
            src.notes.append(f"could not inspect file: {e}")
            findings.append(Finding(finding_id=f"unreadable:{src.source_id}", kind="processing_failure",
                                    severity="major", evidence_ids=[src.source_id],
                                    detail=f"file could not be inspected: {e}", raised_by="locker"))

    def _store(self, case_id, content_hash, sources, recorders, locations, notes) -> int:
        with self._conn() as c:
            row = c.execute("SELECT version FROM case_versions WHERE case_id=? AND content_hash=?",
                            (case_id, content_hash)).fetchone()
            if row:
                return int(row[0])                # identical evidence: same version
            version = 1 + (c.execute("SELECT COALESCE(MAX(version), 0) FROM case_versions WHERE case_id=?",
                                     (case_id,)).fetchone()[0])
            c.execute("INSERT INTO case_versions VALUES (?,?,?,?,?)",
                      (case_id, version, datetime.now(timezone.utc).isoformat(), content_hash, json.dumps(notes)))
            for s in sources.values():
                c.execute("INSERT INTO sources VALUES (?,?,?,?,?)",
                          (case_id, version, s.source_id, s.sha256, s.model_dump_json()))
            for r in recorders.values():
                c.execute("INSERT INTO recorders VALUES (?,?,?,?)",
                          (case_id, version, r.recorder_id, r.model_dump_json()))
            for loc in locations.values():
                c.execute("INSERT INTO locations VALUES (?,?,?,?)",
                          (case_id, version, loc.location_id, loc.model_dump_json()))
            return version

    def load(self, case_id: str, version: int) -> Dict[str, Source]:
        with self._conn() as c:
            rows = c.execute("SELECT record FROM sources WHERE case_id=? AND version=? ORDER BY source_id",
                             (case_id, version)).fetchall()
        return {s.source_id: s for s in (Source.model_validate_json(r[0]) for r in rows)}
