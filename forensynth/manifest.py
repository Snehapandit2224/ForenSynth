"""Load a case bundle and apply the §4.0 fallbacks, noting each one ("not supplied")."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from forensynth.models import Location, Manifest, Recorder, SourceDecl
from forensynth.times import DEFAULT_TZ

# Widest plausible offset by recorder kind and sync (§4.2). Seconds.
_MAX_OFFSET = {"network": 2.0, "phone": 60.0, "telecom": 2.0, "mail_server": 60.0, "dvr": 3600.0,
               "terminal": 3600.0, "unknown": 86400.0}


@dataclass
class Bundle:
    root: Path
    manifest: Manifest
    sources: List[SourceDecl]                 # with ids filled in, in manifest order
    recorders: Dict[str, Recorder]
    locations: Dict[str, Location]
    case_window: Optional[Tuple[datetime, datetime]]
    timezone: str
    notes: List[str] = field(default_factory=list)

    def path(self, src: SourceDecl) -> Path:
        return self.root / src.path


def max_abs_offset(kind: str, sync: str) -> float:
    if sync == "network":
        return _MAX_OFFSET["network"]
    return _MAX_OFFSET.get(kind, _MAX_OFFSET["unknown"])


def load_bundle(root: str | Path) -> Bundle:
    root = Path(root)
    mpath = root / "case.yaml"
    if not mpath.is_file():
        raise FileNotFoundError(f"no case.yaml in {root}")
    manifest = Manifest.model_validate(yaml.safe_load(mpath.read_text(encoding="utf-8")))
    notes: List[str] = []
    tz = manifest.timezone or DEFAULT_TZ
    if not manifest.timezone:
        notes.append(f"timezone not supplied: using {DEFAULT_TZ}")

    sources: List[SourceDecl] = []
    for i, s in enumerate(manifest.sources, start=1):
        sid = s.id or f"S{i:02d}"
        if not (root / s.path).is_file():
            # v1 lesson: a manifest naming a missing file silently dropped evidence.
            raise FileNotFoundError(f"source {sid}: file {s.path!r} is listed in case.yaml but missing")
        sources.append(s.model_copy(update={"id": sid}))
    ids = {s.id for s in sources}
    for s in sources:
        for d in s.depends_on:
            if d not in ids:
                raise ValueError(f"source {s.id} depends_on unknown source {d!r}")

    recorders: Dict[str, Recorder] = {}
    for r in manifest.recorders:
        recorders[r.id] = Recorder(recorder_id=r.id, kind=r.kind, sync=r.sync, timezone=r.timezone or tz,
                                   max_abs_offset=max_abs_offset(r.kind, r.sync), declared_offset=r.declared_offset,
                                   declared_by=r.declared_by, method=r.method)
    for s in sources:
        if s.recorder_id is None:
            rid = f"R_{s.id}"
            recorders[rid] = Recorder(recorder_id=rid, known=False, timezone=tz,
                                      max_abs_offset=_MAX_OFFSET["unknown"])
            notes.append(f"source {s.id}: recorder not supplied: own clock, offset unconstrained")
        elif s.recorder_id not in recorders:
            recorders[s.recorder_id] = Recorder(recorder_id=s.recorder_id, timezone=tz,
                                                max_abs_offset=_MAX_OFFSET["unknown"])
            notes.append(f"recorder {s.recorder_id}: not declared: kind unknown, widest offset bounds")
        if s.informant_id is None:
            notes.append(f"source {s.id}: informant not supplied: counted as its own informant; "
                         "corroboration may be overstated")
        if s.received_from is None or s.received_at is None:
            notes.append(f"source {s.id}: custody fields not supplied")
        if s.kind in ("video", "audio") and s.start_time is None:
            notes.append(f"source {s.id}: start_time not supplied: times inside it are relative only")
        if s.kind == "video" and s.location_id is None:
            notes.append(f"source {s.id}: location not supplied: no two-places-at-once check")

    network = sorted(rid for rid, r in recorders.items() if r.sync == "network")
    if network:
        recorders[network[0]].is_reference = True
        if len(network) > 1:
            notes.append(f"several network-synced recorders: {network[0]} used as reference (sorted by id)")
    else:
        notes.append("no network-synced recorder: times are reported relative to the first recorder")

    locations = {loc.id: Location(location_id=loc.id, description=loc.description, travel_s=loc.travel_s)
                 for loc in manifest.locations}
    if not locations:
        notes.append("locations not supplied: travel-time checks skipped")

    window = manifest.case_window
    if window is None:
        dated = sorted(t for s in sources for t in (s.start_time, s.received_at) if t is not None)
        if dated:
            window = (dated[0], dated[-1])
            notes.append("case_window not supplied: taken from the earliest and latest dated source")
        else:
            notes.append("case_window not supplied and no dated source: undated times stay undated")
    if not any(s.kind == "first_report" for s in sources):
        notes.append("no first report: the Case Brief skims all evidence")

    return Bundle(root=root, manifest=manifest, sources=sources, recorders=recorders, locations=locations,
                  case_window=window, timezone=tz, notes=notes)
