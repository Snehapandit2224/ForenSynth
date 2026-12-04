#!/usr/bin/env python3
"""
ForenSynth - the case manifest: one file per case, one entry per evidence file.

It holds COLLECTION FACTS only - where a recording was made, when, on which
device, how far its clock can be trusted. It never holds names, roles or
conclusions: those would hand the answer to the agents that are supposed to
find it, and the checker refuses them. What is not known stays null; a guess
would be read as a fact.

    # 1. write a manifest for a folder of evidence (fills in ids, paths, types, fingerprints)
    python agents/field_agents/evidence_manifest.py --scan path/to/CASE_1 --case-id CASE_1
    # 2. fill in the nulls you know: capture_location, start_time, device_id, clock ...
    # 3. check it
    python agents/field_agents/evidence_manifest.py --check path/to/CASE_1/case_manifest.json

Fields of an entry

    evidence_id       unique, e.g. "E1"
    modality          fir | text | audio | video
    path              relative to the manifest
    sha256            fingerprint: a changed file is refused
    source            what kind of source: cctv, phone_call, interview, email, chat, access_log ...
    device_id         the exact camera, phone, recorder or system
    capture_location  where the DEVICE or recording was. Never "the scene of crime": whether something
                      happened there is for the evidence to show.
    start_time        when it starts, AS THE DEVICE SHOWED IT, e.g. "2026-11-20T09:05:00+05:30"
    clock_status      verified (compared with a correct clock) | unverified | unknown
    clock_offset_sec  seconds the device's clock runs fast (negative: slow); null if nobody compared it
    derived_from      evidence_id of what it was made from (a transcript of a recording ...)
  audio:  recording_type (call | interview | voice_note | room), language
  text:   doc_type (email | chat | sms | witness_statement | letter | log | police_note ...), written_time,
          author_account, recipient_accounts
  video:  camera_view (what the camera covers)

Times are turned into the case's own local time: `timezone` in the manifest
(e.g. "+05:30"). Real time = time shown - clock_offset_sec.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODALITIES = ("fir", "text", "audio", "video")
CLOCK_STATUS = ("verified", "unverified", "unknown")
COMMON = ("evidence_id", "modality", "path", "sha256", "source", "device_id", "capture_location", "start_time",
          "clock_status", "clock_offset_sec", "derived_from")
EXTRA = {
    "fir": (),
    "text": ("doc_type", "written_time", "author_account", "recipient_accounts"),
    "audio": ("recording_type", "language"),
    "video": ("camera_view",),
}
EXTENSIONS = {
    "text": {".txt", ".md", ".eml", ".json", ".log", ".csv"},
    "audio": {".wav", ".mp3", ".m4a", ".flac", ".ogg"},
    "video": {".mp4", ".mov", ".webm", ".mkv"},
}
MANIFEST_NAME = "case_manifest.json"
# a conclusion, not a collection fact
_FORBIDDEN = re.compile(r"(?i)role|suspect|victim|witness|accused|culprit|guilt|person|people|actor|identity|crime|incident"
                        r"|event|answer|label|truth")


class ManifestError(ValueError):
    """The manifest cannot be used; the message lists every problem."""


def parse_timezone(value) -> timezone:
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", str(value or "").strip())
    if not m:
        raise ValueError(f"timezone {value!r} is not like +05:30")
    minutes = int(m.group(2)) * 60 + int(m.group(3))
    return timezone(timedelta(minutes=minutes if m.group(1) == "+" else -minutes))


def local_time(value, tz: timezone | None) -> datetime | None:
    """An ISO time as the case's local time, without an offset. A time that
    states no offset is already local."""
    if value in (None, ""):
        return None
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        dt = dt.astimezone(tz or timezone.utc).replace(tzinfo=None)
    return dt


def real_time(shown: datetime | None, entry: dict | None) -> datetime | None:
    """Time shown by the device -> real time. Unchanged if nobody compared
    its clock with a correct one."""
    offset = (entry or {}).get("clock_offset_sec")
    return shown - timedelta(seconds=offset) if shown is not None and offset is not None else shown


def clock_note(entry: dict | None) -> str:
    """How far the times of this evidence can be trusted, in words."""
    entry = entry or {}
    offset, status = entry.get("clock_offset_sec"), entry.get("clock_status") or "unknown"
    if offset:
        return f"device clock ran {abs(offset)} s {'fast' if offset > 0 else 'slow'}, corrected ({status})"
    return {"verified": "clock checked, correct", "unverified": "clock not checked, could be wrong"}.get(status, "clock unknown")


def fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# =============================================================================
# Reading and checking
# =============================================================================

def check_manifest(data, folder: Path, hashes: bool = True) -> tuple[list[str], list[str]]:
    """(errors, warnings). Errors make it unusable."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, dict) or not isinstance(data.get("evidence"), list):
        return ["not a case manifest: expected {\"case_id\", \"timezone\", \"evidence\": [...]}"], []
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(data.get("case_id") or "")):
        errors.append("case_id may only contain letters, digits, '_' and '-'")
    tz = None
    if data.get("timezone"):
        try:
            tz = parse_timezone(data["timezone"])
        except ValueError as exc:
            errors.append(str(exc))
    ids: set = set()
    paths: set = set()
    aware = naive = 0
    for i, e in enumerate(data["evidence"], 1):
        where = f"entry {i}"
        if not isinstance(e, dict):
            errors.append(f"{where}: not an object")
            continue
        where = f"{e.get('evidence_id') or where}"
        eid, modality = str(e.get("evidence_id") or ""), e.get("modality")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", eid):
            errors.append(f"{where}: evidence_id is missing or has other characters than letters, digits, '_', '-'")
        elif eid in ids:
            errors.append(f"{where}: evidence_id is used twice")
        ids.add(eid)
        if modality not in MODALITIES:
            errors.append(f"{where}: modality must be one of {', '.join(MODALITIES)}")
            continue
        for key in e:
            if key in COMMON or key in EXTRA[modality] or key == "note":
                continue
            if _FORBIDDEN.search(key):
                errors.append(f"{where}: '{key}' is a conclusion, not a collection fact - remove it")
            else:
                warnings.append(f"{where}: unknown field '{key}' is ignored")
        path = folder / str(e.get("path") or "")
        if not e.get("path") or not path.is_file():
            errors.append(f"{where}: file not found: {e.get('path')}")
        else:
            if path.resolve() in paths:
                errors.append(f"{where}: {e['path']} is listed twice")
            paths.add(path.resolve())
            if not e.get("sha256"):
                warnings.append(f"{where}: no sha256 - a change to the file would not be noticed")
            elif hashes and fingerprint(path) != str(e["sha256"]).lower():
                errors.append(f"{where}: the file has changed since the manifest was written (sha256 differs)")
        for key in ("start_time", "written_time"):
            if e.get(key):
                try:
                    dt = datetime.fromisoformat(str(e[key]).replace("Z", "+00:00"))
                except ValueError:
                    errors.append(f"{where}: {key} is not ISO 8601, e.g. 2026-11-20T09:05:00+05:30")
                    continue
                aware, naive = aware + (dt.tzinfo is not None), naive + (dt.tzinfo is None)
        if e.get("clock_status") not in (None, *CLOCK_STATUS):
            errors.append(f"{where}: clock_status must be one of {', '.join(CLOCK_STATUS)}")
        offset = e.get("clock_offset_sec")
        if offset is not None and (isinstance(offset, bool) or not isinstance(offset, (int, float))):
            errors.append(f"{where}: clock_offset_sec must be a number of seconds, or null")
        if modality in ("audio", "video") and not e.get("start_time"):
            warnings.append(f"{where}: no start_time - its events will have no time unless the recording shows one")
        if modality in ("audio", "video") and not e.get("capture_location"):
            warnings.append(f"{where}: no capture_location")
    for e in data["evidence"]:
        if isinstance(e, dict) and e.get("derived_from") and e["derived_from"] not in ids:
            errors.append(f"{e.get('evidence_id')}: derived_from names {e['derived_from']}, which is not in the manifest")
    if sum(1 for e in data["evidence"] if isinstance(e, dict) and e.get("modality") == "fir") > 1:
        errors.append("more than one FIR")
    if aware and tz is None:
        errors.append("some times state an offset: set \"timezone\" (e.g. \"+05:30\") so that all can be put in local time")
    if aware and naive:
        warnings.append("some times state an offset and some don't: those without are taken as local time")
    return errors, warnings


def load_case_manifest(path, hashes: bool = True) -> dict:
    """The manifest, checked, with absolute paths and local start times.
    Raises ManifestError listing everything wrong."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"{path}: {exc}") from exc
    errors, warnings = check_manifest(data, path.parent, hashes)
    if errors:
        raise ManifestError(f"{path.name}:\n  - " + "\n  - ".join(errors))
    tz = parse_timezone(data["timezone"]) if data.get("timezone") else None
    entries = []
    for e in data["evidence"]:
        e = {**{k: None for k in COMMON + EXTRA[e["modality"]]}, **e}
        e["path"] = str((path.parent / e["path"]).resolve())
        e["clock_status"] = e["clock_status"] or "unknown"
        e["starts"] = real_time(local_time(e["start_time"], tz), e)
        if e["modality"] == "text":
            e["written"] = real_time(local_time(e["written_time"], tz), e)
        entries.append(e)
    return {"case_id": data["case_id"], "timezone": data.get("timezone"), "tz": tz, "evidence": entries,
            "warnings": warnings, "manifest_path": str(path.resolve())}


def is_case_manifest(path) -> bool:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and isinstance(data.get("evidence"), list)


def entries_of(manifest: dict | None, modality: str) -> list[dict]:
    return [e for e in (manifest or {}).get("evidence", []) if e["modality"] == modality]


def entry_for(manifest: dict | None, path) -> dict | None:
    """The entry of a file, or None."""
    want = Path(path).resolve()
    return next((e for e in (manifest or {}).get("evidence", []) if Path(e["path"]) == want), None)


def pipeline_evidence(manifest: dict) -> dict:
    """The `evidence` argument of pipeline/graph.py run_pipeline()."""
    path = manifest["manifest_path"]
    fir = entries_of(manifest, "fir")
    return {
        "manifest": path,
        "fir": fir[0]["path"] if fir else None,
        "text": [e["path"] for e in entries_of(manifest, "text")] or None,
        "audio_manifest": [path] if entries_of(manifest, "audio") else None,
        "video": path if entries_of(manifest, "video") else None,
    }


# =============================================================================
# Writing one
# =============================================================================

def scan(folder: Path, case_id: str, tz: str = "+05:30") -> dict:
    """A manifest for the evidence files in a folder; what only the person
    who collected them knows is null."""
    entries = []
    files = sorted(f for f in folder.rglob("*") if f.is_file() and not any(p.startswith(".") for p in f.relative_to(folder).parts))
    for f in files:
        ext, name = f.suffix.lower(), f.name.lower()
        if "manifest" in name or name.endswith(("_schema.json", "_claims.json", "_obs_only.json", "_fir.json")):
            continue
        modality = next((m for m, exts in EXTENSIONS.items() if ext in exts), None)
        if modality is None:
            continue
        if modality == "text" and ext == ".txt" and re.match(r"fir\b|fir_", name):
            modality = "fir"
        e = {k: None for k in COMMON + EXTRA[modality]}
        e.update(evidence_id=f"E{len(entries) + 1}", modality=modality, path=f.relative_to(folder).as_posix(),
                 sha256=fingerprint(f), clock_status="unknown")
        entries.append(e)
    return {"case_id": case_id, "timezone": tz, "evidence": entries}


def main() -> None:
    ap = argparse.ArgumentParser(description="Write or check a case manifest")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--scan", type=Path, metavar="FOLDER", help="Write FOLDER/case_manifest.json")
    what.add_argument("--check", type=Path, metavar="MANIFEST")
    what.add_argument("--fingerprint", type=Path, metavar="MANIFEST",
                      help="Fill in sha256 for every file that exists, keeping everything else (run once the files are final)")
    ap.add_argument("--case-id", help="With --scan")
    ap.add_argument("--timezone", default="+05:30", help="With --scan: the case's local time (default +05:30)")
    ap.add_argument("--force", action="store_true", help="With --scan: replace an existing manifest")
    args = ap.parse_args()

    if args.scan:
        if not args.case_id:
            ap.error("--scan needs --case-id")
        if not args.scan.is_dir():
            sys.exit(f"[ERROR] No such folder: {args.scan}")
        out = args.scan / MANIFEST_NAME
        if out.exists() and not args.force:
            sys.exit(f"[ERROR] {out} exists - what you filled in would be lost. Use --force to replace it.")
        data = scan(args.scan, args.case_id, args.timezone)
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{len(data['evidence'])} evidence file(s) -> {out}\nNow fill in what you know; leave the rest null.")
        return
    if args.fingerprint:
        data = json.loads(args.fingerprint.read_text(encoding="utf-8-sig"))
        done, missing = 0, []
        for e in data.get("evidence", []):
            f = args.fingerprint.parent / str(e.get("path") or "")
            if f.is_file():
                e["sha256"] = fingerprint(f)
                done += 1
            else:
                missing.append(e.get("path"))
        args.fingerprint.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"sha256 filled in for {done} file(s)" + (f"; not found yet: {', '.join(map(str, missing))}" if missing else ""))
        return
    try:
        manifest = load_case_manifest(args.check)
    except ManifestError as exc:
        sys.exit(f"[ERROR] {exc}")
    for w in manifest["warnings"]:
        print(f"[WARNING] {w}")
    for e in manifest["evidence"]:
        print(f"{e['evidence_id']:<6} {e['modality']:<6} {Path(e['path']).name:<32} {e['starts'] or '-'}  "
              f"{e['capture_location'] or '-'}  [{clock_note(e)}]")
    print("OK")


if __name__ == "__main__":
    main()
