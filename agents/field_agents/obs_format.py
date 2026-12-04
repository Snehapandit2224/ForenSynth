"""
ForenSynth - the observation format every extractor writes.

An observation is what ONE source says or shows happened, and nothing more:
no role guesses, no matching of people across files. Those are ER's.

  who       entity          label local to this file; a name only if the source gives it
            entity_type     person | organisation | account | device
            co_entities     who did it together with them
            mentioned_entities, recipients
            reported_by     who is telling (the author, the speaker); told_by: who told THEM
            how_known       saw | was_told | inferred | not_stated
            alleged_roles   [{"person", "role", "by"}] - only a role the source itself gives somebody
  what      content, evidence (the quote, or the stretch of video), event_type, tags
            attributes      what people look like: value | "not present" | "can't tell"
  when      timestamp       when THIS EVENT happened; "" if the source does not say
            time_basis      explicit | relative | document_date | window | unknown
            claim_window    [from, to] if only a period is known
            not_after / not_before
            recorded_at, said_at, written_at - when it was recorded, said or written:
                            never the same thing as when it happened
            clock_status, clock_note
  where     event_location  where THIS EVENT happened, or null
            location_basis  stated | camera_coverage | incident | null
            capture_location  where the device or recording was (from the manifest)
  source    evidence_id, device_id, source, modality, derived_from

`location` (event_location or "unspecified") and `action` are there for the
rule-based ER / Timeline / Critique only.
"""
from __future__ import annotations

import re
from datetime import datetime

from event_types import ENTITY_KINDS

HOW_KNOWN = ("saw", "was_told", "inferred", "not_stated")
ROLES = ("suspect", "victim", "witness", "complainant")
# When the event is, seen from the moment it is told.
TIME_RELATIONS = ("now", "earlier", "planned", "unknown")
# The most an account can count for, by how its author knows it.
KNOWN_CONFIDENCE_CAP = {"saw": 1.0, "not_stated": 0.85, "was_told": 0.7, "inferred": 0.5}

ATTRIBUTES = ("headwear", "face_covering", "hair", "upper_clothing", "lower_clothing", "footwear", "bag_or_object",
              "build", "vehicle")
NOT_PRESENT, CANT_TELL = "not present", "can't tell"


def iso(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S") if dt else ""


def how_known(value) -> str:
    value = re.sub(r"[^a-z]+", "_", str(value or "").lower()).strip("_")
    return value if value in HOW_KNOWN else "not_stated"


def entity_kind(value) -> str:
    value = str(value or "").strip().lower().replace("organization", "organisation")
    return value if value in ENTITY_KINDS else "person"


def time_relation(value) -> str:
    value = str(value or "").strip().lower()
    return value if value in TIME_RELATIONS else "unknown"


def clean_attributes(raw) -> dict[str, str]:
    """Every attribute, each "can't tell" unless the source says otherwise."""
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for key in ATTRIBUTES:
        value = re.sub(r"\s+", " ", str(raw.get(key) or "")).strip()
        low = value.lower().replace("’", "'")
        if low in ("", "null", "unknown", "n/a", "can't tell", "cannot tell", "cant tell", "not visible", "unclear"):
            value = CANT_TELL
        elif low in ("none", "no", "not present", "absent", "not wearing any"):
            value = NOT_PRESENT
        out[key] = value
    return out


def appearance_text(attributes: dict | None) -> str:
    """The described attributes as one line (`appearance`)."""
    return ", ".join(v for v in (attributes or {}).values() if v not in (NOT_PRESENT, CANT_TELL))


def alleged_roles(raw, names: dict[str, str] | None = None) -> list[dict]:
    """Roles the SOURCE gives people ("he is the thief, she says"), each with
    who says so. An entry that doesn't say by whom is not one."""
    out = []
    for r in raw if isinstance(raw, list) else []:
        if not isinstance(r, dict):
            continue
        person, role, by = (str(r.get(k) or "").strip() for k in ("person", "role", "by"))
        role = role.lower()
        if person and by and role in ROLES:
            names = names or {}
            entry = {"person": names.get(person.lower(), person), "role": role, "by": names.get(by.lower(), by)}
            if entry not in out:
                out.append(entry)
    return out


def add_source(obs: dict, entry: dict | None) -> dict:
    """The manifest's collection facts, on an observation."""
    entry = entry or {}
    from evidence_manifest import clock_note
    if entry.get("evidence_id"):
        obs["evidence_id"] = entry["evidence_id"]
    for key in ("device_id", "derived_from", "camera_view", "recording_type"):
        if entry.get(key):
            obs[key] = entry[key]
    if entry.get("capture_location") and not obs.get("capture_location"):
        obs["capture_location"] = entry["capture_location"]
    if entry:
        obs["clock_status"] = entry.get("clock_status") or "unknown"
        obs["clock_note"] = clock_note(entry)
    return obs


def place(obs: dict, stated: str | None, basis: str = "stated") -> dict:
    """event_location, its basis, and the old `location`."""
    obs["event_location"] = stated or None
    obs["location_basis"] = basis if stated else None
    obs["location"] = stated or "unspecified"
    return obs
