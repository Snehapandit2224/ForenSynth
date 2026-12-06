"""
ForenSynth - event types shared by every agent that labels what happened.

One neutral, domain-independent list. It names acts, never crimes, motives or
roles: TAKE, not STEAL. The Case Brief agent may add a few exact types for a
case (<case_id>_schema.json); each of those says which general type it is a
kind of, so nothing downstream has to know it by name.

A label is only a label: the source's own words always stay beside it.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger("forensynth.event_types")

GENERAL_EVENT_TYPES: dict[str, str] = {
    "ARRIVE": "comes up to or reaches a place",
    "ENTER": "goes into a place",
    "LEAVE": "goes out of or away from a place",
    "MOVE": "goes from one place to another",
    "WAIT": "stays somewhere without doing anything else",
    "WATCH": "keeps looking at a place or person for a while",
    "MEET": "comes together with somebody else",
    "TAKE": "picks something up or takes it from a place or person",
    "GIVE": "hands something to somebody",
    "USE": "operates a machine, device, tool or vehicle",
    "DAMAGE": "breaks, forces open or physically alters an object",
    "ATTACK": "hits, pushes, holds or threatens a person",
    "COMMUNICATE": "speaks, calls or writes to somebody",
    "ACCESS": "opens or logs in to a system, account, file or restricted area",
    "COPY": "copies, downloads, prints, scans or photographs information",
    "SEND": "sends a file, document or information to somebody",
    "RECEIVE": "gets a file, document, information or thing from somebody",
    "CHANGE": "edits or alters a record, document, setting or data",
    "DELETE": "removes or destroys a record, document or data",
    "CONCEAL": "hides something, or hides who or what is involved",
    "PAY": "gives or transfers money",
    "AGREE": "agrees, promises, signs or plans something with somebody",
    "SEE": "sees or hears something happen",
    "FIND": "discovers the result of something that happened earlier",
    "REPORT": "tells the police or another authority",
    "OTHER": "anything important that fits none of these",
}

ENTITY_KINDS = ("person", "organisation", "account", "device")


def load_schema(path) -> dict | None:
    """<case_id>_schema.json, or None (the general types are then used)."""
    if not path:
        return None
    try:
        schema = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("Case schema %s could not be read (%s) - using the general event types.", path, exc)
        return None
    if not isinstance(schema, dict) or schema.get("kind") != "case_schema":
        # never a claims file: that would tell the extractor the FIR's story
        log.warning("%s is not a case schema - using the general event types.", path)
        return None
    return schema


def event_types(schema: dict | None = None) -> dict[str, str]:
    """name -> definition, OTHER last."""
    types = {t["name"]: t["definition"] for t in (schema or {}).get("event_types") or [] if t.get("name")}
    types = types or dict(GENERAL_EVENT_TYPES)
    types.pop("OTHER", None)
    return {**types, "OTHER": GENERAL_EVENT_TYPES["OTHER"]}


def event_types_text(schema: dict | None = None) -> str:
    """The list for a prompt. A type the Case Brief added for this case is marked optional: it is a more exact kind
    of a general type, used only when the source clearly shows that exact act."""
    parent = {t["name"]: t.get("kind_of") for t in (schema or {}).get("event_types") or []
              if t.get("name") and t.get("origin") == "case"}
    return "\n".join(f"- {name}" + (f" (optional, a more exact kind of {parent[name]})" if name in parent else "")
                     + f": {text}" for name, text in event_types(schema).items())


def schema_prompt(schema: dict | None = None) -> str:
    """The event-type rule of an extractor's prompt."""
    return ("\n\nEVENT TYPES\nGive every observation an \"event_type\", one of the names below. It is only a label: choose it "
            "from what the source itself says or shows, keep the source's own words in the other fields, and use OTHER "
            "when none clearly fits. A label marked optional is never needed: use it only when the source clearly shows "
            f"that exact act, else its general type.\n{event_types_text(schema)}")


def event_type_of(raw: dict, schema: dict | None = None) -> str:
    """The answer's event_type if it is on the list, else OTHER."""
    name = re.sub(r"[^A-Z]+", "_", str(raw.get("event_type") or "").upper()).strip("_")
    return name if name in event_types(schema) else "OTHER"

