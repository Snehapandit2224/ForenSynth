"""
ForenSynth - the event graph: the code half of the Timeline.

The LLM (timeline_llm_agent.py) decides small questions - do these accounts
describe one event, which of two came first, did one lead to the other.
Everything else is here, and none of it is an LLM's call:

  1  accounts      each observation is one source saying one thing happened,
                   with WHO (from ER), and WHEN as a window, not a point
  2  certain order a window that ends before another starts is before it;
                   stretches of overlapping windows are what is asked about
                   together; accounts in different stretches are never asked
  7  the graph     accounts joined into events (strongest first, weak never
                   joins); order edges added strongest first, one that would
                   make a loop is not added; a cause whose effect is certainly
                   earlier is rejected; independent sources and confidence
 10  output        events, links and the graph in the shape the Critique,
                   Showrunner, report and scene planner already read

What is kept from the rule-based Timeline (timeline_agent.py, unchanged as a
baseline): its reading of times and clocks, claim windows, the rule that the
FIR never corroborates itself and that one record is one source, and its
output fields. What is not kept: the old action tags (APPROACH, TAMPER ...)
and their keyword matching, the same-moment rules and the causal heuristics.
What happened is the neutral event type (event_types.py); the rest is the
LLM's now.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import networkx as nx

import identity_graph as IG

# ── time windows ─────────────────────────────────────────────────────────────
VERIFIED_SLACK = 2            # a clock checked against a correct one
DEVICE_SLACK = 120            # a device or message time, clock not checked
STATED_SLACK = 300            # "at 9:05"
APPROX_SLACK = 900            # "about 9", "around 8:45"
RELATIVE_SLACK = 600          # worked out from another time
# A clock time a person recalls a day or more after the event (an interview, a
# statement, a later message) drifts far more than one written down at the
# time: people misplace times by tens of minutes after a few days. Such a
# window is wide, so the account is placed by what it describes, not by the
# clock. An allegation (the FIR) keeps its stated window: it is what is being
# tested, and widening it would hide a wrong time.
RECALLED_AFTER_SEC = 24 * 3600
RECALLED_APPROX_SLACK = 3600  # "around nine-thirty", said days later
RECALLED_STATED_SLACK = 1800  # "at 9:30", said days later

# "about 9", "around 8:45", "9-ish": from any source, not only the FIR's flag
_APPROX = re.compile(r"(?i)\b(?:about|around|approx\w*|roughly|nearly|almost|circa|abt|appx)\b|~|-?\bish\b")


def is_log(o: dict) -> bool:
    """A record a machine wrote: its times are the device's, not a person's."""
    return o.get("modality") == "log" or o.get("doc_type") == "log"
NARROW_SEC = 1800             # wider than this: placed against events, not grouped in stretches
STRETCH_MAX = 10              # accounts per same-event question
STRETCH_OVERLAP = 3           # accounts shared by two parts of a crowded stretch

CAUSE_GAP_SEC = 3 * 3600      # a cause is only asked about events this close
TEMPORAL = "TEMPORAL"
CAUSAL = "CAUSAL"
ORDERS = ("before", "after", "same_time", "unknown")
CAUSES = ("causes", "enables", "motive", "none")


def epoch(text) -> float | None:
    """A naive time is the case's own clock, read as UTC - as everywhere else
    in the pipeline (shared.parse_timestamp)."""
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


def iso(t: float | None) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") if t is not None else ""


@dataclass
class Account:
    obs_id: str
    file: str
    modality: str
    record: str                     # what makes it one independent source
    people: list                    # person keys: actor first, then who acted with them
    others: list                    # person keys it was done to, or who saw it
    tellers: list                   # person keys who told or reported it (not the actor)
    content: str
    quote: str
    event_type: str
    place: str | None
    how_known: str
    fir: bool
    denial: bool
    start: float | None
    end: float | None
    basis: str
    width: str                      # narrow | wide | none
    position: float = 0.0           # place inside its own file (video seconds, message order)
    note: str = ""                  # what the source could not see, or that it is poor
    log: bool = False               # a line of a log: one row is one event, in the log's order
    plan: bool = False              # a plan or schedule: what was meant to happen, not that it happened
    planned_for: str = ""           # the time it was planned for
    clock: str = ""                 # whose clock its time is on (a camera, a system); "" for a person's words
    clock_checked: bool = True      # that clock was compared with a correct one (or it is not a device clock)
    copy: bool = False              # a quoted or forwarded copy of an earlier message: not a new, independent account


_TO_THE_SECOND = re.compile(r"\b\d{1,2}:\d{2}:\d{2}\b")


def recalled_later(o: dict) -> bool:
    """A person's own time for an earlier event, told a day or more after it. A time to the second ("20:02:14")
    is a record's - a call log, a chat export, a system - copied into the document, not anybody's memory."""
    if o.get("modality") == "video" or is_log(o) or o.get("fir_derived") or o.get("time_relation") == "now":
        return False
    if _TO_THE_SECOND.search(f"{o.get('time_text') or ''} {o.get('evidence') or ''}"):
        return False
    t, told = epoch(o.get("timestamp")), epoch(o.get("said_at") or o.get("written_at"))
    return t is not None and told is not None and told - t >= RECALLED_AFTER_SEC


def clock_unchecked(o: dict) -> bool:
    """Nobody compared this device's clock with a correct one. A clock seen to tick steadily
    (time_source "verified_clock") can still be minutes off: only the manifest knows."""
    return o.get("clock_status") in ("unverified", "unknown")


def _slack(o: dict) -> float:
    basis = o.get("time_basis") or "unknown"
    device = o.get("modality") == "video" or is_log(o)
    if (o.get("time_source") == "verified_clock" and not clock_unchecked(o)) or \
            (o.get("clock_status") == "verified" and basis == "explicit" and device):
        return VERIFIED_SLACK
    if is_log(o) and basis == "explicit":
        return DEVICE_SLACK               # a log line's own time, clock not checked
    later = recalled_later(o)
    if o.get("time_approximate") or _APPROX.search(str(o.get("time_text") or "")):
        return RECALLED_APPROX_SLACK if later else APPROX_SLACK
    if basis == "relative":
        return RELATIVE_SLACK
    if basis == "document_date" or (basis == "explicit" and not o.get("time_text")):
        return DEVICE_SLACK
    return RECALLED_STATED_SLACK if later else STATED_SLACK


def window(o: dict) -> tuple[float | None, float | None, str]:
    """(start, end, width) of when an observation can have happened."""
    if o.get("claim_window"):
        lo, hi = (epoch(x) for x in o["claim_window"][:2])
        if lo is not None and hi is not None:
            return lo, hi, "narrow" if hi - lo <= NARROW_SEC else "wide"
    t = epoch(o.get("timestamp"))
    if t is not None:
        s = _slack(o)
        end = epoch(o.get("event_end")) or t
        return t - s, end + s, "narrow" if (end - t) + 2 * s <= NARROW_SEC else "wide"
    before, after = epoch(o.get("not_after")), epoch(o.get("not_before"))
    if before or after:
        return after, before, "wide"
    return None, None, "none"


def record_of(o: dict, person_of_label) -> str:
    """One independent source. All the FIR is one; a transcript is its
    recording; one camera is one source; the same person telling twice is one."""
    if o.get("fir_derived"):
        return "fir"
    if o.get("modality") == "video":
        return f"camera:{o.get('device_id') or o.get('source') or o.get('evidence_id')}"
    if is_log(o) and o.get("device_id"):
        return f"system:{o['device_id']}"       # two exports of one system are one source
    teller = o.get("told_by") if o.get("how_known") == "was_told" else o.get("reported_by")
    if teller:
        return f"person:{person_of_label(teller, o) or teller}"
    root = o.get("derived_from") or o.get("evidence_id") or o.get("source_doc") or o.get("audio_file") or o.get("source")
    return f"record:{root}"


def person_keys(er_result: dict) -> tuple[dict, dict]:
    """(obs_id -> person key, person key -> details). A key stays the same
    while ER's group stays the same, so a rerun after ER changed only
    re-asks what involves the people who changed."""
    by_obs, people = {}, {}
    for ent in er_result.get("canonical_entities", []):
        key = "P" + hashlib.sha1("|".join(sorted(ent["aliases"])).encode()).hexdigest()[:5]
        people[key] = {"entity_id": ent["entity_id"], "name": ent["primary_alias"], "aliases": ent["aliases"],
                       "possibly_same_as": ent.get("possibly_same_as") or [], "type": ent.get("entity_type", "person"),
                       "role": ent.get("role", "unknown")}
        for o in ent.get("sources", []):
            by_obs[str(o)] = key
    # ER's "possibly the same person", as person keys, both ways
    key_of_mention = {m: k for k, p in people.items() for ent in er_result.get("canonical_entities", [])
                      if ent["entity_id"] == p["entity_id"] for m in ent.get("mention_ids") or []}
    key_of_entity = {p["entity_id"]: k for k, p in people.items()}
    for k, p in people.items():
        p["possibly"] = {key_of_mention.get(x) or key_of_entity.get(x) for x in p["possibly_same_as"]} - {None, k}
    for k, p in people.items():
        for other in p["possibly"]:
            people[other]["possibly"].add(k)
    return by_obs, people


def label_resolver(observations: list[dict], er_result: dict, by_obs: dict, people: dict):
    """(label, observation) -> person key, or None. A label means something only inside its own file."""
    label_in_file = {}
    # every label ER placed, in its file - also people who never act in it
    key_of_entity = {p["entity_id"]: k for k, p in people.items()}
    for ent in er_result.get("canonical_entities", []):
        for file, label in ent.get("labels") or []:
            if ent["entity_id"] in key_of_entity:
                label_in_file[(file, label)] = key_of_entity[ent["entity_id"]]
    for o in observations:
        if o.get("entity") and str(o.get("obs_id")) in by_obs:
            label_in_file[(IG._key(o), o["entity"])] = by_obs[str(o["obs_id"])]

    def person_of_label(label, o):
        return label_in_file.get((IG._key(o), label))
    return person_of_label


def build_accounts(observations: list[dict], er_result: dict) -> tuple[list[Account], dict]:
    by_obs, people = person_keys(er_result)
    person_of_label = label_resolver(observations, er_result, by_obs, people)
    out = []
    for n, o in enumerate(observations):
        oid = str(o.get("obs_id"))
        plan = o.get("time_relation") == "planned"
        # a plan's time is when it was meant to happen, not when anything happened: no window of its own
        lo, hi, width = (None, None, "none") if plan else window(o)
        actor = by_obs.get(oid)
        with_ = [k for k in (person_of_label(c, o) for c in o.get("co_entities") or []) if k and k != actor]
        others = [k for k in (person_of_label(c, o) for c in o.get("mentioned_entities") or []) if k and k != actor]
        tellers = [k for k in (person_of_label(o.get(f), o) for f in ("told_by", "reported_by") if o.get(f)) if k and k != actor]
        device = o.get("modality") == "video" or is_log(o)
        note = "; ".join(x for x in [f"the camera cannot see {o['cannot_see']}" if o.get("cannot_see") else "",
                                      "poor footage" if (o.get("footage_issue") or (o.get("footage_quality") or 1) < 0.5) else "",
                                      # the manifest: nobody compared this clock with a correct one
                                      "clock not checked: may be minutes off" if device and clock_unchecked(o) else "",
                                      # from the field agents' checks of the content against its own quote
                                      "the content may say the opposite of its quote: read the quote"
                                      if o.get("semantic_flags") else "",
                                      "the source hedges this: not stated as fact" if o.get("hedged") else "",
                                      "a quoted copy of an earlier message" if o.get("dependent_copy") else ""]
                         if x)
        out.append(Account(
            obs_id=oid, file=IG._key(o), modality=str(o.get("modality") or "?"), record=record_of(o, person_of_label),
            people=[k for k in [actor, *with_] if k], others=list(dict.fromkeys(x for x in others if x not in with_)),
            tellers=list(dict.fromkeys(tellers)), note=note, copy=bool(o.get("dependent_copy")),
            content=str(o.get("content") or "")[:300], quote=str(o.get("evidence") or "")[:200],
            event_type=str(o.get("event_type") or "OTHER"),
            place=o.get("event_location") or (None if o.get("location") in (None, "", "unspecified") else o.get("location")),
            how_known=str(o.get("how_known") or "not_stated"), fir=bool(o.get("fir_derived")),
            denial=bool({"denial", "alibi"} & set(o.get("tags") or [])), start=lo, end=hi,
            basis=str(o.get("time_basis") or "unknown"), width=width,
            clock=(str(o.get("device_id") or o.get("camera_label") or IG._key(o)) if device else ""),
            clock_checked=not (device and clock_unchecked(o)),
            position=float(o.get("clip_start_sec") or 0) if o.get("modality") == "video" else float(n),
            plan=plan, planned_for=str(o.get("timestamp") or "") if plan else "", log=is_log(o)))
    return out, people


def accounts_hash(accounts: list[Account]) -> str:
    keys = sorted(f"{a.obs_id}|{','.join(a.people)}|{a.start}|{a.content}" for a in accounts)
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]


# ── certain facts ────────────────────────────────────────────────────────────

def drift(a, b) -> float:
    """How far two accounts' clocks may differ: none within one clock (one camera is exact against itself), up to
    IG.CLOCK_DRIFT_SEC between two different device clocks when either was never checked."""
    if not (getattr(a, "clock", "") and getattr(b, "clock", "")) or a.clock == b.clock:
        return 0.0
    return 0.0 if (a.clock_checked and b.clock_checked) else float(IG.CLOCK_DRIFT_SEC)


def overlap(a, b) -> bool:
    d = drift(a, b)
    return a.start is not None and b.start is not None and a.start - d <= b.end and b.start - d <= a.end


def separate(a: Account, b: Account) -> str | None:
    """Why two accounts cannot be one event, or None."""
    if a.plan != b.plan:
        return "a plan is not the act it plans: it says what was meant to happen, not that it happened"
    if a.denial != b.denial:
        return "an account that says something did not happen is about that event, not the event"
    if a.start is not None and b.start is not None and not overlap(a, b):
        return "their times cannot overlap"
    if a.file == b.file and (a.modality == "video" or (a.log and b.log)) and a.obs_id != b.obs_id:
        return "two events of one recording or log: its reader told them apart"
    return None


def stretches(accounts: list[Account]) -> list[list[Account]]:
    """Runs of overlapping narrow windows - what can be one event is only in
    one of them. A crowded run is cut into overlapping parts."""
    narrow = sorted((a for a in accounts if a.width == "narrow"), key=lambda a: (a.start, a.obs_id))
    runs, end = [], None
    for a in narrow:
        if runs and a.start <= end:
            runs[-1].append(a)
            end = max(end, a.end)
        else:
            runs.append([a])
            end = a.end
    out = []
    for run in runs:
        if len(run) <= STRETCH_MAX:
            out.append(run)
            continue
        step = STRETCH_MAX - STRETCH_OVERLAP
        for i in range(0, len(run) - STRETCH_OVERLAP, step):
            out.append(run[i:i + STRETCH_MAX])
    return [r for r in out if len(r) > 1]


# ── events ───────────────────────────────────────────────────────────────────

def build_events(accounts: list[Account], edges: dict) -> dict:
    """Accounts joined by "same" edges, strongest first. Weak never joins; a
    join that would put two accounts that cannot be one event together is a
    contradiction."""
    by_id = {a.obs_id: a for a in accounts}
    groups = IG._Groups(list(by_id))
    joined, possible, contradictions = [], [], []
    same = sorted((e for e in edges.values() if e["kind"] == "same_event" and e["relation"] == "same"),
                  key=lambda e: (-IG.weight(e), e["pair"]))
    for e in same:
        if e["a"] not in by_id or e["b"] not in by_id:
            continue
        if IG.weight(e) < IG.MERGE_WEIGHT or e["strength"] == "weak":
            possible.append(e["pair"])
            continue
        ra, rb = groups.find(e["a"]), groups.find(e["b"])
        if ra == rb:
            joined.append(e["pair"])
            continue
        members = groups.members()
        clash = next(((x, y, why) for x in members[ra] for y in members[rb]
                      if (why := separate(by_id[x], by_id[y]))), None)
        if clash:
            contradictions.append({"edge": e["pair"], "because": IG.pair_key(clash[0], clash[1]), "reason": clash[2]})
            continue
        groups.parent[ra] = rb
        joined.append(e["pair"])
    events = sorted(groups.members().values(), key=lambda g: _event_sort([by_id[x] for x in g]))
    return {"events": [sorted(g, key=lambda x: (by_id[x].start or 0, x)) for g in events], "joined": joined,
            "possible": possible, "contradictions": contradictions}


def _event_sort(members: list[Account]):
    starts = [m.start for m in members if m.start is not None and m.width != "none"]
    return (not starts, min(starts) if starts else 0, members[0].position, members[0].obs_id)


def event_window(members: list[Account]) -> tuple[float | None, float | None, bool]:
    """The time all its accounts allow (their overlap), and whether they
    disagree (no overlap: then the span of the narrow ones)."""
    timed = [m for m in members if m.start is not None]
    if not timed:
        return None, None, False
    narrow = [m for m in timed if m.width == "narrow"] or timed
    lo, hi = max(m.start for m in narrow), min(m.end for m in narrow)
    if lo <= hi:
        return lo, hi, False
    return min(m.start for m in narrow), max(m.end for m in narrow), True


# ── order and causes ─────────────────────────────────────────────────────────

def certain_order(events: list[dict]) -> list[tuple[str, str]]:
    """Event A before B: A's window ends before B's starts, or both come from
    one recording or log, in that order."""
    out = []
    for a in events:
        for b in events:
            if a is b or a["start"] is None or b["start"] is None:
                continue
            if a["end"] < b["start"]:
                out.append((a["id"], b["id"]))
            elif (a["files"] & b["files"] and a["modality_one"] in ("video", "log") and a["modality_one"] == b["modality_one"]
                  and a["position"] < b["position"] and not (a["end"] < b["start"] or b["end"] < a["start"])
                  and len(a["files"]) == len(b["files"]) == 1):
                out.append((a["id"], b["id"]))
    return out


def build_order(events: list[dict], order_edges: dict) -> dict:
    """The order of events: certain edges first, then the LLM's, strongest
    first. One that would make a loop is not added: the loop is recorded."""
    g = nx.DiGraph()
    g.add_nodes_from(e["id"] for e in events)
    loops, used = [], []
    for a, b in certain_order(events):
        g.add_edge(a, b, source="code", strength="strong", weight=1.0)
    llm = sorted((e for e in order_edges.values() if e["relation"] in ("before", "after")),
                 key=lambda e: (-IG.weight(e), e["pair"]))
    for e in llm:
        if e["ea"] not in g or e["eb"] not in g or e["ea"] == e["eb"]:
            continue
        a, b = (e["ea"], e["eb"]) if e["relation"] == "before" else (e["eb"], e["ea"])
        if g.has_edge(a, b):
            continue
        if IG.weight(e) < IG.MERGE_WEIGHT or e["strength"] == "weak":
            continue                     # weak order is shown as uncertain, not used
        if nx.has_path(g, b, a):
            loops.append({"edge": e["pair"], "would_put": f"{a} before {b}", "but": f"{b} is already before {a}"})
            continue
        g.add_edge(a, b, source="llm", strength=e["strength"], weight=IG.weight(e), pair=e["pair"])
        used.append(e["pair"])
    return {"graph": g, "loops": loops, "used": used}


def check_cause(order: nx.DiGraph, cause: str, effect: str) -> str | None:
    """Why a cause cannot be, or None."""
    if cause == effect:
        return "an event cannot cause itself"
    if order.has_node(effect) and order.has_node(cause) and nx.has_path(order, effect, cause):
        return "the effect is before the cause"
    return None


# ── sources and confidence ───────────────────────────────────────────────────

def sources(members: list[Account]) -> list[str]:
    """Independent sources behind an event. The FIR is never one of them, and a quoted copy of an earlier message
    adds none beside the others (alone it stands for the one message it copies)."""
    own = {m.record for m in members if not m.fir and not getattr(m, "copy", False)}
    if not own:
        own = {f"copy:{m.record}" for m in members if not m.fir}
        own = set(sorted(own)[:1])
    return sorted(own)


def basis(members: list[Account]) -> str:
    """claim: only the FIR says so; reported: everybody was told or tells of
    somebody else; observed: someone saw, recorded or did it."""
    if all(m.fir for m in members):
        return "claim"
    if all(m.fir or m.how_known in ("was_told", "inferred") for m in members):
        return "reported"
    return "observed"


# An event's confidence, by code (the report's guide reads these)
BASIS_CONFIDENCE = {"observed": 0.6, "reported": 0.45, "claim": 0.35}
PER_EXTRA_SOURCE = 0.1          # each independent source after the first ...
MAX_EXTRA_SOURCES = 0.3         # ... up to this much
TIMED_BONUS = 0.05              # a well-known time
CONFLICT_PENALTY = 0.15         # its accounts disagree
DOUBT_PENALTY = 0.1             # who it involves is in doubt
CONFIDENCE_RANGE = (0.05, 0.95)


def confidence(members: list[Account], conflict: bool, open_people: bool) -> float:
    """From the evidence, not from the LLM: what kind, how many independent
    sources, how well its time is known, and what is in doubt."""
    base = BASIS_CONFIDENCE[basis(members)]
    extra = min(MAX_EXTRA_SOURCES, PER_EXTRA_SOURCE * max(0, len(sources(members)) - 1))
    timed = any(m.width == "narrow" and m.basis in ("explicit", "document_date") for m in members)
    x = base + extra + (TIMED_BONUS if timed else 0) - (CONFLICT_PENALTY if conflict else 0) - (DOUBT_PENALTY if open_people else 0)
    return round(max(CONFIDENCE_RANGE[0], min(CONFIDENCE_RANGE[1], x)), 3)


# ── output ───────────────────────────────────────────────────────────────────

def event_record(eid: str, members: list[Account], people: dict, conflict_note: str, open_people: set) -> dict:
    lo, hi, disagree = event_window(members)
    # the main person: from the best account that names someone (seen, timed - not an undated one placed in it),
    # not the FIR's when another source names one
    rank = sorted(members, key=lambda m: (m.fir, m.how_known != "saw", m.width != "narrow", m.start is None))
    lead = next((m for m in rank if m.people), members[0])
    persons = list(dict.fromkeys(p for m in [lead, *members] for p in m.people))
    who = (people.get(lead.people[0]) if lead.people else None) or {}
    best = sorted(members, key=lambda m: (m.fir, m.how_known != "saw", m.width != "narrow"))[0]
    timed = lo is not None
    exact = timed and (hi - lo) <= 2 * STATED_SLACK
    mid = (lo + hi) / 2 if exact else None          # the middle of what the accounts allow
    conflict = bool(conflict_note) or disagree
    in_doubt = bool(set(persons) & open_people)
    return {
        "event_id": eid,
        "obs_ids": [m.obs_id for m in members],
        "timestamp": iso(mid) if exact else "",
        "ts_epoch": round(mid, 3) if exact else 0.0,
        "window": [iso(lo), iso(hi)] if timed else None,
        "claim_window": [iso(lo), iso(hi)] if timed and not exact else None,
        "location": best.place or next((m.place for m in members if m.place), "") or "",
        "location_key": (best.place or "").split(",")[0].strip().lower(),
        "entity_id": who.get("entity_id", "UNRESOLVED"),
        "primary_alias": who.get("name", lead.people[0] if lead.people else "unknown"),
        "aliases": sorted({a for p in persons for a in people.get(p, {}).get("aliases", [])}),
        "people": [people.get(p, {}).get("entity_id", p) for p in persons],
        "modality": members[0].modality if len({m.modality for m in members}) == 1 else "multimodal",
        "content": best.content,
        "event_type": best.event_type,
        "event_types": sorted({m.event_type for m in members}),
        "confidence": confidence(members, conflict, in_doubt),
        "role": who.get("role", "unknown"),
        # the report and the scene planner show this field: the event types, not the old tags
        "action_tags": sorted({m.event_type for m in members if m.event_type != "OTHER"}),
        "conflict_flag": conflict,
        "conflict_note": conflict_note or ("its accounts give times that do not overlap" if disagree else ""),
        "reasoning": [],
        "same_moment_as": [],
        "evidence_quotes": [m.quote for m in members if m.quote][:5],
        "basis": basis(members),
        "corroboration": max(0, len(sources(members)) - 1),
        "corroborated_by": sources(members),
        "independent_sources": len(sources(members)),
        "denial": all(m.denial for m in members),
        "fir_only": all(m.fir for m in members),
    }


def save_state(accounts, edges, built, order, causes) -> dict:
    return {"accounts": [asdict(a) for a in accounts], "edges": list(edges.values()), "events": built["events"],
            "loops": order["loops"], "contradictions": built["contradictions"], "causes": list(causes.values())}


def short(a: Account, people: dict) -> str:
    """One account for a prompt."""
    if a.plan and a.planned_for:
        when = f"planned for {a.planned_for[11:16]} on {a.planned_for[:10]}"
    else:
        when = "no time" if a.start is None else (f"{iso(a.start)[11:16]}-{iso(a.end)[11:16]} on {iso(a.start)[:10]}"
                                                  if a.width == "narrow" else f"sometime {iso(a.start)[:16]} - {iso(a.end)[:16]}")
    who = ", ".join(people.get(p, {}).get("name", p) for p in a.people) or "nobody named"
    tail = f"; at {a.place}" if a.place else ""
    there = ", ".join(people.get(p, {}).get("name", p) for p in a.others)
    tail += f"; also there or acted on: {there}" if there else ""
    note = " (the FIR: an allegation)" if a.fir else " (told by somebody else)" if a.how_known == "was_told" else ""
    note += " (a plan: says what was meant to happen, not that it happened)" if a.plan else ""
    note += " (says it did NOT happen)" if a.denial else ""
    note += f" ({a.note})" if a.note else ""
    return f"{a.obs_id} [{a.modality}, {a.file}] {when}{tail} | {who} | {a.event_type}: {a.content}{note}"


def is_word(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text or ""))
