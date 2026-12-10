"""
The video agent: clips -> observations (obs_format.py).

The vision model watches a clip and describes it (prompt.py, loop.py). Code does the rest:
  when   the clock at the clip's first frame - burned in and verified, else the manifest's start
         time - corrected by the manifest's clock offset, PLUS the event's own place in the clip
  where  what the camera covers, from the manifest
  who    a label of this clip only (unknown_person_A@E3). Whether it is somebody from another clip
         is ER's to work out, from the attributes and the reference still.
No role is given to anybody.
"""
import hashlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from event_types import event_type_of
from evidence_manifest import real_time
from obs_format import CANT_TELL, add_source, appearance_text, clean_attributes, iso, place

from . import config as C
from .backends import BACKENDS, QuotaUsedUp
from .loop import MAX_API_CALLS, run_loop
from .prompt import SYSTEM, build_user_prompt
from .quality import measure
from .tools import ClipTools, crop_frac, ffmpeg_frame

CLOCK_CONFLICT_SEC = 60      # overlay and manifest further apart than this: both are reported


# ---------------------------------------------------------------- helpers
def parse_ts(text):
    if not text:
        return None
    text = str(text).strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt)
        except ValueError:
            continue
    return None


def mmss(text):
    m = re.match(r"^\s*(\d+):(\d{1,2})(?:\.\d+)?\s*$", str(text or ""))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else 0


def num(x, default=0.5):
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return default


def ids_in(value):
    return list(dict.fromkeys(str(v).strip().upper() for v in (value if isinstance(value, list) else [value]) if v))


def clip_entry(clip):
    """What is known about a clip that is in no manifest: nothing but its name."""
    return {"evidence_id": re.sub(r"[^A-Za-z0-9_-]+", "_", Path(clip).stem)[:32], "modality": "video", "path": str(clip),
            "source": "cctv", "device_id": None, "capture_location": None, "start_time": None, "starts": None,
            "clock_status": "unknown", "clock_offset_sec": None, "derived_from": None, "camera_view": None}


def clip_start(verified_clock, raw, entry, flags):
    """(real time at the first frame, time_source, time_basis). The burned-in clock if it was seen to
    tick; else the manifest's start time; else the model's own reading of an unverified clock."""
    stated = entry.get("starts")
    if verified_clock is not None:
        start = real_time(verified_clock, entry)
        if stated is not None and abs((start - stated).total_seconds()) > CLOCK_CONFLICT_SEC:
            flags.append("clock_conflict")       # both are on the observation: for the Timeline to weigh
        return start, "verified_clock", "explicit"
    if stated is not None:
        return stated, "manifest", "explicit" if entry.get("clock_status") == "verified" else "relative"
    shown = parse_ts((raw or {}).get("overlay_timestamp_first"))
    if shown is not None and raw.get("clock_verified") is not False:
        flags.append("clock_not_verified")
        return real_time(shown, entry), "overlay(unverified)", "relative"
    flags.append("timestamp_unreadable")
    return None, "none", "unknown"


def face_unseen(person, raw):
    """The model says it never saw this person's face, or that faces are not visible in the clip."""
    seen = person.get("face_seen")
    return seen is False or str(seen).strip().lower() == "false" or raw.get("footage_issue") == "face_not_visible"


def confidence(certainty, visibility, quality, issue, identifiable):
    """How clearly it was seen. How well its TIME is known is separate (time_basis, clock_status)."""
    w, p = C.CONF_WEIGHTS, C.CONF_PENALTY
    x = w["certainty"] * certainty + w["visibility"] * visibility + w["quality"] * quality
    x -= p["footage_issue"] if issue else 0
    x -= 0 if identifiable else p["unidentifiable"]
    return round(max(C.CONF_RANGE[0], min(C.CONF_RANGE[1], x)), 3)


def build_observations(raw, entry, quality, verified_clock, schema=None, unresolved=False, stills=None):
    """The model's final answer -> observations, and review flags. No model, no files."""
    flags = ["unresolved_checks"] if unresolved else []
    eid = entry["evidence_id"]
    label = lambda pid: f"unknown_person_{pid}@{eid}"
    people = {}
    for p in raw.get("people") or []:
        if isinstance(p, dict) and p.get("id"):
            attributes = clean_attributes(p.get("attributes"))
            if face_unseen(p, raw):             # a face never seen says nothing about covering it
                attributes["face_covering"] = CANT_TELL
            people[str(p["id"]).strip().upper()] = {**p, "attributes": attributes}
    issue = raw.get("footage_issue") if raw.get("footage_issue") in C.FOOTAGE_ISSUES else None
    if not quality.get("usable", True) and not issue:
        issue = "low_quality"
    start, time_source, basis = clip_start(verified_clock, raw, entry, flags)
    camera = raw.get("overlay_camera_label") or None
    observations = []
    events = [e for e in raw.get("events") or [] if isinstance(e, dict) and str(e.get("what") or "").strip()]
    for n, ev in enumerate(events, 1):
        actors = [a for a in ids_in(ev.get("actors")) if a in people]
        directed = [o for o in ids_in(ev.get("directed_at")) if o in people and o not in actors]
        present = [o for o in ids_in(ev.get("present")) if o in people and o not in actors and o not in directed]
        others = list(dict.fromkeys(directed + present
                                    + [o for o in ids_in(ev.get("others")) if o in people and o not in actors]))
        lead = people.get(actors[0]) if actors else None
        identifiable = bool(lead and lead.get("identifiable", True) is not False)
        kind = event_type_of(ev, schema)
        s, e = mmss(ev.get("start")), max(mmss(ev.get("end")), mmss(ev.get("start")))
        what = " ".join(str(ev["what"]).split())
        # ids of this clip -> its labels, so that the sentence still means something outside it
        content = re.sub(r"\b([A-Z])\b", lambda m: label(m.group(1)) if m.group(1) in people and not
                         _is_word(what, m) else m.group(0), what)
        obs = {
            "obs_id": f"{eid}_V{n}",
            "entity": label(actors[0]) if actors else f"unknown_person_event{n}@{eid}",
            "entity_type": "person",
            "role": "unknown",
            "alleged_roles": [],
            "modality": "video",
            # one camera is one source: two clips of it are not two witnesses
            "source": entry.get("device_id") or camera or eid,
            "content": content,
            "evidence": f"{Path(entry['path']).name} {ev.get('start') or '00:00'}-{ev.get('end') or ev.get('start') or '00:00'}",
            "how_known": "saw",
            "reported_by": None,
            "mentioned_entities": [label(o) for o in others],
            # whom the act is aimed at, and who is only there: "others" above is both, as before
            "directed_at": [label(o) for o in directed],
            "present": [label(o) for o in present],
            **({"co_entities": [label(a) for a in actors[1:]]} if len(actors) > 1 else {}),
            "event_type": kind,
            "identifiable": identifiable,
            "attributes": lead["attributes"] if lead and identifiable else clean_attributes(None),
            "appearance": appearance_text(lead["attributes"]) if lead and identifiable else "",
            "face_seen": bool(lead) and not face_unseen(lead, raw),   # a match on clothes alone, if not
            "timestamp": iso(start + timedelta(seconds=s)) if start else "",
            "event_end": iso(start + timedelta(seconds=e)) if start else "",
            "clip_start_sec": s,
            "clip_end_sec": e,
            "recorded_at": iso(start),
            "time_basis": basis,
            "time_source": time_source,
            "time_relation": "now",
            "time_offset": 0,                       # set on the merge
            "confidence": confidence(num(ev.get("certainty")), num(ev.get("visibility")),
                                     min(quality.get("score", 0.5), num(raw.get("image_quality"), quality.get("score", 0.5))),
                                     issue, identifiable),
            "extraction": "llm",
        }
        # the clock ticks with the video (verified) is not the same as it showing real time: only a clock checked
        # against real time (manifest "verified", or a known offset) is synced; the Timeline allows drift otherwise
        obs["clock_synced"] = entry.get("clock_status") == "verified" or entry.get("clock_offset_sec") is not None
        changes = [c for a in actors for c in (people[a].get("appearance_changes") or [])
                   if isinstance(c, dict) and str(c.get("change") or "").strip()]
        if changes:
            obs["appearance_changes"] = [{"at": str(c.get("at") or ""), "change": str(c["change"])[:160]} for c in changes[:6]]
        if verified_clock is not None:
            obs["overlay_time"] = iso(verified_clock)
        if entry.get("starts") is not None:
            obs["manifest_time"] = iso(entry["starts"])
        if camera:
            obs["camera_label"] = camera
        # how the others in it look: one who never acts (the one something is
        # done to) is still somebody ER has to match
        seen = {label(p): {"identifiable": people[p].get("identifiable", True) is not False,
                           "face_seen": not face_unseen(people[p], raw),
                           "attributes": people[p]["attributes"], "appearance": appearance_text(people[p]["attributes"])}
                for p in actors[1:] + others}
        if seen:
            obs["others_seen"] = seen
        if ev.get("cannot_see"):
            obs["cannot_see"] = str(ev["cannot_see"])[:300]
        if issue:
            obs["footage_issue"] = issue
        obs["footage_quality"] = quality.get("score", 0.5)
        if flags:
            obs["video_flags"] = list(flags)
        same = [str(people[a].get("may_be_same_as") or "").strip().upper() for a in actors]
        same = [label(x) for x in same if x in people]
        if same:
            obs["may_be_same_as"] = same
        if stills and actors and stills.get(actors[0]):
            obs["reference_still"] = stills[actors[0]]
        observations.append(add_source(place(obs, entry.get("capture_location"), "camera_coverage"), entry))
    background = [b for b in raw.get("background") or [] if isinstance(b, dict) and str(b.get("looks") or "").strip()]
    if background and observations:
        # people who only passed: kept on the clip's first observation, bounded, never made into acts
        observations[0]["background_people"] = [{"looks": str(b["looks"])[:120], "seen": str(b.get("seen") or "")}
                                                for b in background[:MAX_BACKGROUND]]
        if len(background) > MAX_BACKGROUND:
            flags.append("background_truncated")
    return observations, flags


MAX_BACKGROUND = 6


_ARTICLE_BEFORE = re.compile(r"\s+(?:(?:young|old|older|tall|short|thin|large|small|dark|white|black|red|blue|grey|second|third)\s+){0,2}(?:man|woman|person|people|boy|girl|child|figure|individual|group|car|van"
                             r"|vehicle|motorcycle|scooter|bike|bicycle|truck|dog|door|bag|light|hand|box)\b", re.I)


def _is_word(sentence, match):
    """Is this capital the English word ("A man walks in"), not a person's id ("A walks in")?"""
    return match.group(0) == "I" or (match.group(0) == "A" and match.start() == 0
                                     and bool(_ARTICLE_BEFORE.match(sentence, match.end())))


# ---------------------------------------------------------------- agent
class VideoAgent:
    def __init__(self, out_dir, backend="gemini", model=C.DEFAULT_MODEL, fps=C.DEFAULT_FPS, schema=None, use_cache=True,
                 max_calls=MAX_API_CALLS):
        self.out_dir = Path(out_dir)
        self.backend = BACKENDS[backend](model=model, fps=fps)
        self.fps, self.max_calls = fps, min(max_calls, MAX_API_CALLS)
        self.model_id = f"{backend}:{model}@{fps}fps:agent-v4"
        self.schema = schema
        self.use_cache = use_cache
        self.cache_dir = self.out_dir / "cache"

    # ---- agent loop with on-disk cache (same clip + prompt + model -> same answer, no API calls)
    def _analyze(self, clip, duration, camera_view):
        tools = ClipTools(clip, duration, self.schema)
        try:
            # the clock is checked by OCR first (local, no API call); the model is told the outcome
            clip_hash = hashlib.sha256(Path(clip).read_bytes())
            clock = self._ocr_clock(tools, clip_hash.hexdigest()[:24])
            user = build_user_prompt(self.schema, clock, self.max_calls, camera_view)
            h = clip_hash.copy()
            h.update((self.model_id + SYSTEM + user + str(self.max_calls)).encode())
            cache = self.cache_dir / f"{h.hexdigest()[:24]}.json"
            if self.use_cache and cache.exists():
                data = json.loads(cache.read_text(encoding="utf-8"))
                data["cached"] = True
                return data
            final, trace, issues, api_calls = run_loop(self.backend, clip, self.fps, SYSTEM, user, tools,
                                                       max_calls=self.max_calls)
        finally:
            tools.close()
        data = {"final": final, "trace": trace, "unresolved_issues": issues,
                "verified_clock": tools.verified_clock.isoformat() if tools.verified_clock else None,
                "ocr_clock": clock, "tool_calls": len(tools.calls), "api_calls": api_calls}
        # an answer the model never gave is a passing failure, often API load: never cached
        if not trace[-1].get("forced"):
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        data["cached"] = False
        return data

    def _ocr_clock(self, tools, clip_hash):
        """tools.ocr_clock(), cached per clip (OCR takes ~15 s a clip); sets the tools' clock state."""
        path = self.cache_dir / f"ocr_{clip_hash}.json"
        clock = json.loads(path.read_text(encoding="utf-8")) if self.use_cache and path.exists() else None
        if clock is None:
            clock = tools.ocr_clock()
            if tools.ocr:                         # without OCR installed there is nothing worth keeping
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(clock, indent=2), encoding="utf-8")
        elif clock["status"] == "consistent":
            tools.verified_clock = parse_ts(clock["clock_at_first_frame"])
        tools.ocr_status = clock["status"]
        return clock

    def _save_stills(self, clip, raw, evidence_id):
        """A reference picture of each identifiable person, for ER and for people reading the case."""
        stills = {}
        folder = self.out_dir / "people"
        for p in raw.get("people") or []:
            if not isinstance(p, dict) or not p.get("id") or p.get("identifiable") is False:
                continue
            pid = re.sub(r"[^A-Za-z0-9]", "", str(p["id"])).upper()
            try:
                folder.mkdir(parents=True, exist_ok=True)
                tmp = folder / f"_{evidence_id}_{pid}.png"
                img = ffmpeg_frame(clip, float(p.get("ref_time") or 0), tmp)
                tmp.unlink()
                bbox = p.get("bbox")
                if isinstance(bbox, list) and len(bbox) == 4:
                    x, y, w, h = [float(v) for v in bbox]
                    img = crop_frac(img, [x - w * 0.15, y - h * 0.1, w * 1.3, h * 1.2])
                img.thumbnail((640, 640))
                out = folder / f"{evidence_id}_{pid}.jpg"
                img.save(out, "JPEG", quality=88)
                stills[pid] = str(out)
            except Exception as exc:   # a missing still never blocks extraction
                print(f"   ! no still of {pid}: {exc}", flush=True)
        return stills

    def process_clip(self, entry):
        """One manifest entry -> (observations, log)."""
        clip = Path(entry["path"])
        quality = measure(clip)
        run = self._analyze(clip, quality["duration"], entry.get("camera_view") or entry.get("capture_location"))
        raw = run["final"] or {}
        log = {"evidence_id": entry["evidence_id"], "clip": clip.name, "model": self.model_id, "cached": run["cached"],
               "quality": quality, "verified_clock_at_first_frame": run["verified_clock"], "ocr_clock": run.get("ocr_clock"),
               "tool_calls": run["tool_calls"], "api_calls": run.get("api_calls"),
               "unresolved_checks": run["unresolved_issues"], "agent_trace": run["trace"], "final_answer": raw}
        if not raw:   # the model gave no answer at all: report the failure, invent nothing
            return [], {**log, "failed": True, "obs_ids": [], "flags": []}
        stills = self._save_stills(clip, raw, entry["evidence_id"])
        observations, flags = build_observations(raw, entry, quality, parse_ts(run["verified_clock"]), self.schema,
                                                 bool(run["unresolved_issues"]), stills)
        return observations, {**log, "obs_ids": [o["obs_id"] for o in observations], "flags": flags}

    def _failed_log(self, entry, error):
        return {"evidence_id": entry["evidence_id"], "clip": Path(entry["path"]).name, "model": self.model_id,
                "failed": True, "error": error, "obs_ids": [], "flags": []}

    def process(self, entries, on_clip=None):
        """on_clip(observations, log) is called after each clip."""
        all_obs, logs = [], []
        quota_gone = None
        for entry in entries:
            print(f"[video] {entry['evidence_id']}: {Path(entry['path']).name}", flush=True)
            if quota_gone:
                obs, log = [], self._failed_log(entry, quota_gone)
            else:
                try:
                    obs, log = self.process_clip(entry)
                except QuotaUsedUp as exc:             # every later clip would fail the same way
                    quota_gone = str(exc)
                    obs, log = [], self._failed_log(entry, quota_gone)
                except Exception as exc:               # one clip's error (e.g. the model kept timing out) never
                    obs, log = [], self._failed_log(entry, f"{type(exc).__name__}: {str(exc)[:200]}")   # loses the others
            if log.get("error"):
                print(f"   ! {log['error']}", flush=True)
            if log.get("failed"):
                print("   ! no answer from the model: its earlier result (if any) is kept; run this clip again later", flush=True)
            for o in obs:
                print(f"   {o['timestamp'] or '(no time)':<20} {o['event_type']:<12} conf {o['confidence']}  {o['content']}", flush=True)
            all_obs += obs
            logs.append(log)
            if on_clip:
                on_clip(obs, log)
        return all_obs, logs
