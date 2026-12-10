"""Evidence citations and grounding, checked per modality against the case's own evidence files.

A citation is one observation an event rests on. Three separate questions:
  exists     the observation is stored, names an evidence item listed in the manifest, and carries a locator
             (a quote, a transcript segment, a clip interval or a log row)
  correct    the locator is right for that item (deterministic, by modality):
               text / FIR   the quote is in the document (normalised; fuzzy >= quote_fuzzy) and the person it is
                            attributed to is named there
               log (.csv)   the quote is one of the log's records, and that record carries the observation's time
                            and device / actor
               audio        the segment lies inside the recording, has a speaker label, and its time agrees with
                            the recording's start time + offset (+-2 s)
               video        the interval lies inside the clip (ffprobe) and the citation names that clip
  supports   the cited evidence really supports the conclusion: a human decision (reviews, kind=support) or the
             optional judge. Never assumed from a valid citation; unreviewed stays N/A.

    existence rate   = existing / citations          correctness rate = correct / checkable citations
    citation P / R   = |cited ∩ gold| / |cited|,  |cited ∩ gold| / |gold|  (evidence items, matched events)
    grounding (deterministic) = events whose every citation exists and is correct / events with citations
    grounding (semantic)      = reviewed-supporting / reviewed                            (N/A if none reviewed)
    unsupported conclusion rate = conclusions with no existing+correct citation / conclusions
        (conclusions: predicted events, definite claim verdicts, definite role assignments; a verdict or a role
         is supported when its reasons cite stored observations)
Allegations treated as established: events the ground truth marks alleged/reported that the system presents as
observed.
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Optional

from rapidfuzz import fuzz

from .common import NA, norm, parse_time, prf, ratio, tz_of
from .reviews import Reviews, fingerprint

OBS_ID = re.compile(r"\bO\d+\b")


class Evidence:
    def __init__(self, manifest_path: Optional[str]):
        self.items, self.base = {}, None
        if manifest_path and Path(manifest_path).is_file():
            man = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
            self.base = Path(manifest_path).parent
            self.items = {e["evidence_id"]: e for e in man.get("evidence", []) if e.get("evidence_id")}

    def path(self, ev_id) -> Optional[Path]:
        e = self.items.get(ev_id)
        return (self.base / e["path"]) if e and self.base and e.get("path") else None

    @lru_cache(maxsize=64)
    def text(self, ev_id) -> Optional[str]:
        p = self.path(ev_id)
        return p.read_text(encoding="utf-8-sig", errors="replace") if p and p.is_file() else None


@lru_cache(maxsize=64)
def _media_duration(path: str) -> Optional[float]:
    try:
        if path.lower().endswith((".wav", ".flac", ".ogg")):
            import soundfile
            return float(soundfile.info(path).duration)
        exe = shutil.which("ffprobe")
        if not exe:
            return None
        out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                             capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return None


def check_citation(obs: dict, ev: Evidence, case_tz) -> dict:
    """{exists, correct (True/False/None = not checkable), modality, why}"""
    ev_id = obs.get("evidence_id")
    item = ev.items.get(ev_id) if ev.items else None
    modality = (item or {}).get("modality") or obs.get("modality")
    quote = str(obs.get("evidence") or "").strip()
    path = ev.path(ev_id)
    is_log = str(path or "").lower().endswith((".csv", ".tsv")) or obs.get("doc_type") == "log"
    locator = (quote if modality in ("text", "fir") else
               obs.get("audio_file") or obs.get("time_offset") if modality == "audio" else
               obs.get("clip_start_sec") if modality == "video" else quote)
    exists = bool(ev_id) and (not ev.items or item is not None) and locator not in (None, "")
    res = {"evidence_id": ev_id, "modality": "log" if is_log else modality, "exists": exists, "correct": None, "why": ""}
    if not exists:
        res["why"] = "no evidence item or no locator"
        return res
    if path is None or not path.is_file():
        res["why"] = "evidence file not available"
        return res
    if is_log:
        text = ev.text(ev_id) or ""
        rows = [",".join(c.strip() for c in r) for r in csv.reader(io.StringIO(text)) if r]
        q = norm(quote)
        row = next((r for r in rows if norm(r) == q or (q and q in norm(r))), None)
        if row is None and q and "\n" in quote.strip() and q in norm(text):
            row = text                      # a multi-line record (a ticket, a form): the quote is one block of the file
        if row is None:
            res.update(correct=False, why="quoted record not in the log")
            return res
        # the record carries the time as written (time_text), not the clock-corrected timestamp
        written = obs.get("time_text") or obs.get("timestamp")
        t = parse_time(written, case_tz)
        time_ok = (t is None) or any(x in row for x in (t.strftime("%H:%M:%S"), t.strftime("%H:%M")))
        # the log's own device is the file's source, not a cell: check the actor only when it is someone else
        actor = str(obs.get("entity") or "")
        placeholder = actor.lower().startswith("unknown")       # an unnamed actor has no name to find in the record
        actor_ok = not actor or placeholder or actor == obs.get("device_id") or norm(actor) in norm(row)
        res.update(correct=time_ok and actor_ok, why="" if time_ok and actor_ok else "record's time or actor differs")
        return res
    if modality in ("text", "fir"):
        doc = norm(ev.text(ev_id) or "")
        q = norm(quote)
        found = bool(q) and (q in doc or fuzz.partial_ratio(q, doc) >= 95)
        by = str(obs.get("reported_by") or "")
        attributed = (not by or by.startswith("system") or fuzz.partial_ratio(norm(by), doc) >= 85)
        res.update(correct=found and attributed,
                   why="" if found and attributed else ("quote not found" if not found else "attributed person not named"))
        return res
    if modality == "audio":
        dur = _media_duration(str(path))
        end = obs.get("segment_end_offset")
        rec_start = parse_time((item or {}).get("start_time"), case_tz)
        said = parse_time(obs.get("said_at") or obs.get("timestamp"), case_tz)
        # the position inside the recording: segment_start_offset, else said-at minus the recording's start.
        # (time_offset is seconds from the case's reference time, not a position in the file.)
        start = obs.get("segment_start_offset")
        if start is None and rec_start and said:
            start = (said - rec_start).total_seconds()
        inside = dur is None or (end is not None and float(end) <= dur + 0.5 and (start is None or 0 <= float(start) <= float(end) + 1))
        speaker = bool(obs.get("reported_by")) and "UNKNOWN" not in str(obs.get("reported_by")).upper()
        time_ok = not (rec_start and said and obs.get("segment_start_offset") is not None) or \
            abs((said - rec_start).total_seconds() - float(start)) <= 2
        res.update(correct=inside and speaker and time_ok,
                   why="" if inside and speaker and time_ok else
                   ("segment outside the recording" if not inside else "no speaker label" if not speaker else
                    "segment time disagrees with the recording start"))
        return res
    if modality == "video":
        dur = _media_duration(str(path))
        s, e = obs.get("clip_start_sec"), obs.get("clip_end_sec")
        inside = dur is None or (s is not None and 0 <= float(s) <= dur + 0.5 and (e is None or float(e) <= dur + 0.5))
        names_clip = not quote or path.name.lower() in quote.lower() or Path(quote.split()[0]).name.lower() == path.name.lower()
        res.update(correct=None if dur is None else (inside and names_clip),
                   why="clip duration unknown (ffprobe)" if dur is None else
                   "" if inside and names_clip else "interval outside the clip or another clip named")
        return res
    return res


def evaluate(gt, rnd, observations: dict, al, ev: Evidence, cfg: dict, reviews: Reviews) -> dict:
    tz = tz_of(gt.timezone or "")
    events = {e.event_id: e for e in gt.events}
    per_event, cites = {}, []
    for pid, p in al.preds.items():
        rows = [check_citation(observations.get(o, {}), ev, tz) | {"obs": o} for o in p.raw.get("obs_ids", [])]
        per_event[pid] = rows
        cites += rows
    by_mod = {}
    for c in cites:
        m = by_mod.setdefault(str(c["modality"]), {"citations": 0, "exist": 0, "checkable": 0, "correct": 0})
        m["citations"] += 1
        m["exist"] += c["exists"]
        m["checkable"] += c["correct"] is not None
        m["correct"] += c["correct"] is True
    for m in by_mod.values():
        m["existence_rate"], m["correctness_rate"] = ratio(m["exist"], m["citations"]), ratio(m["correct"], m["checkable"])
    tp = n_cited = n_gold = 0
    semantic, sem_rows = [], []
    allegations = []
    for mt in al.matches:
        g, p = events[mt["gt"]], al.preds[mt["pred"]]
        gold = {r.evidence_id for r in g.evidence}
        if gold:
            tp, n_cited, n_gold = tp + len(p.evidence & gold), n_cited + len(p.evidence), n_gold + len(gold)
        fp = fingerprint(p.fp, sorted(p.evidence))
        d = reviews.get("support", fp, g.event_id)
        if d:
            semantic.append(d == "supports")
            sem_rows.append({"pred": p.id, "gt": g.event_id, "decision": d})
        else:
            reviews.ask("support", fp, g.event_id, {"conclusion": p.text, "gt": g.description,
                                                    "citations": [observations.get(o, {}).get("evidence") for o in p.raw.get("obs_ids", [])][:5]})
        if g.basis in ("alleged", "reported") and p.basis == "observed":
            allegations.append({"pred": p.id, "gt": g.event_id, "gt_basis": g.basis})
    grounded = {pid: bool(rows) and all(r["exists"] and r["correct"] is not False for r in rows) and any(r["correct"] for r in rows)
                for pid, rows in per_event.items()}
    supported_event = {pid: any(r["exists"] and r["correct"] is not False for r in rows) for pid, rows in per_event.items()}
    stored = set(observations)
    verdicts = [c for c in rnd.tl.get("claims_tested") or [] if c.get("status") in ("supported", "contradicted")]
    v_ok = [bool(set(OBS_ID.findall(json.dumps([c.get("for"), c.get("against")]))) & stored) for c in verdicts]
    role_people = [p for p in rnd.roles.get("people") or [] if str(p.get("role") or "").lower() not in ("", "none", "unknown", "other")]
    r_ok = [bool(set(OBS_ID.findall(json.dumps([p.get("role_reasons"), p.get("role_against")]))) & stored)
            or str(p.get("role_source", "")).startswith("code") for p in role_people]
    conclusions = len(supported_event) + len(v_ok) + len(r_ok)
    unsupported = (sum(1 for v in supported_event.values() if not v) + v_ok.count(False) + r_ok.count(False))
    return {
        "citations": len(cites), "existence_rate": ratio(sum(c["exists"] for c in cites), len(cites)),
        "correctness_rate": ratio(sum(c["correct"] is True for c in cites), sum(c["correct"] is not None for c in cites)),
        "by_modality": by_mod,
        "citation_vs_gold": prf(tp, n_cited, n_gold) if n_gold else {"precision": NA, "recall": NA, "f1": NA,
                                                                      "note": "ground truth has no evidence references"},
        "grounding_deterministic": ratio(sum(grounded.values()), len(grounded)),
        "grounding_semantic": ratio(sum(semantic), len(semantic)), "semantic_reviewed": len(semantic),
        "unsupported_conclusion_rate": ratio(unsupported, conclusions),
        "conclusions": {"events": len(supported_event), "claim_verdicts": len(v_ok), "role_assignments": len(r_ok),
                        "unsupported": unsupported},
        "allegations_as_established": allegations,
        "incorrect_citations": [c for c in cites if c["correct"] is False][:200],
        "evidence_files_available": bool(ev.items),
    }
