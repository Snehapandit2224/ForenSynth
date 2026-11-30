"""Video agent, pass A (§6.3): an agent with tools, ported from v1's tool loop.

Each clip gets up to `video_max_steps` model calls. In each step the model either calls ONE tool
or gives its final description; the last step must answer. Tools (no AI inside any of them):
  overlay    enlarge a corner of chosen frames, to read the on-screen clock
  crop       a region of one frame at the clip's ORIGINAL resolution (faces, hands, plates)
  frames     full frames at chosen times
  rewatch    a short segment at a higher frame rate
  enhance    a classical contrast-enhanced copy (CLAHE) beside the original, for dark footage
  check_clock  checks clock readings tick one second per second (the deterministic checker)
  validate   checks a draft answer against the card format before finishing
Removed from v1: the closed domain vocabulary and `known_people` (matching people across clips is an
identity decision, which belongs to ER, I4). People are named per clip only (P1, P2...).

Model choice (§10): `video_llm` (e.g. Gemini) with `video_fallback_llm` (e.g. local Qwen-VL). If
the video model is unavailable on ANY clip (rate limit, daily cap, down), every clip of the case
is re-read with the fallback so one case never mixes video models; `video_fallback: off`
(evaluation runs) records the failure instead.

Timing (§6.1): readings are checked against the container's frame times. Consistent -> absolute
times on the recorder's clock. Inconsistent -> integrity finding, no overlay times. No overlay but
a start_time -> clip-relative times. Clip quality (sharpness, brightness, contrast) is measured;
low-quality clips flag their cards and do not support absences (I6).
"""
from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forensynth import media, times
from forensynth.agents.base import PARTS, AgentContext, AgentOutput, LLMCard, card_id, failure
from forensynth.llm import LLMClient, LLMOutputInvalid, LLMUnavailable
from forensynth.models import Card, ExtractorInfo, Finding, Grounding, Participant, TimeRange, Timing
from forensynth.prompts import prompt

CORNERS = {"top-left": (0, 0, 0.4, 0.15), "top-right": (0.6, 0, 0.4, 0.15),
           "bottom-left": (0, 0.85, 0.4, 0.15), "bottom-right": (0.6, 0.85, 0.4, 0.15)}
LOW_QUALITY = {"sharpness": 50.0, "brightness": 45.0, "contrast": 20.0}
_LABEL = re.compile(r"^P\d+$")


class Reading(BaseModel):
    model_config = ConfigDict(extra="ignore")
    t: float
    text: str


class PersonDesc(BaseModel):
    model_config = ConfigDict(extra="ignore")
    label: str
    appearance: Dict[str, Optional[str]] = Field(default_factory=dict)


class VideoDescription(BaseModel):
    model_config = ConfigDict(extra="ignore")
    overlay_readings: List[Reading] = Field(default_factory=list)
    people: List[PersonDesc] = Field(default_factory=list)
    cards: List[LLMCard] = Field(default_factory=list)
    max_people_visible: Optional[int] = None


class _Step(BaseModel):
    """One reply in the loop: a tool call, or the final description (nested or at the top)."""
    model_config = ConfigDict(extra="allow")
    tool: Optional[str] = None
    args: Dict[str, Any] = Field(default_factory=dict)
    thought: str = ""
    final: Optional[Dict[str, Any]] = None


class ModelUnavailable(RuntimeError):
    pass


def validate_description(desc: VideoDescription, duration: float) -> List[str]:
    """Rules a final answer must meet (v2 card format; no vocabulary)."""
    errs = []
    labels = {p.label for p in desc.people}
    for p in desc.people:
        if not _LABEL.match(p.label):
            errs.append(f"person label {p.label!r} must be P1, P2, ... (named in this clip only)")
    for i, c in enumerate(desc.cards, start=1):
        if not c.description.strip():
            errs.append(f"card {i}: empty description")
        if c.mention not in labels and not c.mention.lower().startswith("unknown"):
            errs.append(f"card {i}: mention {c.mention!r} is not one of the people {sorted(labels)}")
        for part in c.participants:
            if part.mention not in labels:
                errs.append(f"card {i}: participant {part.mention!r} is not one of the people")
        s0, s1 = c.start_s, c.end_s
        if s0 is None or s1 is None:
            errs.append(f"card {i}: start_s and end_s are required")
        elif s0 < 0 or s1 < s0 or s1 > duration + 0.5:
            errs.append(f"card {i}: times {s0}-{s1}s must be within 0-{duration:.1f}s, start before end")
    for r in desc.overlay_readings:
        if not 0 <= r.t <= duration + 0.5:
            errs.append(f"overlay reading at {r.t}s is outside the clip")
    return errs


class ClipTools:
    """The tools. Every image comes from the original recording; nothing is generated."""

    def __init__(self, path: Path, duration: float, tz: str):
        self.path, self.duration, self.tz = path, duration, tz
        self.calls: List[Dict[str, Any]] = []

    def _t(self, t) -> float:
        return max(0.0, min(float(t), max(0.0, self.duration - 0.05)))

    def run(self, name: str, args: Dict[str, Any]) -> Tuple[str, List[bytes]]:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return f"unknown tool {name!r}; tools: overlay, crop, frames, rewatch, enhance, check_clock, validate", []
        try:
            text, images = fn(**(args or {}))
        except Exception as e:                       # reported to the model, never crashes the run
            text, images = f"tool error: {e}", []
        self.calls.append({"tool": name, "args": args, "result": text[:200]})
        return text, images

    def tool_overlay(self, corner: str = "top-left", times=(0.0,)) -> Tuple[str, List[bytes]]:
        box = CORNERS.get(corner, CORNERS["top-left"])
        imgs, lines = [], []
        for t in list(times)[:4]:
            frame = media.frame_at(self.path, self._t(t))
            if frame is not None:
                imgs.append(media.to_jpeg(media.crop_fraction(frame, box), min_side=600))
                lines.append(f"t={self._t(t):.1f}s")
        return f"{corner} corner enlarged (bicubic, original pixels) at " + ", ".join(lines), imgs

    def tool_crop(self, t: float = 0.0, box=(0, 0, 1, 1)) -> Tuple[str, List[bytes]]:
        frame = media.frame_at(self.path, self._t(t))
        if frame is None:
            return "no frame at that time", []
        return f"crop {list(box)} at t={self._t(t):.1f}s (original resolution)", \
            [media.to_jpeg(media.crop_fraction(frame, box), min_side=400)]

    def tool_frames(self, times=(0.0,)) -> Tuple[str, List[bytes]]:
        imgs, ts = [], []
        for t in list(times)[:4]:
            frame = media.frame_at(self.path, self._t(t))
            if frame is not None:
                imgs.append(media.to_jpeg(frame))
                ts.append(f"{self._t(t):.1f}s")
        return "full frames at " + ", ".join(ts), imgs

    def tool_rewatch(self, start: float = 0.0, end: Optional[float] = None, fps: float = 4.0) -> Tuple[str, List[bytes]]:
        end = self.duration if end is None else float(end)
        fps = max(0.5, min(float(fps), 8.0))
        n = min(8, max(1, int((end - start) * fps) + 1))
        ts = [self._t(start + i * (end - start) / max(1, n - 1)) for i in range(n)]
        imgs = [media.to_jpeg(f) for f in (media.frame_at(self.path, t) for t in ts) if f is not None]
        return f"segment {start:.1f}-{end:.1f}s, {len(imgs)} frames at {', '.join(f'{t:.1f}' for t in ts)}s", imgs

    def tool_enhance(self, t: float = 0.0, box=None) -> Tuple[str, List[bytes]]:
        frame = media.frame_at(self.path, self._t(t))
        if frame is None:
            return "no frame at that time", []
        if box:
            frame = media.crop_fraction(frame, box)
        return ("first image: original; second: contrast-enhanced copy (CLAHE, classical, documented). "
                "Describe only what the ORIGINAL supports.",
                [media.to_jpeg(frame, min_side=400), media.to_jpeg(media.enhance_contrast(frame), min_side=400)])

    def tool_check_clock(self, readings=()) -> Tuple[str, List[bytes]]:
        pts = []
        for r in readings or []:
            if isinstance(r, dict) and "t" in r:
                pts.append((float(r["t"]), times.parse_datetime(str(r.get("text", "")), self.tz)))
        ok, start, note = media.check_overlay_clock(pts)
        verdict = {True: "CONSISTENT", False: "INCONSISTENT", None: "NOT ENOUGH READINGS"}[ok]
        extra = f"; clock at the clip's first frame = {start.isoformat()}" if start else ""
        return f"{verdict}: {note}{extra}", []

    def tool_validate(self, draft=None) -> Tuple[str, List[bytes]]:
        try:
            desc = VideoDescription.model_validate(draft or {})
        except ValidationError as e:
            return f"draft does not match the format: {e.errors()[:3]}", []
        errs = validate_description(desc, self.duration)
        return ("draft OK" if not errs else "draft problems: " + "; ".join(errs)), []


def _clip_quality(path: Path, duration: float) -> Dict[str, float]:
    qs = [media.frame_quality(f) for f in (media.frame_at(path, duration * k) for k in (0.2, 0.5, 0.8)) if f is not None]
    if not qs:
        return {}
    return {k: round(sum(q[k] for q in qs) / len(qs), 1) for k in qs[0]}


def describe_clip(ctx: AgentContext, client: LLMClient, sid: str, out: AgentOutput) -> Optional[VideoDescription]:
    """The tool loop for one clip. Raises ModelUnavailable when the model can't be reached."""
    src = ctx.sources[sid]
    path = ctx.bundle.root / src.path
    th = ctx.cfg.thresholds
    frames = media.sample_frames(path, th.video_sample_fps, th.video_max_frames, mode=ctx.cfg.frame_selection)
    duration = src.timing.container_duration_s or (frames[-1][0] if frames else 0.0)
    rec = ctx.recorders.get(src.recorder_id)
    tools = ClipTools(path, duration, rec.timezone if rec else ctx.tz)
    quality = _clip_quality(path, duration)
    low = [k for k, v in LOW_QUALITY.items() if quality.get(k, 1e9) < v]
    out.notes.append(f"{sid}: quality {quality}" + (f" (low {', '.join(low)}: consider enhance / crop)" if low else ""))
    pv, system = prompt("video.describe")
    fov = src.meta.get("field_of_view")
    head = (f"Clip {sid}" + (f", camera view: {fov}" if fov else "") + f", {duration:.1f}s long. "
            f"Measured quality: {quality}." + (" Footage is LOW quality: use crop/enhance before describing details."
                                               if low else "")
            + (" Overview frames are spread evenly plus placed where the picture changes most; use rewatch "
               "for the stretches between them." if ctx.cfg.frame_selection == "activity" else ""))
    history: List[str] = []
    images = [jpg for _, jpg in frames]
    listing = ", ".join(f"frame {i + 1} at {t:.1f}s" for i, (t, _) in enumerate(frames))
    steps = max(1, ctx.cfg.video_max_steps)
    for step in range(steps):
        last = step == steps - 1
        user = head + (f"\nOverview frames: {listing}." if step == 0 else "")
        if history:
            user += "\nSo far:\n" + "\n".join(history)
        user += ("\nThis is your LAST step: give the final answer now." if last
                 else "\nCall ONE tool, or give the final answer.")
        try:
            res = client.call("video.describe", pv, system, user, kind="vision", images=images,
                              script_key=src.sha256 if step == 0 else f"{src.sha256}#{step}", schema=_Step)
        except LLMUnavailable as e:
            raise ModelUnavailable(str(e)) from e
        data = res.data
        if data.get("tool") and not last:
            text, images = tools.run(str(data["tool"]), data.get("args") or {})
            history.append(f"step {step + 1}: {data['tool']}({json.dumps(data.get('args') or {})}) -> {text}")
            out.notes.append(f"{sid} step {step + 1}: {data['tool']} -> {text[:120]}")
            continue
        if data.get("tool") and last:
            out.findings.append(failure(sid, "video_agent", ValueError(
                f"no final answer after {steps} calls (asked for tool {data['tool']!r} at the last step)")))
            return None
        final = data.get("final") or {k: v for k, v in data.items() if k not in ("tool", "args", "thought", "final")}
        if "cards" not in final:                  # an answer must say what the clip shows, even if nothing
            desc, errs = None, ["the final answer must contain \"cards\" (an empty list if nothing happens)"]
        else:
            try:
                desc = VideoDescription.model_validate(final)
            except ValidationError as e:
                desc, errs = None, [f"format: {e.errors()[:2]}"]
            else:
                errs = validate_description(desc, duration)
        if not errs:
            out.notes.append(f"{sid}: answered after {step + 1} call(s), tools used: {[c['tool'] for c in tools.calls]}")
            return _with_meta(desc, res, low)
        if last:
            out.findings.append(failure(sid, "video_agent", ValueError(f"final answer invalid: {errs[:3]}")))
            return None
        history.append(f"step {step + 1}: final answer rejected: {'; '.join(errs[:5])}")
        images = []
    return None


def _with_meta(desc: VideoDescription, res, low: List[str]) -> VideoDescription:
    desc.__dict__["_res"] = res
    desc.__dict__["_low"] = low
    return desc


def _cards_from(ctx: AgentContext, sid: str, desc: VideoDescription, out: AgentOutput) -> None:
    src = ctx.sources[sid]
    th = ctx.cfg.thresholds
    res, low = desc.__dict__["_res"], desc.__dict__["_low"]
    rec = ctx.recorders.get(src.recorder_id)
    tz = rec.timezone if rec else ctx.tz
    readings = [(r.t, times.parse_datetime(r.text, tz)) for r in desc.overlay_readings]
    consistent, start, note = media.check_overlay_clock(readings)
    out.timing[sid] = Timing(container_duration_s=src.timing.container_duration_s, fps=src.timing.fps,
                             overlay_readings=[(r.t, r.text) for r in desc.overlay_readings],
                             overlay_start=start, overlay_consistent=consistent, note=note)
    if consistent is False:
        out.findings.append(Finding(finding_id=f"overlay:{sid}", kind="overlay_inconsistent", severity="major",
                                    evidence_ids=[sid], detail=note, raised_by="video_agent"))
    disputed = ocr_cross_check(ctx, sid, desc, out) if consistent else []
    if disputed:                                   # the model and OCR read different clocks: trust neither
        consistent = False
        out.timing[sid] = out.timing[sid].model_copy(update={"overlay_consistent": False, "overlay_start": None,
                                                             "note": "overlay reading disputed by OCR"})
        out.findings.append(Finding(
            finding_id=f"overlay-ocr:{sid}", kind="overlay_reading_disputed", severity="major", evidence_ids=[sid],
            detail="the video model and OCR read the on-screen clock differently at " + "; ".join(disputed)
                   + ": overlay times not used; check the clock by hand", raised_by="video_agent"))
    if consistent:
        base, basis, eps = start, "clock_overlay", th.eps_overlay_s
    elif src.start_time is not None and consistent is None:
        base, basis, eps = src.start_time, "clip_relative", 2.0
    else:
        base, basis, eps = None, "unreliable", 0.0
        out.notes.append(f"{sid}: no trustworthy clock: cards carry clip times only")
    appearance = {p.label: {k: v for k, v in p.appearance.items() if v} for p in desc.people}
    for i, raw in enumerate(desc.cards, start=1):
        s0 = raw.start_s if raw.start_s is not None else 0.0
        s1 = raw.end_s if raw.end_s is not None else s0
        event_time = None
        if base is not None:
            event_time = TimeRange(lo=base + timedelta(seconds=s0 - eps), hi=base + timedelta(seconds=s1 + eps),
                                   basis=basis, recorder_id=src.recorder_id, text=f"clip {s0:.1f}-{s1:.1f}s")
        out.cards.append(Card(
            card_id=card_id(sid, i), source_id=sid, mention=raw.mention or f"P{i}",
            participants=[Participant(mention=p.mention, part=p.part if p.part in PARTS else "present")
                          for p in raw.participants],
            description=raw.description, count=raw.count, event_time=event_time, location_id=src.location_id,
            basis="observed", identity_cues={k: str(v) for k, v in appearance.get(raw.mention, {}).items()},
            grounding=Grounding(frames_s=sorted({round(s0, 2), round(s1, 2)})),
            extractor=ExtractorInfo(agent="video_agent", model_id=res.model_id, prompt_version=res.prompt_version,
                                    call_hash=res.call_hash),
            flags=["low_quality"] if low else []))


def ocr_cross_check(ctx: AgentContext, sid: str, desc: VideoDescription, out: AgentOutput) -> List[str]:
    """OCR the overlay at the times the model read it (no model call). Returns the disagreements
    (more than 1 s apart, time of day); readings OCR can't parse are only noted."""
    if ctx.cfg.ocr_backend == "none" or not desc.overlay_readings:
        return []
    src = ctx.sources[sid]
    path = ctx.bundle.root / src.path
    try:
        if ctx.cfg.ocr_backend == "scripted":
            script = json.loads(Path(ctx.cfg.llm.script_path or "").read_text(encoding="utf-8"))
            texts = {float(k): v for k, v in (script.get(f"ocr|{src.sha256}") or {}).items()}
            read = lambda t: texts.get(float(t), "")                         # noqa: E731
        else:
            def read(t):
                frame = media.frame_at(path, t)
                return media.ocr_text(frame) if frame is not None else ""
        bad, unread, agreed = [], 0, 0
        for r in sorted(desc.overlay_readings, key=lambda r: r.t):
            mine, theirs = media.clock_seconds(r.text), media.clock_seconds(read(r.t))
            if mine is None or theirs is None:
                unread += 1
                continue
            gap = abs(mine - theirs) % 86400
            if min(gap, 86400 - gap) > 1:
                bad.append(f"{r.t:.1f}s (model '{r.text}', OCR {theirs // 3600:02d}:{theirs // 60 % 60:02d}:{theirs % 60:02d})")
            else:
                agreed += 1
    except RuntimeError as e:
        out.notes.append(f"{sid}: OCR unavailable ({e}): overlay read by the model only")
        return []
    out.notes.append(f"{sid}: OCR cross-check: {agreed} agree, {len(bad)} disagree, {unread} unreadable by OCR")
    return bad


def count_people(ctx: AgentContext, path: Path, sha: str, frames) -> Optional[int]:
    """Deterministic person counts (RT-DETR, Apache 2.0) as a check on the vision model. Optional."""
    if ctx.cfg.detector == "none":
        return None
    if ctx.cfg.detector == "scripted":
        script = json.loads(Path(ctx.cfg.llm.script_path or "").read_text(encoding="utf-8"))
        v = script.get(f"detect|{sha}")
        return None if v is None else int(v["max_people"])
    try:
        import io
        import torch  # noqa: F401
        from PIL import Image
        from transformers import pipeline
    except ImportError as e:
        raise RuntimeError("detector rtdetr needs: pip install transformers torch pillow") from e
    det = pipeline("object-detection", model="PekingU/rtdetr_r18vd_coco_o365")
    best = 0
    for _, jpg in frames:
        res = det(Image.open(io.BytesIO(jpg)))
        best = max(best, sum(1 for r in res if r["label"] == "person"
                             and r["score"] >= ctx.cfg.thresholds.detector_min_score))
    return best


def _read_all(ctx: AgentContext, source_ids: List[str], client: LLMClient) -> Tuple[AgentOutput, Optional[str]]:
    """Read every clip with one model. Returns (output, reason) where reason is set if the model
    became unavailable."""
    out = AgentOutput()
    out.__dict__["seen_people"] = {}
    for sid in source_ids:
        try:
            desc = describe_clip(ctx, client, sid, out)
        except ModelUnavailable as e:
            return out, f"{sid}: {e}"
        except (LLMOutputInvalid, ValueError, OSError) as e:
            out.findings.append(failure(sid, "video_agent", e))
            continue
        if desc is not None:
            _cards_from(ctx, sid, desc, out)
            if desc.max_people_visible is not None:
                out.__dict__["seen_people"][sid] = desc.max_people_visible
    return out, None


def run_video(ctx: AgentContext, source_ids: List[str]) -> AgentOutput:
    if ctx.cfg.segment_picker != "none":
        note = "segment picker configured but not installed: every frame sample examined"
    else:
        note = None
    out, unavailable = _read_all(ctx, source_ids, ctx.active_video_llm())
    if unavailable:
        can_switch = (ctx.cfg.video_fallback == "case" and ctx.video_fallback_llm is not None
                      and not ctx.video_switched)
        if can_switch:
            ctx.video_switched = unavailable
            out, again = _read_all(ctx, source_ids, ctx.video_fallback_llm)   # whole case, one model
            out.findings.append(Finding(
                finding_id="video:fallback", kind="model_fallback", severity="minor", evidence_ids=sorted(source_ids),
                detail=(f"the video model was unavailable ({unavailable}); every clip was read with the fallback "
                        f"model {ctx.video_fallback_llm.model_for('vision')} so the case uses one video model"),
                raised_by="video_agent"))
            if again:
                out.findings.append(failure("video", "video_agent", RuntimeError(f"fallback also unavailable: {again}")))
        else:
            why = "fallback off (evaluation run)" if ctx.cfg.video_fallback == "off" else "no fallback model configured"
            out.findings.append(Finding(
                finding_id=f"fail:video_agent:{unavailable.split(':')[0]}", kind="processing_failure",
                severity="major", evidence_ids=[unavailable.split(":")[0]],
                detail=f"video model unavailable ({unavailable}); {why}: remaining clips not read",
                raised_by="video_agent"))
    if note:
        out.notes.append(note)
    for sid in source_ids:                       # deterministic person counts, model-independent
        src = ctx.sources[sid]
        if not any(c.source_id == sid for c in out.cards):
            continue
        try:
            frames = media.sample_frames(ctx.bundle.root / src.path, ctx.cfg.thresholds.video_sample_fps,
                                         ctx.cfg.thresholds.video_max_frames)
            n = count_people(ctx, ctx.bundle.root / src.path, src.sha256, frames)
        except RuntimeError as e:
            out.notes.append(f"{sid}: person detector unavailable: {e}")
            n = None
        if n is not None:
            out.people_counts[sid] = n
            visible = out.__dict__.get("seen_people", {}).get(sid)
            if visible is not None and visible != n:
                out.findings.append(Finding(
                    finding_id=f"count:{sid}", kind="count_disagreement", severity="minor", evidence_ids=[sid],
                    detail=f"the video model described {visible} people; the person detector counted {n}",
                    raised_by="video_agent"))
    return out
