"""
Tools the agent can call while analysing a clip. Every tool runs locally (ffmpeg, Pillow,
optional OCR: PaddleOCR, else Tesseract) and returns text plus, where useful, images or a video
segment that are sent back to the model.

  crop_overlay   enlarged crops of a corner of the frame (where the clock / camera label is),
                 at chosen times, with OCR text when an OCR engine is installed
  check_clock    deterministic: do clock readings at different times tick in step with the video?
                 If yes, records the clock time at the first frame (used for timestamps)
  get_frames     full frames, or a crop of them, at chosen times
  rewatch        a trimmed segment of the clip at a higher frame rate

The final answer is checked by code (validate) after the model gives it: a draft checked in the same
batch as the other tools was written before their results came back, so that tool is gone.
"""
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from . import config as C

CORNERS = {   # (x, y, w, h) as fractions of the frame; 0.70 wide: a full date + weekday + time runs past half
    "top-left": (0.0, 0.0, 0.70, 0.14), "top-right": (0.30, 0.0, 0.70, 0.14),
    "bottom-left": (0.0, 0.86, 0.70, 0.14), "bottom-right": (0.30, 0.86, 0.70, 0.14),
}

TOOL_SPECS = {
    "crop_overlay": {"args": {"corner": "top-left | top-right | bottom-left | bottom-right",
                              "times": "list of seconds into the clip, up to 4"},
                     "use": "Read the burned-in clock / camera label up close at several times."},
    "check_clock": {"args": {"readings": "list of {\"t\": seconds into clip, \"clock\": \"YYYY-MM-DD HH:MM:SS\"}"},
                    "use": "Verify the clock ticks with the video; returns the clock time at the first frame."},
    "get_frames": {"args": {"times": "list of seconds, up to 4",
                            "crop": "optional [x, y, w, h] as 0-1 fractions of the frame"},
                   "use": "Look closely at people, hands, objects or a doorway at given moments."},
    "rewatch": {"args": {"start": "seconds", "end": "seconds", "fps": "frames per second, up to 12"},
                "use": "Re-watch a short segment at a higher frame rate when an action is unclear."},
}


def ffmpeg_frame(clip, t, out):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(clip),
                    "-frames:v", "1", str(out)], check=True)
    return Image.open(out).convert("RGB")


def jpeg(img, max_side=1024):
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def crop_frac(img, box):
    x, y, w, h = [max(0.0, min(1.0, float(v))) for v in box]
    W, H = img.size
    return img.crop((int(x * W), int(y * H), max(int(x * W) + 2, int((x + w) * W)), max(int(y * H) + 2, int((y + h) * H))))


# ---------------------------------------------------------------- reading a burned-in clock
# Date first, then up to ~10 non-digits (a weekday such as " Tue "), then the time. The date is year-first
# (2013-11-19) or year-last (11-19-2013 / 19-11-2013).
_TIME = r"(\d{1,2})\s*[:.]\s*(\d{2})\s*[:.]\s*(\d{2})"
CLOCK_YMD = re.compile(r"(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})\D{1,10}?" + _TIME)
CLOCK_XXY = re.compile(r"(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4})\D{1,10}?" + _TIME)
# bumped when the clock reading changes, so cached OCR results from an older version are not reused
OCR_VERSION = "ocr2"
# A year-last date whose first two numbers could both be the month (05-06-2024) is read day-first, as parse_ts
# in agent.py does; the reading says so ("date_order").
AMBIGUOUS_DATE_ORDER = "DMY"


def parse_clock(text):
    """(\"YYYY-MM-DD HH:MM:SS\", date_order) from OCR text, or (None, None). Impossible values are refused."""
    text = text or ""
    for rx, kind in ((CLOCK_YMD, "YMD"), (CLOCK_XXY, "XXY")):
        for m in rx.finditer(text):
            g = [int(v) for v in m.groups()]
            if kind == "YMD":
                candidates = [("YMD", g[0], g[1], g[2])]
            else:
                a, b, year = g[0], g[1], g[2]
                if a > 12:
                    candidates = [("DMY", year, b, a)]
                elif b > 12:
                    candidates = [("MDY", year, a, b)]
                else:
                    order = AMBIGUOUS_DATE_ORDER
                    candidates = [(order + " (assumed: day and month both <= 12)",
                                   year, *((b, a) if order == "DMY" else (a, b)))]
            for order, y, mo, d in candidates:
                try:
                    ts = datetime(y, mo, d, g[3], g[4], g[5])
                except ValueError:
                    continue
                return ts.strftime("%Y-%m-%d %H:%M:%S"), order
    return None, None


_PADDLE = None          # the PaddleOCR reader, made once per process (loading its models takes seconds)


def _paddle():
    """PaddleOCR's reader, or None when PaddleOCR is not installed or will not start."""
    global _PADDLE
    if _PADDLE is None:
        try:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import PaddleOCR
            # enable_mkldnn=False: PaddlePaddle 3.3's oneDNN path fails on Windows CPUs (NotImplementedError,
            # ConvertPirAttribute2RuntimeAttribute) on every image
            _PADDLE = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                                use_textline_orientation=False, enable_mkldnn=False)
        except Exception:
            _PADDLE = False
    return _PADDLE or None


def _tesseract_ok():
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        return True
    except ImportError:
        return False


def ocr_engines():
    """The installed OCR engines, best first. PaddleOCR reads small, blurry DVR clocks far better than Tesseract."""
    return [name for name, ok in (("paddleocr", _paddle), ("tesseract", _tesseract_ok)) if ok()]


def ocr_paddle(img):
    """PaddleOCR on an overlay crop (2x up, nothing else: it handles the background itself); lines left to right."""
    import numpy as np
    big = img.resize((img.width * 2, img.height * 2), Image.LANCZOS)
    found = []
    for res in _paddle().predict(np.asarray(big.convert("RGB"))[:, :, ::-1].copy()):    # PaddleOCR wants BGR
        texts, boxes = list(res["rec_texts"]), list(res["rec_boxes"])
        found += [(int(b[1]) // 20, int(b[0]), t) for t, b in zip(texts, boxes)]
    return " ".join(t for _, _, t in sorted(found))


def ocr_tesseract(img):
    """Tesseract on an overlay crop: try a few binarisations / layouts, keep the first that parses."""
    import numpy as np
    import pytesseract
    img = img.resize((img.width * 3, img.height * 3), Image.LANCZOS).filter(ImageFilter.SHARPEN)
    g = np.asarray(ImageOps.grayscale(img), dtype=np.float32)
    best = ""
    for invert_dark_text in (False, True):
        for thr in (160, 130, 190):
            mask = g < thr if invert_dark_text else g > thr        # text pixels
            b = Image.fromarray(np.where(mask, 0, 255).astype("uint8"))
            for psm in (6, 11):
                txt = " ".join(pytesseract.image_to_string(b, config=f"--psm {psm}").split())
                if parse_clock(txt)[0]:
                    return txt
                best = best or txt
    return best


def ocr_overlay(img, engines=None):
    """(text, engine) for an overlay crop at its own size: each engine in turn until one gives a clock."""
    engines = ocr_engines() if engines is None else engines
    readers = {"paddleocr": ocr_paddle, "tesseract": ocr_tesseract}
    best = ("", None)
    for name in engines:
        try:
            txt = readers[name](img)
        except Exception as e:  # one engine failing must not stop the other
            txt = f"<{name} error: {type(e).__name__}>"
        if parse_clock(txt)[0]:
            return txt, name
        best = best if best[0] else (txt, name)
    return best


def first_frame_clock(pts, slack=0.3):
    """Clock time at the first frame (whole seconds) from (t, clock reading) pairs, by majority vote.

    A clock showing whole seconds reads D at t only if the first frame was in [D - t, D - t + 1), so each
    reading allows one or two whole-second start times. The start most readings allow wins; slack absorbs
    frame-seek jitter. Returns (start or None, votes for it)."""
    votes = {}
    for t, d in pts:
        lo = d - timedelta(seconds=t + slack)
        hi = d - timedelta(seconds=t) + timedelta(seconds=1 + slack)
        s = lo.replace(microsecond=0) + (timedelta(seconds=1) if lo.microsecond else timedelta(0))
        while s < hi:
            votes[s] = votes.get(s, 0) + 1
            s += timedelta(seconds=1)
    if not votes:
        return None, 0
    best = max(votes.values())
    winners = sorted(s for s, v in votes.items() if v == best)
    # the slack lets the second after the true start collect votes too; of the tied ones, keep the
    # start closest to what the readings say (clock reading minus time into the clip)
    off = lambda s: sum(abs((s - (d - timedelta(seconds=t))).total_seconds()) for t, d in pts)
    return min(winners, key=off), best


class ClipTools:
    last_clock_corner = None              # where the previous clip's clock was: clips of a case share it

    def __init__(self, clip, duration, schema=None):
        self.clip = Path(clip)
        self.duration = duration
        self.schema = schema
        self.tmp = Path(tempfile.mkdtemp(prefix="va_tools_"))
        self.verified_clock = None          # set only by ocr_clock or check_clock
        self.ocr_status = None              # result of ocr_clock: consistent / frozen / unclear
        self.calls = []
        self.engines = ocr_engines()        # PaddleOCR first, Tesseract as the fallback
        self.ocr = bool(self.engines)

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------ clock check by OCR (no model)
    def _ocr_clock_at(self, corner, t, tag):
        """(clock reading "YYYY-MM-DD HH:MM:SS" or None, date order, engine) at t seconds."""
        img = crop_frac(ffmpeg_frame(self.clip, self._t(t), self.tmp / f"oc_{tag}.png"), CORNERS[corner])
        txt, engine = ocr_overlay(img, self.engines)
        clock, order = parse_clock(txt)
        return clock, order, engine

    def ocr_clock(self, n=8):
        """Read the burned-in clock with OCR at n times across the clip, before the model is asked.

        The corner is looked for at several moments, not only the first: a clip can open on something without
        the clock (a news intro, a title card, a black frame).

        consistent  most readings put the first frame at the same clock time (within 1.5 s): the clock is
                    verified here, independently of the model's own reading of it
        frozen      every reading shows the same time although the video moves on: not a usable clock
        unclear     OCR could not decide (unreadable, or readings disagree): the model's check_clock decides
        """
        from .agent import parse_ts
        if not self.ocr or self.duration < 1.5:
            return {"status": "unclear", "note": "OCR not available" if not self.ocr else "clip too short"}
        t0 = min(0.5, self.duration / 4)
        order = sorted(CORNERS, key=lambda c: c != ClipTools.last_clock_corner)   # last hit first: faster
        probes = [t0] + [self.duration * f for f in (0.15, 0.4, 0.7)]
        corner, found = None, None
        for k, tp in enumerate(probes):
            for c in order:
                clock, date_order, engine = self._ocr_clock_at(c, tp, f"{c}_p{k}")
                if clock:
                    corner, found = c, (tp, clock, date_order, engine)
                    break
            if corner:
                break
        if corner:
            ClipTools.last_clock_corner = corner
        if corner is None:
            return {"status": "unclear", "engines": self.engines,
                    "note": f"OCR found no clock in any corner at {', '.join(f'{p:.1f}' for p in probes)} s"}
        times = [t0 + i * (self.duration - 2 * t0) / (n - 1) for i in range(n)]
        reads = [(t, *self._ocr_clock_at(corner, t, f"{corner}_{i}")) for i, t in enumerate(times)]
        if all(abs(found[0] - t) > 0.25 for t in times):       # the reading that found the corner counts too,
            reads.append(found)                                # once (t0 is both a probe and a sample)
        reads = sorted((r for r in reads if r[1]), key=lambda r: r[0])
        pts = [(t, parse_ts(clock)) for t, clock, _, _ in reads]
        pts = [(t, ts) for t, ts in pts if ts is not None]
        out = {"corner": corner, "engines": self.engines,
               "engine": max({r[3] for r in reads}, key=[r[3] for r in reads].count),
               "date_order": found[2], "samples": n,
               "readings": [{"t": round(t, 2), "clock": ts.isoformat()} for t, ts in pts]}
        if len(pts) >= 2 and len({ts for _, ts in pts}) == 1 and pts[-1][0] - pts[0][0] >= 2:
            return {**out, "status": "frozen", "note": "the clock shows the same time all through the clip"}
        start, votes = first_frame_clock(pts)
        if start and votes >= max(2, len(pts) - 1) and votes * 2 > len(pts):   # one misread is tolerated
            self.verified_clock = start
            return {**out, "status": "consistent", "clock_at_first_frame": start.isoformat()}
        return {**out, "status": "unclear", "note": "OCR readings disagree"}

    def _t(self, t):
        return max(0.0, min(float(t), max(0.0, self.duration - 0.05)))

    def call(self, name, args):
        fn = getattr(self, "tool_" + name, None)
        if fn is None:
            return {"text": f"unknown tool '{name}'. Available: {', '.join(TOOL_SPECS)}"}
        try:
            result = fn(**(args or {}))
        except Exception as e:  # report tool errors to the model instead of crashing the run
            result = {"text": f"tool error: {e}"}
        self.calls.append({"tool": name, "args": args, "result": result.get("text")})
        return result

    # ------------------------------------------------------------------ tools
    def tool_crop_overlay(self, corner="top-left", times=(0,)):
        box = CORNERS.get(corner, CORNERS["top-left"])
        images, lines = [], []
        for i, t in enumerate(list(times)[:4]):
            t = self._t(t)
            img = crop_frac(ffmpeg_frame(self.clip, t, self.tmp / f"ov{i}.png"), box)
            big = img.resize((img.width * 3, img.height * 3), Image.LANCZOS).filter(ImageFilter.SHARPEN)
            images.append(jpeg(big, 1400))
            line = f"t={t:.1f}s"
            if self.ocr:
                txt, engine = ocr_overlay(img, self.engines)
                clock, _ = parse_clock(txt)
                line += f"  OCR ({engine}): {txt!r}  parsed: {clock or 'none'}"
            lines.append(line)
        note = "" if self.ocr else " (OCR not installed: read the crops yourself)"
        return {"text": f"Enlarged {corner} crops{note}:\n" + "\n".join(lines), "images": images}

    def tool_check_clock(self, readings=()):
        from .agent import parse_ts
        # OCR has the last word when it could decide: the model's readings cannot overturn it
        if self.ocr_status == "consistent":
            return {"text": f"CONSISTENT: already verified by OCR. Clock at first frame = "
                            f"{self.verified_clock.isoformat()}."}
        if self.ocr_status == "frozen":
            return {"text": "INCONSISTENT: OCR shows the clock frozen on one time while the video moves on, "
                            "so the overlay clock is unreliable. Report overlay timestamps as null."}
        pts = [(float(r["t"]), parse_ts(r.get("clock"))) for r in readings if isinstance(r, dict) and "t" in r]
        pts = [(t, ts) for t, ts in pts if ts is not None]
        if len(pts) < 2:
            return {"text": "need at least 2 readable clock readings at different times"}
        starts = [ts - timedelta(seconds=t) for t, ts in pts]
        spread = (max(starts) - min(starts)).total_seconds()
        start, votes = first_frame_clock(pts)
        if start and votes == len(pts) and (max(t for t, _ in pts) - min(t for t, _ in pts)) >= 1.0:
            self.verified_clock = start      # every reading must agree: these are the model's own readings
            return {"text": f"CONSISTENT: clock ticks with the video. Clock at first frame = "
                            f"{start.isoformat()} (spread {spread:.1f}s)."}
        return {"text": f"INCONSISTENT: readings imply first-frame clock times spread over {spread:.0f}s, "
                        f"so the overlay clock is unreliable. Report overlay timestamps as null."}

    def tool_get_frames(self, times=(0,), crop=None):
        images, lines = [], []
        for i, t in enumerate(list(times)[:4]):
            t = self._t(t)
            img = ffmpeg_frame(self.clip, t, self.tmp / f"fr{i}.png")
            if crop:
                img = crop_frac(img, crop)
                if max(img.size) < 512:
                    s = 512 / max(img.size)
                    img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
            images.append(jpeg(img))
            lines.append(f"t={t:.1f}s")
        return {"text": "Frames " + ", ".join(lines) + (f" cropped to {crop}" if crop else ""), "images": images}

    def tool_rewatch(self, start=0, end=None, fps=8):
        start = self._t(start)
        end = self._t(end if end is not None else start + 3)
        if end <= start:
            end = min(self.duration, start + 2)
        out = self.tmp / f"seg_{start:.1f}_{end:.1f}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
                        "-i", str(self.clip), "-an", "-c:v", "libx264", "-crf", "20", str(out)], check=True)
        fps = max(1.0, min(12.0, float(fps)))
        return {"text": f"Segment {start:.1f}-{end:.1f}s at {fps:g} fps (times in it start from 0).",
                "video": str(out), "fps": fps}

# words that judge instead of describing
JUDGING = re.compile(r"(?i)\b(?:suspects?|victims?|thief|thieves|culprits?|accomplices?|criminals?|suspicious\w*|steal\w*|stole"
                     r"|robs?|robbed|robbery|tamper\w*|guilty|illegal\w*|perpetrators?)\b")


def validate(raw, verified_clock, duration=None, schema=None):
    """The final gate: field rules the final answer must pass (problems go back to the model in reply 3)."""
    from .agent import ids_in, mmss
    from event_types import event_types
    issues = []
    if not isinstance(raw, dict):
        return ["answer is not a JSON object"]
    if raw.get("footage_issue") not in (None, *C.FOOTAGE_ISSUES):
        issues.append(f"footage_issue must be null or one of {list(C.FOOTAGE_ISSUES)}")
    if verified_clock is None and raw.get("clock_verified") is not False:
        issues.append("clock not verified: no check confirmed the clock ticks with the video, so set "
                      "clock_verified=false and report the overlay time as null")
    people, events = raw.get("people"), raw.get("events")
    if not isinstance(people, list):
        issues.append("people must be a list")
        people = []
    if not isinstance(events, list):
        return issues + ["events must be a list"]
    known = set()
    for i, p in enumerate(people):
        if not isinstance(p, dict) or not re.fullmatch(r"[A-Za-z]", str(p.get("id") or "").strip()):
            issues.append(f"people {i}: id must be one letter (A, B, C ...)")
            continue
        pid = str(p["id"]).strip().upper()
        if pid in known:
            issues.append(f"person {pid}: listed twice")
        known.add(pid)
        if not isinstance(p.get("attributes"), dict):
            issues.append(f"person {pid}: attributes are missing")
        b = p.get("bbox")
        if b is not None and not (isinstance(b, list) and len(b) == 4):
            issues.append(f"person {pid}: bbox must be [x, y, w, h] fractions or null")
    names = set(event_types(schema))
    for i, ev in enumerate(events):
        tag = f"event {i}"
        if not isinstance(ev, dict):
            issues.append(f"{tag}: not an object")
            continue
        what = str(ev.get("what") or "").strip()
        if not what:
            issues.append(f"{tag}: what is empty")
        word = JUDGING.search(what)
        if word:
            issues.append(f'{tag}: "{word.group(0)}" judges; describe only what is seen')
        unknown = [x for k in ("actors", "others", "directed_at", "present") for x in ids_in(ev.get(k)) if x not in known]
        both = set(ids_in(ev.get("directed_at"))) & set(ids_in(ev.get("present")))
        if both:
            issues.append(f"{tag}: {', '.join(sorted(both))} is both directed_at and present; choose one")
        if unknown:
            issues.append(f"{tag}: {', '.join(unknown)} is not in people")
        if str(ev.get("event_type") or "").upper() not in names:
            issues.append(f"{tag}: event_type must be one of the EVENT TYPES (or OTHER)")
        for k in ("start", "end"):
            if not re.match(r"^\d+:\d{1,2}", str(ev.get(k, ""))):
                issues.append(f"{tag}: {k} must be MM:SS")
        if mmss(ev.get("end")) < mmss(ev.get("start")):
            issues.append(f"{tag}: it ends before it starts")
        if duration and mmss(ev.get("start")) > duration + 1:
            issues.append(f"{tag}: it starts after the clip ends ({duration:.0f} s)")
        for k in ("certainty", "visibility"):
            try:
                float(ev.get(k))
            except (TypeError, ValueError):
                issues.append(f"{tag}: {k} must be a number 0-1")
    # a person listed but in no event would never reach the record: the model says where they belong
    in_events = {x for ev in events if isinstance(ev, dict)
                 for k in ("actors", "others", "directed_at", "present") for x in ids_in(ev.get(k))}
    for pid in sorted(known - in_events):
        issues.append(f"person {pid} is in people but in no event: put them in \"others\" of the event they are there "
                      f"for, or remove them if they only pass in the background")
    return issues


def tool_catalogue():
    return json.dumps(TOOL_SPECS, indent=1)
