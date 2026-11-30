"""Small media helpers (no AI): video frames and metadata, WAV metadata, fingerprints.

Video timing follows SWGDE's distinction between the container's frame timestamps and the
recorder's on-screen clock (§6.1): container timing comes from here; the overlay clock is read
by the video agent (or OCR when installed) and cross-checked in `check_overlay_clock`.
"""
from __future__ import annotations

import hashlib
import re
import wave
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return "t:" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


def video_info(path: Path) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stamps: List[float] = []
    if n and n <= 20000:                      # container timestamps for gap detection
        for _ in range(n):
            if not cap.grab():
                break
            stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    duration = (n / fps) if fps else (stamps[-1] if stamps else 0.0)
    return {"fps": fps, "frames": n, "width": w, "height": h, "duration_s": duration, "stamps": stamps}


def container_gaps(stamps: Sequence[float], fps: float, factor: float = 2.5) -> List[Tuple[float, float]]:
    """Jumps in frame timestamps larger than `factor` frame intervals: dropped frames or
    motion-triggered recording. These become coverage gaps (I6)."""
    if not fps or len(stamps) < 2:
        return []
    step = 1.0 / fps
    return [(a, b) for a, b in zip(stamps, stamps[1:]) if b - a > factor * step]


def activity_profile(path: Path, scan_fps: float = 2.0, side: int = 160) -> List[Tuple[float, float]]:
    """(seconds, change score) at `scan_fps`: mean absolute difference between consecutive small,
    blurred greyscale frames. No model; cheap enough for hours of footage."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    step = max(1, int(round(fps / scan_fps))) if fps else 1
    out, prev, i = [], None, 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hh, ww = g.shape[:2]
                g = cv2.GaussianBlur(cv2.resize(g, (side, max(1, int(hh * side / max(1, ww))))), (5, 5), 0)
                score = 0.0 if prev is None else float(cv2.absdiff(g, prev).mean())
                out.append((round(i / fps, 3) if fps else float(i), score))
                prev = g
        i += 1
    cap.release()
    return out


def activity_times(profile: Sequence[Tuple[float, float]], duration: float, count: int) -> List[float]:
    """Frame times for the model: a third spread evenly (so quiet stretches are still seen), the rest
    at the biggest changes, kept apart so one burst of movement can't take every slot. Deterministic."""
    if count <= 1 or duration <= 0:
        return [0.0]
    n_even = max(2, count // 3)
    chosen = [duration * k / (n_even - 1) for k in range(n_even)]
    min_gap = duration / (count * 2)
    for t, score in sorted(profile, key=lambda p: (-p[1], p[0])):
        if len(chosen) >= count or score <= 0:
            break
        if all(abs(t - c) >= min_gap for c in chosen):
            chosen.append(t)
    return sorted(round(min(t, duration), 3) for t in chosen)


def sample_frames(path: Path, fps: float, max_frames: int, max_side: int = 768,
                  mode: str = "even") -> List[Tuple[float, bytes]]:
    """(seconds, JPEG bytes), at most `max_frames`. "even": evenly spaced at up to `fps`. "activity":
    when the clip has more candidate frames than slots, slots go to where the picture changes
    (activity_times); short clips still get every sampled frame."""
    import cv2
    info = video_info(path)
    dur = info["duration_s"] or 0.0
    count = max(1, min(max_frames, int(dur * fps) + 1))
    times = [dur * i / max(1, count - 1) if count > 1 else 0.0 for i in range(count)]
    if mode == "activity" and int(dur * fps) + 1 > max_frames:
        times = activity_times(activity_profile(path), dur, max_frames)
    cap = cv2.VideoCapture(str(path))
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, min(t, dur - 0.05)) * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        hh, ww = frame.shape[:2]
        scale = min(1.0, max_side / max(hh, ww))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(ww * scale), int(hh * scale)))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            out.append((round(t, 3), buf.tobytes()))
    cap.release()
    return out


def frame_at(path: Path, t: float):
    """The frame at `t` seconds, at the clip's ORIGINAL resolution (BGR array), or None."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    dur = video_info(path)["duration_s"] or 0.0
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, min(t, max(0.0, dur - 0.05))) * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def crop_fraction(frame, box) -> "object":
    """Crop [x, y, w, h] given as 0-1 fractions of the frame; pixels are never invented."""
    h, w = frame.shape[:2]
    x, y, bw, bh = [max(0.0, min(1.0, float(v))) for v in box]
    x0, y0 = int(x * w), int(y * h)
    x1, y1 = max(x0 + 2, int((x + bw) * w)), max(y0 + 2, int((y + bh) * h))
    return frame[y0:min(y1, h), x0:min(x1, w)]


def to_jpeg(frame, max_side: int = 1024, min_side: int = 0) -> bytes:
    """JPEG bytes. Small crops are enlarged with plain bicubic interpolation (no generative
    upscaling: nothing is added that was not recorded)."""
    import cv2
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if min_side and max(h, w) < min_side:
        scale = min(4.0, min_side / max(h, w))
    if scale != 1.0:
        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return buf.tobytes() if ok else b""


def frame_quality(frame) -> dict:
    """Cheap, documented quality measures: sharpness (variance of the Laplacian), brightness
    and contrast (mean and standard deviation of grey levels)."""
    import cv2
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return {"sharpness": round(float(cv2.Laplacian(grey, cv2.CV_64F).var()), 1),
            "brightness": round(float(grey.mean()), 1), "contrast": round(float(grey.std()), 1)}


def enhance_contrast(frame):
    """Classical, reversible enhancement for dark or flat footage: CLAHE on the lightness channel.
    Documented in the trace; the original is always shown alongside (SWGDE)."""
    import cv2
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a, b = cv2.split(lab)
    l_chan = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_chan, a, b)), cv2.COLOR_LAB2BGR)


def video_fingerprint(path: Path, samples: int = 8) -> str:
    """Average-hash of evenly spaced frames: equal for re-exports of the same footage."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    bits = []
    for i in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * max(0, n - 1) / max(1, samples - 1)))
        ok, frame = cap.read()
        if not ok:
            continue
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (8, 8), interpolation=cv2.INTER_AREA)
        bits.append("".join("1" if v > g.mean() else "0" for v in g.flatten()))
    cap.release()
    return "v:" + hashlib.sha256("|".join(bits).encode()).hexdigest()[:32]


def wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        rate, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        raw = w.readframes(n)
        width = w.getsampwidth()
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(width, np.int16)
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if ch > 1 and data.size:
        data = data.reshape(-1, ch).mean(axis=1)
    return {"rate": rate, "channels": ch, "duration_s": n / float(rate) if rate else 0.0, "samples": data}


def audio_fingerprint(path: Path) -> str:
    info = wav_info(path)
    d = info["samples"]
    if d.size == 0:
        return "a:empty"
    env = np.abs(d)[: (d.size // 64) * 64].reshape(-1, 64).mean(axis=1) if d.size >= 64 else np.abs(d)
    q = np.round(env / (env.max() + 1e-9) * 15).astype(int)
    return "a:" + hashlib.sha256(q.tobytes()).hexdigest()[:32]


def check_overlay_clock(readings: Sequence[Tuple[float, datetime]], tolerance: float = 0.02,
                        min_span_s: float = 1.0) -> Tuple[Optional[bool], Optional[datetime], str]:
    """Does the overlay clock tick one second per second of video and never go backwards?

    Returns (consistent, clock at clip start, note). None when there are too few readings.
    Ported idea from v1's check_clock tool, with the §6.1 rule (within 2%, monotonic).
    """
    pts = sorted((t, c) for t, c in readings if c is not None)
    if len(pts) < 2 or pts[-1][0] - pts[0][0] < min_span_s:
        return None, None, "fewer than 2 overlay readings far enough apart: overlay not checked"
    for (t1, c1), (t2, c2) in zip(pts, pts[1:]):
        if c2 < c1:
            return False, None, f"overlay clock goes backwards between {t1:.1f}s and {t2:.1f}s"
    span_video = pts[-1][0] - pts[0][0]
    span_clock = (pts[-1][1] - pts[0][1]).total_seconds()
    slack = max(1.0, tolerance * span_video)   # overlays show whole seconds
    if abs(span_clock - span_video) > slack + 1.0:
        return False, None, (f"overlay advanced {span_clock:.0f}s over {span_video:.1f}s of video: "
                             "edited, sped up, or misread")
    start = pts[0][1] - timedelta(seconds=pts[0][0])
    return True, start, "overlay clock ticks with the video"


_CLOCK = re.compile(r"(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)[:.]([0-5]\d)(?!\d)\s*([AaPp][Mm])?")


def clock_seconds(text: str) -> Optional[int]:
    """Seconds since midnight of the first hh:mm:ss in a string (12h with AM/PM handled), or None."""
    m = _CLOCK.search(text or "")
    if not m:
        return None
    h, mi, se, ampm = int(m.group(1)), int(m.group(2)), int(m.group(3)), (m.group(4) or "").lower()
    if ampm == "pm" and h < 12:
        h += 12
    elif ampm == "am" and h == 12:
        h = 0
    return h * 3600 + mi * 60 + se


def ocr_text(frame) -> str:
    """Tesseract over the top and bottom bands of a frame, where recorders print their clock."""
    try:
        import cv2
        import pytesseract
    except ImportError as e:
        raise RuntimeError("ocr_backend tesseract needs: pip install pytesseract, plus the tesseract binary") from e
    h = frame.shape[0]
    parts = []
    for band in (frame[: max(1, h // 6)], frame[h - max(1, h // 6):]):
        g = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        for img in (g, 255 - g):                          # light-on-dark and dark-on-light overlays
            parts.append(pytesseract.image_to_string(img, config="--psm 11"))
    return "\n".join(parts)
