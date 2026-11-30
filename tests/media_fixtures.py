"""Tiny generated media for tests: placeholder content, no real people."""
from __future__ import annotations

import io
import struct
import wave
from pathlib import Path
from typing import Optional


def make_video(path: Path, seconds: float = 3.0, fps: float = 10.0, size=(160, 120), shade: int = 60,
               drop: Optional[tuple] = None) -> Path:
    """A short MP4 with a moving square whose height depends on `shade`, so different shades
    give different footage (the fingerprint ignores brightness). `drop=(a, b)` skips frames."""
    import cv2
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = int(seconds * fps)
    for i in range(n):
        t = i / fps
        if drop and drop[0] <= t < drop[1]:
            continue
        frame = np.full((size[1], size[0], 3), shade, dtype=np.uint8)
        x = int((i * 7) % (size[0] - 20))
        y = 10 + (shade * 7) % (size[1] - 40)
        frame[y:y + 20, x:x + 20] = (255, 255, 255)
        frame[: (shade % 5) * 10 + 5, :] = 0
        w.write(frame)
    w.release()
    return path


def make_wav(path: Path, seconds: float = 2.0, rate: int = 16000, freq: float = 220.0) -> Path:
    import math
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / rate)))
                          for i in range(int(seconds * rate)))
        w.writeframes(frames)
    return path
