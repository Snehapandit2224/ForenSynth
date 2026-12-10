"""Shared helpers: config, N/A-aware metrics, time, text and the local similarity model."""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).parent
NA = None                      # an unavailable metric is None (shown as N/A), never 0


def load_config(path: Optional[str] = None) -> dict:
    cfg = json.loads(Path(path or ROOT / "config.json").read_text(encoding="utf-8"))
    cfg["_hash"] = sha({k: v for k, v in cfg.items() if not k.startswith("_")})
    return cfg


def sha(obj) -> str:
    data = obj if isinstance(obj, (bytes, str)) else json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()[:16]


def ratio(num: float, den: float):
    return NA if not den else round(num / den, 4)


def f1(p, r):
    if p is None or r is None:
        return NA
    return round(2 * p * r / (p + r), 4) if (p + r) else 0.0


def prf(tp: float, n_pred: float, n_gold: float) -> dict:
    p, r = ratio(tp, n_pred), ratio(tp, n_gold)
    return {"precision": p, "recall": r, "f1": f1(p, r), "tp": tp, "predicted": n_pred, "gold": n_gold}


# ── time ────────────────────────────────────────────────────────────────────
_TZ = re.compile(r"([+-])(\d{2}):?(\d{2})$")


def tz_of(text: Optional[str]):
    m = _TZ.search(text or "")
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))


def parse_time(value, case_tz=None) -> Optional[datetime]:
    """A naive datetime in the case's local time. An aware time is converted to case_tz first."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, case_tz or timezone.utc).replace(tzinfo=None)
    s = str(value).strip().replace(" ", "T", 1).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(case_tz).replace(tzinfo=None) if case_tz else dt.replace(tzinfo=None)
    return dt


def precision_of(text: Optional[str]) -> Optional[float]:
    """Seconds of precision a written time carries: 1 with seconds, 60 with minutes only."""
    if not text:
        return None
    t = str(text)
    if re.search(r"T?\d{2}:\d{2}:\d{2}", t):
        return 1.0
    if re.search(r"T?\d{2}:\d{2}", t):
        return 60.0
    return 86400.0


def seconds(a: datetime, b: datetime) -> float:
    return (a - b).total_seconds()


# ── text ────────────────────────────────────────────────────────────────────
NEGATION = re.compile(r"\b(not|never|no|didn't|did not|wasn't|was not|denies|denied|without|nobody|none)\b", re.I)


def norm(text: str) -> str:
    t = str(text or "").lower().replace("₹", "rs ").replace("rs.", "rs ")
    t = re.sub(r"(?<=\d)[\s,](?=\d)", "", t)            # 2,40,000 -> 240000; +91 97411 58264 -> +919741158264
    return re.sub(r"\s+", " ", re.sub(r"[^\w:+./-]", " ", t)).strip()


def tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", norm(text)) if len(w) > 2 or w.isdigit()}


def overlap(a: Iterable, b: Iterable):
    """|a ∩ b| / |b|, None when b is empty (nothing to compare)."""
    a, b = set(a), set(b)
    return None if not b else len(a & b) / len(b)


def negated(text: str) -> bool:
    return bool(NEGATION.search(str(text or "")))


# ── similarity ──────────────────────────────────────────────────────────────
class Similarity:
    """Cosine similarity of sentence embeddings (MiniLM, local files only: no download, no API).
    `backend="tokens"` is a deterministic word-overlap stand-in for tests; a report records which was used."""

    def __init__(self, backend: str = "minilm", model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.backend, self.model_name, self._model, self._cache = backend, model, None, {}

    def _embed(self, texts: list[str]):
        if self._model is None:
            import os
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if todo:
            for t, v in zip(todo, self._model.encode(todo, normalize_embeddings=True, show_progress_bar=False)):
                self._cache[t] = v
        return [self._cache[t] for t in texts]

    @staticmethod
    def prepare(text: str) -> str:
        """Identifiers read as words: MOTION_FRONT_PATH -> motion front path (log codes and device names)."""
        t = re.sub(r"(?<=[A-Za-z])_(?=[A-Za-z0-9])|(?<=[0-9])_(?=[A-Za-z])", " ", str(text))
        return re.sub(r"[A-Z][A-Z0-9]{2,}", lambda m: m.group(0).lower(), t)

    def pair(self, a: str, b: str) -> float:
        return self.matrix([a], [b])[0][0]

    def matrix(self, xs: list[str], ys: list[str]) -> list[list[float]]:
        if not xs or not ys:
            return [[0.0] * len(ys) for _ in xs]
        if self.backend == "tokens":
            def j(a, b):
                ta, tb = tokens(a), tokens(b)
                return len(ta & tb) / len(ta | tb) if ta | tb else 0.0
            return [[round(j(a, b), 4) for b in ys] for a in xs]
        import numpy as np
        ex = np.array(self._embed([self.prepare(x) for x in xs]))
        ey = np.array(self._embed([self.prepare(y) for y in ys]))
        return np.clip(ex @ ey.T, 0.0, 1.0).round(4).tolist()


def hungarian(score: list[list[float]], minimum: float) -> list[tuple[int, int]]:
    """Best one-to-one pairs with score >= minimum (SciPy); unmatched rows and columns allowed."""
    if not score or not score[0]:
        return []
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    s = np.array(score, dtype=float)
    cost = np.where(s >= minimum, 1.0 - s, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if s[r, c] >= minimum]


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return round(sum(xs) / len(xs), 4) if xs else NA


def canon_label(label: str, synonyms: dict) -> Optional[str]:
    l = str(label or "").strip().lower().replace(" ", "_")
    for canon, words in synonyms.items():
        if l == canon or l in [w.lower().replace(" ", "_") for w in words]:
            return canon
    return l or None
