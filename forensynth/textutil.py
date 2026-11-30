"""Text helpers: quote grounding (ported from v1's verify_quote), number and contact
normalisation, transliteration-tolerant name keys."""
from __future__ import annotations

import re
import unicodedata
from typing import List, Optional

from rapidfuzz import fuzz

QUOTE_MATCH_THRESHOLD = 90

_HONORIFIC = re.compile(r"^(?:smt|sri|shri|shrimati|kum|kumari|mr|mrs|ms|miss|dr|master)\.?\s+", re.I)
_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"[‘’]", "'", t)
    t = re.sub(r"[“”]", '"', t)
    return re.sub(r"\s+", " ", t).strip()


def verify_quote(quote: Optional[str], source: str) -> bool:
    """True if the quote really appears in the source. Parts joined by '...' must each appear."""
    if not quote or not str(quote).strip():
        return False
    s = norm(source)
    parts = [p.strip(" .,;:\"'") for p in re.split(r"\.{3,}|…", norm(str(quote)))]
    parts = [p for p in parts if len(p) >= 3]
    if not parts:
        return False
    return all(p in s or fuzz.partial_ratio(p, s) >= QUOTE_MATCH_THRESHOLD for p in parts)


def quote_overlap(a: Optional[str], b: Optional[str], min_chars: int = 12) -> float:
    """0-100: how well the shorter quote appears inside the longer one (paraphrase-tolerant, order-aware).
    A claim quoted from several sentences still matches a card that quotes one of them."""
    x, y = norm(a or "").strip(" .,;:\"'"), norm(b or "").strip(" .,;:\"'")
    short, long_ = sorted((x, y), key=len)
    if len(short) < min_chars:
        return 100.0 if short and short == long_ else 0.0
    return 100.0 if short in long_ else float(fuzz.partial_ratio(short, long_))


def spoken_digits_to_number(text: str) -> str:
    """'one two three, four five' -> '12345' wherever a run of spoken digits appears; other text
    is kept."""
    words = re.findall(r"[a-z]+|\d+|[^a-z\d]+", (text or "").lower())
    out, run = [], []
    for w in words:
        if w in _DIGIT_WORDS:
            run.append(_DIGIT_WORDS[w])
        elif w.isdigit():
            run.append(w)
        elif run and re.fullmatch(r"[\s,.-]+", w):
            continue
        else:
            if run:
                out.append("".join(run))
                run = []
            out.append(w)
    if run:
        out.append("".join(run))
    return "".join(out)


def normalize_phone(text: str) -> Optional[str]:
    digits = re.sub(r"\D", "", spoken_digits_to_number(text))
    if len(digits) < 7:
        return None
    return digits[-10:]


def normalize_email(text: str) -> Optional[str]:
    m = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text or "")
    return m.group(0).lower() if m else None


def name_key(name: str) -> str:
    """Transliteration-tolerant key: honorifics dropped, accents folded, vowels after the first
    letter and doubled letters removed. 'Radha Rao' and 'Raadha Rau' share a key."""
    n = _HONORIFIC.sub("", norm(name))
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode()
    tokens = []
    for tok in re.findall(r"[a-z]+", n):
        head, tail = tok[0], re.sub(r"[aeiouyh]", "", tok[1:])
        tok = head + re.sub(r"(.)\1+", r"\1", tail)
        tokens.append(tok)
    return " ".join(tokens)


def chunk_text(text: str, max_chars: int, overlap: int = 400) -> List[str]:
    """Split long text into chunks of at most `max_chars`, breaking at paragraph or line ends
    where possible, each chunk repeating the last `overlap` characters of the previous one so a
    sentence on a boundary is seen whole. Short text comes back as one chunk."""
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(". "))
            if cut > max_chars // 2:
                end = start + cut + 1
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", norm(text))
