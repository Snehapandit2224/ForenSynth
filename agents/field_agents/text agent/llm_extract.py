"""
ForenSynth - text helpers shared by the text-based field agents (fir_agent.py,
text_agent.py, audio_agent.py): splitting long documents, names, confidences.

The LLM clients and the quote checks are in agents/llm_client.py; they are
imported here as well, so `from llm_extract import GroqJSON` keeps working.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_AGENTS = str(Path(__file__).resolve().parents[2])
if _AGENTS not in sys.path:
    sys.path.insert(0, _AGENTS)

from llm_client import (GROQ_MODEL, OLLAMA_MODEL, GroqJSON, OllamaJSON, parse_json_object,  # noqa: E402,F401
                        ungrounded_words, verify_quote)


def chunk_text(text: str, max_chars: int = 5000, overlap: int = 300) -> list[str]:
    """Split long documents on paragraph boundaries so each LLM call sees a
    coherent passage. Short documents (the common case) come back whole."""
    if len(text) <= max_chars:
        return [text]
    paras = re.split(r"\n\s*\n", text)
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p   # carry a little context across the cut
        else:
            cur = f"{cur}\n\n{p}" if cur else p
        while len(cur) > max_chars:             # a single giant paragraph
            chunks.append(cur[:max_chars])
            cur = cur[max_chars - overlap:]
    if cur.strip():
        chunks.append(cur)
    return chunks


_HONORIFIC = re.compile(r"^(?:smt|sri|shri|shrimati|kum|kumari|mr|mrs|ms|miss|dr|master)\.?\s+", re.IGNORECASE)


def strip_honorific(name: str | None) -> str | None:
    """'Smt. Kavitha Raghunath' -> 'Kavitha Raghunath' - ER's alias
    normalisation is literal, so titles would otherwise split one person
    into two entities across documents."""
    if not name:
        return name
    prev, name = None, str(name).strip()
    while prev != name:
        prev, name = name, _HONORIFIC.sub("", name).strip()
    return name or prev


def clamp_conf(value, default: float = 0.5) -> float:
    try:
        return round(max(0.0, min(1.0, float(value))), 3)
    except (TypeError, ValueError):
        return default
