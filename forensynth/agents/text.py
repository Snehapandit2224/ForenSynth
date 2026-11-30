"""Text agent, pass A (§6.3): documents in, observation cards out.

The model sees only the document: no schema, no first report, no watch-list. Code then
re-derives everything that can be checked: quotes must exist in the source, placeholder names
are made unique per card, machine-log codes are never actors, basis follows the source kind,
"nobody saw" is a claim about witnesses, and "just now" is placed before the report time.
"""
from __future__ import annotations

import email.utils
import json
import re
from typing import Dict, List, Optional, Tuple

from forensynth import times
from forensynth.agents.base import (PARTS, PLACEHOLDERS, SPEECH_ACTS, AgentContext, AgentOutput, LLMCards,
                                    card_id, failure, point_range, stated_roles)
from forensynth.agents.timing import aware, resolve_event_time
from forensynth.llm import LLMOutputInvalid, LLMUnavailable, scan, wrap
from forensynth.models import Card, ExtractorInfo, Finding, Grounding, Participant, Source, TimeRange
from forensynth.prompts import prompt
from forensynth.textutil import chunk_text, norm, normalize_email, normalize_phone, verify_quote

TEXT_KINDS = ("email", "sms", "chat", "statement", "first_report", "machine_log", "other")
_NO_WITNESS = re.compile(r"\b(no one|nobody|no-one)\b[^.?!]{0,30}\b(saw|see|around|there|noticed)\b", re.I)
_LOG_CODE = re.compile(r"^[A-Z0-9_]{2,5}$")
_BASIS_BY_KIND = {"machine_log": "observed", "first_report": "claimed"}


def read_document(path) -> Tuple[str, Dict[str, str]]:
    """Text plus header fields. JSON exports with a "text" field are unwrapped; From/To/Date/
    Subject lines at the top are read as headers (they stay in the text too, as in a real export)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    headers: Dict[str, str] = {}
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                for k in ("from", "to", "subject", "author"):
                    if obj.get(k):
                        headers[k] = str(obj[k])
                if obj.get("timestamp") or obj.get("date"):
                    headers["date"] = str(obj.get("timestamp") or obj.get("date"))
                raw = obj["text"]
        except json.JSONDecodeError:
            pass
    for line in raw.splitlines()[:12]:
        m = re.match(r"^(From|To|Date|Subject|Sent)\s*:\s*(.+)$", line.strip(), re.I)
        if m:
            headers.setdefault(m.group(1).lower(), m.group(2).strip())
    return raw, headers


def report_time_of(headers: Dict[str, str], src: Source, tz: str) -> Optional[TimeRange]:
    stamp = headers.get("date") or headers.get("sent") or src.meta.get("report_time")
    dt = None
    if stamp:
        dt = times.parse_datetime(str(stamp), tz)
        if dt is None:
            try:
                dt = email.utils.parsedate_to_datetime(str(stamp))
            except (TypeError, ValueError):
                dt = None
    dt = aware(dt, tz)
    if dt is None:
        return None
    return point_range(dt, 1.0, "explicit", src.recorder_id, text=str(stamp))


def run_text(ctx: AgentContext, source_ids: List[str]) -> AgentOutput:
    """Short documents (SMS, chat messages, short emails) are read several to a call, matched back by
    source key; a document the batched reply leaves out is read on its own. Long documents are read in
    overlapping parts, one call each."""
    out = AgentOutput()
    pv, system = prompt("text.describe")
    th = ctx.cfg.thresholds
    docs = {}
    for sid in source_ids:
        src = ctx.sources[sid]
        text, headers = read_document(ctx.bundle.root / src.path)
        injection = scan(text)
        if injection:
            out.findings.append(Finding(finding_id=f"inject:{sid}", kind="possible_injection", severity="major",
                                        evidence_ids=[sid], detail=f"instruction-like text in evidence: {injection}",
                                        raised_by="text_agent"))
        docs[sid] = (src, text, headers, injection)

    def item(sid: str, chunk: str, part: str = "") -> str:
        src, _, headers, _ = docs[sid]
        return f"Evidence kind: {src.kind}.{part} Headers: {json.dumps(headers, ensure_ascii=False)}\n" + wrap(sid, chunk)

    short = sorted(sid for sid, (_, text, _, _) in docs.items() if len(text) <= th.short_text_chars)
    batched: Dict[str, object] = {}
    if len(short) > 1 and ctx.llm.available:
        key_of = {docs[sid][0].sha256: sid for sid in short}
        results: Dict[str, object] = {}
        ctx.llm.call_batch("text.describe", pv, system,
                           "Each numbered item is a SEPARATE document. Extract its cards from that document only; "
                           "every quote must come from that same document.",
                           [(k, item(sid, docs[sid][1])) for k, sid in key_of.items()],
                           item_schema=LLMCards, max_chars=th.chunk_chars, results=results)
        batched = {key_of[k]: r for k, r in results.items()}
        if batched:
            out.notes.append(f"{len(batched)} short document(s) read in batches")

    for sid in source_ids:
        src, text, headers, injection = docs[sid]
        rt = report_time_of(headers, src, ctx.tz)
        author = normalize_email(headers.get("from", "")) or headers.get("author") or headers.get("from")
        chunks = [text] if sid in batched else chunk_text(text, th.chunk_chars, th.chunk_overlap_chars)
        n, kept, seen = 0, 0, set()
        for ci, chunk in enumerate(chunks):
            res = batched.get(sid) if ci == 0 else None
            if res is None:
                part = f" Part {ci + 1} of {len(chunks)} of a long document." if len(chunks) > 1 else ""
                try:
                    res = ctx.llm.call("text.describe", pv, system, item(sid, chunk, part), schema=LLMCards,
                                       script_key=src.sha256 if ci == 0 else f"{src.sha256}#c{ci}")
                except (LLMUnavailable, LLMOutputInvalid) as e:
                    f = failure(sid, "text_agent", e)
                    if len(chunks) > 1:
                        f = f.model_copy(update={"finding_id": f"{f.finding_id}#c{ci}",
                                                 "detail": f"part {ci + 1} of {len(chunks)}: {f.detail}"})
                    out.findings.append(f)
                    continue
            for raw in LLMCards.model_validate(res.data).cards:
                n += 1
                if not verify_quote(raw.quote, text):       # checked against THIS document, batched or not
                    out.notes.append(f"{sid}: dropped a card whose quote is not in the document: {raw.quote!r}")
                    continue
                key = (norm(raw.quote or ""), norm(raw.description))
                if key in seen:                       # repeated in the overlap between two parts
                    continue
                seen.add(key)
                out.cards.append(_to_card(ctx, src, card_id(sid, n), raw, rt, author, res, injection, text))
                kept += 1
        out.notes.append(f"{sid}: {kept} card(s)" + (f" from {len(chunks)} parts" if len(chunks) > 1 else ""))
    return out


def _mention(name: Optional[str], cid: str, kind: str) -> str:
    n = (name or "").strip()
    if n.lower() in PLACEHOLDERS or (kind == "machine_log" and _LOG_CODE.match(n)):
        return f"unknown#{cid}"
    return n


def _to_card(ctx, src: Source, cid: str, raw, rt, author, res, injection, text: str = "") -> Card:
    th = ctx.cfg.thresholds
    speech = raw.speech_act if raw.speech_act in SPEECH_ACTS else "asserted"
    if _NO_WITNESS.search(raw.quote or "") or _NO_WITNESS.search(raw.description):
        speech = "claim_about_witnesses"
    machine = src.recorder_id if src.kind == "machine_log" else None
    event_time = resolve_event_time(raw, report_time=rt, machine_recorder=machine, th=th, tz=ctx.tz,
                                    window=ctx.bundle.case_window)
    cues = {k: v for k, v in raw.identity_cues.items() if v}
    if "phone" in cues:
        cues["phone"] = normalize_phone(cues["phone"]) or cues["phone"]
    if "email" in cues:
        cues["email"] = normalize_email(cues["email"]) or cues["email"]
    participants = [Participant(mention=_mention(p.mention, cid, src.kind),
                                part=p.part if p.part in PARTS else "described") for p in raw.participants]
    mention = _mention(raw.mention, cid, src.kind)
    if author and mention.lower() in ("i", "me", "the writer", "the author", "sender"):
        mention = author

    def rename(m: str) -> str:
        if m == raw.mention:
            return mention
        return _mention(m, cid, src.kind)
    roles = stated_roles(raw.described_roles, text, rename)
    if author and not any(p.part == "author" for p in participants):
        participants.append(Participant(mention=author, part="author"))
    return Card(card_id=cid, source_id=src.source_id, mention=mention, participants=participants,
                speech_act=speech, quoted_by=raw.quoted_by, description=raw.description,
                count=raw.count, event_time=event_time, report_time=rt, location_id=src.location_id,
                basis=_BASIS_BY_KIND.get(src.kind, "reported"), identity_cues=cues,
                grounding=Grounding(quote=raw.quote),
                extractor=ExtractorInfo(agent="text_agent", model_id=res.model_id, prompt_version=res.prompt_version,
                                        call_hash=res.call_hash),
                flags=["possible_injection"] if injection else [], described_roles=roles)
