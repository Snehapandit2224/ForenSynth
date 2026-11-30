"""Case Brief agent (§6.2): reads the first report first (or skims all evidence) and produces
the case schema, watch-lists and claims to test. Everything filled in cites its sentence;
unquoted items are marked general_knowledge. First-report claims are tested, never trusted.

Ablation `case_brief` off, or no model: the schema is chosen by a fixed rule (the manifest's
domain_hint, else the first library schema by id) and there are no watch-lists or claims.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from forensynth.agents.base import AgentContext
from forensynth.agents.text import read_document
from forensynth.llm import LLMOutputInvalid, LLMUnavailable, wrap
from forensynth.models import Finding
from forensynth.prompts import prompt
from forensynth.schemas import CaseSchema, EventType, load_library
from forensynth.textutil import verify_quote

MAX_ADDED_TYPES = 3
SKIM_CHARS = 1500


class FilledItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    field: str
    value: str
    quote: Optional[str] = None
    general_knowledge: bool = False


class ClaimToTest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    claim: str
    quote: Optional[str] = None
    source_id: Optional[str] = None
    general_knowledge: bool = False


class CaseBrief(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_: CaseSchema = Field(alias="schema")
    status: str                         # library | generated | fixed_rule
    first_report_ids: List[str] = Field(default_factory=list)
    filled: List[FilledItem] = Field(default_factory=list)
    watch_lists: Dict[str, List[str]] = Field(default_factory=lambda: {"video": [], "audio": []})
    claims_to_test: List[ClaimToTest] = Field(default_factory=list)
    time_window: Optional[Tuple[str, str]] = None
    notes: List[str] = Field(default_factory=list)


class _Added(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    definition: str
    keywords: List[str] = Field(default_factory=list)


class _BriefReply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_id: str
    added_event_types: List[_Added] = Field(default_factory=list)
    filled: List[FilledItem] = Field(default_factory=list)
    time_window: Optional[Dict[str, Optional[str]]] = None
    watch_lists: Dict[str, List[str]] = Field(default_factory=dict)
    claims_to_test: List[ClaimToTest] = Field(default_factory=list)
    draft_schema: Optional[dict] = None


def fixed_rule_brief(ctx: AgentContext, library: Dict[str, CaseSchema], reason: str) -> CaseBrief:
    hint = ctx.bundle.manifest.domain_hint
    sid = hint if hint in library else sorted(library)[0]
    schema = library[sid].model_copy(update={"status": "fixed_rule"})
    first = [s for s, src in ctx.sources.items() if src.kind == "first_report"]
    return CaseBrief(schema=schema, status="fixed_rule", first_report_ids=first,
                     notes=[f"schema {sid} chosen by fixed rule: {reason}"])


def run_case_brief(ctx: AgentContext, library: Optional[Dict[str, CaseSchema]] = None):
    library = library or load_library()
    findings: List[Finding] = []
    if not ctx.cfg.on("case_brief"):
        return fixed_rule_brief(ctx, library, "case_brief ablation off"), findings
    first = [sid for sid, s in sorted(ctx.sources.items()) if s.kind == "first_report"]
    texts: Dict[str, str] = {}
    if first:
        for sid in first:
            texts[sid] = read_document(ctx.bundle.root / ctx.sources[sid].path)[0]
        mode = "first report"
    else:
        for sid, s in sorted(ctx.sources.items()):
            if s.kind not in ("video", "audio"):
                texts[sid] = read_document(ctx.bundle.root / s.path)[0][:SKIM_CHARS]
        mode = "skim of all text evidence (no first report)"
    if not texts:
        return fixed_rule_brief(ctx, library, "no text evidence to read"), findings

    catalogue = "\n".join(f"- {s.id}: {s.title}. Event types: {', '.join(e.name for e in s.event_types)}"
                          for s in library.values())
    pv, system = prompt("case_brief")
    user = (f"Reading: {mode}.\nSchema library:\n{catalogue}\n\n"
            + "\n\n".join(wrap(sid, t) for sid, t in texts.items()))
    try:
        res = ctx.llm.call("case_brief", pv, system, user, kind="reasoning",
                           script_key="|".join(ctx.sources[s].sha256 for s in sorted(texts)), schema=_BriefReply)
    except (LLMUnavailable, LLMOutputInvalid) as e:
        return fixed_rule_brief(ctx, library, f"no model: {e}"), findings
    reply = _BriefReply.model_validate(res.data)
    all_text = "\n".join(texts.values())

    if reply.schema_id in library:
        schema = library[reply.schema_id].model_copy(deep=True)
        status = "library"
    elif reply.draft_schema:
        try:
            schema = CaseSchema.model_validate({**reply.draft_schema, "status": "generated"})
            status = "generated"
        except Exception as e:
            brief = fixed_rule_brief(ctx, library, f"draft schema invalid: {e}")
            return brief, findings
    else:
        return fixed_rule_brief(ctx, library, f"model chose {reply.schema_id!r}, not in library"), findings

    existing = {e.name for e in schema.event_types}
    for a in reply.added_event_types[:MAX_ADDED_TYPES]:
        if a.name not in existing:
            schema.event_types.append(EventType(name=a.name, definition=a.definition, keywords=a.keywords, added=True))
    if len(reply.added_event_types) > MAX_ADDED_TYPES:
        schema_note = f"model proposed {len(reply.added_event_types)} extra event types; kept {MAX_ADDED_TYPES}"
    else:
        schema_note = ""

    filled = [f.model_copy(update={"general_knowledge": not verify_quote(f.quote, all_text)}) for f in reply.filled]
    claims = []
    for c in reply.claims_to_test:
        src = next((sid for sid, t in texts.items() if verify_quote(c.quote, t)), None)
        claims.append(c.model_copy(update={"source_id": src, "general_knowledge": src is None}))
    window = None
    if reply.time_window and reply.time_window.get("lo_iso") and reply.time_window.get("hi_iso"):
        window = (reply.time_window["lo_iso"], reply.time_window["hi_iso"])
    watch = {k: [w for w in reply.watch_lists.get(k, []) if w][:20] for k in ("video", "audio")}
    if not ctx.cfg.on("pass_b"):
        watch = {"video": [], "audio": []}
    notes = [f"brief from {mode}"] + ([schema_note] if schema_note else [])
    return CaseBrief(schema=schema, status=status, first_report_ids=first, filled=filled, watch_lists=watch,
                     claims_to_test=claims, time_window=window, notes=notes), findings
