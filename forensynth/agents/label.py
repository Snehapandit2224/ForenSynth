"""Labelling step (§6.3): map pass-A descriptions to the schema's event types. Cheap and
re-runnable alone when the schema changes. Without a model, a fallback matches the schema's own
keywords (data, not code) and otherwise says "other"."""
from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, ConfigDict, Field

from forensynth.agents.base import AgentContext
from forensynth.llm import LLMOutputInvalid, LLMUnavailable
from forensynth.models import Card
from forensynth.prompts import prompt
from forensynth.schemas import CaseSchema
from forensynth.textutil import norm

BATCH = 40


class _Labels(BaseModel):
    model_config = ConfigDict(extra="ignore")
    labels: Dict[str, str] = Field(default_factory=dict)
    roles: Dict[str, Dict[str, str]] = Field(default_factory=dict)


def unmatched_roles(card: Card, schema: CaseSchema) -> Dict[str, str]:
    """Stated role phrases on this card that no schema alias matches: these go to the model."""
    return {m: r for m, r in sorted(card.described_roles.items()) if schema.role_of(r) is None}


def keyword_label(card: Card, schema: CaseSchema) -> str:
    text = norm(card.description + " " + (card.grounding.quote or ""))
    best, best_hits = "other", 0
    for et in schema.event_types:
        hits = sum(1 for k in et.keywords if norm(k) in text)
        if hits > best_hits:
            best, best_hits = et.name, hits
    return best


def run_label(ctx: AgentContext, cards: List[Card], schema: CaseSchema) -> List[str]:
    """Sets card.event_type in place. Returns notes."""
    notes: List[str] = []
    allowed = set(schema.type_names())
    pv, system = prompt("label")
    types = "\n".join(f"- {e.name}: {e.definition}" for e in schema.event_types)
    role_names = {r.name for r in schema.roles}
    role_list = "\n".join(f"- {r.name}: {r.description}" for r in schema.roles)
    for c in cards:
        c.mapped_roles = {}                    # re-labelling (a new schema) re-reads the roles too
    todo = [c for c in cards if c.speech_act not in ("question",)]
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        user = f"Event types:\n{types}\n- other\n- out_of_scope\n\nCards:\n" + "\n".join(
            f"{c.card_id}: {c.description}" for c in batch)
        to_map = {c.card_id: unmatched_roles(c, schema) for c in batch if role_names and unmatched_roles(c, schema)}
        if to_map:
            user += f"\n\nRoles:\n{role_list}\n\nStated roles to map:\n" + "\n".join(
                f"{cid} | {m}: {phrase!r}" for cid, ph in sorted(to_map.items()) for m, phrase in ph.items())
        labels: Dict[str, str] = {}
        mapped: Dict[str, Dict[str, str]] = {}
        try:
            res = ctx.llm.call("label", pv, system, user, script_key=schema.id, schema=_Labels)
            parsed = _Labels.model_validate(res.data)
            labels, mapped = parsed.labels, parsed.roles
        except (LLMUnavailable, LLMOutputInvalid) as e:
            notes.append(f"labelling model unavailable ({e}): schema keyword fallback used")
        for c in batch:
            for m in to_map.get(c.card_id, {}):
                role = (mapped.get(c.card_id) or {}).get(m)
                if role in role_names:            # the checker: only roles the schema defines
                    c.mapped_roles[m] = role
                elif role not in (None, "none"):
                    notes.append(f"{c.card_id}: role {role!r} for {m!r} not in schema: left unmapped")
            lab = labels.get(c.card_id)
            if lab not in allowed:
                if lab is not None:
                    notes.append(f"{c.card_id}: label {lab!r} not in schema: keyword fallback")
                lab = keyword_label(c, schema)
            c.event_type = lab
    for c in cards:
        if c.event_type is None:
            c.event_type = "other"
    return notes
