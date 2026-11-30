"""Showrunner (§6.7): decides what happens next, inside guards it cannot override.

The planner LLM sees findings, constraint history and budget, never a score. Its choice is
validated against the action whitelist and each action's precondition; anything invalid falls
back to the rule table, which is also the `planner` ablation. Guards: round cap, budget,
convergence, recurrence, flip detection, findings that always go to a human.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from forensynth.agents.base import AgentContext
from forensynth.critique import HUMAN_KINDS, CritiqueResult
from forensynth.llm import LLMOutputInvalid, LLMUnavailable
from forensynth.models import Constraint
from forensynth.prompts import prompt
from forensynth.timeline.build import TimelineResult

ACTIONS = ("rerun_er", "rerun_timeline", "relook", "revise_schema", "human_review", "finish")


class Decision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    action: str
    targets: List[str] = Field(default_factory=list)
    question: Optional[str] = None
    reason: str = ""
    origin: str = "rule"              # planner | rule | guard


class _Plan(BaseModel):
    model_config = ConfigDict(extra="ignore")
    action: str
    target: List[str] = Field(default_factory=list)
    question: Optional[str] = None
    reason: str = ""


@dataclass
class LoopState:
    round: int = 0
    history: List[Decision] = field(default_factory=list)
    signatures: List[Tuple[str, ...]] = field(default_factory=list)
    constraints: List[Constraint] = field(default_factory=list)
    schema_revised: bool = False
    relooked: List[str] = field(default_factory=list)


def _signature(cr: CritiqueResult) -> Tuple[str, ...]:
    return tuple(sorted(f"{f.kind}:{','.join(f.evidence_ids)}" for f in cr.findings if f.severity != "minor"))


def preconditions(action: str, targets: Sequence[str], cr: CritiqueResult, tl: TimelineResult,
                  state: LoopState, other_ratio: float, budget_left: int) -> Optional[str]:
    """None if the action may run now, else why not."""
    if action not in ACTIONS:
        return "not an allowed action"
    if action == "rerun_er":
        return None if cr.reexamine_pairs or any(c.kind in ("must_not_merge", "reexamine_pair") for c in state.constraints) \
            else "no re-examine pairs or identity constraints"
    if action == "rerun_timeline":
        link_keys = {f"{d['a']}|{d['b']}" for d in tl.links}
        if not targets or any(t not in link_keys for t in targets):
            return "targets must be existing same-moment links 'a|b'"
        return None
    if action == "relook":
        if budget_left <= 0:
            return "no model budget left"
        if not targets:
            return "relook needs a source id"
        return None
    if action == "revise_schema":
        return None if (other_ratio > 0.4 and not state.schema_revised) else "schema fits, or already revised"
    if action == "human_review":
        return None if (cr.blocking or tl.review_questions) else "nothing needs a person"
    return None


def rule_table(cr: CritiqueResult, tl: TimelineResult, state: LoopState, other_ratio: float) -> Decision:
    if any(f.kind in HUMAN_KINDS for f in cr.findings) or tl.review_questions:
        return Decision(action="human_review", reason="a finding only a person can settle")
    if other_ratio > 0.4 and not state.schema_revised:
        return Decision(action="revise_schema", reason=f"{other_ratio:.0%} of cards fit no event type")
    new_pairs = [p for p in cr.reexamine_pairs
                 if not any(c.kind == "reexamine_pair" and tuple(sorted(c.targets[:2])) == p for c in state.constraints)]
    if new_pairs:
        return Decision(action="rerun_er", targets=[f"{a}|{b}" for a, b in new_pairs],
                        reason="possible identity links on actors of observed events")
    return Decision(action="finish", reason="no blocking findings left")


def decide(ctx: AgentContext, cr: CritiqueResult, tl: TimelineResult, state: LoopState,
           other_ratio: float) -> Decision:
    sig = _signature(cr)
    budget_left = ctx.cfg.llm.budget_calls - ctx.llm.calls_made
    # ---------------- guards (code, cannot be overridden)
    if state.round >= ctx.cfg.thresholds.max_rounds:
        return Decision(action="human_review" if cr.blocking else "finish", origin="guard",
                        reason=f"round cap ({ctx.cfg.thresholds.max_rounds}) reached")
    if state.signatures and sig == state.signatures[-1] and state.history and \
            state.history[-1].action in ("rerun_er", "rerun_timeline", "relook", "revise_schema"):
        return Decision(action="human_review" if cr.blocking else "finish", origin="guard",
                        reason="the last action changed nothing (convergence)")
    if len(state.signatures) >= 2 and sig and sig == state.signatures[-2]:
        return Decision(action="human_review", origin="guard", reason="the same problems came back (recurrence)")
    if not ctx.cfg.on("loop"):
        return Decision(action="human_review" if (cr.blocking or tl.review_questions) else "finish", origin="guard",
                        reason="single pass (loop ablation)")

    choice: Optional[Decision] = None
    if ctx.cfg.on("planner") and ctx.llm.available:
        pv, system = prompt("plan")
        lines = [f"Allowed actions: {', '.join(ACTIONS)}. Round {state.round}. Budget left: {budget_left} calls."]
        lines += [f"- [{f.severity}] {f.kind}: {f.detail} (evidence {f.evidence_ids})" for f in cr.findings]
        lines += [f"Same-moment links: " + ", ".join(f"{d['a']}|{d['b']}" for d in tl.links)]
        lines += [f"Constraints so far: " + ", ".join(f"{c.kind}{c.targets}" for c in state.constraints)]
        try:
            res = ctx.llm.call("plan", pv, system, "\n".join(lines), kind="reasoning", script_key=f"round{state.round}",
                               schema=_Plan)
            p = _Plan.model_validate(res.data)
            why_not = preconditions(p.action, p.target, cr, tl, state, other_ratio, budget_left)
            if why_not is None:
                choice = Decision(action=p.action, targets=p.target, question=p.question, reason=p.reason,
                                  origin="planner")
            else:
                choice = rule_table(cr, tl, state, other_ratio)
                choice.reason = f"planner chose {p.action!r} ({why_not}); rule fallback: {choice.reason}"
        except (LLMUnavailable, LLMOutputInvalid) as e:
            choice = rule_table(cr, tl, state, other_ratio)
            choice.reason = f"planner unavailable ({e}); rule fallback: {choice.reason}"
    if choice is None:
        choice = rule_table(cr, tl, state, other_ratio)
    if _flips(choice, state):
        return Decision(action="human_review", origin="guard", reason="this would undo an earlier decision without "
                        "new evidence (flip)")
    return choice


def _flips(choice: Decision, state: LoopState) -> bool:
    """A dispute on a link the reviewer accepted, or re-examining a pair already ruled apart."""
    accepted = {t for c in state.constraints if c.kind == "accept_hypothesis" for t in c.targets}
    ruled_apart = {"|".join(sorted(c.targets[:2])) for c in state.constraints if c.kind == "must_not_merge"}
    if choice.action == "rerun_timeline" and accepted & set(choice.targets):
        return True
    if choice.action == "rerun_er" and ruled_apart & {"|".join(sorted(t.split("|"))) for t in choice.targets}:
        return True
    return False


def constraints_for(decision: Decision, case_version: int) -> List[Constraint]:
    """The append-only constraints a decision adds (I7)."""
    if decision.action == "rerun_er":
        return [Constraint(kind="reexamine_pair", targets=t.split("|"), origin="planner", case_version=case_version,
                           reason=decision.reason) for t in decision.targets if "|" in t]
    if decision.action == "rerun_timeline":
        return [Constraint(kind="disputed_link", targets=t.split("|"), origin="planner", case_version=case_version,
                           reason=decision.reason) for t in decision.targets if "|" in t]
    return []
