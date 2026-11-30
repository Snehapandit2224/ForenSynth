"""The pipeline's stages, run as a LangGraph graph (§3, §7).

locker -> case_brief -> extract -> label -> checklist -> er -> timeline -> critique -> showrunner
  showrunner -> er | timeline | relook | revise_schema | human_review | finalize
finalize -> report (timeline, report, scene, trace, run manifest)

Heavy results live on the Pipeline session and in the run store; the graph state only routes.
Human review pauses the graph (LangGraph interrupt) when `pause_for_review` is on; otherwise
questions are listed as unresolved. Answers given later are re-applied by re-running with the
answer file: cached model responses make the re-run cheap and identical (I8).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from forensynth import __version__, SCHEMA_VERSION
from forensynth.agents.audio import run_audio
from forensynth.agents.base import AgentContext, AgentOutput
from forensynth.agents.case_brief import CaseBrief, run_case_brief
from forensynth.agents.checklist import run_checklist
from forensynth.agents.label import keyword_label, run_label
from forensynth.agents.text import TEXT_KINDS, run_text
from forensynth.agents.video import run_video
from forensynth.config import Config
from forensynth.critique import CritiqueResult, critique
from forensynth.er.resolver import ERResult, resolve
from forensynth.llm import LLMClient
from forensynth.locker import Locker, LockerResult
from forensynth.manifest import load_bundle
from forensynth.models import Constraint, Finding, ReviewQuestion
from forensynth.prompts import PROMPTS
from forensynth.report import build_facts, known_evidence_ids, render, scene_svg
from forensynth.schemas import load_library
from forensynth.showrunner import Decision, LoopState, constraints_for, decide
from forensynth.store import RunStore
from forensynth.timeline.build import TimelineResult, build_timeline


class GraphState(TypedDict, total=False):
    run_id: str
    next: str


@dataclass
class Pipeline:
    cfg: Config
    bundle_path: Path
    answers: List[Dict[str, Any]] = field(default_factory=list)    # reviewer answers (re-applied on re-runs)
    store: Optional[RunStore] = None
    run_id: str = ""
    lk: Optional[LockerResult] = None
    ctx: Optional[AgentContext] = None
    brief: Optional[CaseBrief] = None
    extracted: AgentOutput = field(default_factory=AgentOutput)
    er: Optional[ERResult] = None
    tl: Optional[TimelineResult] = None
    cr: Optional[CritiqueResult] = None
    loop: LoopState = field(default_factory=LoopState)
    decision: Optional[Decision] = None
    questions: List[ReviewQuestion] = field(default_factory=list)
    out_dir: Optional[Path] = None
    log: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ helpers
    def _save(self, stage: str, payload: Any) -> None:
        self.store.put(self.run_id, self.loop.round, stage, payload)

    def _upstream_findings(self) -> List[Finding]:
        return list(self.lk.findings) + list(self.extracted.findings)

    @property
    def cards(self):
        return self.extracted.cards

    # ------------------------------------------------------------------ stages
    def locker(self) -> None:
        bundle = load_bundle(self.bundle_path)
        runs = Path(self.cfg.runs_dir)
        locker = Locker(runs / "forensynth.sqlite")
        self.lk = locker.register(bundle)
        cfg_hash = hashlib.sha256(self.cfg.model_dump_json().encode()).hexdigest()[:8]
        self.store = RunStore(runs / "forensynth.sqlite")
        self.run_id = self.store.fresh_run_id(f"{self.lk.case_id}-v{self.lk.version}-{cfg_hash}")
        self.store.start_run(self.run_id, self.lk.case_id, self.lk.version, bundle.manifest.model_dump(mode="json"))
        self.ctx = AgentContext(cfg=self.cfg, llm=LLMClient(self.cfg.llm), bundle=bundle, sources=self.lk.sources,
                                recorders=self.lk.recorders)
        for a in self.answers:                         # reviewer answers from earlier runs
            self.loop.constraints.append(Constraint.model_validate(a["constraint"]))
        self.out_dir = runs / self.lk.case_id / self.run_id
        self._save("locker", {"sources": {k: v.model_dump(mode="json") for k, v in self.lk.sources.items()},
                              "notes": self.lk.notes, "findings": [f.model_dump(mode="json") for f in self.lk.findings]})
        self.log.append(f"locker: {len(self.lk.sources)} sources, case version {self.lk.version}")

    def case_brief(self) -> None:
        self.brief, findings = run_case_brief(self.ctx, load_library())
        self.ctx.brief = self.brief
        self.extracted.findings += findings
        self._save("case_brief", self.brief.model_dump(mode="json", by_alias=True))
        self.log.append(f"case brief: schema {self.brief.schema_.id} ({self.brief.status})")

    def extract(self) -> None:
        by_kind: Dict[str, List[str]] = {}
        for sid, s in sorted(self.lk.sources.items()):
            by_kind.setdefault("text" if s.kind in TEXT_KINDS else s.kind, []).append(sid)
        out = AgentOutput()
        for modality, fn in (("text", run_text), ("audio", run_audio), ("video", run_video)):
            ids = by_kind.get(modality, [])
            if not ids:
                continue
            if not self.cfg.on(f"modality.{modality}"):
                out.notes.append(f"{modality} evidence not loaded (ablation)")
                continue
            out.extend(fn(self.ctx, ids))
        self.extracted = out.extend(AgentOutput(findings=self.extracted.findings))
        self._save("extract", {"cards": [c.model_dump(mode="json", by_alias=True) for c in self.cards],
                               "notes": out.notes})
        self.log.append(f"extract: {len(self.cards)} cards")

    def label(self) -> None:
        notes = run_label(self.ctx, self.cards, self.brief.schema_)
        self._save("label", {c.card_id: c.event_type for c in self.cards})
        self.extracted.notes += notes

    def checklist(self, only=None) -> None:
        out = run_checklist(self.ctx, self.cards, self.extracted.transcripts, only)
        self.extracted.cards += out.cards
        self.extracted.findings += out.findings
        self.extracted.notes += out.notes
        self._save("checklist", {"cards": [c.model_dump(mode="json", by_alias=True) for c in out.cards]})

    def run_er(self) -> None:
        self.er = resolve(self.ctx, self.cards, self.extracted.voices, self.loop.constraints)
        self._save("er", {"entities": [e.model_dump(mode="json") for e in self.er.entities],
                          "links": [lk.model_dump(mode="json") for lk in self.er.links]})

    def run_timeline(self) -> None:
        self.tl = build_timeline(self.ctx, self.cards, self.er, self.brief.schema_, self.loop.constraints, self.brief)
        self._save("timeline", self.tl.model_dump(mode="json", exclude={"graph"}))

    def run_critique(self) -> None:
        self.cr = critique(self.ctx, self.cards, self.er, self.tl, self.brief.schema_, self._upstream_findings(),
                           self.extracted.people_counts)
        self._save("critique", [f.model_dump(mode="json") for f in self.cr.findings])

    def showrunner(self) -> str:
        n = len([c for c in self.cards if c.absent is None])
        other_ratio = (sum(1 for c in self.cards if c.event_type == "other" and c.absent is None) / n) if n else 0.0
        self.decision = decide(self.ctx, self.cr, self.tl, self.loop, other_ratio)
        self.loop.signatures.append(tuple(sorted(f"{f.kind}:{','.join(f.evidence_ids)}"
                                                 for f in self.cr.findings if f.severity != "minor")))
        self.loop.history.append(self.decision)
        self.loop.constraints += constraints_for(self.decision, self.lk.version)
        self._save("showrunner", self.decision.model_dump(mode="json"))
        self.log.append(f"round {self.loop.round}: {self.decision.action} ({self.decision.origin}): {self.decision.reason}")
        self.loop.round += 1
        return self.decision.action

    def relook(self) -> None:
        """Ask the field agent one specific question about one source, as a checklist item."""
        targets = [t for t in self.decision.targets if t in self.lk.sources]
        asked = sorted(t for t in targets if self.lk.sources[t].kind in ("video", "audio"))
        if self.decision.question and asked and self.brief:
            self.checklist(only={t: [self.decision.question] for t in asked})   # only these sources, only this question
        self.loop.relooked += targets

    def revise_schema(self) -> None:
        """Pick the library schema whose event types fit the most cards (schema data only)."""
        lib = load_library()
        def misses(s):
            return sum(1 for c in self.cards if c.absent is None and keyword_label(c, s) == "other")
        best = min(sorted(lib.values(), key=lambda s: s.id), key=misses)
        if best.id != self.brief.schema_.id:
            self.brief = self.brief.model_copy(update={"schema_": best, "notes": self.brief.notes +
                                                       [f"schema revised to {best.id} by the Showrunner"]})
            self.ctx.brief = self.brief
        self.loop.schema_revised = True
        self.label()

    def human_review(self, answer: Optional[Dict[str, Any]] = None) -> str:
        qs = list(self.tl.review_questions)
        for f in self.cr.blocking:
            if f.kind != "unresolved_explanations":
                qs.append(ReviewQuestion(question_id=f"Q-{f.finding_id}", question=f"How should this be resolved? {f.detail}",
                                         evidence_ids=f.evidence_ids, options=[], reason=f.kind))
        self.questions = qs
        if answer:
            q = next((q for q in qs if q.question_id == answer["question_id"]), None)
            opt = next((o for o in (q.options if q else []) if o.label == answer["option"]), None)
            if opt and opt.constraint:
                c = opt.constraint
                self.loop.constraints.append(c)
                q.answer, q.answered_by, q.reasoning = answer["option"], answer.get("by"), answer.get("reason")
                self.answers.append({"question_id": q.question_id, "option": opt.label, "by": answer.get("by"),
                                     "reason": answer.get("reason"), "constraint": c.model_dump(mode="json")})
                return "timeline" if c.kind in ("accept_hypothesis", "disputed_link") else "er"
        return "finalize"

    def finalize(self) -> Path:
        out = self.out_dir
        out.mkdir(parents=True, exist_ok=True)
        if not self.questions and self.tl.review_questions:
            self.questions = list(self.tl.review_questions)
        llm_trace = self.ctx.all_traces()
        prov = {"case version": self.lk.version, "schema": f"{self.brief.schema_.id} ({self.brief.status})",
                "models": ", ".join(sorted({t['model_id'] for t in llm_trace})) or "none",
                "prompt versions": ", ".join(sorted({t['prompt_version'] for t in llm_trace})) or "none",
                "reference clocks": (", ".join(o.recorder_id for o in self.tl.offsets if o.status == "reference") or "none")
                + (" (no network-synced clock: times are relative)" if self.tl.relative_times else ""),
                "loop": "; ".join(f"{d.action} ({d.origin})" for d in self.loop.history),
                "video model": (self.ctx.active_video_llm().model_for("vision")
                                + (f" (fallback: {self.ctx.video_switched})" if self.ctx.video_switched else "")),
                "first-report claims": "tested against other evidence, not trusted"}
        facts = build_facts(self.cards, self.er, self.tl, self.cr, self.questions, prov)
        known = known_evidence_ids(self.cards, list(self.lk.sources))
        rep = render(self.lk.case_id, facts, known)
        (out / "report.md").write_text(rep.markdown, encoding="utf-8")
        _dump(out / "facts.json", [f.__dict__ for f in rep.facts])
        _dump(out / "timeline.json", self.tl.model_dump(mode="json"))
        _dump(out / "cards.json", [c.model_dump(mode="json", by_alias=True) for c in self.cards])
        _dump(out / "entities.json", {"entities": [e.model_dump(mode="json") for e in self.er.entities],
                                      "links": [lk.model_dump(mode="json") for lk in self.er.links]})
        _dump(out / "findings.json", [f.model_dump(mode="json") for f in self.cr.findings])
        _dump(out / "questions.json", [q.model_dump(mode="json") for q in self.questions])
        (out / "scene.svg").write_text(scene_svg(self.tl, self.er), encoding="utf-8")
        trace = [{"stage": "llm", **t} for t in llm_trace] + \
                [{"stage": "showrunner", **d.model_dump(mode="json")} for d in self.loop.history]
        _dump(out / "trace.json", trace)
        self.store.add_trace(self.run_id, trace)
        _dump(out / "run_manifest.json", self.run_manifest(rep.stats))
        if self.answers:
            _dump(out / "answers.json", self.answers)
        self.log.append(f"outputs written to {out}")
        return out

    def run_manifest(self, report_stats) -> Dict[str, Any]:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            commit = "unknown"
        return {"forensynth_version": __version__, "schema_version": SCHEMA_VERSION, "git_commit": commit,
                "run_id": self.run_id, "case_id": self.lk.case_id, "case_version": self.lk.version,
                "evidence": {sid: s.sha256 for sid, s in sorted(self.lk.sources.items())},
                "config": json.loads(self.cfg.model_dump_json()),
                "prompt_versions": {k: v[0] for k, v in sorted(PROMPTS.items())},
                "llm_calls": len(self.ctx.all_traces()),
                "cache_hits": sum(t.get("cache_hit", False) for t in self.ctx.all_traces()),
                "video_model": self.ctx.active_video_llm().model_for("vision"),
                "video_fallback_used": self.ctx.video_switched,
                "cache_dir": self.cfg.llm.cache_dir, "locker_notes": self.lk.notes, "report": report_stats,
                "label_counts": dict(Counter(c.event_type or ("checklist answer" if c.absent else "unlabelled")
                                             for c in self.cards))}


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")


# ---------------------------------------------------------------- LangGraph wiring

_SESSIONS: Dict[str, Pipeline] = {}


def build_graph(checkpointer=None):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def node(fn_name):
        def run(state: GraphState) -> GraphState:
            getattr(_SESSIONS[state["run_id"]], fn_name)()
            return {}
        return run

    def show(state: GraphState) -> GraphState:
        return {"next": _SESSIONS[state["run_id"]].showrunner()}

    def review(state: GraphState) -> GraphState:
        p = _SESSIONS[state["run_id"]]
        p.human_review()
        if p.cfg.pause_for_review and p.questions:
            answer = interrupt({"questions": [q.model_dump(mode="json") for q in p.questions]})
            return {"next": p.human_review(answer)}
        return {"next": "finalize"}

    g = StateGraph(GraphState)
    for name, fn in (("locker", "locker"), ("case_brief", "case_brief"), ("extract", "extract"), ("label", "label"),
                     ("checklist", "checklist"), ("er", "run_er"), ("timeline", "run_timeline"),
                     ("critique", "run_critique"), ("relook", "relook"), ("revise_schema", "revise_schema"),
                     ("finalize", "finalize")):
        g.add_node(name, node(fn))
    g.add_node("showrunner", show)
    g.add_node("human_review", review)
    g.add_edge(START, "locker")
    for a, b in (("locker", "case_brief"), ("case_brief", "extract"), ("extract", "label"), ("label", "checklist"),
                 ("checklist", "er"), ("er", "timeline"), ("timeline", "critique"), ("critique", "showrunner"),
                 ("relook", "er"), ("revise_schema", "er"), ("finalize", END)):
        g.add_edge(a, b)
    route = {"rerun_er": "er", "rerun_timeline": "timeline", "relook": "relook", "revise_schema": "revise_schema",
             "human_review": "human_review", "finish": "finalize"}
    g.add_conditional_edges("showrunner", lambda s: route[s["next"]], list(set(route.values())))
    g.add_conditional_edges("human_review", lambda s: s["next"], ["timeline", "er", "finalize"])
    return g.compile(checkpointer=checkpointer)


def run_bundle(cfg: Config, bundle: Path, answers: Optional[List[Dict[str, Any]]] = None) -> Pipeline:
    """Run to completion. With pause_for_review, use run_interactive instead."""
    p = Pipeline(cfg=cfg, bundle_path=Path(bundle), answers=list(answers or []))
    key = f"session-{id(p)}"
    _SESSIONS[key] = p
    try:
        graph = build_graph()
        graph.invoke({"run_id": key}, config={"recursion_limit": 100})
    finally:
        _SESSIONS.pop(key, None)
    return p


def run_interactive(cfg: Config, bundle: Path, ask) -> Pipeline:
    """Pause at human review and ask `ask(questions) -> answer dict or None`, then resume."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command
    p = Pipeline(cfg=cfg, bundle_path=Path(bundle))
    key = f"session-{id(p)}"
    _SESSIONS[key] = p
    conf = {"configurable": {"thread_id": key}, "recursion_limit": 100}
    try:
        graph = build_graph(MemorySaver())
        result = graph.invoke({"run_id": key}, config=conf)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            result = graph.invoke(Command(resume=ask(payload["questions"])), config=conf)
    finally:
        _SESSIONS.pop(key, None)
    return p
