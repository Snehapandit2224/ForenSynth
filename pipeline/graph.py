#!/usr/bin/env python3
"""
ForenSynth - graph.py
Evidence intake and the revision loop as one LangGraph state machine.

    raw evidence:  [fir_intake] -> case_brief -> text_intake  ---+
                                              -> audio_intake ---+-> merge_evidence -> load_case
                                              -> video_intake ---+    (video: with --enable-video)
    obs_only file / case in DB: ---------------------------------------> load_case

    load_case -> ER -> Timeline -> Roles -> Critique -> Showrunner --+-> finalize -> reconstruction -> report -> eval
                  ^       ^          ^                                |       (finalize keeps the best round)
                  |       |          +---------- re_run_roles --------+
                  |       +--------------------- re_run_timeline -----+
                  +------------------------------ re_run_er ----------+
                                     finish, with open questions -> open_questions -> finalize

Intake reuses the field-agent orchestrator (agents/field_agents/text agent/
orchestrator.py) for every agent call and for the merge, so the graph and
that CLI produce the same merged case. The FIR runs first because the text
agent dates relative statements ("Friday 14th") from the FIR's incident
date. The case brief (agents/case_brief_agent.py, local LLM) then writes the
case schema, which the text and audio agents label events with, and the
claims to test, which go to the Timeline and the Critique only. The modality
agents then run in parallel.

Division of labour:
  - The Showrunner (agents/showrunner_v2.py) DECIDES what happens next:
    re_run_er / re_run_timeline / re_run_roles - only the earliest owner in
    the chain, with its findings - or finish, with the open questions listed
    (nobody is waited for). It also keeps the best round ("no step
    backwards"). Nothing in this file second-guesses it.
  - This file only CARRIES OUT that decision: routing, handing each agent the
    findings sent to it, filing each round's result, and the state passed
    between stages.
  - The memory store stays the record of every versioned result; the graph
    state only holds what the next node needs.

Every stage is a call into steps.py, the same functions run_case.py's
original loop (--legacy) uses, so the two orchestrators can be compared
case by case.

Usage:
    python pipeline/run_case.py --input cases/CASE_ATM_001_obs_only.json      # graph (default)
    python pipeline/run_case.py --input cases/CASE_ATM_001_obs_only.json --legacy
    python pipeline/run_case.py --case CASE_FIR_001 --fir samples/fir/FIR_001_chain_snatching.txt \\
        --text-inputs samples/fir/FIR_001_witness_statement.txt samples/fir/FIR_001_chat.json
    python pipeline/graph.py --diagram docs/pipeline_graph.md               # draw the graph
"""
from __future__ import annotations

import importlib.util
import json
import re
import logging
import operator
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

_root = Path(__file__).parent.parent
for _p in [str(_root / "pipeline"), str(_root / "agents"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from langgraph.graph import END, START, StateGraph  # noqa: E402

from steps import (  # noqa: E402
    MAX_LOOPS, _banner, clear_case_outputs, run_critique, run_er, run_eval,
    run_reconstruction, run_report, run_roles, run_showrunner, run_timeline,
)


log = logging.getLogger("forensynth.graph")


class ForenSynthState(TypedDict, total=False):
    # raw evidence for intake: {"manifest": the case manifest, "fir": path,
    # "text": [paths], "audio_manifest": [paths - manifests or folders of
    # them], "video": path, "obs_files": [paths]}
    evidence: Dict[str, Any]
    staging: str
    enable_video: bool
    fir_record: Optional[Dict[str, Any]]
    fir_summary: Optional[Dict[str, Any]]
    # the case brief: the schema's path (extractors) and the claims to test
    # with their path (Timeline and Critique only)
    schema_path: Optional[str]
    claims_path: Optional[str]
    claims: Optional[List[Dict[str, Any]]]
    # obs_only files produced by the intake nodes; parallel nodes append
    intake_files: Annotated[List[str], operator.add]

    # run settings (set once by run_pipeline)
    input_path: Optional[str]
    case_id: str
    llm: bool
    local_llm: bool          # the local model (Ollama): case brief and ER
    output: str
    db: str
    skip_video: bool
    skip_report: bool
    skip_eval: bool

    # case + loop position
    obs_data: Dict[str, Any]
    er_ver: int
    loop: int
    tl_ver: Optional[str]
    crit_ver: Optional[str]

    # stage results
    er_result: Dict[str, Any]
    tl_result: Dict[str, Any]
    roles_result: Dict[str, Any]
    # each round's complete result (ER, Timeline, Roles), by critique version:
    # the final result is the BEST round's, which need not be the last
    round_results: Dict[str, Any]
    critique: Dict[str, Any]
    prev_decision: Optional[Dict[str, Any]]
    critiques_by_round: Dict[str, Any]
    showrunner_by_round: Dict[str, Any]
    actions: List[str]

    # outcome
    stop_reason: str
    outputs: Dict[str, Any]


_MEMORY: Dict[str, Any] = {}


def _mem(state: ForenSynthState):
    """One ForenSynthMemory per DB path, shared by every node of a run.
    Kept out of the state: it is a live connection, not data."""
    db = state["db"]
    if db not in _MEMORY:
        from memory_store import ForenSynthMemory
        _MEMORY[db] = ForenSynthMemory(db)
    return _MEMORY[db]


def _out(state: ForenSynthState) -> Path:
    return Path(state["output"])


# ── Intake nodes ──────────────────────────────────────────────────────────────

_FIELD_AGENTS_DIR = _root / "agents" / "field_agents"
_VIDEO_AGENT_DIR = _FIELD_AGENTS_DIR / "video_agent"
_orchestrator = None


_orchestrator_lock = threading.Lock()


def _orch():
    """The field-agent orchestrator module, loaded by path: its folder name
    ('text agent') has a space, so it cannot be imported as a package.

    The modality nodes run in parallel threads and can all ask for it at
    once, so loading is locked and the module is only published once fully
    executed - otherwise a second thread could get a half-loaded module
    (seen: text_intake failing with "no attribute 'run_text_agent'" while
    audio_intake was still loading it)."""
    global _orchestrator
    with _orchestrator_lock:
        if _orchestrator is None:
            path = _FIELD_AGENTS_DIR / "text agent" / "orchestrator.py"
            spec = importlib.util.spec_from_file_location("forensynth_field_orchestrator", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[spec.name] = module
            _orchestrator = module
    return _orchestrator


def _staging(state: ForenSynthState) -> Path:
    return Path(state["staging"])


def fir_intake_node(state: ForenSynthState) -> Dict[str, Any]:
    """FIR failure is fatal (the orchestrator raises): a case anchored on an
    FIR must not silently proceed without it."""
    rec_path, obs_path = _orch().run_fir_agent(state["case_id"], Path(state["evidence"]["fir"]),
                                               _staging(state), no_llm=not state["llm"],
                                               evidence_id=state["evidence"].get("fir_evidence_id"))
    return {
        "fir_record": json.loads(rec_path.read_text(encoding="utf-8")),
        "fir_summary": json.loads(obs_path.read_text(encoding="utf-8"))["fir"],
        "intake_files": [str(obs_path)],
    }


def case_brief_node(state: ForenSynthState) -> Dict[str, Any]:
    """FIR record -> case schema + claims to test, on the local LLM. Runs
    alone, before the field agents, and frees the GPU for them. Not worth a
    case: if it fails, the general event types are used and nothing is tested.

    The FIR's own observations were made before the schema existed: they get
    its event types here."""
    import case_brief_agent as brief
    case_id, staging = state["case_id"], _staging(state)
    record = state.get("fir_record")
    try:
        if record:
            # the same choice as every analysis agent: its routed model (Gemini) with LLM_ROUTING=cloud, else the
            # local model
            use = state.get("local_llm", True)
            llm = (brief.make_llm("case_brief", enabled=use) if brief.routing_mode() == "cloud"
                   else brief.OllamaJSON(enabled=use))
            llm.label = "case_brief"
            try:
                schema, claims = brief.build_case_brief({**record, "case_id": case_id}, llm)
            finally:
                llm.unload()
        else:
            schema, claims = brief.generic_brief(case_id)
    except Exception as exc:
        log.warning("Case brief failed (%s) - continuing with the general event types.", exc)
        schema, claims = brief.generic_brief(case_id)
        claims["status"] = "failed"
        claims["warnings"] = [f"the case brief failed: {exc}"]
    schema_path, claims_path = brief.write_brief(schema, claims, staging)
    from llm_client import take_trail
    mem = _mem(state)
    mem.save_case_brief(case_id, schema, claims)
    mem.save_trail(case_id, take_trail("case_brief"), "brief")

    for f in state.get("intake_files") or []:
        path = Path(f)
        case = json.loads(path.read_text(encoding="utf-8"))
        brief.label_fir_observations(case.get("observations", []), claims)
        path.write_text(json.dumps(case, indent=2, ensure_ascii=False), encoding="utf-8")

    own = [t["name"] for t in schema["event_types"] if t["origin"] == "case"]
    print(f"  Brief  : {len(claims['claims'])} claim(s) to test, event types for this case: "
          f"{', '.join(own) or 'none (general list)'}  [{claims['status']}]")
    for w in claims["warnings"]:
        print(f"           {w}")
    return {"schema_path": str(schema_path), "claims_path": str(claims_path), "claims": claims["claims"]}


def text_intake_node(state: ForenSynthState) -> Dict[str, Any]:
    fir = state.get("fir_summary") or {}
    out = _orch().run_text_agent(state["case_id"], [Path(p) for p in state["evidence"]["text"]],
                                 _staging(state),
                                 fir.get("incident_datetime") or fir.get("date_of_report"),
                                 no_llm=not state["llm"], schema=state.get("schema_path"),
                                 manifest=state["evidence"].get("manifest"))
    return {"intake_files": [str(out)] if out else []}


def audio_intake_node(state: ForenSynthState) -> Dict[str, Any]:
    out = _orch().run_audio_agent(state["case_id"], state["evidence"]["audio_manifest"],
                                  _staging(state), no_llm=not state["llm"], schema=state.get("schema_path"))
    return {"intake_files": [str(out)] if out else []}


def video_intake_node(state: ForenSynthState) -> Dict[str, Any]:
    """Only when enable_video is set (it calls the Gemini API). The clips are
    analysed afresh; saved runs are never read."""
    out = _orch().run_video_agent(state["case_id"], state["evidence"]["video"], _staging(state),
                                  schema=state.get("schema_path"), manifest=state["evidence"].get("manifest"))
    return {"intake_files": [str(out)] if out else []}


def merge_evidence_node(state: ForenSynthState) -> Dict[str, Any]:
    """One case from every source: the orchestrator's merge (chronological
    interleave, single obs_id renumbering, ground-truth fields stripped),
    saved to the memory store with the FIR record. load_case then picks it
    up like any obs_only file."""
    orch = _orch()
    sources = [Path(p) for p in state["evidence"].get("obs_files", [])] + \
              [Path(p) for p in state.get("intake_files", [])]
    if not sources:
        raise RuntimeError("Every field agent failed - no evidence to merge.")
    merged = orch.merge_cases(state["case_id"], sources, state.get("fir_summary"))
    # No agent may have run (premade obs files only), so the staging folder
    # might not exist yet.
    _staging(state).mkdir(parents=True, exist_ok=True)
    claims = state.get("claims") or []
    if state.get("claims_path") and claims:
        # merging renumbered the observations: point each claim at its own
        import case_brief_agent as brief
        path = Path(state["claims_path"])
        doc = brief.link_claims(json.loads(path.read_text(encoding="utf-8")), merged["observations"])
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        claims = doc["claims"]
        # only where they are, not what they say: ER reads the fir block
        merged["fir"]["claims_file"] = str(path.resolve())
    out = _staging(state) / f"{state['case_id']}_obs_only.json"
    out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    orch.save_to_memory(merged, db_path=state["db"], fir_record=state.get("fir_record"))
    # each field agent's own output, and the reasoning each wrote beside it
    mem = _mem(state)
    for src in sources:
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        mods = [o.get("modality") for o in data.get("observations", [])]
        agent = ("fir" if "__fir_" in src.name else "video" if "video" in src.parts or "video" in src.name
                 else max(set(mods), key=mods.count) if mods else "text")
        mem.save_extractor_run(state["case_id"], agent, str(src), data)
    started = float(state.get("started_at") or 0)
    for tf in sorted(_staging(state).rglob("*_trail.json")):
        if tf.stat().st_mtime < started:            # left in the staging folder by an earlier run: not this run's
            continue
        try:
            trail = json.loads(tf.read_text(encoding="utf-8"))
            mem.save_trail(state["case_id"], trail, tf.stem)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("Reasoning trail %s could not be read: %s", tf, exc)
    print(f"  Intake : {len(sources)} source(s) -> {len(merged['observations'])} observations -> {out}")
    return {"input_path": str(out), "claims": claims}


def _saved_claims(obs_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The claims of a case that was built in an earlier run."""
    path = (obs_data.get("fir") or {}).get("claims_file")
    if not path or not Path(path).exists():
        return []
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("claims") or []
    except (OSError, ValueError) as exc:
        log.warning("Claims file %s could not be read: %s", path, exc)
        return []


# ── Analysis nodes ────────────────────────────────────────────────────────────

def load_case_node(state: ForenSynthState) -> Dict[str, Any]:
    """Register an obs_only file, or load a case already in the DB - and
    clear that case's previous results. Every run starts at ER v1 / V1 / C1:
    a re-run used to skip ER whenever any ER run existed (even after new
    evidence was loaded) and restart at V1 over the old run's versions,
    leaving its V2/V3 and Showrunner constraints mixed into this one."""
    mem = _mem(state)
    if state.get("input_path"):
        input_path = Path(state["input_path"])
        if not input_path.exists():
            raise FileNotFoundError(f"File not found: {input_path}")
        with open(input_path) as f:
            obs_data = json.load(f)
        mem.save_case(obs_data)
        case_id = obs_data["case_id"]
    else:
        case_id = state["case_id"]
        obs_data = mem.load_observations(case_id)
        if not obs_data:
            raise LookupError(f"Case {case_id} not in DB. Use --input first.")

    _banner(f"ForenSynth Pipeline — {case_id}")
    print(f"  LLM     : {'ENABLED' if state['llm'] else 'DISABLED'}")
    print(f"  Output  : {state['output']}")
    print(f"  Max loops: {MAX_LOOPS}")

    mem.reset_case_results(case_id)
    removed = clear_case_outputs(_out(state), case_id)
    if removed:
        print(f"  Cleared {removed} output file(s) from a previous run")
    return {
        "case_id": case_id,
        "obs_data": obs_data,
        "er_ver": 0,
        "claims": state.get("claims") or _saved_claims(obs_data),
        "loop": 0,
        "round_results": {},
        "critiques_by_round": {},
        "showrunner_by_round": {},
        "actions": [],
        "prev_decision": None,
    }


def _critique_fixes(state: ForenSynthState, owner: str) -> List[Dict[str, Any]]:
    """The findings the Showrunner sent to `owner` this round - only when it
    chose that owner. An agent rerun only because it comes after (ER's rerun
    reruns the Timeline and Roles) gets none: its findings wait for the next
    Critique."""
    d = state.get("prev_decision") or {}
    return list(d.get("targets") or []) if d.get("owner") == owner else []


def er_node(state: ForenSynthState) -> Dict[str, Any]:
    """A first run resolves everything. A rerun starts from the last result's
    graph and looks again at the pairs the Showrunner disputes."""
    mem = _mem(state)
    er_ver = state["er_ver"] + 1
    previous = None
    if er_ver > 1:
        previous = state.get("er_result")
    # the Critique's objections the Showrunner sent, by mention (mention ids stay the same across reruns)
    objections = {m: f["objection"] for f in _critique_fixes(state, "er") for m in f["fix"].get("mentions", [])}
    targets = sorted(objections) or None
    result = run_er(mem, state["obs_data"], state.get("local_llm", True), run_version=er_ver,
                    previous=previous, targets=targets, out_dir=_out(state) / "er", objections=objections or None)
    return {"er_ver": er_ver, "er_result": result}


def timeline_node(state: ForenSynthState) -> Dict[str, Any]:
    loop = state["loop"] + 1
    tl_ver = f"V{loop}"
    print(f"\n  Loop {loop}/{MAX_LOOPS}")
    result = run_timeline(_mem(state), state["case_id"], state["er_ver"], tl_ver,
                          out_dir=_out(state) / "timelines",
                          llm=state.get("local_llm", True),
                          claims=state.get("claims"), previous=state.get("tl_result"),
                          schema_path=state.get("schema_path"),
                          disputes=[d for f in _critique_fixes(state, "timeline") for d in f["fix"].get("disputes", [])])
    return {"loop": loop, "tl_ver": tl_ver, "tl_result": result}


def roles_node(state: ForenSynthState) -> Dict[str, Any]:
    """Roles from the acts in order; written into ER's people and the events."""
    # the Critique's objections, moved to whoever now holds those mentions (an ER rerun renumbers people)
    holder = {m: e["entity_id"] for e in state["er_result"].get("canonical_entities", []) for m in e.get("mention_ids", [])}
    objections: Dict[str, str] = {}
    for f in _critique_fixes(state, "roles"):
        for m in (f.get("fix") or {}).get("mentions", []):
            if m in holder:
                objections[holder[m]] = f["objection"]
    roles, er_result, tl_result = run_roles(_mem(state), state["case_id"], state["er_ver"], state["er_result"],
                                            state["tl_result"], out_dir=_out(state) / "roles",
                                            llm=state.get("local_llm", True), objections=objections or None,
                                            round_no=len(state["critiques_by_round"]) + 1)
    return {"roles_result": roles, "er_result": er_result, "tl_result": tl_result}


def critique_node(state: ForenSynthState) -> Dict[str, Any]:
    crit_ver = f"C{len(state['critiques_by_round']) + 1}"      # a Roles-only rerun is a round too
    critique = run_critique(_mem(state), state["case_id"], state["tl_ver"], crit_ver,
                            tl_result=state["tl_result"], out_dir=_out(state) / "critiques",
                            llm=state.get("local_llm", True), claims=state.get("claims"),
                            er_result=state["er_result"], roles_result=state.get("roles_result"),
                            previous=list(state["critiques_by_round"].values()),
                            schema_path=state.get("schema_path"), er_ver=state["er_ver"])
    snapshot = {"er": state["er_result"], "tl": state["tl_result"], "roles": state.get("roles_result") or {}}
    _mem(state).save_round(state["case_id"], len(state["critiques_by_round"]) + 1, crit_ver, **snapshot)
    return {
        "round_results": {**(state.get("round_results") or {}), crit_ver: snapshot},
        "crit_ver": crit_ver,
        "critique": critique,
        "critiques_by_round": {**state["critiques_by_round"], f"critique_{crit_ver.lower()}": critique},
    }


def showrunner_node(state: ForenSynthState) -> Dict[str, Any]:
    """Who fixes what next, whether the last fix worked, when to stop (no LLM)."""
    decision = run_showrunner(_mem(state), state["case_id"], state["critique"],
                              {"er": state["er_result"], "tl": state["tl_result"], "roles": state.get("roles_result") or {}},
                              out_dir=_out(state) / "showrunner", prev_decision=state.get("prev_decision"))
    return {
        "prev_decision": decision,
        "showrunner_by_round": {**state["showrunner_by_round"], f"showrunner_{state['crit_ver'].lower()}": decision},
        "actions": state["actions"] + [decision["action"]],
    }


def open_questions_node(state: ForenSynthState) -> Dict[str, Any]:
    """The run ends with what is still open, each with why. Nobody is waited for."""
    d = state["prev_decision"]
    _banner(f"FINISHED WITH OPEN QUESTIONS — {state['case_id']}  [{d['status']}]")
    print(f"  Why it stopped: {d['reasoning']}")
    for q in d["open_questions"][:12]:
        print(f"  [{q['kind']}] {q['about']}: {(q.get('critique_says') or q.get('note') or '')[:120]}")
    return {"stop_reason": "open_questions"}


def finalize_node(state: ForenSynthState) -> Dict[str, Any]:
    """The run is over: the best round's result becomes the final one (filed
    again in the memory store, so the video and the report use it), say how it
    ended, and free the GPU."""
    from llm_client import unload_all
    unload_all()
    d = state.get("prev_decision") or {}
    final = keep_best_round(_mem(state), state, d)
    if state.get("stop_reason") != "open_questions":
        _banner(f"PIPELINE COMPLETE — {state['case_id']}  [{d.get('status', '?')}]")
        print(f"  Final timeline : {state['tl_ver']}")
        print(f"  Why it stopped : {d.get('reasoning', '')}")
    return {"stop_reason": state.get("stop_reason") or ("complete" if d.get("status") == "CLEAR" else "finished"),
            "outputs": {}, **final}


def keep_best_round(mem, state, decision) -> Dict[str, Any]:
    """The round the Showrunner chose (no step backwards): its ER, Timeline and
    Roles, together, as the case's final result."""
    fv = (decision or {}).get("final_versions") or {}
    snap = (state.get("round_results") or {}).get(fv.get("critique")) or \
        mem.load_rounds(state["case_id"]).get(fv.get("critique"))         # from the memory store, if not in this run's state
    if not snap or fv.get("critique") == state.get("crit_ver"):
        return {}
    print(f"  Final result: round {fv.get('round')} ({fv.get('critique')}, timeline {fv.get('timeline')}) - "
          f"the later reruns made things worse")
    if snap.get("er"):
        mem.save_er_result(snap["er"], run_version=fv.get("er") or 1)
    if snap.get("tl"):
        mem.save_timeline(snap["tl"])
    return {"er_result": snap["er"], "tl_result": snap["tl"], "roles_result": snap["roles"], "tl_ver": fv.get("timeline")}


def reconstruction_node(state: ForenSynthState) -> Dict[str, Any]:
    """The interactive reconstruction of the final (kept) timeline. It replaces
    the old MP4 scene video; --skip-video skips it."""
    if state.get("skip_video"):
        return {}
    ev = state.get("evidence") or {}
    files = [ev.get("fir")] + list(ev.get("text") or [])            # without a manifest, the run's own files
    for v in [ev.get("video")] if ev.get("video") and not str(ev.get("video")).endswith(".json") else []:
        files += [str(p) for p in Path(v).rglob("*") if p.is_file()] if Path(v).is_dir() else [v]
    path = run_reconstruction(_mem(state), state["case_id"], _out(state), manifest=ev.get("manifest"),
                              llm=state.get("local_llm", True), files=[f for f in files if f])
    return {"outputs": {**state["outputs"], "reconstruction": path}}


def report_node(state: ForenSynthState) -> Dict[str, Any]:
    if state.get("skip_report"):
        return {}
    path = run_report(_mem(state), state["case_id"], _out(state), manifest=(state.get("evidence") or {}).get("manifest"),
                      llm=state.get("local_llm", True))
    return {"outputs": {**state["outputs"], "report": path}}


def eval_node(state: ForenSynthState) -> Dict[str, Any]:
    outputs = dict(state["outputs"])
    if not state.get("skip_eval"):
        outputs["eval"] = run_eval(state["case_id"], _out(state), state["tl_ver"],
                                   input_path=state.get("input_path"))
    _mem(state).print_status(state["case_id"])
    return {"outputs": outputs}


# ── Routers ───────────────────────────────────────────────────────────────────

def route_modalities(state: ForenSynthState) -> List[str]:
    """The modality agents that have evidence, run in parallel. Video only
    when explicitly enabled. Nothing to run (only premade obs files, or only
    an FIR) goes straight to the merge."""
    ev = state.get("evidence") or {}
    nodes = []
    if ev.get("text"):
        nodes.append("text_intake")
    if ev.get("audio_manifest"):
        nodes.append("audio_intake")
    if ev.get("video") and state.get("enable_video"):
        nodes.append("video_intake")
    return nodes or ["merge_evidence"]


def route_start(state: ForenSynthState):
    """Raw evidence goes through intake (the case brief runs either way: with
    no FIR it is the general event types); an obs_only file or a case already
    in the DB goes straight to load_case."""
    if not state.get("evidence"):
        return "load_case"
    return "fir_intake" if state["evidence"].get("fir") else "case_brief"


def route_after_showrunner(state: ForenSynthState) -> str:
    d = state["prev_decision"]
    if d["action"] == "finish":
        return "open_questions" if any(q["kind"] != "note" for q in d["open_questions"]) else "finalize"
    return {"re_run_er": "er", "re_run_timeline": "timeline", "re_run_roles": "roles"}[d["action"]]


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph(checkpointer=None):
    g = StateGraph(ForenSynthState)
    g.add_node("fir_intake", fir_intake_node)
    g.add_node("case_brief", case_brief_node)
    g.add_node("text_intake", text_intake_node)
    g.add_node("audio_intake", audio_intake_node)
    g.add_node("video_intake", video_intake_node)
    g.add_node("merge_evidence", merge_evidence_node)
    g.add_node("load_case", load_case_node)
    g.add_node("er", er_node)
    g.add_node("timeline", timeline_node)
    g.add_node("roles", roles_node)
    g.add_node("critique", critique_node)
    g.add_node("showrunner", showrunner_node)
    g.add_node("open_questions", open_questions_node)
    g.add_node("finalize", finalize_node)
    g.add_node("reconstruction", reconstruction_node)
    g.add_node("report", report_node)
    g.add_node("eval", eval_node)

    modality_nodes = ["text_intake", "audio_intake", "video_intake", "merge_evidence"]
    g.add_conditional_edges(START, route_start, ["fir_intake", "case_brief", "load_case"])
    g.add_edge("fir_intake", "case_brief")
    g.add_conditional_edges("case_brief", route_modalities, modality_nodes)
    for node in ("text_intake", "audio_intake", "video_intake"):
        g.add_edge(node, "merge_evidence")
    g.add_edge("merge_evidence", "load_case")
    g.add_edge("load_case", "er")
    g.add_edge("er", "timeline")
    g.add_edge("timeline", "roles")
    g.add_edge("roles", "critique")
    g.add_edge("critique", "showrunner")
    g.add_conditional_edges("showrunner", route_after_showrunner,
                            ["er", "timeline", "roles", "open_questions", "finalize"])
    g.add_edge("open_questions", "finalize")
    g.add_edge("finalize", "reconstruction")
    g.add_edge("reconstruction", "report")
    g.add_edge("report", "eval")
    g.add_edge("eval", END)
    return g.compile(checkpointer=checkpointer)


def run_pipeline(
    input_path: Optional[str] = None,
    case_id: Optional[str] = None,
    *,
    evidence: Optional[Dict[str, Any]] = None,
    enable_video: bool = False,
    llm: bool = True,
    output: str = "./output",
    db: str = str(_root / "forensynth.db"),     # the project folder's, which the dashboard reads
    local_llm: bool = True,
    skip_video: bool = False,
    skip_report: bool = False,
    skip_eval: bool = False,
) -> ForenSynthState:
    """Run one case through the graph and return its final state.

    Give exactly one of: input_path (an obs_only file), case_id alone (a
    case already in the DB), or case_id + evidence (raw evidence for the
    field agents; keys fir, text, audio_manifest, video, obs_files)."""
    evidence = {k: v for k, v in (evidence or {}).items() if v}
    if evidence and not case_id:
        raise ValueError("Raw evidence needs a case_id for the new case")
    if not input_path and not case_id:
        raise ValueError("Give input_path or case_id")
    state: ForenSynthState = {
        "input_path": input_path, "case_id": case_id or "", "llm": llm,
        "output": output, "db": db, "local_llm": local_llm,
        "skip_video": skip_video, "skip_report": skip_report, "skip_eval": skip_eval,
        "evidence": evidence, "enable_video": enable_video,
        "staging": str(Path(output) / "_intake" / (case_id or "case")),
        "started_at": time.time(),
    }
    if evidence:
        # the case is built again from its raw evidence: what an earlier intake filed is cleared first (the
        # analysis results are cleared later, in load_case)
        _mem(state).reset_field_records(case_id)
    # Each pass is 3-4 node steps; MAX_LOOPS passes plus intake and outputs
    # must fit under LangGraph's step limit.
    return build_graph().invoke(state, {"recursion_limit": 10 * MAX_LOOPS + 20})


def export_diagram(path: str = "docs/pipeline_graph.md") -> Path:
    """Write the graph as a Mermaid diagram (renders on GitHub and in most
    Markdown viewers). Drawn from the compiled graph itself, so it can't
    drift from the code."""
    mermaid = build_graph().get_graph().draw_mermaid()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".md":
        out.write_text(
            "# ForenSynth pipeline graph\n\n"
            "Generated by `python pipeline/graph.py --diagram " + path.replace("\\", "/") + "` "
            "from `pipeline/graph.py`. Dashed edges are conditional (chosen by a router); "
            "solid edges always run.\n\n```mermaid\n" + mermaid + "```\n",
            encoding="utf-8")
    else:
        out.write_text(mermaid, encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ForenSynth pipeline graph")
    ap.add_argument("--diagram", default="docs/pipeline_graph.md",
                    help="Where to write the Mermaid diagram (.md or .mmd)")
    print(f"Diagram -> {export_diagram(ap.parse_args().diagram)}")
