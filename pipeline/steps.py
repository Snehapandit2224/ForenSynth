#!/usr/bin/env python3
"""
ForenSynth - steps.py
One function per pipeline stage (ER, Timeline, Critique, Showrunner) plus the
lazy importers for the post-loop outputs. Each stage runs its agent, saves the
result to the memory store and writes the JSON output file.

Shared by both orchestrators - run_case.py (the original loop, kept as
--legacy) and graph.py (LangGraph) - so neither imports the other.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Every stage prints "→"; a Windows console's legacy codepage (cp1252) can't
# encode it and the first print crashes the run. Same fix as run_case.py,
# here so every caller of these stages gets it.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from showrunner_v2 import MAX_ROUNDS  # noqa: E402

log = logging.getLogger("forensynth.steps")

# The loop's ceiling is the Showrunner's own: the critiques (rounds) one run may have.
MAX_LOOPS = MAX_ROUNDS


def _import_video():
    """Lazily import the scene-video generator; optional, heavy deps (moviepy/Pillow/numpy)."""
    try:
        from scene_reconstruction_v3 import generate_scene_video
        return generate_scene_video
    except ImportError as exc:
        log.warning("[run_case] Scene video generation unavailable: %s", exc)
        return None


def _import_scene_planner():
    """Lazily import the scene planner, which builds the render-safe scene
    spec (physical participants vs. report-only evidence sources,
    already separated) that generate_scene_video() renders."""
    try:
        from scene_planner import build_scene_specs, DEFAULT_DB_PATH
        return build_scene_specs, DEFAULT_DB_PATH
    except ImportError as exc:
        log.warning("[run_case] Scene planner unavailable: %s", exc)
        return None, None


def _import_report():
    """Lazily import the explainability report generator; optional dep (fpdf2)."""
    try:
        from explainability_report_v2 import generate_explainability_report
        return generate_explainability_report
    except ImportError as exc:
        log.warning("[run_case] Explainability report generation unavailable: %s", exc)
        return None


def _import_evaluator():
    """Lazily import the ground-truth evaluator; lives alongside run_case.py."""
    try:
        from evaluate import evaluate_case
        return evaluate_case
    except ImportError as exc:
        log.warning("[run_case] Ground-truth evaluation unavailable: %s", exc)
        return None


def clear_case_outputs(out, case_id) -> int:
    """Delete a case's versioned ER / timeline / critique / showrunner files
    from a previous run, so a re-run that stops at V1 doesn't leave the old
    run's V2/V3 next to it (the dashboard and evaluate_all would read them).
    Matches on "<case_id>_" so CASE_ATM_001 never touches CASE_ATM_0011."""
    out = Path(out)
    patterns = [("er", f"{case_id}_er_v*_output.json"),
                ("timelines", f"{case_id}_timeline_*.json"),
                ("critiques", f"{case_id}_critique_C*.json"),
                ("showrunner", f"{case_id}_showrunner_C*.json")]
    removed = 0
    for sub, pattern in patterns:
        for f in (out / sub).glob(pattern):
            if f.name.endswith("_cache.json"):      # an agent's saved answers, not a run's version: kept
                continue
            f.unlink()
            removed += 1
    return removed


def _banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def run_er(mem, obs_data, llm, run_version, previous=None, targets=None, out_dir=None, objections=None):
    """The LLM-based ER (agents/er_agent.py) on the local model. previous:
    the last ER result of this case - a rerun starts from its graph; targets:
    alias pairs the Showrunner disputes."""
    from er_agent import resolve_case
    _banner(f"ER v{run_version} — {obs_data['case_id']}")
    if targets:
        print(f"  Looking again at: {targets}")
    if objections:
        print(f"  The Critique objected to {len(objections)} mention(s)")
    result = resolve_case(obs_data, use_llm=llm, previous=previous, targets=targets, cache_dir=out_dir,
                          objections=objections)
    result["run_version"] = run_version          # which ER version this is: the Showrunner and the report name it
    mem.save_er_result(result, run_version=run_version)
    _file_trail(mem, obs_data["case_id"], "er", f"er_v{run_version}", out_dir)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{obs_data['case_id']}_er_v{run_version}_output.json"
        p.write_text(json.dumps(result, indent=2))
        print(f"  Saved → {p}")
    print(f"  People: {result['entity_count']}  {result['output_classification']} "
          f"({result['output_classification_reason']})  mode {result['mode']}, {result['llm_calls_made']} LLM call(s)")
    for note in result.get("notes", []):
        print(f"  {note}")
    return result


def run_timeline(mem, case_id, er_ver, tl_version, out_dir=None,
                 exclude_edges=None, llm=True, claims=None, previous=None, schema_path=None, disputes=None):
    """The LLM-based Timeline (agents/timeline_llm_agent.py) on the local
    model. claims: the case brief's claims to test. previous: the last
    timeline (a rerun); exclude_edges: [source, target] event pairs of it
    the Critique disputed - they are asked again. llm=False: no model."""
    from memory_store import _load
    from timeline_llm_agent import run_case as run_timeline_llm
    _banner(f"Timeline {tl_version} — {case_id}  (ER v{er_ver})")
    payload = mem.load_for_timeline(case_id, er_version=er_ver)
    er_row = mem._query_one("SELECT full_json FROM er_runs WHERE case_id=? AND run_version=?", (case_id, er_ver))
    if not payload or not er_row:
        raise RuntimeError(f"Cannot load timeline payload for {case_id}")
    if exclude_edges:
        print(f"  Looking again at {len(exclude_edges)} link(s) the Critique disputed")
    result = run_timeline_llm(payload["obs_only"]["observations"], _load(er_row["full_json"]), case_id, use_llm=llm,
                              claims=claims, previous=previous, disputed_edges=exclude_edges,
                              cache_dir=Path(out_dir) if out_dir else None, version=tl_version,
                              schema_path=schema_path, disputes=disputes)
    if disputes:
        print(f"  Looked again at {len(disputes)} thing(s) the Critique objected to")
    result["timeline_version"] = tl_version
    mem.save_timeline(result)
    _file_trail(mem, case_id, "timeline", tl_version, out_dir)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{case_id}_timeline_{tl_version}.json"
        p.write_text(json.dumps(result, indent=2))
        gp = out_dir / f"{case_id}_timeline_{tl_version}_graph.json"
        if result.get("timeline_graph"):
            gp.write_text(json.dumps(result["timeline_graph"], indent=2))
        print(f"  Saved → {p}")
    claims_tested = result.get("claims_tested") or []
    print(f"  Events: {len(result['events'])}  Causal: {len(result['causal_links'])}  "
          f"{result['output_classification']}  mode {result.get('mode')}, {result.get('llm_calls_made', 0)} LLM call(s)")
    if claims_tested:
        counts = {}
        for c in claims_tested:
            counts[c["status"]] = counts.get(c["status"], 0) + 1
        print("  Claims: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    return result


def _file_trail(mem, case_id, agent, label, out_dir=None):
    """This run's reasoning (llm_client's trail) into the memory store and,
    for the record, a file beside the agent's output."""
    from llm_client import take_trail
    trail = take_trail(agent)
    mem.save_trail(case_id, trail, label)
    if out_dir and (trail["steps"] or trail["calls"]):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / f"{case_id}_{agent}_trail_{label}.json").write_text(
            json.dumps(trail, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return trail


def run_roles(mem, case_id, er_ver, er_result, tl_result, out_dir=None, llm=True, objections=None, round_no=1):
    """Roles after the Timeline (agents/roles_agent.py), on the local model.
    Writes the roles into ER's people and the Timeline's events, saves both
    again, and returns (roles, er_result, tl_result)."""
    from roles_agent import run_case as run_roles_llm
    _banner(f"Roles — {case_id}  (ER v{er_ver}, Timeline {tl_result.get('timeline_version')})")
    payload = mem.load_for_timeline(case_id, er_version=er_ver)
    if not payload:
        raise RuntimeError(f"Cannot load the observations of {case_id}")
    roles, er_result, tl_result = run_roles_llm(payload["obs_only"]["observations"], er_result, tl_result, case_id,
                                                use_llm=llm, objections=objections,
                                                cache_dir=Path(out_dir) if out_dir else None)
    mem.save_er_result(er_result, run_version=er_ver)
    mem.save_timeline(tl_result)
    # one record per round: a Roles-only rerun keeps the round before it
    roles.update(round=round_no, er_version=er_ver, timeline_version=tl_result.get("timeline_version"))
    mem.save_roles(roles, round_no, er_ver, tl_result.get("timeline_version"))
    _file_trail(mem, case_id, "roles", f"round_{round_no}", out_dir)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{case_id}_roles_round{round_no}.json"
        p.write_text(json.dumps(roles, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved → {p}")
    counts = {}
    for d in roles["people"]:
        counts[d["role"]] = counts.get(d["role"], 0) + 1
    print("  Roles: " + (", ".join(f"{n} {k}" for k, n in sorted(counts.items())) or "nobody")
          + f"  (mode {roles['mode']}, {roles['llm_calls_made']} LLM call(s))")
    return roles, er_result, tl_result


def run_critique(mem, case_id, tl_version, crit_version, tl_result=None, out_dir=None, llm=True, claims=None,
                 er_result=None, roles_result=None, previous=None, schema_path=None, er_ver=None):
    """The LLM-based Critique (agents/critique_llm_agent.py), on its own model.
    previous: the earlier critiques of this run (to count findings raised
    before). llm=False: the certain checks only."""
    from critique_llm_agent import run_case as run_critique_llm
    from memory_store import _load
    _banner(f"Critique {crit_version} — {case_id}  (Timeline {tl_version})")
    if er_result is None:
        row = mem._query_one("SELECT full_json FROM er_runs WHERE case_id=? ORDER BY run_version DESC LIMIT 1", (case_id,))
        er_result = _load(row["full_json"]) if row else {}
    if er_ver is None:
        row = mem._query_one("SELECT run_version FROM er_runs WHERE case_id=? ORDER BY run_version DESC LIMIT 1", (case_id,))
        er_ver = row["run_version"] if row else 1
    payload = mem.load_for_timeline(case_id, er_version=er_ver)
    if not payload or tl_result is None:
        raise RuntimeError(f"Cannot load the critique's inputs for {case_id}")
    result = run_critique_llm(payload["obs_only"]["observations"], er_result, tl_result, roles_result, case_id,
                              use_llm=llm, claims=claims, previous=[c for c in previous or [] if c.get("findings") is not None],
                              cache_dir=Path(out_dir) if out_dir else None, version=crit_version, schema_path=schema_path)
    mem.save_critique(result)
    _file_trail(mem, case_id, "critique", crit_version, out_dir)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{case_id}_critique_{crit_version}.json"
        p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved → {p}")
    s = result["summary"]
    print(f"  Score: {result['score']:.2f}  {s['blocking']} blocking, {s['warning']} warning, {s['info']} info  "
          f"({s['held']} held, {s['not_checked']} not checked)  model {result['model']}, {result['llm_calls_made']} LLM call(s)")
    if result.get("model_note"):
        print(f"  Note: {result['model_note']}")
    for f in result["findings"][:8]:
        print(f"    [{f['severity']}] {f['about']} -> {f['owner']}: {f['objection'][:110]}")
    return result


def run_showrunner(mem, case_id, critique, versions, out_dir=None, prev_decision=None):
    """The Showrunner (agents/showrunner_v2.py): who fixes what next, whether
    the last fix worked, when to stop. No LLM. versions: {"er", "tl", "roles"}
    as they are now; prev_decision: the last round's decision (its ledger)."""
    from showrunner_v2 import decide, summary_line
    _banner(f"Showrunner — {case_id}  (after {critique.get('critique_version')})")
    result = decide(critique, versions, prev_decision, max_rounds=MAX_LOOPS)
    _file_trail(mem, case_id, "showrunner", critique.get("critique_version") or "", out_dir)
    mem.save_showrunner_run({**result, "action_taken": result["action"],
                             "input_tl_version": critique.get("timeline_version"),
                             "input_crit_version": critique.get("critique_version"),
                             "output_tl_version": critique.get("timeline_version")})
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{case_id}_showrunner_{critique.get('critique_version')}.json"
        p.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"  Saved → {p}")
    print(f"  {summary_line(result)}")
    for t in result.get("targets", [])[:6]:
        print(f"    -> {t['about']}: {t['objection'][:110]}")
    return result

def run_scene_video(case_id, out, db_path=None, timeline=None, critique=None):
    """timeline / critique: the final result the Showrunner kept (the best
    round's); without them, the latest saved."""
    generate_scene_video = _import_video()
    build_scene_specs, scene_db_path = _import_scene_planner()
    if not generate_scene_video:
        return None
    if not build_scene_specs:
        log.warning("[steps] Scene planner unavailable — skipping video for %s", case_id)
        return None
    _banner(f"Scene Reconstruction Video — {case_id}")
    # build_scene_specs re-reads the timeline/critique already saved to
    # forensynth.db -- a fresh, not stale, read -- so that the video is
    # driven by the same physical-vs-reported classification used
    # everywhere else, instead of re-deriving it from the timeline result.
    scene_spec = build_scene_specs(case_id, db_path or scene_db_path, timeline=timeline, critique=critique)
    video_path = generate_scene_video(scene_spec, str(out / "videos"), case_id)
    print(f"  Video  → {video_path}" if video_path else "  Video generation FAILED — see log.")
    return video_path


def run_reconstruction(mem, case_id, out, manifest=None, llm=True, files=None):
    """The interactive reconstruction (agents/reconstruction_builder.py +
    reconstruction_render.py) of the final timeline - the round the
    Showrunner kept: a page to step through every observation, with the real
    video and audio. It replaces the old MP4 scene video."""
    from llm_client import take_trail
    from reconstruction_builder import build_reconstruction
    from reconstruction_render import write
    _banner(f"Interactive reconstruction — {case_id}")
    out_dir = Path(out) / "reports"
    model = build_reconstruction(case_id, report_inputs(mem, case_id, manifest), out_dir, manifest_path=manifest, use_llm=llm,
                                 extra_files=files)
    path = write(model, out_dir, case_id)
    mem.save_trail(case_id, take_trail("reconstruction"), "reconstruction")
    mem.save_reconstruction(case_id, str(path), str(out_dir / f"{case_id}_reconstruction_media"), model)
    print(f"  Page  → {path}  ({len(model['sequence'])} observation(s), {len(model['events'])} event(s); "
          f"narration reworded by the AI for {model['narration_by_llm']})")
    for n in model.get("media_notes", []):
        print(f"  Note: {n}")
    return str(path)


def report_inputs(mem, case_id, manifest=None) -> dict:
    """Everything the agents filed in the memory store for this case."""
    from memory_store import _load
    q = lambda sql: [_load(r["full_json"]) for r in mem._query(sql, (case_id,))]      # noqa: E731
    obs = (mem.load_observations(case_id) or {}).get("observations", [])
    ers = q("SELECT full_json FROM er_runs WHERE case_id=? ORDER BY run_version")
    tls = sorted(q("SELECT full_json FROM timeline_runs WHERE case_id=?"), key=lambda t: int(str(t.get("timeline_version", "V0"))[1:] or 0))
    crits = sorted(q("SELECT full_json FROM critique_runs WHERE case_id=?"), key=lambda c: int(str(c.get("critique_version", "C0"))[1:] or 0))
    decisions = q("SELECT full_json FROM showrunner_runs WHERE case_id=? ORDER BY run_number")
    roles = mem.load_roles(case_id)
    # the final result is the round the Showrunner kept (no step backwards), which need not be the last
    fv = (decisions[-1] if decisions else {}).get("final_versions") or {}
    pick = lambda items, key, want: next((x for x in items if want is not None and x.get(key) == want), items[-1] if items else {})  # noqa: E731
    fir = mem.load_fir_record(case_id) or {}
    fir_rec = {k: fir.get(k) for k in ("fir_number", "police_station", "date_of_report", "informant", "offence",
                                        "incident_location", "incident_start", "incident_end", "extractor")} if fir else {}
    if fir:
        fir_rec["dropped"] = fir.get("dropped") or []      # load_fir_record has already decoded it
    brief = mem.load_case_brief(case_id) or {}
    if manifest and Path(manifest).exists():
        manifest = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
    # the kept round exactly as its Critique saw it, when the memory store has it
    kept = mem.load_rounds(case_id).get(fv.get("critique")) or {}
    return {"observations": obs, "er": kept.get("er") or pick(ers, "run_version", fv.get("er")),
            "tl": kept.get("tl") or pick(tls, "timeline_version", fv.get("timeline")),
            "roles": kept.get("roles") or pick(roles, "round", fv.get("round")),
            "er_versions": ers, "tl_versions": tls, "roles_runs": roles, "critiques": crits, "decisions": decisions,
            "fir_record": fir_rec, "claims": brief.get("claims"), "schema": brief.get("schema"),
            "extractor_runs": mem.load_extractor_runs(case_id), "trails": mem.load_trails(case_id),
            "manifest": manifest if isinstance(manifest, dict) else None}


def run_report(mem, case_id, out, manifest=None, llm=True):
    """The report (agents/report_builder.py + report_render.py) from what the
    agents filed in the memory store: HTML, PDF, the model, the full reasoning log."""
    from report_builder import build_report
    from report_render import write_all
    _banner(f"Report — {case_id}")
    inputs = report_inputs(mem, case_id, manifest)
    model = build_report(case_id, inputs, use_llm=llm)
    paths = write_all(model, Path(out) / "reports", case_id, inputs["trails"])
    own = next((t for t in inputs["trails"] if t["agent"] == "report"), None)
    if own:
        mem.save_trail(case_id, own, "report")
    mem.save_report(case_id, model, str(paths["html"]), str(paths.get("pdf") or ""), str(paths["log"]))
    for k in ("html", "pdf", "model", "log"):
        if paths.get(k):
            print(f"  {k:<6}→ {paths[k]}")
    if paths.get("pdf_error"):
        print(f"  {paths['pdf_error']}")
    for prob in model.get("problems", [])[:5]:
        print(f"  [check] {prob}")
    return str(paths.get("pdf") or paths["html"])

def run_eval(case_id, out, tl_ver, input_path=None):
    # Ground-truth evaluation only applies to synthetic cases generated
    # with a matching <case_id>.json ground truth file - next to the input
    # (e.g. cases_realistic/) or in cases/ - and is skipped quietly otherwise.
    candidates = ([Path(input_path).parent / f"{case_id}.json"] if input_path else []) +                  [Path("cases") / f"{case_id}.json"]
    ground_truth_path = next((p for p in candidates if p.exists()), None)
    if ground_truth_path is None:
        return None
    evaluate_case = _import_evaluator()
    if not evaluate_case:
        return None
    _banner(f"Ground Truth Evaluation — {case_id}")
    # NOTE: the parameter is named timeline_v3_path for interface
    # compatibility, but we pass tl_ver -- the case's actual final
    # version -- since most cases converge at V1 or V2 and never reach V3.
    eval_result = evaluate_case(
        case_id=case_id,
        ground_truth_path=str(ground_truth_path),
        timeline_v3_path=str(out / "timelines" / f"{case_id}_timeline_{tl_ver}.json"),
        output_dir=str(out / "evaluation"),
    )
    log.info("Evaluation: F1=%s result=%s", eval_result.get("f1_score", "N/A"), eval_result.get("result"))
    print(f"  Eval   → F1={eval_result.get('f1_score', 'N/A')}  result={eval_result.get('result')}")

    # ER scored on its own (wrong merges / wrong splits), on the final ER run
    from evaluate_er import evaluate_er_file
    er_files = sorted((out / "er").glob(f"{case_id}_er_v*_output.json"),
                      key=lambda p: int(p.stem.split("_er_v")[1].split("_")[0]))
    if er_files:
        er_eval = evaluate_er_file(str(er_files[-1]), str(ground_truth_path))
        if er_eval:
            eval_result["entity_resolution"] = er_eval
            (out / "evaluation").mkdir(parents=True, exist_ok=True)
            (out / "evaluation" / f"{case_id}_er_eval.json").write_text(
                json.dumps(er_eval, indent=2), encoding="utf-8")
            print(f"  ER     → precision={er_eval['er_precision']}  recall={er_eval['er_recall']}"
                  + (f"  wrong merges: {er_eval['wrong_merges']}" if er_eval["wrong_merges"] else ""))
    return eval_result
