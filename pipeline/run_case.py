#!/usr/bin/env python3
r"""
ForenSynth - run_case.py
Runs the complete pipeline loop for a single case.

    ER -> Timeline -> Critique -> Showrunner -> (loop back if needed) -> done

The loop runs on the LangGraph orchestrator in graph.py; --legacy runs the
original for-loop below instead (kept for comparison). Both call the same
stage functions in steps.py.

Usage:
    python pipeline/run_case.py --input cases/CASE_ATM_001_obs_only.json
    python pipeline/run_case.py --case CASE_ATM_001
    python pipeline/run_case.py --input cases/CASE_ATM_001_obs_only.json --no-llm
    python pipeline/run_case.py --input cases/CASE_ATM_001_obs_only.json --legacy

    # raw evidence: field agents -> merge -> the same loop
    python pipeline/run_case.py --case CASE_FIR_001 --fir samples/fir/FIR_001_chain_snatching.txt \\
        --text-inputs samples/fir/FIR_001_witness_statement.txt samples/fir/FIR_001_chat.json
    python pipeline/run_case.py --case CASE_MULTI_001 \\
        --obs-files cases/CASE_ENRON_001_obs_only.json cases/CASE_LIBRISPEECH_001_obs_only.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Windows consoles default to a legacy codepage (cp1252) that can't encode
# the "→" characters used throughout the pipeline's print() output, which
# crashes every run with a UnicodeEncodeError. Force UTF-8 stdout/stderr.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
from llm_client import fill_from_env_file  # noqa: E402
_filled = fill_from_env_file(_root / ".env")      # a blank variable never hides a key in .env
if _filled:
    print(f"[NOTE] {', '.join(_filled)} existed but were empty: taken from .env")


def missing_field_keys(evidence: dict) -> list:
    """(agent, key variable) for each field agent this evidence needs whose Groq key is not set. Names only."""
    from llm_router import key_for
    need = [a for a, k in (("fir", "fir"), ("text", "text"), ("audio", "audio_manifest")) if evidence.get(k)]
    return [(a, key_for(a, "groq")[1]) for a in need if not key_for(a, "groq")[0]]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger("forensynth.run_case")

from steps import (  # noqa: E402
    MAX_LOOPS, _banner, clear_case_outputs, run_critique, run_er, run_eval,
    run_reconstruction, run_report, run_roles, run_showrunner, run_timeline,
)


def _next_tl(v):
    try: return f"V{int(v.lstrip('V')) + 1}"
    except: return "V2"


def main():
    p = argparse.ArgumentParser(description="ForenSynth Full Pipeline Loop")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--input", help="Path to obs_only JSON (first run)")
    group.add_argument("--case",  help="Case ID already in DB - or, with raw evidence below, "
                                       "the ID of the new case to build from it")
    ev = p.add_argument_group("raw evidence (runs the field agents first; needs --case)")
    ev.add_argument("--manifest", help="The case manifest (agents/field_agents/evidence_manifest.py): lists the FIR, text, "
                                       "audio and video, with where and when each was collected")
    ev.add_argument("--fir", help="FIR text file - anchors the case (fir_agent.py)")
    ev.add_argument("--text-inputs", "--text-dir", dest="text_inputs", nargs="+",
                    help="Text evidence files, or folders of them (text_agent.py)")
    ev.add_argument("--audio-manifest", "--audio-dir", dest="audio_manifest", nargs="+",
                    help="Recordings for audio_agent.py: manifest JSON lists "
                         '[{"path", "start_time", "location", "source"}, ...], '
                         "or folders of per-recording *manifest*.json")
    ev.add_argument("--obs-files", nargs="+", help="Ready-made obs_only files to merge in")
    ev.add_argument("--video", help="A video clip, or a folder of a case's clips (video agent)")
    ev.add_argument("--enable-video", action="store_true",
                    help="Run the video agent on the case's video (calls the Gemini API; off by default)")
    p.add_argument("--no-llm",  action="store_true")
    p.add_argument("--output",  default="./output")
    p.add_argument("--db",      default=str(_root / "forensynth.db"), help="Path to forensynth.db (default: the project folder's, which the dashboard reads)")
    p.add_argument("--skip-video",  action="store_true", default=False,
                   help="Skip scene-reconstruction video generation")
    p.add_argument("--skip-report", action="store_true", default=False,
                   help="Skip explainability PDF report generation")
    p.add_argument("--skip-eval",   action="store_true", default=False,
                   help="Skip ground-truth evaluation")
    p.add_argument("--legacy", action="store_true", default=False,
                   help="Run the original for-loop orchestrator instead of the LangGraph one (graph.py)")
    args = p.parse_args()
    if not (args.input or args.case or args.manifest):
        p.error("give --input, --case or --manifest")
    if args.input and args.manifest:
        p.error("--input is a ready-made case; --manifest builds one")

    out = Path(args.output)
    evidence = {"fir": args.fir, "text": args.text_inputs,
                "audio_manifest": args.audio_manifest, "obs_files": args.obs_files,
                "video": args.video}
    if args.manifest:
        sys.path.insert(0, str(_root / "agents" / "field_agents"))
        from evidence_manifest import ManifestError, entries_of, load_case_manifest, pipeline_evidence
        try:
            manifest = load_case_manifest(args.manifest)
        except ManifestError as exc:
            p.error(str(exc))
        for w in manifest["warnings"]:
            print(f"[WARNING] {w}")
        # what is also given on the command line wins
        evidence = {**pipeline_evidence(manifest), **{k: v for k, v in evidence.items() if v}}
        fir = entries_of(manifest, "fir")
        if fir and evidence["fir"] == fir[0]["path"]:
            evidence["fir_evidence_id"] = fir[0]["evidence_id"]
        if evidence.get("video") and not args.enable_video:
            print("[WARNING] The manifest lists video: add --enable-video to analyse it.")
        args.case = args.case or manifest["case_id"]
    # a run with models never quietly runs a field agent without its model: stop now, naming the missing key
    llm = not args.no_llm
    missing = missing_field_keys(evidence) if llm else []
    if missing:
        p.error("no API key for " + ", ".join(f"the {a} agent ({k})" for a, k in missing) +
                ": it would run without its model. Put the key in .env, or run with --no-llm on purpose.")
    if any(evidence.values()):
        if not args.case:
            p.error("raw evidence needs --case <new case id>")
        if args.legacy:
            p.error("--legacy runs the loop only; evidence intake needs the graph")

    if not args.legacy:
        from graph import run_pipeline
        try:
            run_pipeline(args.input, args.case, evidence=evidence,
                         enable_video=args.enable_video,
                         llm=llm, output=args.output, db=args.db,
                         local_llm=not args.no_llm,
                         skip_video=args.skip_video, skip_report=args.skip_report,
                         skip_eval=args.skip_eval)
        except (FileNotFoundError, LookupError, RuntimeError) as exc:
            print(f"[ERROR] {exc}"); sys.exit(1)
        return

    from memory_store import ForenSynthMemory
    mem = ForenSynthMemory(args.db)

    # ── Load / register case ──────────────────────────────────────────────────
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"[ERROR] File not found: {input_path}"); sys.exit(1)
        with open(input_path) as f:
            obs_data = json.load(f)
        mem.save_case(obs_data)
        case_id = obs_data["case_id"]
    else:
        case_id  = args.case
        obs_data = mem.load_observations(case_id)
        if not obs_data:
            print(f"[ERROR] Case {case_id} not in DB. Use --input first.")
            sys.exit(1)

    _banner(f"ForenSynth Pipeline — {case_id}")
    print(f"  LLM     : {'ENABLED' if llm else 'DISABLED'}")
    print(f"  Output  : {out}")
    print(f"  Max loops: {MAX_LOOPS}")

    # ── Start clean: every run is ER v1 / V1 / C1 (same as graph.py) ─────────
    mem.reset_case_results(case_id)
    clear_case_outputs(out, case_id)

    # ── Step 1: ER ────────────────────────────────────────────────────────────
    er_result = run_er(mem, obs_data, not args.no_llm, run_version=1, out_dir=out / "er")
    er_ver = 1

    # ── Main loop: Timeline -> Roles -> Critique -> Showrunner ────────────────
    # (the same rules as pipeline/graph.py: the Showrunner chooses the owner;
    # only that owner is given its findings; downstream agents rerun after it)
    tl_result = roles_result = critique = None
    tl_ver = None
    prev_decision = None
    critiques_by_round, showrunner_by_round = {}, {}
    rerun = "timeline"                  # what runs next: timeline (and Roles after it) or roles alone
    snapshots = {}                      # each round's ER, Timeline and Roles: the final result is the best round's

    def sent(owner):
        return list((prev_decision or {}).get("targets") or []) if (prev_decision or {}).get("owner") == owner else []

    while True:
        rnd = len(critiques_by_round) + 1
        if rerun == "timeline":
            tl_ver = f"V{int((tl_ver or 'V0')[1:]) + 1}"
            print(f"\n  Round {rnd}/{MAX_LOOPS}")
            tl_result = run_timeline(mem, case_id, er_ver, tl_ver, out_dir=out / "timelines", llm=not args.no_llm,
                                     previous=tl_result, disputes=[d for f in sent("timeline") for d in f["fix"].get("disputes", [])])
        holder = {m: e["entity_id"] for e in er_result.get("canonical_entities", []) for m in e.get("mention_ids", [])}
        objections = {holder[m]: f["objection"] for f in sent("roles") for m in f["fix"].get("mentions", []) if m in holder}
        roles_result, er_result, tl_result = run_roles(mem, case_id, er_ver, er_result, tl_result, out_dir=out / "roles",
                                                       llm=not args.no_llm, objections=objections or None, round_no=rnd)
        crit_ver = f"C{rnd}"
        critique = run_critique(mem, case_id, tl_ver, crit_ver, tl_result=tl_result, out_dir=out / "critiques",
                                llm=not args.no_llm, er_result=er_result, roles_result=roles_result,
                                previous=list(critiques_by_round.values()), er_ver=er_ver)
        critiques_by_round[f"critique_{crit_ver.lower()}"] = critique
        snapshots[crit_ver] = {"er": er_result, "tl": tl_result, "roles": roles_result}
        mem.save_round(case_id, rnd, crit_ver, er_result, tl_result, roles_result)
        prev_decision = run_showrunner(mem, case_id, critique, {"er": er_result, "tl": tl_result, "roles": roles_result},
                                       out_dir=out / "showrunner", prev_decision=prev_decision)
        showrunner_by_round[f"showrunner_{crit_ver.lower()}"] = prev_decision
        action = prev_decision["action"]
        if action == "finish":
            _banner(f"FINISHED — {case_id}  [{prev_decision['status']}]")
            print(f"  Why it stopped: {prev_decision['reasoning']}")
            for q in prev_decision["open_questions"][:12]:
                print(f"  [{q['kind']}] {q['about']}: {(q.get('critique_says') or q.get('note') or '')[:120]}")
            break
        if action == "re_run_er":
            er_ver += 1
            er_objections = {m: f["objection"] for f in sent("er") for m in f["fix"].get("mentions", [])}
            er_result = run_er(mem, obs_data, not args.no_llm, run_version=er_ver, previous=er_result,
                               targets=sorted(er_objections) or None, out_dir=out / "er", objections=er_objections or None)
            rerun = "timeline"
        else:
            rerun = "timeline" if action == "re_run_timeline" else "roles"

    # no step backwards: the round the Showrunner kept is the final result
    fv = (prev_decision or {}).get("final_versions") or {}
    if fv.get("critique") in snapshots and fv.get("critique") != crit_ver:
        er_result, tl_result, roles_result = (snapshots[fv["critique"]][k] for k in ("er", "tl", "roles"))
        tl_ver = fv.get("timeline") or tl_ver
        mem.save_er_result(er_result, run_version=fv.get("er") or 1)
        mem.save_timeline(tl_result)
        print(f"  Final result: round {fv.get('round')} ({fv['critique']}, timeline {tl_ver}) - later reruns made things worse")
    from llm_client import unload_all
    unload_all()

    # ── Post-pipeline outputs: scene video + explainability report ─────────────
    # Runs once the loop above has stopped — no_action, open questions, or the
    # C3 version ceiling all fall through to here since none of those paths
    # re-enter the loop. Everything is passed in from memory; nothing is
    # re-read from the JSON files already written to disk.
    if not args.skip_video:
        run_reconstruction(mem, case_id, out, manifest=getattr(args, "manifest", None), llm=not args.no_llm)
    if not args.skip_report:
        run_report(mem, case_id, out, manifest=getattr(args, "manifest", None), llm=not args.no_llm)
    if not args.skip_eval:
        run_eval(case_id, out, tl_ver, input_path=args.input)

    # ── Final status ──────────────────────────────────────────────────────────
    mem.print_status(case_id)


if __name__ == "__main__":
    main()