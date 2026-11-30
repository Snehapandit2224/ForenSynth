"""Command line (python -m forensynth ...).

  run <bundle> [--config cfg.yaml] [--provider groq|gemini|ollama|scripted|replay|none] [--pause]
  answer <bundle> --question Q --option H1 --by NAME --reason "..."    (re-runs with the answer)
  eval <bundle> --key key.json            ablate <bundle> --key key.json
  demo <dir>                              guards

The process re-executes itself with PYTHONHASHSEED=0 so set and dict iteration can never change
results between runs (I8; v1 changed results with the hash seed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _ensure_hash_seed() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        env = dict(os.environ, PYTHONHASHSEED="0")
        sys.exit(subprocess.call([sys.executable, "-m", "forensynth"] + sys.argv[1:], env=env))


def _cfg(args):
    from forensynth.config import load_config
    cfg = load_config(args.config)
    if getattr(args, "provider", None):
        cfg.llm.provider = args.provider
    if getattr(args, "script", None):
        if not getattr(args, "provider", None):
            cfg.llm.provider = "scripted"
        cfg.llm.script_path = args.script
        cfg.asr_backend = "scripted"
        cfg.detector = "scripted"
    return cfg


def _answers_file(cfg, bundle: Path) -> Path:
    import yaml
    case_id = yaml.safe_load((bundle / "case.yaml").read_text(encoding="utf-8"))["case_id"]
    return Path(cfg.runs_dir) / case_id / "answers.json"


def main(argv=None) -> int:
    _ensure_hash_seed()
    ap = argparse.ArgumentParser(prog="forensynth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "answer", "eval", "ablate"):
        p = sub.add_parser(name)
        p.add_argument("bundle", type=Path)
        p.add_argument("--config")
        p.add_argument("--provider")
        p.add_argument("--script", help="scripted model replies (demo and tests only)")
        if name == "run":
            p.add_argument("--pause", action="store_true", help="stop at human review and ask in this terminal")
        if name == "answer":
            p.add_argument("--question", required=True)
            p.add_argument("--option", required=True)
            p.add_argument("--by", required=True)
            p.add_argument("--reason", required=True)
        if name in ("eval", "ablate"):
            p.add_argument("--key", required=True, type=Path)
    d = sub.add_parser("demo")
    d.add_argument("dir", type=Path)
    sub.add_parser("guards")
    args = ap.parse_args(argv)

    if args.cmd == "guards":
        from forensynth.guards import main as guards_main
        return guards_main()
    if args.cmd == "demo":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from examples.demo_case import build_demo
        b = build_demo(args.dir)
        print(f"demo bundle: {b}\nrun it:  python -m forensynth run {b} --script {args.dir / 'script.json'}")
        return 0

    cfg = _cfg(args)
    from forensynth.pipeline import run_bundle, run_interactive
    if args.cmd == "run":
        answers_path = _answers_file(cfg, args.bundle)
        answers = json.loads(answers_path.read_text(encoding="utf-8")) if answers_path.is_file() else []
        if args.pause:
            cfg.pause_for_review = True
            p = run_interactive(cfg, args.bundle, _ask_in_terminal)
        else:
            p = run_bundle(cfg, args.bundle, answers)
        print("\n".join(p.log))
        if p.answers:
            answers_path.parent.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps(p.answers, indent=2), encoding="utf-8")
        open_q = [q.question_id for q in p.questions if not q.answer]
        if open_q:
            print(f"open questions: {open_q}  (answer with: python -m forensynth answer {args.bundle} "
                  f"--question <id> --option <label> --by <name> --reason <text>)")
        return 0
    if args.cmd == "answer":
        answers_path = _answers_file(cfg, args.bundle)
        answers = json.loads(answers_path.read_text(encoding="utf-8")) if answers_path.is_file() else []
        p = run_bundle(cfg, args.bundle, answers)
        q = next((q for q in p.questions if q.question_id == args.question), None)
        opt = next((o for o in (q.options if q else []) if o.label == args.option), None)
        if not opt or not opt.constraint:
            print(f"no option {args.option!r} for question {args.question!r}")
            return 1
        answers.append({"question_id": q.question_id, "option": opt.label, "by": args.by, "reason": args.reason,
                        "constraint": opt.constraint.model_dump(mode="json")})
        answers_path.parent.mkdir(parents=True, exist_ok=True)
        answers_path.write_text(json.dumps(answers, indent=2), encoding="utf-8")
        p = run_bundle(cfg, args.bundle, answers)
        print("\n".join(p.log))
        return 0
    if args.cmd == "eval":
        from forensynth.eval.harness import evaluate_run
        p = run_bundle(cfg, args.bundle)
        print(json.dumps(evaluate_run(p.out_dir, args.key), indent=2))
        return 0
    if args.cmd == "ablate":
        from forensynth.eval.harness import ablate
        print(json.dumps(ablate(cfg, args.bundle, args.key), indent=2))
        return 0
    return 1


def _ask_in_terminal(questions):
    for q in questions:
        print(f"\n{q['question_id']}: {q['question']}\n  why: {q['reason']}\n  evidence: {q['evidence_ids']}")
        for o in q["options"]:
            print(f"  [{o['label']}] {o['consequences']}")
    qid = input("\nquestion id to answer (blank to leave all unresolved): ").strip()
    if not qid:
        return None
    return {"question_id": qid, "option": input("option label: ").strip(), "by": input("your name: ").strip(),
            "reason": input("reason: ").strip()}
