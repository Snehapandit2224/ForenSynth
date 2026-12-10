"""ForenSynth evaluation - command line. Local and deterministic by default: zero external API calls.

  evaluate one case (after its run):
    python -m evaluation.run_eval evaluate --key <answer_key.json> --db forensynth.db
        [--overlay <case>_gt_annotations.json] [--manifest <case folder>/case_manifest.json]
        [--reviews <case>_reviews.json] [--ledger output/_quota/ledger.json] [--out output/evaluation]
        [--judge ollama:<model>]
  empty annotation overlay for a human:
    python -m evaluation.run_eval template --key <answer_key.json> --out <case>_gt_annotations.json
  across cases:      python -m evaluation.run_eval aggregate output/evaluation/*_eval.json
  compare runs:      python -m evaluation.run_eval compare runA_eval.json runB_eval.json
  annotator agreement: python -m evaluation.run_eval agreement reviews_a.json reviews_b.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evaluation.run_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--key", required=True)
    e.add_argument("--db", default="forensynth.db")
    e.add_argument("--case")
    e.add_argument("--overlay")
    e.add_argument("--manifest")
    e.add_argument("--reviews")
    e.add_argument("--ledger", default="output/_quota/ledger.json")
    e.add_argument("--config")
    e.add_argument("--out", default="output/evaluation")
    e.add_argument("--similarity", choices=["minilm", "tokens"], default="minilm",
                   help="tokens: word overlap instead of MiniLM (tests only; the report records it)")
    e.add_argument("--judge", help="optional local judge, e.g. ollama:llama3.1:8b (off by default)")
    t = sub.add_parser("template")
    t.add_argument("--key", required=True)
    t.add_argument("--out", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("files", nargs="+")
    a.add_argument("--out")
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    g = sub.add_parser("agreement")
    g.add_argument("a")
    g.add_argument("b")
    args = ap.parse_args(argv)

    if args.cmd == "evaluate":
        from .evaluate import evaluate_case
        from .report import summary, write
        judge = None
        if args.judge:
            if not args.judge.startswith("ollama:"):
                ap.error("--judge must be ollama:<model> (a local model; no API judge)")
            from .judge import OllamaJudge
            judge = OllamaJudge(args.judge.split(":", 1)[1])
        rep, reviews = evaluate_case(args.key, args.db, args.case, args.overlay, args.manifest, args.reviews,
                                     args.ledger, args.config, args.similarity, judge)
        paths = write(rep, args.out, reviews)
        sys.stdout.write(summary(rep))
        print("\nWritten:", json.dumps(paths, indent=1))
    elif args.cmd == "template":
        from .convert_key import load, template
        Path(args.out).write_text(json.dumps(template(load(args.key)), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Annotation overlay template written to {args.out}: fill it in, then pass it with --overlay.")
    elif args.cmd == "aggregate":
        from .aggregate import aggregate
        out = aggregate(args.files)
        text = json.dumps(out, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
    elif args.cmd == "compare":
        from .aggregate import compare_runs
        print(json.dumps(compare_runs(args.files), indent=2))
    elif args.cmd == "agreement":
        from .agreement import agreement
        print(json.dumps(agreement(args.a, args.b), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
