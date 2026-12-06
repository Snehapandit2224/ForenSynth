#!/usr/bin/env python3
"""
Score a finished run against a scenario's answer key - AFTER the pipeline, never during it. This is the only code
that opens scenarios/answer_keys/; nothing in agents/ or pipeline/ reads it.

    python scenarios/score_scenarios.py --case SCN_PARCEL --output <the run's --output folder>

It reports, for the claims and roles the key lists: matched (the run's answer is one the key allows), wrong, or
missing (no claim or person in the run matched the key's text). Claims and people are matched by words (rapidfuzz),
so a low score can also mean a key line matched nothing: the report lists what it matched to.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent
MATCH_AT = 60


def latest(folder: Path, pattern: str) -> dict | None:
    files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def best(text: str, options: dict[str, object]) -> tuple[str | None, float]:
    scored = [(fuzz.token_set_ratio(text.lower(), k.lower()), k) for k in options]
    if not scored:
        return None, 0.0
    score, key = max(scored)
    return (key, score) if score >= MATCH_AT else (None, score)


def score(case_id: str, output: Path) -> dict:
    key = json.loads((ROOT / "answer_keys" / f"{case_id}_answer_key.json").read_text(encoding="utf-8"))
    tl = latest(output / "timelines", f"{case_id}_timeline_V*.json") or {}
    roles = latest(output / "roles", f"{case_id}_roles_round*.json") or {}
    tested = {str(c.get("claim")): c.get("status") for c in tl.get("claims_tested") or []}
    people = {str(p.get("primary_alias")): p for p in roles.get("people") or []}
    rows, ok = [], 0
    for text, allowed in key.get("claims", {}).items():
        hit, s = best(text, tested)
        got = tested.get(hit) if hit else None
        verdict = "missing" if hit is None else "matched" if got in allowed else "wrong"
        ok += verdict == "matched"
        rows.append({"kind": "claim", "key": text, "allowed": allowed, "run": hit, "got": got, "similarity": round(s), "verdict": verdict})
    for name, allowed in key.get("roles", {}).items():
        hit, s = best(name, people)
        got = [r for r in (people[hit].get("roles") or [people[hit].get("role")])] if hit else None
        verdict = "missing" if hit is None else "matched" if set(got or []) & set(allowed) else "wrong"
        ok += verdict == "matched"
        rows.append({"kind": "role", "key": name, "allowed": allowed, "run": hit, "got": got, "similarity": round(s), "verdict": verdict})
    return {"case_id": case_id, "score": round(ok / max(len(rows), 1), 3), "matched": ok, "items": len(rows), "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--case", required=True)
    p.add_argument("--output", required=True, help="the run's --output folder")
    a = p.parse_args()
    res = score(a.case, Path(a.output))
    for r in res["rows"]:
        print(f"  {r['verdict']:8} {r['kind']:5} {r['key'][:60]:60} got={r['got']} allowed={r['allowed']}")
    print(f"{res['case_id']}: {res['matched']}/{res['items']} = {res['score']}")


if __name__ == "__main__":
    main()
