#!/usr/bin/env python3
"""
Critique prompt profile - OFFLINE. Runs the real Critique (its real question selection and prompt builders) on a
saved case with a scripted stand-in model that records every prompt and gives a minimal valid answer. Nothing is
sent anywhere. It measures the PROMPT side exactly (tokens counted with tiktoken o200k_base, the public tokenizer
closest to GPT-OSS's; a few % off at most); the output and reasoning sides cannot be measured offline and are
reported as unavailable - the live Stage C benchmark measures them.

    .venv\\Scripts\\python.exe pipeline/critique_prompt_profile.py                       # the saved test case, both profiles
    .venv\\Scripts\\python.exe pipeline/critique_prompt_profile.py --json out.json

What it reports, per question kind: calls, system tokens (repeated per call), user tokens, and how much of the user
side is the case index; and per profile (baseline: one question per call; optimized: CRITIQUE_BATCH).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "agents", ROOT / "pipeline", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import critique_llm_agent as C  # noqa: E402
import roles_agent as R  # noqa: E402

DEFAULT = {"obs": "output/er_input/CASE_ATM_107_obs_only.json", "er": "output/er_check_v3/CASE_ATM_107_er_output.json",
           "tl": "output/timeline_check/CASE_ATM_107_timeline_V1.json", "claims": "output/er_input/CASE_ATM_107_claims.json"}

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("o200k_base")

    def tokens(text: str) -> int:
        return len(_ENC.encode(text, disallowed_special=()))
    TOKENIZER = "tiktoken o200k_base"
except Exception:                                   # no tokenizer: characters / 4, and said so
    def tokens(text: str) -> int:
        return len(text) // 4
    TOKENIZER = "characters / 4 (tiktoken not installed)"

KIND = {}


def _kinds():
    if not KIND:
        KIND.update({C.IDENTITY_PROMPT: "identity", C.SAME_EVENT_PROMPT: "same_event", C.CAUSE_PROMPT: "cause",
                     C.ORDER_PROMPT: "order", C.CLAIM_PROMPT: "claim", C.ROLE_PROMPT: "role",
                     C.ROLE_VS_FIR_PROMPT: "role_vs_fir", C.STORY_PROMPT: "story", C.SWEEP_PROMPT: "sweep"})
    return KIND


def shown_obs(text: str) -> str:
    """An observation the question shows as evidence (as a real model would cite): from the evidence lines, not the
    claim's own result text."""
    for marker in ("EVENTS IT WAS TESTED AGAINST:", "OTHER EVENTS THAT MAY BEAR ON IT", "INDEX OF THE CASE"):
        if marker in text:
            found = re.findall(r"\bO\d+\b", text.split(marker, 1)[1])
            if found:
                return found[0]
    return (re.findall(r"\bO\d+\b", text) or ["O1"])[0]


class Recorder:
    """A stand-in model: records each prompt, answers with the smallest answer the checks accept."""
    available, model, local, records_calls = True, "offline-recorder", False, True
    context_tokens = 131072

    def __init__(self):
        self.calls = []

    def settings_fingerprint(self, m=None):
        return ""

    def ask(self, system, user, max_tokens=0, schema=None):
        base = system.split("\n\nYou get SEVERAL")[0]
        kind = _kinds().get(base, "?")
        index_part = ""
        if "INDEX OF THE CASE" in user:                 # the index block only: up to the next blank line
            index_part = user.split("INDEX OF THE CASE", 1)[1].split("\n\n", 1)[0]
        tested = (user.split("EVENTS IT WAS TESTED AGAINST:", 1)[1].split("\n\n", 1)[0]
                  if "EVENTS IT WAS TESTED AGAINST:" in user else "")
        self.calls.append({"kind": kind, "system": tokens(system), "user": tokens(user), "index": tokens(index_part),
                           "tested": tokens(tested),
                           "batched": "You get SEVERAL" in system, "items": len(re.findall(r"^ID Q-", user, re.M))})
        o = shown_obs(user)
        one ={"case_against": [f"{o}: x"], "case_for": [f"{o}: y"], "verdict": "holds", "strength": "moderate",
               "kind": "none", "objection": "", "separate": [], "missed_events": [],
               "better_supported": "evidence", "matters": False}
        if kind == "order":
            return {"pairs": [{"pair": q, **one} for q in re.findall(r"^(Q\d+):", user, re.M)]}
        if kind == "story":
            return {"problems": []}
        if kind == "sweep":          # links two index events to each claim (a realistic load for the claim questions)
            lines = re.findall(r"^(E\d+) \S+(?: \S+)? (O\d+)", user.split("CLAIMS:")[0], re.M)[:2]
            claims = re.findall(r"^(C\w*\d+\w*):", user.split("CLAIMS:")[1], re.M)
            return {"links": [{"claim": c, "events": [e for e, _ in lines],
                               "why": (lines[0][1] + ": same act") if lines else ""} for c in claims]}
        if "You get SEVERAL" in system:
            out = []
            for block in re.split(r"\n\n---\n\n", user):
                m = re.search(r"^ID (Q-\w+)", block, re.M)
                if m:
                    ob = shown_obs(block)
                    out.append({"id": m.group(1), **one, "case_against": [f"{ob}: x"], "case_for": [f"{ob}: y"]})
            return {"items": out}
        return one


def load(paths: dict):
    rd = lambda k: json.loads((ROOT / paths[k]).read_text(encoding="utf-8"))  # noqa: E731
    obs, er, tl = rd("obs"), rd("er"), rd("tl")
    obs = obs.get("observations", obs) if isinstance(obs, dict) else obs
    claims = rd("claims") if paths.get("claims") and (ROOT / paths["claims"]).exists() else None
    claims = claims.get("claims", claims) if isinstance(claims, dict) else claims
    roles = R.run(obs, er, tl, "PROFILE", llm=None)            # no model: every role unknown (fewer role questions)
    return obs, er, tl, roles, claims


def profile(batch: int, data) -> dict:
    obs, er, tl, roles, claims = data
    old = C.CRITIQUE_BATCH
    C.CRITIQUE_BATCH = batch
    try:
        rec = Recorder()
        res = C.run(obs, er, tl, roles, "PROFILE", llm=rec, claims=claims, cache_path=None)
    finally:
        C.CRITIQUE_BATCH = old
    by = defaultdict(lambda: {"calls": 0, "system": 0, "user": 0, "index": 0, "tested": 0, "items": 0})
    for c in rec.calls:
        b = by[c["kind"]]
        b["calls"] += 1
        b["system"] += c["system"]
        b["user"] += c["user"]
        b["index"] += c["index"]
        b["tested"] += c["tested"]
        b["items"] += c["items"] or 1
    total_in = sum(c["system"] + c["user"] for c in rec.calls)
    return {"critique_batch": batch, "calls": len(rec.calls), "questions": res["summary"]["questions"],
            "input_tokens": total_in, "system_tokens": sum(c["system"] for c in rec.calls),
            "index_tokens": sum(c["index"] for c in rec.calls), "by_kind": dict(by),
            "not_checked": len(res["not_checked"]), "max_prompt": max((c["system"] + c["user"] for c in rec.calls), default=0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k, v in DEFAULT.items():
        ap.add_argument(f"--{k}", default=v)
    ap.add_argument("--batch", type=int, default=4, help="CRITIQUE_BATCH of the optimized profile")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    data = load({k: getattr(a, k) for k in DEFAULT})
    out = {"tokenizer": TOKENIZER, "measured": "prompt side only (offline); output and reasoning: unavailable offline",
           "baseline": profile(1, data), "optimized": profile(a.batch, data)}
    for name in ("baseline", "optimized"):
        p = out[name]
        print(f"\n{name} (CRITIQUE_BATCH={p['critique_batch']}): {p['calls']} calls, {p['questions']} questions, "
              f"input {p['input_tokens']} tokens (system {p['system_tokens']}, case index {p['index_tokens']}), "
              f"largest prompt {p['max_prompt']}")
        for k, b in sorted(p["by_kind"].items()):
            print(f"  {k:12} calls={b['calls']:3} items={b['items']:3} system={b['system']:6} user={b['user']:7} index={b['index']:6} tested_events={b['tested']:6}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
