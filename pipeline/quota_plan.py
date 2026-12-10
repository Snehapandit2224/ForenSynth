"""
Quota plan: what one case takes from each provider quota pool - per agent, input / visible output / reasoning tokens
and requests, as optimistic, expected and worst-case figures - against the per-minute and daily limits in
config/llm_models.json (safety margin kept). Asks no model.

Every figure carries where it comes from:
  measured     the quota ledger's provider-counted usage (input, output, reasoning) from live calls
  offline      measured offline from the real prompt builders (the Critique prompt profile: exact tokenizer)
  historical   from saved trails of earlier runs (characters / 4; older prompts, sometimes another model)
  assumed      a stated assumption (reasoning per call by effort level, retry rate, cache hits, ...)
  unavailable  nothing to go on: shown as unavailable, never as zero
Batching is modelled as fewer requests, NOT proportionally fewer tokens: each batch repeats its system prompt and
header, the items and answers are as long, and reasoning grows with the batch. Reruns are modelled from the item
cache and the targeted Critique: a later round re-asks only what changed (a share given by --changed).

    .venv\\Scripts\\python.exe pipeline/quota_plan.py --case CASE_ATM_107 --profile optimized --rounds 2
    .venv\\Scripts\\python.exe pipeline/quota_plan.py --case SCN_PARCEL --profile optimized --calls fir=6,text=10,audio=0
    .venv\\Scripts\\python.exe pipeline/quota_plan.py --json plan.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "agents")]

import llm_router as LR  # noqa: E402

CASE = "CASE_ATM_107"
AGENTS = ("fir", "text", "audio", "video", "case_brief", "er", "timeline", "roles", "critique")
FIELD_MODEL = {"fir": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
               "text": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
               "audio": os.environ.get("AUDIO_GROQ_MODEL", "openai/gpt-oss-120b"), "video": "gemini-3.8-flash"}
TRAILS = {
    "fir": "output/fir_brief_check*/{case}_fir_trail.json",
    "text": "output/text_check*/{case}_TEXT_text_trail.json",
    "audio": "output/audio_check*/{case}*_audio_trail.json",
    "video": "output/video_check*/{case}/{case}_video_trail.json",
    "timeline": "output/timeline_check/{case}_timeline_V1_trail.json",
    "er": "output/er_check_v3/{case}_er_cache.json",
}
CRITIQUE_PROFILE = ROOT / "output" / "_quota" / "critique_profile.json"
# requests per agent with nothing saved (assumed, from the last counts in this project): say so in the plan
ASSUMED_CALLS = {"case_brief": 6, "roles": 12, "critique": 40}
ASSUMED_INPUT = 2500                                    # tokens per call with nothing saved
ASSUMED_OUTPUT = (150, 400, 900)                        # visible answer per call (optimistic, expected, worst)
# reasoning / thinking per call by setting (assumed until the ledger has measured it)
REASONING = {"medium": (300, 800, 2000), "low": (150, 400, 1000), "high": (800, 2000, 5000), None: (0, 0, 0)}
THINKING = {"low": (100, 400, 1200), "medium": (300, 1000, 3000), "high": (800, 2500, 6000), None: (0, 0, 0)}
RETRY = (0.0, 0.08, 0.25)                               # share of calls asked again (a refused or malformed answer)
INPUT_SPREAD = {"measured": (0.95, 1.0, 1.15), "offline": (0.97, 1.0, 1.1), "historical": (0.85, 1.0, 1.3),
                "assumed": (0.7, 1.0, 1.6)}
VIDEO_TOKENS_PER_SEC = 263                              # assumed: Gemini's documented rate at default resolution
# batched steps: the profile's batch variable, and the share of the agent's calls it covers when no trail says
BATCHED = {"timeline": [("FORENSYNTH_PLACE_BATCH", "place"), ("FORENSYNTH_CLAIM_BATCH", "claims")],
           "er": [("FORENSYNTH_ER_TARGET_BATCH", "er")], "roles": [("FORENSYNTH_ROLE_BATCH", "roles")],
           "critique": [("FORENSYNTH_CRITIQUE_BATCH", "critique")]}
RERUN_OWNERS = ("timeline", "er", "roles", "critique")  # the agents a rerun round asks again


def _tokens(text: str) -> int:
    try:
        import tiktoken
        return len(tiktoken.get_encoding("o200k_base").encode(text, disallowed_special=()))
    except Exception:
        return len(text) // 4


def latest(pattern: str) -> Path | None:
    files = sorted(ROOT.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def from_trail(path: Path | None) -> dict | None:
    """Historical: calls, input/output per call (tokenized), system share, and the step mix."""
    if not path:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "calls" in data:
        calls = data["calls"] or []
        if not calls:
            return None
        sys_t = sum(_tokens(str(c.get("system", ""))) for c in calls)
        inp = sys_t + sum(_tokens(str(c.get("user", ""))) for c in calls)
        out = sum(_tokens(json.dumps(c.get("answer"))) for c in calls)
        steps: dict = {}
        for c in calls:
            s = str(c.get("system", ""))
            st = "place" if "You get one ACCOUNT" in s else "claims" if "You test ONE claim" in s else "other"
            steps[st] = steps.get(st, 0) + 1
        models = sorted({str(c.get("model")) for c in calls})
        return {"calls": len(calls), "input": inp / len(calls), "system": sys_t / len(calls), "output": out / len(calls),
                "steps": steps, "source": f"historical: {path.relative_to(ROOT)} (models {', '.join(models)})"}
    answers = [v for k, v in data.items() if k != "_meta"]          # a cache: requests known, sizes not
    return {"calls": len(answers), "input": None, "system": None, "output": None, "steps": {},
            "source": f"historical: {path.relative_to(ROOT)} (a cache: request count only)"}


def from_ledger(reg: LR.ModelRegistry, agent: str) -> dict | None:
    """Measured: provider-counted usage of this agent's calls in the ledger (events that carry their detail)."""
    path = Path(os.environ.get("LLM_QUOTA_LEDGER", LR.LEDGER_FILE))
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    ev = [e[3] for g in data.values() for e in g.get("events", []) if len(e) > 3 and e[2] == agent and isinstance(e[3], dict)]
    if not ev:
        return None
    n = len(ev)
    return {"per_call": {k: sum(int(e.get(k) or 0) for e in ev) / n for k in ("input", "output", "reasoning", "cached")},
            "calls_seen": n, "source": f"measured: {n} live call(s) in the ledger"}


def critique_offline(profile_name: str) -> dict | None:
    if not CRITIQUE_PROFILE.exists():
        return None
    data = json.loads(CRITIQUE_PROFILE.read_text(encoding="utf-8"))
    p = data.get("optimized" if profile_name == "optimized" else "baseline")
    if not p or not p.get("calls"):
        return None
    return {"calls": p["calls"], "input": p["input_tokens"] / p["calls"], "system": p["system_tokens"] / p["calls"],
            "source": f"offline: the real Critique prompts on a saved case ({data.get('tokenizer')}), "
                      f"CRITIQUE_BATCH={p.get('critique_batch')}"}


def batch_sizes(profile: str) -> dict:
    import execution_profile as EP
    return {k: int(v) for k, v in EP.profiles()[profile].items() if k.endswith("_BATCH")}


def model_of(reg, agent):
    if agent in FIELD_MODEL:
        return FIELD_MODEL[agent]
    route, _ = reg.route(agent, zero_cost=True)
    return route[0] if route else None


def plan_agent(reg, agent: str, case: str, profile: str, rounds: int, changed: tuple, overrides: dict,
               video_seconds: float | None) -> dict:
    model = model_of(reg, agent)
    spec = reg.models.get(model, {}) if model else {}
    st = reg.settings(agent, model) if model else {}
    src: dict = {}
    trail = from_trail(latest(TRAILS[agent].format(case=case))) if agent in TRAILS else None
    off = critique_offline(profile) if agent == "critique" else None
    led = from_ledger(reg, agent)
    # requests (first pass, unbatched)
    if agent in overrides:
        calls, src["calls"] = overrides[agent], "given (--calls)"
    elif off:
        calls, src["calls"] = off["calls"], off["source"]
    elif trail:
        calls, src["calls"] = trail["calls"], trail["source"]
    elif agent in ASSUMED_CALLS:
        calls, src["calls"] = ASSUMED_CALLS[agent], "assumed (nothing saved for this case)"
    else:
        return {"agent": agent, "model": model, "unavailable": "no saved trail for this case and no --calls given: "
                "requests and tokens unavailable (not zero)", "sources": {"calls": "unavailable"}}
    # input per call
    if led:
        inp, kind = led["per_call"]["input"], "measured"
        src["input"] = led["source"]
    elif off:
        inp, kind = off["input"], "offline"
        src["input"] = off["source"]
    elif trail and trail.get("input"):
        inp, kind = trail["input"], "historical"
        src["input"] = trail["source"]
    else:
        inp, kind = ASSUMED_INPUT, "assumed"
        src["input"] = f"assumed ({ASSUMED_INPUT} per call)"
    system = (off or trail or {}).get("system") or min(600, inp * 0.2)
    # output and reasoning per call
    if led:
        o = led["per_call"]["output"] - led["per_call"]["reasoning"]
        out3, src["output"] = (o * 0.9, o, o * 1.3), led["source"]
        r = led["per_call"]["reasoning"]
        rea3, src["reasoning"] = (r * 0.8, r, r * 1.5), led["source"]
    else:
        if trail and trail.get("output"):
            o = trail["output"]
            out3, src["output"] = (o * 0.8, o, o * 1.4), trail["source"]
        else:
            out3, src["output"] = ASSUMED_OUTPUT, "assumed"
        if spec.get("provider") == "groq":
            rea3 = REASONING.get(st.get("reasoning_effort"), REASONING["medium"])
            src["reasoning"] = f"assumed (reasoning_effort {st.get('reasoning_effort')}): unmeasured until a live call"
        elif spec.get("provider") == "gemini":
            rea3 = THINKING.get(st.get("thinking_level"), THINKING["low"])
            src["reasoning"] = f"assumed (thinking_level {st.get('thinking_level')}): unmeasured until a live call"
        else:
            rea3, src["reasoning"] = (0, 0, 0), "local model: no quota"
    # video frames
    frames = (0, 0, 0)
    if agent == "video":
        if video_seconds:
            v = video_seconds * VIDEO_TOKENS_PER_SEC
            frames, src["video_frames"] = (v * 0.9, v, v * 1.2), f"assumed: {video_seconds:.0f} s x {VIDEO_TOKENS_PER_SEC} tokens/s"
        else:
            src["video_frames"] = "unavailable: give --video-seconds (the ledger measures them on a live run)"
    # batching: fewer requests; tokens fall only by the repeated system prompt; reasoning grows with the batch
    sizes = batch_sizes(profile)
    batched_items = 0
    req_saved = 0
    batches = 0
    eff_size = 1
    for var, step in BATCHED.get(agent, []):
        size = sizes.get(var, 1)
        if size <= 1 or agent == "critique" and off:              # the Critique's offline count already batches
            continue
        n = (trail or {}).get("steps", {}).get(step) if step in ("place", "claims") else calls
        n = n if n is not None else calls
        b = math.ceil(n / size)
        batched_items += n
        batches += b
        req_saved += n - b
        eff_size = size
    first_req = calls - req_saved
    sys_saved = req_saved * system
    # reasoning per batched request: 1 + 0.5 per extra item (expected), the full sum (worst), 1 + 0.3 (optimistic)
    def rea_total(i):
        per = rea3[i]
        if not batches:
            return per * calls
        growth = (1 + 0.3 * (eff_size - 1), 1 + 0.5 * (eff_size - 1), eff_size)[i]
        return per * (calls - batched_items) + per * growth * batches
    # rounds: the first pass in full; each later round re-asks a share of the rerun owners' items (cache + targeted)
    later = (rounds - 1) if agent in RERUN_OWNERS else 0
    if agent == "critique" and os.environ.get("FORENSYNTH_CRITIQUE_TARGETED") != "1" and profile != "optimized":
        changed_share = (1.0, 1.0, 1.0)                          # untargeted: every round reviews everything again
        src["rounds"] = "baseline: each Critique round reviews everything again"
    elif later:
        changed_share = changed
        src["rounds"] = (f"assumed: each of {later} later round(s) re-asks {changed[0]:.0%} / {changed[1]:.0%} / "
                         f"{changed[2]:.0%} of items (item cache; targeted Critique)")
    else:
        changed_share = changed
        src["rounds"] = "first pass only (a rerun does not ask this agent again)"
    scen = {}
    for i, name in enumerate(("optimistic", "expected", "worst")):
        mult = 1 + changed_share[i] * later
        retry = 1 + RETRY[i]
        spread = INPUT_SPREAD[kind][i]
        input_t = (inp * spread * calls - sys_saved) * mult * retry + frames[i]
        output_t = out3[i] * calls * mult * retry
        reasoning_t = rea_total(i) * mult * retry
        requests = first_req * mult * retry
        scen[name] = {"requests": round(requests), "input": round(input_t), "output": round(output_t),
                      "reasoning": round(reasoning_t), "total": round(input_t + output_t + reasoning_t)}
    src["retries"] = f"assumed: {RETRY[0]:.0%} / {RETRY[1]:.0%} / {RETRY[2]:.0%} of calls asked again"
    src["batching"] = (f"{req_saved} request(s) saved by batching; tokens saved only by the repeated system prompt "
                       f"(~{round(sys_saved)}); reasoning grows with the batch") if req_saved else "no batching"
    return {"agent": agent, "model": model, "provider": spec.get("provider"), "first_pass_requests": first_req,
            "system_per_call": round(system), "sources": src, "scenarios": scen,
            "reserve_per_call": (round(inp) + int(st.get("answer_budget") or 0)) if spec.get("reserve_max_tokens") else None}


def pools(reg, rows: list[dict]) -> dict:
    """Per quota pool (project|model): the agents in it, its limits, and what one case takes, per scenario."""
    out: dict = {}
    for r in rows:
        if r.get("unavailable") or not r.get("model") or r.get("provider") in (None, "ollama"):
            continue
        agent = r["agent"]
        provider = r["provider"]
        envs = reg.key_envs(agent, provider) if agent not in FIELD_MODEL else [reg.key_env(agent, provider)]
        group = reg.quota_group(r["model"], agent, envs[0])
        g = out.setdefault(group, {"agents": [], "rpm": reg.limit(r["model"], "rpm"), "rpd": reg.limit(r["model"], "rpd"),
                                   "tpm": reg.limit(r["model"], "tpm"), "tpd": reg.limit(r["model"], "tpd"),
                                   "scenarios": {}, "reserve_per_call": r.get("reserve_per_call"),
                                   "failover_only": [reg.quota_group(r["model"], agent, e) for e in envs[1:]],
                                   "daily_failover": bool((reg.data.get("daily_limit_failover") or {}).get(agent))})
        g["agents"].append(agent)
        for name, s in r["scenarios"].items():
            t = g["scenarios"].setdefault(name, {"requests": 0, "tokens": 0})
            t["requests"] += s["requests"]
            t["tokens"] += s["total"]
    for g in out.values():
        for name, t in g["scenarios"].items():
            fits = [x for x in ((g["rpd"] / max(1, t["requests"])) if g["rpd"] else None,
                                (g["tpd"] / max(1, t["tokens"])) if g["tpd"] else None) if x is not None]
            t["cases_per_day"] = round(min(fits), 2) if fits else None      # below 1: the case needs > 1 day of quota
            t["days_needed"] = math.ceil(1 / min(fits)) if fits and min(fits) < 1 else (1 if fits else None)
            # per-minute pacing: Groq reserves prompt + answer budget; the minute's tokens bound the calls per minute
            per_min = []
            if g["rpm"]:
                per_min.append(g["rpm"])
            if g["tpm"] and g.get("reserve_per_call"):
                per_min.append(max(1, g["tpm"] // max(1, g["reserve_per_call"])))
            t["min_minutes"] = round(t["requests"] / min(per_min), 1) if per_min else None
    return out


def plan(case: str = CASE, profile: str = "baseline", rounds: int = 1, changed=(0.15, 0.3, 1.0), overrides=None,
         video_seconds: float | None = None) -> dict:
    reg = LR.ModelRegistry()
    rows = [plan_agent(reg, a, case, profile, rounds, changed, overrides or {}, video_seconds) for a in AGENTS]
    return {"case": case, "profile": profile, "rounds": rounds, "rows": rows, "pools": pools(reg, rows),
            "note": "figures are per complete case (first pass + later rounds); see each row's sources"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", default=CASE)
    ap.add_argument("--profile", default="baseline", choices=["baseline", "optimized"])
    ap.add_argument("--rounds", type=int, default=2, help="pipeline rounds: the first pass + reruns")
    ap.add_argument("--changed", default="0.15,0.3,1.0", help="share of items a later round re-asks: optimistic,expected,worst")
    ap.add_argument("--calls", default="", help="agent=N,... requests of a first pass (for a case with no saved trails)")
    ap.add_argument("--video-seconds", type=float, default=None)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    kv = {k: int(v) for k, v in (x.split("=") for x in a.calls.split(",") if x)}
    p = plan(a.case, a.profile, a.rounds, tuple(float(x) for x in a.changed.split(",")), kv, a.video_seconds)
    print(f"case {p['case']}, profile {p['profile']}, {p['rounds']} round(s) - tokens: input / visible output / reasoning "
          f"(optimistic | expected | worst)\n")
    for r in p["rows"]:
        if r.get("unavailable"):
            print(f"{r['agent']:<11} {str(r['model']):<22} UNAVAILABLE - {r['unavailable']}\n")
            continue
        s = r["scenarios"]
        print(f"{r['agent']:<11} {str(r['model']):<22} requests {s['optimistic']['requests']} | {s['expected']['requests']} | "
              f"{s['worst']['requests']}")
        for name in ("optimistic", "expected", "worst"):
            x = s[name]
            print(f"    {name:<10} in {x['input']:>8}  out {x['output']:>7}  reasoning {x['reasoning']:>7}  total {x['total']:>8}")
        for k, v in r["sources"].items():
            print(f"    - {k}: {v}")
        print()
    print("per quota pool (limits with the safety margin kept):")
    for name, g in p["pools"].items():
        lim = f"rpm {g['rpm']}, rpd {g['rpd']}, tpm {g['tpm']}, tpd {g['tpd'] or 'unknown'}"
        print(f"  {name}  [{', '.join(g['agents'])}]  {lim}")
        for sc, t in g["scenarios"].items():
            per_day = "unknown (no daily limit known)" if t["cases_per_day"] is None else (
                f"{t['cases_per_day']} case(s)/day" + (f" - needs {t['days_needed']} day(s) of this pool's quota: "
                                                       "the run pauses and resumes after the reset"
                                                       if t["days_needed"] and t["days_needed"] > 1 else ""))
            pace = f"; at least {t['min_minutes']} min of calls (per-minute limits)" if t["min_minutes"] is not None else ""
            print(f"      {sc:<10} {t['requests']:>5} req {t['tokens']:>8} tok -> {per_day}{pace}")
        for f in g["failover_only"]:
            why = ("an outage, a refused key, or this pool's daily limit" if g.get("daily_failover")
                   else "an outage or a refused key")
            print(f"      backup pool {f}: takes over on {why} - not counted as capacity here")
    if a.json:
        Path(a.json).write_text(json.dumps(p, indent=1), encoding="utf-8")
    return p


if __name__ == "__main__":
    main()
