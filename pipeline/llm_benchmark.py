"""
Model benchmark for the reasoning questions: the same saved prompts to each model, answers scored against the
answer key. Nothing here is fed back into the pipeline; the answer key is for scoring only.

  build   saved prompts -> output/benchmark_llm/<case>_items.json
          - Timeline: the prompts of a saved Timeline trail (claims, placement, causes), exactly as asked
          - ER: pair questions rebuilt by code from the observations (no model), for the person pairs a saved ER
            run asked about (only WHICH pairs are taken from it, never what the model answered)
          Labels: "gold" where the answer key says it outright (the claims in score_timeline.CLAIM_MAP); otherwise
          "proposed" by code from the answer key (its events, causes and how each person appears in each file),
          every one marked needs_review; "ambiguous" where code cannot tell (no label, reason given). Never from a
          model's earlier answer.
  run     ask each model; score; write per-model results. --dry-run: what it would ask and the quota it needs,
          asking nothing. Cloud models need --confirm-synthetic (only synthetic, non-confidential evidence may go
          to free-tier APIs) and API keys in the environment; every call goes through the quota ledger.

    .venv\\Scripts\\python.exe pipeline/llm_benchmark.py build
    .venv\\Scripts\\python.exe pipeline/llm_benchmark.py run --models gemini-3.5-flash-lite,openai/gpt-oss-120b --dry-run
    .venv\\Scripts\\python.exe pipeline/llm_benchmark.py run --models gemini-3.5-flash-lite --tasks claims,place --limit 20 --confirm-synthetic
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "agents"), str(ROOT / "agents" / "field_agents")]

import er_agent as E  # noqa: E402
import identity_graph as G  # noqa: E402
import llm_router as LR  # noqa: E402
import timeline_llm_agent as T  # noqa: E402

CASE = "CASE_ATM_107"
OUT = ROOT / "output" / "benchmark_llm"
KEY = ROOT / "cases_design" / "CASE_ATM_001" / "answer_keys" / f"{CASE}_answer_key.json"
OBS = ROOT / "output" / "er_input" / f"{CASE}_obs_only.json"
TRAIL = ROOT / "output" / "timeline_check" / f"{CASE}_timeline_V1_trail.json"
ER_RUN = ROOT / "output" / "er_check_v3" / f"{CASE}_er_output.json"
SCORER = ROOT / "output" / "timeline_check" / "score_timeline.py"
WINDOW_SEC = 35 * 60                      # an observation is about a key event within this much of its time
CAUSE_KIND = {"causes": "causes", "triggers": "causes", "informs": "causes", "enables": "enables",
              "motive": "motive", "precedes": "none"}
TASKS = {"claims": (T.CLAIM_FORMAT, "status"), "place": (T.PLACE_FORMAT, "event"),
         "cause": (T.CAUSE_FORMAT, "relation"), "er": (E.PAIR_FORMAT, "relation")}


def _epoch(text):
    try:
        return datetime.fromisoformat(str(text)[:19]).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) > 3}


def _task_of(system: str) -> str | None:
    if "You test ONE claim" in system:
        return "claims"
    if "You get one ACCOUNT" in system:
        return "place"
    if "did the first LEAD" in system:
        return "cause"
    return None


# =============================================================================
# Labels from the answer key
# =============================================================================

class Key:
    def __init__(self, key: dict, observations: list[dict]):
        self.key, self.obs = key, {o["obs_id"]: o for o in observations}
        self.events = {e["event_id"]: e for e in key["events"]}
        self.causes = {(c["from"], c["to"]): c["kind"] for c in key["causes"]}

    def event_of_obs(self, oid: str) -> tuple[str | None, str]:
        """(the key event an observation is about, or None; why): its file's key events, those at its time if it
        has one, then the one whose description shares clearly the most words with what the observation says."""
        o = self.obs.get(oid)
        if not o:
            return None, f"{oid} unknown"
        cands = [g for g, e in self.events.items() if o.get("evidence_id") in (e.get("evidence") or [])]
        t = _epoch(o.get("timestamp")) if o.get("timestamp") else None
        if t is not None:
            cands = [g for g in cands if self.events[g].get("time") and abs(_epoch(self.events[g]["time"]) - t) <= WINDOW_SEC]
        if len(cands) == 1:
            return cands[0], "the only key event of its file" + (" at its time" if t is not None else "")
        g, why = _clear_best(_words(o.get("content")), {g: _words(self.events[g]["what"]) for g in cands})
        return g, f"{oid}: {why}"

    def events_of_block(self, block: str) -> set[str]:
        return {g for oid in re.findall(r"\bO\d+\b", block) if (g := self.event_of_obs(oid)[0])}

    def person_of(self, m) -> str | None:
        """The key person a mention is, from how the key says each person appears in the mention's file."""
        own = _words(" ".join([m.label, m.name or ""] + [str(x) for x in (m.stated_names or []) + (m.described or [])
                                                         + (m.looks or []) + (m.contacts or [])]
                              + [str(a[2]) for a in (m.acts or []) if len(a) > 2]))
        own |= {re.sub(r"\D", "", str(c))[-10:] for c in m.contacts or [] if len(re.sub(r"\D", "", str(c))) >= 8}
        cands = {}
        for pid, p in self.key["people"].items():
            if p.get("kind", "person") != "person":
                continue                                  # a person mention is never an organisation
            said = str((p.get("appears_as") or {}).get(m.file) or "")
            if said:
                digits = {d[-10:] for d in re.findall(r"\d[\d ]{7,}\d", said) for d in [re.sub(r"\D", "", d)]}
                cands[pid] = _words(said + " " + p.get("name", "")) | digits
        return _clear_best(own, cands)[0]


def _clear_best(own: set, cands: dict) -> tuple[str | None, str]:
    """The candidate sharing clearly the most words (at least 2, more than the next), or None."""
    ranked = sorted(((len(own & w), c) for c, w in cands.items()), reverse=True)
    if not ranked:
        return None, "no key entry in its file"
    if ranked[0][0] >= 2 and (len(ranked) == 1 or ranked[0][0] > ranked[1][0]):
        return ranked[0][1], f"description shares {ranked[0][0]} words"
    return None, f"no clear match among {len(ranked)} key entries"


def _claim_map() -> dict:
    spec = importlib.util.spec_from_file_location("score_timeline", SCORER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {cid: truth for ids in mod.CLAIM_MAP.values() for cid, truth in ids.items()}


def label_claim(user: str, key: Key, gold: dict) -> dict:
    m = re.search(r"CLAIM (C\d+): ([^\n]*)", user)
    cid, text = (m.group(1), m.group(2)) if m else (None, "")
    if cid in gold:
        return {"id": f"claim:{cid}", "label": gold[cid], "label_kind": "gold", "needs_review": False}
    best = max(((len(_words(text) & _words(c["claim"])) / max(1, len(_words(text) | _words(c["claim"]))), c)
                for c in key.key["fir_claims"]), key=lambda x: x[0], default=(0, None))
    if best[0] >= 0.4:
        return {"id": f"claim:{cid}", "label": best[1]["truth"], "label_kind": "proposed", "needs_review": True,
                "why": f"closest key claim ({best[0]:.2f} word overlap): {best[1]['claim']}"}
    return {"id": f"claim:{cid}", "label": None, "label_kind": "ambiguous", "needs_review": True,
            "why": "no key claim states it: a detail the key does not judge"}


def label_place(user: str, key: Key) -> dict:
    acc = re.search(r"ACCOUNT:\n\s*(O\d+)", user)
    oid = acc.group(1) if acc else None
    out = {"id": f"place:{oid}"}
    g, why = key.event_of_obs(oid) if oid else (None, "no account")
    blocks = {e: b for e, b in re.findall(r"^(E\d+):\n((?:  .*\n?)+)", user.split("EVENTS:", 1)[-1], re.M)}
    if g is None:
        return {**out, "label": None, "label_kind": "ambiguous", "needs_review": True, "why": why}
    hits = [e for e, b in blocks.items() if g in key.events_of_block(b)]
    if len(hits) == 1:
        return {**out, "label": hits[0], "label_kind": "proposed", "needs_review": True, "why": f"{oid} is key event {g}"}
    if not hits:
        return {**out, "label": "none", "label_kind": "proposed", "needs_review": True,
                "why": f"{oid} is key event {g}; no listed event is"}
    return {**out, "label": None, "label_kind": "ambiguous", "needs_review": True, "why": f"several events hold {g}"}


def label_causes(user: str, key: Key) -> list[dict]:
    out = []
    for q, x, y, block in re.findall(r"(Q\d+): first (E\d+), then (E\d+)[^\n]*\n((?:.*\n?)*?)(?=\nQ\d+:|\Z)", user):
        first, _, second = block.partition(f"{y}:\n")
        gx, gy = key.events_of_block(first), key.events_of_block(second)
        ox, oy = sorted(re.findall(r"O\d+", first))[:2], sorted(re.findall(r"O\d+", second))[:2]
        item = {"pair": q, "id": f"cause:{'+'.join(ox)}>{'+'.join(oy)}"}
        if len(gx) != 1 or len(gy) != 1:
            out.append({**item, "label": None, "label_kind": "ambiguous", "needs_review": True,
                        "why": f"key events: first {sorted(gx) or 'none'}, second {sorted(gy) or 'none'}"})
            continue
        a, b = gx.pop(), gy.pop()
        kind = "none" if a == b else CAUSE_KIND.get(key.causes.get((a, b), "precedes"), "none")
        out.append({**item, "label": kind, "label_kind": "proposed", "needs_review": True,
                    "why": f"key {a} -> {b}: {key.causes.get((a, b), 'no link')}"})
    return out


# =============================================================================
# build
# =============================================================================

def build(args) -> Path:
    observations = json.loads(Path(args.obs).read_text(encoding="utf-8"))["observations"]
    key = Key(json.loads(Path(args.key).read_text(encoding="utf-8")), observations)
    gold = _claim_map()
    items, seen = [], set()
    trail = json.loads(Path(args.trail).read_text(encoding="utf-8"))
    for c in trail.get("calls", []):
        task = _task_of(c.get("system") or "")
        if not task or (task, c["user"]) in seen:
            continue
        seen.add((task, c["user"]))
        # the prompt as the agent sends it now, with the question as it was asked
        system = {"claims": T.CLAIM_PROMPT, "place": T.PLACE_PROMPT, "cause": T.CAUSE_PROMPT}[task]
        user = c["user"].split("\n\nYour last answer had these problems:")[0]
        if task == "claims":
            items.append({"task": task, "system": system, "user": user, **label_claim(user, key, gold)})
        elif task == "place":
            items.append({"task": task, "system": system, "user": user, **label_place(user, key)})
        else:
            pairs = label_causes(user, key)
            if pairs:
                items.append({"task": task, "system": system, "user": user, "id": "causes:" + pairs[0]["id"],
                              "pairs": pairs, "label_kind": "proposed", "needs_review": True})
    # ER pairs, rebuilt by code
    r = E.Resolver(observations, E.CachedLLM(None))
    r.rule_edges()
    asked = json.loads(Path(args.er_run).read_text(encoding="utf-8"))["identity_graph"]["edges"] \
        if Path(args.er_run).exists() else []
    for e in asked:
        a, b = r.by_id.get(e["a"]), r.by_id.get(e["b"])
        if not a or not b or a.entity_type != G.PERSON or b.entity_type != G.PERSON or e.get("source") == "rule":
            continue
        user = f"X:\n{r.profile([a.mention_id])}\n\nY:\n{r.profile([b.mention_id])}"
        hints = sorted(set(G.clues(a, b)))
        if hints:
            user += f"\n\nmeasured: {'; '.join(hints)}"
        pa, pb = key.person_of(a), key.person_of(b)
        lab = ({"label": "same" if pa == pb else "different", "label_kind": "proposed", "needs_review": True,
                "why": f"key: {a.label} is {pa}, {b.label} is {pb}"} if pa and pb else
               {"label": None, "label_kind": "ambiguous", "needs_review": True,
                "why": f"not matched to a key person: {', '.join(x.label for x, p in ((a, pa), (b, pb)) if not p)}"})
        items.append({"task": "er", "system": E.PAIR_PROMPT, "user": user, "id": f"er:{a.mention_id}|{b.mention_id}", **lab})
    n_of: dict = {}
    for i in items:                                       # one account or claim asked in several runs: one id each
        n_of[i["id"]] = n_of.get(i["id"], 0) + 1
        if n_of[i["id"]] > 1:
            i["id"] += f"#{n_of[i['id']]}"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.case}_items.json"
    path.write_text(json.dumps({"case_id": args.case, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "sources": {"trail": str(args.trail), "key": str(args.key), "er_pairs_from": str(args.er_run)},
                                "items": items}, indent=1, ensure_ascii=False), encoding="utf-8")
    review = [i for i in items if i.get("needs_review")]
    (OUT / f"{args.case}_to_review.json").write_text(json.dumps(
        [{k: v for k, v in i.items() if k not in ("system", "user")} for i in review], indent=1, ensure_ascii=False),
        encoding="utf-8")
    counts = {}
    for i in items:
        kinds = [p["label_kind"] for p in i["pairs"]] if "pairs" in i else [i["label_kind"]]
        for k in kinds:
            counts.setdefault(i["task"], {}).setdefault(k, 0)
            counts[i["task"]][k] += 1
    print(json.dumps(counts, indent=1))
    print(f"{len(items)} prompts -> {path}\nlabels to review by hand -> {OUT / (args.case + '_to_review.json')}")
    return path


# =============================================================================
# run
# =============================================================================

def score(item: dict, answer: dict | None) -> list[dict]:
    """One row per labelled question: the label, what the model said, right or not (None: no label to score)."""
    field = TASKS[item["task"]][1]
    if item["task"] == "cause":
        got = {str(p.get("pair")): p for p in (answer or {}).get("pairs") or [] if isinstance(p, dict)}
        rows = []
        for p in item["pairs"]:
            said = str((got.get(p["pair"]) or {}).get(field) or "").lower() or None
            rows.append({"id": p["id"], "label": p["label"], "label_kind": p["label_kind"], "said": said,
                         "right": None if p["label"] is None else said == p["label"]})
        return rows
    said = (answer or {}).get(field)
    said = str(said).strip().upper() if item["task"] == "place" and said else (str(said).lower() if said else None)
    label = item["label"].upper() if item["task"] == "place" and item.get("label") else item.get("label")
    return [{"id": item["id"], "label": item.get("label"), "label_kind": item["label_kind"], "said": said,
             "right": None if label is None else said == label}]


def run(args, clients: dict | None = None) -> dict:
    data = json.loads(Path(args.items).read_text(encoding="utf-8"))
    tasks = set(args.tasks.split(",")) if args.tasks else set(TASKS)
    items = [i for i in data["items"] if i["task"] in tasks]
    if args.limit:
        per: dict = {}
        items = [i for i in items if per.setdefault(i["task"], []).append(i) or len(per[i["task"]]) <= args.limit]
    reg = LR.ModelRegistry()
    led = LR.ledger()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    tokens = sum(LR._tokens(i["system"] + i["user"]) for i in items)
    plan = {"items": len(items), "by_task": {t: sum(1 for i in items if i["task"] == t) for t in sorted(tasks)},
            "prompt_tokens_per_model": tokens, "models": {}}
    for m in models:
        spec = reg.spec(m)
        plan["models"][m] = {"provider": spec["provider"], "calls": len(items),
                             "rpd_limit_with_margin": reg.limit(m, "rpd"), "tpd_limit_with_margin": reg.limit(m, "tpd"),
                             "used_today": led.usage(m) if spec["provider"] != "ollama" else None}
    if args.dry_run:
        print(json.dumps(plan, indent=1))
        return plan
    cloud = [m for m in models if reg.spec(m)["provider"] != "ollama"]
    if cloud and not args.confirm_synthetic:
        raise SystemExit(f"{', '.join(cloud)}: free-tier cloud models. Only synthetic, non-confidential evidence may "
                         f"be sent: confirm with --confirm-synthetic.")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for m in models:
        router = LR.Router("benchmark", [m], reg, led, clients)
        if not router.available:
            print(f"{m}: not available (API key set? quota left today?) - skipped")
            continue
        rows, started = [], time.time()
        for n, item in enumerate(items, 1):
            answer = router.ask(item["system"], item["user"], 2500, TASKS[item["task"]][0])
            for row in score(item, answer):
                rows.append({**row, "task": item["task"], "answered": answer is not None})
            if answer is None and not router.available:
                print(f"{m}: stopped after {n} item(s) - {router.events[-1]['why'] if router.events else 'unavailable'}")
                break
        res = {"model": m, "time_sec": round(time.time() - started, 1), "rows": rows, "fallback_events": router.events}
        res["accuracy"] = {}
        for t in sorted({r["task"] for r in rows}):
            for kind in ("gold", "proposed"):
                scored = [r for r in rows if r["task"] == t and r["label_kind"] == kind and r["right"] is not None]
                if scored:
                    res["accuracy"][f"{t}/{kind}"] = {"right": sum(r["right"] for r in scored), "of": len(scored)}
            res["accuracy"][f"{t}/unanswered"] = sum(1 for r in rows if r["task"] == t and not r["answered"])
        (OUT / f"{data['case_id']}_results_{m.replace('/', '_').replace(':', '_')}.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        summary[m] = res["accuracy"]
    print(json.dumps(summary, indent=1))
    print("proposed labels are not yet reviewed: read their accuracy as a rough guide only")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--case", default=CASE)
    b.add_argument("--obs", default=str(OBS))
    b.add_argument("--key", default=str(KEY))
    b.add_argument("--trail", default=str(TRAIL))
    b.add_argument("--er-run", dest="er_run", default=str(ER_RUN))
    r = sub.add_parser("run")
    r.add_argument("--items", default=str(OUT / f"{CASE}_items.json"))
    r.add_argument("--models", required=True, help="comma-separated ids from config/llm_models.json")
    r.add_argument("--tasks", default="", help="comma-separated: " + ",".join(TASKS))
    r.add_argument("--limit", type=int, default=0, help="at most this many prompts per task")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--confirm-synthetic", action="store_true")
    args = ap.parse_args(argv)
    return build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()
