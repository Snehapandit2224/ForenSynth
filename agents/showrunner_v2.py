#!/usr/bin/env python3
"""
ForenSynth - Showrunner (v2)

Runs the loop: who fixes what next, whether the last fix worked, and when to
stop. It does not judge evidence - ER, the Timeline, Roles and the Critique
do - so it uses no LLM: every decision here is bookkeeping and policy that
code can answer exactly, and repeats the same way every time.

Each round, after the Critique:
  1  sort the findings: actionable (blocking / warning, owner er | timeline
     | roles) or for the report only (info; owner none)
  2  update the LEDGER, one entry per finding id, across rounds
  3  for every finding sent to its owner last round, compare that exact item
     between the two versions:
       unchanged, and raised again   -> stood_by (owner and Critique disagree:
                                        an open question with both sides)
       changed back to an earlier    -> flip_flop (open question)
       changed, raised again         -> persists (one more try at most)
       not raised again              -> resolved
  4  worth a rerun: actionable, raised now, not stood_by / flip_flop, sent to
     its owner fewer than MAX_SENT times
  5  the owner: the EARLIEST in the chain ER -> Timeline -> Roles that has one
     (an ER fix changes everything after it; the others' findings wait and
     are seen again by the next Critique). It gets all of its findings.
  6  stop when nothing is worth a rerun, the loop limit or an owner's rerun
     limit is reached, or the last rerun changed nothing at all
  7  finish: the final versions, open questions (each with why), what held,
     the ledger, why it stopped, and CLEAR / PARTIAL / AMBIGUOUS

No step backwards: every round is scored by what the Critique left open in it
- blocking findings first, then warnings, then findings that came back after
being fixed (round_score). If the latest round is worse than an earlier one,
the rerun made things worse: the run stops, and the FINAL RESULT IS THE BEST
ROUND'S - its ER, Timeline and Roles together, never mixed across rounds.
Between equally good rounds the later one is kept.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_client import note as trail_note  # noqa: E402

CHAIN = ("er", "timeline", "roles")
ACTIONS = {"er": "re_run_er", "timeline": "re_run_timeline", "roles": "re_run_roles"}
MAX_SENT = 2                    # times one finding is sent to its owner
MAX_RERUNS = {"er": 2, "timeline": 3, "roles": 3}
MAX_ROUNDS = 3                  # critiques per run


# =============================================================================
# The state of one disputed item in a set of versions
# =============================================================================

def _entity_of(er: dict) -> dict:
    return {m: e["entity_id"] for e in er.get("canonical_entities", []) for m in e.get("mention_ids", [])}


def _event_of(tl: dict) -> dict:
    return {o: e["event_id"] for e in tl.get("events", []) for o in e.get("obs_ids", [])}


def _partition(items, group_of) -> list:
    """How these items are grouped now, independent of group names."""
    groups: dict = {}
    for x in items:
        groups.setdefault(group_of.get(x, f"none:{x}"), []).append(x)
    return sorted(sorted(g) for g in groups.values())


def _link(tl: dict, obs_a, obs_b, kind: str) -> str:
    """The relation now between the events holding these observations."""
    ev = _event_of(tl)
    ea = next((ev[o] for o in obs_a or [] if o in ev), None)
    eb = next((ev[o] for o in obs_b or [] if o in ev), None)
    if not ea or not eb:
        return "missing"
    if ea == eb:
        return "same event"
    if kind == "cause":
        for c in tl.get("causal_links", []):
            if {c.get("source"), c.get("target")} == {ea, eb}:
                return f"{c.get('kind', 'causes')} {'forward' if c['source'] == ea else 'backward'}"
        return "none"
    import networkx as nx
    edges = [x for x in tl.get("timeline_graph", {}).get("edges", []) if x.get("edge_type") != "CAUSAL"]
    if any({x["source"], x["target"]} == {ea, eb} and x.get("relation") == "SIMULTANEOUS" for x in edges):
        return "same_time"
    # the order is kept reduced (A->B->C, no A->C): follow the path
    g = nx.DiGraph((x["source"], x["target"]) for x in edges if x.get("relation") == "BEFORE")
    if ea in g and eb in g:
        if nx.has_path(g, ea, eb):
            return "before"
        if nx.has_path(g, eb, ea):
            return "after"
    return "unordered"


def item_state(f: dict, v: dict) -> str:
    """What the disputed item of finding `f` is in versions v = {er, tl, roles}.
    Two versions with the same state left that item unchanged."""
    about, target, fix = f["about"], f.get("target") or {}, f.get("fix") or {}
    disputes = fix.get("disputes") or [{}]
    d = disputes[0]
    if about == "identity":
        return json.dumps(_partition(target.get("mentions") or fix.get("mentions") or [], _entity_of(v["er"])))
    if about == "same_event":
        return json.dumps(_partition(target.get("obs") or d.get("obs") or [], _event_of(v["tl"])))
    if about in ("role", "role_vs_fir"):
        holder = _entity_of(v["er"])
        ents = {holder.get(m) for m in fix.get("mentions") or []} - {None} or set(fix.get("entities") or [target.get("entity")])
        roles = {p["entity_id"]: p.get("role") for p in (v.get("roles") or {}).get("people", [])}
        return json.dumps(sorted(str(roles.get(e)) for e in ents))
    if d.get("about") == "claim" or about == "claim":
        cid = d.get("claim_id") or target.get("claim")
        return next((c.get("status", "?") for c in v["tl"].get("claims_tested", []) if c.get("claim_id") == cid), "missing")
    if d.get("obs") and d.get("obs_b"):
        return _link(v["tl"], d["obs"], d["obs_b"], "cause" if d.get("about") == "cause" else "order")
    return "unknown"


def versions_signature(v: dict) -> str:
    """Everything the agents decided, in one hash: who is who, which accounts
    make which event, the order, the causes, the claims, the roles."""
    er, tl, roles = v.get("er") or {}, v.get("tl") or {}, v.get("roles") or {}
    key = {
        "people": sorted(sorted(e.get("mention_ids", [])) for e in er.get("canonical_entities", [])),
        "events": sorted(sorted(e.get("obs_ids", [])) for e in tl.get("events", [])),
        "edges": sorted(f"{x['source']}>{x['target']}:{x.get('relation')}:{x.get('kind', '')}"
                        for x in tl.get("timeline_graph", {}).get("edges", [])),
        "claims": sorted(f"{c.get('claim_id')}:{c.get('status')}" for c in tl.get("claims_tested", [])),
        "roles": sorted(f"{p.get('entity_id')}:{p.get('role')}" for p in roles.get("people", [])),
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def owner_reasons(f: dict, v: dict) -> list[str]:
    """What the owner gave for the item the Critique disputes, for an open question."""
    about, target, fix = f["about"], f.get("target") or {}, f.get("fix") or {}
    if about == "identity":
        ms = set(target.get("mentions") or [])
        return [r for e in (v["er"].get("identity_graph") or {}).get("edges", [])
                if e["a"] in ms and e["b"] in ms and e["relation"] == "same" for r in e.get("for", [])][:3]
    if about in ("role", "role_vs_fir"):
        holder = _entity_of(v["er"])
        ents = {holder.get(m) for m in fix.get("mentions") or []} - {None} or {target.get("entity")}
        return [r for p in (v.get("roles") or {}).get("people", []) if p["entity_id"] in ents for r in p.get("role_reasons", [])][:3]
    d = (fix.get("disputes") or [{}])[0]
    if d.get("about") == "claim":
        return next((c.get("for", [])[:3] for c in v["tl"].get("claims_tested", []) if c.get("claim_id") == d.get("claim_id")), [])
    if about == "cause":
        ev = _event_of(v["tl"])
        ea, eb = ev.get((d.get("obs") or [None])[0]), ev.get((d.get("obs_b") or [None])[0])
        return next((c.get("for", [])[:3] for c in v["tl"].get("causal_links", []) if {c.get("source"), c.get("target")} == {ea, eb}), [])
    if about == "same_event":
        obs = set(target.get("obs") or d.get("obs") or [])
        return [r for e in (v["tl"].get("event_graph") or {}).get("edges", [])
                if e.get("kind") == "same_event" and e["a"] in obs and e["b"] in obs for r in e.get("for", [])][:3]
    return []


# =============================================================================
# One round
# =============================================================================

def rerun_worthy(f: dict) -> bool:
    """A finding a rerun can act on: an error (the observations show it is wrong), or a doubt of at least moderate
    strength that comes with a concrete fix (disputes naming what to look at again). A weak doubt, or one with
    nothing to change, is reported but sends nothing back."""
    kind = f.get("kind")
    if kind is None or kind == "error":   # no kind: a code check's finding, or an older one - as before
        return True
    fix = f.get("fix") or {}
    concrete = bool(fix.get("disputes") or fix.get("pairs") or fix.get("mentions") or fix.get("separate"))
    return f.get("strength") in ("strong", "moderate") and concrete


def decide(critique: dict, versions: dict, previous: dict | None = None, max_rounds: int = MAX_ROUNDS) -> dict:
    """The decision after this round's Critique.
    versions: {"er", "tl", "roles"} as they are now; previous: the last
    decision (it carries the ledger, the rerun counts, and the versions'
    signature and items as they were when its targets were sent)."""
    previous = previous or {}
    rnd = previous.get("round", 0) + 1
    ledger = {k: dict(e) for k, e in (previous.get("ledger") or {}).items()}
    reruns = dict(previous.get("reruns") or {o: 0 for o in CHAIN})
    raised = {f["finding_id"]: f for f in critique.get("findings", [])}
    actionable = {k: f for k, f in raised.items() if f["severity"] in ("blocking", "warning") and f["owner"] in CHAIN
                  and rerun_worthy(f)}
    for k, f in raised.items():
        if f["severity"] in ("blocking", "warning") and f["owner"] in CHAIN and k not in actionable:
            trail_note("showrunner", f"round {rnd}", f"{k} ({f['about']}, {f['owner']})", "decided_by_code",
                       "a doubt that is weak or has no concrete fix: reported, not sent back", "no rerun")
    returned: list[str] = []

    # 2-3: the ledger, and whether last round's targets changed
    for k, e in ledger.items():
        if k not in raised:
            if e["status"] not in ("resolved", "stood_by", "flip_flop"):
                e["status"] = "resolved"
                e["resolved_round"] = rnd
            continue
        e["rounds"] = e["rounds"] + [rnd]
        e.update(severity=raised[k]["severity"], objection=raised[k]["objection"], finding=raised[k])
        if e.get("last_sent_round") == rnd - 1:
            now = item_state(raised[k], versions)
            if now == e["sent_state"]:
                e["status"] = "stood_by"
                e["owner_says"] = owner_reasons(raised[k], versions)
            elif now in e.get("history", []):
                e["status"] = "flip_flop"
            else:
                e["status"] = "persists"
            e["history"] = e.get("history", []) + [now]
        elif e["status"] == "resolved":
            e["status"] = "open"                      # back again after it went away
            e["returned"] = e.get("returned", 0) + 1
            returned.append(k)
    for k, f in raised.items():
        if k not in ledger:
            ledger[k] = {"finding_id": k, "about": f["about"], "owner": f["owner"], "first_round": rnd, "rounds": [rnd],
                         "sent": 0, "status": "open", "severity": f["severity"], "objection": f["objection"], "finding": f,
                         "history": [item_state(f, versions)] if f["owner"] in CHAIN else []}

    for k, e in ledger.items():
        if e.get("last_status_noted") != (e["status"], rnd) and (k in raised or e["status"] == "resolved"):
            why = {"stood_by": "its owner kept the same answer after the objection", "flip_flop": "it changed and changed back",
                   "persists": "changed, but raised again", "resolved": "not raised again: fixed",
                   "open": "raised"}.get(e["status"], e["status"])
            if e["status"] != "resolved" or e.get("resolved_round") == rnd:
                trail_note("showrunner", f"round {rnd}", f"{k} ({e['about']}, {e['owner']})",
                     "decided_by_code", why, e["status"])
            e["last_status_noted"] = (e["status"], rnd)

    # 4: what is worth a rerun
    worth = {k: f for k, f in actionable.items()
             if ledger[k]["status"] not in ("stood_by", "flip_flop") and ledger[k]["sent"] < MAX_SENT}
    signature = versions_signature(versions)
    this_round = {"round": rnd, "critique": critique.get("critique_version"), "versions": version_ids(versions),
                  "score": round_score(critique, returned), "returned": returned,
                  "open": [{k: f.get(k) for k in ("finding_id", "about", "owner", "severity", "objection", "target", "fix")}
                           for f in raised.values() if f["severity"] in ("blocking", "warning")]}
    rounds = list(previous.get("rounds") or []) + [this_round]
    base = {"case_id": critique.get("case_id"), "round": rnd, "critique_version": critique.get("critique_version"),
            "timeline_version": critique.get("timeline_version"), "versions_signature": signature, "reruns": reruns,
            "ledger": ledger, "rounds": rounds, "best_round": best_round(rounds)["round"]}

    # 6: when to stop - first, never a step backwards
    best = best_round(rounds)
    if best["round"] != rnd:
        trail_note("showrunner", f"round {rnd}", "no step backwards", "decided_by_code",
                   f"round {rnd} {score_text(this_round['score'])} is worse than round {best['round']} "
                   f"{score_text(best['score'])}: the result of round {best['round']} is kept")
        return finish(base, f"the last rerun made things worse (round {rnd}: {score_text(this_round['score'])}; round "
                            f"{best['round']}: {score_text(best['score'])}): the result of round {best['round']} is kept",
                      worth, versions, critique, keep=best)
    if previous.get("action", "").startswith("re_run") and previous.get("versions_signature") == signature:
        return finish(base, "the last rerun changed nothing: another would repeat it", worth, versions, critique)
    if not worth:
        return finish(base, "no finding is left that a rerun could settle", worth, versions, critique)
    if rnd >= max_rounds:
        return finish(base, f"the loop limit ({max_rounds} rounds) is reached", worth, versions, critique)

    # 5: the earliest owner in the chain that may still rerun
    owner = next((o for o in CHAIN if any(f["owner"] == o for f in worth.values()) and reruns[o] < MAX_RERUNS[o]), None)
    if owner is None:
        return finish(base, "every owner with findings has reached its rerun limit", worth, versions, critique)
    targets = [f for f in worth.values() if f["owner"] == owner]
    for f in targets:
        e = ledger[f["finding_id"]]
        e.update(sent=e["sent"] + 1, last_sent_round=rnd, sent_state=item_state(f, versions))
        e["history"] = list(dict.fromkeys(e.get("history", []) + [e["sent_state"]]))
    reruns[owner] += 1
    waiting = sorted(k for k, f in worth.items() if f["owner"] != owner)
    trail_note("showrunner", f"round {rnd}", f"rerun {owner}", "decided_by_code",
         f"the earliest owner in ER -> Timeline -> Roles with findings to settle; {len(waiting)} later finding(s) wait",
         ", ".join(f["finding_id"] for f in targets))
    return {**base, "action": ACTIONS[owner], "owner": owner,
            "targets": [{"finding_id": f["finding_id"], "about": f["about"], "objection": f["objection"], "fix": f["fix"]}
                        for f in targets],
            "waiting": waiting,
            "reasoning": f"{len(targets)} {owner} finding(s) to settle first"
                         + (f"; {len(waiting)} later in the chain wait for the next critique" if waiting else ""),
            "status": None,
            # what is open after this round (the run goes on): stored with this round's decision
            "open_questions": open_now(base, critique, versions, targets=[f["finding_id"] for f in targets], waiting=waiting)}


def version_ids(v: dict) -> dict:
    """Which ER, Timeline and Roles results a round's Critique saw."""
    er, tl, roles = v.get("er") or {}, v.get("tl") or {}, v.get("roles") or {}
    return {"er": er.get("run_version") or er.get("er_version"), "timeline": tl.get("timeline_version"),
            "roles_round": roles.get("round")}


def round_score(critique: dict, returned: list) -> list:
    """What a round left open, worst first: [blocking, warning or not checked, came back, not checked]. Lower is
    better. A question the Critique could not ask (its quota ran out, a refused answer, no model) counts as a warning:
    an unchecked item is not a clean one, so a round checked less can never look better for it."""
    found = critique.get("findings", [])
    unchecked = len(critique.get("not_checked") or [])
    return [sum(1 for f in found if f["severity"] == "blocking"),
            sum(1 for f in found if f["severity"] == "warning") + unchecked, len(returned), unchecked]


def score_text(score: list) -> str:
    unchecked = score[3] if len(score) > 3 else 0
    return (f"{score[0]} blocking, {score[1]} warning" + (f" (incl. {unchecked} not checked)" if unchecked else "")
            + (f", {score[2]} came back" if score[2] else ""))


def best_round(rounds: list) -> dict:
    """The round that left the least open; the later of equally good ones."""
    return min(reversed(rounds), key=lambda r: r["score"])


def finish(base: dict, why: str, worth: dict, versions: dict, critique: dict, keep: dict | None = None) -> dict:
    """The final record: what is still open, and why. `keep`: an earlier, better
    round whose result is the final one (no step backwards)."""
    trail_note("showrunner", f"round {base['round']}", "finish", "decided_by_code", why)
    if keep is not None:
        return finish_with(base, why, keep, versions, critique)
    open_q = open_now(base, critique, versions, why)

    still = [q for q in open_q if q.get("severity") in ("blocking", "warning")]
    status = ("AMBIGUOUS" if any(q["severity"] == "blocking" for q in still)
              else "PARTIAL" if still or any(q["kind"] != "note" for q in open_q) else "CLEAR")
    if critique.get("mode") == "code_only":
        why += " (the Critique ran without a model: only the certain checks were made)"
        status = "PARTIAL" if status == "CLEAR" else status
    return {**base, "action": "finish", "owner": None, "targets": [], "waiting": [], "reasoning": why, "stop_reason": why,
            "status": status, "open_questions": open_q,
            "held": critique.get("held", []),
            "final_versions": {**version_ids(versions), "critique": critique.get("critique_version"), "round": base["round"]},
            "regressed": False}


def open_now(base: dict, critique: dict, versions: dict, why: str = "", targets=(), waiting=()) -> list[dict]:
    """What is open after this round, each with why: the Critique's findings
    raised this round, and what the agents themselves left open. In a round
    that goes on, a finding sent to its owner is "being_fixed" and one for a
    later owner is "waiting"."""
    ledger = base["ledger"]
    sent, later = set(targets), set(waiting)
    open_q = []
    for k, e in ledger.items():
        if e["status"] == "resolved":
            continue
        raised_now = critique.get("findings") and any(f["finding_id"] == k for f in critique["findings"])
        if not raised_now:
            continue
        f = e["finding"]
        if k in sent:
            kind, note = "being_fixed", f"sent to {f['owner']} with the objection (try {e['sent']} of {MAX_SENT})"
        elif k in later:
            kind, note = "waiting", "waits for the rerun of an agent earlier in the chain"
        elif e["status"] == "stood_by":
            kind, note = "disagreement", f"{f['owner']} kept its answer after the objection"
        elif e["status"] == "flip_flop":
            kind, note = "unsettled", "the answer changed and changed back"
        elif f["owner"] == "none":
            kind, note = "for_the_report", (f.get("fix") or {}).get("open_question") or f["objection"]
        elif f["severity"] == "info":
            kind, note = "note", f["objection"]
        else:
            kind, note = "unsettled", ("sent to its owner twice" if e["sent"] >= MAX_SENT else why)
        open_q.append({"kind": kind, "finding_id": k, "about": f["about"], "owner": f["owner"], "severity": f["severity"],
                       "target": f.get("target"), "critique_says": f["objection"], "owner_says": e.get("owner_says", []),
                       "note": note, "rounds": e["rounds"]})
    er, tl = versions.get("er") or {}, versions.get("tl") or {}
    for q in er.get("open_questions", []):
        open_q.append({"kind": "identity_unresolved", "about": "identity", "note": " / ".join(q.get("labels", [])),
                       "critique_says": "", "owner_says": q.get("for", []) + q.get("against", [])})
    for c in tl.get("claims_tested", []):
        if c.get("status") == "unresolved":
            open_q.append({"kind": "claim_unresolved", "about": "claim", "note": f"{c.get('claim_id')}: {c.get('claim')}",
                           "critique_says": "", "owner_says": c.get("for", []) + c.get("against", [])})
    if tl.get("unresolved_temporal_pairs"):
        open_q.append({"kind": "order_unresolved", "about": "order",
                       "note": f"{len(tl['unresolved_temporal_pairs'])} pair(s) of events whose order is not known",
                       "critique_says": "", "owner_says": []})
    return open_q


def finish_with(base: dict, why: str, keep: dict, versions: dict, critique: dict) -> dict:
    """Finish with an earlier round's result: its open findings are what stays
    open, plus what the later reruns broke."""
    later = {f["finding_id"] for r in base["rounds"] if r["round"] > keep["round"] for f in r["open"]}
    kept = {f["finding_id"] for f in keep["open"]}
    open_q = [{"kind": "unsettled", "finding_id": f["finding_id"], "about": f["about"], "owner": f["owner"],
               "severity": f["severity"], "target": f.get("target"), "critique_says": f["objection"],
               "owner_says": base["ledger"].get(f["finding_id"], {}).get("owner_says", []),
               "note": f"still open in round {keep['round']}, whose result is kept", "rounds": [keep["round"]]}
              for f in keep["open"]]
    broke = sorted(later - kept)
    if broke:
        open_q.append({"kind": "regression", "about": "rerun", "severity": "warning", "owner": "none",
                       "critique_says": f"reruns after round {keep['round']} raised {len(broke)} new problem(s): "
                                        + "; ".join(next(f["objection"] for r in base["rounds"] for f in r["open"]
                                                         if f["finding_id"] == k)[:120] for k in broke[:4]),
                       "owner_says": [], "note": "those reruns were set aside: the result of the better round is kept",
                       "rounds": [r["round"] for r in base["rounds"] if r["round"] > keep["round"]]})
    status = ("AMBIGUOUS" if keep["score"][0] else "PARTIAL")
    return {**base, "action": "finish", "owner": None, "targets": [], "waiting": [], "reasoning": why, "stop_reason": why,
            "status": status, "open_questions": open_q, "held": [],
            "final_versions": {**keep["versions"], "critique": keep["critique"], "round": keep["round"]},
            "regressed": True}


def summary_line(d: dict) -> str:
    if d["action"] == "finish":
        kinds = {}
        for q in d["open_questions"]:
            kinds[q["kind"]] = kinds.get(q["kind"], 0) + 1
        return (f"finish ({d['status']}): {d['reasoning']}; open: "
                + (", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) or "none"))
    return f"{d['action']}: {d['reasoning']}"
