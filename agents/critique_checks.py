"""
ForenSynth - the Critique's code half: what is certain, what to question, and
what an answer becomes.

  certain_findings()  checks that need no judgement: a loop in the order, an
                      effect before its cause, a claim "supported" by nothing
                      but the FIR, references to things that do not exist
  select_items()      what the LLM is asked about, most at stake first,
                      capped: people joined from several mentions, events
                      joined from several sources, causes, orders that a
                      cause or claim rests on, claim results, roles
  finding()           a verdict -> a finding: severity, owner, the exact fix
  score()             one number from the findings, by code

The Critique never changes a result. A finding names what is wrong, why
(citing observations), whose it is (er | timeline | roles | none) and what to
ask again; the Showrunner decides what to rerun.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import identity_graph as IG

MAX_ITEMS = 36                  # LLM questions per critique (order pairs count one per batch)
ORDERS_PER_CALL = 4
SOLID_WEIGHT = 0.9              # a link this strong, with no clash, is not questioned
MAX_PARTS = 6                   # parts of one person shown

SEVERITY = {("wrong", "strong"): "blocking", ("wrong", "moderate"): "warning", ("wrong", "weak"): "warning",
            ("doubtful", "strong"): "warning", ("doubtful", "moderate"): "warning", ("doubtful", "weak"): "info"}
OWNER = {"identity": "er", "same_event": "timeline", "order": "timeline", "cause": "timeline", "claim": "timeline",
         "role": "roles", "role_vs_fir": "roles", "story": "timeline", "structure": "timeline"}


def stable_id(about: str, *parts) -> str:
    """The same problem keeps its id across reruns: built from observation
    and mention ids, which do not change, never from event or entity ids."""
    key = "|".join(",".join(sorted(map(str, p))) if isinstance(p, (list, set, tuple)) else str(p) for p in parts)
    return f"F-{about}-{hashlib.sha1(key.encode()).hexdigest()[:8]}"


@dataclass
class Item:
    """One thing to ask the LLM about."""
    about: str                  # identity | same_event | cause | order | claim | role | role_vs_fir | story
    tier: int                   # 0 first: flagged; 1 touches a suspect or a claim; 2 weak links; 3 the rest
    key: str                    # stable id of the finding it may become
    data: dict = field(default_factory=dict)
    clues: list = field(default_factory=list)       # what code measured, shown to the LLM


# =============================================================================
# Reading the results
# =============================================================================

class Case:
    """ER, Timeline and Roles results, indexed."""

    def __init__(self, observations, er_result, tl_result, roles_result, claims=None):
        self.obs = {str(o["obs_id"]): o for o in observations}
        self.er, self.tl, self.roles = er_result, tl_result, roles_result or {"people": []}
        self.claims = {c.get("claim_id"): c for c in claims or []}
        graph = er_result.get("identity_graph") or {}
        self.mentions = {m["mention_id"]: IG.Mention(**m) for m in graph.get("mentions", [])}
        self.id_edges = {e["pair"]: e for e in graph.get("edges", [])}
        self.fragile = [set(g) for g in graph.get("fragile") or []]
        self.entities = {e["entity_id"]: e for e in er_result.get("canonical_entities", [])}
        self.events = {e["event_id"]: e for e in tl_result.get("events", [])}
        self.order_ids = [e["event_id"] for e in tl_result.get("events", [])]
        self.event_of = {o: e["event_id"] for e in tl_result.get("events", []) for o in e["obs_ids"]}
        state = tl_result.get("event_graph") or {}
        self.tl_edges = state.get("edges", [])
        self.role_of = {p["entity_id"]: p for p in self.roles.get("people", [])}
        self.flagged_obs = set()          # what the agents' own reviews left open
        for q in er_result.get("open_questions", []):
            a, b = q["pair"].split("|")
            self.flagged_obs |= {f"M:{a}", f"M:{b}"}
        # accounts joined although something said they cannot be one event
        # (an uncertain ORDER says nothing about whether accounts are one event)
        for c in state.get("contradictions", []) or []:
            self.flagged_obs |= set(c["edge"].split("|"))

    def fir(self, oid: str) -> bool:
        return bool(self.obs.get(oid, {}).get("fir_derived"))

    def events_of(self, entity_id: str) -> list[dict]:
        return [e for e in self.tl.get("events", []) if entity_id in (e.get("people") or [])]

    def suspects(self) -> set:
        return {p["entity_id"] for p in self.roles.get("people", []) if p.get("role") == "suspect"}

    def claim_events(self) -> set:
        return {eid for c in self.tl.get("claims_tested", []) for eid in c.get("events", [])}

    def joins(self, ids: list[str], kind: str) -> list[dict]:
        """The 'same' links inside a group of mentions (identity) or accounts (same event)."""
        ids = set(ids)
        if kind == "identity":
            return [e for e in self.id_edges.values() if e["a"] in ids and e["b"] in ids and e["relation"] == "same"]
        return [e for e in self.tl_edges if e.get("kind") == "same_event" and e["a"] in ids and e["b"] in ids
                and e["relation"] == "same"]


def _window(e: dict):
    w = e.get("window") or ([e["timestamp"], e["timestamp"]] if e.get("timestamp") else None)
    if not w:
        return None
    lo, hi = (IG._epoch(x) for x in w[:2])
    return (lo, hi) if lo is not None and hi is not None else None


def _places_differ(a: str, b: str) -> bool:
    a, b = (a or "").strip().lower(), (b or "").strip().lower()
    return bool(a and b and a not in b and b not in a)


# =============================================================================
# Certain checks
# =============================================================================

def certain_findings(case: Case) -> list[dict]:
    """What needs no judgement. Each is a finding of its own."""
    out = []
    import networkx as nx
    before = nx.DiGraph((x["source"], x["target"]) for x in case.tl.get("timeline_graph", {}).get("edges", [])
                        if x.get("relation") == "BEFORE")
    for cycle in list(nx.simple_cycles(before))[:3]:
        obs = [o for eid in cycle for o in case.events.get(eid, {}).get("obs_ids", [])]
        out.append(_certain("structure", stable_id("loop", obs), "blocking", f"the order goes round in a loop: {' -> '.join(cycle)}",
                            {"events": cycle}, {"rerun": "timeline", "disputes": [
                                {"about": "order", "obs": case.events[cycle[0]]["obs_ids"],
                                 "obs_b": case.events[cycle[-1]]["obs_ids"], "objection": "these events are ordered in a loop"}]}))
    for c in case.tl.get("causal_links", []):
        a, b = case.events.get(c["source"]), case.events.get(c["target"])
        wa, wb = (_window(a) if a else None), (_window(b) if b else None)
        if wa and wb and wa[0] > wb[1]:
            out.append(_certain("structure", stable_id("backwards", a["obs_ids"], b["obs_ids"]), "blocking",
                                f"{c['source']} is said to lead to {c['target']}, which is certainly earlier",
                                {"events": [c["source"], c["target"]]},
                                {"rerun": "timeline", "disputes": [{"about": "cause", "obs": a["obs_ids"], "obs_b": b["obs_ids"],
                                                                    "objection": "the effect is earlier than its cause"}]}))
    for c in case.tl.get("claims_tested", []):
        if c.get("status") != "supported":
            continue
        cited = {t.strip(",.:;") for r in c.get("for", []) for t in r.split()} & set(case.obs)
        if cited and all(case.fir(o) for o in cited):
            out.append(_certain("structure", stable_id("fir_only", c.get("claim_id")), "blocking",
                                f"claim {c.get('claim_id')} is marked supported, but only the FIR is cited",
                                {"claim": c.get("claim_id")},
                                {"rerun": "timeline", "disputes": [{"about": "claim", "claim_id": c.get("claim_id"),
                                                                    "objection": "it was supported by the FIR alone"}]}))
    missing_obs = sorted({o for e in case.events.values() for o in e["obs_ids"] if o not in case.obs})
    missing_ent = sorted({p for e in case.events.values() for p in e.get("people") or [] if p not in case.entities})
    if missing_obs or missing_ent:
        out.append(_certain("structure", stable_id("dangling", missing_obs, missing_ent), "blocking",
                            f"the timeline names things that do not exist: {', '.join((missing_obs + missing_ent)[:8])}",
                            {}, {"open_question": "the results do not fit together - a fault in the pipeline"}, owner="none"))
    return out


def _certain(about, fid, severity, why, target, fix, owner=None):
    return {"finding_id": fid, "about": about, "target": target, "checked_by": "code", "verdict": "wrong",
            "strength": "strong", "severity": severity, "objection": why, "for": [], "against": [why],
            "owner": owner or OWNER[about], "fix": fix}


# =============================================================================
# What to ask
# =============================================================================

def two_places(case: Case, entity_id: str) -> list[str]:
    """One person, two places, at times that certainly overlap: a clue that
    two people were joined. Not certain by itself - a place can have two names."""
    evs = [e for e in case.events_of(entity_id) if _window(e) and (e.get("location") or "").strip()]
    out = []
    for i, a in enumerate(evs):
        for b in evs[i + 1:]:
            wa, wb = _window(a), _window(b)
            if wa[1] - wa[0] <= 600 and wb[1] - wb[0] <= 600 and wa[0] <= wb[1] and wb[0] <= wa[1] \
                    and _places_differ(a["location"], b["location"]):
                out.append(f"{a['event_id']} ({', '.join(a['obs_ids'][:2])}) at {a['location']} and {b['event_id']} "
                           f"({', '.join(b['obs_ids'][:2])}) at {b['location']}, at the same time")
    return out[:3]


def select_items(case: Case, max_items: int = MAX_ITEMS, keep=None) -> list[Item]:
    """keep(item) -> False leaves an item out before the cap (a later round asks only what changed)."""
    items: list[Item] = []
    suspects, at_stake = case.suspects(), case.claim_events()

    # identity: people joined from several mentions
    for ent in case.entities.values():
        ms = [m for m in ent.get("mention_ids", []) if m in case.mentions]
        if len(ms) < 2 or ent.get("entity_type", "person") != "person":
            continue
        joins = case.joins(ms, "identity")
        clash = two_places(case, ent["entity_id"])
        flagged = bool({f"M:{m}" for m in ms} & case.flagged_obs) or any(set(ms) & g for g in case.fragile)
        weak = any(IG.weight(e) < SOLID_WEIGHT for e in joins) or len({case.mentions[m].modality for m in ms}) > 1
        tier = 0 if clash or flagged else 1 if ent["entity_id"] in suspects else 2 if weak else None
        if tier is not None:
            items.append(Item("identity", tier, stable_id("identity", ms), {"entity": ent["entity_id"], "mentions": ms}, clash))

    # same event: events joined from several sources
    for e in case.events.values():
        if len(e["obs_ids"]) < 2:
            continue
        joins = case.joins(e["obs_ids"], "same_event")
        flagged = bool(set(e["obs_ids"]) & case.flagged_obs)
        clash = [e["conflict_note"]] if e.get("conflict_flag") and e.get("conflict_note") else []
        weak = any(IG.weight(j) < SOLID_WEIGHT for j in joins)
        tier = 0 if clash or flagged else 1 if (set(e.get("people") or []) & suspects or e["event_id"] in at_stake) and weak \
            else 2 if weak else None
        if tier is not None:
            items.append(Item("same_event", tier, stable_id("same_event", e["obs_ids"]), {"event": e["event_id"]}, clash))

    # causes: every one
    cause_events = set()
    for c in case.tl.get("causal_links", []):
        a, b = case.events.get(c["source"]), case.events.get(c["target"])
        if not a or not b:
            continue
        cause_events |= {c["source"], c["target"]}
        tier = 1 if (set(a.get("people") or []) | set(b.get("people") or [])) & suspects else 2
        items.append(Item("cause", tier, stable_id("cause", a["obs_ids"], b["obs_ids"]), {"link": c}))

    # orders the LLM decided, that a cause or a claim rests on
    for x in case.tl.get("timeline_graph", {}).get("edges", []):
        if x.get("edge_type") != "TEMPORAL" or not str(x.get("label", "")).startswith("local LLM"):
            continue
        if not ({x["source"], x["target"]} & (cause_events | at_stake)):
            continue
        a, b = case.events.get(x["source"]), case.events.get(x["target"])
        if a and b:
            items.append(Item("order", 2, stable_id("order", a["obs_ids"], b["obs_ids"]), {"edge": x}))

    # claim results: every supported or contradicted first; not tested and unresolved after them (evidence it missed,
    # or a settled answer left open), within the cap
    for c in case.tl.get("claims_tested", []):
        if c.get("status") in ("supported", "contradicted", "not_tested", "unresolved"):
            tier = 1 if c.get("status") in ("supported", "contradicted") else 2
            items.append(Item("claim", tier, stable_id("claim", c.get("claim_id")), {"claim": c}))

    # roles: every suspect; every role resting only on the FIR; every role that differs from the FIR's
    for p in case.roles.get("people", []):
        ent = case.entities.get(p["entity_id"], {})
        if p.get("role") == "suspect" or (p.get("role_basis") == "claim" and p.get("role") not in ("unknown", "complainant")):
            items.append(Item("role", 1, stable_id("role", ent.get("mention_ids", [p["entity_id"]])), {"person": p}))
        alleged = {str(r.get("role") if isinstance(r, dict) else r).lower() for r in ent.get("alleged_roles") or []} - {"", "unknown"}
        if alleged and p.get("role") not in alleged and p.get("role") != "complainant":
            items.append(Item("role_vs_fir", 1, stable_id("role_vs_fir", ent.get("mention_ids", [p["entity_id"]])),
                              {"person": p, "alleged": sorted(alleged)}))

    if keep is not None:
        items = [i for i in items if keep(i)]
    items.sort(key=lambda i: (i.tier, i.about, i.key))
    # order pairs go ORDERS_PER_CALL to a call: count them that way against the cap
    chosen, used, orders = [], 0, 0
    for it in items:
        cost = (1 if orders % ORDERS_PER_CALL == 0 else 0) if it.about == "order" else 1
        if used + cost > max_items - 2:            # two calls kept for the whole story
            continue
        chosen.append(it)
        used += cost
        orders += it.about == "order"
    return chosen


# =============================================================================
# Answers -> findings
# =============================================================================

def finding(item: Item, verdict: str, strength: str, objection: str, case_against: list, fix: dict, target: dict,
            owner: str | None = None) -> dict | None:
    """None if it holds."""
    if verdict == "holds":
        return None
    severity = SEVERITY.get((verdict, strength), "info")
    return {"finding_id": item.key, "about": item.about, "target": target, "checked_by": "llm", "verdict": verdict,
            "strength": strength, "severity": severity, "objection": objection, "for": [], "against": case_against,
            "owner": owner or OWNER[item.about], "fix": fix, "tier": item.tier}


SCORE_COST = {"blocking": 0.25, "warning": 0.08, "info": 0.01}


def score(findings: list[dict]) -> float:
    """1.0 with nothing found, less SCORE_COST per finding. By code, from the
    findings - never the LLM's number."""
    return round(max(0.0, 1.0 - sum(SCORE_COST.get(f["severity"], 0) for f in findings)), 3)


def seen_before(findings: list[dict], previous: list[dict]) -> None:
    """How many earlier critiques of this case raised each finding."""
    for f in findings:
        f["seen_before"] = sum(1 for c in previous for g in c.get("findings", [])
                               if g.get("finding_id") == f["finding_id"] and g.get("severity") in ("blocking", "warning"))
