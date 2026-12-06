"""
The LLM-based Critique (agents/critique_llm_agent.py, agents/critique_checks.py)
with a scripted LLM: what code finds for certain, what it chooses to ask, what
an answer becomes, and how an objection reaches the agent that owns it.
Synthetic observations - no real case, no model, no GPU.

    python -m pytest pipeline/test_critique.py
"""
import copy
import logging
import re
import sys
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents"), str(_root / "memory"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import critique_checks as K  # noqa: E402
import critique_llm_agent as C  # noqa: E402
import roles_agent as R  # noqa: E402
import test_roles as TR  # noqa: E402
import test_timeline_llm as TT  # noqa: E402
import timeline_llm_agent as T  # noqa: E402

OBS, ER = TR.OBS, TR.ER
CLAIMS = [{"claim_id": "C1", "claim": "The man left the booth at about 09:02.", "question": "Who left?", "fir_obs_ids": ["O5"],
           "timestamp": "2026-11-20T09:02:00"}]


def results(**tl):
    """ER (with weak joins), a timeline with a cause and a supported claim, and roles."""
    er = copy.deepcopy(ER)
    tl_res = T.run(OBS, er, "C1", TT.Script(place={"O5": "O1"}, order={("O1", "O7"): "before"}, cause={("O1", "O7"): "causes"},
                                            claim={"C1": ("supported", ["O1"])}, **tl), CLAIMS)
    roles = R.run(OBS, er, tl_res, "C1", TR.Script({"ENT_001": ("suspect", "strong", ["O1"])}))
    er, tl_res = R.apply(roles, er, tl_res)
    return er, tl_res, roles


class Script:
    """Answers by prompt: {about: (verdict, strength)}; cites the first observation it is shown."""
    available, model = True, "scripted"

    def __init__(self, answers=None, cite=None, separate=None, vs_fir=("evidence", True)):
        self.answers, self.cite, self.separate, self.vs_fir = answers or {}, cite, separate or [], vs_fir
        self.users = []

    def ask(self, system, user, max_tokens=0, schema=None):
        if system == C.SWEEP_PROMPT:                 # the claim sweep: no index event linked unless a test says so
            claims = re.findall(r"^(C\w*\d+\w*):", user.split("CLAIMS:")[1], re.M)
            self.users.append(("sweep", user))
            return {"links": [{"claim": c, "events": list(getattr(self, "sweep_links", {}).get(c, [])),
                               "why": getattr(self, "sweep_why", "")} for c in claims]}
        about = {C.IDENTITY_PROMPT: "identity", C.SAME_EVENT_PROMPT: "same_event", C.CAUSE_PROMPT: "cause",
                 C.CLAIM_PROMPT: "claim", C.ROLE_PROMPT: "role", C.ORDER_PROMPT: "order", C.STORY_PROMPT: "story",
                 C.ROLE_VS_FIR_PROMPT: "role_vs_fir"}[system]
        self.users.append((about, user))
        o = self.cite or re.findall(r"\bO\d+\b", user)[0]
        verdict, strength = self.answers.get(about, ("holds", "moderate"))
        one = {"case_against": [f"{o}: the case against"], "case_for": [f"{o}: the case for"], "verdict": verdict,
               "strength": strength, "kind": "uncertainty" if verdict == "doubtful" else "error" if verdict == "wrong" else "none",
               "missed_events": [],
               "objection": f"{o}: it does not fit" if verdict != "holds" else "", "separate": self.separate}
        if about == "order":
            return {"pairs": [{"pair": q, **one} for q in re.findall(r"^(Q\d+):", user, re.M)]}
        if about == "story":
            evs = re.findall(r"^(E\d+) ", user, re.M)[:2]
            return {"problems": [{"events": evs, "problem": f"{o}: one leaves twice", "strength": strength}]} if verdict != "holds" else {"problems": []}
        if about == "role_vs_fir":
            return {"case_against": [f"{o}: x"], "better_supported": self.vs_fir[0], "matters": self.vs_fir[1],
                    "strength": strength, "objection": f"{o}: the camera shows it"}
        return one


def _run(llm, er=None, tl=None, roles=None, **kw):
    if er is None:
        er, tl, roles = results()
    return C.run(OBS, er, tl, roles, "C1", llm, CLAIMS, **kw)


def _f(res, about):
    return [f for f in res["findings"] if f["about"] == about]


# ── 1: certain checks ────────────────────────────────────────────────────────

def test_certain_problems_are_found_by_code_alone():
    er, tl, roles = results()
    tl = copy.deepcopy(tl)
    e = tl["events"]
    tl["timeline_graph"]["edges"] += [{"source": e[-1]["event_id"], "target": e[0]["event_id"], "relation": "BEFORE"},
                                      {"source": e[0]["event_id"], "target": e[-1]["event_id"], "relation": "BEFORE"}]
    tl["causal_links"].append({"source": e[-2]["event_id"], "target": e[1]["event_id"], "kind": "causes"})   # 09:20 -> 09:00
    tl["claims_tested"][0].update(status="supported", **{"for": ["O5: the FIR says so"]})
    tl["events"][0]["obs_ids"] = tl["events"][0]["obs_ids"] + ["O99"]
    res = _run(None, er, tl, roles)
    why = " | ".join(f["objection"] for f in res["findings"] if f["checked_by"] == "code")
    assert "loop" in why and "certainly earlier" in why and "only the FIR" in why and "O99" in why
    assert all(f["severity"] == "blocking" for f in res["findings"] if f["checked_by"] == "code")
    assert res["mode"] == "code_only" and res["not_checked"]


# ── 2: what is asked ─────────────────────────────────────────────────────────

def test_solid_links_are_not_questioned_and_weak_ones_are():
    er, tl, roles = results()
    case = K.Case(OBS, er, tl, roles, CLAIMS)
    assert {"cause", "claim", "role", "same_event"} <= {i.about for i in K.select_items(case)}   # the FIR placed moderately
    strong = copy.deepcopy(tl)
    for e in strong["event_graph"]["edges"]:
        if e.get("kind") == "same_event":
            e["strength"] = "strong"
    assert "same_event" not in {i.about for i in K.select_items(K.Case(OBS, er, strong, roles, CLAIMS))}


def test_what_the_agents_left_open_and_clashes_come_first():
    er, tl, roles = results()
    er = copy.deepcopy(er)
    ms = er["canonical_entities"][0]["mention_ids"] = ["M1", "M2"]
    er["identity_graph"] = {}
    er["identity_graph"]["mentions"] = [{"mention_id": m, "label": f"L{m}", "file": f"F{m}", "modality": "video", "obs_ids": [o]}
                                        for m, o in zip(ms, ("O1", "O8"))]
    er["identity_graph"]["edges"] = [{"pair": "M1|M2", "a": "M1", "b": "M2", "relation": "same", "strength": "strong", "for": ["O1, O8: same"],
                                      "against": [], "votes": [], "locked": False}]
    er["open_questions"] = [{"pair": "M1|M2", "labels": ["a", "b"], "relation": "unresolved", "strength": "weak"}]
    items = K.select_items(K.Case(OBS, er, tl, roles, CLAIMS))
    assert items[0].about == "identity" and items[0].tier == 0


def test_the_cap_keeps_two_calls_for_the_story():
    er, tl, roles = results()
    assert len(K.select_items(K.Case(OBS, er, tl, roles, CLAIMS), max_items=3)) == 1


# ── 3-4: answers become findings ─────────────────────────────────────────────

def test_a_verdict_becomes_a_finding_with_owner_and_fix():
    res = _run(Script({"cause": ("wrong", "strong"), "claim": ("doubtful", "moderate"), "role": ("doubtful", "weak")}))
    cause, claim, role = _f(res, "cause")[0], _f(res, "claim")[0], _f(res, "role")[0]
    assert (cause["severity"], cause["owner"]) == ("blocking", "timeline")
    assert cause["fix"]["disputes"][0]["about"] == "cause" and cause["fix"]["disputes"][0]["objection"] == cause["objection"]
    assert cause["fix"]["disputes"][0]["obs"] and cause["fix"]["disputes"][0]["obs_b"]
    assert (claim["severity"], claim["fix"]["disputes"][0]["claim_id"]) == ("warning", "C1")
    assert (role["severity"], role["owner"], role["fix"]["entities"]) == ("info", "roles", ["ENT_001"])
    assert res["score"] == round(1 - 0.25 - 0.08 - 0.01, 3)


def test_what_holds_is_kept_for_the_report():
    res = _run(Script())
    assert not [f for f in res["findings"] if f["checked_by"] == "llm"] and len(res["held"]) >= 3
    assert res["score"] == 1.0 and res["mode"] == "llm"


def test_an_answer_citing_other_evidence_is_sent_back_then_not_checked():
    llm = Script({"cause": ("wrong", "strong")}, cite="O6")              # O6 is in neither event
    res = _run(llm)
    assert not _f(res, "cause") and any(k.startswith("F-cause") for k in res["not_checked"])
    assert sum(1 for a, _ in llm.users if a == "cause") == 2


def test_two_people_in_one_are_split_where_the_answer_says():
    er, tl, roles = results()
    er = copy.deepcopy(er)
    er["canonical_entities"][0]["mention_ids"] = ["M1", "M2", "M3"]
    er["identity_graph"] = {}
    er["identity_graph"]["mentions"] = [{"mention_id": m, "label": f"L{m}", "file": f"F{m}", "modality": "video", "obs_ids": [o]}
                                        for m, o in zip(("M1", "M2", "M3"), ("O1", "O2", "O8"))]
    er["identity_graph"]["edges"] = [{"pair": f"M1|{m}", "a": "M1", "b": m, "relation": "same", "strength": "moderate",
                                      "for": ["O1: same"], "against": [], "votes": [], "locked": False} for m in ("M2", "M3")]
    res = _run(Script({"identity": ("wrong", "strong")}, separate=[["P1", "P2"], ["P3"]]), er, tl, roles)
    f = _f(res, "identity")[0]
    assert f["owner"] == "er" and f["fix"]["mentions"] == ["M3"] and f["fix"]["pairs"] == [["M1", "M3"]]


def test_the_role_check_never_sees_the_firs_label_but_the_comparison_does():
    er, tl, roles = results()
    er = copy.deepcopy(er)
    next(e for e in er["canonical_entities"] if e["entity_id"] == "ENT_001")["alleged_roles"] = [{"role": "witness"}]
    llm = Script()
    _run(llm, er, tl, roles)
    role = [u for a, u in llm.users if a == "role"]
    vs = [u for a, u in llm.users if a == "role_vs_fir"]
    assert role and not any("witness" in u.lower() for u in role)
    assert vs and "ROLE THE FIR GIVES: witness" in vs[0]


def test_the_fir_at_odds_with_the_evidence_is_for_the_report_and_the_other_way_round_for_roles():
    er, tl, roles = results()
    er = copy.deepcopy(er)
    next(e for e in er["canonical_entities"] if e["entity_id"] == "ENT_001")["alleged_roles"] = [{"role": "witness"}]
    f = _f(_run(Script(vs_fir=("evidence", True)), er, tl, roles), "role_vs_fir")[0]
    assert f["owner"] == "none" and f["severity"] == "info" and "open_question" in f["fix"]
    f = _f(_run(Script(vs_fir=("fir", True)), er, tl, roles), "role_vs_fir")[0]
    assert f["owner"] == "roles" and f["severity"] == "warning"
    assert not _f(_run(Script(vs_fir=("fir", False)), er, tl, roles), "role_vs_fir")


def test_the_story_check_names_real_events():
    f = _f(_run(Script({"story": ("doubtful", "strong")})), "story")
    assert f and f[0]["severity"] == "warning" and f[0]["owner"] == "timeline" and len(f[0]["target"]["events"]) == 2


# ── 5: across reruns ─────────────────────────────────────────────────────────

def test_a_finding_keeps_its_id_and_counts_how_often_it_was_raised():
    first = _run(Script({"cause": ("wrong", "strong")}))
    again = _run(Script({"cause": ("wrong", "strong")}), previous=[first])
    a, b = _f(first, "cause")[0], _f(again, "cause")[0]
    assert a["finding_id"] == b["finding_id"] and (a["seen_before"], b["seen_before"]) == (0, 1)


def test_the_critique_uses_its_own_model_or_falls_back():
    class Fake:
        def __init__(self, model, enabled=True):
            self.model, self.available, self.calls = model, model == "other:1b", []

        def make_room(self):
            self.calls.append("make_room")

        def unload(self):
            self.calls.append("unload")

        def ask(self, *a, **k):
            return None
    made = []
    C.OllamaJSON, old = (lambda model, enabled=True: made.append(Fake(model, enabled)) or made[-1]), C.OllamaJSON
    try:
        er, tl, roles = results()
        res = C.run_case(OBS, er, tl, roles, "C1", model="other:1b")
        assert res["model"] == "other:1b" and made[0].calls == ["make_room", "unload"]
        made.clear()
        res = C.run_case(OBS, er, tl, roles, "C1", model="missing:1b")
        assert "is not available" in res["model_note"] and made[1].model == C.OLLAMA_MODEL
    finally:
        C.OllamaJSON = old


# ── objections reach their owners ────────────────────────────────────────────

def test_the_timeline_asks_again_with_the_objection():
    seen = []

    class Watch(TT.Script):
        def ask(self, system, user, max_tokens=0, schema=None):
            seen.append(user)
            return super().ask(system, user, max_tokens, schema)
    disputes = [{"about": "same_event", "obs": ["O1", "O2"], "objection": "O2: the call is about another day"},
                {"about": "cause", "obs": ["O1"], "obs_b": ["O7"], "objection": "O7: he ran for a bus"},
                {"about": "claim", "claim_id": "C1", "objection": "O1: the camera shows a woman"}]
    T.run(OBS, ER, "C1", Watch(order={("O1", "O7"): "before"}), CLAIMS, disputes=disputes)
    text = "\n".join(seen)
    assert "A REVIEWER OBJECTED: O2: the call is about another day" in text
    assert "O7: he ran for a bus" in text and "O1: the camera shows a woman" in text


def test_er_asks_again_with_the_objection():
    import er_agent
    import test_er_agent as TE

    class Watch(TE.Script):
        def ask(self, system, user, max_tokens=0, schema=None):
            self.users = getattr(self, "users", []) + [user]
            return super().ask(system, user, max_tokens, schema)
    first = er_agent.resolve(TE.OBS, "C1", Watch(TE.TABLE))
    m = next(e for e in first["canonical_entities"] if len(e["mention_ids"]) > 1)["mention_ids"][0]
    again = Watch(TE.TABLE)
    res = er_agent.resolve(TE.OBS, "C1", again, previous=first, objections={m: "O1: she is in a green saree, he in a red helmet"})
    assert res["mode"] == "rerun" and any("A REVIEWER OBJECTED" in u and "green saree" in u for u in again.users)


def test_the_local_model_stays_loaded_between_agents():
    import llm_client as L
    bodies = []
    llm = L.OllamaJSON.__new__(L.OllamaJSON)
    llm.model, llm.max_calls, llm.calls_made, llm._up = "qwen3.5:9b", 5, 0, True
    llm._post = lambda path, body, timeout: bodies.append(body) or {"message": {"content": "{}"}, "done_reason": "stop"}
    llm.ask("s", "u")
    assert bodies[0]["keep_alive"] == L.OLLAMA_KEEP_ALIVE
    unloaded = []
    L.loaded_models, old_l = (lambda: ["qwen3.5:9b", "llama3.1:8b"]), L.loaded_models
    L.unload_model, old_u = unloaded.append, L.unload_model
    try:
        llm.make_room()
    finally:
        L.loaded_models, L.unload_model = old_l, old_u
    assert unloaded == ["llama3.1:8b"]


def test_an_answer_must_argue_against_first():
    class NoCase(Script):
        def ask(self, system, user, max_tokens=0, schema=None):
            out = super().ask(system, user, max_tokens, schema)
            if system == C.CAUSE_PROMPT:
                out["case_against"] = []
            return out
    llm = NoCase({"cause": ("holds", "strong")})
    res = _run(llm)
    assert sum(1 for a, _ in llm.users if a == "cause") == 2 and any(k.startswith("F-cause") for k in res["not_checked"])
    assert not any(h["about"] == "cause" for h in res["held"])
