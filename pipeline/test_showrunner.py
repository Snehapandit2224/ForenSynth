"""
The Showrunner (agents/showrunner_v2.py): scripted rounds of findings and
versions, one test per rule. No model, no pipeline.

    python -m pytest pipeline/test_showrunner.py
"""
import sys
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "pipeline"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import showrunner_v2 as S  # noqa: E402


def versions(people=(("M1", "M2"), ("M3",)), events=(("O1", "O2"), ("O3",), ("O4",)), before=(("E1", "E2"),),
             causes=(), claims=(("C1", "supported"),), roles=(("ENT_001", "suspect"),)):
    ents = [{"entity_id": f"ENT_{n:03d}", "mention_ids": list(g), "role": "unknown"} for n, g in enumerate(people, 1)]
    evs = [{"event_id": f"E{n}", "obs_ids": list(g)} for n, g in enumerate(events, 1)]
    edges = [{"source": a, "target": b, "edge_type": "TEMPORAL", "relation": "BEFORE"} for a, b in before]
    edges += [{"source": a, "target": b, "edge_type": "CAUSAL", "relation": "BEFORE", "kind": k} for a, b, k in causes]
    return {"er": {"canonical_entities": ents, "open_questions": [],
                   "identity_graph": {"edges": [{"a": "M1", "b": "M2", "relation": "same", "for": ["O1, O2: same cap"]}]}},
            "tl": {"events": evs, "timeline_graph": {"edges": edges}, "timeline_version": "V1",
                   "causal_links": [{"source": a, "target": b, "kind": k, "for": ["O1: then"]} for a, b, k in causes],
                   "claims_tested": [{"claim_id": c, "status": s, "for": ["O1: shows it"]} for c, s in claims]},
            "roles": {"people": [{"entity_id": e, "role": r, "role_reasons": ["O1: did it"]} for e, r in roles]}}


def f(fid, about, owner, severity="warning", **kw):
    fix = {"identity": {"rerun": "er", "mentions": ["M2"]},
           "same_event": {"rerun": "timeline", "disputes": [{"about": "same_event", "obs": ["O1", "O2"]}]},
           "cause": {"rerun": "timeline", "disputes": [{"about": "cause", "obs": ["O1"], "obs_b": ["O3"]}]},
           "order": {"rerun": "timeline", "disputes": [{"about": "order", "obs": ["O1"], "obs_b": ["O3"]}]},
           "claim": {"rerun": "timeline", "disputes": [{"about": "claim", "claim_id": "C1"}]},
           "role": {"rerun": "roles", "entities": ["ENT_001"], "mentions": ["M1", "M2"]},
           "role_vs_fir": {"open_question": "the FIR calls him a witness"}}[about]
    target = {"identity": {"mentions": ["M1", "M2"]}, "same_event": {"obs": ["O1", "O2"]}, "claim": {"claim": "C1"},
              "role": {"entity": "ENT_001"}}.get(about, {"events": ["E1", "E3"]})
    return {"finding_id": fid, "about": about, "owner": owner, "severity": severity, "objection": f"O1: {about} looks wrong",
            "target": target, "fix": {**fix, "objection": "O1: x"}, **kw}


def crit(*findings, version="C1", held=()):
    return {"case_id": "C1", "critique_version": version, "timeline_version": "V1", "findings": list(findings), "held": list(held)}


# ── choosing the owner ───────────────────────────────────────────────────────

def test_er_comes_first_and_the_rest_wait():
    d = S.decide(crit(f("F1", "identity", "er"), f("F2", "cause", "timeline"), f("F3", "role", "roles")), versions())
    assert d["action"] == "re_run_er" and [t["finding_id"] for t in d["targets"]] == ["F1"]
    assert d["waiting"] == ["F2", "F3"] and d["reruns"]["er"] == 1


def test_then_timeline_then_roles_alone():
    assert S.decide(crit(f("F2", "cause", "timeline"), f("F3", "role", "roles")), versions())["action"] == "re_run_timeline"
    assert S.decide(crit(f("F3", "role", "roles")), versions())["action"] == "re_run_roles"


def test_notes_and_the_report_only_findings_are_never_rerun():
    d = S.decide(crit(f("F1", "cause", "timeline", "info"), f("F2", "role_vs_fir", "none", "info")), versions())
    assert d["action"] == "finish" and d["status"] == "PARTIAL"
    assert {q["kind"] for q in d["open_questions"]} == {"note", "for_the_report"}
    assert S.decide(crit(f("F1", "cause", "timeline", "info")), versions())["status"] == "CLEAR"


# ── did the fix work ─────────────────────────────────────────────────────────

def test_fixed_in_one_round():
    v1 = versions(causes=(("E1", "E2", "causes"),))
    d1 = S.decide(crit(f("F2", "cause", "timeline")), v1)
    d2 = S.decide(crit(version="C2"), versions(), d1)
    assert d2["action"] == "finish" and d2["ledger"]["F2"]["status"] == "resolved" and d2["status"] == "CLEAR"


def test_an_owner_that_keeps_its_answer_is_a_disagreement_with_both_sides():
    v = versions(people=(("M1", "M2"),), causes=(("E1", "E2", "causes"),))
    d1 = S.decide(crit(f("F2", "cause", "timeline")), v)
    v2 = versions(people=(("M1", "M2"),), causes=(("E1", "E2", "causes"),), claims=(("C1", "unresolved"),))   # something else moved
    d2 = S.decide(crit(f("F2", "cause", "timeline"), version="C2"), v2, d1)
    assert d2["ledger"]["F2"]["status"] == "stood_by" and d2["action"] == "finish"
    q = next(q for q in d2["open_questions"] if q["finding_id"] == "F2")
    assert q["kind"] == "disagreement" and q["owner_says"] == ["O1: then"] and q["critique_says"]


def test_an_answer_that_changes_back_is_unsettled():
    a, b = versions(causes=(("E1", "E2", "causes"),)), versions(causes=(("E1", "E2", "enables"),))
    d1 = S.decide(crit(f("F2", "cause", "timeline")), a)
    d2 = S.decide(crit(f("F2", "cause", "timeline"), version="C2"), b, d1)
    assert d2["ledger"]["F2"]["status"] == "persists" and d2["action"] == "re_run_timeline"
    d3 = S.decide(crit(f("F2", "cause", "timeline"), version="C3"), a, d2, max_rounds=5)
    assert d3["ledger"]["F2"]["status"] == "flip_flop" and d3["action"] == "finish"
    assert next(q for q in d3["open_questions"] if q["finding_id"] == "F2")["kind"] == "unsettled"


def test_a_finding_is_sent_at_most_twice():
    vs = [versions(causes=(("E1", "E2", k),)) for k in ("causes", "enables", "motive")]
    d = None
    for n, v in enumerate(vs, 1):
        d = S.decide(crit(f("F2", "cause", "timeline"), version=f"C{n}"), v, d, max_rounds=9)
    assert d["ledger"]["F2"]["sent"] == 2 and d["action"] == "finish"
    assert next(q for q in d["open_questions"] if q["finding_id"] == "F2")["note"] == "sent to its owner twice"


def test_a_rerun_that_changed_nothing_stops_the_loop():
    d1 = S.decide(crit(f("F2", "cause", "timeline")), versions())
    d2 = S.decide(crit(f("F9", "order", "timeline"), version="C2"), versions(), d1)
    assert d2["action"] == "finish" and "changed nothing" in d2["reasoning"]


# ── limits ───────────────────────────────────────────────────────────────────

def test_the_loop_limit():
    d1 = S.decide(crit(f("F1", "cause", "timeline")), versions(), max_rounds=2)
    d2 = S.decide(crit(f("F2", "order", "timeline"), version="C2"), versions(claims=(("C1", "x"),)), d1, max_rounds=2)
    assert d2["action"] == "finish" and "loop limit" in d2["reasoning"]
    assert next(q for q in d2["open_questions"] if q["finding_id"] == "F2")["kind"] == "unsettled"


def test_an_owner_at_its_rerun_limit_gives_way_to_the_next():
    prev = {"round": 1, "reruns": {"er": S.MAX_RERUNS["er"], "timeline": 0, "roles": 0}, "ledger": {}, "action": "re_run_er",
            "versions_signature": "different"}
    d = S.decide(crit(f("F1", "identity", "er"), f("F2", "cause", "timeline"), version="C2"), versions(), prev, max_rounds=9)
    assert d["action"] == "re_run_timeline"


def test_blocking_left_open_is_ambiguous():
    d1 = S.decide(crit(f("F2", "cause", "timeline", "blocking")), versions(causes=(("E1", "E2", "causes"),)))
    d2 = S.decide(crit(f("F2", "cause", "timeline", "blocking"), version="C2"),
                  versions(causes=(("E1", "E2", "causes"),), claims=(("C1", "x"),)), d1)
    assert d2["status"] == "AMBIGUOUS"


# ── what each item is, in a version ──────────────────────────────────────────

def test_item_state_sees_exactly_the_disputed_item():
    v = versions()
    assert S.item_state(f("F", "identity", "er"), v) != S.item_state(f("F", "identity", "er"), versions(people=(("M1",), ("M2", "M3"))))
    assert S.item_state(f("F", "identity", "er"), v) == S.item_state(f("F", "identity", "er"), versions(people=(("M1", "M2", "M9"), ("M3",))))
    assert S.item_state(f("F", "same_event", "timeline"), v) != S.item_state(f("F", "same_event", "timeline"),
                                                                             versions(events=(("O1",), ("O2", "O3"), ("O4",))))
    assert S.item_state(f("F", "claim", "timeline"), v) == "supported"
    assert S.item_state(f("F", "role", "roles"), v) == '["suspect"]'
    assert S.item_state(f("F", "cause", "timeline"), versions(causes=(("E1", "E2", "causes"),))) == "causes forward"
    assert S.item_state(f("F", "order", "timeline"), versions(before=(("E2", "E1"),))) == "after"
    # an order implied through another event counts: the timeline keeps only the reduced edges
    assert S.item_state(f("F", "order", "timeline"), versions(before=(("E2", "E3"), ("E3", "E1")))) == "after"


# ── the graph gives each owner only what was sent to it ──────────────────────

def test_only_the_chosen_owner_gets_its_findings():
    import graph
    d = S.decide(crit(f("F1", "identity", "er"), f("F2", "cause", "timeline")), versions())
    state = {"prev_decision": d}
    assert [t["finding_id"] for t in graph._critique_fixes(state, "er")] == ["F1"]
    assert graph._critique_fixes(state, "timeline") == []          # reruns after ER, with nothing of its own yet
    assert graph.route_after_showrunner(state) == "er"
    assert graph.route_after_showrunner({"prev_decision": S.decide(crit(f("F3", "role", "roles")), versions())}) == "roles"


def test_without_a_model_nothing_is_called_clear():
    d = S.decide({**crit(), "mode": "code_only"}, versions())
    assert d["status"] == "PARTIAL" and "without a model" in d["reasoning"]


# ── no step backwards ────────────────────────────────────────────────────────

def tagged(v, er=1, tl="V1", rnd=1):
    v["er"]["run_version"], v["tl"]["timeline_version"], v["roles"]["round"] = er, tl, rnd
    return v


def test_a_rerun_that_makes_things_worse_keeps_the_better_round():
    d1 = S.decide(crit(f("F1", "identity", "er")), tagged(versions(), 1, "V1", 1))
    v2 = tagged(versions(people=(("M1",), ("M2",), ("M3",))), 2, "V2", 2)
    d2 = S.decide(crit(f("F2", "same_event", "timeline", "blocking"), f("F3", "cause", "timeline"), version="C2"), v2, d1)
    assert d2["action"] == "finish" and d2["regressed"] and d2["best_round"] == 1
    assert d2["final_versions"] == {"er": 1, "timeline": "V1", "roles_round": 1, "critique": "C1", "round": 1}
    kinds = [q["kind"] for q in d2["open_questions"]]
    assert kinds.count("unsettled") == 1 and "regression" in kinds         # F1 still open in round 1; what round 2 broke
    assert "made things worse" in d2["reasoning"]


def test_an_equally_good_round_is_no_step_backwards():
    d1 = S.decide(crit(f("F1", "cause", "timeline")), tagged(versions(), 1, "V1", 1))
    d2 = S.decide(crit(f("F2", "order", "timeline"), version="C2"), tagged(versions(claims=(("C1", "x"),)), 1, "V2", 2), d1)
    assert not d2.get("regressed") and d2["best_round"] == 2


def test_a_fixed_finding_that_comes_back_counts_against_the_round():
    v = lambda n, c: tagged(versions(causes=(("E1", "E2", c),)), 1, f"V{n}", n)     # noqa: E731
    d1 = S.decide(crit(f("F1", "cause", "timeline"), f("F9", "order", "timeline")), v(1, "causes"), max_rounds=9)
    d2 = S.decide(crit(f("F9", "order", "timeline"), version="C2"), v(2, "enables"), d1, max_rounds=9)      # F1 fixed
    assert d2["ledger"]["F1"]["status"] == "resolved" and not d2.get("regressed")
    d3 = S.decide(crit(f("F1", "cause", "timeline"), version="C3"), v(3, "motive"), d2, max_rounds=9)   # F1 is back
    assert d3["rounds"][-1]["score"] == [0, 1, 1, 0] and d3["regressed"] and d3["final_versions"]["round"] == 2


def test_the_best_rounds_result_goes_to_the_video_and_the_report():
    import tempfile
    import graph
    from memory_store import ForenSynthMemory
    import steps
    mem = ForenSynthMemory(str(Path(tempfile.mkdtemp()) / "m.db"))
    good, bad = tagged(versions(), 1, "V1", 1), tagged(versions(people=(("M1",), ("M2",), ("M3",))), 2, "V2", 2)
    for v in (good, bad):
        v["tl"]["case_id"] = v["er"]["case_id"] = "C1"
        v["er"].update(status="success", entity_count=len(v["er"]["canonical_entities"]))
    d1 = S.decide(crit(f("F1", "identity", "er")), good)
    d2 = S.decide(crit(f("F2", "same_event", "timeline", "blocking"), version="C2"), bad, d1)
    state = {"prev_decision": d2, "crit_ver": "C2", "round_results": {"C1": good, "C2": bad}}
    out = graph.keep_best_round(mem, state, d2)
    assert out["tl_result"] is good["tl"] and out["tl_ver"] == "V1"
    from scene_planner import build_scene_specs
    try:
        spec = build_scene_specs("C1", mem.db_path, timeline=good["tl"],
                                 critique={"critique_version": "C1", "findings": [f("F1", "identity", "er")]})
        assert spec["tl_version"] == "V1"
    except Exception as exc:            # the planner draws scenes from events: the synthetic ones are bare
        assert "tl_version" not in str(exc)
    mem.save_showrunner_run({**d2, "action_taken": d2["action"]})
    mem.save_timeline({**good["tl"], "events": []})
    mem.save_timeline({**bad["tl"], "events": []})
    inputs = steps.report_inputs(mem, "C1")
    assert inputs["tl"]["timeline_version"] == "V1"


# ── what is stored for every round ───────────────────────────────────────────

def test_every_decision_carries_what_is_open_after_its_round():
    d = S.decide(crit(f("F1", "identity", "er"), f("F2", "cause", "timeline"), f("F4", "role_vs_fir", "none", "info")),
                 tagged(versions(), 1, "V1", 1))
    kinds = {q.get("finding_id"): q["kind"] for q in d["open_questions"]}
    assert d["action"] == "re_run_er" and kinds == {"F1": "being_fixed", "F2": "waiting", "F4": "for_the_report"}


def test_each_rounds_exact_result_is_in_the_memory_store():
    import tempfile
    import graph
    from memory_store import ForenSynthMemory
    mem = ForenSynthMemory(str(Path(tempfile.mkdtemp()) / "m.db"))
    good, bad = tagged(versions(), 1, "V1", 1), tagged(versions(people=(("M1",), ("M2",), ("M3",))), 2, "V2", 2)
    for v in (good, bad):
        v["tl"]["case_id"] = v["er"]["case_id"] = "C1"
        v["er"].update(status="success", entity_count=len(v["er"]["canonical_entities"]))
    mem.save_round("C1", 1, "C1", **good)
    mem.save_round("C1", 2, "C2", **bad)
    rounds = mem.load_rounds("C1")
    assert [r["round"] for r in rounds.values()] == [1, 2] and rounds["C1"]["tl"]["timeline_version"] == "V1"
    d1 = S.decide(crit(f("F1", "identity", "er")), good)
    d2 = S.decide(crit(f("F2", "same_event", "timeline", "blocking"), version="C2"), bad, d1)
    out = graph.keep_best_round(mem, {"case_id": "C1", "crit_ver": "C2", "round_results": {}}, d2)     # nothing in state
    assert out["tl_result"]["timeline_version"] == "V1"
    mem.reset_case_results("C1")
    assert mem.load_rounds("C1") == {}
