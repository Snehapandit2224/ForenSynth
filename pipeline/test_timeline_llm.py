"""
The LLM-based Timeline (agents/timeline_llm_agent.py, agents/event_graph.py)
with a scripted LLM: what the code does with good, wrong and missing answers.
Synthetic observations - no real case, no model, no GPU.

    python -m pytest pipeline/test_timeline_llm.py
    python pipeline/test_timeline_llm.py        # without pytest
"""
import json
import logging
import re
import sys
import tempfile
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import event_graph as EG  # noqa: E402
import timeline_llm_agent as T  # noqa: E402


def _o(oid, entity, ev, modality, ts, **kw):
    return {"obs_id": oid, "entity": entity, "evidence_id": ev, "modality": modality, "timestamp": ts,
            "time_basis": "explicit", "content": f"{entity}: {oid}", "evidence": f"quote {oid}", "event_type": "OTHER",
            "how_known": "saw", **kw}


OBS = [
    _o("O1", "unknown_person_A@E1", "E1", "video", "2026-11-20T09:02:10", time_source="verified_clock", device_id="CAM_1",
       event_type="LEAVE", clip_start_sec=130),
    _o("O2", "E2_SPEAKER_00", "E2", "audio", "2026-11-20T09:02:00", content="says he is out now", event_type="LEAVE",
       time_text="now", reported_by="E2_SPEAKER_00"),
    _o("O3", "Ravi", "E4", "text", "2026-11-20T09:03:00", time_basis="document_date", content="done", event_type="COMMUNICATE"),
    _o("O4", "unknown_person_B@E1", "E1", "video", "2026-11-20T09:00:00", time_source="verified_clock", device_id="CAM_1",
       event_type="ENTER", clip_start_sec=10),
    _o("O5", "unknown_person_2@C_FIR", "C_FIR", "text", "", time_basis="window", fir_derived=True, event_type="TAKE",
       claim_window=["2026-11-20T08:30:00", "2026-11-20T09:30:00"], content="a man took the bag"),
    _o("O6", "rk_ops", "E5", "text", "2026-11-20T09:00:30", entity_type="account", event_type="ACCESS", content="door opened"),
    _o("O7", "Ravi", "E6", "text", "", time_basis="unknown", content="Ravi ran to the station", event_type="LEAVE",
       how_known="was_told", told_by="Meena"),
    _o("O8", "unknown_person_A@E3", "E3", "video", "2026-11-20T09:20:00", time_source="verified_clock", device_id="CAM_2",
       event_type="LEAVE"),
]
ER = {"canonical_entities": [
    {"entity_id": "ENT_001", "primary_alias": "Ravi", "mention_ids": ["M3", "M4"], "aliases": ["E2_SPEAKER_00", "Ravi", "unknown_person_A@E1", "unknown_person_A@E3"],
     "sources": ["O1", "O2", "O3", "O7", "O8"], "possibly_same_as": []},
    {"entity_id": "ENT_002", "primary_alias": "unknown_person_B@E1", "aliases": ["unknown_person_B@E1"], "sources": ["O4"]},
    {"entity_id": "ENT_003", "primary_alias": "unknown_person_2@C_FIR", "aliases": ["unknown_person_2@C_FIR"], "sources": ["O5"],
     "possibly_same_as": ["M3"]},
    {"entity_id": "ENT_004", "primary_alias": "rk_ops", "aliases": ["rk_ops"], "sources": ["O6"], "entity_type": "account"}],
    "clusters": [], "conflicts": [], "open_questions": []}
CLAIMS = [{"claim_id": "C1", "claim": "The man left the booth at about 09:02.", "question": "Who, if anyone, left?",
           "fir_obs_ids": ["O5"], "timestamp": "2026-11-20T09:02:00"},
          {"claim_id": "C2", "claim": "A knife was used.", "question": "Was any weapon used?", "fir_obs_ids": [],
           "claim_window": ["2026-11-21T10:00:00", "2026-11-21T11:00:00"]}]


class Script:
    """Scripted answers. Each reason cites the observations it is about."""
    available, model = True, "scripted"

    def __init__(self, groups=(("O1", "O2", "O3"),), place=None, order=None, cause=None, claim=None, review=None,
                 strength="strong"):
        self.strength = strength
        self.groups, self.place, self.order, self.cause, self.claim, self.review = groups, place or {}, order or {}, cause or {}, claim or {}, review
        self.calls = []

    def ask(self, system, user, max_tokens=0, schema=None):
        self.calls.append({T.SAME_PROMPT: "same", T.PLACE_PROMPT: "place", T.ORDER_PROMPT: "order", T.CAUSE_PROMPT: "cause",
                           T.REVIEW_PROMPT: "review", T.CLAIM_PROMPT: "claim"}.get(system, "?"))
        obs = set(re.findall(r"\bO\d+\b", user))
        if system == T.SAME_PROMPT:
            return {"groups": [{"accounts": list(g), "strength": self.strength, "for": [f"{', '.join(g)}: same moment"], "against": []}
                               for g in self.groups if set(g) <= obs]}
        if system == T.PLACE_PROMPT:
            account = re.search(r"ACCOUNT:\n(O\d+)", user).group(1)
            target = self.place.get(account)
            event = next((m.group(1) for m in re.finditer(r"^(E\d+):\n((?:  .*\n?)+)", user, re.M) if target and target in m.group(2)), None)
            return {"event": event or "none", "strength": "moderate", "for": [f"{account}, {target}: fits"] if event else [], "against": []}
        if system in (T.ORDER_PROMPT, T.CAUSE_PROMPT):
            table, field = (self.order, "order") if system == T.ORDER_PROMPT else (self.cause, "relation")
            out = []
            for q, x, y, block in re.findall(r"(Q\d+): first (E\d+), then (E\d+)[^\n]*\n((?:.*\n?)*?)(?=\nQ\d+:|\Z)", user):
                first = set(re.findall(r"\bO\d+\b", block.split(f"{y}:\n")[0]))
                second = set(re.findall(r"\bO\d+\b", block.split(f"{y}:\n")[1]))
                hit = next((v for (a, b), v in table.items() if a in first and b in second), None)
                rev = next((v for (a, b), v in table.items() if b in first and a in second), None)
                value = hit or ({"before": "after", "after": "before"}.get(rev, rev) if rev and field == "order" else None)
                value = value or ("unknown" if field == "order" else "none")
                ids = sorted(first)[:1] + sorted(second)[:1]
                out.append({"pair": q, field: value, "strength": "moderate", "for": [f"{', '.join(ids)}: as the accounts say"], "against": []})
            return {"pairs": out}
        if system == T.REVIEW_PROMPT:
            return self.review(user) if self.review else {"remove": [], "conflicts": [], "why": "fine"}
        if system == T.CLAIM_PROMPT:
            cid = re.search(r"CLAIM (C\d+)", user).group(1)
            status, cites = self.claim.get(cid, ("not_tested", []))
            return {"status": status, "strength": "moderate", "for": [f"{c}: shows it" for c in cites], "against": []}
        return None


def _run(llm, **kw):
    return T.run(OBS, ER, "C1", llm, kw.pop("claims", CLAIMS), **kw)


def _event_with(res, oid):
    return next(e for e in res["events"] if oid in e["obs_ids"])


# ── 1, 2: accounts, windows, stretches ───────────────────────────────────────

def test_windows_follow_how_well_the_time_is_known():
    verified = EG.window(OBS[0])
    assert verified[1] - verified[0] == 2 * EG.VERIFIED_SLACK and verified[2] == "narrow"
    approx = EG.window({**OBS[1], "time_approximate": True})
    assert approx[1] - approx[0] == 2 * EG.APPROX_SLACK
    assert EG.window(OBS[4])[2] == "wide" and EG.window(OBS[6]) == (None, None, "none")


def test_what_counts_as_one_source():
    accounts, _ = EG.build_accounts(OBS, ER)
    rec = {a.obs_id: a.record for a in accounts}
    assert rec["O5"] == "fir" and rec["O1"] == "camera:CAM_1" == rec["O4"]
    assert rec["O7"].startswith("person:Meena")                              # what Meena told is Meena's account
    assert EG.record_of({"evidence_id": "E9", "derived_from": "E2", "modality": "text"}, lambda *a: None) == "record:E2"


def test_stretches_hold_only_overlapping_narrow_accounts():
    accounts, _ = EG.build_accounts(OBS, ER)
    runs = [[a.obs_id for a in r] for r in EG.stretches(accounts)]
    assert len(runs) == 1 and set(runs[0]) == {"O1", "O2", "O3", "O4", "O6"}      # O8 alone, O5 wide, O7 undated


def test_a_crowded_stretch_is_cut_into_overlapping_parts():
    many = [_o(f"O{i}", f"p{i}", f"E{i}", "text", "2026-11-20T09:00:00") for i in range(25)]
    runs = EG.stretches(EG.build_accounts(many, {"canonical_entities": []})[0])
    assert all(len(r) <= EG.STRETCH_MAX for r in runs) and len({a.obs_id for r in runs for a in r}) == 25
    assert set(a.obs_id for a in runs[0]) & set(a.obs_id for a in runs[1])


def test_two_events_of_one_clip_cannot_be_one():
    accounts = {a.obs_id: a for a in EG.build_accounts(OBS, ER)[0]}
    twin = {a.obs_id: a for a in EG.build_accounts([OBS[0], {**OBS[3], "timestamp": OBS[0]["timestamp"]}], ER)[0]}
    assert "recording" in EG.separate(twin["O1"], twin["O4"])
    assert "cannot overlap" in EG.separate(accounts["O1"], accounts["O8"])


# ── 7: the graph ─────────────────────────────────────────────────────────────

def test_order_from_times_is_certain_and_a_loop_is_refused():
    llm = Script(order={("O1", "O4"): "before"})                # wrong: O4 (09:00) is certainly before O1 (09:02)
    res = _run(llm)
    e1, e4 = _event_with(res, "O1")["event_id"], _event_with(res, "O4")["event_id"]
    before = {(x["source"], x["target"]) for x in res["timeline_graph"]["edges"] if x["relation"] == "BEFORE"}
    assert int(e4[1:]) < int(e1[1:])
    assert (e1, e4) not in before


def _order_edge(a, b, relation, strength="moderate"):
    import identity_graph as IG
    return {**IG.new_edge(a, b, relation, strength), "pair": f"{a}|{b}", "ea": a, "eb": b}


def test_an_order_that_would_make_a_loop_is_not_added():
    events = [{"id": i, "start": None, "end": None, "files": set(), "modality_one": "text", "position": 0} for i in ("E1", "E2", "E3")]
    edges = {e["pair"]: e for e in [_order_edge("E1", "E2", "before", "strong"), _order_edge("E2", "E3", "before"),
                                    _order_edge("E3", "E1", "before")]}
    built = EG.build_order(events, edges)
    assert built["loops"] and built["loops"][0]["edge"] == "E3|E1"
    import networkx as nx
    assert nx.is_directed_acyclic_graph(built["graph"])


def test_weak_order_is_not_used():
    events = [{"id": i, "start": None, "end": None, "files": set(), "modality_one": "text", "position": 0} for i in ("E1", "E2")]
    assert not EG.build_order(events, {"E1|E2": _order_edge("E1", "E2", "before", "weak")})["graph"].edges


def test_accounts_that_cannot_be_one_event_are_never_joined_and_weak_never_joins():
    import identity_graph as IG
    twin = [OBS[0], {**OBS[3], "timestamp": OBS[0]["timestamp"]}, OBS[1]]
    accounts = EG.build_accounts(twin, ER)[0]
    same = lambda a, b, s: {**IG.new_edge(a, b, "same", s), "kind": "same_event"}
    edges = {e["pair"]: e for e in [same("O1", "O2", "strong"), same("O2", "O4", "strong")]}
    built = EG.build_events(accounts, edges)
    assert built["contradictions"] and not any({"O1", "O4"} <= set(g) for g in built["events"])
    weak = EG.build_events(accounts, {"O1|O2": same("O1", "O2", "weak")})
    assert weak["possible"] == ["O1|O2"] and not any(len(g) > 1 for g in weak["events"])


def test_an_effect_before_its_cause_is_rejected():
    import networkx as nx
    g = nx.DiGraph([("E1", "E2")])
    assert EG.check_cause(g, "E2", "E1") == "the effect is before the cause" and EG.check_cause(g, "E1", "E2") is None


def test_confidence_comes_from_the_evidence():
    accounts = {a.obs_id: a for a in EG.build_accounts(OBS, ER)[0]}
    three = [accounts[x] for x in ("O1", "O2", "O3")]
    assert EG.sources(three) == sorted({accounts["O1"].record, accounts["O2"].record, accounts["O3"].record})
    assert EG.confidence(three, False, False) > EG.confidence([accounts["O1"]], False, False) > EG.confidence([accounts["O5"]], False, False)
    assert EG.basis([accounts["O5"]]) == "claim" and EG.basis([accounts["O7"]]) == "reported"


# ── 3-6, 8-10: the run ───────────────────────────────────────────────────────

def test_no_old_action_tags_only_event_types():
    res = _run(Script())
    e = _event_with(res, "O1")
    assert e["event_types"] == ["COMMUNICATE", "LEAVE"] and e["action_tags"] == ["COMMUNICATE", "LEAVE"]
    stray = [_o("O9", "x", "E9", "text", "2026-11-20T09:02:00", action="TAMPER")]      # an old tag on the way in is ignored
    assert T.run(stray, {"canonical_entities": []}, "C", None)["events"][0]["action_tags"] == []


def test_the_schema_explains_the_types_in_each_prompt():
    schema = {"kind": "case_schema",
              "event_types": [{"name": "PULL_AWAY", "kind_of": "TAKE", "definition": "pulls an item off a person"}]}
    obs = [{**OBS[0], "event_type": "PULL_AWAY"}, OBS[1]]
    seen = []

    class Watch(Script):
        def ask(self, system, user, max_tokens=0, schema=None):
            seen.append(user)
            return super().ask(system, user, max_tokens, schema)
    T.run(obs, ER, "C1", Watch(groups=()), [], schema=schema)
    assert "PULL_AWAY: pulls an item off a person (a kind of TAKE)" in seen[0]
    assert "- LEAVE: " in seen[0] and "- ATTACK" not in seen[0]       # only the types in that prompt


def test_accounts_of_one_moment_become_one_event():
    res = _run(Script())
    e = _event_with(res, "O1")
    assert set(e["obs_ids"]) == {"O1", "O2", "O3"} and e["independent_sources"] == 3 and e["corroboration"] == 2
    assert e["entity_id"] == "ENT_001" and e["timestamp"] == "2026-11-20T09:02:10"     # the camera's checked time
    assert res["mode"] == "full" and res["llm_calls_made"] > 0


def test_impossible_groups_are_sent_back_and_not_joined():
    res = _run(Script(groups=(("O1", "O4"), ("O1", "O2", "O3"))))
    assert _event_with(res, "O1")["event_id"] != _event_with(res, "O4")["event_id"]


def test_a_wide_account_is_placed_into_an_event_but_never_counts_as_a_source():
    res = _run(Script(place={"O5": "O1"}))
    e = _event_with(res, "O1")
    assert "O5" in e["obs_ids"] and "fir" not in e["corroborated_by"] and e["independent_sources"] == 3


def test_an_undated_account_is_ordered_against_its_persons_events():
    res = _run(Script(order={("O1", "O7"): "before"}))
    e1, e7 = _event_with(res, "O1")["event_id"], _event_with(res, "O7")["event_id"]
    assert any(x["source"] == e1 and x["target"] == e7 for x in res["timeline_graph"]["edges"] if x["relation"] == "BEFORE")


def test_causes_are_kept_only_forwards():
    res = _run(Script(cause={("O1", "O7"): "causes"}))             # same person: leaving, then running off
    link = res["causal_links"][0]
    assert link["kind"] == "causes" and link["source"] == _event_with(res, "O1")["event_id"]
    res2 = _run(Script(cause={("O8", "O1"): "causes"}))          # O8 (09:20) cannot cause O1 (09:02): never even asked
    assert not res2["causal_links"]


def test_a_claim_needs_evidence_other_than_the_fir():
    res = _run(Script(place={"O5": "O1"}, claim={"C1": ("supported", ["O5"])}))
    c1 = next(c for c in res["claims_tested"] if c["claim_id"] == "C1")
    assert c1["status"] == "unresolved"                          # only the FIR was cited: sent back, then not accepted
    res = _run(Script(place={"O5": "O1"}, claim={"C1": ("supported", ["O1"])}))
    assert next(c for c in res["claims_tested"] if c["claim_id"] == "C1")["status"] == "supported"


def test_a_claim_is_tested_against_events_at_its_time_whoever_is_in_them():
    res = _run(Script(claim={"C1": ("supported", ["O1"])}))       # the FIR's man is not identified as anyone
    c1 = next(c for c in res["claims_tested"] if c["claim_id"] == "C1")
    assert c1["status"] == "supported" and _event_with(res, "O1")["event_id"] in c1["events"]


def test_no_evidence_is_not_tested_never_contradicted():
    res = _run(Script())
    c2 = next(c for c in res["claims_tested"] if c["claim_id"] == "C2")
    assert c2["status"] == "not_tested" and not c2["events"]


def test_a_fragile_event_is_reviewed_and_can_be_split_with_a_conflict_noted():
    seen = []

    def review(user):
        seen.append(user)
        event = re.search(r"(E\d+) is held together", user).group(1)
        return {"remove": ["L1"], "conflicts": [{"event": event, "detail": "the call says two people left"}], "why": "O2 differs"}
    res = _run(Script(groups=(("O1", "O2"),), strength="moderate", review=review))
    assert seen and "held together by weak links" in seen[0]
    assert _event_with(res, "O1")["event_id"] != _event_with(res, "O2")["event_id"]
    assert any(c["conflict_type"] == "accounts_disagree" for c in res["conflicts_summary"])


def test_a_rerun_asks_again_only_what_the_critique_disputed():
    cache = Path(tempfile.mkdtemp()) / "c.json"
    first = _run(Script(order={("O1", "O7"): "before"}), cache_path=cache)
    e1, e7 = _event_with(first, "O1")["event_id"], _event_with(first, "O7")["event_id"]
    same = Script(order={("O1", "O7"): "before"})
    again = _run(same, cache_path=cache, previous=first)
    assert same.calls == [] and again["mode"] == "rerun"
    disputed = Script(order={("O1", "O7"): "before"})
    _run(disputed, cache_path=cache, previous=first, disputed_edges=[[e1, e7]])
    assert sorted(disputed.calls) == ["cause", "order"]        # the disputed pair's order and cause again, nothing else


def test_without_an_llm_only_the_times_order_events():
    res = _run(None)
    assert res["mode"] == "fallback" and len(res["events"]) == len(OBS)
    assert all(c["status"] == "not_tested" for c in res["claims_tested"])
    assert any(x["label"] == "time windows" for x in res["timeline_graph"]["edges"])


def test_output_is_what_the_critique_memory_and_report_read():
    import networkx as nx
    from critique_agent import _check_causal_cycles
    from memory_store import ForenSynthMemory
    res = _run(Script(place={"O5": "O1"}, order={("O1", "O7"): "before"}, cause={("O1", "O7"): "causes"}))
    for e in res["events"]:
        assert {"event_id", "obs_ids", "timestamp", "ts_epoch", "location", "entity_id", "primary_alias", "aliases",
                "modality", "content", "confidence", "role", "action_tags", "conflict_flag", "reasoning", "basis",
                "corroboration", "corroborated_by", "claim_window", "denial"} <= set(e)
    assert sorted(o for e in res["events"] for o in e["obs_ids"]) == sorted(o["obs_id"] for o in OBS)
    g = nx.DiGraph((x["source"], x["target"]) for x in res["timeline_graph"]["edges"] if x["relation"] == "BEFORE")
    assert nx.is_directed_acyclic_graph(g) and _check_causal_cycles(res) is None
    db = Path(tempfile.mkdtemp()) / "t.db"
    ForenSynthMemory(str(db)).save_timeline(res)
    json.dumps(res)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {type(exc).__name__} {exc}")
    sys.exit(1 if failed else 0)


# ── fixes from the field audit ───────────────────────────────────────────────

def test_a_log_lines_time_is_a_device_time():
    line = {"modality": "text", "doc_type": "log", "time_basis": "explicit", "timestamp": "2026-11-18T22:36:12",
            "time_text": "2026-11-18 22:36:12"}
    assert EG._slack({**line, "clock_status": "verified"}) == EG.VERIFIED_SLACK
    assert EG._slack(line) == EG.DEVICE_SLACK
    assert EG._slack({**line, "doc_type": "account"}) == EG.STATED_SLACK     # a person writing "22:36"


def test_about_nine_is_approximate_from_any_source():
    for text in ("about 9", "around 8:45", "9-ish", "approx. 21:00"):
        assert EG._slack({"modality": "text", "time_basis": "explicit", "time_text": text}) == EG.APPROX_SLACK, text
    assert EG._slack({"modality": "text", "time_basis": "explicit", "time_text": "at 9:05"}) == EG.STATED_SLACK


def test_two_exports_of_one_system_are_one_source():
    a = {"modality": "text", "doc_type": "log", "device_id": "ACCESS_CTRL_01", "evidence_id": "E3"}
    assert EG.record_of(a, lambda *x: None) == EG.record_of({**a, "evidence_id": "E9"}, lambda *x: None)
    assert EG.record_of({**a, "doc_type": "email"}, lambda *x: None) != EG.record_of({**a, "doc_type": "email", "evidence_id": "E9"},
                                                                                       lambda *x: None)


def test_what_the_camera_cannot_see_is_shown():
    o = {**OBS[0], "cannot_see": "the bag's contents"}
    a = EG.build_accounts([o], ER)[0][0]
    assert "the camera cannot see the bag's contents" in EG.short(a, EG.build_accounts([o], ER)[1])


# ── a time recalled days later is a wide window ────────────────────────────────
def test_a_time_recalled_days_later_is_wider_but_not_the_firs_or_a_devices():
    told = {"modality": "audio", "timestamp": "2026-11-20T09:30:00", "time_basis": "explicit", "time_text": "around nine-thirty",
            "time_relation": "earlier", "said_at": "2026-11-23T14:00:26"}
    lo, hi, width = EG.window(told)
    assert (hi - lo) / 2 == EG.RECALLED_APPROX_SLACK and width == "wide"
    same_day = {**told, "said_at": "2026-11-20T11:00:00"}
    assert (lambda w: (w[1] - w[0]) / 2)(EG.window(same_day)) == EG.APPROX_SLACK
    stated = {**told, "time_text": "at 9:30"}
    assert (lambda w: (w[1] - w[0]) / 2)(EG.window(stated)) == EG.RECALLED_STATED_SLACK
    fir = {**told, "fir_derived": True, "written_at": "2026-11-21T12:40:00"}
    assert (lambda w: (w[1] - w[0]) / 2)(EG.window(fir)) == EG.APPROX_SLACK
    log = {"modality": "text", "doc_type": "log", "timestamp": "2026-11-20T09:03:41", "time_basis": "explicit",
           "written_at": "2026-11-23T10:00:00", "time_text": "09:03:41"}
    assert not EG.recalled_later(log)
