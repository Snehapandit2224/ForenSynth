"""
Phase 3: Case Brief, ER, Timeline, Roles, Critique and Showrunner changes. Code only: no model, no network.

    python -m pytest pipeline/test_phase3.py
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import case_brief_agent as CB  # noqa: E402
import critique_checks as K  # noqa: E402
import critique_llm_agent as C  # noqa: E402
import er_agent as ER  # noqa: E402
import event_graph as EG  # noqa: E402
import identity_graph as IG  # noqa: E402
import roles_agent as R  # noqa: E402
import showrunner_v2 as S  # noqa: E402
import timeline_llm_agent as T  # noqa: E402


# ── Case Brief ───────────────────────────────────────────────────────────────

def _st(how="saw", text="The guard saw a man take the bag.", quote="I saw a man take the bag."):
    return {"S1": {"text": text, "quote": quote, "people": ["P2"], "how_known": how}}


def test_basis_follows_how_the_informant_knows_it():
    assert CB.BASIS == {"saw": "observed", "was_told": "reported", "inferred": "suspicion", "not_stated": "stated"}


def test_a_suspicion_stays_a_suspicion():
    st = _st("inferred", "The informant suspects the man took the bag.", "I suspect the man took the bag.")
    raw = {"statement_ids": ["S1"], "claim": "The man took the bag.", "question": "Who took the bag?", "type": "who"}
    got, why = CB.check_claim(raw, st)
    assert got is None and "suspicion" in why
    raw["claim"] = "The informant suspects the man took the bag."
    got, why = CB.check_claim(raw, st)
    assert got is not None, why


def test_the_dedup_guard_keeps_negations_numbers_and_suspicions_apart():
    assert CB._same_polarity_and_numbers("The man entered at 9.", "The man entered at 9.")
    assert not CB._same_polarity_and_numbers("The man entered at 9.", "The man did not enter at 9.")
    assert not CB._same_polarity_and_numbers("The man entered at 9.", "The man entered at 7.")
    assert not CB._same_polarity_and_numbers("The man took the bag.", "The informant suspects the man took the bag.")


# ── ER ───────────────────────────────────────────────────────────────────────

def _m(mid, **kw):
    return IG.Mention(mention_id=mid, label=kw.pop("label", mid), file=kw.pop("file", f"F{mid}"),
                      modality=kw.pop("modality", "text"), obs_ids=kw.pop("obs_ids", [f"O{mid[1:]}"]), **kw)


def test_a_shared_full_name_is_not_joined_by_code():
    er = SimpleNamespace(mentions=[_m("M1", name="Omar Haddad"), _m("M2", name="Omar Haddad")], different=set(),
                         recorded=[], trail=lambda *a: None)
    er.record = lambda *a, **k: er.recorded.append(a) or {}
    ER.ERAgent.rule_edges(er) if hasattr(ER, "ERAgent") else _rule_edges(er)
    assert er.recorded == []
    assert any(c.startswith("same name") for c in IG.clues(er.mentions[0], er.mentions[1]))


def _rule_edges(er):
    cls = next(v for v in vars(ER).values() if isinstance(v, type) and hasattr(v, "rule_edges"))
    cls.rule_edges(er)


def test_the_same_own_phone_is_still_joined_by_code():
    er = SimpleNamespace(mentions=[_m("M1", contacts=["+10000000001"]), _m("M2", contacts=["+10000000001"])],
                         different=set(), recorded=[], trail=lambda *a: None)
    er.record = lambda *a, **k: er.recorded.append(a) or {}
    _rule_edges(er)
    assert er.recorded and er.recorded[0][2:4] == ("same", "strong")


def test_a_linked_number_is_a_weak_clue_only():
    a, b = _m("M1", linked_contacts=["+10000000002"]), _m("M2", contacts=["+10000000002"])
    cl = IG.clues(a, b)
    assert not any(c.startswith("same phone") for c in cl)
    assert any("linked to both" in c and "weak" in c for c in cl)


def test_seen_elsewhere_at_once_is_a_clue_against():
    t = [["2026-01-01T10:00:00", "2026-01-01T10:30:00", "device"]]
    a = _m("M1", modality="video", capture=["north gate"], devices=["CAM1"], times=t)
    b = _m("M2", modality="video", capture=["south lobby"], devices=["CAM2"], times=t)
    assert IG.elsewhere_at_once(a, b)
    assert any("(against)" in c for c in IG.clues(a, b))
    b.devices = ["CAM1"]
    assert not IG.elsewhere_at_once(a, b)


def test_a_same_answer_must_cite_both_sides():
    cls = next(v for v in vars(ER).values() if isinstance(v, type) and hasattr(v, "cites_both"))
    fake = SimpleNamespace(obs_of=lambda ms: {"O1"} if ms == ["M1"] else {"O2"})
    assert cls.cites_both(fake, ["M1"], ["M2"], ["O1, O2: same voice"])
    assert not cls.cites_both(fake, ["M1"], ["M2"], ["O1: wears a cap"])


def test_a_vote_tie_picks_the_weaker_strength():
    strengths = ["strong", "weak"]
    pick = max(set(strengths), key=lambda s: (strengths.count(s), IG.STRENGTHS.index(s)))
    assert pick == "weak"
    assert "G.STRENGTHS.index(s)" in Path(ER.__file__).read_text(encoding="utf-8")


# ── Timeline ─────────────────────────────────────────────────────────────────

def _acc(oid, start, end, clock="", checked=True):
    return SimpleNamespace(obs_id=oid, start=start, end=end, clock=clock, clock_checked=checked)


def test_one_camera_is_exact_against_itself():
    a, b = _acc("O1", 0, 10, "CAM1", False), _acc("O2", 100, 110, "CAM1", False)
    assert EG.drift(a, b) == 0 and not EG.overlap(a, b)


def test_two_unchecked_clocks_may_differ_by_the_drift():
    a, b = _acc("O1", 0, 10, "CAM1", False), _acc("O2", 100, 110, "CAM2", True)
    assert EG.drift(a, b) == IG.CLOCK_DRIFT_SEC and EG.overlap(a, b)
    a.clock_checked = True
    assert EG.drift(a, b) == 0 and not EG.overlap(a, b)


def test_a_persons_words_get_no_clock_drift():
    a, b = _acc("O1", 0, 10, ""), _acc("O2", 100, 110, "CAM2", False)
    assert EG.drift(a, b) == 0


def test_a_quoted_copy_adds_no_independent_source():
    m = lambda r, copy=False, fir=False: SimpleNamespace(record=r, copy=copy, fir=fir)  # noqa: E731
    assert EG.sources([m("person:A"), m("record:mail", copy=True)]) == ["person:A"]
    assert EG.sources([m("record:mail", copy=True), m("record:mail2", copy=True)]) == ["copy:record:mail"]
    assert EG.sources([m("fir", fir=True)]) == []


def test_the_informant_elsewhere_is_not_independent():
    obs = [{"obs_id": "O1", "fir_derived": True, "reported_by": "P1", "evidence_id": "FIR", "content": "x"},
           {"obs_id": "O2", "reported_by": "Speaker_A", "how_known": "saw", "evidence_id": "REC1", "content": "x"},
           {"obs_id": "O3", "reported_by": "Speaker_A", "how_known": "saw", "evidence_id": "REC2", "content": "x"},
           {"obs_id": "O4", "how_known": "was_told", "told_by": "Speaker_A", "reported_by": "Speaker_B",
            "evidence_id": "REC1", "content": "x"}]
    # the informant is P1 in the FIR and Speaker_A in REC1; Speaker_A in REC2 is somebody else
    er = {"canonical_entities": [
        {"entity_id": "ENT_001", "primary_alias": "informant", "aliases": ["P1", "Speaker_A"], "sources": [],
         "labels": [["FIR", "P1"], ["REC1", "Speaker_A"]], "mention_ids": ["M1", "M2"]},
        {"entity_id": "ENT_002", "primary_alias": "other", "aliases": ["Speaker_A "], "sources": [],
         "labels": [["REC2", "Speaker_A"]], "mention_ids": ["M3"]},
        {"entity_id": "ENT_003", "primary_alias": "third", "aliases": ["Speaker_B"], "sources": [],
         "labels": [["REC1", "Speaker_B"]], "mention_ids": ["M4"]}]}
    accounts, _ = EG.build_accounts(obs, er)
    assert T.informant_statements(obs, er, accounts) == {"O2", "O4"}


def test_claim_prompts_agree_single_and_batched():
    for p in (T.CLAIM_PROMPT, T.CLAIM_BATCH_PROMPT if hasattr(T, "CLAIM_BATCH_PROMPT") else T.CLAIM_PROMPT):
        assert "WHOLE claim" in p and "CONFLICTS" in p and '"for" holds' in p
        assert "not independent of the FIR" in p


def test_place_prompts_define_none_and_unresolved():
    assert '"none": it is none of these events' in T.PLACE_PROMPT
    assert '"unresolved"' in T.PLACE_PROMPT
    assert "Never a cause" not in T.CAUSE_PROMPT


def test_retrieval_and_index_flags_are_bounded_and_off_by_default():
    assert T.MAX_RETRIEVAL_CLAIMS == 10
    assert T.CLAIM_INDEX_SINGLE is False


# ── Roles ────────────────────────────────────────────────────────────────────

def test_a_join_without_a_strong_link_marks_its_observations():
    er = {"canonical_entities": [{"entity_id": "ENT_001", "mention_ids": ["M1", "M2", "M3"]}],
          "identity_graph": {"mentions": [{"mention_id": "M1", "obs_ids": ["O1"]}, {"mention_id": "M2", "obs_ids": ["O2"]},
                                          {"mention_id": "M3", "obs_ids": ["O3"]}],
                             "edges": [{"a": "M1", "b": "M2", "relation": "same", "strength": "strong"},
                                       {"a": "M2", "b": "M3", "relation": "same", "strength": "moderate"}]}}
    assert R.doubtful_links(er) == {"ENT_001": {"O3"}}


def test_the_prompt_says_how_many_events_are_shown():
    a = SimpleNamespace(obs_id="O1")
    profile = {"name": "P", "entity_id": "ENT_001", "type": "person", "in_doubt": [], "doubtful_obs": {"O1"},
               "events": [{"event_id": "E1", "event": {"timestamp": "t", "obs_ids": ["O1"]}, "own": [(a, "did it")]}],
               "not_shown": [{"event_id": "E2", "event": None, "how": ["told or reported it, without seeing it"]}],
               "total_events": 2}
    orig = EG.short
    EG.short = lambda acc, people: f"{acc.obs_id} line"
    try:
        user, allowed = R.prompt_for(profile, {}, {"O1": a})
    finally:
        EG.short = orig
    assert "1 of 2 events shown" in user and "index only" in user and "E2" in user
    assert "identity in doubt" in user and allowed == {"O1"}


def test_role_definitions_say_fir_only_is_weak():
    assert "only the FIR supports is weak" in R.ROLE_PROMPT
    assert "identity in doubt" in R.ROLE_PROMPT


# ── Critique ─────────────────────────────────────────────────────────────────

def test_the_case_for_is_asked_after_the_case_against():
    assert C._RULES.index("case_against") < C._RULES.index("case_for")
    assert {"case_for", "kind"} <= set(C.VERDICT_FORMAT["required"])
    assert "missed_events" in C.CLAIM_FORMAT["required"]


def _critic():
    return SimpleNamespace(known={"O1", "O2"})


def test_holds_needs_the_case_for_and_wrong_is_always_an_error():
    check = C.Critic.verdict_check(_critic(), {"O1", "O2"})
    got, problems = check({"case_against": ["O1: x"], "case_for": [], "verdict": "holds", "strength": "moderate",
                           "kind": "none", "objection": ""})
    assert got is None and problems
    got, _ = check({"case_against": ["O1: x"], "case_for": ["O2: y"], "verdict": "wrong", "strength": "strong",
                    "kind": "uncertainty", "objection": "O2: shows otherwise"})
    assert got["kind"] == "error"
    got, _ = check({"case_against": ["O1: x"], "case_for": ["O2: y"], "verdict": "doubtful", "strength": "weak",
                    "kind": "bogus", "objection": "O1: unclear"})
    assert got["kind"] == "uncertainty"


def test_story_windows_slide_with_overlap_and_say_what_is_left():
    ids = [f"E{n}" for n in range(1, 61)]
    parts, left = C.story_windows(ids)
    assert parts[0][-C.STORY_OVERLAP:] == parts[1][:C.STORY_OVERLAP] and not left
    assert parts[-1][-1] == "E60"
    many = [f"E{n}" for n in range(1, 400)]
    parts, left = C.story_windows(many)
    assert len(parts) == C.MAX_STORY_WINDOWS and left and left[-1] == "E399"


def test_a_fingerprint_changes_when_an_event_it_rests_on_changes():
    item = K.Item("cause", 2, "k1", {"link": {"source": "E1", "target": "E2"}})
    case = SimpleNamespace(events={"E1": {"obs_ids": ["O1"], "content": "a"}, "E2": {"obs_ids": ["O2"], "content": "b"}})
    before = C.fingerprint(item, case)
    case.events["E2"]["content"] = "something else"
    assert C.fingerprint(item, case) != before
    assert C.fingerprint(item) == C.fingerprint(item)


# ── Showrunner ───────────────────────────────────────────────────────────────

def _f(kind, strength, fix):
    return {"kind": kind, "strength": strength, "fix": fix}


def test_only_errors_or_concrete_doubts_are_sent_back():
    disputes = {"disputes": [{"about": "cause"}]}
    assert S.rerun_worthy(_f("error", "weak", {}))
    assert S.rerun_worthy(_f("uncertainty", "moderate", disputes))
    assert not S.rerun_worthy(_f("uncertainty", "weak", disputes))
    assert not S.rerun_worthy(_f("uncertainty", "strong", {"open_question": "x"}))
    assert S.rerun_worthy(_f("coverage", "strong", {"pairs": [["M1", "M2"]]}))
    assert S.rerun_worthy({"strength": "weak", "fix": {}})        # no kind: a code check's finding, as before


# ── general: no case words in the new prompts ────────────────────────────────

CASE_WORDS = re.compile(r"(?i)\b(?:atm|cash|card|skimm\w*|pin|bank|ravi|asha|930|415|107)\b")


def test_phase3_prompts_hold_no_case_words():
    prompts = [T.SAME_PROMPT, T.PLACE_PROMPT, T.CAUSE_PROMPT, T.ORDER_PROMPT, T.CLAIM_PROMPT, R.ROLE_PROMPT,
               C._RULES, C.CLAIM_PROMPT, C.STORY_PROMPT]
    for p in prompts:
        assert not CASE_WORDS.search(p), CASE_WORDS.search(p).group(0)


# ── review fixes: run through the real Timeline with the scripted model ──────

import test_timeline_llm as TL  # noqa: E402


def _claim(res, cid):
    return next(c for c in res["claims_tested"] if c["claim_id"] == cid)


def test_events_the_critique_said_were_missed_are_shown_first():
    dispute = {"about": "claim", "claim_id": "C2", "obs": ["O6"], "objection": "O6: the door log bears on it"}
    llm = TL.Script()
    res = TL._run(llm, disputes=[dispute])
    assert TL._event_with(res, "O6")["event_id"] in _claim(res, "C2")["events"]


def test_a_second_wider_search_finds_events_by_the_claims_question():
    claims = [{"claim_id": "C3", "claim": "A knife was used.", "question": "Was the door opened?", "fir_obs_ids": []}]
    res = TL._run(TL.Script(claim={"C3": ("supported", ["O6"])}), claims=claims)
    c3 = _claim(res, "C3")
    assert c3["status"] == "supported" and TL._event_with(res, "O6")["event_id"] in c3["events"]
    assert res["claim_retrieval"]["searched"][0]["claim_id"] == "C3"


def test_a_failed_second_search_leaves_the_claim_not_tested():
    claims = [{"claim_id": "C3", "claim": "A knife was used.", "question": "Was the door opened?", "fir_obs_ids": []}]
    res = TL._run(TL.Script(claim={"C3": ("bogus", [])}), claims=claims)
    c3 = _claim(res, "C3")
    assert c3["status"] == "not_tested" and not c3["events"]


def test_placements_are_in_the_output():
    res = TL._run(TL.Script(place={"O5": "O1"}))
    assert any(p["account"] == "O5" and p["answer"] == "event" for p in res["placements"])


def test_the_critique_reviews_not_tested_and_unresolved_claims_too():
    import test_critique as TC
    er, tl, roles = TC.results()
    tl["claims_tested"] = [{"claim_id": "C1", "claim": "x", "status": "not_tested", "events": []},
                           {"claim_id": "C2", "claim": "y", "status": "unresolved", "events": []}]
    items = [i for i in K.select_items(K.Case(TC.OBS, er, tl, roles, TC.CLAIMS)) if i.about == "claim"]
    assert {i.data["claim"]["claim_id"] for i in items} == {"C1", "C2"} and all(i.tier == 2 for i in items)
