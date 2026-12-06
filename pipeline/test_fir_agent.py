"""
The FIR agent with a scripted LLM: what the code does with good, wrong and
missing answers. Synthetic FIRs - no real case, no network.

    python -m pytest pipeline/test_fir_agent.py
    python pipeline/test_fir_agent.py        # without pytest
"""
import logging
import sys
from datetime import datetime
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents" / "text agent"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import fir_agent as F  # noqa: E402

LETTER = """To,
The Station House Officer, Lakeview Police Station.

Date: 06/05/2025

Respected Sir,

I, Nisha Rao, residing at 12 Lake Road, wish to report a theft at my shop.

On 03/05/2025 at about 8 pm I locked the shop and went home. I came back on 05/05/2025 at 9 am and found the
shutter broken. My phone is 98450 62137. The camera box is missing. The guard, Mohan Lal, told me he saw two
men near the shutter late on Sunday night. He said one man was wearing a blue cap. I suspect Vikram Shah.

I request you to take action.
Yours faithfully,
Nisha Rao
"""


def _person(**kw):
    return {"name": None, "appearance": None, "identity": None, "phone": None, "address": None,
            "is_informant": False, "evidence": "", "confidence": 0.9, **kw}


def _st(n, quote, content, actors=(), **kw):
    return {"n": n, "quote": quote, "content": content, "actors": list(actors), "seen_by": [], "others": [],
            "how_known": "saw", "told_by": None, "part": "unknown", "time_text": None, "event_time": None,
            "time_from": None, "time_to": None, "location": None, "event_type": "OTHER", "alleged_role": None,
            "incident": None, "tags": [], "confidence": 0.9, **kw}


RECORD = {
    "fir_number": None, "police_station": {"value": "Lakeview Police Station", "evidence": "", "confidence": 0.9},
    "date_of_report": {"value": "2025-06-05", "evidence": "Date: 06/05/2025", "confidence": 0.9},   # swapped
    "informant": {"name": "Nisha Rao", "phone": "98450 62137", "relation_to_incident": "victim",
                  "evidence": "I, Nisha Rao", "confidence": 0.9},
    "incident_time": None, "offence": {"value": "theft", "evidence": "report a theft at my shop", "confidence": 0.9},
    "accused": [_person(name="Vikram Shah", evidence="I suspect Vikram Shah"),
                _person(appearance="one man was wearing a blue cap", evidence="He said one man was wearing a blue cap"),
                _person(appearance="one man was wearing a blue cap", evidence="He said one man was wearing a blue cap"),
                _person(name="Invented Person", appearance="tall", evidence="a tall man ran")],
    "victims": [_person(name="Nisha Rao", is_informant=True, evidence="I, Nisha Rao")],
    "witnesses": [_person(name="Mohan Lal", identity="guard", appearance="guard", evidence="The guard, Mohan Lal")],
    "others": [], "property": [{"item": "camera box", "evidence": "", "confidence": 0.9}], "weapons": [], "vehicles": [],
}
WHEN = {"present": False, "start": None, "end": None, "last_normal": "2025-05-03T20:00:00",
        "found_out": "2025-05-05T09:00:00", "in_between": None, "sentences": []}


class ScriptedLLM:
    """Answers each prompt as scripted; story answers are per sentence."""
    available, model = True, "scripted"

    def __init__(self, record=RECORD, when=WHEN, story=None, review=None, who_lost=None):
        self.record, self.when, self.story, self.review, self.asked = record, when, story or {}, review or {}, []
        self.who_lost = who_lost

    def ask(self, system, user, max_tokens=0):
        if system == F._RECORD_PROMPT:
            return self.record
        if system == F._WHO_LOST_PROMPT:
            return self.who_lost
        if system == F._WHEN_PROMPT:
            # every sentence of the letter as evidence
            return {**self.when, "sentences": [i for i, _ in enumerate(F.split_sentences(LETTER), 1)]} if self.when else None
        if system == F._REVIEW_PROMPT:
            lines = F.re.findall(r'^(S\d+) "(.*?)" from', user, F.re.M)
            return {"new_people": [], "answers": [{"id": k, **a} for k, text in lines for w, a in self.review.items() if w in text]}
        now = user.split("SENTENCES TO ANSWER FOR NOW")[1]
        batch = [int(x) for x in F.re.findall(r"^\[(\d+)\]", now, F.re.M)]
        self.asked.append(batch)
        text = dict(zip(batch, F.re.findall(r"^\[\d+\] (.*)$", now, F.re.M)))
        out = []
        for n in batch:
            for key, make in self.story.items():
                if key in text[n]:
                    out += make(n)
        return {"new_people": [], "statements": out, "nothing_in": []}


STORY = {
    "I locked the shop": lambda n: [
        _st(n, "I locked the shop", "The informant locked the shop.", ["P1"], part="before",
            time_text="On 03/05/2025 at about 8 pm", event_time="2025-05-03T20:00:00"),
        _st(n, "went home", "The informant went home.", ["P1"], part="after", event_type="LEAVE")],
    "found the": lambda n: [
        _st(n, "found the shutter broken", "The informant found the shutter broken.", [], seen_by=["P1"], part="after",
            time_text="on 05/05/2025 at 9 am", event_time="2025-05-05T09:00:00", tags=["result"])],
    "camera box": lambda n: [_st(n, "The camera box is missing", "The camera box was missing.", [], seen_by=["P1"],
                                 tags=["result"], event_type="TAKE",
                                 time_text="at 9 am", event_time="2025-05-05T09:00:00")],   # not in this sentence
    "Mohan Lal, told me": lambda n: [
        _st(n, "Mohan Lal, told me", "Mohan Lal told the informant.", ["P5"], how_known="was_told", told_by="P5",
            event_type="COMMUNICATE"),
        _st(n, "he saw two men near the shutter late on Sunday night", "Two men were near the shutter.", ["P3", "P4"],
            seen_by=["P5"], how_known="was_told", told_by="P5", part="during", event_type="SEE",
            time_text="late on Sunday night", time_from="2025-05-01T22:00:00", time_to="2025-05-01T23:59:59")],
    "blue cap": lambda n: [_st(n, "one man was wearing a blue cap", "One man wore a blue cap.", ["P3"], seen_by=["P5"],
                               part="during")],
    "I suspect": lambda n: [_st(n, "I suspect Vikram Shah", "The informant suspects Vikram Shah.", ["P1"], others=["P2"],
                                how_known="inferred", confidence=0.9)],
}


def _run(**kw):
    record, case = F.process_fir("CASE_T", LETTER, "t.txt", ScriptedLLM(**{"story": STORY, **kw}))
    return record, case["fir"], case["observations"]


def _find(obs, words):
    return next(o for o in obs if words in o["content"])


# ── the record ───────────────────────────────────────────────────────────────

def test_swapped_day_and_month_are_put_right_from_the_quote():
    _, fir, _ = _run()
    assert fir["date_of_report"] == "2025-05-06T00:00:00" and fir["report_has_time"] is False


def test_invented_person_is_dropped_and_missing_evidence_is_found():
    record, fir, _ = _run()
    assert "Invented Person" not in fir["accused"]
    assert record["anchors"]["police_station"]["verified"] and fir["property"] == ["camera box"]


def test_one_mans_cap_is_not_given_to_both():
    record, _, _ = _run()
    assert [p["appearance"] for p in record["people"] if not p["name"]] == ["a blue cap", None]
    assert F._appearance("rider wore a red helmet", "the rider wore a red helmet") == "a red helmet"
    assert F._appearance("thin build, wearing a grey jacket", "thin build, wearing a grey jacket") == "thin build, a grey jacket"


def test_a_job_is_not_an_appearance():
    record, _, _ = _run()
    mohan = next(p for p in record["people"] if p["name"] == "Mohan Lal")
    assert mohan["appearance"] is None and mohan["identity"] == "guard"


def test_men_only_seen_are_not_accused_but_a_named_accused_stays():
    _, fir, _ = _run()
    assert fir["accused"] == ["Vikram Shah"] and len(fir["others"]) == 2 and fir["roles"]["suspect"] == 1


def test_window_runs_from_last_normal_to_discovery():
    _, fir, _ = _run()
    assert (fir["incident_datetime"], fir["incident_datetime_end"]) == ("2025-05-03T20:00:00", "2025-05-05T09:00:00")


def test_a_time_not_matching_the_fir_is_flagged():
    it = F._incident_time({"offence_start": "2025-05-03T21:00:00", "offence_end": "2025-05-03T21:00:00",
                           "evidence": "On 03/05/2025 at about 8 pm"}, LETTER, [])
    assert it["verified"] is False


# ── times ────────────────────────────────────────────────────────────────────

def test_stated_time_is_kept_exactly():
    o = _find(_run()[2], "locked the shop")
    assert o["timestamp"] == "2025-05-03T20:00:00" and o["time_basis"] == "explicit" and o["time_approximate"]


def test_a_time_from_another_sentence_is_not_kept():
    o = _find(_run()[2], "camera box")
    assert o["timestamp"] == "" and o["time_basis"] == "unknown"


def test_weekday_is_moved_to_the_only_one_in_the_window():
    o = _find(_run()[2], "Two men")
    assert o["timestamp"] == "" and o["claim_window"] == ["2025-05-04T22:00:00", "2025-05-04T23:59:59"]
    assert datetime.fromisoformat(o["claim_window"][0]).weekday() == 6


def test_weekday_with_no_window_is_not_guessed():
    s = {"time_text": "late on Sunday night", "event_time": None, "time_from": datetime(2025, 5, 1, 22),
         "time_to": datetime(2025, 5, 1, 23)}
    assert F._fix_weekday(s, (None, None))["time_from"] is None


def test_untimed_statement_during_the_incident_gets_the_window_only():
    o = _find(_run()[2], "blue cap")
    assert o["timestamp"] == "" and o["claim_window"] == ["2025-05-03T20:00:00", "2025-05-05T09:00:00"]


def test_a_dated_letter_gives_a_day_not_midnight():
    o = _find(_run()[2], "reported the incident")
    assert o["timestamp"] == "" and o["claim_window"] == ["2025-05-06T00:00:00", "2025-05-06T23:59:59"]


def test_a_time_after_the_report_is_not_kept():
    s = {"time_text": "at about 8 pm", "event_time": datetime(2025, 5, 9, 20), "time_from": None, "time_to": None}
    assert F._stated_time(s, datetime(2025, 5, 7)) == (None, "unknown", None)


def test_clock_reading():
    assert F._clocks_in("14/03/2025 20:45 at the shop") == [(20, 45, True)]
    assert F._clocks_in("8.45 p.m.") == [(20, 45, True)] and F._clocks_in("2045 hrs") == [(20, 45, True)]
    assert not F.has_clock("on 20/04/2025") and F.has_clock("at about 2 am") and not F.has_clock("about two men")


# ── people and statements ────────────────────────────────────────────────────

def test_co_actors_are_kept_and_scoped_to_this_fir():
    o = _find(_run()[2], "Two men")
    assert o["entity"] == "unknown_person_3@CASE_T_FIR" and o["co_entities"] == ["unknown_person_4@CASE_T_FIR"]


def test_hearsay_is_marked_and_capped():
    o = _find(_run()[2], "Two men")
    assert o["how_known"] == "was_told" and o["told_by"] == "Mohan Lal" and o["confidence"] <= 0.7


def test_what_someone_else_saw_is_not_the_informants_own_knowledge():
    o = _find(_run()[2], "blue cap")          # the LLM said "saw"; only the guard did
    assert o["how_known"] == "was_told" and o["told_by"] == "Mohan Lal"


def test_people_watched_are_not_the_ones_seeing():
    o = _find(_run()[2], "Two men")
    assert o["event_type"] == "OTHER" and "action" not in o


def test_the_telling_itself_is_not_a_second_statement():
    assert not [o for o in _run()[2] if o["content"] == "Mohan Lal told the informant."]


def test_review_moves_the_one_who_saw_out_of_the_actors():
    story = {**STORY, "Mohan Lal, told me": lambda n: [
        _st(n, "he saw two men near the shutter", "The guard saw two men near the shutter.", ["P5"], part="during")]}
    obs = _run(story=story)[2]
    assert _find(obs, "guard saw")["how_known"] == "was_told"      # "told me" in the sentence, whatever the LLM said
    obs = _run(story=story, review={"guard saw": {"actors": ["P3", "P4"], "seen_by": ["P5"], "how_known": "saw",
                                                  "told_by": None, "part": "during"}})[2]
    o = _find(obs, "guard saw")
    assert o["entity"].startswith("unknown_person_3") and len(o["co_entities"]) == 1
    assert o["how_known"] == "was_told" and o["told_by"] == "Mohan Lal" and o["confidence"] <= 0.7


def test_review_cannot_erase_or_swap_an_actor():
    for actors in ([], ["P3"]):
        o = _find(_run(review={"suspects": {"actors": actors, "seen_by": [], "how_known": "saw", "part": "during"}})[2], "suspects")
        assert o["entity"] == "Nisha Rao" and o["how_known"] == "inferred"


def test_review_can_add_the_second_man():
    story = {**STORY, "Mohan Lal, told me": lambda n: [
        _st(n, "he saw two men near the shutter", "Two men were near the shutter.", ["P3"], seen_by=["P5"], how_known="was_told",
            told_by="P5", part="during")]}
    o = _find(_run(story=story, review={"Two men": {"actors": ["P3", "P4"], "seen_by": ["P5"], "how_known": "was_told",
                                                    "told_by": "P5", "part": "during"}})[2], "Two men")
    assert o["co_entities"] == ["unknown_person_4@CASE_T_FIR"]


def test_form_date_line_is_found_for_the_report():
    line = "   FIR No.: 1/2025      Date and Time of FIR: 09/08/2025 01:15"
    assert F._line_with_date(datetime(2025, 8, 9), "(a) Day: Friday Date: 09/08/2025\n" + line) == "Date and Time of FIR: 09/08/2025 01:15"


def test_review_with_unknown_ids_changes_nothing():
    a = _find(_run()[2], "Two men")
    b = _find(_run(review={"Two men": {"actors": ["P99"], "seen_by": []}})[2], "Two men")
    assert a == b


def test_enter_and_exit_are_of_the_place_of_the_offence():
    assert "action" not in _find(_run()[2], "went home")


def test_weekday_without_a_date_is_that_night():
    s = {"time_text": "late on Sunday night", "event_time": None, "time_from": None, "time_to": None}
    got = F._fix_weekday(s, (datetime(2025, 5, 3, 20), datetime(2025, 5, 5, 9)))
    assert (got["time_from"], got["time_to"]) == (datetime(2025, 5, 4, 18), datetime(2025, 5, 5, 5, 59, 59))


def test_a_delay_the_fir_does_not_state_is_not_kept():
    record = F.build_fir_record("C", LETTER, {**RECORD, "delay_in_reporting": {"value": "3 days", "evidence": ""}}, "x", "t")
    assert record["claims"]["delay_in_reporting"] is None


def test_my_wife_and_wife_are_one_person():
    people = [{"id": "P1", "name": "Nisha Rao", "informant": True, "identity": "informant"},
              {"id": "P2", "name": None, "informant": False, "identity": "my husband"}]
    assert F._add_new_people([{"id": "N1", "name": None, "identity": "husband"}], people, "my husband")["N1"] == "P2"


def _one(sentence, quote, content, actors, names=("Deepak Naik",)):
    s = F._clean_statement(_st(1, quote, content, actors), sentence, sentence, {}, {"P1", "P2", "P3"})
    people = [{"id": "P1", "name": "Rohan Pinto", "informant": True}] + \
             [{"id": f"P{i}", "name": n, "informant": False} for i, n in enumerate(names, 2)]
    return s, F.faithful(s["content"], s["quote"], people)


def test_the_victim_is_not_the_one_who_hit():
    text = "Deepak Naik hit me on the head with a rod"
    s, ok = _one(text, text, "The informant was struck on the head by the informant.", ["P1", "P2"])
    assert s["actors"] == ["P2"] and "P1" in s["others"] and not ok
    s, _ = _one("Somebody hit me on the head", "Somebody hit me on the head", "Somebody hit the informant.", ["P1"])
    assert s["actors"] == [] and "P1" in s["others"]


def test_the_informants_own_acts_keep_the_informant():
    s, ok = _one("my wife and I locked the flat", "my wife and I locked the flat", "The informant and his wife locked it.", ["P1", "P3"])
    assert s["actors"] == ["P1", "P3"] and ok
    s, _ = _one("I did not hit anyone", "I did not hit anyone", "The informant did not hit anyone.", ["P1"])
    assert s["actors"] == ["P1"] and "denial" in s["tags"] and s["event_type"] is None


def test_a_rewrite_that_drops_a_name_is_not_used():
    assert not _one("Deepak Naik asked me for money", "Deepak Naik asked me for money", "The informant was asked for money.", ["P2"])[1]


def test_a_look_given_later_reaches_the_person():
    people = [{"id": "P1", "name": "R", "informant": True, "appearance": None},
              {"id": "P3", "name": None, "informant": False, "appearance": None, "identity": None}]
    F._add_new_people([{"id": "P3", "appearance": "white shirt"}], people, "another man wearing a white shirt")
    assert people[1]["appearance"] == "white shirt" and len(people) == 2


def test_a_suspicion_is_the_informants_and_inferred():
    o = _find(_run()[2], "suspects")
    assert o["entity"] == "Nisha Rao" and o["how_known"] == "inferred" and o["confidence"] <= 0.5 and o["event_type"] == "OTHER"


def test_things_nobody_did_are_not_one_unknown_person():
    obs = _run()[2]
    assert _find(obs, "shutter broken")["entity"] != _find(obs, "camera box")["entity"]


def test_contact_goes_on_the_informants_observations_only():
    obs = _run()[2]
    assert all((o.get("contact_ids") == ["98450 62137"]) == (o["entity"] == "Nisha Rao") for o in obs)


def test_every_observation_is_fir_derived_with_a_statement_id():
    record, _, obs = _run()
    assert all(o["fir_derived"] and o["source"] == "fir" for o in obs)
    assert len({o["statement_id"] for o in obs}) == len(obs) == len(record["statements"])


def test_no_role_is_given_only_what_the_fir_alleges():
    obs = _run()[2]
    assert all("role_hint" not in o and o["role"] == "unknown" for o in obs)
    o = _find(obs, "locked the shop")
    assert o["alleged_roles"] == [{"person": "Nisha Rao", "role": "victim", "by": "Nisha Rao"}]
    assert _find(obs, "Two men")["alleged_roles"] == []


def test_event_types_are_the_neutral_ones():
    o = _find(_run()[2], "camera box")
    assert o["event_type"] == "TAKE" and "action" not in o          # no old tags


def test_several_incidents_each_have_their_own_window():
    when = {"incidents": [
        {"what": "theft", "place": None, "present": False, "start": None, "end": None, "in_between": None,
         "last_normal": "2025-05-03T20:00:00", "found_out": "2025-05-05T09:00:00", "sentences": [1]},
        {"what": "shutter", "place": "my shop", "present": False, "start": "2025-05-05T00:00:00", "end": "2025-05-05T09:00:00",
         "last_normal": None, "found_out": None, "in_between": None, "sentences": [1]}]}

    class Two(ScriptedLLM):
        def ask(self, system, user, max_tokens=0):
            return when if system == F._WHEN_PROMPT else super().ask(system, user, max_tokens)
    story = {**STORY, "blue cap": lambda n: [_st(n, "one man was wearing a blue cap", "One man wore a blue cap.", ["P3"],
                                                part="during", incident="I2")]}
    record, case = F.process_fir("CASE_T", LETTER, "t.txt", Two(story=story))
    fir = case["fir"]
    assert [i["id"] for i in fir["incidents"]] == ["I1", "I2"]
    assert (fir["incident_datetime"], fir["incident_datetime_end"]) == ("2025-05-03T20:00:00", "2025-05-05T09:00:00")
    o = _find(case["observations"], "blue cap")
    assert o["incident_id"] == "I2" and o["claim_window"][0] == "2025-05-05T00:00:00" and o["event_location"] == "my shop"


def test_accounts_and_documents_not_only_people_and_weapons():
    text = LETTER + "\nThe client list was sent from rk_ops@lake.com to a rival."
    raw = {**RECORD, "property": [], "accused": [{**_person(name="rk_ops@lake.com", evidence="was sent from rk_ops@lake.com"), "kind": "account"}],
           "items": [{"item": "client list", "kind": "document", "part": "taken", "evidence": "The client list was sent"}]}
    record = F.build_fir_record("C", text, raw, "x", "t")
    assert record["claims"]["items"][0]["kind"] == "document" and record["claims"]["property"][0]["item"] == "client list"
    account = next(p for p in record["people"] if p["kind"] == "account")
    assert account["name"] == "rk_ops@lake.com" and account["appearance"] is None


def test_boilerplate_is_not_asked_about():
    llm = ScriptedLLM(story=STORY)
    F.process_fir("CASE_T", LETTER, "t.txt", llm)
    asked = {n for b in llm.asked for n in b}
    sentences = F.split_sentences(F.narrative_of(LETTER))
    assert not any("request you" in sentences[n - 1] or "wish to report" in sentences[n - 1] for n in asked)


def test_an_unanswered_sentence_is_kept_as_written_not_lost():
    story = {k: v for k, v in STORY.items() if k != "camera box"}
    record, fir, obs = _run(story=story)
    o = _find(obs, "The camera box is missing")
    assert o["extraction"] == "verbatim" and record["status"] == fir["extraction_status"] == "partial"
    assert record["warnings"] and "The camera box is missing." in record["sentences_verbatim"]


def test_a_miscopied_quote_falls_back_to_its_sentence():
    ids = {"P1"}
    s = F._clean_statement(_st(1, "the box has gone missing", "The camera box was missing."),
                           "The camera box is missing.", LETTER, {}, ids)
    assert s["quote"] == "The camera box is missing."


def test_a_statement_not_from_the_sentence_is_dropped():
    assert F._clean_statement(_st(1, "he fired a pistol twice", "Somebody fired a pistol twice."),
                              "The camera box is missing.", LETTER, {}, {"P1"}) is None


def test_without_an_llm_it_still_produces_a_case_and_says_so():
    class NoLLM:
        available, model = False, "none"

        def ask(self, *a, **k):
            return None
    record, case = F.process_fir("CASE_T", LETTER, "t.txt", NoLLM())
    assert record["status"] == "fallback" and record["warnings"] and case["observations"]
    assert case["fir"]["date_of_report"] == "2025-05-06T00:00:00"


# ── reading the form ─────────────────────────────────────────────────────────

def test_only_the_account_is_read_as_the_account():
    account = "I, Asha, saw a man take the bag. " * 8
    form = f"1. District: X\n7. Details of accused: one man\n12. First Information contents:\n\n{account}\n\n" \
           "Signature of complainant: (signed)\n\n13. Action taken: registered the case."
    got = F.narrative_of(form)
    assert got.startswith("I, Asha") and "District" not in got and "registered" not in got


def test_sentences_do_not_break_at_titles_and_amounts():
    assert F.split_sentences("I met Sri. Rao at No. 4. He paid Rs. 500.") == ["I met Sri. Rao at No. 4.", "He paid Rs. 500."]


def test_contacts_are_not_dates_or_masked_numbers():
    assert F.contacts_in("on 2024-01-15 10:30, call 98450 XXXXX") == []
    assert F.contacts_in("call +91 98450 62137 or a.b@mail.com") == ["+91 98450 62137", "a.b@mail.com"]


def test_names_must_be_names_in_the_fir():
    assert F._grounded_name("my wife", LETTER) is None and F._grounded_name("Rohit Jain", LETTER) is None
    assert F._grounded_name("Smt. Nisha Rao", LETTER) == "Nisha Rao"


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



def test_a_police_station_with_a_comma_is_read_without_a_model():
    out = F._regex_fallback("1. District: Bengaluru City          P.S.: Cyber Crime Police Station, Bengaluru\n")
    assert out["police_station"]["value"] == "Cyber Crime Police Station, Bengaluru" and out["district"]["value"] == "Bengaluru City"


# ── who did it: only who the sentence means ───────────────────────────────────
def test_a_description_is_not_a_named_person_unless_the_sentence_says_so():
    ravi = {"id": "P2", "name": "Ravi Kumar", "informant": False, "identity": "technician"}
    me = {"id": "P1", "name": "Asha", "informant": True}
    assert not F.in_sentence(ravi, "The guard says the technician came and opened the chest.")
    assert F.in_sentence(ravi, "I suspect he came for the visit.")              # "he": from the account around it
    assert F.in_sentence(ravi, "Ravi Kumar opened the chest.")
    assert not F.in_sentence(me, "The guard says the technician came.") and F.in_sentence(me, "I checked the lock.")
    people = [me, ravi]
    s = {"actors": ["P2"], "others": []}
    assert F.keep_actors_in_sentence(s, people, "The guard says the technician came.") == ["P2"]
    assert s["actors"] == [] and len(people) == 2      # no stated actor: ER decides who, from the evidence


def test_the_review_cannot_make_a_named_person_the_actor_of_a_sentence_that_does_not_mean_them():
    story = {**STORY, "blue cap": lambda n: [_st(n, "one man was wearing a blue cap", "One man wore a blue cap.", ["P5"],
                                                 seen_by=[], part="during")]}
    # the review says: not the guard (P5) - it was Vikram Shah (P2), who the sentence never names
    record, case = F.process_fir("CASE_T", LETTER, "t.txt", ScriptedLLM(story=story, review={"blue cap": {
        "actors": ["P2"], "seen_by": ["P5"], "how_known": "was_told", "told_by": "P5", "part": "during"}}))
    o = _find(case["observations"], "blue cap")
    assert o["entity"] != "Vikram Shah"


# ── times ─────────────────────────────────────────────────────────────────────
def test_about_a_time_is_a_window_and_a_belief_is_inferred():
    text = "I believe the cash was taken at about 9:30 AM on 20/11/2026."
    it = F._incident_time({"offence_start": "2026-11-20T09:30:00", "offence_end": "2026-11-20T09:30:00",
                           "evidence": "I believe the cash was taken at about 9:30 AM on 20/11/2026.", "confidence": 0.9}, text, [])
    assert (it["start"], it["end"], it["best_estimate"]) == ("2026-11-20T09:15:00", "2026-11-20T09:45:00", "2026-11-20T09:30:00")
    assert it["approximate"] and it["how_known"] == "inferred" and it["confidence"] <= 0.5


def test_one_stated_time_is_a_timestamp_and_a_telling_takes_no_incident_time():
    summary = {"incident_datetime": "2026-11-20T09:30:00", "incident_datetime_end": "2026-11-20T09:30:00", "incidents": []}
    act = {"entity": "unknown_person_3@C", "part_of_incident": "during", "event_type": "TAKE", "timestamp": "", "time_basis": "unknown"}
    telling = {"entity": "Mohan Lal", "told_by": "Mohan Lal", "how_known": "was_told", "part_of_incident": "during",
               "event_type": "COMMUNICATE", "timestamp": "", "time_basis": "unknown"}
    F.place_fir_claims([act, telling], summary, "")
    assert act["timestamp"] == "2026-11-20T09:30:00" and "claim_window" not in act
    assert telling["timestamp"] == "" and "claim_window" not in telling


def test_a_date_with_no_clock_time_is_that_day():
    s = {"time_text": "since 17/11/2026", "event_time": None, "time_from": None, "time_to": None}
    ts, basis, window = F._stated_time(s, datetime(2026, 11, 21, 12, 40))
    assert ts is None and basis == "window" and window[0] == datetime(2026, 11, 17)


# ── people and statements ─────────────────────────────────────────────────────
def test_an_organisation_named_only_in_identity_gets_its_name_and_joins_an_entry_of_that_name():
    text = "Our branch of Deccan Cooperative Bank looks after the ATM. CashLink Services services it."
    assert F.org_name("organisation", "Deccan Cooperative Bank", text) == "Deccan Cooperative Bank"
    assert F.org_name("organisation", "CashLink Services", text, [{"name": "CashLink Services"}]) == "CashLink Services"
    assert F.org_name("person", "cash officer", text) is None


def test_reporting_for_an_organisation_is_the_complainant_not_the_victim():
    raw = {**RECORD, "informant": {**RECORD["informant"], "relation_to_incident": "complainant"}}
    record = F.build_fir_record("C", LETTER, raw, "x", "t")
    assert record["people"][0]["roles"] == ["complainant"]


def test_a_whole_sentence_copy_next_to_its_parts_is_dropped_and_first_person_is_rewritten():
    sentence = "I suspect he came and took the cash."
    st = [{"sentence": 1, "quote": sentence, "content": sentence, "content_is_quote": True},
          {"sentence": 1, "quote": "took the cash", "content": "He took the cash."},
          {"sentence": 2, "quote": "I do not accept this.", "content": "I do not accept this.", "content_is_quote": True}]
    F.drop_whole_sentence_copies(st, [sentence, "I do not accept this."])
    assert [s["content"] for s in st] == ["He took the cash.", "The informant does not accept this."]


def test_a_loss_that_was_an_organisations_makes_it_the_victim_and_the_informant_its_complainant():
    text = LETTER.replace("a theft at my shop", "a theft at Lakeview Traders, where I am the manager")
    raw = {**RECORD, "offence": {"value": "theft", "evidence": "a theft at Lakeview Traders", "confidence": 0.9}}
    llm = ScriptedLLM(record=raw, who_lost={"owner": "organisation", "organisation": "Lakeview Traders",
                                            "evidence": "a theft at Lakeview Traders, where I am the manager"})
    record = F.extract_record("C", text, "t.txt", llm)
    assert [(v["name"], v["kind"]) for v in record["claims"]["victims"]] == [("Lakeview Traders", "organisation")]
    assert record["anchors"]["informant"]["relation_to_incident"] == "complainant"
    assert record["people"][0]["roles"] == ["complainant"]
    # an organisation the FIR does not name is not taken
    invented = ScriptedLLM(record=raw, who_lost={"owner": "organisation", "organisation": "Acme Corp", "evidence": "where I am the manager"})
    assert F.extract_record("C", text, "t.txt", invented)["anchors"]["informant"]["relation_to_incident"] == "victim"


def test_er_is_told_which_statements_name_no_doer_and_what_a_doer_is():
    story = {**STORY, "Mohan Lal, told me": lambda n: [
        _st(n, "Mohan Lal, told me", "Mohan Lal saw two men near the shutter.", ["P5"], event_type="SEE")]}
    _, _, obs = _run(story=story)
    found = _find(obs, "shutter broken")
    assert found["actor_stated"] is False                                    # a label, not a person for ER
    saw = _find(obs, "Mohan Lal saw")
    assert saw["actor_stated"] is True and saw["described_as"] == "guard"    # what the account says he is
    locked = _find(obs, "locked the shop")
    assert "described_as" not in locked                                      # "informant" is a part in the FIR


def test_a_fact_with_nobody_doing_it_gets_no_invented_actor():
    people = [{"id": "P1", "name": "Asha", "informant": True}]
    s = {"actors": ["P1"], "others": [], "quote": "Rs. 2,40,000 is missing.", "role": "witness"}
    F.keep_actors_in_sentence(s, people, "Rs. 2,40,000 is missing.")
    assert s["actors"] == [] and len(people) == 1 and s["role"] == "unknown"
