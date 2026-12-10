"""
The case manifest and the text, audio and video extractors, with scripted
answers: what the code does with them. No LLM, no GPU, no ffmpeg.

    python -m pytest pipeline/test_extractors.py
    python pipeline/test_extractors.py        # without pytest
"""
import json
import logging
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

_root = Path(__file__).parent.parent
_fa = _root / "agents" / "field_agents"
for _p in [str(_root / "agents"), str(_fa), str(_fa / "text agent"), str(_fa / "video_agent"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import audio_agent as A  # noqa: E402
import evidence_manifest as M  # noqa: E402
import obs_format as O  # noqa: E402
import text_agent as T  # noqa: E402
from event_types import event_type_of, load_schema  # noqa: E402

SCHEMA = {"kind": "case_schema", "event_types": [{"name": "COPY", "definition": "copies"}, {"name": "PULL_AWAY", "kind_of": "TAKE",
          "definition": "pulls off"}, {"name": "OTHER", "definition": "other"}]}


# ── manifest ─────────────────────────────────────────────────────────────────

def _folder(**entry):
    d = Path(tempfile.mkdtemp())
    (d / "cam1.mp4").write_bytes(b"x")
    e = {"evidence_id": "E1", "modality": "video", "path": "cam1.mp4", **entry}
    (d / "case_manifest.json").write_text(json.dumps({"case_id": "C1", "timezone": "+05:30", "evidence": [e]}))
    return d / "case_manifest.json"


def _error(**entry):
    try:
        M.load_case_manifest(_folder(**entry))
    except M.ManifestError as exc:
        return str(exc)
    return ""


def test_a_fast_clock_is_corrected():
    e = M.load_case_manifest(_folder(start_time="2026-11-20T09:05:00+05:30", clock_offset_sec=180, clock_status="verified"))["evidence"][0]
    assert e["starts"] == datetime(2026, 11, 20, 9, 2)
    assert M.clock_note(e) == "device clock ran 180 s fast, corrected (verified)"


def test_an_unchecked_clock_is_left_alone_and_said_so():
    e = M.load_case_manifest(_folder(start_time="2026-11-20T03:35:00Z", clock_status="unverified"))["evidence"][0]
    assert e["starts"] == datetime(2026, 11, 20, 9, 5) and "could be wrong" in M.clock_note(e)


def test_conclusions_and_changed_files_are_refused():
    assert "conclusion" in _error(suspect_name="Ravi") and "conclusion" in _error(role="witness")
    assert "has changed" in _error(sha256="0" * 64)
    assert "file not found" in _error(path="nope.mp4")


def test_scan_fills_in_what_it_can_and_leaves_the_rest_null():
    m = _folder()
    (m.parent / "FIR_1.txt").write_text("x")
    (m.parent / "chat.json").write_text("[]")
    data = M.scan(m.parent, "C1")
    assert sorted(e["modality"] for e in data["evidence"]) == ["fir", "text", "video"]
    assert all(e["capture_location"] is None and e["sha256"] for e in data["evidence"])
    assert M.check_manifest(data, m.parent)[0] == []


def test_only_a_schema_is_taken_as_a_schema():
    d = Path(tempfile.mkdtemp()) / "claims.json"
    d.write_text(json.dumps({"kind": "claims_to_test", "claims": []}))
    assert load_schema(d) is None


def test_event_types_and_no_old_tags():
    assert event_type_of({"event_type": "copy"}, SCHEMA) == "COPY" and event_type_of({"event_type": "STEAL"}, SCHEMA) == "OTHER"
    import event_types
    assert not hasattr(event_types, "legacy_action")


def test_attributes_default_to_cannot_tell():
    a = O.clean_attributes({"headwear": "none", "upper_clothing": "red shirt"})
    assert a["headwear"] == O.NOT_PRESENT and a["footwear"] == O.CANT_TELL and O.appearance_text(a) == "red shirt"


# ── text ─────────────────────────────────────────────────────────────────────

class LLM:
    available, model = True, "scripted"

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def ask(self, system, user, max_tokens=0):
        self.prompts.append((system, user))
        return self.answers.pop(0) if self.answers else None


def _raw(**kw):
    return {"actor": "unknown_person", "with": [], "recipients": [], "others": [], "content": "c", "evidence": "", "how_known": "saw",
            "told_by": None, "event_time": None, "time_text": None, "time_basis": "unknown", "time_relation": "unknown",
            "location": None, "event_type": "OTHER", "alleged_roles": [], "tags": [], "confidence": 0.9, **kw}


def _text(doc, *obs, people=(), schema=None):
    llm = LLM({"doc_type": "other", "people": list(people), "observations": list(obs)})
    return T.extract_observations([doc], llm, schema=schema), llm


def test_written_is_not_happened():
    doc = T._doc("d1", "A man took the folder. I am outside now.", author="Asha", sent_at="2026-11-20T18:00:00", doc_type_hint="letter")
    obs, _ = _text(doc, _raw(evidence="A man took the folder", time_relation="earlier", event_type="TAKE"),
                   _raw(actor="Asha", evidence="I am outside now", time_relation="now"))
    assert obs[0]["timestamp"] == "" and obs[0]["not_after"] == obs[0]["written_at"] == "2026-11-20T18:00:00"
    assert obs[1]["timestamp"] == "2026-11-20T18:00:00"


def test_a_time_the_text_does_not_give_is_not_kept_and_a_day_is_a_window():
    doc = T._doc("d1", "He came on 20/11/2026 and left.", author="Asha", doc_type_hint="letter")
    obs, _ = _text(doc, _raw(evidence="He came on 20/11/2026", event_time="2026-11-20T09:00:00", time_text="at 9 am"))
    assert obs[0]["timestamp"] == "" and "claim_window" not in obs[0]
    obs, _ = _text(doc, _raw(evidence="He came on 20/11/2026", event_time="2026-11-20T00:00:00", time_text="on 20/11/2026", time_basis="explicit"))
    assert obs[0]["claim_window"] == ["2026-11-20T00:00:00", "2026-11-20T23:59:59"] and obs[0]["time_basis"] == "window"


def test_log_entries_nobody_is_named_in_are_not_one_person():
    doc = T._doc("log1", "09:00:00 DOOR OPEN\n09:05:00 DOOR OPEN", doc_type_hint="access_log", source="access_log")
    obs, llm = _text(doc, _raw(evidence="09:00:00 DOOR OPEN"), _raw(evidence="09:05:00 DOOR OPEN"))
    assert obs[0]["entity"] != obs[1]["entity"]
    assert "THIS DOCUMENT is a log" in llm.prompts[0][0] and "conversation" not in llm.prompts[0][0]


def test_an_account_acts_as_an_account():
    doc = T._doc("log1", "09:00:00 rk_ops downloaded plans.zip", doc_type_hint="access_log", source="access_log")
    obs, _ = _text(doc, _raw(actor="rk_ops", evidence="rk_ops downloaded plans.zip", event_type="COPY", event_time="2026-11-20T09:00:00",
                             time_text="09:00:00", time_basis="explicit"), people=[{"name": "rk_ops", "kind": "account"}], schema=SCHEMA)
    assert obs[0]["entity_type"] == "account" and obs[0]["event_type"] == "COPY" and obs[0]["timestamp"] == "2026-11-20T09:00:00"


def test_recipients_hearsay_and_no_roles():
    doc = T._doc("mail", "I sent the plans. Ravi told me Dev copied them.", author="asha", doc_type_hint="email", source="email",
                 recipients=["vik"], subject="plans")
    obs, _ = _text(doc, _raw(actor="asha", evidence="I sent the plans", event_type="SEND", time_relation="now"),
                   _raw(actor="Dev", evidence="Dev copied them", event_type="COPY", how_known="was_told", told_by="Ravi"))
    assert obs[0]["recipients"] == ["vik"] and obs[1]["told_by"] == "Ravi" and obs[1]["confidence"] <= 0.7
    assert all("role_hint" not in o and o["role"] == "unknown" for o in obs)


def test_an_accusation_is_kept_as_somebodys():
    doc = T._doc("s1", "Ravi is the thief.", author="Asha", doc_type_hint="witness_statement")
    obs, _ = _text(doc, _raw(actor="Asha", evidence="Ravi is the thief", alleged_roles=[{"person": "Ravi", "role": "suspect", "by": "Asha"},
                                                                                        {"person": "Dev", "role": "suspect", "by": ""}]))
    assert obs[0]["alleged_roles"] == [{"person": "Ravi", "role": "suspect", "by": "Asha"}]


def test_one_failed_part_does_not_lose_the_others():
    text = "\n\n".join(["First part. " + "x " * 2600, "Second part says the box was gone. " + "y " * 100])
    doc = T._doc("d1", text, doc_type_hint="letter")
    llm = LLM({"people": [], "observations": [_raw(evidence="First part.")]}, None)
    obs = T.extract_observations([doc], llm)
    assert {o["extraction"] for o in obs} == {"llm", "fallback"}


def test_a_chat_message_has_its_sender_and_time_as_written():
    recs = [{"text": "I'm at the gate", "author": "Vik", "sent_at": datetime(2026, 11, 20, 9), "doc_type": "chat", "source": "chat", "location": None},
            {"text": "he took it yesterday", "author": "Asha", "sent_at": datetime(2026, 11, 20, 9, 5), "doc_type": "chat", "source": "chat", "location": None}]
    doc = T._conversation_doc("chat1", recs)
    obs, _ = _text(doc, _raw(actor="Vik", evidence="I'm at the gate", event_type="ARRIVE", time_relation="now"),
                   _raw(actor="unknown_man_1", evidence="he took it yesterday", event_type="TAKE", time_relation="earlier"))
    assert obs[0]["timestamp"] == "2026-11-20T09:00:00" and obs[0]["reported_by"] == "Vik"
    assert obs[1]["timestamp"] == "" and obs[1]["reported_by"] == "Asha" and obs[1]["not_after"] == "2026-11-20T09:05:00"


def test_manifest_facts_reach_the_observation_but_not_as_the_place_it_happened():
    entry = {"evidence_id": "E4", "device_id": "PHONE_2", "capture_location": "evidence room", "clock_status": "unknown", "modality": "text",
             "doc_type": "letter", "source": None, "author_account": "asha", "written": datetime(2026, 11, 20, 10), "recipient_accounts": None}
    docs = T.apply_manifest([T._doc("d1", "He ran away.")], entry)
    obs, _ = _text(docs[0], _raw(evidence="He ran away", event_type="LEAVE"))
    o = obs[0]
    assert o["evidence_id"] == "E4" and o["capture_location"] == "evidence room" and o["event_location"] is None
    assert o["location"] == "unspecified" and o["written_at"] == "2026-11-20T10:00:00" and o["reported_by"] == "asha"


def test_prompts_have_no_domain_and_no_role_guess():
    for prompt in [T.build_prompt(T._doc("d", "x", doc_type_hint=k)) for k in ("email", "chat", "access_log", "letter", None)] + [A._AUDIO_EVENTS_PROMPT]:
        low = prompt.lower()
        assert "atm" not in low.split() and "withdraw" not in low and "role_hint" not in low
        assert "{kind_rules}" not in prompt and "{{" not in prompt


# ── audio ────────────────────────────────────────────────────────────────────

SEGS = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "A man took the folder last week", "avg_logprob": -0.2},
        {"speaker": "SPEAKER_00", "start": 2.0, "end": 2.5, "text": "I'm inside", "avg_logprob": -0.1}]


def _audio(*obs, base=datetime(2026, 11, 20, 9), entry=None, segs=SEGS):
    llm = LLM({"people": [], "speakers": [], "observations": list(obs)})
    return A.extract_events(segs, base, "Asha's home", "E2", "call.wav", llm, case_start=base, entry=entry)


def test_said_is_not_happened_and_the_caller_is_not_the_scene():
    obs = _audio(_raw(actor="unknown_man_1", evidence="A man took the folder last week", event_type="TAKE", time_relation="earlier"),
                 _raw(actor="SPEAKER_00", evidence="I'm inside", event_type="ENTER", time_relation="now"))
    assert obs[0]["timestamp"] == "" and obs[0]["said_at"] == obs[0]["not_after"] == "2026-11-20T09:00:00"
    assert obs[1]["timestamp"] == "2026-11-20T09:00:02" and obs[1]["entity"] == "E2_SPEAKER_00"
    assert obs[0]["event_location"] is None and obs[0]["capture_location"] == "Asha's home"
    assert all("role_hint" not in o for o in obs)


def test_short_clear_speech_is_not_unclear():
    assert A.estimate_confidence(SEGS[1]) > 0.85


def test_a_recording_with_no_start_time_still_works():
    obs = _audio(_raw(actor="SPEAKER_00", evidence="I'm inside", time_relation="now"), base=None)
    assert obs[0]["timestamp"] == "" and obs[0]["said_at"] == ""
    assert A.build_observations(SEGS, None, None, "E2", "a.wav")[0]["timestamp"] == ""


def test_long_transcripts_are_read_in_parts():
    many = [{**SEGS[0], "text": "word " * 200, "start": float(i), "end": i + 1.0} for i in range(10)]
    assert len(A._transcript_parts(many)) > 1 and sum(len(p) for p in A._transcript_parts(many)) == 10


def test_the_audio_agent_reads_the_case_manifest():
    d = Path(tempfile.mkdtemp())
    (d / "a.wav").write_bytes(b"x")
    (d / "case_manifest.json").write_text(json.dumps({"case_id": "C1", "timezone": "+05:30", "evidence": [
        {"evidence_id": "E2", "modality": "audio", "path": "a.wav", "start_time": "2026-11-20T09:00:00+05:30"}]}))
    clip = A.load_manifest(d / "case_manifest.json")[0]
    assert clip["start_time"] == datetime(2026, 11, 20, 9) and clip["source"] == "E2" and clip["entry"]["evidence_id"] == "E2"


# ── video ────────────────────────────────────────────────────────────────────

from video_agent import agent as V  # noqa: E402
from video_agent.prompt import SYSTEM, build_user_prompt  # noqa: E402
from video_agent.tools import validate  # noqa: E402

ENTRY = {"evidence_id": "E1", "path": "cam1.mp4", "source": "cctv", "device_id": "CAM_1", "capture_location": "main gate", "starts": None,
         "clock_status": "verified", "clock_offset_sec": 180, "derived_from": None, "camera_view": None}
ANSWER = {"overlay_camera_label": "CAM01", "overlay_timestamp_first": None, "clock_verified": True, "footage_issue": None, "image_quality": 0.9,
          "people": [{"id": "A", "identifiable": True, "attributes": {"headwear": "black cap"}}, {"id": "B", "identifiable": False, "attributes": {}}],
          "events": [{"actors": ["A", "B"], "others": [], "what": "A and B walk in", "event_type": "ENTER", "start": "00:05", "end": "00:07",
                      "certainty": 0.9, "visibility": 0.9, "cannot_see": None},
                     {"actors": ["A"], "others": ["B"], "what": "A pulls a bag from B's shoulder", "event_type": "TAKE", "start": "01:10",
                      "end": "01:12", "certainty": 0.8, "visibility": 0.8, "cannot_see": "the bag's contents"}]}
Q = {"usable": True, "score": 0.9}


def test_each_event_has_its_own_corrected_time():
    obs, _ = V.build_observations(ANSWER, ENTRY, Q, datetime(2026, 11, 20, 9, 5))
    assert [o["timestamp"] for o in obs] == ["2026-11-20T09:02:05", "2026-11-20T09:03:10"]
    assert obs[0]["time_source"] == "verified_clock" and obs[0]["overlay_time"] == "2026-11-20T09:05:00"


def test_people_are_this_clips_only_and_have_no_role():
    obs, _ = V.build_observations(ANSWER, ENTRY, Q, None)
    assert obs[0]["entity"] == "unknown_person_A@E1" and obs[0]["co_entities"] == ["unknown_person_B@E1"]
    assert obs[1]["content"] == "unknown_person_A@E1 pulls a bag from unknown_person_B@E1's shoulder"
    assert all(o["role"] == "unknown" and "role_hint" not in o for o in obs)
    assert obs[0]["attributes"]["headwear"] == "black cap" and obs[0]["attributes"]["footwear"] == O.CANT_TELL


def test_a_real_date_is_not_penalised_and_place_comes_from_the_manifest():
    obs, flags = V.build_observations(ANSWER, {**ENTRY, "clock_offset_sec": None, "starts": datetime(2031, 5, 1, 8)}, Q, None)
    assert obs[0]["timestamp"] == "2031-05-01T08:00:05" and not flags and obs[0]["confidence"] > 0.85
    assert obs[0]["event_location"] == "main gate" and obs[0]["location_basis"] == "camera_coverage"


def test_disagreeing_clocks_are_both_kept():
    obs, flags = V.build_observations(ANSWER, {**ENTRY, "clock_offset_sec": 0, "starts": datetime(2026, 11, 20, 10)}, Q, datetime(2026, 11, 20, 9))
    assert "clock_conflict" in flags and obs[0]["overlay_time"] != obs[0]["manifest_time"]


def test_without_any_clock_there_is_no_time():
    obs, flags = V.build_observations({**ANSWER, "clock_verified": False}, V.clip_entry("x/clip 7.mp4"), Q, None)
    assert obs[0]["timestamp"] == "" and "timestamp_unreadable" in flags and obs[0]["evidence_id"] == "clip_7"


def test_an_article_is_not_a_person():
    a = {**ANSWER, "events": [{**ANSWER["events"][0], "what": "A man in a cap walks in"}]}
    assert V.build_observations(a, ENTRY, Q, None)[0][0]["content"] == "A man in a cap walks in"


def test_the_gate_refuses_judging_words_unknown_people_and_types():
    assert validate(ANSWER, datetime(2026, 1, 1), 120) == []
    bad = {**ANSWER, "events": [{**ANSWER["events"][0], "what": "The suspect walks in", "actors": ["C"], "event_type": "ROB", "end": "00:01"}]}
    issues = " ".join(validate(bad, datetime(2026, 1, 1), 120))
    assert "judges" in issues and "not in people" in issues and "event_type" in issues and "ends before" in issues


def test_the_video_prompt_knows_nothing_about_the_case():
    text = (SYSTEM + build_user_prompt(SCHEMA)).lower()
    assert "atm" not in text.split() and "kiosk" not in text and "PULL_AWAY" in build_user_prompt(SCHEMA)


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


def test_a_person_listed_in_no_event_is_sent_back():
    """Code checks that everybody listed is accounted for; the model says where they belong."""
    lone = {**ANSWER, "people": ANSWER["people"] + [{"id": "C", "identifiable": True, "attributes": {}}]}
    assert any("person C is in people but in no event" in i for i in validate(lone, datetime(2026, 1, 1), 120))
    present = {**lone, "events": [{**ANSWER["events"][0], "others": ["C"]}, ANSWER["events"][1]]}
    assert validate(present, datetime(2026, 1, 1), 120) == []


def test_the_clock_at_the_first_frame_is_not_a_second_late():
    from video_agent.tools import first_frame_clock
    t0 = datetime(2026, 11, 20, 8, 59)
    pts = [(0, t0), (3, t0 + timedelta(seconds=3)), (7, t0 + timedelta(seconds=7))]
    assert first_frame_clock(pts) == (t0, 3)


def test_a_face_never_seen_says_nothing_about_a_face_covering():
    people = [{"id": "A", "identifiable": True, "face_seen": False, "attributes": {"face_covering": "not present", "headwear": "cap"}},
              {"id": "B", "identifiable": True, "face_seen": True, "attributes": {"face_covering": "not present"}}]
    obs, _ = V.build_observations({**ANSWER, "people": people}, ENTRY, Q, None)
    assert obs[0]["attributes"]["face_covering"] == O.CANT_TELL and obs[0]["attributes"]["headwear"] == "cap"
    assert obs[1]["others_seen"]["unknown_person_B@E1"]["attributes"]["face_covering"] == O.NOT_PRESENT
    # passed on, for ER: a match on looks alone rests on clothing
    assert obs[0]["face_seen"] is False and obs[1]["others_seen"]["unknown_person_B@E1"]["face_seen"] is True


def test_video_says_how_the_people_who_do_not_act_look():
    obs, _ = V.build_observations(ANSWER, ENTRY, Q, None)
    seen = obs[1]["others_seen"]["unknown_person_B@E1"]
    assert seen["identifiable"] is False and set(seen) == {"identifiable", "face_seen", "attributes", "appearance"}
    assert obs[0]["others_seen"]["unknown_person_B@E1"]                 # a co-actor too


def test_text_observations_say_what_kind_of_document_they_are_from():
    obs, _ = _text(T._doc("d1", "2026-11-18 22:36:12, BADGE_7731, DOOR_OPEN", doc_type_hint="log"),
                   _raw(actor="BADGE_7731", evidence="BADGE_7731, DOOR_OPEN", event_type="ACCESS"))
    assert obs[0]["doc_type"] == "log"


# ── contacts: a number belongs to the person it is written next to ─────────────
CALL_LOG = ("Police extraction from the phone of Ravi Shetty (+91 98860 41730).\n"
            "Thu 19 Nov 20:02:14, outgoing to +91 97411 58264, saved as \"Arun CL\", 4 min 12 s.")


def test_a_number_the_model_gives_to_someone_else_reaches_their_observations():
    doc = T._doc("e8", CALL_LOG, doc_type_hint="police_note")
    obs, _ = _text(doc, _raw(actor="Ravi Shetty", recipients=["Arun CL"], evidence="outgoing to +91 97411 58264", event_type="COMMUNICATE"),
                   people=[{"name": "Ravi Shetty", "contacts": ["+91 98860 41730"]}, {"name": "Arun CL", "contacts": ["+91 97411 58264"]}])
    assert obs[0]["entity_contacts"] == {"Ravi Shetty": ["+91 98860 41730"], "Arun CL": ["+91 97411 58264"]}


PHONE_NOTE = ("Handed over by the phone's owner, voluntarily.\n"
              "18/10/2026  20:02:14  Outgoing   +91 90000 33333     Ravi Kumar   00:04:12\n"
              "Done in the presence of the owner.")


def test_a_word_the_text_uses_for_somebody_is_not_taken_for_a_name():
    doc = T._doc("e8", PHONE_NOTE, doc_type_hint="police_note")
    obs, _ = _text(doc, _raw(actor="owner", recipients=["Ravi Kumar"], evidence="18/10/2026  20:02:14  Outgoing   +91 90000 33333",
                             event_time="2026-10-18T20:02:14", time_text="20:02:14", time_basis="explicit", event_type="COMMUNICATE"),
                   people=[{"name": "owner", "kind": "person"}, {"name": "Ravi Kumar", "kind": "person"}])
    assert obs[0]["entity"] == "unknown_owner_1@e8"
    assert T.role_word("owner", PHONE_NOTE) and not T.role_word("Ravi Kumar", PHONE_NOTE)
    assert not T.role_word("asha", "From: asha\nI saw asha there.")          # never after "the", "a", "his"...
    assert not T.role_word("home", "Called Home. Then went to the home.")       # written as a name once


def test_the_date_is_checked_against_the_quote_like_the_time():
    doc = T._doc("e8", PHONE_NOTE, doc_type_hint="police_note")
    q = "18/10/2026  20:02:14  Outgoing   +91 90000 33333"
    obs, _ = _text(doc, _raw(actor="Ravi Kumar", evidence=q, event_time="2026-10-19T20:02:14", time_text="20:02:14",
                             time_basis="explicit"))
    assert obs[0]["timestamp"] == "2026-10-18T20:02:14"                      # 18/10 can only be 18 October
    assert T.date_from_quote(datetime(2026, 7, 1, 9), "on 03/05/2026", {}, {}) is None    # 3 May or 5 March: not 1 July
    assert T.date_from_quote(datetime(2026, 3, 5, 9), "on 03/05/2026", {}, {}) == datetime(2026, 3, 5, 9)


def test_the_same_quote_with_and_without_a_time_is_one_observation():
    doc = T._doc("e8", PHONE_NOTE, doc_type_hint="police_note")
    q = "18/10/2026  20:02:14  Outgoing   +91 90000 33333"
    obs, _ = _text(doc, _raw(actor="Ravi Kumar", evidence=q, content="Ravi Kumar called."),
                   _raw(actor="Ravi Kumar", evidence=q, content="Ravi Kumar called", event_time="2026-10-18T20:02:14",
                        time_text="20:02:14", time_basis="explicit"))
    assert len(obs) == 1 and obs[0]["timestamp"] == "2026-10-18T20:02:14"


def test_a_business_that_is_only_called_keeps_its_kind_for_er():
    doc = T._doc("e8", "Fri 20 Nov 08:52:31, outgoing to Sri Mehta Clinic, 35 s.", doc_type_hint="police_note")
    obs, llm = _text(doc, _raw(actor="Ravi Shetty", recipients=["Sri Mehta Clinic"], evidence="outgoing to Sri Mehta Clinic",
                               event_type="COMMUNICATE"),
                     people=[{"name": "Ravi Shetty", "kind": "person"}, {"name": "Sri Mehta Clinic", "kind": "organisation"}])
    assert obs[0]["entity_kinds"] == {"Mehta Clinic": "organisation"} and obs[0]["recipients"] == ["Mehta Clinic"]
    assert "is an organisation, also when it is only a name in a contact list or call log" in llm.prompts[0][0]
    import identity_graph as G
    m = next(m for m in G.build_mentions([{**o, "obs_id": f"O{i}"} for i, o in enumerate(obs)]) if m.label == "Mehta Clinic")
    assert m.entity_type == "organisation"          # never joined with a person, only linked


def test_a_number_not_in_the_text_or_given_to_two_people_is_dropped():
    doc = T._doc("e8", CALL_LOG, doc_type_hint="police_note")
    obs, _ = _text(doc, _raw(actor="Ravi Shetty", recipients=["Arun CL"], evidence="outgoing to +91 97411 58264", event_type="COMMUNICATE"),
                   people=[{"name": "Ravi Shetty", "contacts": ["+91 97411 58264", "+91 99999 00000"]},
                           {"name": "Arun CL", "contacts": ["+91 97411 58264"]}])
    assert "entity_contacts" not in obs[0]


def test_the_authors_own_number_is_never_given_to_someone_else():
    doc = T._doc("m1", "From: Asha +91 90000 11111\nTo: Vik\n\nCall Dev about the plans.", author="Asha", doc_type_hint="email")
    obs, _ = _text(doc, _raw(actor="Asha", recipients=["Dev"], evidence="Call Dev about the plans", event_type="COMMUNICATE"),
                   people=[{"name": "Dev", "contacts": ["+91 90000 11111"]}])
    assert "entity_contacts" not in obs[0]


def test_without_a_model_only_a_number_written_next_to_a_name_counts():
    text = ("Former staff: Arun Rao (left 14 Aug 2026, keys not returned, +91 97411 58264).\n"
            "Meena K: +91 94481 66302.\n"
            "Ravi Shetty called +91 80 4110 2200 twice.")
    got = T.adjacent_contacts(text, ["Arun Rao", "Meena K", "Ravi Shetty"])
    assert got == {"arun rao": ["+91 97411 58264"], "meena k": ["+91 94481 66302"]}    # Ravi CALLED that number: not his
    assert T.adjacent_contacts(CALL_LOG.splitlines()[1], ["Arun CL"]) == {"arun cl": ["+91 97411 58264"]}


def test_two_mentions_with_one_number_get_the_same_phone_clue():
    import identity_graph as IG
    obs = [{"obs_id": "O1", "entity": "Ravi Shetty", "source_doc": "e8", "modality": "text", "recipients": ["Arun CL"],
            "mentioned_entities": ["Arun CL"], "entity_contacts": {"Arun CL": ["+91 97411 58264"]}},
           {"obs_id": "O2", "entity": "CashCo", "source_doc": "e11", "modality": "text", "mentioned_entities": ["Arun Rao"],
            "entity_contacts": {"Arun Rao": ["+919741158264"]}}]
    ms = {m.label: m for m in IG.build_mentions(obs)}
    assert ms["Arun CL"].contacts == ms["Arun Rao"].contacts == ["9741158264"] and not ms["Ravi Shetty"].contacts
    assert any(c.startswith("same phone") for c in IG.clues(ms["Arun CL"], ms["Arun Rao"]))


# ── audio: lines nobody used, times from speech, introduced names ──────────────
def _extraction(llm):
    """The extraction questions only (not the "who is named" one)."""
    return [p for p in llm.prompts if p[0].startswith("You turn a transcript")]


INTERVIEW = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 3.0, "text": "Statement of Asha Rao. Tell me about Friday the 20th.", "avg_logprob": -0.2},
             {"speaker": "SPEAKER_01", "start": 3.0, "end": 5.0, "text": "Around 930 he came.", "avg_logprob": -0.2},
             {"speaker": "SPEAKER_00", "start": 5.0, "end": 6.0, "text": "Did you see his face?", "avg_logprob": -0.2},
             {"speaker": "SPEAKER_01", "start": 6.0, "end": 7.0, "text": "Not properly, madam.", "avg_logprob": -0.2},
             {"speaker": "SPEAKER_01", "start": 7.0, "end": 9.0, "text": "His cap was low and he was looking down.", "avg_logprob": -0.2},
             {"speaker": "SPEAKER_00", "start": 9.0, "end": 10.0, "text": "Okay.", "avg_logprob": -0.2}]


def test_lines_no_observation_used_are_asked_about_once_more():
    first = {"people": [], "speakers": [], "observations": [
        _raw(actor="unknown_man_1", evidence="Around 930 he came", event_type="ARRIVE", event_time="2026-11-20T09:30:00",
             time_text="Around 930", time_basis="explicit", time_relation="earlier")]}
    second = {"people": [], "observations": [
        _raw(actor="E2_SPEAKER_01", evidence="Not properly, madam.", content="The speaker did not see his face properly."),
        _raw(actor="unknown_man_1", evidence="His cap was low and he was looking down", content="unknown_man_1 wore his cap low."),
        _raw(actor="unknown_man_1", evidence="Around 930 he came", content="a repeat")]}
    llm = LLM(first, second)
    obs = A.extract_events(INTERVIEW, datetime(2026, 11, 23, 14), "police station", "E2", "i.wav", llm)
    assert len(_extraction(llm)) == 3         # the first follow-up helped and a line was left: one more (no answer)
    asked = llm.prompts[1][1].split("not used by any observation yet")[1]
    assert "Not properly" in asked and "His cap was low" in asked
    assert "Did you see his face" not in asked and "Okay." not in asked and "Around 930" not in asked
    assert len(obs) == 3                                                   # the repeat is dropped
    assert obs[0]["timestamp"] == "2026-11-20T09:30:00" and obs[0]["time_text"] == "Around 930"


def test_nothing_unused_means_no_second_question():
    llm = LLM({"people": [], "speakers": [], "observations": [
        _raw(actor="unknown_man_1", evidence="A man took the folder last week", event_type="TAKE"),
        _raw(actor="SPEAKER_00", evidence="I'm inside", time_relation="now")]})
    A.extract_events(SEGS, datetime(2026, 11, 20, 9), "x", "E2", "c.wav", llm)
    assert len(llm.prompts) == 1


def test_a_name_another_speaker_gives_is_kept_apart_from_a_stated_one():
    answer = {"people": [], "observations": [_raw(actor="E2_SPEAKER_01", evidence="Not properly, madam.", content="The speaker did not see it properly.")],
              "speakers": [{"label": "SPEAKER_01", "name": None, "introduced_as": "Asha Rao", "introduced_by": "SPEAKER_00"}]}
    obs = A.extract_events(INTERVIEW, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(answer))
    assert obs[0]["introduced_as"] == "Asha Rao" and obs[0]["introduced_by"] == "E2_SPEAKER_00"
    assert "self_identified_as" not in obs[0]
    guessed = {**answer, "speakers": [{"label": "SPEAKER_01", "introduced_as": "Vik Mehta", "introduced_by": "SPEAKER_00"}]}
    assert "introduced_as" not in A.extract_events(INTERVIEW, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(guessed))[0]


def test_an_introduced_name_is_a_moderate_clue_never_a_rule():
    import identity_graph as IG
    obs = [{"obs_id": "O1", "entity": "E2_SPEAKER_01", "audio_file": "i.wav", "modality": "audio",
            "introduced_as": "Asha Rao", "introduced_by": "E2_SPEAKER_00"},
           {"obs_id": "O2", "entity": "Asha Rao", "source_doc": "fir", "modality": "text"}]
    ms = {m.label: m for m in IG.build_mentions(obs)}
    found = IG.clues(ms["E2_SPEAKER_01"], ms["Asha Rao"])
    assert found == ["introduced by another speaker under the same name: asha rao (moderate support)"]
    assert "introduced by another speaker as: Asha Rao (by E2_SPEAKER_00)" in IG.profile_text([ms["E2_SPEAKER_01"]])


def test_speech_to_text_clock_times_count_but_years_and_amounts_do_not():
    for t in ("Around 930 he came", "at 1405", "about 945"):
        assert T._CLOCK.search(t), t
    for t in ("by 2026", "around 500 rupees", "at 2500"):
        assert not T._CLOCK.search(t), t


def test_the_speaker_is_not_made_the_doer_of_what_someone_else_did():
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="E2_SPEAKER_01", evidence="His cap was low and he was looking down", content="wrong doer"),
        _raw(actor="E2_SPEAKER_01", evidence="Not properly, madam.", content="the speaker did not see the face")]}
    obs = A.extract_events(INTERVIEW, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(answer))
    assert [o["content"] for o in obs] == ["the speaker did not see the face"]


def test_a_name_counts_as_their_own_only_when_they_say_it_of_themselves():
    segs = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Statement of Asha Rao.", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 2.0, "end": 4.0, "text": "I am Vik Mehta, I saw the van leave.", "avg_logprob": -0.2}]
    answer = {"people": [], "observations": [_raw(actor="E2_SPEAKER_00", evidence="Statement of Asha Rao"),
                                             _raw(actor="E2_SPEAKER_01", evidence="I saw the van leave")],
              "speakers": [{"label": "SPEAKER_00", "name": "Asha Rao"}, {"label": "SPEAKER_01", "name": "Vik Mehta"}]}
    obs = {o["entity"]: o for o in A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(answer))}
    assert "self_identified_as" not in obs["E2_SPEAKER_00"] and "introduced_as" not in obs["E2_SPEAKER_00"]
    assert obs["E2_SPEAKER_01"]["self_identified_as"] == "Vik Mehta"


def test_a_later_part_is_told_the_day_and_the_question_before_it():
    segs = ([{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "Tell me about Friday the 20th.", "avg_logprob": -0.2}]
            + [{"speaker": "SPEAKER_01", "start": float(i), "end": i + 1.0, "text": f"Filler line {i} " + "word " * 40, "avg_logprob": -0.2}
               for i in range(1, 12)]
            + [{"speaker": "SPEAKER_00", "start": 20.0, "end": 21.0, "text": "When did he leave?", "avg_logprob": -0.2},
               {"speaker": "SPEAKER_01", "start": 21.0, "end": 22.0, "text": "Around 945.", "avg_logprob": -0.2}])
    assert len(A._transcript_parts(segs)) > 1
    ctx = [s["text"] for s in A.earlier_context(segs[:-1])]
    assert ctx[0] == "Tell me about Friday the 20th." and ctx[-1] == "When did he leave?"


def test_a_bare_number_as_the_time_takes_the_clock_words_around_it():
    segs = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 2.0, "text": "Madam, I came at 7.", "avg_logprob": -0.2}]
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="E2_SPEAKER_01", evidence="Madam, I came at 7.", event_time="2026-11-20T07:00:00", time_text="7",
             time_basis="explicit", time_relation="earlier")]}
    obs = A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(answer))
    assert obs[0]["timestamp"] == "2026-11-20T07:00:00" and obs[0]["time_text"] == "at 7"


def test_nobody_is_not_a_person():
    segs = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 2.0, "text": "Nobody else from any company went in.", "avg_logprob": -0.2}]
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="nobody else from any company", evidence="Nobody else from any company went in",
             content="Nobody else from any company went in.")]}
    obs = A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(answer))
    assert obs[0]["entity"] == "E2_SPEAKER_01"


def test_days_a_transcript_names_are_worked_out_from_the_recording_date():
    rec = datetime(2026, 11, 23, 14)                    # a Monday
    got = {w: f"{d:%Y-%m-%d}" for w, d in A.named_days(
        "Today is 23rd November. Tell me about Friday, the 20th. What did you tell the manager on Saturday? "
        "Was it Friday the 21st? He left yesterday. 15-20 minutes. 3 weeks only.", rec)}
    # "yesterday" / "Today" are relative to the day being talked about: not listed
    assert got == {"23rd November": "2026-11-23", "Friday, the 20th": "2026-11-20", "Saturday": "2026-11-21"}
    assert A.named_days("On Thursday evening they said he will come tomorrow", rec) == [("Thursday", datetime(2026, 11, 19))]
    assert A.named_days("on December 30th", datetime(2026, 1, 2))[0][1] == datetime(2025, 12, 30)
    assert A.named_days("Friday", None) == []


def test_a_line_with_a_clock_time_but_no_dated_observation_is_asked_again_and_gets_its_time():
    segs = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "When did he come out?", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 1.0, "end": 2.0, "text": "Around 9.45.", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 2.0, "end": 4.0, "text": "I told Sir that he had come at 9.", "avg_logprob": -0.2}]
    first = {"people": [], "speakers": [], "observations": [
        _raw(actor="unknown_man_1", evidence="Around 9.45.", content="he came out"),
        _raw(actor="E2_SPEAKER_01", evidence="I told Sir that he had come at 9", content="the speaker told Sir")]}
    second = {"people": [], "observations": [
        _raw(actor="unknown_man_1", evidence="Around 9.45.", content="he came out", event_time="2026-11-20T09:45:00",
             time_text="Around 9.45", time_basis="explicit", time_relation="earlier"),
        _raw(actor="unknown_man_1", evidence="I told Sir that he had come at 9", content="he came at 9",
             event_time="2026-11-20T09:00:00", time_text="at 9", time_basis="explicit", time_relation="earlier")]}
    llm = LLM(first, second)
    obs = A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", llm)
    asked = llm.prompts[1][1].split("no observation has as its event_time")[1]
    assert "Around 9.45" in asked and "I told Sir" in asked
    by = {(o["entity"], o["content"]): o for o in obs}
    assert by[("unknown_man_1@E2", "he came out")]["timestamp"] == "2026-11-20T09:45:00"
    assert by[("E2_SPEAKER_01", "the speaker told Sir")]["timestamp"] == ""          # the telling keeps no time
    # and a line asked about only for its time gives no NEW observation (here: a second arrival)
    assert ("unknown_man_1@E2", "he came at 9") not in by


def test_a_quote_over_two_of_a_speakers_lines_is_kept():
    segs = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 1.0, "text": "Never met.", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 1.0, "end": 3.0, "text": "I am hearing his name for the first time.", "avg_logprob": -0.2}]
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="E2_SPEAKER_01", evidence="Never met. I am hearing his name for the first time.", content="never met him")]}
    obs = A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(answer))
    assert len(obs) == 1 and obs[0]["said_at"] == "2026-11-23T14:00:00"


def test_a_second_follow_up_only_while_the_first_one_helped():
    first = {"people": [], "speakers": [], "observations": []}
    one = {"people": [], "observations": [_raw(actor="E2_SPEAKER_01", evidence="Not properly, madam.", content="no face")]}
    two = {"people": [], "observations": [_raw(actor="unknown_man_1", evidence="His cap was low and he was looking down", content="cap low")]}
    llm = LLM(first, one, two, {"people": [], "observations": []})
    obs = A.extract_events(INTERVIEW, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", llm)
    assert len(_extraction(llm)) == 1 + A.FOLLOW_UPS and {o["content"] for o in obs} == {"no face", "cap low"}
    llm = LLM(first, {"people": [], "observations": []}, two)
    A.extract_events(INTERVIEW, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", llm)
    assert len(_extraction(llm)) == 2                   # the first follow-up added nothing: no second one


def test_when_the_audio_models_daily_limit_is_reached_the_smaller_model_carries_on():
    import llm_client as LC

    class Fake:
        def __init__(self):
            self.models = []
            self.chat = self
            self.completions = self

        def create(self, model, **kw):
            self.models.append(model)
            if model == "big":
                raise RuntimeError("Rate limit reached for model `big` on tokens per day (TPD): Limit 200000")
            msg = type("M", (), {"content": '{"ok": true}'})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    g = LC.GroqJSON(model="big", enabled=False, fallback_model="small", min_interval_sec=0)
    g._client = Fake()
    assert g.ask("s", "u") == {"ok": True} and g._client.models == ["big", "small"] and g.model == "small"
    lone = LC.GroqJSON(model="big", enabled=False, min_interval_sec=0)
    lone._client = Fake()
    assert lone.ask("s", "u") is None and not lone.available           # no fallback: stops as before


# ── a plan dated before it was made goes back to the model ─────────────────────
PLAN_SEGS = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 3.0,
              "text": "Thursday evening bank people phoned me, the technician will come at 9 to repair the machine.", "avg_logprob": -0.2}]


def _plan(event_time):
    return _raw(actor="the technician", evidence="the technician will come at 9 to repair the machine", event_time=event_time,
                time_text="at 9", time_basis="explicit", time_relation="planned", planned_at="2026-11-19T18:00:00")


def test_a_plan_dated_before_it_was_made_is_asked_again_and_fixed():
    llm = LLM({"people": [], "speakers": [], "observations": [_plan("2026-11-19T09:00:00")]},
              {"plans": [{"evidence": "the technician will come at 9 to repair the machine", "event_time": "2026-11-20T09:00:00"}]})
    obs = A.extract_events(PLAN_SEGS, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", llm)
    assert obs[0]["timestamp"] == "2026-11-20T09:00:00" and "BEFORE the plan was made" in llm.prompts[1][1]


def test_a_plan_still_dated_before_it_was_made_loses_its_time():
    llm = LLM({"people": [], "speakers": [], "observations": [_plan("2026-11-19T09:00:00")]},
              {"plans": [{"evidence": "the technician will come at 9 to repair the machine", "event_time": "2026-11-19T09:00:00"}]})
    obs = A.extract_events(PLAN_SEGS, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", llm)
    assert obs[0]["timestamp"] == ""


def test_a_plan_dated_after_it_was_made_is_not_asked_about():
    llm = LLM({"people": [], "speakers": [], "observations": [_plan("2026-11-20T09:00:00")]})
    obs = A.extract_events(PLAN_SEGS, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", llm)
    assert obs[0]["timestamp"] == "2026-11-20T09:00:00" and len(llm.prompts) == 1


# ── past told as now; interview openings; names split by speech-to-text ────────
def test_an_answer_about_the_past_is_not_dated_when_it_was_said():
    segs = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "Anybody else went in?", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 1.0, "end": 2.0, "text": "Only customers.", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 2.0, "end": 3.0, "text": "I am outside the gate now.", "avg_logprob": -0.2}]
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="customers", evidence="Only customers.", time_relation="now"),
        _raw(actor="E2_SPEAKER_01", evidence="I am outside the gate now.", time_relation="now")]}
    obs = A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(answer))
    by = {o["evidence"]: o for o in obs}
    assert by["Only customers."]["timestamp"] == "" and by["Only customers."]["time_relation"] == "earlier"
    assert by["I am outside the gate now."]["timestamp"] == "2026-11-23T14:00:02"


def test_when_nobody_has_a_name_the_model_is_asked_who_is_named_and_code_checks_it():
    segs = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Please tell us what you saw, Mr Rao.", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 2.0, "end": 4.0, "text": "I saw the van leave.", "avg_logprob": -0.2}]
    first = {"people": [], "speakers": [], "observations": [_raw(actor="E2_SPEAKER_01", evidence="I saw the van leave"),
                                                            _raw(actor="E2_SPEAKER_00", evidence="Please tell us what you saw")]}
    named = {"named": [{"label": "SPEAKER_01", "name": "Mr Rao", "by": "SPEAKER_00", "quote": "tell us what you saw, Mr Rao"}]}
    llm = LLM(first, named)
    obs = A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", llm)
    assert "name ANOTHER speaker" in llm.prompts[-1][0]
    rao = next(o for o in obs if o["entity"] == "E2_SPEAKER_01")
    assert rao["introduced_as"] == "Mr Rao" and rao["introduced_by"] == "E2_SPEAKER_00"
    # words the naming speaker never said, or naming themselves: not kept
    for bad in ({"label": "SPEAKER_01", "name": "Mr Rao", "by": "SPEAKER_01", "quote": "tell us what you saw, Mr Rao"},
                {"label": "SPEAKER_01", "name": "Mr Rao", "by": "SPEAKER_00", "quote": "this is Mr Rao speaking"}):
        obs = A.extract_events(segs, datetime(2026, 11, 23, 14), "x", "E2", "i.wav", LLM(first, {"named": [bad]}))
        assert not any("introduced_as" in o for o in obs)


def test_one_name_written_two_ways_is_a_clue_never_a_rule():
    import identity_graph as IG
    obs = [{"obs_id": "O1", "entity": "CashLink", "source_doc": "t1", "modality": "text"},
           {"obs_id": "O2", "entity": "cash link", "audio_file": "a.wav", "modality": "audio"}]
    ms = {m.label: m for m in IG.build_mentions(obs)}
    found = IG.clues(ms["CashLink"], ms["cash link"])
    assert found == ["one name written two ways: cashlink / cash link (moderate support)"]
    assert not any(c.startswith(("same phone", "same name")) for c in found)


# ── text: logs read by code, unused lines, plans, passive doers ──────────────────
JOURNAL = ("timestamp,terminal,event,detail\n2026-11-20 08:44:20,ATM_X,CARD_INSERTED,card=XXXX8860\n"
           "2026-11-20 09:02:05,ATM_X,TOP_HATCH_OPEN,\n2026-11-20 09:04:30,ATM_X,CASSETTE_REMOVED,CST2 logical_count=480\n")
LOCK = "timestamp,lock,user,event\n2026-11-20 00:00:00,LOCK_X,SYSTEM,DAILY_SELFTEST_OK\n2026-11-20 09:03:41,LOCK_X,USER_03,OPEN\n"


def test_a_log_is_read_by_code_every_row_with_no_model():
    class NoCalls:
        available, model = True, "x"

        def ask(self, *a, **k):
            raise AssertionError("a log must not be sent to the model")
    doc = T._doc("journal", JOURNAL, doc_type_hint="log")
    entry = {"evidence_id": "E5", "device_id": "ATM_X", "clock_status": "verified", "clock_offset_sec": 0}
    obs = T.extract_observations(T.apply_manifest([doc], entry), NoCalls())
    assert [o["timestamp"] for o in obs] == ["2026-11-20T08:44:20", "2026-11-20T09:02:05", "2026-11-20T09:04:30"]
    assert obs[1]["content"] == "ATM_X: TOP_HATCH_OPEN" and obs[1]["event_type"] == "OTHER" and obs[1]["extraction"] == "log_rows"
    assert obs[2]["evidence"] == "2026-11-20 09:04:30,ATM_X,CASSETTE_REMOVED,CST2 logical_count=480"


def test_a_log_row_is_done_by_its_user_else_its_device_and_its_clock_offset_is_applied():
    rows = T.log_rows({**T._doc("lock", LOCK), "entry": {"device_id": "LOCK_X", "clock_offset_sec": -120}})
    assert [r["actor"] for r in rows] == ["LOCK_X", "USER_03"] and rows[1]["entity_type"] == "account"
    assert rows[1]["event_time"] == datetime(2026, 11, 20, 9, 5, 41)          # 120 s slow: real = shown + 120 s
    lines = "2026-11-20 09:00:01 door A opened by badge 7731\n2026-11-20 09:05:12 door A closed\n"
    assert len(T.log_rows(T._doc("doors", lines))) == 2


def test_a_letter_or_a_form_is_not_a_log():
    assert T.log_rows(T._doc("letter", "Sir,\nOn 20/11/2026 at 07:30 he informed us.\nYours faithfully")) is None
    assert T.log_rows(T._doc("form", "Ticket no.: CL-1\nRaised: 19/11/2026 14:35\nStatus: Assigned")) is None


def test_lines_with_dates_or_list_items_that_nothing_used_are_asked_about_again():
    text = ("Call log:\n19/11/2026  20:02:14  Outgoing  +91 97411 58264  Arjun CL  00:04:12\n"
            "The phone was handed over on 24/11/2026 at 11:00.\n"
            "f. Arjun Rao, TECH-0425, left 14/08/2026. Key set not returned.")
    doc = T._doc("note", text, doc_type_hint="police_note")
    first = {"doc_type": "account", "people": [], "observations": [
        _raw(actor="unknown_person", evidence="The phone was handed over on 24/11/2026 at 11:00", content="handed over")]}
    second = {"people": [], "observations": [
        _raw(actor="Suresh", evidence="19/11/2026  20:02:14  Outgoing  +91 97411 58264  Arjun CL  00:04:12", content="a call"),
        _raw(actor="Arjun Rao", evidence="Key set not returned", content="Arjun Rao did not return the key set")]}
    llm = LLM(first, second)
    obs = T.extract_observations([doc], llm)
    asked = llm.prompts[1][1].split("not used by any observation yet")[1]
    assert "20:02:14" in asked and "Arjun Rao, TECH-0425" in asked and "handed over" not in asked
    assert {o["content"] for o in obs} == {"handed over", "a call", "Arjun Rao did not return the key set"}


def test_a_scheduled_time_is_a_plan_not_a_sign_it_happened():
    doc = T._doc("ticket", "Scheduled visit:  20/11/2026 09:00\nThe scheduled technician arrived at 09:01.", doc_type_hint="ticket")
    obs, _ = _text(doc, _raw(actor="CashCo", evidence="Scheduled visit:  20/11/2026 09:00", time_relation="earlier"),
                   _raw(actor="unknown_man_1", evidence="The scheduled technician arrived at 09:01", time_relation="earlier"))
    assert obs[0]["time_relation"] == "planned" and obs[1]["time_relation"] == "earlier"


def test_a_passive_sentence_is_done_by_whoever_it_names():
    ev = {"actor": "CashCo Services", "evidence": "Ticket CL-1 was raised by Deccan Cooperative Bank on 19/11/2026 at 14:35",
          "content": "CashCo raised the ticket."}
    assert T.passive_doer(ev)["actor"] == "Deccan Cooperative Bank"
    own = {"actor": "Ravi", "evidence": "The file was sent by Ravi at noon", "content": "Ravi sent it."}
    assert T.passive_doer(own)["actor"] == "Ravi"


def test_a_quote_that_sums_up_a_whole_list_does_not_use_each_line_of_it():
    chunk = "4. Persons who held the code:\n   a. Ravi Kumar, TECH-1, +91 90000 11111\n   b. Meena Iyer, TECH-2, left 14/08/2026."
    summary = [{"evidence": "Persons who held the code: a. Ravi Kumar, TECH-1, +91 90000 11111 b. Meena Iyer, TECH-2, left 14/08/2026."}]
    left = T.unused_doc_lines(chunk, summary)
    assert "a. Ravi Kumar, TECH-1, +91 90000 11111" in left and "b. Meena Iyer, TECH-2, left 14/08/2026." in left
    assert T.unused_doc_lines(chunk, [{"evidence": "a. Ravi Kumar, TECH-1, +91 90000 11111"}]).count("a. Ravi Kumar, TECH-1, +91 90000 11111") == 0


def test_the_same_fact_under_another_doer_is_one_observation_and_follow_ups_stop_when_they_stop_helping():
    a = {"evidence": "19/11/2026  20:02:14  Outgoing  +91 97411 58264", "event_time": datetime(2026, 11, 19, 20, 2, 14), "content": "x called"}
    b = {**a, "content": "the phone owner called"}
    assert T.same_observation(a, b)
    text = "Device:   Galaxy A34, black 2026\nNumber:   +91 98860 41730\nThe phone was handed over on 24/11/2026 at 11:00."
    doc = T._doc("note", text, doc_type_hint="police_note")
    first = {"doc_type": "account", "people": [], "observations": [
        _raw(actor="unknown_person", evidence="The phone was handed over on 24/11/2026 at 11:00", content="handed over")]}
    useless = {"people": [], "observations": [_raw(actor="unknown_person", evidence="The phone was handed over on 24/11/2026 at 11:00",
                                                   content="handed over")]}
    llm = LLM(first, useless, useless)
    T.extract_observations([doc], llm)
    assert len(llm.prompts) == 2                      # labels stay "unused": one follow-up, then it stops


def test_a_passive_by_clause_only_names_the_doer_of_its_own_act():
    ev = {"actor": "CashCo", "content": "CashCo assigned the ticket to Ravi.",
          "evidence": "Ticket CL-1 was raised by Deccan Cooperative Bank. It was assigned to our technician Ravi."}
    assert T.passive_doer(ev)["actor"] == "CashCo"


# ── the video agent survives a slow or failing model ─────────────────────────

def test_video_retries_a_deadline_exceeded_answer(monkeypatch):
    from types import SimpleNamespace as NS
    from video_agent import backends as VB

    class ServerError(Exception):
        pass

    replies = [ServerError("504 DEADLINE_EXCEEDED. Deadline expired before operation could complete."),
               NS(text='{"ok": 1}')]

    def generate_content(**_):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    b = object.__new__(VB.GeminiBackend)
    b.model, b.client = "m", NS(models=NS(generate_content=generate_content))
    monkeypatch.setattr(VB, "_router", lambda: None)
    monkeypatch.setattr(VB.time, "sleep", lambda s: None)
    assert b.chat("sys", [{"role": "user", "parts": [{"text": "hi"}]}]) == '{"ok": 1}'


def test_one_failing_clip_does_not_lose_the_others_and_a_used_up_quota_stops():
    from video_agent.backends import QuotaUsedUp
    a = object.__new__(V.VideoAgent)
    a.model_id = "m"
    entries = [{"evidence_id": f"E{i}", "path": f"c{i}.mp4"} for i in (1, 2, 3, 4)]
    asked = []

    def clip(e):
        asked.append(e["evidence_id"])
        if e["evidence_id"] == "E1":
            raise RuntimeError("504 DEADLINE_EXCEEDED")
        if e["evidence_id"] == "E3":
            raise QuotaUsedUp("the daily quota of m is used up")
        return [{"obs_id": "V1", "timestamp": "", "event_type": "MOVE", "confidence": 0.9, "content": "x"}], \
            {"evidence_id": e["evidence_id"], "clip": e["path"], "obs_ids": ["V1"], "flags": []}
    a.process_clip = clip
    saved = []
    obs, logs = a.process(entries, on_clip=lambda o, l: saved.append(l["evidence_id"]))
    assert asked == ["E1", "E2", "E3"]                         # E4 is not asked once the quota is gone
    assert [l.get("failed", False) for l in logs] == [True, False, True, True]
    assert len(obs) == 1 and saved == ["E1", "E2", "E3", "E4"]
    assert "DEADLINE" in logs[0]["error"] and "quota" in logs[3]["error"]


def test_a_field_agent_request_fits_the_providers_minute_and_is_not_read_as_a_used_up_day(monkeypatch):
    import llm_client as LC
    seen = {}
    monkeypatch.setattr(LC, "_ledger_tpm", lambda m: 8000)
    def reserve(model, tokens, agent):
        seen["tokens"] = tokens
        return ("day", 0.0) if tokens > 8000 else ("ok", 0.0)
    monkeypatch.setattr(LC, "_reserve", reserve)
    c = LC.GroqJSON.__new__(LC.GroqJSON)
    c.__dict__.update(_client=object(), model="openai/gpt-oss-120b", fallback_model=None, label="fir",
                      calls_made=0, max_calls=5, min_interval_sec=0, _last_call=0)
    monkeypatch.setattr(type(c), "available", property(lambda self: self._client is not None), raising=False)
    try:
        c._ask("s" * 3000, "u" * 3000, 8192)              # what the audio agent asks for
    except Exception:
        pass                                   # the fake client cannot answer; only the reservation matters here
    # the whole minute, not the margin's 6400: a long prompt (an audio part ~3500 tokens) keeps ~4300 to answer in
    assert 6400 < seen["tokens"] <= 8000 and c._client is not None


def test_a_question_that_never_says_json_is_still_sent_in_json_mode(monkeypatch):
    import llm_client as LC
    sent = []

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    sent.append(kw["messages"])
                    raise RuntimeError("no answer")
    monkeypatch.setattr(LC, "_reserve", lambda m, t, a: ("ok", 0.0))
    monkeypatch.setattr(LC.time, "sleep", lambda s: None)
    c = LC.GroqJSON.__new__(LC.GroqJSON)
    c.__dict__.update(_client=Fake(), model="openai/gpt-oss-120b", fallback_model=None, label="audio",
                      calls_made=0, max_calls=1, min_interval_sec=0, _last_call=0)
    c._ask('Return ONLY: {"named": []}', "transcript", 1024)
    assert "json" in (sent[0][0]["content"] + sent[0][1]["content"]).lower()
    c.__dict__.update(calls_made=0)
    c._ask("Answer as a JSON object.", "x", 1024)
    assert sent[1][0]["content"] == "Answer as a JSON object."          # already says it: left as it is


def test_the_first_attempt_reasons_as_the_agent_is_set_and_retries_reason_less(monkeypatch):
    import llm_client as LC
    efforts = []

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    efforts.append(kw["reasoning_effort"])
                    raise RuntimeError("no answer")
    monkeypatch.setattr(LC, "_reserve", lambda m, t, a: ("ok", 0.0))
    monkeypatch.setattr(LC.time, "sleep", lambda s: None)
    monkeypatch.setattr(LC, "_groq_first_effort",
                        lambda agent, model: "low" if agent == "set_low" else "medium")   # as agent_settings gives it
    for agent, first in (("set_low", "low"), ("audio", "medium"), ("fir", "medium"), ("text", "medium")):
        efforts.clear()
        c = LC.GroqJSON.__new__(LC.GroqJSON)
        c.__dict__.update(_client=Fake(), model="openai/gpt-oss-120b", fallback_model=None, label=agent,
                          calls_made=0, max_calls=5, min_interval_sec=0, _last_call=0)
        assert c._ask("s json", "u", 4096) is None
        assert efforts == [first, "low", "low"], agent
