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
from datetime import datetime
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
    obs, _ = _text(doc, _raw(evidence="He came on 20/11/2026", event_time="2026-11-20T09:00:00", time_text="at 9 am"),
                   _raw(evidence="He came on 20/11/2026", event_time="2026-11-20T00:00:00", time_text="on 20/11/2026", time_basis="explicit"))
    assert obs[0]["timestamp"] == "" and "claim_window" not in obs[0]
    assert obs[1]["claim_window"] == ["2026-11-20T00:00:00", "2026-11-20T23:59:59"] and obs[1]["time_basis"] == "window"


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


def test_video_says_how_the_people_who_do_not_act_look():
    obs, _ = V.build_observations(ANSWER, ENTRY, Q, None)
    seen = obs[1]["others_seen"]["unknown_person_B@E1"]
    assert seen["identifiable"] is False and set(seen) == {"identifiable", "attributes", "appearance"}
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
