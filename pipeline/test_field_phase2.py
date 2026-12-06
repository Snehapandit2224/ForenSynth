"""
Phase 2 (field agents), scripted answers: the shared rules and semantic checks, the audio changes (speaker
uncertainty, yes/no answers with their question, plan windows, numbers read as times only in context), the text
changes (contacts as associations, quoted copies, compressed routine log entries, a chat sender who is not a
witness), the FIR changes (discovery as FIND, no vehicle rule, possibly related sightings, last_present, owner
"someone else"), the video changes (directed_at / present, clock_synced, appearance changes, background people, no
validate_draft), optional case event types, the 10-second voice rule, and no test-case words in any prompt.
No LLM, no GPU, no ffmpeg.

    python -m pytest pipeline/test_field_phase2.py
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

_root = Path(__file__).parent.parent
_fa = _root / "agents" / "field_agents"
for _p in [str(_root / "agents"), str(_fa), str(_fa / "text agent"), str(_fa / "video_agent"), str(_root / "memory"),
           str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_agent as A  # noqa: E402
import event_types as ET  # noqa: E402
import extraction_rules as R  # noqa: E402
import fir_agent as F  # noqa: E402
import text_agent as T  # noqa: E402
from test_extractors import ANSWER, ENTRY, LLM, Q, _raw, _text  # noqa: E402
from video_agent import agent as V  # noqa: E402
from video_agent import loop as VL  # noqa: E402
from video_agent.prompt import SYSTEM, build_user_prompt  # noqa: E402
from video_agent.tools import TOOL_SPECS, validate  # noqa: E402


# ── shared rules and semantic checks ─────────────────────────────────────────

def test_the_three_word_agents_share_one_wording():
    text = T.build_prompt({"doc_type_hint": "statement"})
    audio = A._AUDIO_EVENTS_PROMPT
    story = F._STORY_PROMPT
    for rule in (R.DISCOVERY, R.NEGATION, R.HEARSAY, R.MODALITY, R.VEHICLE):
        assert rule in text and rule in audio and rule in story


def test_a_lost_negation_is_flagged_with_low_confidence_not_dropped():
    doc = T._doc("d1", "I did not open the back door.", doc_type_hint="statement")
    obs, _ = _text(doc, _raw(actor="Pat Lee", evidence="I did not open the back door", content="Pat Lee opened the back door."))
    assert obs[0]["semantic_flags"] == ["negation_lost"] and obs[0]["confidence"] <= 0.3


def test_the_checks_leave_first_hand_telling_dates_and_nouns_alone():
    for content, quote in [("The informant told the man to leave.", "I told him to leave"), ("The man said stop.", "he said stop"),
                           ("The parcel arrived.", "it arrived on 5 May"), ("The suspect left.", "the suspect left"),
                           ("The speaker was unable to see the plate.", "I couldn't see the plate"),
                           ("Sam told the informant that Max left.", "Sam told me that Max left")]:
        assert R.semantic_problems(content, quote, "saw") == {}, quote


def test_hearsay_is_not_seen_and_a_hedge_stays_marked():
    doc = T._doc("d2", "She said he left at noon. He may have taken the bag.", doc_type_hint="statement")
    obs, _ = _text(doc, _raw(actor="Max", evidence="She said he left at noon", content="Max left at noon.", how_known="saw"),
                   _raw(actor="Max", evidence="He may have taken the bag", content="Max took the bag.", how_known="saw"))
    by = {o["evidence"]: o for o in obs}
    assert by["She said he left at noon"]["how_known"] == "was_told"
    assert by["He may have taken the bag"]["hedged"] is True and by["He may have taken the bag"]["confidence"] <= 0.6


def test_semantic_checks_leave_faithful_paraphrases_alone():
    assert R.semantic_problems("Nobody else went in.", "Nobody else went in", "saw") == {}
    assert R.semantic_problems("Lee thinks the van left.", "I think the van left", "inferred") == {}
    assert R.semantic_problems("Lee called No. 4.", "called No. 4", "saw") == {}


# ── audio ────────────────────────────────────────────────────────────────────

def test_a_segment_two_speakers_share_is_marked_uncertain():
    whisper = [{"start": 0.0, "end": 10.0, "text": "I was at the front desk."},
               {"start": 10.0, "end": 14.0, "text": "Then I left."}]
    diar = [{"start": 0.0, "end": 5.5, "speaker": "S0"}, {"start": 5.5, "end": 10.0, "speaker": "S1"},
            {"start": 10.0, "end": 14.0, "speaker": "S1"}]
    merged = A.merge_transcripts_with_speakers(whisper, diar)
    assert merged[0].get("speaker_uncertain") is True and "speaker_uncertain" not in merged[1]


def test_a_yes_after_a_question_is_kept_with_its_question():
    segs = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Did the visitor sign the book?", "avg_logprob": -0.2},
            {"speaker": "SPEAKER_01", "start": 2.0, "end": 3.0, "text": "Yes.", "avg_logprob": -0.2}]
    assert A.unused_lines(segs, [], T) == [segs[1]]                       # an answer: it says something
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="the visitor", evidence="Yes.", content="The visitor signed the book.",
             question="Did the visitor sign the book?")]}
    obs = A.extract_events(segs, datetime(2026, 3, 2, 14), "x", "E9", "i.wav", LLM(answer))
    assert obs[0]["question"] == "Did the visitor sign the book?"


def test_a_question_that_is_not_in_the_transcript_is_not_kept():
    segs = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 2.0, "text": "Yes, I locked it.", "avg_logprob": -0.2}]
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="E9_SPEAKER_01", evidence="Yes, I locked it.", content="The speaker locked it.", question="Did you lock the gate?")]}
    obs = A.extract_events(segs, datetime(2026, 3, 2, 14), "x", "E9", "i.wav", LLM(answer))
    assert "question" not in obs[0]


def test_a_plan_made_in_a_part_of_a_day_keeps_a_window_not_a_point():
    segs = [{"speaker": "SPEAKER_01", "start": 0.0, "end": 3.0, "text": "On Saturday she wrote that she will be there at 6.",
             "avg_logprob": -0.2}]
    answer = {"people": [], "speakers": [], "observations": [
        _raw(actor="she", evidence="she will be there at 6", content="She planned to be there at 6.", time_relation="planned",
             time_text="at 6", planned_from="2026-02-28T00:00:00", planned_to="2026-02-28T23:59:59")]}
    obs = A.extract_events(segs, datetime(2026, 3, 2, 14), "x", "E9", "i.wav", LLM(answer))
    assert obs[0]["planned_window"] == ["2026-02-28T00:00:00", "2026-02-28T23:59:59"] and obs[0]["timestamp"] == ""


def test_the_audio_prompt_has_no_first_occurrence_rule_and_reads_numbers_as_times_only_in_context():
    p = A._AUDIO_EVENTS_PROMPT
    assert "FIRST time that clock time comes" not in p and "Do not work out which day" in p
    assert "ONLY when the words around it make it one" in p and "18:00" not in p


def test_a_strong_voice_match_needs_ten_seconds_on_each_side():
    import identity_graph as G
    assert G.VOICE_STRONG[1] == 10.0


# ── text ─────────────────────────────────────────────────────────────────────

def test_a_number_saved_under_a_name_is_an_association_not_ownership():
    doc = T._doc("p1", "Contacts: Kai Moreno +44 7700 900123 (saved). Me: Lin, +44 7700 900456", doc_type_hint="police_note")
    obs, _ = _text(doc, _raw(actor="Lin", evidence="Kai Moreno +44 7700 900123", content="Lin saved Kai Moreno's number.",
                             others=["Kai Moreno"]),
                   people=[{"name": "Lin", "kind": "person", "contacts": ["+44 7700 900456"]},
                           {"name": "Kai Moreno", "kind": "person", "associated_contacts": ["+44 7700 900123"]}])
    o = obs[0]
    assert o["associated_contacts"] == {"Kai Moreno": ["+44 7700 900123"]}
    assert "Kai Moreno" not in (o.get("entity_contacts") or {})


def test_a_quoted_message_is_kept_as_a_dependent_copy():
    doc = T._doc("m1", "Thanks.\n> On Monday Sam wrote: I sent the files.", doc_type_hint="email")
    obs, _ = _text(doc, _raw(actor="Sam", evidence="I sent the files", content="Sam sent the files.", quoted=True))
    assert obs[0]["dependent_copy"] is True


def test_a_run_of_routine_log_entries_is_one_observation_with_its_count():
    doc = T._doc("l1", "09:00 status ok\n09:10 status ok\n09:20 status ok", doc_type_hint="log")
    obs, llm = _text(doc, _raw(actor="system", evidence="09:00 status ok", content="The system recorded 3 status checks.", entries=3))
    assert obs[0]["entries"] == 3
    rules = llm.prompts[0][0]
    assert "Routine entries" in rules and "are not dropped" in rules and "what the SYSTEM RECORDED" in rules


def test_a_chat_sender_is_not_made_a_witness():
    assert "not_stated unless they say" in T._KIND_RULES["chat"]
    assert "the sender is the one who saw it" not in T._KIND_RULES["chat"]


# ── FIR ──────────────────────────────────────────────────────────────────────

def test_the_fir_records_a_discovery_as_find_and_has_no_vehicle_rule():
    assert '"event_type": "FIND"' in F._STORY_PROMPT
    for p in (F._STORY_PROMPT, F._REVIEW_PROMPT):
        assert "ALL the people in it" not in p
    assert "a sighting that could be it is during" not in F._STORY_PROMPT
    assert "may or may not be connected" in F._REVIEW_PROMPT


def test_the_fir_asks_for_last_present_and_another_owner():
    assert "last_present" in F._WHEN_PROMPT and "last_present" in F._RECORD_PROMPT
    assert '"someone_else"' in F._WHO_LOST_PROMPT


def test_an_owner_who_is_someone_else_is_recorded_beside_the_informant():
    text = "I kept my neighbour's bicycle in my shed. On 2 March it was gone."
    record = {"claims": {"items": [{"item": "bicycle", "part": "taken"}], "victims": [{"is_informant": True}]},
              "anchors": {"informant": {"name": "Ola", "relation_to_incident": "victim"}}}
    F.who_lost_it(record, text, LLM({"owner": "someone_else", "person": "my neighbour",
                                     "evidence": "I kept my neighbour's bicycle in my shed"}))
    assert record["claims"]["property_owner"] == {"owner": "someone_else", "person": "my neighbour",
                                                  "evidence": "I kept my neighbour's bicycle in my shed"}
    assert record["claims"]["victims"] == [{"is_informant": True}]          # the victim list is not changed


# ── video ────────────────────────────────────────────────────────────────────

def test_video_keeps_whom_an_act_is_aimed_at_apart_from_who_is_there():
    ans = json.loads(json.dumps(ANSWER))
    ans["people"].append({"id": "C", "identifiable": True, "attributes": {}})
    ans["events"][1].update(directed_at=["B"], present=["C"], others=[])
    obs, _ = V.build_observations(ans, ENTRY, Q, None)
    o = obs[1]
    assert o["directed_at"] == ["unknown_person_B@E1"] and o["present"] == ["unknown_person_C@E1"]
    assert set(o["mentioned_entities"]) == {"unknown_person_B@E1", "unknown_person_C@E1"}


def test_video_says_whether_the_clock_is_synced_and_keeps_changes_and_background():
    ans = json.loads(json.dumps(ANSWER))
    ans["people"][0]["appearance_changes"] = [{"at": "00:30", "change": "takes off the cap"}]
    ans["background"] = [{"looks": f"person {i}", "seen": "00:01"} for i in range(9)]
    obs, flags = V.build_observations(ans, ENTRY, Q, None)
    assert obs[0]["clock_synced"] is True                                  # manifest-verified, offset known
    assert obs[0]["appearance_changes"] == [{"at": "00:30", "change": "takes off the cap"}]
    assert len(obs[0]["background_people"]) == V.MAX_BACKGROUND and "background_truncated" in flags
    unsynced, _ = V.build_observations(ANSWER, {**ENTRY, "clock_status": "unverified", "clock_offset_sec": None}, Q, None)
    assert unsynced[0]["clock_synced"] is False


def test_video_checks_the_new_fields():
    ans = json.loads(json.dumps(ANSWER))
    ans["events"][1].update(directed_at=["B", "Z"], present=["B"])
    issues = validate(ans, verified_clock=datetime(2026, 1, 1), duration=600)
    assert any("Z is not in people" in i for i in issues) and any("both directed_at and present" in i for i in issues)


def test_video_has_no_validate_draft_and_drops_it_from_a_batch():
    assert "validate_draft" not in TOOL_SPECS and "validate_draft" not in SYSTEM

    class Tools:
        verified_clock, duration, schema = datetime(2026, 1, 1), 600, None
        called = []

        def call(self, name, args):
            self.called.append(name)
            return {"text": "ok"}

    class Backend:
        model = "m"
        replies = [json.dumps({"thought": "", "tools": [{"tool": "get_frames", "args": {"times": [1]}},
                                                        {"tool": "validate_draft", "args": {"draft": {}}}]}),
                   json.dumps({"thought": "", "final": ANSWER})]

        def chat(self, system, turns):
            return self.replies.pop(0)
    tools = Tools()
    final, _, issues, calls = VL.run_loop(Backend(), "c.mp4", 1, "s", "u", tools, log=lambda *_: None)
    assert tools.called == ["get_frames"] and calls == 2 and final == ANSWER


# ── event types ──────────────────────────────────────────────────────────────

def test_case_event_types_are_optional_labels_beside_the_general_ones():
    schema = {"kind": "case_schema", "event_types": [{"name": "TAKE", "definition": "takes", "origin": "general"},
                                                     {"name": "PULL_AWAY", "kind_of": "TAKE", "definition": "pulls off",
                                                      "origin": "case"}]}
    text = ET.schema_prompt(schema)
    assert "- PULL_AWAY (optional, a more exact kind of TAKE): pulls off" in text and "- TAKE: takes" in text
    assert "never needed" in text


# ── no test-case words in the prompts ────────────────────────────────────────

CASE_WORDS = re.compile(r"(?i)\btechnician|\bclinic\b|\batm\b|\bcard\b|\bbank\b|thursday|friday|\b9\.30\b|\b930\b|"
                        r"\bfault\b|\bcash|never met|statement of|asha|ravi\b|mehta|deccan|cashlink|\bTXN\b|"
                        r"red cap|black jacket")


def test_no_prompt_carries_the_test_cases_words():
    prompts = {
        "text": T.build_prompt({"doc_type_hint": "statement"}) + "".join(T._KIND_RULES.values()),
        "audio": A._AUDIO_EVENTS_PROMPT,
        "fir": F._RECORD_PROMPT + F._WHEN_PROMPT + F._REVIEW_PROMPT + F._STORY_PROMPT + F._WHO_LOST_PROMPT,
        "video": SYSTEM + build_user_prompt(),
        "rules": R.rules_text("discovery", "negation", "hearsay", "modality", "vehicle", "quoted", "event_label"),
    }
    found = {k: sorted({m.group(0) for m in CASE_WORDS.finditer(v)}) for k, v in prompts.items()}
    assert not any(found.values()), found
