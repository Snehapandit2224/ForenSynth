"""Alignment rules, review binding, grounding checks, the key converter, an end-to-end evaluation on a synthetic
database with the network blocked, and the evaluator's independence from the pipeline."""
import hashlib
import json
import socket
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation import align_events, grounding  # noqa: E402
from evaluation.common import load_config  # noqa: E402
from evaluation.convert_key import load as load_key, template  # noqa: E402
from evaluation.reviews import Reviews, fingerprint  # noqa: E402
from evaluation.schema import Event, EvidenceRef, GroundTruth, Participant, Person, TimeSpec  # noqa: E402
from evaluation.tests.test_metrics import Sim  # noqa: E402

CFG = load_config()


def tl_event(eid, content, obs, people=("ENT_1",), ts=None, **kw):
    return {"event_id": eid, "content": content, "obs_ids": obs, "people": list(people), "timestamp": ts,
            "event_types": [], "basis": "observed", **kw}


def gt_one(description="person enters the shop", time=None):
    return GroundTruth(case_id="T", people=[Person(person_id="P1", name="Asha")],
                       events=[Event(event_id="g1", description=description, participants=[Participant(person_id="P1")],
                                     evidence=[EvidenceRef(evidence_id="E1")], time=TimeSpec(point=time))])


OBS = {"O1": {"evidence_id": "E1"}, "O2": {"evidence_id": "E1"}, "O3": {"evidence_id": "E1"}}


def align(gt, events, reviews=None):
    return align_events.align(gt, {"events": events}, OBS, {"ENT_1": "P1"}, Sim(), CFG,
                              reviews or Reviews(None, "v", CFG["_hash"]))


def test_full_match_needs_people_and_evidence_not_just_wording():
    al = align(gt_one(), [tl_event("e1", "person enters the shop", ["O1"])])
    assert al.matches[0]["cls"] == "full"
    al = align(gt_one(), [tl_event("e1", "person enters the shop", ["O1"], people=("ENT_9",))])   # someone else
    assert not al.matches or al.matches[0]["cls"] != "full"


def test_negation_vetoes_a_match():
    al = align(gt_one(), [tl_event("e1", "person did not enter the shop", ["O1"])])
    assert not al.matches and al.incorrect == ["e1"]


def test_a_wrong_timestamp_does_not_block_a_match():
    al = align(gt_one(time="2026-01-01T09:00:00"), [tl_event("e1", "person enters the shop", ["O1"], ts="2026-01-01T13:00:00")])
    assert al.matches[0]["cls"] == "full"


def test_time_separates_repeated_occurrences():
    gt = GroundTruth(case_id="T", people=[Person(person_id="P1", name="Asha")], events=[
        Event(event_id=g, description="door opens", participants=[Participant(person_id="P1")],
              evidence=[EvidenceRef(evidence_id="E1")], time=TimeSpec(point=t))
        for g, t in (("g1", "2026-01-01T09:00:00"), ("g2", "2026-01-01T10:00:00"))])
    al = align(gt, [tl_event("q1", "door opens", ["O1"], ts="2026-01-01T10:01:00"),
                    tl_event("q2", "door opens", ["O2"], ts="2026-01-01T09:02:00")])
    assert {(m["pred"], m["gt"]) for m in al.matches} == {("q1", "g2"), ("q2", "g1")}


def test_duplicates_and_over_segments_are_separated():
    al = align(gt_one(), [tl_event("e1", "person enters the shop", ["O1"]),
                          tl_event("e2", "person enters the shop", ["O2"]),            # the same again
                          tl_event("e3", "person enters the shop through door", ["O3"])])  # another part of it
    assert [d["pred"] for d in al.duplicates] == ["e2"] and [o["pred"] for o in al.over_segments] == ["e3"]


def test_unsupported_and_allegations_as_fact():
    events = [tl_event("e1", "a completely different thing", []),
              tl_event("e2", "another unrelated matter", ["O1"], fir_only=True)]    # FIR claim presented as observed
    al = align(gt_one(), events)
    assert sorted(al.unsupported) == ["e1", "e2"]


def test_reviewed_decisions_are_bound_to_prediction_ground_truth_and_config(tmp_path):
    ev = tl_event("e1", "something vaguely similar shop", ["O1"])
    fp = align_events.pred_events({"events": [ev]}, OBS, {"ENT_1": "P1"}, None)["e1"].fp
    good = {"kind": "event", "pred": fp, "gt": "g1", "decision": "full", "gt_version": "v1", "config": CFG["_hash"]}
    old = {**good, "gt_version": "v0"}
    path = tmp_path / "r.json"
    path.write_text(json.dumps([good, old]))
    r = Reviews(str(path), "v1", CFG["_hash"])
    al = align(gt_one(), [ev], r)
    assert al.matches[0]["cls"] == "full" and al.matches[0]["forced"]
    assert len(r.stale) == 1 and r.stale[0]["gt_version"] == "v0"
    changed = tl_event("e1", "something vaguely similar shop, edited", ["O1"])     # the prediction changed
    r2 = Reviews(str(path), "v1", CFG["_hash"])
    align(gt_one(), [changed], r2)
    assert r2.unused({fingerprint("other")}) and not r2.applied


def test_grounding_checks_quotes_and_log_records(tmp_path):
    (tmp_path / "doc.txt").write_text("Statement of Ravi Kumar: I saw the van at 9 pm near the gate.")
    (tmp_path / "log.csv").write_text("time,device,event\n2026-01-01 09:03:41,LOCK_1,OPEN\n")
    (tmp_path / "case_manifest.json").write_text(json.dumps({"case_id": "T", "evidence": [
        {"evidence_id": "E1", "modality": "text", "path": "doc.txt"},
        {"evidence_id": "E2", "modality": "text", "path": "log.csv"}]}))
    ev = grounding.Evidence(str(tmp_path / "case_manifest.json"))
    ok = grounding.check_citation({"evidence_id": "E1", "evidence": "I saw the van at 9 pm", "reported_by": "Ravi Kumar"}, ev, None)
    bad = grounding.check_citation({"evidence_id": "E1", "evidence": "I saw a car at noon"}, ev, None)
    wrong_person = grounding.check_citation({"evidence_id": "E1", "evidence": "I saw the van at 9 pm", "reported_by": "Meena Rao"}, ev, None)
    log = grounding.check_citation({"evidence_id": "E2", "evidence": "2026-01-01 09:03:41,LOCK_1,OPEN", "doc_type": "log",
                                    "time_text": "2026-01-01 09:03:41", "timestamp": "2026-01-01T09:05:41",
                                    "entity": "LOCK_1", "device_id": "LOCK_1"}, ev, None)
    assert ok["correct"] is True and bad["correct"] is False and wrong_person["correct"] is False
    assert log["correct"] is True and log["modality"] == "log"        # matched on the time as written
    missing = grounding.check_citation({"evidence_id": "E9", "evidence": "x"}, ev, None)
    assert missing["exists"] is False


def test_audio_position_comes_from_the_recording_not_the_case_clock(tmp_path, monkeypatch):
    # the pipeline's time_offset counts from the case's reference time; the position in the file is
    # segment_start_offset, or said_at minus the recording's start
    (tmp_path / "a.wav").write_bytes(b"RIFF")
    (tmp_path / "case_manifest.json").write_text(json.dumps({"case_id": "T", "evidence": [
        {"evidence_id": "E1", "modality": "audio", "path": "a.wav", "start_time": "2026-01-02T14:00:00"}]}))
    monkeypatch.setattr(grounding, "_media_duration", lambda p: 60.0)
    ev = grounding.Evidence(str(tmp_path / "case_manifest.json"))
    seg = {"evidence_id": "E1", "audio_file": "a.wav", "reported_by": "SPEAKER_00", "time_offset": 345469,
           "said_at": "2026-01-02T14:00:07", "segment_end_offset": 10.5}
    assert grounding.check_citation(seg, ev, None)["correct"] is True
    assert grounding.check_citation({**seg, "segment_start_offset": 7.0}, ev, None)["correct"] is True
    late = {**seg, "said_at": "2026-01-02T14:05:00", "segment_end_offset": 302.0}
    assert grounding.check_citation(late, ev, None)["why"] == "segment outside the recording"
    off = {**seg, "segment_start_offset": 30.0, "segment_end_offset": 33.0}
    assert grounding.check_citation(off, ev, None)["why"] == "segment time disagrees with the recording start"


def test_a_multi_line_record_is_found_as_one_block(tmp_path):
    (tmp_path / "ticket.txt").write_text("Ticket no.: 1\nRaised: 19/11 by client\nStatus: Assigned\n")
    (tmp_path / "case_manifest.json").write_text(json.dumps({"case_id": "T", "evidence": [
        {"evidence_id": "E1", "modality": "text", "path": "ticket.txt"}]}))
    ev = grounding.Evidence(str(tmp_path / "case_manifest.json"))
    ok = grounding.check_citation({"evidence_id": "E1", "doc_type": "log", "entity": "unknown_person_1@ticket",
                                   "evidence": "Ticket no.: 1\nRaised: 19/11 by client"}, ev, None)
    bad = grounding.check_citation({"evidence_id": "E1", "doc_type": "log", "evidence": "Ticket no.: 2\nRaised: 20/11"}, ev, None)
    assert ok["correct"] is True and bad["correct"] is False


def test_the_real_answer_keys_convert_and_stay_unchanged():
    keys = [ROOT / "cases_design/CASE_ATM_107/answer_keys/CASE_ATM_107_answer_key_with_scoring.json",
            *sorted((ROOT / "scenarios/answer_keys").glob("*.json"))]
    keys = [k for k in keys if k.is_file()]
    if not keys:
        pytest.skip("no answer keys in this checkout")
    before = {k: hashlib.sha256(k.read_bytes()).hexdigest() for k in keys}
    for k in keys:
        gt = load_key(str(k))
        assert gt.events and gt.case_id
        assert set(template(gt)["events"]) == {e.event_id for e in gt.events}
    assert before == {k: hashlib.sha256(k.read_bytes()).hexdigest() for k in keys}


def test_overlay_fields_are_applied_separately(tmp_path):
    key = {"case_id": "T", "people": {"P1": {"name": "Asha", "kind": "person", "role": "witness", "appears_as": {"E1": "a woman"}}},
           "events": [{"event_id": "X1", "who": ["P1"], "event_type": "SEE", "time": "2026-01-01T09:00:00",
                       "what": "Asha sees the van", "evidence": ["E1"]}], "causes": []}
    (tmp_path / "k.json").write_text(json.dumps(key))
    (tmp_path / "o.json").write_text(json.dumps({"case_id": "T", "events": {"X1": {
        "occurred": "yes", "basis": "reported", "reconstructable": "partial", "confirmed": False,
        "time": {"earliest": "2026-01-01T08:55:00", "latest": "2026-01-01T09:05:00"},
        "duration": {"start": "2026-01-01T09:00:00", "end": "2026-01-01T09:02:00"}}}}))
    gt = load_key(str(tmp_path / "k.json"), str(tmp_path / "o.json"))
    e = gt.events[0]
    assert (e.occurred, e.basis, e.reconstructable) == ("yes", "reported", "partial")
    assert e.time.earliest and e.duration.end and gt.source["overlay_sha"]


def _synthetic_db(path):
    con = sqlite3.connect(path)
    con.executescript("""
      CREATE TABLE observations (id INTEGER PRIMARY KEY, case_id TEXT, obs_id TEXT, raw_json TEXT);
      CREATE TABLE round_results (case_id TEXT, round INTEGER, critique_version TEXT, er_version INTEGER,
                                  tl_version TEXT, er_json TEXT, tl_json TEXT, roles_json TEXT, created_at TEXT);
      CREATE TABLE critique_runs (id INTEGER PRIMARY KEY, case_id TEXT, full_json TEXT);
      CREATE TABLE showrunner_runs (id INTEGER PRIMARY KEY, case_id TEXT, full_json TEXT);""")
    con.execute("INSERT INTO observations (case_id, obs_id, raw_json) VALUES ('T', 'O1', ?)",
                (json.dumps({"evidence_id": "E1", "evidence": "x"}),))
    er = {"canonical_entities": [{"entity_id": "ENT_1", "mention_ids": ["M1"], "entity_type": "person"}],
          "identity_graph": {"mentions": [{"mention_id": "M1", "file": "E1", "label": "Asha", "name": "Asha"}]}}
    for rnd, content in ((1, "nothing relevant"), (2, "Asha sees the van")):
        tl = {"timeline_version": f"V{rnd}", "events": [tl_event("E1", content, ["O1"])], "claims_tested": []}
        con.execute("INSERT INTO round_results VALUES ('T', ?, ?, 1, ?, ?, ?, '{}', '')",
                    (rnd, f"C{rnd}", f"V{rnd}", json.dumps(er), json.dumps(tl)))
        con.execute("INSERT INTO critique_runs (case_id, full_json) VALUES ('T', ?)",
                    (json.dumps({"critique_version": f"C{rnd}", "findings": []}),))
    con.execute("INSERT INTO showrunner_runs (case_id, full_json) VALUES ('T', ?)",
                (json.dumps({"final_versions": {"critique": "C2"}, "stop_reason": "done"}),))
    con.commit()
    con.close()


def test_end_to_end_with_the_network_blocked(tmp_path, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("the evaluator tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    key = {"case_id": "T", "people": {"P1": {"name": "Asha", "kind": "person", "role": "witness", "appears_as": {"E1": "Asha"}}},
           "events": [{"event_id": "X1", "who": ["P1"], "event_type": "SEE", "time": "2026-01-01T09:00:00",
                       "what": "Asha sees the van", "evidence": ["E1"]}], "causes": []}
    (tmp_path / "k.json").write_text(json.dumps(key))
    _synthetic_db(tmp_path / "f.db")
    from evaluation.evaluate import evaluate_case
    from evaluation.report import write
    rep, reviews = evaluate_case(str(tmp_path / "k.json"), str(tmp_path / "f.db"), similarity="tokens")
    assert rep["kept_round"] == 2 and rep["meta"]["external_api_calls"] == 0
    assert rep["rounds"][0]["events"]["strict"]["recall"] == 0.0 and rep["final"]["events"]["strict"]["recall"] == 1.0
    assert rep["critique"]["changes"][0]["correction_rate_all"] is not None
    assert rep["rubric"] is None and rep["final"]["causal"]["direction"] is None       # N/A, not 0
    paths = write(rep, str(tmp_path / "out"), reviews)
    assert Path(paths["json"]).is_file() and "Evaluation — T" in Path(paths["markdown"]).read_text(encoding="utf-8")


def test_the_evaluator_imports_nothing_from_the_pipeline():
    import ast
    for f in (ROOT / "evaluation").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for n in names:
                assert n.split(".")[0] not in ("agents", "pipeline", "memory"), f"{f.name} imports {n}"
            if isinstance(node, ast.Attribute) and node.attr == "insert" and getattr(node.value, "attr", "") == "path":
                raise AssertionError(f"{f.name} changes sys.path")
