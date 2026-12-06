"""
The report and the reconstruction describe the round the Showrunner kept (no step backwards), not the last round:
its review notes, its unchecked items and coverage gaps, its claim verdicts, and only the findings that belong to
the events shown. Scripted models only.

    python -m pytest pipeline/test_kept_round_outputs.py
"""
import copy
import logging
import sys
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents"), str(_root / "memory"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import reconstruction_builder as RCB  # noqa: E402
import report_builder as RB  # noqa: E402
import test_report as TR  # noqa: E402


def kept_first():
    """Round 1 kept; round 2 (set aside) has its own notes, unchecked items and a claim verdict."""
    i = TR.inputs()
    c1, c2 = i["critiques"]
    c1 = {**copy.deepcopy(c1), "critique_version": "C1", "not_checked": [], "coverage_gaps": ["claim review: 2 event(s) past the limit"],
          "findings": [{"finding_id": "F-note-1", "about": "story", "severity": "info", "owner": "timeline",
                        "objection": "ROUND ONE NOTE", "target": {}, "fix": {}}],
          "held": [{"about": "claim", "target": {"claim": "C1"}, "case_against": []}]}
    c2 = {**copy.deepcopy(c2), "critique_version": "C2", "not_checked": [{"id": "Q-1"}, {"id": "Q-2"}, {"id": "Q-3"}],
          "coverage_gaps": [],
          "findings": [{"finding_id": "F-note-2", "about": "story", "severity": "info", "owner": "timeline",
                        "objection": "DISCARDED ROUND NOTE", "target": {"events": ["E1"]}, "fix": {}},
                       {"finding_id": "F-claim-C1", "about": "claim", "severity": "warning", "owner": "timeline",
                        "objection": "DISCARDED DISPUTE", "target": {"claim": "C1", "events": ["E1"]}, "fix": {}}],
          "held": []}
    d = {**i["decisions"][-1], "final_versions": {"critique": "C1", "round": 1}}
    return {**i, "critiques": [c1, c2], "decisions": [i["decisions"][0], d]}


def gap_rows(m):
    return [r for b in TR.section(m, "gaps")["blocks"] if b["type"] == "table" for r in b["rows"]]


def test_kept_rounds_finds_the_kept_critique():
    crits = [{"critique_version": "C1"}, {"critique_version": "C2"}, {"critique_version": "C3"}]
    kept, upto = RB.kept_rounds(crits, [{"final_versions": {"critique": "C2"}}])
    assert kept["critique_version"] == "C2" and [c["critique_version"] for c in upto] == ["C1", "C2"]
    last, every = RB.kept_rounds(crits, [{}])                       # no step back: the last round
    assert last["critique_version"] == "C3" and len(every) == 3
    assert RB.kept_rounds([], []) == ({}, [])


def test_the_gaps_come_from_the_kept_round():
    rows = gap_rows(RB.Report("C1", kept_first()).build())
    text = str(rows)
    assert "ROUND ONE NOTE" in text and "DISCARDED ROUND NOTE" not in text
    assert not any(r[0] == "Not reviewed" for r in rows)            # the 3 unchecked items were round 2's
    assert any(r[0] == "Reviewed with part of the evidence" for r in rows)


def test_a_claim_shows_the_kept_rounds_verdict():
    m = RB.Report("C1", kept_first()).build()
    claim = next(b for b in TR.section(m, "fir")["blocks"] if b["type"] == "item" and b["title"].startswith("Claim C1"))
    review = dict(claim["fields"])["Review"]
    assert review.startswith("challenged and confirmed in C1") and "DISCARDED" not in review


def test_a_claims_history_is_kept_beside_its_result():
    i = kept_first()
    i["decisions"][-1]["final_versions"]["critique"] = "C2"         # now round 2 is the kept one
    m = RB.Report("C1", i).build()
    claim = next(b for b in TR.section(m, "fir")["blocks"] if b["type"] == "item" and b["title"].startswith("Claim C1"))
    review = dict(claim["fields"])["Review"]
    assert review.startswith("disputed in C2: DISCARDED DISPUTE") and "earlier: challenged and confirmed in C1" in review


def test_the_reconstruction_leaves_out_set_aside_rounds():
    i = kept_first()
    m = RCB.Reconstruction("C1", i).build()
    said = str([b for e in m["events"] for b in e["badges"]])
    assert "DISCARDED" not in said


def test_an_event_id_from_another_timeline_version_is_not_matched():
    i = kept_first()
    i["decisions"][-1]["final_versions"]["critique"] = "C2"
    i["critiques"][1]["timeline_version"] = "V9"                    # reviewed another version: its E1 is another event
    i["critiques"][1]["findings"][0]["severity"] = "warning"
    m = RCB.Reconstruction("C1", i).build()
    assert "DISCARDED ROUND NOTE" not in str([b for e in m["events"] for b in e["badges"]])
    i["critiques"][1]["timeline_version"] = i["tl"].get("timeline_version")      # the same version: matched
    m = RCB.Reconstruction("C1", i).build()
    e1 = next(e for e in m["events"] if e["id"] == "E1")
    assert any(b["objection"] == "DISCARDED ROUND NOTE" for b in e1["badges"])


def test_times_with_offsets_sort_by_the_moment():
    assert RB.time_key("2026-11-20T10:00:00+05:30") < RB.time_key("2026-11-20T09:00:00+00:00")
    assert RB.time_key("2026-11-20T09:00:00") == "2026-11-20T09:00:00"           # no offset: as written
    assert RB.time_key("not a time") == "not a time"


# ── a fresh intake, and the run's settings ───────────────────────────────────

def test_a_new_intake_clears_the_old_field_records_only_for_that_case():
    import tempfile
    from memory_store import ForenSynthMemory
    mem = ForenSynthMemory(str(Path(tempfile.mkdtemp()) / "m.db"))
    for case in ("CASE_A", "CASE_B"):
        mem.save_case_brief(case, {"event_types": []}, {"claims": []})
        mem.save_extractor_run(case, "text", "old.json", {"observations": []})
        mem.save_trail(case, {"agent": "audio", "steps": [{"n": 1}], "calls": []}, "old")
    mem.reset_field_records("CASE_A")
    assert mem.load_case_brief("CASE_A") is None and mem.load_extractor_runs("CASE_A") == [] and mem.load_trails("CASE_A") == []
    assert mem.load_case_brief("CASE_B") and mem.load_extractor_runs("CASE_B") and mem.load_trails("CASE_B")


def test_the_analysis_reset_also_clears_old_reconstruction_trails():
    import tempfile
    from memory_store import ForenSynthMemory
    mem = ForenSynthMemory(str(Path(tempfile.mkdtemp()) / "m.db"))
    mem.save_trail("C1", {"agent": "reconstruction", "steps": [{"n": 1}], "calls": []}, "old")
    mem.save_trail("C1", {"agent": "text", "steps": [{"n": 1}], "calls": []}, "intake")
    mem.reset_case_results("C1")
    assert [t["agent"] for t in mem.load_trails("C1")] == ["text"]      # this run's intake trail stays


def test_the_report_says_which_settings_the_run_used():
    import execution_profile as EP
    import report_render as RR
    EP.apply("baseline")
    m = RB.Report("C1", kept_first()).build()
    st = m["at_a_glance"]["settings"]
    assert st["profile"] == "baseline" and st["FORENSYNTH_CRITIQUE_BATCH"] == "1"
    assert "batching off" in RR.settings_line(st) and "Settings:" in RR.to_html(m)


def test_the_case_brief_uses_its_routed_model_when_routing_is_cloud(monkeypatch):
    import case_brief_agent as brief
    import graph
    asked = []
    monkeypatch.setattr(brief, "routing_mode", lambda: "cloud")
    monkeypatch.setattr(brief, "make_llm", lambda agent, **kw: asked.append(agent) or type(
        "L", (), {"available": False, "model": "x", "label": "", "unload": lambda self: None,
                  "ask": lambda self, *a, **k: None})())
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    state = {"case_id": "C1", "staging": str(tmp), "db": str(tmp / "m.db"), "local_llm": True,
             "fir_record": {"fir_id": "F1", "case_id": "C1"}, "intake_files": []}
    graph.case_brief_node(state)
    assert asked == ["case_brief"]
