"""Times, the data model, evidence levels and the manifest loader."""
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from forensynth import levels, times
from forensynth.manifest import load_bundle
from forensynth.models import (Absent, Card, Constraint, ExtractorInfo, Finding, Grounding, Source,
                               TimeRange)

IST = times.tzinfo_for("Asia/Kolkata")


# ---------------------------------------------------------------- times

@pytest.mark.parametrize("text,expected", [
    ("2024-01-15T10:05:20+05:30", datetime(2024, 1, 15, 10, 5, 20, tzinfo=IST)),
    ("2024-01-15 10:05:20", datetime(2024, 1, 15, 10, 5, 20, tzinfo=IST)),
    ("2024-01-15T04:35:20Z", datetime(2024, 1, 15, 4, 35, 20, tzinfo=timezone.utc)),
    ("15/01/2024 10:05", datetime(2024, 1, 15, 10, 5, tzinfo=IST)),
    ("15/01/2024 9:40 pm", datetime(2024, 1, 15, 21, 40, tzinfo=IST)),
])
def test_parse_formats(text, expected):
    assert times.parse_datetime(text) == expected


def test_not_a_timestamp():
    assert times.parse_datetime("around ten") is None


def test_meridiem():
    dt = datetime(2024, 1, 15, 9, 40, tzinfo=IST)
    assert times.fix_meridiem(dt, "9:40 pm").hour == 21
    assert times.fix_meridiem(datetime(2024, 1, 15, 21, 0, tzinfo=IST), "9 in the morning").hour == 9


def test_ambiguous_dates():
    assert times.ambiguous_dates("05/01/2024")
    assert not times.ambiguous_dates("15/01/2024")


def test_midnight_date_candidates():
    window = (datetime(2024, 1, 15, 23, 30, tzinfo=IST), datetime(2024, 1, 16, 0, 30, tzinfo=IST))
    days = {c.date().day for c in times.date_candidates((23, 50, 0), window, IST)}
    assert days == {15}
    both = times.date_candidates((0, 10, 0), window, IST)
    assert [c.date().day for c in both] == [16]


# ---------------------------------------------------------------- models

def _card(card_id, source_id, basis="observed", pass_="A", **kw):
    return Card(card_id=card_id, source_id=source_id, mention="P1", description="x", basis=basis,
                grounding=Grounding(quote="x"), extractor=ExtractorInfo(agent="test"), **{"pass": pass_}, **kw)


def _source(sid, informant=None, depends_on=()):
    return Source(source_id=sid, path=f"{sid}.txt", kind="statement", sha256="0" * 64, size_bytes=1,
                  recorder_id="R", informant_id=informant or sid, depends_on=list(depends_on))


def test_card_needs_grounding():
    with pytest.raises(ValidationError):
        Grounding()


def test_time_range_must_be_ordered_and_aware():
    now = datetime(2024, 1, 15, 10, tzinfo=IST)
    with pytest.raises(ValidationError):
        TimeRange(lo=now, hi=now - timedelta(seconds=1), basis="explicit", recorder_id="R")
    with pytest.raises(ValidationError):
        TimeRange(lo=now.replace(tzinfo=None), hi=now.replace(tzinfo=None), basis="explicit", recorder_id="R")


def test_invalid_card_rejected():
    with pytest.raises(ValidationError):
        Card.model_validate({"card_id": "c1", "source_id": "S1", "mention": "P1"})


def test_constraint_never_targets_events():
    with pytest.raises(ValidationError):
        Constraint(kind="must_not_merge", targets=["event:E1", "event:E2"], origin="checker")


def test_finding_must_cite_evidence():
    with pytest.raises(ValidationError):
        Finding(finding_id="f", kind="k", severity="minor", evidence_ids=[], detail="d", raised_by="t")


# ---------------------------------------------------------------- levels

def test_two_independent_observers_is_e5():
    srcs = {"S1": _source("S1"), "S2": _source("S2")}
    lvl, inf, _ = levels.event_level([_card("a", "S1"), _card("b", "S2")], srcs)
    assert lvl == "E5" and inf == ["S1", "S2"]


def test_same_informant_counts_once():
    srcs = {"S1": _source("S1", informant="kamala"), "S2": _source("S2", informant="kamala")}
    lvl, inf, _ = levels.event_level([_card("a", "S1"), _card("b", "S2")], srcs)
    assert lvl == "E4" and inf == ["kamala"]


def test_dependent_source_adds_nothing():
    srcs = {"S1": _source("S1"), "S2": _source("S2", depends_on=["S1"])}
    lvl, _, _ = levels.event_level([_card("a", "S1"), _card("b", "S2")], srcs)
    assert lvl == "E4"


def test_prompted_only_drops_and_never_e5():
    srcs = {"S1": _source("S1"), "S2": _source("S2")}
    lvl, _, prompted = levels.event_level([_card("a", "S1", pass_="B"), _card("b", "S2", pass_="B")], srcs)
    assert lvl == "E3" and prompted


def test_claim_only_is_e1_and_reports():
    srcs = {"S1": _source("S1"), "S2": _source("S2")}
    assert levels.event_level([_card("a", "S1", basis="claimed")], srcs)[0] == "E1"
    assert levels.event_level([_card("a", "S1", basis="reported")], srcs)[0] == "E2"
    assert levels.event_level([_card("a", "S1", basis="reported"), _card("b", "S2", basis="reported")],
                              srcs)[0] == "E3"


def test_absent_answers_do_not_support_an_event():
    srcs = {"S1": _source("S1")}
    card = _card("a", "S1", pass_="B", absent=Absent(item="pink cap", answer="absent", coverage_ok=True))
    assert levels.event_level([card], srcs)[0] == "E1"


def test_fit_only_lowers_one():
    srcs = {"S1": _source("S1"), "S2": _source("S2")}
    assert levels.event_level([_card("a", "S1"), _card("b", "S2")], srcs, fit_only=True)[0] == "E4"


def test_statement_never_overstates_identity():
    s = levels.statement("left the booth", "E5", "Person A", "ID1")
    assert s.startswith("a person (possibly Person A, ID1)")
    assert levels.statement("left", "E4", "Person A", "ID2").startswith("Person A")


# ---------------------------------------------------------------- manifest

def test_minimal_bundle_loads_with_fallback_notes(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T1",
                           "sources": [{"path": "a.txt", "kind": "email"}]}, {"a.txt": "hello"})
    b = load_bundle(root)
    assert b.sources[0].id == "S01"
    assert "R_S01" in b.recorders and not b.recorders["R_S01"].known
    joined = " ".join(b.notes)
    for phrase in ("timezone not supplied", "recorder not supplied", "informant not supplied",
                   "custody fields not supplied", "locations not supplied", "no first report"):
        assert phrase in joined


def test_missing_file_is_an_error(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T1",
                           "sources": [{"path": "missing.txt", "kind": "email"}]}, {})
    with pytest.raises(FileNotFoundError):
        load_bundle(root)


def test_path_must_stay_inside_bundle(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T1",
                           "sources": [{"path": "../x.txt", "kind": "email"}]}, {})
    with pytest.raises(ValidationError):
        load_bundle(root)


def test_unknown_manifest_version(bundle_factory):
    root = bundle_factory({"manifest_version": "9", "case_id": "T1",
                           "sources": [{"path": "a.txt", "kind": "email"}]}, {"a.txt": "x"})
    with pytest.raises(ValidationError):
        load_bundle(root)


def test_reference_recorder_and_bounds(bundle_factory):
    root = bundle_factory({
        "manifest_version": "1", "case_id": "T1",
        "recorders": [{"id": "atm", "kind": "terminal", "sync": "network"},
                      {"id": "dvr1", "kind": "dvr"}],
        "sources": [{"path": "log.txt", "kind": "machine_log", "recorder_id": "atm"},
                    {"path": "a.txt", "kind": "email", "recorder_id": "dvr1"}]},
        {"log.txt": "x", "a.txt": "y"})
    b = load_bundle(root)
    assert b.recorders["atm"].is_reference and b.recorders["atm"].max_abs_offset == 2.0
    assert b.recorders["dvr1"].max_abs_offset == 3600.0


def test_unknown_depends_on_rejected(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T1",
                           "sources": [{"path": "a.txt", "kind": "email", "id": "A", "depends_on": ["B"]}]},
                          {"a.txt": "x"})
    with pytest.raises(ValidationError):
        load_bundle(root)
