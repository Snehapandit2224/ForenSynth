"""Timeline: the double exit in three recorder versions, claims, attribution, order flags."""
from datetime import datetime, timedelta

import pytest

from forensynth import times
from forensynth.er.resolver import ERResult, resolve
from forensynth.models import (Card, Entity, Event, EventParticipant, ExtractorInfo, Grounding, IdentityLink,
                               Participant, TimeRange)
from forensynth.schemas import load_library
from forensynth.timeline.build import _attribute, build_timeline
from tests.helpers import make_ctx
from tests.media_fixtures import make_video

IST = times.tzinfo_for("Asia/Kolkata")
SCHEMA = load_library()["atm_tamper@1"]


def at(h, m, s):
    return datetime(2024, 1, 15, h, m, s, tzinfo=IST)


def vcard(cid, sid, rec, t0, t1, etype, mention="P1", participants=(), basis="observed", act="asserted"):
    return Card(card_id=cid, source_id=sid, mention=mention, description=f"{mention} {etype}", event_type=etype,
                event_time=TimeRange(lo=t0, hi=t1, basis="clock_overlay", recorder_id=rec), basis=basis,
                speech_act=act, participants=[Participant(mention=p, part="present") for p in participants],
                grounding=Grounding(frames_s=[1.0]), extractor=ExtractorInfo(agent="test"))


def _ctx(bundle_factory, rec_a="camA", rec_b="camB", ref_network=True):
    recs = [{"id": "camA", "kind": "dvr", "sync": "network" if ref_network else "unknown"},
            {"id": "camB", "kind": "dvr"}]
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "recorders": recs, "sources": [
        {"path": "a.mp4", "kind": "video", "recorder_id": rec_a, "location_id": None},
        {"path": "b.mp4", "kind": "video", "recorder_id": rec_b}]}, {})
    make_video(root / "a.mp4", seconds=1, shade=30)
    make_video(root / "b.mp4", seconds=1, shade=120)
    return make_ctx(root)


def _run(ctx, cards):
    er = resolve(ctx, cards, {}, [])
    return build_timeline(ctx, cards, er, SCHEMA, [])


def test_double_exit_shared_recorder_is_a_contradiction(bundle_factory):
    ctx = _ctx(bundle_factory, rec_b="camA")
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit"),
             vcard("b1", "S02", "camA", at(10, 5, 49), at(10, 5, 51), "exit")]
    tl = _run(ctx, cards)
    assert any(f.kind == "time_clash" for f in tl.findings)
    assert len([e for e in tl.events if e.event_type == "exit"]) == 2          # two exits stay two events
    assert not tl.unresolved


def test_double_exit_separate_recorders_one_shared_event_is_unresolved(bundle_factory):
    ctx = _ctx(bundle_factory)
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit"),
             vcard("b1", "S02", "camB", at(10, 5, 49), at(10, 5, 51), "exit")]
    tl = _run(ctx, cards)
    assert tl.unresolved and "single shared event" in tl.unresolved_reason
    assert len(tl.hypotheses) >= 2 and tl.hypotheses[0].depends_on_suggested
    assert tl.review_questions and len(tl.review_questions[0].options) >= 2
    camb = next(o for o in tl.offsets if o.recorder_id == "camB")
    assert camb.status == "suggested" and camb.lo <= -30 <= camb.hi < 0    # runs ~30 s ahead (+-tau)
    assert any(f.kind == "unresolved_explanations" for f in tl.findings)


def test_double_exit_two_shared_events_is_one_exit(bundle_factory):
    ctx = _ctx(bundle_factory)
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit"),
             vcard("b1", "S02", "camB", at(10, 5, 49), at(10, 5, 51), "exit"),
             vcard("a2", "S01", "camA", at(10, 4, 7), at(10, 4, 9), "enter"),
             vcard("b2", "S02", "camB", at(10, 4, 37), at(10, 4, 39), "enter")]
    tl = _run(ctx, cards)
    assert not tl.unresolved
    assert len([e for e in tl.events if e.event_type == "exit"]) == 1
    camb = next(o for o in tl.offsets if o.recorder_id == "camB")
    assert camb.status == "established" and -38 <= camb.lo <= -30 <= camb.hi <= -22   # +-tau
    exit_ev = next(e for e in tl.events if e.event_type == "exit")
    assert exit_ev.level == "E5" and exit_ev.start[0] >= at(10, 5, 19) - timedelta(seconds=2)


def test_gross_clock_error_is_flagged_not_dropped(bundle_factory):
    """A camera 12 hours off (AM/PM) is far beyond a DVR's allowed offset, so the pair cannot be
    one moment, but the whole-hours gap is reported as a possible clock error."""
    ctx = _ctx(bundle_factory)
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit"),
             vcard("b1", "S02", "camB", at(22, 5, 20), at(22, 5, 22), "exit")]
    tl = _run(ctx, cards)
    f = next(f for f in tl.findings if f.kind == "possible_clock_error")
    assert f.evidence_ids == ["a1", "b1"] and "12 hours" in f.detail
    assert len([e for e in tl.events if e.event_type == "exit"]) == 2      # not joined: a person decides


def test_unrelated_gap_is_not_flagged(bundle_factory):
    ctx = _ctx(bundle_factory)
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit"),
             vcard("b1", "S02", "camB", at(13, 18, 0), at(13, 18, 2), "exit")]
    tl = _run(ctx, cards)
    assert not [f for f in tl.findings if f.kind in ("possible_clock_error", "time_clash")]


def test_expected_order_never_creates_edges_but_flags_gaps(bundle_factory):
    ctx = _ctx(bundle_factory)
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit"),
             vcard("a2", "S01", "camA", at(10, 4, 7), at(10, 4, 9), "enter")]
    tl = _run(ctx, cards)
    assert not [e for e in tl.edges if e.kind in ("causal", "expected_before")]
    assert any(f.kind == "missing_expected_step" for f in tl.findings)


def test_claim_about_witnesses_only_unresolved_when_others_merely_in_view(bundle_factory):
    ctx = _ctx(bundle_factory)
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit", participants=["P2"]),
             vcard("b1", "S02", "camB", at(10, 6, 0), at(10, 6, 1), "observe", mention="someone",
                   act="claim_about_witnesses", basis="reported")]
    tl = _run(ctx, cards)
    claim = next(c for c in tl.claims if c.card_id == "b1")
    assert claim.status == "unresolved"                    # in view is not a witness (see test_lookout.py)
    assert "no source says any of them was a witness" in claim.detail


def test_solver_ablation_uses_raw_times(bundle_factory):
    ctx = _ctx(bundle_factory)
    ctx.cfg.ablation["solver"] = False
    cards = [vcard("a1", "S01", "camA", at(10, 5, 19), at(10, 5, 21), "exit"),
             vcard("b1", "S02", "camB", at(10, 5, 49), at(10, 5, 51), "exit")]
    tl = _run(ctx, cards)
    assert not tl.unresolved and len(tl.events) == 2 and not tl.links


def test_attribution_is_inferred_never_identity():
    t = at(10, 4, 0)
    ent = Entity(entity_id="ent001", type="person", mentions=["S01:P1", "S02:P1"], label="Person A")
    er = ERResult(entities=[ent], links=[IdentityLink(a="S01:P1", b="S02:P1", level="ID2", status="accepted")],
                  mention_entity={"S01:P1": "ent001", "S02:P1": "ent001"})
    inside = Event(event_id="E1", event_type="enter", card_ids=["x"], location_id="booth",
                   participants=[EventParticipant(entity_id="ent001", part="actor", identity_level="ID2")],
                   start=(t, t), end=(t + timedelta(seconds=90), t + timedelta(seconds=90)))
    log = Event(event_id="E2", event_type="tamper_device", card_ids=["y"], location_id="booth", basis="observed",
                participants=[EventParticipant(entity_id="ent009", part="actor", identity_level="ID0")],
                start=(t + timedelta(seconds=20), t + timedelta(seconds=20)),
                end=(t + timedelta(seconds=30), t + timedelta(seconds=30)))
    _attribute([inside, log], er)
    assert log.attributions and log.attributions[0].entity_id == "ent001" and log.attributions[0].level == "E2"
    assert all(p.entity_id != "ent001" for p in log.participants)        # not merged into identity
