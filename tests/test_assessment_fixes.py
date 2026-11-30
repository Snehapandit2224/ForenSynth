"""Fixes from the practical assessment: re-look scope, first-report claim matching, activity-based
frames, overlay OCR cross-check, compatible event types, reserved budget, batched short documents."""
import json
from datetime import datetime
from types import SimpleNamespace

import pytest
import yaml

from forensynth import media, times
from forensynth.agents.case_brief import run_case_brief
from forensynth.agents.checklist import run_checklist
from forensynth.agents.text import run_text
from forensynth.agents.video import run_video
from forensynth.config import LLMConfig
from forensynth.er.resolver import resolve
from forensynth.llm import client as client_mod
from forensynth.llm.client import BudgetExhausted, LLMClient
from forensynth.models import Card, ExtractorInfo, Grounding, TimeRange
from forensynth.schemas import SCHEMA_DIR, load_library
from forensynth.textutil import quote_overlap
from forensynth.timeline.build import build_timeline
from tests.helpers import make_ctx, sha
from tests.media_fixtures import make_video
from tests.test_agents import FIR, _brief_reply, _video_reply
from tests.test_batching import _Resp

IST = times.tzinfo_for("Asia/Kolkata")
SCHEMA = load_library()["atm_tamper@1"]


# ---------------------------------------------------------------- re-look asks one source one question
@pytest.fixture
def two_cam_bundle(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T",
                           "sources": [{"path": "fir.txt", "kind": "first_report"},
                                       {"path": "a.mp4", "kind": "video"}, {"path": "b.mp4", "kind": "video"}]},
                          {"fir.txt": FIR})
    make_video(root / "a.mp4", seconds=3, shade=40)
    make_video(root / "b.mp4", seconds=3, shade=140)
    return root


def test_relook_asks_only_the_target_and_never_reuses_card_ids(two_cam_bundle):
    ha, hb = sha(two_cam_bundle, "a.mp4"), sha(two_cam_bundle, "b.mp4")
    ctx = make_ctx(two_cam_bundle, {
        "case_brief|*": _brief_reply(), f"video.describe|{ha}": _video_reply([]), f"video.describe|{hb}": _video_reply([]),
        f"checklist|{ha}": {"answers": [{"item": "second person", "answer": "absent", "frames_s": [1.0]}]},
        f"checklist|{hb}": {"answers": [{"item": "second person", "answer": "absent", "frames_s": [1.0]},
                                        {"item": "a bag", "answer": "absent", "frames_s": [2.0]}]}})
    ctx.brief, _ = run_case_brief(ctx)
    cards = run_video(ctx, ["S02", "S03"]).cards
    first = run_checklist(ctx, cards, {})
    cards += first.cards
    calls = ctx.llm.calls_made
    again = run_checklist(ctx, cards, {}, only={"S03": ["a bag"]})
    assert {c.source_id for c in again.cards} == {"S03"}                  # S02 not asked again
    assert [c.absent.item for c in again.cards] == ["a bag"]
    ids = [c.card_id for c in cards + again.cards]
    assert len(ids) == len(set(ids))                                     # numbering continues
    assert ctx.llm.calls_made - calls <= 1
    assert "a bag" not in ctx.brief.watch_lists["video"]                 # the case's watch-list is unchanged


# ---------------------------------------------------------------- first-report claims matched by quote overlap
def _card(cid, sid, quote, etype="enter", basis="claimed", rec="human"):
    t = datetime(2024, 1, 15, 10, 5, tzinfo=IST)
    return Card(card_id=cid, source_id=sid, mention="a man in a pink cap", description=quote, event_type=etype,
                basis=basis, identity_cues={}, event_time=TimeRange(lo=t, hi=t, basis="explicit", recorder_id=rec),
                grounding=Grounding(quote=quote), extractor=ExtractorInfo(agent="test"))


def test_quote_overlap_handles_multi_sentence_claims():
    claim = "The machine logged a reader fault. A man in a pink cap went inside and came out quickly."
    assert quote_overlap(claim, "A man in a pink cap went inside") == 100
    assert quote_overlap(claim, "a man in a pink cap went in side") >= 90       # small differences tolerated
    assert quote_overlap(claim, "Two persons have reported what they saw.") < 90
    assert quote_overlap("ok", "ok then") == 0                                   # too short to match


def test_first_report_claim_found_when_its_quote_spans_sentences(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
        {"path": "fir.txt", "kind": "first_report"}, {"path": "s.txt", "kind": "statement"}]},
        {"fir.txt": FIR, "s.txt": "s"})
    ctx = make_ctx(root)
    cards = [_card("f1", "S01", "A man, in a pink cap, went inside"),     # the model added commas
             _card("s1", "S02", "A man in a pink cap went into the booth", basis="reported")]
    cards[1].mention = cards[0].mention
    er = resolve(ctx, cards, {}, [])
    brief = SimpleNamespace(first_report_ids=["S01"], claims_to_test=[SimpleNamespace(
        claim="a man went in", source_id="S01",
        quote="The machine logged a reader fault. A man in a pink cap went inside and came out quickly.")])
    tl = build_timeline(ctx, cards, er, SCHEMA, [], brief=brief)
    fr = next(c for c in tl.claims if c.claim_id == "FR1")
    assert fr.card_id == "f1"                                            # the old 30-character prefix missed it


# ---------------------------------------------------------------- frames where the picture changes
def test_activity_times_keep_even_coverage_and_follow_change():
    profile = [(float(t), 0.0) for t in range(0, 601, 1)]
    profile[100] = (100.0, 50.0)
    profile[105] = (105.0, 45.0)                                         # same burst (< 600/32 s apart): one slot
    profile[520] = (520.0, 40.0)
    ts = media.activity_times(profile, 600.0, 16)
    assert ts[0] == 0.0 and ts[-1] == 600.0 and 300.0 in ts              # the evenly spread third is always there
    assert 100.0 in ts and 520.0 in ts and 105.0 not in ts
    assert ts == media.activity_times(profile, 600.0, 16)                # deterministic


def test_sample_frames_activity_mode_on_a_real_clip(tmp_path):
    clip = make_video(tmp_path / "c.mp4", seconds=12, fps=10)
    even = media.sample_frames(clip, 1.0, 5)
    act = media.sample_frames(clip, 1.0, 5, mode="activity")
    assert 2 <= len(act) <= 5 and len(act) <= len(even) + 1
    short = media.sample_frames(clip, 1.0, 50, mode="activity")         # enough slots: every sampled frame
    assert [t for t, _ in short] == [t for t, _ in media.sample_frames(clip, 1.0, 50)]


# ---------------------------------------------------------------- overlay clock: model vs OCR
@pytest.fixture
def one_clip(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "recorders": [{"id": "dvr", "kind": "dvr"}],
                           "sources": [{"path": "a.mp4", "kind": "video", "recorder_id": "dvr"}]}, {})
    make_video(root / "a.mp4", seconds=5, shade=40)
    return root


def _final():
    return {"final": {"overlay_readings": [{"t": 0.0, "text": "2024-01-15 10:05:20"},
                                           {"t": 4.0, "text": "2024-01-15 10:05:24"}],
                      "people": [{"label": "P1", "appearance": {"top": "grey hoodie"}}],
                      "cards": [{"mention": "P1", "description": "P1 left.", "start_s": 1.0, "end_s": 2.0}],
                      "max_people_visible": 1}}


@pytest.mark.parametrize("ocr,disputed", [({"0.0": "15-01-2024 10:05:20", "4.0": "10:05:24 AM"}, False),
                                          ({"0.0": "15-01-2024 10:05:20", "4.0": "10:06:24"}, True),
                                          ({"0.0": "", "4.0": "#!"}, False)])
def test_ocr_cross_check(one_clip, ocr, disputed):
    h = sha(one_clip, "a.mp4")
    ctx = make_ctx(one_clip, {f"video.describe|{h}": _final(), f"ocr|{h}": ocr}, ocr_backend="scripted")
    out = run_video(ctx, ["S01"])
    card = out.cards[0]
    assert any(f.kind == "overlay_reading_disputed" for f in out.findings) == disputed
    assert (card.event_time is None or card.event_time.basis != "clock_overlay") == disputed
    assert any("OCR cross-check" in n for n in out.notes)


def test_clock_seconds_reads_12h_and_24h():
    assert media.clock_seconds("CAM1 15/01/2024 10:05:20") == 36320
    assert media.clock_seconds("10:05:20 PM") == 22 * 3600 + 320
    assert media.clock_seconds("12:00:05 AM") == 5
    assert media.clock_seconds("no clock") is None


# ---------------------------------------------------------------- compatible event types
def test_exit_and_flee_from_two_sources_can_be_one_moment(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "recorders": [{"id": "cam", "kind": "dvr", "sync": "network"}],
                           "sources": [{"path": "a.mp4", "kind": "video", "recorder_id": "cam"},
                                       {"path": "b.mp4", "kind": "video", "recorder_id": "cam"}]}, {})
    make_video(root / "a.mp4", seconds=1, shade=30)
    make_video(root / "b.mp4", seconds=1, shade=120)
    ctx = make_ctx(root)
    a = _card("a1", "S01", "x", etype="exit", basis="observed", rec="cam")
    b = _card("b1", "S02", "y", etype="flee", basis="observed", rec="cam")
    for c in (a, b):
        c.grounding = Grounding(frames_s=[1.0])
    er = resolve(ctx, [a, b], {}, [])
    tl = build_timeline(ctx, [a, b], er, SCHEMA, [])
    ev = [e for e in tl.events if "a1" in e.card_ids]
    assert ev and "b1" in ev[0].card_ids and ev[0].event_type == "exit"   # one event; commonest, then by name
    assert SCHEMA.compatible("flee", "exit") and not SCHEMA.compatible("enter", "exit")


def test_schema_rejects_unknown_compatible_type(tmp_path):
    bad = yaml.safe_load((SCHEMA_DIR / "atm_tamper@1.yaml").read_text(encoding="utf-8"))
    bad["compatible_types"] = [["exit", "teleport"]]
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_library(tmp_path)


# ---------------------------------------------------------------- calls reserved for the reasoning stages
class _FakeCards:
    def __init__(self, cards_for=lambda key: []):
        self.calls, self.cards_for = [], cards_for

    def __call__(self, url, **kw):
        import re
        user = kw["json"]["messages"][1]["content"]
        self.calls.append(user)
        keys = re.findall(r"^\d+\. \[key=([^\]]+)\]", user, flags=re.M)
        body = {"answers": [{"key": k, "cards": self.cards_for(k)} for k in keys]} if keys else {"cards": [], "labels": {}}
        return _Resp({"choices": [{"message": {"content": json.dumps(body)}}]})


def test_field_agents_cannot_spend_the_reserved_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(client_mod.requests, "post", _FakeCards())
    c = LLMClient(LLMConfig(provider="groq", cache_dir=str(tmp_path), budget_calls=4, reserve_calls=2, rpm=0, tpm=0))
    c.call("text.describe", "v", "s", "doc 1")
    c.call("text.describe", "v", "s", "doc 2")
    with pytest.raises(BudgetExhausted, match="kept for the reasoning stages"):
        c.call("text.describe", "v", "s", "doc 3")
    c.call("label", "v", "s", "labels")                                  # reasoning stages still run
    video = LLMClient(LLMConfig(provider="groq", cache_dir=str(tmp_path), budget_calls=2, reserve_calls=2,
                                rpm=0, tpm=0), reasoning=False)
    video.call("video.describe", "v", "s", "clip 1")                     # a separate video client keeps its budget
    video.call("video.describe", "v", "s", "clip 2")


# ---------------------------------------------------------------- short documents batched
SMS = ["From: +91 98765 43210\nDate: 15/01/2024 10:20:00\n\nSaw two men run from the booth.",
       "From: +91 91234 56789\nDate: 15/01/2024 10:21:00\n\nAre you safe? Call me.",
       "From: +91 99887 76655\nDate: 15/01/2024 10:22:00\n\nPolice are here now."]


def test_short_documents_read_several_to_a_call(bundle_factory, tmp_path, monkeypatch):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
        {"path": f"m{i}.txt", "kind": "sms"} for i in range(3)]}, {f"m{i}.txt": t for i, t in enumerate(SMS)})
    first = sha(root, "m0.txt")
    fake = _FakeCards(lambda key: [{"mention": "the sender", "description": "Two men ran from the booth.",
                                    "quote": "Saw two men run from the booth."}] if key == first else [])
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(client_mod.requests, "post", fake)
    ctx = make_ctx(root)
    ctx.llm = LLMClient(LLMConfig(provider="groq", cache_dir=str(tmp_path / "c"), budget_calls=50, rpm=0, tpm=0))
    out = run_text(ctx, ["S01", "S02", "S03"])
    assert len(fake.calls) == 1                                          # three messages, one call
    assert [c.source_id for c in out.cards] == ["S01"]                   # cards land on their own document
    assert out.cards[0].extractor.call_hash                              # provenance kept per card


def test_a_document_left_out_of_a_batch_is_read_alone(bundle_factory, tmp_path, monkeypatch):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
        {"path": f"m{i}.txt", "kind": "sms"} for i in range(3)]}, {f"m{i}.txt": t for i, t in enumerate(SMS)})
    skip = sha(root, "m2.txt")

    class Dropping(_FakeCards):
        def __call__(self, url, **kw):
            r = super().__call__(url, **kw)
            body = json.loads(r._payload["choices"][0]["message"]["content"])
            if "answers" in body:
                body["answers"] = [a for a in body["answers"] if a["key"] != skip]
            return _Resp({"choices": [{"message": {"content": json.dumps(body)}}]})
    fake = Dropping()
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(client_mod.requests, "post", fake)
    ctx = make_ctx(root)
    ctx.llm = LLMClient(LLMConfig(provider="groq", cache_dir=str(tmp_path / "c"), budget_calls=50, rpm=0, tpm=0))
    out = run_text(ctx, ["S01", "S02", "S03"])
    assert len(fake.calls) == 2                                          # the batch, then S03 on its own
    assert not [f for f in out.findings if f.kind == "processing_failure"]
