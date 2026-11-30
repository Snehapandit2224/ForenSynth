"""Video agent: the ported tool loop, its tools, and whole-case fallback between video models."""
import json
from datetime import datetime

import pytest

from forensynth import times
from forensynth.agents.video import ClipTools, run_video
from forensynth.config import LLMConfig
from forensynth.llm import LLMClient
from tests.helpers import make_ctx, sha
from tests.media_fixtures import make_video

IST = times.tzinfo_for("Asia/Kolkata")
LOOK = {"headwear": "pink cap", "top": "grey hoodie"}


def final(mention="P1", text="P1 came out of the booth.", readings=()):
    return {"overlay_readings": list(readings), "people": [{"label": "P1", "appearance": LOOK}],
            "cards": [{"mention": mention, "description": text, "start_s": 1.0, "end_s": 2.0}],
            "max_people_visible": 1}


@pytest.fixture
def two_clips(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "recorders": [{"id": "dvr", "kind": "dvr"}],
                           "sources": [{"path": "a.mp4", "kind": "video", "recorder_id": "dvr"},
                                       {"path": "b.mp4", "kind": "video", "recorder_id": "dvr"}]}, {})
    make_video(root / "a.mp4", seconds=5, shade=40)
    make_video(root / "b.mp4", seconds=5, shade=130)
    return root


def _write(path, script):
    path.write_text(json.dumps(script), encoding="utf-8")
    return str(path)


def test_tool_loop_reads_clock_then_answers(two_clips):
    h = sha(two_clips, "a.mp4")
    readings = [{"t": 0.0, "text": "2024-01-15 10:05:20"}, {"t": 4.0, "text": "2024-01-15 10:05:24"}]
    ctx = make_ctx(two_clips, {
        f"video.describe|{h}": {"tool": "overlay", "args": {"corner": "top-left", "times": [0, 4]}},
        f"video.describe|{h}#1": {"tool": "check_clock", "args": {"readings": readings}},
        f"video.describe|{h}#2": {"final": final(readings=readings)}}, video_max_steps=4)
    out = run_video(ctx, ["S01"])
    card = next(c for c in out.cards if c.source_id == "S01")
    assert card.event_time.basis == "clock_overlay"
    assert card.event_time.lo == datetime(2024, 1, 15, 10, 5, 20, tzinfo=IST)
    steps = [n for n in out.notes if n.startswith("S01 step")]
    assert "overlay" in steps[0] and "CONSISTENT" in steps[1]


def test_invalid_final_is_returned_with_errors(two_clips):
    h = sha(two_clips, "a.mp4")
    ctx = make_ctx(two_clips, {f"video.describe|{h}": final(mention="P7"),           # P7 is not a person
                               f"video.describe|{h}#1": final()}, video_max_steps=3)
    out = run_video(ctx, ["S01"])
    assert any(c.source_id == "S01" for c in out.cards)
    assert any("answered after 2 call(s)" in n for n in out.notes)


def test_last_step_must_answer(two_clips):
    h = sha(two_clips, "a.mp4")
    ctx = make_ctx(two_clips, {f"video.describe|{h}": {"tool": "frames", "args": {"times": [1]}},
                               f"video.describe|{h}#1": {"tool": "frames", "args": {"times": [2]}}},
                   video_max_steps=2)
    out = run_video(ctx, ["S01"])
    assert not [c for c in out.cards if c.source_id == "S01"]
    assert any(f.kind == "processing_failure" for f in out.findings)


def test_tools_on_a_real_clip(two_clips):
    tools = ClipTools(two_clips / "a.mp4", 5.0, "Asia/Kolkata")
    text, imgs = tools.run("overlay", {"corner": "top-right", "times": [0, 2, 4]})
    assert len(imgs) == 3 and all(i[:2] == b"\xff\xd8" for i in imgs)
    assert len(tools.run("crop", {"t": 1, "box": [0.2, 0.2, 0.3, 0.3]})[1]) == 1
    assert len(tools.run("rewatch", {"start": 1, "end": 3, "fps": 8})[1]) == 8
    t, imgs = tools.run("enhance", {"t": 2})
    assert len(imgs) == 2 and "original" in t
    ok = tools.run("check_clock", {"readings": [{"t": 0, "text": "2024-01-15 10:00:00"},
                                                {"t": 4, "text": "2024-01-15 10:00:04"}]})[0]
    bad = tools.run("check_clock", {"readings": [{"t": 0, "text": "2024-01-15 10:00:00"},
                                                 {"t": 4, "text": "2024-01-15 10:01:30"}]})[0]
    assert ok.startswith("CONSISTENT") and bad.startswith("INCONSISTENT")
    assert "problems" in tools.run("validate", {"draft": final(mention="P9")})[0]
    assert tools.run("validate", {"draft": final()})[0] == "draft OK"
    assert tools.run("no_such_tool", {})[0].startswith("unknown tool")


def test_whole_case_falls_back_when_main_model_fails(two_clips, tmp_path):
    ha, hb = sha(two_clips, "a.mp4"), sha(two_clips, "b.mp4")
    main = _write(tmp_path / "main.json", {f"video.describe|{ha}": final(text="main model")})       # nothing for clip b
    back = _write(tmp_path / "back.json", {f"video.describe|{ha}": final(text="fallback model"),
                                           f"video.describe|{hb}": final(text="fallback model")})
    ctx = make_ctx(two_clips, None, video_llm=LLMConfig(provider="scripted", script_path=main),
                   video_fallback_llm=LLMConfig(provider="scripted", script_path=back))
    ctx.video_llm, ctx.video_fallback_llm = LLMClient(ctx.cfg.video_llm), LLMClient(ctx.cfg.video_fallback_llm)
    out = run_video(ctx, ["S01", "S02"])
    assert {c.description for c in out.cards} == {"fallback model"}          # clip a re-read too: one model per case
    assert len(out.cards) == 2 and ctx.video_switched
    assert any(f.kind == "model_fallback" for f in out.findings)
    assert ctx.active_video_llm() is ctx.video_fallback_llm


def test_no_fallback_in_evaluation_runs(two_clips, tmp_path):
    ha = sha(two_clips, "a.mp4")
    main = _write(tmp_path / "main.json", {f"video.describe|{ha}": final()})
    back = _write(tmp_path / "back.json", {})
    ctx = make_ctx(two_clips, None, video_llm=LLMConfig(provider="scripted", script_path=main),
                   video_fallback_llm=LLMConfig(provider="scripted", script_path=back), video_fallback="off")
    ctx.video_llm, ctx.video_fallback_llm = LLMClient(ctx.cfg.video_llm), LLMClient(ctx.cfg.video_fallback_llm)
    out = run_video(ctx, ["S01", "S02"])
    assert not ctx.video_switched
    fail = next(f for f in out.findings if f.kind == "processing_failure")
    assert "fallback off" in fail.detail


def test_low_quality_clip_is_flagged(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T",
                           "sources": [{"path": "dark.mp4", "kind": "video"}]}, {})
    make_video(root / "dark.mp4", seconds=3, shade=5)                      # nearly black footage
    ctx = make_ctx(root, {f"video.describe|{sha(root, 'dark.mp4')}": final()})
    out = run_video(ctx, ["S01"])
    assert "low_quality" in out.cards[0].flags
    assert any("low" in n and "quality" in n for n in out.notes)


def test_default_video_model_is_the_main_one(two_clips):
    ctx = make_ctx(two_clips, {})
    assert ctx.active_video_llm() is ctx.llm and ctx.video_fallback_llm is None
