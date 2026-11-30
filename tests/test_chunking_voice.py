"""Long documents and transcripts are split (nothing silently cut off); voice prints per speaker."""
import pytest

from forensynth.agents.audio import Segment, _line_chunks, run_audio, voice_segments
from forensynth.agents.text import run_text
from forensynth.er.resolver import resolve
from forensynth.textutil import chunk_text
from tests.helpers import make_ctx, sha
from tests.media_fixtures import make_wav
from tests.test_er import card


def test_chunk_text_covers_everything_with_overlap():
    text = "\n".join(f"Line {i}: the witness described what happened at stop {i}." for i in range(400))
    parts = chunk_text(text, 2000, 200)
    assert len(parts) > 5 and all(len(p) <= 2000 for p in parts)
    for i in range(400):                                          # every line survives somewhere
        assert any(f"Line {i}:" in p for p in parts)
    for a, b in zip(parts, parts[1:]):
        assert a[-100:] in b                                      # each part repeats the end of the previous one
    assert all(p.endswith("\n") or p is parts[-1] for p in parts)   # cut at line ends
    assert chunk_text("short", 2000) == ["short"]


def test_long_document_read_in_parts(bundle_factory):
    body = "\n".join(f"Paragraph {i}: nothing of note." for i in range(60))
    doc = ("The man in the red jacket entered the shop.\n" + body +
           "\nThe man in the red jacket ran out of the shop.\n" + body + "\nA car drove away fast.\n")
    root = bundle_factory({"manifest_version": "1", "case_id": "T",
                           "sources": [{"path": "long.txt", "kind": "statement"}]}, {"long.txt": doc})
    h = sha(root, "long.txt")
    enter = {"mention": "the man", "description": "The man entered the shop.",
             "quote": "The man in the red jacket entered the shop."}
    run_out = {"mention": "the man", "description": "The man ran out.", "quote": "The man in the red jacket ran out of the shop."}
    car = {"mention": "unknown", "description": "A car drove away.", "quote": "A car drove away fast."}
    script = {f"text.describe|{h}": {"cards": [enter]}}
    ctx = make_ctx(root, script)
    ctx.cfg.thresholds.chunk_chars, ctx.cfg.thresholds.chunk_overlap_chars = 1200, 150
    n_parts = len(chunk_text(doc, 1200, 150))
    for ci in range(1, n_parts):                                  # later parts: each sees some events
        ctx.llm._script = None
        script[f"text.describe|{h}#c{ci}"] = {"cards": [run_out, enter] if ci == 1 else ([car] if ci == n_parts - 1 else [])}
    (root.parent / f"{root.name}_script.json").write_text(__import__("json").dumps(script), encoding="utf-8")
    out = run_text(ctx, ["S01"])
    descs = [c.description for c in out.cards]
    assert descs.count("The man entered the shop.") == 1           # repeated in an overlap: kept once
    assert "The man ran out." in descs and "A car drove away." in descs   # nothing lost at the end
    assert any(f"from {n_parts} parts" in n for n in out.notes)
    assert len({c.card_id for c in out.cards}) == len(out.cards)


def test_one_failed_part_keeps_the_others(bundle_factory):
    doc = "First event happened here.\n" + "x " * 1500 + "\nLast event happened here.\n"
    root = bundle_factory({"manifest_version": "1", "case_id": "T",
                           "sources": [{"path": "d.txt", "kind": "statement"}]}, {"d.txt": doc})
    h = sha(root, "d.txt")
    ctx = make_ctx(root, {f"text.describe|{h}": {"cards": [
        {"mention": "unknown", "description": "First event.", "quote": "First event happened here."}]}})
    ctx.cfg.thresholds.chunk_chars = 1000
    out = run_text(ctx, ["S01"])
    assert [c.description for c in out.cards] == ["First event."]
    assert any(f.kind == "processing_failure" and "part 2" in f.detail for f in out.findings)


def test_transcript_split_at_whole_lines():
    lines = [f"[{i}.0-{i + 1}.0] SPEAKER_00: sentence number {i} of the call" for i in range(100)]
    parts = _line_chunks("\n".join(lines), 600)
    assert len(parts) > 3
    assert sorted(l for p in parts for l in p.splitlines()) == sorted(lines)   # every line whole, once


def _audio_bundle(bundle_factory, meta=None):
    src = {"path": "call.wav", "kind": "audio", "start_time": "2024-01-15T10:07:10+05:30"}
    if meta:
        src["meta"] = meta
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [src]}, {})
    make_wav(root / "call.wav", seconds=20)
    return root


def test_voice_segments_skip_short_bits():
    segs = [Segment(start=0, end=1.5, speaker="A", text="hi"), Segment(start=2, end=9, speaker="A", text="long"),
            Segment(start=9, end=12, speaker="B", text="other")]
    assert voice_segments(segs, "A", 2.0) == [(2, 9)]


def test_voice_prints_marked_separated_or_not(bundle_factory):
    for meta, expected in ((None, False), ({"speakers": 1}, True)):
        root = _audio_bundle(bundle_factory, meta)
        h = sha(root, "call.wav")
        ctx = make_ctx(root, {f"asr|{h}": {"segments": [{"start": 0, "end": 12, "speaker": "SPEAKER_00",
                                                         "text": "I saw a man run past the shop."}]},
                              f"voice|{h}": {"SPEAKER_00": [0.1, 0.9, 0.2]},
                              f"audio.describe|{h}": {"cards": []}},
                       asr_backend="scripted", voice_backend="scripted")
        out = run_audio(ctx, ["S01"])
        v = out.voices["S01:SPEAKER_00"]
        assert v["embedding"] == [0.1, 0.9, 0.2] and v["diarized"] is expected
        assert any("transcription language en" in n for n in out.notes)   # English by default


def test_unseparated_voices_are_only_weak(bundle_factory, tmp_path):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
        {"path": "a.txt", "kind": "statement"}, {"path": "b.txt", "kind": "statement"}]}, {"a.txt": "a", "b.txt": "b"})
    ctx = make_ctx(root)
    cards = [card("a", "S01", "SPK", {"voice": "S01:SPK"}), card("b", "S02", "SPK", {"voice": "S02:SPK"})]
    long_sep = {"S01:SPK": {"embedding": [1.0, 0.0], "speech_s": 30, "diarized": True},
                "S02:SPK": {"embedding": [0.99, 0.05], "speech_s": 30, "diarized": True}}
    assert resolve(ctx, cards, long_sep, []).links[0].level == "ID2"
    mixed = {k: {**v, "diarized": False} for k, v in long_sep.items()}
    link = resolve(ctx, cards, mixed, []).links[0]
    assert link.level == "ID1" and "not separated" in link.evidence[0].detail
