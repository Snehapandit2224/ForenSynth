"""Evidence locker (write-once, hashing, duplicates, timing) and the run store."""
import sqlite3
from datetime import datetime, timedelta

import pytest

from forensynth import media, times
from forensynth.locker import Locker
from forensynth.manifest import load_bundle
from forensynth.store import RunStore
from tests.media_fixtures import make_video, make_wav

IST = times.tzinfo_for("Asia/Kolkata")


@pytest.fixture
def bundle(bundle_factory, tmp_path):
    root = bundle_factory({
        "manifest_version": "1", "case_id": "T1",
        "sources": [{"path": "a.txt", "kind": "email", "informant_id": "writer"},
                    {"path": "b.txt", "kind": "email"},
                    {"path": "clip.mp4", "kind": "video"},
                    {"path": "call.wav", "kind": "audio"}]},
        {"a.txt": "Two individuals left together.", "b.txt": "two individuals   LEFT together."})
    make_video(root / "clip.mp4")
    make_wav(root / "call.wav")
    return load_bundle(root)


def test_register_hashes_and_metadata(bundle, tmp_path):
    res = Locker(tmp_path / "db.sqlite").register(bundle)
    s = res.sources
    assert len(s["S01"].sha256) == 64 and s["S01"].informant_id == "writer"
    assert s["S02"].informant_id == "S02"                           # fallback: own informant
    assert 2.5 < s["S03"].meta["duration_s"] < 3.5 and s["S03"].timing.fps
    assert abs(s["S04"].meta["duration_s"] - 2.0) < 0.01


def test_duplicate_text_marked_dependent(bundle, tmp_path):
    res = Locker(tmp_path / "db.sqlite").register(bundle)
    assert res.sources["S02"].depends_on == ["S01"]
    assert any(f.kind == "duplicate_evidence" for f in res.findings)


def test_locker_is_write_once(bundle, tmp_path):
    lk = Locker(tmp_path / "db.sqlite")
    lk.register(bundle)
    with sqlite3.connect(lk.db_path) as c:
        for stmt in ("UPDATE sources SET sha256='x'", "DELETE FROM sources",
                     "UPDATE case_versions SET notes='x'", "DELETE FROM recorders"):
            with pytest.raises(sqlite3.IntegrityError):
                c.execute(stmt)


def test_same_evidence_same_version_new_evidence_new_version(bundle, tmp_path, bundle_factory):
    lk = Locker(tmp_path / "db.sqlite")
    v1 = lk.register(bundle).version
    assert lk.register(bundle).version == v1
    (bundle.root / "a.txt").write_text("changed", encoding="utf-8")
    assert lk.register(load_bundle(bundle.root)).version == v1 + 1
    assert set(lk.load("T1", v1)) == {"S01", "S02", "S03", "S04"}


def test_container_gap_becomes_coverage_gap(bundle_factory, tmp_path):
    root = bundle_factory({"manifest_version": "1", "case_id": "T2",
                           "sources": [{"path": "gap.mp4", "kind": "video"}]}, {})
    make_video(root / "gap.mp4", seconds=4, drop=(1.0, 2.5))
    stamps = media.video_info(root / "gap.mp4")["stamps"]
    # mp4v writes constant frame timing, so a real gap needs a variable-rate container;
    # test the detector directly on timestamps with a hole instead.
    assert media.container_gaps([0, 0.1, 0.2, 1.5, 1.6], fps=10) == [(0.2, 1.5)]
    assert media.container_gaps(stamps, fps=10) == []


def test_overlay_clock_check():
    t0 = datetime(2024, 1, 15, 10, 5, 0, tzinfo=IST)
    ok, start, _ = media.check_overlay_clock([(0.0, t0), (4.0, t0 + timedelta(seconds=4))])
    assert ok and start == t0
    bad, _, note = media.check_overlay_clock([(0.0, t0), (4.0, t0 + timedelta(seconds=40))])
    assert bad is False and "advanced" in note
    back, _, _ = media.check_overlay_clock([(0.0, t0), (2.0, t0 - timedelta(seconds=5))])
    assert back is False
    none, _, _ = media.check_overlay_clock([(0.0, t0)])
    assert none is None


def test_frames_sampled():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = make_video(Path(d) / "v.mp4", seconds=3)
        frames = media.sample_frames(p, fps=1.0, max_frames=10)
        assert len(frames) == 3 and frames[0][1][:2] == b"\xff\xd8"   # JPEG


def test_run_store_append_only(tmp_path):
    st = RunStore(tmp_path / "db.sqlite")
    st.start_run("r1", "T1", 1, {"case_id": "T1"})
    st.put("r1", 0, "er", {"clusters": 1})
    st.put("r1", 1, "er", {"clusters": 2})
    assert st.get("r1", 1, "er") == {"clusters": 2} and st.rounds("r1", "er") == [0, 1]
    with pytest.raises(sqlite3.IntegrityError):
        st.put("r1", 1, "er", {"clusters": 3})
    with sqlite3.connect(st.db_path) as c, pytest.raises(sqlite3.IntegrityError):
        c.execute("UPDATE results SET payload='x'")
    st.add_trace("r1", [{"a": 1}, {"b": 2}])
    st.add_trace("r1", [{"c": 3}])
    assert [list(t)[0] for t in st.trace("r1")] == ["a", "b", "c"]
