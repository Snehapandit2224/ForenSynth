"""
The interactive reconstruction (agents/reconstruction_builder.py and
reconstruction_render.py): its order, times, evidence, narration and page,
from the other tests' synthetic case. No model; media are made with the
bundled ffmpeg when it is installed, and skipped otherwise.

    python -m pytest pipeline/test_reconstruction.py
"""
import copy
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents"), str(_root / "memory"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import reconstruction_builder as RB  # noqa: E402
import reconstruction_render as RR  # noqa: E402
import test_critique as TC  # noqa: E402


def inputs(**extra):
    er, tl, roles = TC.results()
    obs = copy.deepcopy(TC.OBS)
    for o in obs:
        if o["obs_id"] == "O2":
            o["timestamp"] = "2026-11-20T09:02:10"           # the same time as O1
    return {"observations": obs, "er": er, "tl": tl, "roles": roles, "critiques": [], "decisions": [], **extra}


def model(llm=None, manifest=None, media=None, **extra):
    return RB.Reconstruction("C1", inputs(**extra), manifest, media, llm).build()


def item(m, oid):
    return next(x for x in m["sequence"] if x["id"] == oid)


# ── order and time ───────────────────────────────────────────────────────────

def test_the_order_is_the_final_timelines_and_nothing_is_retimed():
    m = model()
    tl_order = [e["event_id"] for e in inputs()["tl"]["events"]]
    seen = list(dict.fromkeys(x["event"] for x in m["sequence"]))
    assert seen == tl_order                                     # events in the timeline's order
    obs = {o["obs_id"]: o for o in inputs()["observations"]}
    for x in m["sequence"]:
        if x["time"]["kind"] == "point":
            assert x["time"]["t"] == obs[x["id"]]["timestamp"]  # the corrected time, as the system gave it
    assert len(m["sequence"]) == len(obs)


def test_identical_times_stay_identical_and_separate():
    m = model()
    assert item(m, "O1")["time"]["t"] == item(m, "O2")["time"]["t"] and item(m, "O1")["id"] != item(m, "O2")["id"]


def test_windows_and_unknown_times_are_never_made_into_points():
    m = model()
    assert item(m, "O5")["time"] == {"kind": "window", "from": "2026-11-20T08:30:00", "to": "2026-11-20T09:30:00"}
    assert item(m, "O7")["time"] == {"kind": "none"}
    assert RB.time_of({"not_after": "2026-11-20T10:00:00"}) == {"kind": "window", "from": None, "to": "2026-11-20T10:00:00",
                                                               "one_sided": True}


# ── narration ────────────────────────────────────────────────────────────────

def test_the_narration_keeps_alleged_reported_and_uncertain_apart():
    m = model()
    assert "allegation in the complaint" in item(m, "O5")["narration"]
    assert "second-hand: Meena told it" in item(m, "O7")["narration"] and "time is not known" in item(m, "O7")["narration"]
    assert "2026-11-20 08:30:00" in item(m, "O5")["narration"] and "T08:30" not in item(m, "O5")["narration"]
    assert all(x["narration_by"] == "code" for x in m["sequence"])


class Words:
    available, model, label = True, "scripted", "reconstruction"

    def __init__(self, write):
        self.write = write

    def ask(self, system, user, max_tokens=0, schema=None):
        return {"items": [{"id": k, "text": self.write(v)} for k, v in re.findall(r"^(O\d+): (.*)$", user, re.M)]}


def test_the_ai_may_reword_but_never_lose_uncertainty_invent_or_accuse():
    m = model(Words(lambda v: v.replace("It is", "This is")))
    assert m["narration_by_llm"] == len(m["sequence"])
    m = model(Words(lambda v: v.replace("allegation", "fact").replace("second-hand", "direct")))
    assert item(m, "O5")["narration_by"] == "code" and item(m, "O7")["narration_by"] == "code"
    m = model(Words(lambda v: "The thief ran away with the loot from the bank vault quickly."))
    assert m["narration_by_llm"] == 0


# ── evidence ─────────────────────────────────────────────────────────────────

def test_missing_media_is_said_and_never_breaks_the_page():
    m = model()
    assert all(x["evidence"].get("missing") for x in m["sequence"])
    page = RR.to_html(m)
    assert "evidence file is not available" in json.dumps(m) and "http://" not in page and "https://" not in page


def test_real_video_and_audio_become_viewing_copies_with_the_moment():
    ff = RB.ffmpeg_exe()
    if not ff:
        return                                   # no ffmpeg here: covered by the copy-only test below
    d = Path(tempfile.mkdtemp())
    (d / "video").mkdir()
    (d / "audio").mkdir()
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=5:duration=20",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "video" / "cam.mkv")], check=True)
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=3", str(d / "audio" / "a.wav")], check=True)
    (d / "m.json").write_text(json.dumps({"case_id": "C1", "evidence": [
        {"evidence_id": "E1", "modality": "video", "path": "video/cam.mkv", "sha256": "ab" * 32},
        {"evidence_id": "E2", "modality": "audio", "path": "audio/a.wav"}]}), encoding="utf-8")
    obs = inputs()["observations"]
    for o in obs:
        if o["obs_id"] == "O1":
            o.update(clip_start_sec=12, clip_end_sec=15)
        if o["obs_id"] == "O2":
            o.update(segment_start_offset=0.5, segment_end_offset=2.0)
    m = RB.Reconstruction("C1", {**inputs(), "observations": obs}, d / "m.json", RB.Media(d / "out" / "C1_reconstruction_media"), None).build()
    v, a = item(m, "O1")["evidence"], item(m, "O2")["evidence"]
    assert v["src"].endswith(".mp4") and v["how"] == "converted to H.264" and v["start"] == 12 and v["end"] == 15
    assert v["poster"] and (d / "out" / v["poster"]).exists() and v["sha256"] == "ab" * 32
    assert a["src"].endswith(".wav") and a["start"] == 0.5 and a["end"] == 2.0
    again = RB.Reconstruction("C1", {**inputs(), "observations": obs}, d / "m.json", RB.Media(d / "out" / "C1_reconstruction_media"), None).build()
    assert item(again, "O1")["evidence"]["how"] == "converted to H.264"        # made once, reused, still says how


def test_without_ffmpeg_videos_are_copied_and_the_page_says_so():
    d = Path(tempfile.mkdtemp())
    (d / "v.mp4").write_bytes(b"not really a video")
    media = RB.Media(d / "media")
    media.ff, media.notes = None, ["ffmpeg was not found"]
    out = media.video("E1", d / "v.mp4", "cd" * 32)
    assert out["how"] == "copy" and (d / "media" / Path(out["src"]).name).exists() and media.still("O1", d / "v.mp4", 1, "cd" * 32) is None


def test_text_shows_its_exact_words_and_the_whole_document():
    d = Path(tempfile.mkdtemp())
    (d / "msg.txt").write_text("[20/11/2026, 09:03] Ravi: done\nmore lines", encoding="utf-8")
    (d / "m.json").write_text(json.dumps({"case_id": "C1", "evidence": [{"evidence_id": "E4", "modality": "text", "path": "msg.txt"}]}),
                              encoding="utf-8")
    ev = item(model(manifest=d / "m.json"), "O3")["evidence"]
    assert ev["excerpt"] == "quote O3" and "more lines" in ev["full_text"] and not ev.get("missing")


def test_provenance_shows_only_what_is_known():
    rows = dict(item(model(), "O5")["details"])
    assert rows["Observation"] == "O5" and "Corrected time" not in rows and rows["Time window"].startswith("2026-11-20T08:30")
    assert all(v not in ("", None) for v in rows.values())


# ── the page ─────────────────────────────────────────────────────────────────

def test_the_page_is_self_contained_and_its_script_is_valid():
    page = RR.to_html(model())
    assert "<script>" in page and 'id="data"' in page and "Previous" in page and "Next" in page
    assert not re.search(r'(?:src|href)="https?://', page) and "autoplay" not in page
    js = re.findall(r"<script>(.*?)</script>", page, re.S)[-1]
    node = shutil.which("node")
    if node:
        f = Path(tempfile.mkdtemp()) / "page.js"
        f.write_text(js, encoding="utf-8")
        assert subprocess.run([node, "--check", str(f)], capture_output=True).returncode == 0


def test_no_and_one_observation_still_work():
    empty = RB.Reconstruction("C1", {"observations": [], "tl": {"events": []}}, None, None, None).build()
    assert empty["sequence"] == [] and empty["range"] is None and "no observations to show" in RR.to_html(empty)
    one = model(tl={**inputs()["tl"], "events": inputs()["tl"]["events"][:1]})
    assert len(one["sequence"]) >= 1 and RR.to_html(one)


def test_the_review_shows_on_its_events():
    crit = TC._run(TC.Script({"cause": ("wrong", "strong")}))
    m = model(critiques=[crit])
    assert any(b["about"] == "cause" for e in m["events"] for b in e["badges"])


def test_it_is_filed_and_wired_into_the_pipeline():
    from memory_store import ForenSynthMemory
    import graph
    mem = ForenSynthMemory(str(Path(tempfile.mkdtemp()) / "m.db"))
    mem.save_reconstruction("C1", "a.html", "media", {"x": 1})
    assert mem._query_one("SELECT html_path FROM reconstructions WHERE case_id='C1'")["html_path"] == "a.html"
    g = graph.build_graph().get_graph()
    assert "reconstruction" in g.nodes and "scene_video" not in g.nodes


def test_within_an_event_its_observations_go_by_their_own_times():
    tl = copy.deepcopy(inputs()["tl"])
    big = max(tl["events"], key=lambda e: len(e["obs_ids"]))
    big["obs_ids"] = list(reversed(big["obs_ids"]))                   # stored in another order
    m = model(tl=tl)
    times = [x["time"].get("t") or x["time"].get("from") or "9999" for x in m["sequence"] if x["event"] == big["event_id"]]
    assert times == sorted(times) and len(times) > 1



def test_without_a_manifest_the_runs_own_files_are_found():
    d = Path(tempfile.mkdtemp())
    (d / "msg.txt").write_text("[20/11/2026, 09:03] Ravi: done", encoding="utf-8")
    obs = [dict(o, source_doc="msg", evidence_id=None) if o["obs_id"] == "O3" else o for o in inputs()["observations"]]
    m = RB.Reconstruction("C1", {**inputs(), "observations": obs}, None, None, None, [d / "msg.txt"]).build()
    assert "Ravi: done" in item(m, "O3")["evidence"]["full_text"]
