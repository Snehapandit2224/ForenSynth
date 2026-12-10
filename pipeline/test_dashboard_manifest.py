"""
The dashboard API runs a case from its manifest: one case folder (case_manifest.json + the files it lists) is
uploaded with its folder layout, checked, and run with run_case.py --manifest. The result shows the round the
Showrunner kept. No pipeline is started: the subprocess is replaced and only its command is checked.

    python -m pytest pipeline/test_dashboard_manifest.py
"""
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

_root = Path(__file__).parent.parent
for _p in [str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402

MANIFEST = {"case_id": "CASE_T1", "timezone": "+05:30", "evidence": [
    {"evidence_id": "E1", "modality": "fir", "path": "fir.txt"},
    {"evidence_id": "E2", "modality": "text", "path": "text/log.csv"},
    {"evidence_id": "E3", "modality": "video", "path": "video/cam.mp4"}]}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api, "DB_PATH", str(tmp_path / "none.db"))
    ran = []

    def fake_run(cmd, **kw):
        ran.append(cmd)
        return NS(returncode=1, stdout="", stderr="stopped by the test")
    monkeypatch.setattr(api.subprocess, "run", fake_run)
    return NS(c=TestClient(api.app), ran=ran, tmp=tmp_path)


def upload(c, rel, data=b"x", case="CASE_T1", reset=False):
    return c.post(f"/api/upload-case-file?case_id={case}&path={rel}" + ("&reset=true" if reset else ""), content=data)


def upload_case(c, manifest=MANIFEST, skip=()):
    assert upload(c, "case_manifest.json", json.dumps(manifest).encode(), reset=True).status_code == 200
    for e in manifest["evidence"]:
        if e["path"] not in skip:
            assert upload(c, e["path"]).status_code == 200


def run(c, **kw):
    return c.post("/api/run-case", json={"case_id": "CASE_T1", "manifest": True, **kw})


def test_paths_must_stay_inside_the_case_folder(client):
    for bad in ("../x.txt", "..%2Fx.txt", "C:/x.txt", "/etc/x.txt", "a/../../x.txt", "notes.exe"):
        assert upload(client.c, bad).status_code == 400, bad


def test_the_folder_layout_is_kept_and_run_from_the_manifest(client):
    upload_case(client.c)
    folder = api._case_folder("CASE_T1")
    assert (folder / "text" / "log.csv").is_file() and (folder / "video" / "cam.mp4").is_file()
    run(client.c, analyse_video=True)
    cmd = client.ran[-1]
    assert cmd[cmd.index("--manifest") + 1] == str(folder / "case_manifest.json")
    assert cmd[cmd.index("--case") + 1] == "CASE_T1" and "--enable-video" in cmd


def test_video_is_analysed_by_default(client):
    upload_case(client.c)
    run(client.c)                                            # the dashboard has no video switch any more
    assert "--enable-video" in client.ran[-1] and "--no-llm" not in client.ran[-1]


def test_an_api_caller_can_still_skip_video(client):
    upload_case(client.c)
    run(client.c, analyse_video=False)
    assert "--enable-video" not in client.ran[-1]


def test_the_dashboard_has_one_cases_card_and_no_run_switches():
    page = (_root / "forensynth_dashboard.html").read_text(encoding="utf-8")
    for gone in ('id="drop_obs"', 'id="drop_manifest"', 'id="analyseVideo"', 'id="llmToggle"',
                 'id="noLlmToggle"', 'id="maxLoops"'):
        assert gone not in page, gone
    for card in ("drop_case", "drop_fir", "drop_text", "drop_audio", "drop_video"):
        assert f'id="{card}"' in page, card
    assert "analyse_video: true" in page and "no_llm: false" in page


def test_a_new_upload_clears_the_old_folder(client):
    upload_case(client.c)
    upload(client.c, "text/old_extra.txt")
    upload_case(client.c)                                    # the first file resets the folder
    assert not (api._case_folder("CASE_T1") / "text" / "old_extra.txt").exists()


def test_a_missing_listed_file_stops_the_run(client):
    upload_case(client.c, skip=("video/cam.mp4",))
    r = run(client.c)
    assert r.status_code == 400 and "video/cam.mp4" in r.json()["detail"] and not client.ran


def test_the_manifest_case_id_must_match(client):
    upload_case(client.c, manifest={**MANIFEST, "case_id": "OTHER"})
    r = run(client.c)
    assert r.status_code == 400 and "OTHER" in r.json()["detail"] and not client.ran


def test_a_manifest_run_takes_no_other_evidence(client):
    upload_case(client.c)
    client.c.post("/api/upload?case_id=CASE_T1&kind=text&filename=extra.txt", content=b"x")
    r = run(client.c, text_files=["extra.txt"])
    assert r.status_code == 400 and "only the files the manifest lists" in r.json()["detail"]


def test_the_result_shows_the_kept_round(tmp_path, monkeypatch):
    db = tmp_path / "f.db"
    monkeypatch.setattr(api, "DB_PATH", str(db))
    con = sqlite3.connect(db)
    for t in ("er_runs", "timeline_runs", "critique_runs", "showrunner_runs"):
        con.execute(f"CREATE TABLE {t} (id INTEGER PRIMARY KEY, case_id TEXT, full_json TEXT)")
    con.execute("CREATE TABLE round_results (case_id TEXT, critique_version TEXT, er_json TEXT, tl_json TEXT)")
    con.execute("INSERT INTO er_runs (case_id, full_json) VALUES ('C', ?)", (json.dumps({"canonical_entities": []}),))
    for v in ("V1", "V2"):
        con.execute("INSERT INTO timeline_runs (case_id, full_json) VALUES ('C', ?)",
                    (json.dumps({"timeline_version": v, "events": [{"event_id": f"E-{v}"}]}),))
    for cv in ("C1", "C2"):
        con.execute("INSERT INTO critique_runs (case_id, full_json) VALUES ('C', ?)",
                    (json.dumps({"critique_version": cv, "findings": [{"about": cv, "severity": "warning",
                                                                       "objection": cv, "owner": "timeline"}]}),))
        con.execute("INSERT INTO round_results VALUES ('C', ?, ?, ?)",
                    (cv, json.dumps({"canonical_entities": []}),
                     json.dumps({"timeline_version": "V" + cv[1], "events": [{"event_id": f"E-V{cv[1]}"}]})))
    con.execute("INSERT INTO showrunner_runs (case_id, full_json) VALUES ('C', ?)",
                (json.dumps({"action": "finish", "status": "PARTIAL", "final_versions": {"critique": "C1"}}),))
    con.commit()
    con.close()
    r = api._build_result("C", {}, False)
    assert [e["event_id"] for e in r["timeline_events"]] == ["E-V1"]       # round 1's, not the last timeline
    assert [i["check"] for i in r["issues"]] == ["C1"]


def test_the_ground_truth_reaches_the_server_only_after_the_run():
    page = (_root / "forensynth_dashboard.html").read_text(encoding="utf-8")
    run_at = page.index("fetch('/api/run-case'")
    assert page.index("kind=ground_truth") > run_at and page.index("fetch('/api/evaluate'") > run_at
    body = page[run_at:page.index("});", run_at)]
    assert "ground_truth" not in body                       # never passed to the pipeline run
    assert "jobs.push(['ground_truth'" not in page          # never uploaded with the evidence


def test_evaluate_scores_a_finished_run_from_the_database(tmp_path, monkeypatch):
    sys.path.insert(0, str(_root))
    from evaluation.tests.test_alignment_and_pipeline import _synthetic_db
    import evaluation.evaluate as EV
    from evaluation.common import Similarity
    monkeypatch.setattr(EV, "Similarity", lambda backend, model: Similarity("tokens"))   # no model load in tests
    db = tmp_path / "f.db"
    _synthetic_db(db)
    monkeypatch.setattr(api, "DB_PATH", str(db))
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api, "_root", tmp_path)
    key = {"case_id": "T", "people": {"P1": {"name": "Asha", "kind": "person", "role": "witness", "appears_as": {"E1": "Asha"}}},
           "events": [{"event_id": "X1", "who": ["P1"], "event_type": "SEE", "time": "2026-01-01T09:00:00",
                       "what": "Asha sees the van", "evidence": ["E1"]}], "causes": []}
    c = TestClient(api.app)
    assert c.post("/api/upload?case_id=T&kind=ground_truth&filename=T_answer_key.json",
                  content=json.dumps(key).encode()).status_code == 200
    r = c.post("/api/evaluate", json={"case_id": "T", "ground_truth_file": "T_answer_key.json"})
    assert r.status_code == 200, r.text
    scores = {s["metric"]: s["value"] for s in r.json()["scores"]}
    assert scores["Event recall (strict)"] == 1.0 and scores["Kept round / rounds"] == "2 / 2"
    assert (tmp_path / "output" / "evaluation" / "T_eval.json").is_file()
    assert r.json()["links"]["pdf"] == "output/evaluation/T_eval.pdf"
    assert (tmp_path / "output" / "evaluation" / "T_eval.pdf").read_bytes()[:4] == b"%PDF"
    wrong = c.post("/api/evaluate", json={"case_id": "OTHER", "ground_truth_file": "T_answer_key.json"})
    assert wrong.status_code in (400, 404)


def test_a_rerun_clears_old_versions_but_keeps_the_saved_answers(tmp_path):
    from steps import clear_case_outputs
    (tmp_path / "timelines").mkdir()
    for n in ("CASE_X_timeline_V1.json", "CASE_X_timeline_V2.json", "CASE_X_timeline_cache.json"):
        (tmp_path / "timelines" / n).write_text("{}")
    assert clear_case_outputs(tmp_path, "CASE_X") == 2
    assert [p.name for p in (tmp_path / "timelines").iterdir()] == ["CASE_X_timeline_cache.json"]


def test_a_blank_variable_never_hides_a_key_in_env_file(tmp_path, monkeypatch):
    import llm_client
    env = tmp_path / ".env"
    env.write_text("FS_TEST_KEY_A=from-file-a\nFS_TEST_KEY_B=from-file-b\nFS_TEST_KEY_C=from-file-c\n")
    monkeypatch.setenv("FS_TEST_KEY_A", "")                 # blank in the shell: the file fills it
    monkeypatch.setenv("FS_TEST_KEY_B", "from-shell")       # set in the shell: the shell wins
    monkeypatch.delenv("FS_TEST_KEY_C", raising=False)      # absent: left to load_dotenv
    assert llm_client.fill_from_env_file(env) == ["FS_TEST_KEY_A"]
    import os
    assert os.environ["FS_TEST_KEY_A"] == "from-file-a" and os.environ["FS_TEST_KEY_B"] == "from-shell"
    assert "FS_TEST_KEY_C" not in os.environ


def test_a_model_run_names_a_field_agent_without_its_key(monkeypatch):
    import run_case
    monkeypatch.setenv("GROQ_FIR_API_KEY", "x" * 20)
    monkeypatch.setenv("GROQ_TEXT_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.delenv("GROQ_AUDIO_API_KEY", raising=False)
    got = run_case.missing_field_keys({"fir": "f.txt", "text": ["a.txt"], "audio_manifest": ["m.json"], "video": None})
    assert [a for a, _ in got] == ["text", "audio"]
    assert run_case.missing_field_keys({"fir": "f.txt"}) == []


def test_the_whole_console_is_saved_with_keys_masked(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_root", tmp_path)
    secret = "gsk_" + "s" * 40
    proc = NS(returncode=0, stdout=f"line 1\nkey={secret}\n", stderr="the video agent failed (exit 1)\n")
    path = api._save_console("CASE_X", proc, {"GROQ_TEXT_API_KEY": secret, "PATH": "C:/x"})
    text = path.read_text(encoding="utf-8")
    assert path.name == "CASE_X_console.log" and "the video agent failed" in text
    assert secret not in text and "[redacted]" in text


def test_a_run_that_lost_video_or_a_model_says_so(tmp_path, monkeypatch):
    db = tmp_path / "f.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE observations (case_id TEXT, modality TEXT)")
    conn.execute("CREATE TABLE reasoning_trails (case_id TEXT, agent TEXT, steps_json TEXT)")
    conn.executemany("INSERT INTO observations VALUES ('C', ?)", [("text",), ("audio",)])
    conn.execute("INSERT INTO reasoning_trails VALUES ('C', 'text', '[{\"why\": \"not read by an LLM (none available)\"}]')")
    conn.execute("INSERT INTO reasoning_trails VALUES ('C', 'fir', '[{\"item\": \"the LLM gave no answer: only labelled\"}]')")
    conn.commit(); conn.close()
    monkeypatch.setattr(api, "DB_PATH", str(db))
    manifest = {"evidence": [{"modality": m} for m in ("fir", "text", "audio", "video")]}
    w = " | ".join(api._run_warnings("C", True, manifest, False))
    assert "video agent produced no observation" in w and "FIR agent ran without its model" in w
    assert "Text agent ran without its model" in w and "Audio agent did not read" in w
    assert api._run_warnings("C", True, manifest, True) == [w.split(" | ")[0]]      # a no-LLM run: only the video


def test_progress_reports_the_stages_written_since_the_run_began(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_root", tmp_path)
    out = tmp_path / "output"
    for d in ("er", "critiques", "showrunner", "timelines"):
        (out / d).mkdir(parents=True)
    old = out / "er" / "C_er_v1_output.json"; old.write_text("{}")
    import os, time
    os.utime(old, (time.time() - 100, time.time() - 100))          # an earlier run's file
    c = TestClient(api.app)
    since = c.get("/api/progress?case_id=C").json()["now"]
    (out / "timelines" / "C_timeline_V1.json").write_text("{}")
    (out / "timelines" / "C_timeline_V1_graph.json").write_text("{}")
    (out / "timelines" / "C_timeline_cache.json").write_text("{}")
    (out / "critiques" / "C_critique_C1.json").write_text("{}")
    (out / "showrunner" / "C_showrunner_C1.json").write_text(json.dumps({"action": "re_run_timeline"}))
    p = c.get(f"/api/progress?case_id=C&since={since - 1}").json()
    assert set(p["stages"]) == {"timeline", "critique", "showrunner"}       # not the old ER file, not cache/graph
    assert p["stages"]["timeline"]["count"] == 1 and p["decision"] == "re_run_timeline"
    assert c.get("/api/progress?case_id=../x").status_code == 400


def test_an_earlier_video_result_is_reused_only_when_asked_and_only_for_its_case(tmp_path, monkeypatch):
    from fastapi import HTTPException
    manifest = {"evidence": [{"evidence_id": "E2", "modality": "video"}, {"evidence_id": "E3", "modality": "video"},
                             {"evidence_id": "E1", "modality": "text"}]}
    f = tmp_path / "C_video_obs_only.json"
    f.write_text(json.dumps({"case_id": "C", "observations": [{"evidence_id": "E2"}, {"evidence_id": "E3"}]}))
    monkeypatch.delenv("FORENSYNTH_REUSE_VIDEO_OBS", raising=False)
    assert api._reused_video_obs("C", manifest) is None                     # off by default
    monkeypatch.setenv("FORENSYNTH_REUSE_VIDEO_OBS", str(f))
    assert api._reused_video_obs("C", manifest) == f.resolve()
    for case, man in (("OTHER", manifest), ("C", {"evidence": [{"evidence_id": "E2", "modality": "video"}]})):
        with pytest.raises(HTTPException):
            api._reused_video_obs(case, man)                                # another case, or clips it doesn't list
