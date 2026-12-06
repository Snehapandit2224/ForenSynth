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


def test_video_is_analysed_only_when_asked(client):
    upload_case(client.c)
    run(client.c, analyse_video=False)
    assert "--enable-video" not in client.ran[-1]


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
