#!/usr/bin/env python3
"""
ForenSynth - Dashboard API
Thin FastAPI layer connecting forensynth_dashboard.html to the real
pipeline. Runs pipeline/run_case.py as a subprocess (same pattern
evaluate_all.py uses), then reads the fresh per-round rows back out of
forensynth.db and reshapes them into the JSON contract the dashboard's
JS (buildMockResult()'s old shape) already renders.

Usage:
    uvicorn pipeline.api:app --reload --port 8000
    then open http://localhost:8000/
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

_root = Path(__file__).resolve().parent.parent

PYTHON    = sys.executable
RUN_CASE  = str(_root / "pipeline" / "run_case.py")
DB_PATH   = str(_root / "forensynth.db")
UPLOAD_DIR = _root / "output" / "_uploads"
AUDIO_AGENT = str(_root / "agents" / "field_agents" / "audio_agent.py")

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
# Evidence the dashboard can upload for one case, by kind -> allowed extensions
EVIDENCE_KINDS = {
    "obs":   {".json"},                          # ready-made obs_only files
    "text":  {".txt", ".md", ".eml", ".json"},   # text_agent.py inputs
    "audio": AUDIO_EXTENSIONS,                   # audio_agent.py
    "video": {".mp4", ".mov", ".webm", ".mkv"},  # video agent (unverified)
    "fir":   {".txt"},                           # fir_agent.py - anchors the case
    "ground_truth": {".json"},                   # the case's ground truth - scored after the run, if given
}
# a case folder: its one case_manifest.json and the files it lists, kept in their folders
MANIFEST_NAME = "case_manifest.json"
CASE_FOLDER_EXTENSIONS = {".json", ".txt", ".md", ".eml", ".csv", ".log"} | AUDIO_EXTENSIONS | EVIDENCE_KINDS["video"]
_SAFE_ID       = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SAFE_FILENAME = re.compile(r"[A-Za-z0-9 ._()-]{1,128}")

TABLES_WITH_CASE_ID = [
    "cases", "observations", "er_runs", "er_canonical", "er_clusters",
    "er_constraints", "timeline_runs", "timeline_events", "timeline_edges",
    "critique_runs", "critique_issues", "showrunner_runs", "pipeline_runs",
]

app = FastAPI(title="ForenSynth Dashboard API")


# ── Static hosting ───────────────────────────────────────────────────────────

@app.get("/")
def index():
    return FileResponse(str(_root / "forensynth_dashboard.html"))


app.mount("/output", StaticFiles(directory=str(_root / "output")), name="output")


# ── Request/response models ──────────────────────────────────────────────────

class RunPipelineRequest(BaseModel):
    obs_data: dict[str, Any]
    no_llm: bool = False


class AudioClip(BaseModel):
    filename: str
    start_time: str          # ISO 8601 wall-clock time the recording starts
    location: str
    source: Optional[str] = None


class ExtractAudioRequest(BaseModel):
    case_id: str
    clips: list[AudioClip]
    language: str = "en"


class RunCaseRequest(BaseModel):
    """One case from any mix of uploaded evidence (see /api/upload)."""
    case_id: str
    obs_files: list[str] = []
    text_files: list[str] = []
    audio: list[AudioClip] = []
    video_files: list[str] = []
    analyse_video: bool = True       # the video agent runs on every clip (the dashboard always sends true)
    fir_file: Optional[str] = None   # the FIR (.txt): anchors the case (time window, people, place)
    ground_truth_file: Optional[str] = None  # the case's ground truth: the run is scored against it
    manifest: bool = False           # the case folder uploaded with /api/upload-case-file: run from its manifest
    no_llm: bool = False


# ── DB helpers ────────────────────────────────────────────────────────────────

def _wipe_case(case_id: str) -> None:
    """Delete any existing DB rows for this case_id so a dashboard re-run is
    genuinely from scratch, not silently resuming a previous run's state."""
    if not os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH)
    for t in TABLES_WITH_CASE_ID:
        try:
            conn.execute(f"DELETE FROM {t} WHERE case_id=?", (case_id,))
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()


def _build_result(case_id: str, obs_data: dict, no_llm: bool) -> dict:
    """Read the real per-round rows for case_id out of forensynth.db and
    reshape them into the JSON contract forensynth_dashboard.html's render
    functions already expect (the shape buildMockResult() used to fake)."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    er_row = conn.execute(
        "SELECT full_json FROM er_runs WHERE case_id=? ORDER BY id DESC LIMIT 1",
        (case_id,),
    ).fetchone()
    tl_row = conn.execute(
        "SELECT full_json FROM timeline_runs WHERE case_id=? ORDER BY id DESC LIMIT 1",
        (case_id,),
    ).fetchone()
    try:
        kept_rows = {r["critique_version"]: r for r in conn.execute(
            "SELECT critique_version, er_json, tl_json FROM round_results WHERE case_id=?", (case_id,))}
    except sqlite3.OperationalError:             # a database from before round snapshots
        kept_rows = {}
    critique_rows = conn.execute(
        "SELECT full_json FROM critique_runs WHERE case_id=? ORDER BY id",
        (case_id,),
    ).fetchall()
    showrunner_rows = conn.execute(
        "SELECT full_json FROM showrunner_runs WHERE case_id=? ORDER BY id",
        (case_id,),
    ).fetchall()
    conn.close()

    if not tl_row or not showrunner_rows:
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline ran but no timeline/showrunner rows were found "
                    f"in the database for {case_id}.",
        )

    er = json.loads(er_row["full_json"]) if er_row else {}
    tl = json.loads(tl_row["full_json"])
    critiques = [json.loads(r["full_json"]) for r in critique_rows]
    showrunners = [json.loads(r["full_json"]) for r in showrunner_rows]

    last_showrunner = showrunners[-1]
    # the final result is the round the Showrunner kept (no step backwards), which need not be the last
    kept = (last_showrunner.get("final_versions") or {}).get("critique")
    if kept in kept_rows:
        er, tl = json.loads(kept_rows[kept]["er_json"]), json.loads(kept_rows[kept]["tl_json"])
    last_critique = next((c for c in critiques if kept and c.get("critique_version") == kept),
                         critiques[-1] if critiques else {})

    er_entities = []
    for ent in er.get("canonical_entities", []):
        # ER outputs one `role` per entity (its older output had a `roles` list)
        roles = ent.get("roles") or []
        er_entities.append({**ent, "role": ent.get("role") or (roles[0] if roles else "unknown")})

    return {
        "case_id":  case_id,
        "template": obs_data.get("template", ""),
        "fir":      obs_data.get("fir", {}),
        "timeline_events": tl.get("events", []),
        "causal_links":    tl.get("causal_links", []),
        "er_entities":      er_entities,
        # the Critique's findings, and the Showrunner's decision and open questions
        "issues":   [{"check": f["about"], "severity": f["severity"], "detail": f["objection"], "owner": f["owner"]}
                     for f in last_critique.get("findings", [])] or last_critique.get("gaps", []),
        "score":    last_critique.get("score", last_critique.get("overall_score", 0)),
        "verdict":  "ACCEPT" if last_showrunner.get("status") == "CLEAR" else "REVISE",
        "action":   last_showrunner.get("action", "finish"),
        "output_case": last_showrunner.get("status") or last_showrunner.get("output_case", "AMBIGUOUS"),
        "open_questions": last_showrunner.get("open_questions", []),
        "iter_log": [{"round": s.get("round"), "action": s.get("action"), "reasoning": s.get("reasoning")} for s in showrunners],
        "loops":    len(showrunners),
        "reasoning": last_showrunner.get("reasoning", ""),
        "llm_used": not no_llm,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/api/run-pipeline")
def run_pipeline(req: RunPipelineRequest):
    case_id = req.obs_data.get("case_id")
    if not case_id:
        raise HTTPException(status_code=400, detail="obs_data.case_id is required")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    input_path = UPLOAD_DIR / f"{case_id}_obs_only.json"
    input_path.write_text(json.dumps(req.obs_data, indent=2), encoding="utf-8")

    _wipe_case(case_id)

    cmd = [PYTHON, RUN_CASE, "--input", str(input_path), "--output", str(_root / "output")]
    if req.no_llm:
        cmd.append("--no-llm")

    child_env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if req.no_llm:
        for _k in ("GROQ_API_KEY", "GROQ_FIR_API_KEY", "GROQ_TEXT_API_KEY", "GROQ_AUDIO_API_KEY", "GROQ_CRITIQUE_API_KEY", "GROQ_CRITIQUE_BACKUP_API_KEY",
                   "GEMINI_API_KEY", "GEMINI_BRIEF_API_KEY", "GEMINI_ER_API_KEY", "GEMINI_TIMELINE_API_KEY",
                   "GEMINI_ROLES_API_KEY", "GEMINI_VIDEO_API_KEY", "Timeline_Key"):
            child_env[_k] = ""                     # no LLM: no key reaches the child

    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8",
        cwd=str(_root), env=child_env,
    )

    if proc.returncode != 0:
        return JSONResponse(
            status_code=500,
            content={
                "error": f"run_case.py exited with code {proc.returncode}",
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
            },
        )

    result = _build_result(case_id, req.obs_data, req.no_llm)
    return result


def _audio_dir(case_id: str) -> Path:
    if not _SAFE_ID.fullmatch(case_id or ""):
        raise HTTPException(status_code=400, detail="case_id may only contain letters, digits, '_' and '-'")
    return UPLOAD_DIR / "audio" / case_id


@app.post("/api/audio-upload")
async def audio_upload(case_id: str, filename: str, request: Request):
    """Store one raw audio file (request body = file bytes) for a case.
    Raw body rather than multipart so the API needs no extra dependency."""
    name = Path(filename).name
    if Path(name).suffix.lower() not in AUDIO_EXTENSIONS or not _SAFE_FILENAME.fullmatch(name):
        raise HTTPException(status_code=400, detail=f"Unsupported audio file name: {filename}")
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    target_dir = _audio_dir(case_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / name).write_bytes(data)
    return {"filename": name, "bytes": len(data)}


@app.post("/api/extract-audio")
def extract_audio(req: ExtractAudioRequest):
    """Run the Audio Field Agent over a case's uploaded clips and return the
    resulting obs_only JSON - the same shape /api/run-pipeline takes as
    obs_data."""
    audio_dir = _audio_dir(req.case_id)
    if not req.clips:
        raise HTTPException(status_code=400, detail="No audio clips given")

    manifest = []
    for clip in req.clips:
        name = Path(clip.filename).name
        if not (audio_dir / name).is_file():
            raise HTTPException(status_code=400, detail=f"{name} has not been uploaded for {req.case_id}")
        if not clip.start_time.strip() or not clip.location.strip():
            raise HTTPException(status_code=400, detail=f"{name}: start time and location are required")
        manifest.append({
            "path": name,
            "start_time": clip.start_time.strip(),
            "location": clip.location.strip(),
            "source": (clip.source or "").strip() or None,
        })
    manifest_path = audio_dir / "clips.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cmd = [PYTHON, AUDIO_AGENT, "--manifest", str(manifest_path),
           "--case-id", req.case_id, "--output", str(audio_dir),
           "--language", req.language]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8",
        cwd=str(_root), env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"),
    )
    out_path = audio_dir / f"{req.case_id}_obs_only.json"
    if proc.returncode != 0 or not out_path.is_file():
        return JSONResponse(
            status_code=500,
            content={
                "error": f"audio_agent.py exited with code {proc.returncode}",
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
            },
        )

    obs_data = json.loads(out_path.read_text(encoding="utf-8"))
    if not obs_data.get("observations"):
        return JSONResponse(
            status_code=422,
            content={"error": "No speech was transcribed from the uploaded audio."},
        )
    return obs_data


def _case_meta(case_id: str) -> Optional[dict]:
    """{case_id, template, fir} for a case already in the DB, or None."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
    conn.close()
    if not row:
        return None
    meta = dict(row)
    return {
        "case_id": case_id,
        "template": meta.get("template", "") or "",
        "fir": json.loads(meta["fir_json"]) if meta.get("fir_json") else {},
    }


@app.get("/api/case/{case_id}")
def get_case(case_id: str):
    """Re-fetch a previously-run case's result fresh from the DB, without
    re-running the pipeline."""
    meta = _case_meta(case_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return _build_result(case_id, meta, no_llm=False)


# ── Multi-evidence cases (obs_only + text + audio + video) ──────────────────

def _evidence_dir(case_id: str, kind: str) -> Path:
    if not _SAFE_ID.fullmatch(case_id or ""):
        raise HTTPException(status_code=400, detail="case_id may only contain letters, digits, '_' and '-'")
    if kind not in EVIDENCE_KINDS:
        raise HTTPException(status_code=400, detail=f"kind must be one of {sorted(EVIDENCE_KINDS)}")
    return UPLOAD_DIR / "cases" / case_id / kind


def _evidence_path(case_id: str, kind: str, filename: str) -> Path:
    name = Path(filename).name
    path = _evidence_dir(case_id, kind) / name
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"{kind} file {name} has not been uploaded for {case_id}")
    return path


@app.post("/api/upload")
async def upload_evidence(case_id: str, kind: str, filename: str, request: Request):
    """Store one evidence file for a case (request body = file bytes).
    kind: obs | text | audio | video."""
    target_dir = _evidence_dir(case_id, kind)
    name = Path(filename).name
    if Path(name).suffix.lower() not in EVIDENCE_KINDS[kind] or not _SAFE_FILENAME.fullmatch(name):
        raise HTTPException(status_code=400, detail=f"Unsupported {kind} file: {filename} "
                                                    f"(allowed: {', '.join(sorted(EVIDENCE_KINDS[kind]))})")
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    if kind == "obs":
        try:
            parsed = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise HTTPException(status_code=400, detail=f"{name} is not valid JSON")
        if not isinstance(parsed, dict) or not isinstance(parsed.get("observations"), list):
            raise HTTPException(status_code=400, detail=f"{name} is not an obs_only file "
                                                        "(needs an 'observations' list)")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / name).write_bytes(data)
    return {"kind": kind, "filename": name, "bytes": len(data)}


def _case_folder(case_id: str) -> Path:
    if not _SAFE_ID.fullmatch(case_id or ""):
        raise HTTPException(status_code=400, detail="case_id may only contain letters, digits, '_' and '-'")
    return UPLOAD_DIR / "case_folders" / case_id


def _folder_path(case_id: str, rel: str) -> Path:
    """A file's place in the uploaded case folder: relative, no '..', safe names, an evidence extension."""
    parts = [x for x in str(rel or "").replace("\\", "/").split("/") if x not in ("", ".")]
    absolute = str(rel or "").replace("\\", "/").startswith("/")
    if absolute or not parts or any(x == ".." or not _SAFE_FILENAME.fullmatch(x) for x in parts) or ":" in str(rel):
        raise HTTPException(status_code=400, detail=f"Not a safe path inside the case folder: {rel}")
    if Path(parts[-1]).suffix.lower() not in CASE_FOLDER_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file in the case folder: {rel}")
    root = _case_folder(case_id).resolve()
    path = root.joinpath(*parts).resolve()
    if root not in path.parents:
        raise HTTPException(status_code=400, detail=f"Not a safe path inside the case folder: {rel}")
    return path


@app.post("/api/upload-case-file")
async def upload_case_file(case_id: str, path: str, request: Request, reset: bool = False):
    """Store one file of a case folder (request body = its bytes) at its path relative to the folder that holds
    case_manifest.json. reset=true (the first file) clears what an earlier upload of this case left."""
    target = _folder_path(case_id, path)
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail=f"Empty upload: {path}")
    if reset and _case_folder(case_id).exists():
        shutil.rmtree(_case_folder(case_id))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"path": path, "bytes": len(data)}


def _manifest_run(case_id: str) -> tuple[Path, dict]:
    """The uploaded case folder's manifest, checked: one manifest, its case ID, every listed file present."""
    manifest = _case_folder(case_id) / MANIFEST_NAME
    if not manifest.is_file():
        raise HTTPException(status_code=400, detail=f"No {MANIFEST_NAME} was uploaded for {case_id}")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(status_code=400, detail=f"{MANIFEST_NAME} is not valid JSON")
    if data.get("case_id") != case_id:
        raise HTTPException(status_code=400, detail=f"The manifest's case ID is {data.get('case_id')!r}, not {case_id!r}")
    missing = [e.get("path") for e in data.get("evidence") or [] if not (manifest.parent / str(e.get("path") or "")).is_file()]
    if not data.get("evidence") or missing:
        raise HTTPException(status_code=400, detail="The manifest lists no evidence" if not data.get("evidence")
                            else f"Files the manifest lists were not uploaded: {', '.join(map(str, missing[:5]))}")
    return manifest, data


@app.post("/api/run-case")
def run_case(req: RunCaseRequest):
    """Run one case from any mix of uploaded evidence.

    A single obs_only file with nothing else goes straight to the analysis
    loop (run_case.py --input), unchanged - it keeps its own case_id, FIR
    block and obs_ids, so ground-truth evaluation still applies. Anything
    else goes through the graph's evidence intake (run_case.py --case):
    text -> text_agent, audio -> audio_agent, obs files merged in, all into
    one case under req.case_id. Video clips are analysed by the video agent
    (analyse_video, on by default)."""
    if not _SAFE_ID.fullmatch(req.case_id or ""):
        raise HTTPException(status_code=400, detail="case_id may only contain letters, digits, '_' and '-'")
    obs_paths = [_evidence_path(req.case_id, "obs", f) for f in req.obs_files]
    text_paths = [_evidence_path(req.case_id, "text", f) for f in req.text_files]
    video_paths = [_evidence_path(req.case_id, "video", f) for f in req.video_files]
    fir_path = _evidence_path(req.case_id, "fir", req.fir_file) if req.fir_file else None
    gt_path = _evidence_path(req.case_id, "ground_truth", req.ground_truth_file) if req.ground_truth_file else None
    for clip in req.audio:
        _evidence_path(req.case_id, "audio", clip.filename)
        if not clip.start_time.strip() or not clip.location.strip():
            raise HTTPException(status_code=400, detail=f"{clip.filename}: start time and location are required")

    manifest_path, manifest_data = _manifest_run(req.case_id) if req.manifest else (None, None)
    if manifest_path and (obs_paths or text_paths or video_paths or fir_path or req.audio):
        raise HTTPException(status_code=400, detail="A case run from its manifest uses only the files the manifest "
                                                    "lists: remove the other evidence.")
    has_video = bool(manifest_data) and any(e.get("modality") == "video" for e in manifest_data["evidence"])
    run_video = (bool(video_paths) or has_video) and req.analyse_video
    warnings: list[str] = []
    if has_video and not run_video:
        warnings.append("The manifest lists video, but it was not analysed (analyse_video was false).")
    if video_paths and not run_video:
        warnings.append(f"{len(video_paths)} video clip(s) stored but not analysed "
                        "(analyse_video was false).")
    if not (manifest_path or obs_paths or text_paths or req.audio or run_video or fir_path):
        raise HTTPException(status_code=400, detail="No evidence to analyse: add a case folder, or an FIR, "
                                                    "text documents, audio recordings or video clips.")

    cmd = [PYTHON, RUN_CASE, "--output", str(_root / "output")]
    raw_evidence = bool(text_paths or req.audio or run_video or fir_path)
    if manifest_path:
        case_id = req.case_id
        cmd += ["--case", case_id, "--manifest", str(manifest_path)]
        reused = _reused_video_obs(case_id, manifest_data) if run_video else None
        if reused:                                    # an earlier video result, merged as it is: no video call
            cmd += ["--obs-files", str(reused)]
            run_video = False
            warnings.append(f"Video: the clips were not analysed again; the earlier result {reused.name} "
                            f"({reused.parent.name}) was used (FORENSYNTH_REUSE_VIDEO_OBS).")
        elif run_video:
            cmd.append("--enable-video")
    elif len(obs_paths) == 1 and not raw_evidence:
        case_id = json.loads(obs_paths[0].read_text(encoding="utf-8-sig")).get("case_id") or req.case_id
        if case_id != req.case_id:
            warnings.append(f"Used the case ID inside {obs_paths[0].name} ({case_id}).")
        cmd += ["--input", str(obs_paths[0])]
    else:
        case_id = req.case_id
        cmd += ["--case", case_id]
        if fir_path:
            cmd += ["--fir", str(fir_path)]
        if obs_paths:
            cmd += ["--obs-files", *map(str, obs_paths)]
        if text_paths:
            cmd += ["--text-inputs", *map(str, text_paths)]
        if req.audio:
            audio_dir = _evidence_dir(case_id, "audio")
            manifest = [{
                "path": str((audio_dir / Path(c.filename).name).resolve()),
                "start_time": c.start_time.strip(),
                "location": c.location.strip(),
                "source": (c.source or "").strip() or None,
            } for c in req.audio]
            manifest_path = audio_dir / "clips.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            cmd += ["--audio-manifest", str(manifest_path)]
        if video_paths:
            cmd += ["--video", str(_evidence_dir(case_id, "video").resolve())]
            if run_video:
                cmd.append("--enable-video")

    if req.no_llm:
        cmd.append("--no-llm")

    _wipe_case(case_id)
    child_env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if req.no_llm:
        for _k in ("GROQ_API_KEY", "GROQ_FIR_API_KEY", "GROQ_TEXT_API_KEY", "GROQ_AUDIO_API_KEY", "GROQ_CRITIQUE_API_KEY", "GROQ_CRITIQUE_BACKUP_API_KEY",
                   "GEMINI_API_KEY", "GEMINI_BRIEF_API_KEY", "GEMINI_ER_API_KEY", "GEMINI_TIMELINE_API_KEY",
                   "GEMINI_ROLES_API_KEY", "GEMINI_VIDEO_API_KEY", "Timeline_Key"):
            child_env[_k] = ""                     # no LLM: no key reaches the child
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          cwd=str(_root), env=child_env)
    log_path = _save_console(case_id, proc, child_env)
    if proc.returncode != 0:
        return JSONResponse(status_code=500, content={
            "error": f"run_case.py exited with code {proc.returncode} (full output: {log_path})",
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-4000:],
        })

    meta = _case_meta(case_id) or {"case_id": case_id, "template": "", "fir": {}}
    result = _build_result(case_id, meta, req.no_llm)
    warnings += _run_warnings(case_id, run_video, manifest_data, req.no_llm)
    result["warnings"] = warnings
    result["console_log"] = f"output/reports/{log_path.name}"
    result["evidence"] = {
        "obs_files": [p.name for p in obs_paths],
        "text_files": [p.name for p in text_paths],
        "audio_files": [Path(c.filename).name for c in req.audio],
        "video_files": [p.name for p in video_paths],
        "video_analysed": run_video,
        "fir_file": fir_path.name if fir_path else None,
        "ground_truth_file": gt_path.name if gt_path else None,
        "manifest_files": [e.get("path") for e in (manifest_data or {}).get("evidence", [])],
    }
    if gt_path:
        result["evaluation"], result["evaluation_error"] = _evaluate(
            case_id, gt_path, {c.filename: c.start_time for c in req.audio},
            None)
    return result


def _save_console(case_id: str, proc, env: dict) -> Path:
    """The pipeline's whole output (the browser gets only its end): output/reports/<case>_console.log. Any API
    key value that appears is masked."""
    text = (f"$ exit code {proc.returncode}\n\n=== stdout ===\n{proc.stdout or ''}\n"
            f"=== stderr ===\n{proc.stderr or ''}")
    for k, v in env.items():
        if v and len(v) >= 12 and ("KEY" in k.upper() or "TOKEN" in k.upper()):
            text = text.replace(v, "[redacted]")
    path = _root / "output" / "reports" / f"{case_id}_console.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _run_warnings(case_id: str, run_video: bool, manifest_data: Optional[dict], no_llm: bool) -> list:
    """What a finished run lost without stopping: a modality with no observations, a field agent without its
    model. Read from the run's own records."""
    out = []
    if not os.path.exists(DB_PATH):
        return out
    conn = sqlite3.connect(DB_PATH)
    try:
        mods = [r[0] for r in conn.execute("SELECT modality FROM observations WHERE case_id=?", (case_id,))]
        listed = {e.get("modality") for e in (manifest_data or {}).get("evidence", [])}
        for m in ("video", "audio"):
            if m in listed and (m != "video" or run_video) and m not in mods:
                out.append(f"The manifest lists {m}, but the {m} agent produced no observation: the run went on "
                           f"without it. See the console log.")
        if not no_llm:
            trails = {a: (steps or "") for a, steps in conn.execute(
                "SELECT agent, steps_json FROM reasoning_trails WHERE case_id=? AND agent IN ('fir','text','audio')",
                (case_id,))}
            if "fir" in listed and "the LLM gave no answer" in trails.get("fir", ""):
                out.append("The FIR agent ran without its model (only labelled form fields were read).")
            if "not read by an LLM (none available)" in trails.get("text", ""):
                out.append("The Text agent ran without its model: documents were read by rules only.")
            if '"refused"' in trails.get("audio", "") or ("audio" in listed and "audio" in mods and "audio" not in trails):
                out.append("The Audio agent did not read the transcript with its model: one observation per "
                           "utterance, no reported events.")
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return out


def _reused_video_obs(case_id: str, manifest_data: Optional[dict]) -> Optional[Path]:
    """FORENSYNTH_REUSE_VIDEO_OBS=<a video agent's *_video_obs_only.json>: a run from the dashboard merges that
    earlier result instead of analysing the clips again (no Gemini video call). Off unless set in the window
    that starts the server; used only when the file is this case's and covers only clips its manifest lists."""
    raw = os.environ.get("FORENSYNTH_REUSE_VIDEO_OBS", "").strip()
    if not raw:
        return None
    path = Path(raw) if Path(raw).is_absolute() else _root / raw
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"FORENSYNTH_REUSE_VIDEO_OBS: cannot read {path} ({exc})")
    videos = {e.get("evidence_id") for e in (manifest_data or {}).get("evidence", []) if e.get("modality") == "video"}
    used = {o.get("evidence_id") for o in data.get("observations", [])}
    if data.get("case_id") != case_id or not used or not used <= videos:
        raise HTTPException(status_code=400, detail=f"FORENSYNTH_REUSE_VIDEO_OBS: {path.name} is not a video result "
                                                    f"of {case_id}'s clips {sorted(videos)}")
    return path.resolve()


# ── Live progress for the dashboard (read-only: output file times, no DB, no effect on the run) ──
import time as _time

_PROGRESS_FILES = {
    # stage key : glob patterns under output/ ({c} = case id)
    "fir":        ["_intake/{c}/{c}__fir_obs_only.json", "_intake/{c}/{c}_fir.json"],
    "brief":      ["_intake/{c}/{c}_schema.json"],
    "text":       ["_intake/{c}/{c}__text_obs_only.json"],
    "audio":      ["_intake/{c}/{c}__audio_obs_only.json"],
    "video":      ["_intake/{c}/video/{c}/{c}_video_obs_only.json"],
    "merge":      ["_intake/{c}/{c}_obs_only.json"],
    "er":         ["er/{c}_er_v*_output.json"],
    "timeline":   ["timelines/{c}_timeline_V*.json"],
    "roles":      ["roles/{c}_roles_round*.json"],
    "critique":   ["critiques/{c}_critique_C*.json"],
    "showrunner": ["showrunner/{c}_showrunner_C*.json"],
    "reconstruction": ["reports/{c}_reconstruction.html"],
    "report":     ["reports/{c}_report.html"],
}


@app.get("/api/progress")
def run_progress(case_id: str, since: float = 0.0):
    """Which stages of this case wrote their output since `since` (server epoch seconds).
    Call it once without `since` before a run to get the server's `now`, then poll with it."""
    if not _SAFE_ID.fullmatch(case_id or ""):
        raise HTTPException(status_code=400, detail="case_id may only contain letters, digits, '_' and '-'")
    out = _root / "output"
    stages: dict = {}
    for stage, patterns in _PROGRESS_FILES.items():
        hits = []
        for pat in patterns:
            for f in out.glob(pat.format(c=case_id)):
                if f.name.endswith("_graph.json"):
                    continue
                try:
                    mtime = f.stat().st_mtime
                except OSError:
                    continue
                if mtime >= since:
                    hits.append((mtime, f))
        if hits:
            hits.sort()
            stages[stage] = {"count": len(hits), "last": hits[-1][0]}
    # the Showrunner's latest decision tells which agent a new round reruns
    decision = None
    if "showrunner" in stages:
        files = sorted((out / "showrunner").glob(f"{case_id}_showrunner_C*.json"), key=lambda p: p.stat().st_mtime)
        try:
            decision = json.loads(files[-1].read_text(encoding="utf-8")).get("action")
        except (OSError, ValueError, IndexError):
            decision = None
    return {"case_id": case_id, "now": _time.time(), "stages": stages, "decision": decision}


class EvaluateRequest(BaseModel):
    case_id: str
    ground_truth_file: str           # uploaded with /api/upload?kind=ground_truth AFTER the run finished


@app.post("/api/evaluate")
def evaluate_run(req: EvaluateRequest):
    """Score a finished run against its ground truth with the independent evaluator (evaluation/): local and
    deterministic, no API call. The dashboard uploads the ground truth only after the run, so the agents never
    have it. Writes output/evaluation/<case>_eval.{json,md,png} and prints the summary in this window."""
    if not _SAFE_ID.fullmatch(req.case_id or ""):
        raise HTTPException(status_code=400, detail="case_id may only contain letters, digits, '_' and '-'")
    gt_path = _evidence_path(req.case_id, "ground_truth", req.ground_truth_file)
    manifest = _case_folder(req.case_id) / MANIFEST_NAME
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from evaluation.evaluate import evaluate_case
    from evaluation.report import headline, summary, write
    try:
        rep, reviews = evaluate_case(str(gt_path), DB_PATH, req.case_id,
                                     manifest=str(manifest) if manifest.is_file() else None,
                                     ledger=str(_root / "output" / "_quota" / "ledger.json"))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=f"Evaluation not possible: {exc}")
    paths = write(rep, str(_root / "output" / "evaluation"), reviews)
    text = summary(rep)
    print(text, flush=True)                 # the summary, in the server window
    links = {k: f"output/evaluation/{Path(v).name}" for k, v in paths.items()
             if k in ("json", "markdown", "figures", "review_queue", "pdf") and Path(v).is_file()}
    return {"case_id": req.case_id, "scores": headline(rep), "summary_markdown": text, "paths": paths, "links": links,
            "warnings": rep["meta"]["warnings"], "queued_for_review": rep["reviews"]["queued"],
            "ground_truth": rep["meta"]["ground_truth"].get("key")}


def _evaluate(case_id: str, gt_path: Path, audio_starts: dict, video_logs: Optional[Path]):
    """Score the run that just finished against the uploaded ground truth
    (pipeline/evaluate_traced.py). Returns (evaluation, error) - a failure to
    score never fails the run itself."""
    try:
        if str(_root / "pipeline") not in sys.path:
            sys.path.insert(0, str(_root / "pipeline"))
        from evaluate_traced import score_run
        gt_case = json.loads(gt_path.read_text(encoding="utf-8-sig"))
        if "ground_truth" not in gt_case or "observations" not in gt_case:
            return None, f"{gt_path.name} is not a ground-truth file (needs 'ground_truth' and 'observations')."
        return score_run(_root / "output", case_id, gt_case, None, video_logs, audio_starts), None
    except Exception as exc:   # report it on the page, keep the run's results
        return None, f"Evaluation failed: {exc}"
