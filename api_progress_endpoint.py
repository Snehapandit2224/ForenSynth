# ── Live progress for the dashboard (read-only; add to pipeline/api.py) ──────
# Paste this block into pipeline/api.py, anywhere after the line `app = FastAPI(...)`.
# It adds ONE new endpoint and changes none of the existing ones.
#
# Every pipeline stage writes its output file into output/ as it finishes. This endpoint
# reports which of those files were written since the run started (`since` = the server
# time this endpoint returned before the run began), so the dashboard can show which
# agent has finished and which one is running now. It reads file times only: no DB
# access, no effect on the run. /api/run-case is a plain `def`, so FastAPI serves these
# polls on another worker thread while the run is in progress.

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
