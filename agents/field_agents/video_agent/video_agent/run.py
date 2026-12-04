"""
CLI of the video agent. It reads the clips, what the case manifest says about them, and the case
schema's event types. Nothing else: no FIR, no claims, no other evidence.

  python -m video_agent.run --case-id CASE_1 --manifest path/to/case_manifest.json
  python -m video_agent.run --case-id CASE_1 --manifest ... --only E3            # one clip
  python -m video_agent.run --case-id CASE_1 --video clips/CASE_1                # clips in no manifest

Writes <out>/<case_id>/<case_id>_video_obs_only.json (observations) and <case_id>_video_log.json
(model answers, quality, review flags). A clip whose model call fails keeps its earlier result.
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from event_types import load_schema
from evidence_manifest import ManifestError, entries_of, load_case_manifest

from . import config as C
from .agent import VideoAgent, clip_entry
from .loop import MAX_API_CALLS

VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv")


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--manifest", help="case manifest: its video entries are analysed")
    ap.add_argument("--only", nargs="+", metavar="EVIDENCE_ID", help="with --manifest: only these clips")
    ap.add_argument("--video", help="a clip, or a folder of clips, that are in no manifest (no times or places are known)")
    ap.add_argument("--schema", help="<case_id>_schema.json: event types (never the claims file)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--backend", default="gemini", choices=["gemini", "mock"])
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--fps", type=float, default=C.DEFAULT_FPS)
    ap.add_argument("--max-calls", type=int, default=MAX_API_CALLS, choices=range(1, MAX_API_CALLS + 1),
                    help=f"model requests per clip (at most {MAX_API_CALLS}; 1 = no tools, answer straight away)")
    ap.add_argument("--no-cache", action="store_true", help="call the model again even if a cached answer exists")
    a = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()                                            # video_agent/.env, if there is one
        load_dotenv(Path(__file__).resolve().parents[4] / ".env")  # the project's
    except ImportError:
        pass

    if bool(a.manifest) == bool(a.video):
        ap.error("give --manifest or --video")
    if a.manifest:
        try:
            entries = entries_of(load_case_manifest(a.manifest), "video")
        except ManifestError as exc:
            raise SystemExit(f"[ERROR] {exc}")
        if a.only:
            entries = [e for e in entries if e["evidence_id"] in a.only]
    else:
        video = Path(a.video)
        clips = sorted(p for p in video.iterdir() if p.suffix.lower() in VIDEO_EXT) if video.is_dir() else [video]
        missing = [p for p in clips if not p.is_file()]
        if missing:
            raise SystemExit(f"[ERROR] not found: {missing[0]}")
        entries = [clip_entry(p) for p in clips]
        if len({e["evidence_id"] for e in entries}) < len(entries):
            raise SystemExit("[ERROR] two clips have the same name: use a manifest")
    if not entries:
        raise SystemExit("[ERROR] no video to analyse")
    missing = [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if missing:
        raise SystemExit(f"[ERROR] {' and '.join(missing)} not found: install ffmpeg and put it on PATH")

    out_dir = Path(a.out) / a.case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_path, log_path = out_dir / f"{a.case_id}_video_obs_only.json", out_dir / f"{a.case_id}_video_log.json"
    agent = VideoAgent(out_dir, backend=a.backend, model=a.model, fps=a.fps, schema=load_schema(a.schema),
                       use_cache=not a.no_cache, max_calls=a.max_calls)
    wanted = {e["evidence_id"] for e in entries}

    def save(observations, logs, keep_others):
        """Replace these clips' entries. A clip whose model call failed keeps its earlier ones: a passing
        API problem must not wipe a good result."""
        done = {l["evidence_id"] for l in logs if not l.get("failed")}
        old_obs = read_json(obs_path, {"observations": []})["observations"]
        old_logs = read_json(log_path, {"clips": []})["clips"]
        keep = lambda eid: eid not in done and (keep_others or eid in wanted)
        kept_logs = [l for l in old_logs if keep(l["evidence_id"])]
        failed = [l for l in logs if l.get("failed") and l["evidence_id"] not in {k["evidence_id"] for k in kept_logs}]
        observations = [o for o in old_obs if keep(o["evidence_id"])] + observations
        observations.sort(key=lambda o: (not o["timestamp"], o["timestamp"], o["obs_id"]))
        obs_path.write_text(json.dumps({"case_id": a.case_id, "domain": "Video_Evidence", "template": "", "fir": {},
                                        "observations": observations}, indent=2, ensure_ascii=False), encoding="utf-8")
        log_path.write_text(json.dumps({"case_id": a.case_id, "updated_utc": datetime.now(timezone.utc).isoformat(),
                                        "model": agent.model_id,
                                        "clips": kept_logs + [l for l in logs if not l.get("failed")] + failed},
                                       indent=2, ensure_ascii=False), encoding="utf-8")
        return observations

    # Each clip is saved as soon as it is done: a quota error part-way loses nothing.
    observations, logs = agent.process(entries, on_clip=lambda obs, log: save(obs, [log], True))
    from llm_client import save_trail          # put on the path by video_agent.loop
    save_trail("video", out_dir / f"{a.case_id}_video_trail.json")
    observations = save(observations, logs, keep_others=bool(a.only))
    print(f"\n[video] {len(observations)} observations -> {obs_path}")
    for l in logs:
        if l.get("failed"):
            print(f"[video] no model answer for {l['clip']}: run it again later")
        elif l["flags"]:
            print(f"[video] {l['evidence_id']} needs review: {', '.join(l['flags'])}")


if __name__ == "__main__":
    main()
