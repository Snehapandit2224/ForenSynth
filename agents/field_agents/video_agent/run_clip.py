"""
Run the video agent on one clip of a case, by its evidence id in the case manifest:

    python run_clip.py path/to/case_manifest.json E3

Other options are passed on (--schema, --no-cache, --model ...). When a model's daily quota is used up
or it is overloaded, the next one in MODELS is tried; an explicit --model switches that off.
"""
import json
import subprocess
import sys
from pathlib import Path

# tried in this order
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash"]
ROOT = Path(__file__).resolve().parent


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    manifest, clip, more = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:]
    case_id = json.loads(manifest.read_text(encoding="utf-8-sig"))["case_id"]
    cmd = [sys.executable, "-m", "video_agent.run", "--case-id", case_id, "--manifest", str(manifest), "--only", clip, *more]
    if "--model" in more:
        raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)
    for model in MODELS:
        run = subprocess.run(cmd + ["--model", model], cwd=ROOT, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                             errors="replace")
        quota, overloaded = "RESOURCE_EXHAUSTED" in run.stderr, "503 UNAVAILABLE" in run.stderr
        if run.returncode == 0 or not (quota or overloaded):
            sys.stderr.write(run.stderr)
            raise SystemExit(run.returncode)
        print(f"[run_clip] {model}: {'daily quota used up' if quota else 'overloaded'}, trying the next model", flush=True)
    raise SystemExit("every model in MODELS is out of quota or overloaded; try again later")


if __name__ == "__main__":
    main()
