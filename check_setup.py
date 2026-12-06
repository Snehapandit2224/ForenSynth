#!/usr/bin/env python3
"""
ForenSynth - pre-flight check. Run it before a case, with the project's .venv:

    .venv\\Scripts\\python.exe check_setup.py                       read-only: nothing is loaded, nothing uses the GPU
    .venv\\Scripts\\python.exe check_setup.py --case PATH\\case_manifest.json   also checks the case's files
    .venv\\Scripts\\python.exe check_setup.py --test-models         also asks each model one short question, then
                                                                  unloads it (uses the GPU for a few seconds)

Every line is OK, WARN (works, but less well) or MISSING (that part cannot run).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT / "agents" / "field_agents"))

results: list[tuple[str, str, str]] = []


def say(status: str, what: str, note: str = "") -> None:
    results.append((status, what, note))
    print(f"  [{status:<7}] {what}" + (f" - {note}" if note else ""))


def env_keys() -> dict:
    keys = {}
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)", line)
            if m:
                keys[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return {**keys, **{k: v for k, v in os.environ.items() if k in keys or k.startswith(("OLLAMA", "GROQ", "GEMINI", "HF_", "GPU_", "CRITIQUE"))}}


def ollama(path: str, body=None, timeout=10):
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + path
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check that everything ForenSynth needs is in place")
    ap.add_argument("--case", type=Path, help="a case_manifest.json: check its files too")
    ap.add_argument("--test-models", action="store_true", help="ask each model one short question (uses the GPU briefly)")
    args = ap.parse_args()
    keys = env_keys()
    qwen = keys.get("OLLAMA_MODEL", "qwen3.5:9b")
    critic = keys.get("CRITIQUE_MODEL", "llama3.1:8b")

    print("\nPython and packages")
    v = sys.version_info
    say("OK" if v >= (3, 10) else "MISSING", f"Python {v.major}.{v.minor}", "" if v >= (3, 10) else "3.10 or newer is needed")
    needed = {"langgraph": "the pipeline", "networkx": "Timeline", "rapidfuzz": "quote checks", "groq": "FIR, text, audio extraction",
              "dotenv": ".env keys", "fpdf": "the PDF report", "whisper": "audio transcription", "librosa": "audio",
              "soundfile": "audio", "torch": "Whisper, speaker separation", "PIL": "video frames"}
    optional = {"pyannote.audio": "speaker separation (else one label per recording)", "imageio_ffmpeg": "a bundled ffmpeg",
                "google.genai": "the video agent (Gemini)", "paddleocr": "reading burned-in clocks (best; else Tesseract, else the model)",
                "pytesseract": "reading burned-in clocks (fallback when PaddleOCR is missing)",
                "spacy": "names in model-free text reading"}
    for mod, why in needed.items():
        say("OK" if importlib.util.find_spec(mod) else "MISSING", mod, why)
    for mod, why in optional.items():
        try:
            found = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError):
            found = False
        say("OK" if found else "WARN", mod, why)
    tv = ROOT / ".venv" / "Lib" / "site-packages" / "torch" / "version.py"
    spec = importlib.util.find_spec("torch")
    tv = Path(spec.origin).parent / "version.py" if spec and spec.origin else tv
    if tv.exists():
        cuda = re.search(r"cuda[^=\n]*=\s*['\"]?([\w.]+)", tv.read_text(encoding="utf-8"))
        cuda = cuda.group(1) if cuda and cuda.group(1) != "None" else None
        say("OK" if cuda else "WARN", f"torch GPU support: {cuda or 'none (CPU-only build)'}",
            "" if cuda else "Whisper and speaker separation will run on the CPU: slow and hot. See RUNNING.md")

    print("\nKeys in .env (values not shown)")
    for k, why, need in (("GROQ_API_KEY", "FIR, text and audio extraction", True), ("HF_TOKEN", "speaker separation", False),
                         ("GEMINI_API_KEY", "the video agent", False)):
        say("OK" if keys.get(k) else ("MISSING" if need else "WARN"), k, why)

    print("\nOllama (local models)")
    try:
        tags = {m["name"] for m in ollama("/api/tags")["models"]}
        say("OK", "Ollama is running")
        for name, why, need in ((qwen, "Case Brief, ER, Timeline, Roles, report", True),
                                (critic, "Critique (a different family from the agents' model)", False)):
            have = name in tags or f"{name}:latest" in tags
            say("OK" if have else ("MISSING" if need else "WARN"), name, why if have else
                f"not downloaded: ollama pull {name}" + ("" if need else f" (until then the Critique uses {qwen})"))
        say("OK", f"loaded now: {', '.join(m['name'] for m in ollama('/api/ps')['models']) or 'nothing'}")
    except OSError as exc:
        say("MISSING", "Ollama", f"not reachable ({exc}): start the Ollama app")

    print("\nTools")
    ff = shutil.which("ffmpeg")
    say("OK" if ff and shutil.which("ffprobe") else "WARN", "ffmpeg and ffprobe on PATH",
        "" if ff else "the video agent needs them on PATH; the reconstruction can use the bundled one")
    say("OK" if shutil.which("tesseract") else "WARN", "tesseract", "optional: fallback clock reader when PaddleOCR is missing")

    print("\nGPU and disk")
    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run([smi, "--query-gpu=name,memory.total,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().split(", ")
        if len(out) == 4:
            name, total, used, temp = out
            say("OK" if int(total) >= 7000 else "WARN", f"{name}, {int(total) // 1024} GB", "one local model at a time")
            say("OK" if int(temp) < 70 else "WARN", f"GPU now {temp} C, {used} MB in use",
                f"runs pause at {keys.get('GPU_MAX_TEMP', '83')} C until {keys.get('GPU_RESUME_TEMP', '72')} C")
    else:
        say("WARN", "nvidia-smi", "no NVIDIA GPU found: local models will run on the CPU")
    free = shutil.disk_usage(ROOT).free // 2**30
    say("OK" if free >= 20 else "WARN", f"{free} GB free on the project's disk")

    if args.case:
        print("\nThe case")
        from evidence_manifest import ManifestError, load_case_manifest
        try:
            m = load_case_manifest(args.case)
            kinds = {}
            for e in m["evidence"]:
                kinds[e["modality"]] = kinds.get(e["modality"], 0) + 1
            say("OK", f"{m['case_id']}: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
            for w in m["warnings"]:
                say("WARN", w)
            if kinds.get("video") and not (keys.get("GEMINI_API_KEY") and shutil.which("ffmpeg")):
                say("WARN", "this case has video", "the video agent needs GEMINI_API_KEY and ffmpeg on PATH; "
                                                    "until then, run without --enable-video")
        except ManifestError as exc:
            say("MISSING", "the case manifest", str(exc).replace("\n", " "))

    if args.test_models:
        print("\nModels (one short question each)")
        from llm_client import GroqJSON, OllamaJSON
        g = GroqJSON(max_calls=1)
        say("OK" if g.available and g.ask("Reply in JSON.", 'Return {"ok": true}', max_tokens=50) else "MISSING", "Groq answers")
        for name in (qwen, critic):
            o = OllamaJSON(model=name)
            if not o.available:
                say("WARN", f"{name} answers", "not downloaded")
                continue
            o.make_room()
            got = o.ask("Reply in JSON.", 'Return {"ok": true}', max_tokens=50)
            o.unload()
            say("OK" if got else "MISSING", f"{name} answers")

    bad = [r for r in results if r[0] == "MISSING"]
    warn = [r for r in results if r[0] == "WARN"]
    print(f"\n{len(bad)} missing, {len(warn)} warning(s)." + (" Ready to run." if not bad else " Fix what is missing first."))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
