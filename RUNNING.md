# Running ForenSynth

Part 1 is done **once**. Part 2 is what you do **for each case**. Part 3 is what happens while it runs, and how hard
each step works your laptop.

Use the project's own Python for everything: `.venv\Scripts\python.exe` (or activate the venv first).

---

## Part 1 — one-time setup

### 1. The Critique's model

The Critique uses a different model family from the agents, so that it does not share their blind spots.

```
ollama pull llama3.1:8b
```

(about 4.9 GB). Until it is pulled, the Critique uses Qwen and says so in its output.

### 2. GPU support for audio (Whisper and speaker separation)

The installed PyTorch is a **CPU-only build** (`2.13.0+cpu`), so Whisper and speaker separation would run on the CPU —
slow, and hard on the CPU fans. An RTX 50-series GPU needs a PyTorch build for **CUDA 12.8 or newer**. Pick the command on
https://pytorch.org/get-started/locally/ (Windows, pip, CUDA 12.8+) and install **torch and torchaudio together** so their
versions match, e.g.:

```
.venv\Scripts\python.exe -m pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Skip this if your cases have no audio.

### 3. Video (only if your cases have video)

The video agent needs **all three**:

- `ffmpeg` and `ffprobe` **on PATH**: `winget install Gyan.FFmpeg`, then open a new terminal
- `.venv\Scripts\python.exe -m pip install google-genai`
- `GEMINI_API_KEY=...` in `.env`

Optional: Tesseract (`winget install UB-Mannheim.TesseractOCR`) lets the agent read burned-in clocks itself.

### 4. Ollama settings (keep one model at a time)

Set these as Windows user environment variables, then quit and restart the Ollama app:

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_MAX_LOADED_MODELS` | `1` | never two models in the 8 GB of GPU memory |
| `OLLAMA_NUM_PARALLEL` | `1` | one question at a time: less memory, less heat |

The code already unloads one model before loading another, and frees the GPU at the end of a run; these make Ollama do
the same.

### 5. Optional settings in `.env`

All have defaults; add a line only to change one.

| Setting | Default | What it does |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3.5:9b` | the agents' local model |
| `CRITIQUE_MODEL` | `llama3.1:8b` | the Critique's model |
| `WHISPER_MODEL` | `small` | the speech-to-text model (`base` is faster but mishears names and words) |
| `AUDIO_GROQ_MODEL` | `openai/gpt-oss-120b` | reads interview and call transcripts. Free tier: 200,000 tokens a day; when they run out, the audio agent carries on with `openai/gpt-oss-20b` and says so |
| `OLLAMA_NUM_CTX` | `8192` | how much text a question may hold; `4096` uses less GPU memory but cuts long questions |
| `OLLAMA_KEEP_ALIVE` | `30m` | how long a model stays loaded between questions |
| `GPU_MAX_TEMP` | `83` | **before every local model question, if the GPU is this hot (deg C) ...** |
| `GPU_RESUME_TEMP` | `72` | **... the run pauses until it has cooled to this** |
| `GPU_MAX_WAIT_SEC` | `900` | the longest one pause lasts |

### 6. Check

```
.venv\Scripts\python.exe check_setup.py
```

It only reads: packages, keys (never their values), which models are downloaded, ffmpeg, GPU memory and temperature,
disk. Fix every `MISSING`. When everything is in place, once:

```
.venv\Scripts\python.exe check_setup.py --test-models
```

asks Groq, Qwen and Llama one short question each and unloads them again (the GPU works for a few seconds).

---

## Part 2 — for each case

1. **Put the case in one folder**, e.g. `evidence\CASE_X\`: the files, and a `case_manifest.json` describing how each
   was collected (the format is in the evidence spec; an example is `cases_design\CASE_CORP_301\evidence\`).
   Keep any answer key **outside** that folder.
2. **Fingerprint and check it:**
   ```
   .venv\Scripts\python.exe agents\field_agents\evidence_manifest.py --fingerprint evidence\CASE_X\case_manifest.json
   .venv\Scripts\python.exe check_setup.py --case evidence\CASE_X\case_manifest.json
   ```
3. **Run it** (plugged in, on a hard surface or a cooling pad):
   ```
   .venv\Scripts\python.exe pipeline\run_case.py --case CASE_X --manifest evidence\CASE_X\case_manifest.json --enable-video
   ```
   Leave out `--enable-video` if the case has no video or video is not set up. `--skip-video` skips the interactive
   reconstruction; `--skip-report` the report.
   Or use the dashboard (`pipeline\api.py` running, then http://127.0.0.1:8000): pick or drop the case folder on the
   **Cases** card. Each file the manifest lists appears on its own card (FIR, Text, Audio, Video) and goes to that
   agent. The folder must hold exactly one `case_manifest.json`; only it and the files it lists are uploaded (an
   answer key in the same folder is never sent), and the run uses the manifest's times, clocks and places. There are
   no switches: video is always analysed, and the run is always the full pipeline (LLM reasoning with the
   deterministic checks), with up to 3 Critique rounds.
4. **Open the results** in `output\reports\`:
   - `CASE_X_reconstruction.html` — step through the final timeline with the real evidence
   - `CASE_X_report.pdf` / `CASE_X_report.html` — the report (the HTML has every AI question and answer)
   - `CASE_X_reasoning_log.jsonl` — the full audit log
   Everything is also in `forensynth.db`.

**Evaluating a run** against its answer key (after the run; local, no API calls). In the dashboard, add the
answer key under Case Evidence: it is uploaded only after the run and scored in the Evaluation tab. Or:
```
.venv\Scripts\python.exe -m evaluation.run_eval evaluate --key <answer key> --db forensynth.db --manifest <case folder>\case_manifest.json
```
Results go to `output\evaluation\`. Metrics, annotations and options: `evaluation\README.md`.

A rerun of the same case reuses every AI answer it already has (each agent's cache in `output\`), so it is quick.

### Test scenarios (four invented, text-only cases)

`scenarios\` holds four small invented cases in different domains and time zones (an office file leak, a warehouse
stock loss, a damaged school lab, a missing parcel). They are text only (FIR + documents and logs), so a live run
uses only text calls. Their answer keys are in `scenarios\answer_keys\`, outside the case folders. Only the scorer
reads them, after a run.

```
:: rebuild the files and manifests (only after editing build_scenarios.py)
.venv\Scripts\python.exe scenarios\build_scenarios.py

:: tests: no model, no network (the end-to-end test blocks every connection)
.venv\Scripts\python.exe -m pytest pipeline -q -p no:cacheprovider

:: dry run of one scenario, network blocked, no model
.venv\Scripts\python.exe pipeline\offline_run.py --case SCN_PARCEL --manifest scenarios\SCN_PARCEL\case_manifest.json --no-llm --output output\offline --db output\offline\f.db --skip-report --skip-eval

:: LIVE smoke test: calls the models. One scenario only; check the quota first
.venv\Scripts\python.exe pipeline\quota_plan.py --runs 2 --calls fir=6,text=10,audio=0,case_brief=6,er=10,timeline=25,roles=6,critique=30
.venv\Scripts\python.exe pipeline\run_case.py --case SCN_PARCEL --manifest scenarios\SCN_PARCEL\case_manifest.json --output output\scenarios --db output\scenarios\forensynth.db --skip-video

:: score it against its key (after the run)
.venv\Scripts\python.exe scenarios\score_scenarios.py --case SCN_PARCEL --output output\scenarios
```

The Critique's daily token limit is the tightest: with the safety margin, about two runs (a first pass and one rerun
each) per day. Run one or two scenarios a day.

---

## Part 3 — what runs, where, and how hard it works the laptop

| Step | Model | Runs on | Load |
|---|---|---|---|
| FIR agent | Groq (`gpt-oss-20b`) | **the cloud** | light: waits on the network |
| Case Brief | Qwen | **your GPU** | short burst; Qwen is freed afterwards |
| Text agent | Groq | the cloud | light |
| Audio agent | Whisper + speaker separation, then Groq | **GPU** (CPU without step 2) | the heaviest local step for long recordings |
| Video agent | Gemini + ffmpeg | the cloud + **CPU** (frames) | moderate |
| ER, Timeline, Roles | Qwen | **GPU**, kept loaded across the three | the longest GPU work: roughly 5–20 s per question, so tens of minutes for a large case (a first guess: no real run yet) |
| Critique | Llama (Qwen if not pulled) | **GPU**; Qwen is unloaded first | ~30–40 questions |
| Showrunner | none | CPU | nothing |
| Rerun rounds (at most 3) | as above, cached answers reused | | only the questions that changed |
| Reconstruction | ffmpeg (viewing copies) + optional Qwen wording | **CPU** for converting clips | a burst per clip |
| Report | Qwen, 2–4 questions | GPU | short |
| End | — | | **every model is unloaded**: the GPU is freed |

**Is it safe?** Yes. A laptop GPU running at 70–85 deg C under load is normal, and it slows itself down before any harm.
On top of that, the pipeline **pauses before a local model question while the GPU is at 83 deg C or more**, until it is
back to 72 deg C. To watch it while a case runs, in a second terminal:

```
nvidia-smi -l 5
```

**To stop a run:** `Ctrl+C` in its terminal, then `ollama stop qwen3.5:9b` (and `ollama stop llama3.1:8b`) to free the
GPU at once. `ollama ps` shows what is loaded.

**If it is slow or hot:** set `OLLAMA_NUM_CTX=4096` and/or `GPU_MAX_TEMP=78` in `.env`; use the OMEN Gaming Hub's
cooling mode; keep the vents clear.
