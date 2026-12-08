# ForenSynth

**A Smart Evidence Analyzer and Forensic Event Reconstructor**

ForenSynth takes the raw evidence of one incident (an FIR, documents and logs, recorded interviews and CCTV clips) and
reconstructs what happened: who was involved, what each person did, when and in what order. It tests every claim in
the FIR against the other evidence and explains every conclusion back to the exact quote, clip or recording it came
from. Anything the evidence cannot settle is left open and listed as a question for the investigator, not guessed.

The system is a LangGraph multi-agent pipeline. Throughout, **the LLM answers one small question at a time, and code
checks every answer, keeps the record and decides what happens next.**

> Capstone project (UE23CS441A), Department of Computer Science and Engineering, PES University, 2026.
> Team: Sneha Pandit, Siansha Bhushan, Sri Sucheta P, Sreejata Maity. Guide: Dr. Sapna V M.

---

## What you get from a run

For a case `CASE_X`, the run writes to `output/reports/`:

| File | What it is |
|---|---|
| `CASE_X_reconstruction.html` | An interactive reconstruction. It steps through the final timeline scene by scene and plays the real evidence for each observation: the video clip at the right second, the audio segment or the document text. |
| `CASE_X_report.html` / `CASE_X_report.pdf` | The explainability report: people and roles, the timeline, a verdict for each FIR claim, the review rounds, open questions, and every agent's reasoning. The HTML version also includes every model question and answer. |
| `CASE_X_reasoning_log.jsonl` | The full audit log, one JSON line per step. |

Every round of every agent is also stored in `forensynth.db` (SQLite). Nothing is overwritten.

---

## How it works

```
fir_intake → case_brief → text / audio / video intake (parallel) → merge_evidence → load_case
   → er → timeline → roles → critique → showrunner ─┬→ rerun er | timeline | roles
                                                    └→ open_questions → finalize (best round)
   → reconstruction → report → eval
```

The full graph is in [`docs/pipeline_graph.md`](docs/pipeline_graph.md), generated from `pipeline/graph.py`.

| Stage | What it does | Code |
|---|---|---|
| **FIR agent** | Separates facts about the report (FIR number, station, filing time, informant) from what the informant alleges. Splits the account into numbered statements; every person, item and time must appear in its own quote. | `agents/field_agents/text agent/fir_agent.py` |
| **Case Brief** | Turns the FIR into a neutral event-type schema for the extractors (no names, places or story) and a separate list of claims to test, which only the Timeline and Critique see. | `agents/case_brief_agent.py` |
| **Text agent** | Extracts observations from statements, chats, letters, e-mails and tickets, each with a verified quote and a time window. Logs and CSVs are read row by row by code. | `agents/field_agents/text agent/text_agent.py` |
| **Audio agent** | Whisper transcription and pyannote speaker separation, then the same extractor. It keeps *when something was said* apart from *when it happened*. | `agents/field_agents/audio_agent.py` |
| **Video agent** | A Gemini tool loop that describes what a clip physically shows. It reads the burned-in clock and verifies that the clock ticks in step with the video. | `agents/field_agents/video_agent/` |
| **Entity Resolution** | Decides who is who across files and modalities. Merges go through an identity graph that blocks impossible merges, such as two people on one camera at the same moment. | `agents/er_agent.py`, `agents/identity_graph.py` |
| **Timeline** | Orders events, proposes causes, and gives each FIR claim a verdict: supported, contradicted, not tested or unresolved. Observations taken from the FIR never count as support for the FIR. | `agents/timeline_llm_agent.py`, `agents/event_graph.py` |
| **Roles** | Assigns suspect, victim, witness, other or unknown from what each person did. It is never shown what the FIR alleges about anyone. | `agents/roles_agent.py` |
| **Critique** | Runs on a different model family from the agents it reviews. It only raises objections, each with a severity (blocking, warning or info), an owner and a fix. | `agents/critique_llm_agent.py`, `agents/critique_checks.py` |
| **Showrunner** | Code only, no model. Reruns the earliest owner of a problem (ER → Timeline → Roles), keeps the best round, and always stops: after at most three critiques, or sooner if nothing changes. | `agents/showrunner_v2.py` |
| **Reconstruction / Report** | Built from the best round. | `agents/reconstruction_*.py`, `agents/report_*.py` |

### Models

The routes are defined in `config/llm_models.json`, and `agents/llm_router.py` keeps every call within the free-tier
limits. It uses a persistent quota ledger, waits when a per-minute limit is reached, and moves to the next model on
the route when a daily limit is reached.

| Agents | Route (first choice → fallback) |
|---|---|
| Case Brief, ER, Timeline, Roles | `gemini-3.5-flash-lite` → local `qwen3.5:9b` (Ollama) |
| FIR, Text, Audio | Groq `openai/gpt-oss-20b` / `gpt-oss-120b` |
| Critique | Groq `openai/gpt-oss-120b` → `gpt-oss-20b` → local `llama3.1:8b` |
| Video | Gemini |

Setting `LLM_ROUTING=local` runs every agent on the local model. `LLM_LOCAL_ONLY=1` guarantees that no cloud API is
called.

### Design rules

- **The FIR is an allegation, not a fact.** Its statements become claims to test.
- **Field agents describe; they don't judge.** No roles and no cross-file identity at extraction time.
- **Uncertainty is kept.** Times are windows. What can't be settled is reported as an open question.
- **The Critique objects, the Showrunner decides, the owner fixes.** No component both judges and edits.
- **General, not fitted.** Event types name acts (TAKE, not STEAL). Prompts contain nothing specific to a test case.

---

## Repository layout

```
agents/              reasoning agents, LLM router and client, reconstruction and report builders
  field_agents/      FIR, text, audio and video extractors, manifest tools, the shared observation format
pipeline/            graph.py (the state graph), run_case.py (CLI), api.py (dashboard API), steps.py, tests
memory/              memory_store.py: the versioned SQLite store
config/              llm_models.json (models, routes, quotas), execution_profiles.json (baseline / optimized)
cases_design/        CASE_ATM_107: the purpose-built multimodal test case (FIR, 6 text files, interview, 3 clips)
scenarios/           four text-only scenarios in other domains, plus build and scoring scripts
docs/                the pipeline graph
check_setup.py       read-only setup check
forensynth_dashboard.html
RUNNING.md           detailed setup and run guide
```

Older modules from the rule-based phase are kept for comparison (`agents/entity_resolution.py`,
`agents/timeline_agent.py`, `agents/showrunner_agent.py`, `agents/scene_reconstruction_v3.py`,
`agents/explainability_report_v2.py`, `pipeline/pipeline`). `run_case.py --legacy` runs the old for-loop
orchestrator. The default path is the LangGraph pipeline.

---

## Setup

You need Python 3.10+ on Windows or Linux. Optional extras:

- [Ollama](https://ollama.com) for local models: `ollama pull qwen3.5:9b` and `ollama pull llama3.1:8b`.
- An NVIDIA GPU with a CUDA build of PyTorch, for Whisper and speaker separation.
- For video: `ffmpeg` and `ffprobe` on the PATH, plus a Gemini key.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -r agents/field_agents/requirements-audio.txt   # only if your cases have audio
cp .env.example .env              # then fill in your keys
python check_setup.py             # reads only: packages, keys (never their values), models, ffmpeg, GPU, disk
```

Keys go in `.env`: `GEMINI_API_KEY`, `GROQ_API_KEY` (or one key per agent) and `HF_TOKEN`. `HF_TOKEN` needs the
pyannote model terms accepted on Hugging Face. Without it, every speaker in a recording is treated as one voice.
**Never commit `.env`.**

[`RUNNING.md`](RUNNING.md) covers GPU setup, Ollama settings and every optional setting.

---

## Running a case

A case is one folder containing the evidence files and a `case_manifest.json`, which records how each file was
collected: device, place, start time as shown by the device, clock status and clock offset. The example to follow is
`cases_design/CASE_ATM_107/CASE_ATM_107/`. Keep any answer key **outside** the case folder.

```bash
# 0. new case only: write a manifest for the folder, then fill in the fields you know (unknown values stay null)
python agents/field_agents/evidence_manifest.py --scan path/to/CASE_X --case-id CASE_X

# 1. fingerprint the evidence and check the case
python agents/field_agents/evidence_manifest.py --fingerprint path/to/CASE_X/case_manifest.json
python check_setup.py --case path/to/CASE_X/case_manifest.json

# 2. run it
python pipeline/run_case.py --case CASE_X --manifest path/to/CASE_X/case_manifest.json --enable-video
```

Useful flags:

- `--enable-video`: run the video agent. It is off by default because it calls Gemini.
- `--skip-video`: skip the interactive reconstruction.
- `--skip-report`: skip the report.
- `--skip-eval`: skip scoring.
- `--no-llm`: run without any model calls.
- `--output DIR` / `--db FILE`: write somewhere other than `./output` and `./forensynth.db`.

To try the included test case:

```bash
python pipeline/run_case.py --case CASE_ATM_107 \
  --manifest cases_design/CASE_ATM_107/CASE_ATM_107/case_manifest.json --enable-video
```

Every model answer is cached. Rerunning a case, for example after a daily quota resets, only asks the questions not
yet answered.

### Dashboard

```bash
uvicorn pipeline.api:app --port 8000
```

Then open http://localhost:8000. On the **Case Manifest** card, choose the case folder. Only the manifest and the
files it lists are uploaded. Start the run, and the results appear on the page. You can also add a ground-truth file
to score the run once it finishes.

### Execution profiles

`FORENSYNTH_PROFILE=baseline` is the default. It sends one question per call and runs a full Critique every round.
`optimized` batches questions and reruns the Critique only on what changed. The profiles are defined in
`config/execution_profiles.json`.

---

## Test case and scenarios

- **CASE_ATM_107** is a ₹2,40,000 theft from a bank ATM, built for this project. It contains an FIR, an ATM journal,
  a safe-lock audit, a service ticket, a phone extraction, a clinic slip, a company letter, a police interview
  recording and three CCTV clips. Its traps include:
  - an FIR that names the wrong person;
  - a door camera whose clock runs slow and was never checked;
  - a guard who misremembers times;
  - an alibi spread across files;
  - a lock code shared by several people;
  - a phone number that links a call-log entry to a name in a letter.

  `cases_design/CASE_ATM_107.zip` also contains the case's ground truth, so anyone can reproduce the scoring. It is
  kept outside the case folder, so the pipeline never reads it.
- **Four text-only scenarios** in `scenarios/` cover an office file leak, a warehouse stock loss, a damaged school
  lab and a missing parcel. They span different domains and time zones. Their answer keys are kept out of the repo.

```bash
python scenarios/build_scenarios.py                     # rebuild the scenario files
python pipeline/offline_run.py --case SCN_PARCEL --manifest scenarios/SCN_PARCEL/case_manifest.json \
  --no-llm --output output/offline --db output/offline/f.db --skip-report --skip-eval
python scenarios/score_scenarios.py --case SCN_PARCEL --output output/scenarios   # after a live run
```

---

## Results on CASE_ATM_107

These are from the final live run (7 Dec 2026, baseline profile, video on), scored offline against the case's answer
key. The scoring used local sentence similarity and made no API calls.

| Area | Result |
|---|---|
| Output | 179 observations → 43 entities → 160 events. FIR claims: 16 supported, 2 contradicted, 12 unresolved, 4 not tested. |
| Grounding | evidence grounding 0.925, citation correctness 0.971, unsupported conclusion rate 0.011 |
| Honesty | 0 FIR allegations presented as observed fact; uncertainty handling 1.000 |
| Time | median timestamp error 0 s (93% within 5 s), temporal relation F1 0.813 |
| Weaker areas | claim verification macro-F1 0.111, role macro-F1 0.250, identity pairwise F1 0.119 |
| Review | Critique precision 0.923, recall 0.124 |
| Cost | 734 model calls, ~1.13 M tokens, 5 h 20 min wall time |

The run hit the cloud models' daily quota after the first review round, before the Showrunner's requested
Entity Resolution rerun. As a result, the final status is AMBIGUOUS. Most claim, role and identity errors are
cautious "unresolved" or "unknown" answers that a second round is designed to address.

---

## Tests

```bash
python -m pytest pipeline -q -p no:cacheprovider
```

The suite has 522 tests. They run with scripted model answers, so they need no model, no GPU and no network. The
end-to-end test blocks every connection.

---

## Data and privacy

- Send **only synthetic, non-confidential evidence** to free-tier cloud APIs. Some free tiers may use prompts for
  training. For real evidence, use `LLM_LOCAL_ONLY=1`.
- Answer keys and ground truth must stay outside case folders. Only the scorer reads them, and only after a run.
- Evidence files are fingerprinted (SHA-256), and the pipeline refuses altered files. The reconstruction plays
  viewing copies, never the originals.
- The system reports what the evidence shows and what remains open. **It never decides guilt.**

---

## Limitations

- The test cases are synthetic, because there is no public multimodal forensic dataset with ground truth.
- Free-tier quotas limit live runs to a few per day. A fresh run can differ from an earlier one, while a cached
  rerun reproduces it.
- The video agent depends on Gemini and has been checked on a small number of clips.
- Persons of interest are reported only implicitly, through roles and open questions.
- Evidence must be in English.
