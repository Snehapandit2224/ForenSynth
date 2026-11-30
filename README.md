# ForenSynth v2

Multimodal evidence (CCTV, call and statement recordings, emails, messages, machine logs and a
first report) in; a timeline with honest times, an explainability report, a schematic scene and
a decision trace out. The LLM proposes; deterministic checkers decide; everything is logged.

- Design: [docs/FORENSYNTH_V2_PROPOSAL.md](docs/FORENSYNTH_V2_PROPOSAL.md)
- Work plan and git workflow: [docs/V2_WORK_PLAN.md](docs/V2_WORK_PLAN.md)
- What changed since v1, and why: [docs/V2_AUDIT.md](docs/V2_AUDIT.md), [docs/HANDOFF.md](docs/HANDOFF.md)
- v1 (the 9 Dec demo and the baseline) is unchanged on branch `langraph+field_agents`.

## Set up (Windows, Python 3.9+)

```
py -3.9 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q          # 176 tests, no network, under a minute
.venv\Scripts\python -m forensynth guards  # CI guard checks G1-G10
```

## Try it: the demonstration case

A made-up case with every kind of evidence and scripted model replies (no API key needed):

```
.venv\Scripts\python -m forensynth demo runs\demo
.venv\Scripts\python -m forensynth run runs\demo\bundle --script runs\demo\script.json
```

Outputs go to `runs\DEMO-1\<run id>\`: `report.md`, `timeline.json`, `scene.svg`, `facts.json`,
`entities.json`, `findings.json`, `questions.json`, `trace.json`, `run_manifest.json`.

The demo ends with an **unresolved** question: two cameras show the exit 30 s apart and only one
shared event links their clocks, so the system reports both explanations instead of picking one.
Answer it as a reviewer:

```
.venv\Scripts\python -m forensynth answer runs\demo\bundle --script runs\demo\script.json ^
    --question Q-explanations --option H1-alt --by "your name" --reason "why"
```

Or pause and answer in the terminal: add `--pause` to `run`.

## Run a real case

1. Put the evidence files in a folder with a `case.yaml` manifest (proposal §4.0; only
   `manifest_version`, `case_id` and each source's `path` and `kind` are required; see
   `examples/demo_case.py` for a full manifest).
2. Choose a free model provider (copy `config.example.yaml` to `config.yaml`):
   - **Groq** or **Gemini** free tier: put `GROQ_API_KEY` / `GEMINI_API_KEY` in `.env`
   - **Ollama** (fully local): install Ollama and pull `qwen2.5:3b` and `qwen2.5vl:3b`
3. For recordings, install `faster-whisper` and set `asr_backend: faster_whisper`.
4. `.venv\Scripts\python -m forensynth run <bundle> --config config.yaml`

Every model reply is cached (`.cache/llm`), so re-runs are free and identical.

## Run on Google Colab with local 7B models (free)

Open `notebooks/colab_runner.ipynb` in Colab (browser, or VS Code with the Colab extension), choose
**Runtime → Change runtime type → T4 GPU**, and run all cells. It installs Ollama and downloads
`qwen2.5:7b` and `qwen2.5vl:7b` only the first time, keeps them on your Google Drive, and restores
them from Drive in later sessions. Text runs on local `qwen2.5:7b`. Video runs on Gemini 2.5 Flash
(free tier) if you add a `GEMINI_API_KEY` to Colab's Secrets (create it on a project without
billing), with `qwen2.5vl:7b` as a whole-case fallback; without a key, or with
`REAL_EVIDENCE = True`, video uses only the local Qwen model. A premium GPU is refused unless you
allow it; the runtime disconnects at the end. The branch must be pushed to GitHub first (the
notebook clones it); for a private repo, add a `GITHUB_TOKEN` in Colab's Secrets panel.

## Evaluate

```
.venv\Scripts\python -m forensynth eval   <bundle> --key key.json --config config.yaml
.venv\Scripts\python -m forensynth ablate <bundle> --key key.json --config config.yaml
```

The answer-key format is in `forensynth/eval/metrics.py`. The locked test split runs once
(`forensynth/eval/harness.py:run_split`).

## Layout

| Path | What |
|---|---|
| `forensynth/models/` | The shared contract (pydantic). Changes need both developers. |
| `forensynth/manifest.py`, `locker.py`, `media.py` | Input bundle, evidence locker (write-once), media helpers |
| `forensynth/agents/` | Case Brief, text / audio / video agents (pass A), labelling, checklist (pass B) |
| `forensynth/er/` | Entity resolution: proposals + identity checker |
| `forensynth/timeline/` | Same-moment links, STN solver with clock offsets, rival explanations, events |
| `forensynth/critique.py`, `showrunner.py` | Meaning-level findings; the planner and its guards |
| `forensynth/report.py`, `pipeline.py`, `cli.py` | Report and scene, the LangGraph pipeline, the command line |
| `forensynth/eval/`, `guards.py` | Evaluation harness and ablations; CI guards |
| `schemas/` | Case schemas and the domain-only term list: the only place domain knowledge lives |
| `examples/demo_case.py` | The demonstration case builder |
| `tests/` | Unit, regression, end-to-end and guard tests |
