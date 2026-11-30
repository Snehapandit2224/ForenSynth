# Handoff log

Newest entry at the top. Every pull request into `v2-design` adds one entry, using the template
in `docs/V2_WORK_PLAN.md` §5.

---

## [assessment] Two bugs fixed; fewer calls; better frames and clock checks, 29 Nov 2026
**Branch:** v2-design (not committed yet)
**Contract touched?** No (`forensynth/models/` unchanged). Schema files gain `compatible_types`;
config gains `frame_selection`, `ocr_backend`, `llm.reserve_calls`, `thresholds.short_text_chars`.
**Bugs fixed:**
- Re-look: used to append the question to the whole kind's watch-list and re-run the checklist on
  EVERY video/audio source (all cache misses), appending cards under the SAME card ids. Now asks only
  the target source(s), only that question; numbering continues; the case watch-list is unchanged.
- First-report claims: matched to cards on the first 30 characters of a quote, so a paraphrase or
  a multi-sentence claim stayed "untested". Now `quote_overlap` (shorter quote inside the longer,
  fuzzy >= 90), restricted to the claim's own source; supported if any matched card's event is
  backed by a non-first-report source.
- `rpm: 0` / `tpm: 0` crashed the throttle; 0 now means no limit.
**Improvements (no extra model calls):**
- Activity-based overview frames (`frame_selection: activity`, default): a third of the 16 frames
  spread evenly, the rest where the picture changes most (frame differencing, no model), kept
  apart. Used by pass A and the checklist; person counts stay evenly sampled.
- Overlay OCR cross-check (`ocr_backend: tesseract`, on in the Colab config; setup installs
  Tesseract only if missing): OCR at the times the model read the clock; > 1 s disagreement ->
  `overlay_reading_disputed` (major) and the overlay is not used for that clip.
- `compatible_types` in schemas ([exit, flee]; robbery [threaten, assault]; chain snatching
  [snatch, assault]): same-moment candidates may pair them; the model and solver still decide.
  Proposal §6.5.2 updated, §17 row 54.
- `llm.reserve_calls: 20`: field agents can't spend the last 20 calls of the main client, so the
  Brief/label/ER/same-moment/Critique/planner never starve. A separate video client is exempt.
- Short documents (<= 2,000 chars: SMS, chats, short emails) read several to a call (capped by
  `chunk_chars`), matched back by source key; a document missing from the reply is read alone.
  `call_batch` gains `max_chars` and per-item call records (provenance per card).
**Tests added:** `tests/test_assessment_fixes.py` (14). Suite: 176 passed; guards: 0 violations.
**Not tested here:** real Tesseract on real overlays (not installed locally); the scripted OCR
backend tests the logic.

---

## [role-match] Plural and joined role words; rephrased roles mapped by the model, 29 Nov 2026
**Branch:** v2-design (not committed yet)
**Contract touched? Yes:** `Card.mapped_roles` (mention -> schema role name, set by labelling).
New optional field; SCHEMA_VERSION 2.2 -> 2.3. Review together.
**What changed:**
- `CaseSchema.role_of` matches each alias's written forms exactly: spaced, hyphenated or joined,
  singular or plural (passers-by, passersby, lookouts, eye-witnesses). Deliberately no stemmer:
  "witnessed", "suspicious man" and "a wit" must not match a role.
- Labelling (prompt lb-2) also maps stated role phrases that no alias matches ("someone passing
  by") to a schema role or "none", in the same call (no extra calls). The checker keeps a mapping
  only if the role exists in the schema; others are noted and left unmapped. Re-labelling clears
  old mappings.
- Timeline role records carry `mapped_by` (alias / model). Reports and role-clash findings quote the
  source's words and add "(read as witness by the model)" for a model mapping.
**Tests added:** `tests/test_lookout.py` (alias forms, mapping checker, model-reading wording).
Suite: 162 passed; guards: 0 violations.

---

## [present] "In view" is not "a witness": lookout scenario, 29 Nov 2026
**Branch:** v2-design (not committed yet)
**Contract touched? Yes:** participation part `bystander` renamed `present` (`models/core.py` Part,
`agents/base.py` PARTS). SCHEMA_VERSION 2.1 -> 2.2. Proposal §4.4 updated, §17 row 53.
**What changed:**
- The video prompt's example and the video agent's default part were `bystander`, which pre-judged
  anyone in view (a lookout included) as uninvolved. Now `present`: in view or mentioned, no role
  implied. Prompt versions tx-3, au-3, vd-3 (old cached answers are not reused).
- A "nobody saw" claim (`claim_about_witnesses`) is no longer contradicted just because someone else
  is in view. Others in view (excluding the speaker and unidentified placeholders) make it
  `unresolved`; it is `contradicted` only when a source states one of them is a witness.
- Schemas: `accused` gains aliases lookout, look-out, accomplice; `witness` gains passerby.
- Bug fixed: `CaseSchema.role_of` never matched hyphenated aliases ("passer-by"); phrase and alias
  are now normalised the same way.
**Tests added:** `tests/test_lookout.py` (9); `test_timeline` claim test updated to the new rule.
Suite: 148 passed; guards: 0 violations.

---

## [roles] Stated roles, carried with their source, never identity, 29 Nov 2026
**Branch:** v2-design (not committed yet)
**Contract touched? Yes:** `Card.described_roles` (mention -> role words as written). New optional
field; SCHEMA_VERSION 2.0 -> 2.1. Review together.
**What changed:**
- Text and audio prompts (tx-2, au-2) ask for `described_roles` ONLY when the evidence states a
  role ("the accused", "a witness"); code keeps a role only if its words appear in the source.
  The video agent never assigns roles (cameras don't state them).
- Schemas: roles gain `aliases` (suspect -> accused, eyewitness -> witness, ...) and each schema
  lists `role_conflicts` (accused/witness, accused/victim or complainant). Data, not code.
- Timeline: event participants get `role_hint` + `role_source` (the card that states it);
  `TimelineResult.described_roles` lists every stated role per person with its source. Roles move
  to a person only through an accepted identity merge (ID2+), never over a possible (ID1) link.
- Critique: `role_clash` (major) when one person is described in conflicting roles: a finding,
  never a veto on the merge (I4).
- Report: "Person A is described as 'the accused' in S01; 'a witness' in S02 (stated by those
  sources, not concluded)"; events add "described as '...' in S01" for an identified actor.
- ER is unchanged: it never uses roles.
**Tests added:** `tests/test_roles.py` (5). Suite: 139 passed; guards: 0 violations.

---

## [text-audio] Long documents and transcripts split; voice prints; English default, 29 Nov 2026
**Branch:** v2-design (not committed yet)
**What changed:**
- Text agent: documents longer than `thresholds.chunk_chars` (10,000 characters, ~2,500 tokens:
  safe for an 8k context) are read in overlapping parts broken at paragraph or line ends; one
  call per part; cards repeated in an overlap kept once; quotes still checked against the whole
  document; a failed part is a finding and the other parts' cards are kept.
- Audio agent: long transcripts split the same way at whole lines (never inside a segment);
  speakers' self-identification merged across parts. Transcription language `asr_language: en`
  by default; a source's own `language` overrides it.
- Voice prints: `voice_backend: speechbrain` (ECAPA, free, local) computes one print per speaker
  label from that speaker's segments of >= 2 s. Recordings whose speakers were not separated
  (diarization off and one label, unless case.yaml says `meta: {speakers: 1}`) are marked
  `diarized: false`; ER then counts their voice match only as a WEAK cue (ID1), since one print
  may mix several voices.
- Colab config: voice prints on, English; `requirements-colab.txt` adds speechbrain.
**Tests added:** `tests/test_chunking_voice.py` (7). Suite: 134 passed; guards: 0 violations.
**Not tested here:** the real SpeechBrain and faster-whisper backends (not installed locally);
the first Colab run exercises them.

---

## [video-agent] Tool loop ported from v1; Gemini main + Qwen whole-case fallback, 29 Nov 2026
**Branch:** v2-design (not committed yet)
**What changed:**
- `agents/video.py` is an agent again (v1's design, v2's rules): up to `video_max_steps` (4) calls
  per clip; each step calls ONE tool or answers; the last step must answer. Tools: overlay, crop
  (original resolution), frames, rewatch, enhance (CLAHE beside the original, documented),
  check_clock (deterministic checker), validate (v2 card format). Not ported: the closed domain
  vocabulary and `known_people` (cross-clip identity belongs to ER, I4).
- Final answers are validated (people P1..Pn per clip, every mention one of them, times inside the
  clip, a "cards" list required); a rejected answer goes back with its errors.
- Clip quality measured (sharpness, brightness, contrast); low-quality clips flag their cards.
- Separate video model: `video_llm` (e.g. Gemini 2.5 Flash) and `video_fallback_llm` (e.g.
  qwen2.5vl:7b). If the video model is unavailable on ANY clip, every clip of the case is re-read
  with the fallback (one video model per case), recorded as a `model_fallback` finding and in the
  run manifest. `video_fallback: off` records the failure instead; the evaluation harness forces
  it off, and `evaluate_run` reports `complete` and `video_model`.
- The checklist (pass B) uses the case's active video model. Prompt version vd-2.
- Colab: Gemini for video only if a `GEMINI_API_KEY` is in Colab Secrets and `REAL_EVIDENCE` is
  False; otherwise local qwen2.5vl:7b only. Use an AI Studio key on a project WITHOUT billing.
**Tests added:** `tests/test_video_agent.py` (8). Suite: 127 passed; guards: 0 violations.
**Found while testing:** a tool call at the last step used to count as an empty answer (no cards,
no error); now it is a processing failure.

---

## [colab] Colab runner with local 7B models through Ollama, 29 Nov 2026
**Branch:** v2-design (not committed yet)
**What changed:** `notebooks/colab_runner.ipynb` (run all cells on a T4 GPU runtime),
`notebooks/colab_setup_ollama.sh` (idempotent: Ollama installed and models pulled only the first
time, cached on Google Drive, restored from Drive later; served from local disk; bound to
127.0.0.1 only), `config.colab.yaml` (provider ollama, qwen2.5:7b + qwen2.5vl:7b, batch 10,
faster-whisper), `requirements-colab.txt` (adds only missing packages; never pins numpy on Colab).
Free-only guard: hosted-API keys removed from the runtime, premium GPUs refused unless allowed,
runtime disconnected at the end. Speech model cached on Drive via HF_HOME.
**Not tested here:** Colab cannot be run from this machine. Checked locally: script syntax, config
loads, notebook JSON valid. First real run will show download times, GPU memory and model quality.
**Needs:** the branch pushed to GitHub (the notebook clones it); a GITHUB_TOKEN secret if the repo is private.

---

## [v2-batching] Fewer model calls: batching, throttle, stage budgets, Ollama options, 28 Nov 2026
**Branch:** v2-design (not committed yet)
**What changed:**
- `LLMClient.call_batch`: many items per call (20; 10 on Ollama), sorted and chunked so batches and
  cache keys are stable; an item with no valid answer returns None and the checker evaluates it.
  The scripted provider still answers per item, so test scripts are unchanged.
- Throttle: waits *before* a call that would cross requests/min or tokens/min (provider free-tier
  defaults, overridable), instead of retrying after 429s.
- Per-stage budgets (`er.propose`, `moment.propose`: 15 each) so ER can't starve the Critique/planner.
- ER: pairs the model can't change (no verified cue, or a cannot-link rule) are decided without
  asking; the rest go out in batches. With the identity checker off (ablation) every pair is asked.
- Same-moment: pairs that can't fit even at maximum clock offsets are dropped before asking
  (same recorder = no clock slack); nearest match per source first; one batch per event type.
  Near misses with compatible actors are reported as `time_clash`, never dropped silently
  (`thresholds.near_miss_window_s`).
- Ollama: `num_ctx` 8192, fixed `seed`, JSON-schema `format`, `keep_alive`.
**Effect:** demo case 44 -> 19 network calls with identical results; a realistic case is estimated
at ~330-580 -> ~50-60 calls.
**Follow-up (same day), two safeguards:**
- Batched answers are matched by the KEY the model repeats, never by position; missing, unknown or
  repeated keys are discarded (that item falls back to the checker) and counted in the trace.
  Prompt versions bumped (er-2, mo-2) so old cached answers are not reused.
- Same-looking acts on different clocks about a whole number of half-hours apart (wrong timezone,
  AM/PM, daylight saving) are reported as `possible_clock_error` instead of being dropped by the
  time pruning.
- To measure batching's cost on real data: run validation with `batch_size: 1` and `20` and compare
  ER and same-moment decisions.
**Tests added:** `tests/test_batching.py` (12), 2 timeline tests. Suite: 119 passed; guards: 0 violations.

---

## [v2-build] First full implementation of v2, 28 Nov 2026
**Branch:** v2-design (not committed yet)
**What changed:** v1's code, outputs and old cases were removed from this branch (kept on
`langraph+field_agents`; decisions in `docs/V2_AUDIT.md`). v2 was built from the proposal as the
`forensynth/` package, with tests for every component (105 tests, no network):

| Work plan task | Status | Where |
|---|---|---|
| F1 input contract | done | `models/manifest.py`, `manifest.py` |
| F3, F4 data model, levels | done | `models/`, `levels.py` |
| F5, F6 audit | done (condensed) | `docs/V2_AUDIT.md` |
| F7 shared LLM client (cache, budget, retries, injection guard, Groq/Gemini/Ollama/scripted/replay) | done | `llm/` |
| F8 guards G1-G6, G10 (+ planted-violation tests) | done | `guards.py`, `tests/test_guards_and_invariants.py` |
| A1 evidence locker (write-once), run store | done | `locker.py`, `store.py`, `media.py` |
| A2 text / audio / video agents (pass A) | done | `agents/` |
| B9 schema library, Case Brief, labelling | done | `schemas/`, `agents/case_brief.py`, `agents/label.py` |
| A5 pass B checklist + person counts | done (RT-DETR backend optional) | `agents/checklist.py`, `agents/video.py` |
| A4a, A4 ER (propose-check, R1-R5, whole-group, split check) | done | `er/` |
| B1 STN solver, B2 timeline, B3 rival explanations | done | `timeline/` |
| B4 Critique, B5 Showrunner, B6 human review | done | `critique.py`, `showrunner.py`, `pipeline.py` |
| B7 report, sentence checker, schematic scene | done | `report.py` |
| J1 thin end-to-end | done | `examples/demo_case.py`, `tests/test_end_to_end.py` |
| A7 evaluation harness, A8 ablations | done | `eval/` |
| P0 tasks (v1 branch), A9, A10, B10, J2 | not started | need the mentor's input, live models and datasets |

**Contract touched?** Yes: created (`forensynth/models/`, SCHEMA_VERSION 2.0). Review it together
before building on it (J0).
**How to run:** see README.md (`python -m forensynth demo runs\demo`, then `run`).
**Known limits / TODO:**
- No live model has been run yet: prompts are untested against Groq/Gemini/Ollama output; expect
  prompt fixes on validation data (bump the prompt version in `prompts.py` when you do).
- faster-whisper, pyannote and RT-DETR backends are written but not installed or exercised here.
- Overlay OCR is not installed: the video model reads the on-screen clock; code checks it.
- The generator (v1) is not ported: it must emit case bundles before it can feed evaluation.
- Thresholds are defaults, not yet set on validation data.
**Unblocks:** everything downstream of the input; the mentor's input only needs a `case.yaml`.
**Questions for the other person:** review `forensynth/models/` and the demo report together.

---

## [setup] Proposal v1.1 and work plan v1.1, 28 Nov 2026
**Branch:** v2-design
**What changed:** the proposal gains the project critique and related-work review (§17 rows
30-52, §18): real-data checks (MEVA, UCA), compatibility evidence for same-moment links,
constraints never on event ids, separate event and identity levels in statements, two clocks per
video file, declared offsets, drift limitation, RT-DETR person counts, optional Holmes-VAU, ER
split step, three-part report scoring, expected wins fixed in advance, decision owners, licences
and ethics, and a related-work table. The work plan shares the critical path (Case Brief and
labelling moved to B as **B9**; CI guards moved to A), moves the shared LLM client to the start
(**F7**), adds P0-A3, A10, B10 and optional A9, adopts the refactor/removal rule and small steps
behind switches, and adds a code map (§6). `FORENSYNTH_CONTEXT.md` and the Word guide are now
marked superseded.
**Contract touched?** Not yet in code. The spec for F1, F3 and F4 changed (manifest fields, card
timing and coverage, constraints referencing cards only, §5.4).
**Unblocks:** nothing new; F1, F3, F4 can still start.
**Questions for the other person:** fill in the names; assign owners and dates to D1-D9
(proposal §16.1); check the MEVA and UCA licences (D8).

---

## [setup] Design documents and work plan, 27 Nov 2026
**Branch:** v2-design
**What changed:** added `docs/FORENSYNTH_V2_PROPOSAL.md` (final design v1.0),
`docs/V2_WORK_PLAN.md` (tasks, owners, dependencies, timeline, git workflow), this log,
`docs/FORENSYNTH_CONTEXT.md` (short context), `docs/ForenSynth_Design_Guide.docx` (plain-language
guide, partly out of date: proposal §17), and `CLAUDE.md`.
**Contract touched?** No code yet. The input contract is specified in proposal §4.0.
**How to run:** nothing to run yet.
**Unblocks:** F1, F3 (A) and F4 (B) can start.
**Questions for the other person:** fill in the A/B names at the top of the work plan; decide
proposal §16.1 D2-D6.
