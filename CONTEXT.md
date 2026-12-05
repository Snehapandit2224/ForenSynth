# ForenSynth — handover context

Written 5 Dec 2026 for a fresh Claude session. Read this first, then `RUNNING.md`.
Everything below is the state at hand-over; verify file/function names before relying on them.

---

## 0. Start here (state right now)

- **Branch:** `langraph+field_agents`. Last commit `9cf4d8c`. **A large amount of work since then is NOT committed**
  (see §9). The user has not yet said to commit it. Ask before committing.
- **Tests:** `.venv\Scripts\python.exe -m pytest pipeline -q` → **325 passed** (no model, no GPU; scripted LLMs).
- **Where we are:** FIR agent, Case Brief, audio agent and text agent have each been run on the real test case and
  fixed. **Next step: test the video agent** on `cases_design/CASE_ATM_001/CASE_ATM_001/video/` (3 clips now present).
- **Groq daily quota** for `openai/gpt-oss-20b` was used up on 5 Dec by testing; the text/FIR agents now fall back to
  `openai/gpt-oss-120b` automatically. Quotas reset daily.

---

## 1. The user — how to work with them

- Student building ForenSynth (forensic evidence analyser + event reconstructor) with a teammate.
  Casual writing style ("plzz", "soo"); wants things to *work*, is short on time.
- **Ask before running anything that calls a model or uses the GPU** unless they asked for that run.
  ("DONT RUN ANYTHING YET" was said earlier.) Running the pytest suite is fine.
- **Never commit unless asked. Never commit `.env` or secrets. Never read `.env` values.**
- **Everything must be general, never fitted to the test case** — no case names, places or numbers in prompts,
  rules or examples. Examples in prompts must come from a *different* kind of case. The user explicitly called out
  a hard-coded rule once ("this is a bit hardcoded dont u think") — the fix was "model decides, code checks".
- Design principle they agreed: **the LLM reasons; code verifies, counts, and does deterministic things**.
  Don't add a code check per bug; add a few *invariants* that cover a class of errors. Prefer fixing the cause
  (prompt / pipeline design) over patching.
- **English only.** No human-review/human-decision steps in the pipeline.
- When asked for bugs: give a table of bug / cause / fix, then ask before fixing.
- Laptop safety matters to them (GPU heat). The pipeline has a heat guard (§6).
- Don't use the old cases (Case 001/009/010, old ATM cases) to shape advice. Don't look at the v2 proposal doc.
- The user's email is private — never put it anywhere.

---

## 2. What ForenSynth is

Evidence in (FIR + text + audio + video, described by a `case_manifest.json`) → LangGraph pipeline → an interactive
reconstruction (HTML), a report (HTML + PDF) with every agent's reasoning, and everything in SQLite (`forensynth.db`).

**Pipeline** (`pipeline/graph.py`, driven by `pipeline/run_case.py` or the dashboard via `pipeline/api.py`):

```
fir_intake → case_brief → text / audio / video intake → merge_evidence → load_case
  → er → timeline → roles → critique → showrunner → {er | timeline | roles | open_questions | finalize}
finalize (keeps the best round) → reconstruction → report → eval
```

| Step | Model | Runs on | File |
|---|---|---|---|
| FIR agent | Groq `gpt-oss-20b` (fallback 120b) | cloud | `agents/field_agents/text agent/fir_agent.py` |
| Case Brief | Ollama `qwen3.5:9b` | local GPU | `agents/case_brief_agent.py` |
| Text agent | Groq 20b (fallback 120b); logs read by code | cloud | `agents/field_agents/text agent/text_agent.py` |
| Audio agent | Whisper `small` + pyannote (GPU), then Groq **120b** (fallback 20b) | GPU + cloud | `agents/field_agents/audio_agent.py` |
| Video agent | Gemini + ffmpeg | cloud + CPU | `agents/field_agents/video_agent/` |
| ER, Timeline, Roles | Qwen | GPU | `er_agent.py`+`identity_graph.py`, `timeline_llm_agent.py`+`event_graph.py`, `roles_agent.py` |
| Critique | `llama3.1:8b` (different family on purpose) | GPU | `critique_llm_agent.py`, `critique_checks.py` |
| Showrunner | none (code only) | CPU | `showrunner_v2.py` |
| Reconstruction / Report | code + optional Qwen wording | CPU/GPU | `reconstruction_*.py`, `report_*.py` |

Critique design (agreed with the user): a different model family from the agents (so it doesn't share their blind
spots), targeted questions only (identity, same event, cause, order, claim, role, role vs FIR, story — case against
first), it **objects, never edits**; each finding has an owner + fix; the **Showrunner decides** reruns.

Key ideas: FIR claims are *allegations* tested against evidence (FIR observations carry `fir_derived: true` so the FIR
never confirms itself). Case Brief writes `<case>_schema.json` (event-type labels only, for extractors — no names or
story) and `<case>_claims.json` (claims to test, for Timeline and Critique only). Showrunner reruns only the earliest
owner of a problem, max 3 rounds, never steps backwards (keeps the best round). Reasoning trails record every call.

Setup is done: ffmpeg on PATH, `google-genai`, PyTorch CUDA build (`torch 2.13.0+cu130`, RTX 5050 Laptop 8 GB).
Check with `.venv\Scripts\python.exe check_setup.py` (read-only). `llama3.1:8b` may still need `ollama pull`.

---

## 3. The test case: CASE_ATM_107 (the ground-truth doc calls it CASE_ATM_102a)

Folder: `cases_design/CASE_ATM_001/CASE_ATM_001/` — `case_manifest.json` (case_id `CASE_ATM_107`), `fir.txt`,
`text/` (6 files), `audio/interview_01.wav`, `video/door_0859.mp4, door_0917.mp4, shop_0919.mp4`.
Answer keys: `cases_design/CASE_ATM_001/answer_keys/` (never give to the system). Story doc: `CASE_ATM_102a Ground Truth.docx` (repo root).

**Story:** 20 Nov 2026, ₹2,40,000 taken from cassette 2 of a Deccan Cooperative Bank ATM (100 Feet Road, Indiranagar).
A CashLink technician visit was booked for 09:00, assigned to **Suresh Naidu** (TECH-0417), who was ill, messaged dispatch
at 07:30 and was registering at a clinic 3 km away at 09:05. **Arjun Rao**, a former CashLink tech who kept the keys and
uniform and knew the shared lock code (user 03), heard about the booking/fever/dead camera on a call from Suresh the
evening before (20:02:14), turned up at 09:01 in uniform, was let in by the guard Ramesh Gowda, emptied the cassette,
left 09:19. Interior camera dead since 17/11. Door camera runs 120 s slow (manifest offset null). The guard misremembers
times (says ~9:30 / ~9:45). FIR (by branch manager Venkatesh Murthy) wrongly accuses Suresh at "about 9:30".

**Correct answer:** Suresh did not do it; an unidentified person in CashLink clothing did; Arjun Rao is the leading
*person of interest* (knowledge + means, but nothing places him there) — not "the thief".

Traps: description ≠ named person ("the CashLink technician" must never be merged with Suresh); shared lock code;
slow clock; alibi spread across files; phone number join (+91 97411 58264 = "Arjun CL" in the call log = Arjun Rao in
CashLink's letter; +91 98860 41730 = Suresh).

Other test case: `cases_design/CASE_CORP_301/` (corporate espionage; text + FIR only, media not made).

---

## 4. What was done this session (chronological, with outcomes)

1. **Installed** ffmpeg, google-genai, CUDA PyTorch (done earlier, verified).
2. **Assessed the ATM case** vs the system. Gaps found: no person-of-interest ranking (fix 2, *designed, not built* — §8),
   phone numbers only attached to authors (fix 1, done), witness recalled times too narrow (fix 3, done).
3. **Fix 1 – phone numbers for everyone** (`text_agent.py` `people_contacts`, `adjacent_contacts`, `event_contacts`;
   obs field `entity_contacts`; `identity_graph.py` reads it for actors and passive mentions → "same phone" clue).
   A number is kept only if written in the text; a number given to two people is dropped; the author's own number is never given to others.
4. **Fix 3 – recalled times** (`event_graph.py` `recalled_later`, `RECALLED_APPROX_SLACK` 3600 s, `RECALLED_STATED_SLACK`
   1800 s, `RECALLED_AFTER_SEC` 24 h): a time a *person* gives ≥1 day after the event gets a wide window; FIR times are NOT widened.
5. **Pushed a clean snapshot** to `https://github.com/Snehapandit2224/ForenSynth.git` (remote `forensynth`, local branch
   `forensynth-main`, commit `e2dc912`, 106 files) on top of that repo's existing history (no force). `.gitignore` was
   rewritten to exclude outputs, media (`Evidence Generation 2/`), answer keys, the research paper, old cases, debug scripts.
6. **Audio agent** — ran on the guard's interview many times (`output/audio_check*`). Diarization was always perfect.
   Fixes (all general): Whisper default `small` (`WHISPER_MODEL`); prompt rules (negative facts, answers mean what they
   answer, day from the question, "930" = 9:30); follow-up questions for unused lines (`FOLLOW_UPS` 2); smaller parts
   (`TRANSCRIPT_CHUNK_CHARS` 1500 — Groq free tier 8000 tokens/min); earlier context per part (`earlier_context`);
   code works out **named days** from the recording date (`named_days`; relative words "tomorrow/yesterday" are NOT
   listed — they're relative to the day being talked about); checks: speaker can't be doer of a "he/she" line
   (`speaker_tells_of_another`), a self-stated name must be in that speaker's own "I am…" line, "nobody" isn't a person,
   multi-line quotes accepted (`plain_words`), a line asked about only for its clock time can't create new observations,
   plans dated before they were made are sent back (`recheck_plans`, `planned_at` field), answers about the past marked
   "now" become "earlier" (`_PAST`/`_PRESENT`), introduced names via a model question checked by code
   (`ask_who_is_named`, `name_in`) — a hard-coded "Statement of…" rule was removed at the user's request.
   Model: `AUDIO_GROQ_MODEL` default `openai/gpt-oss-120b` (20b got doers wrong); falls back to 20b on daily limit.
   **Last audio run** `output/audio_check_final/` (on the user's regenerated recording) was good; the "tomorrow" bug was
   fixed after it and NOT rerun. User re-recorded the interview (script edits suggested: "the CashLink" typo, split
   "Done, sir." sentence, etc.). File is now `audio/interview_01.wav`. **User said do not rerun the audio agent.**
7. **FIR agent + Case Brief** — ran on the case FIR (`output/fir_brief_check*`, best = `_v3`). Fixes:
   - Bug 1 (critical): "the CashLink technician" was turned into Suresh Naidu by the final "review" pass. Fixed by:
     prompt rule (a description is a new person unless the text says so; example from another domain), removed
     "use a PEOPLE id whenever it *could* be them", invariant `in_sentence` / `keep_actors_in_sentence` (a named doer
     must be named in the sentence, or a pronoun in the statement's own quote, or the informant in first person),
     the review pass may not bring in such a doer. A fact with no stated doer gets no invented person.
   - Bug 2: "about 9:30" → ±15 min window (`APPROX_SEC` 900, best estimate kept); tellings (COMMUNICATE by the teller)
     don't get the incident time; a single time is a timestamp, never a zero-width window.
   - Others: organisations named only in "identity" get it as name + merge (`org_name`); "complainant" role; a short
     follow-up question "who lost it — informant or an organisation?" (`who_lost_it`, `_WHO_LOST_PROMPT`; Groq failed
     on the last real run, so unverified on real data); "since 17/11" → that day's window; whole-sentence copies dropped and
     first-person rewritten (`drop_whole_sentence_copies`); "I believe…" incident times marked inferred, confidence ≤0.5;
     machines/devices can be doers. A `date_from` field was tried, the model ignored it, the user asked to remove it — removed.
   - Case Brief: crash fixed (local var `note` shadowed the trail function); claims must name who (`_NOT_NAMED`);
     when-questions "if ever"; repeats merged (`merge_repeats`, token_sort_ratio ≥92); case event types only for
     statements of their parent kind; "taken" vs "copied or taken"; "at about 09:30" claim with window; new
     `pipeline/test_case_brief.py` (it had no tests).
   - Still: Case Brief makes ~43 claims; Groq varies run to run (sentences it fails on are kept word for word).
8. **Memory store check** (`memory/memory_store.py`): all 21 tables round-trip real outputs. Fixed: full FIR record
   (people, statements, status, warnings) now stored in `fir_records.record_json` with an auto-migration for old DBs
   (`_ADDED_COLUMNS`); report's FIR "dropped" list was always empty (steps.py read `dropped_json`); DB default path now
   the project folder's (`run_case.py`, `graph.py`) so runs and dashboard use the same file. `DATABASE_URL` in `.env`
   is unused (only old `setup/setupdb.py`). Current `forensynth.db` holds only old data; new tables appear on first run.
   Standalone agent CLIs write JSON only; the pipeline writes the DB.
9. **Text agent** — ran on the 6 text files (`output/text_check*`, best = **`_v5`**). Fixes:
   - Logs read **by code** (`log_rows`): CSV with a time column or lines starting with a timestamp → one observation per
     row, clock offset applied, actor = user/account column else device, event_type OTHER, `extraction: "log_rows"`.
     (The model had stopped at row 32 of 66 and lost the whole theft sequence.)
   - Unused-line follow-ups (`unused_doc_lines`, `TEXT_FOLLOW_UPS` 2): lines with a date, list items, table rows with a
     digit that no quote uses; a quote summing up a block doesn't "use" each line (length ≤1.6× rule — verify_quote's
     fuzzy match works both ways); stops when it stops helping; list-item guidance in the follow-up prompt.
   - Duplicates (`same_observation`): same time and same quote / contained quote with same words / ≥92 similar words by same doer.
   - Prompt: each table/chat row and list item its own observation; but a form/slip = ONE occasion; scheduled/booked/due =
     planned; "Assigned … to X": X is a recipient. Code: `_PLANNED` regex (narrow: "scheduled for/on/at/:", "scheduled visit", …).
   - `passive_doer`: "…was raised by X" names the doer, only for its own verb.
   - Text and FIR agents: `GROQ_FALLBACK_MODEL` (default 120b) when 20b's daily limit hits; call budget `max(30, 4*docs)`.
   - Result v5: all log rows; all 5 calls incl. 20:02:14 to "Arjun CL" +91 97411 58264; both WhatsApp messages; six
     technicians itemised with numbers, Arjun Rao "did not return key set KS-17 and uniform jacket"; clinic 09:05 + 09:22;
     ticket visit planned. Missed once: "keys common to all ATMs of this model". v5 used the 120b model.

---

## 5. Gotchas (important)

- **The Bash tool mangles backslashes inside heredocs** (`\\n` became newlines, `\\b` became a backspace char). For
  Python edits with escapes use the **Edit** tool, not `python - <<EOF` with replacements. After any scripted edit,
  check: `grep -c $'[\x01-\x08\x0b\x0c\x0e-\x1f]' file` must be 0.
- `_STORY_PROMPT` (FIR) and `_BASE_PROMPT` (text) are **f-strings**: JSON braces in examples must be doubled.
- Groq free tier: 8000 tokens/min per model (long prompts truncate JSON → split work into parts); 200k tokens/day for
  120b; separate daily quota per model. `GroqJSON(fallback_model=...)` switches on a daily-limit error.
- `verify_quote` fuzzy partial match is symmetric (short in long matches both ways).
- The case manifest is validated as a whole: missing files anywhere make the text agent refuse.
- GPU heat guard: `GPU_MAX_TEMP` 83 / `GPU_RESUME_TEMP` 72 (pauses before local model questions). Case Brief hit 85–86 °C;
  the guard handled it. Suggest a cooling pad or `GPU_MAX_TEMP=78`.
- ER's code rule auto-joins clues starting with "same phone"/"same name" — new clue wordings must not start with those
  (e.g. "one name written two ways", "introduced by another speaker…" are deliberately different).
- Windows paths have spaces; the folder `text agent` has a space.

---

## 6. How to run things (from the project root)

```
.venv\Scripts\python.exe -m pytest pipeline -q                         # tests, no models
.venv\Scripts\python.exe check_setup.py                                # read-only setup check
.venv\Scripts\python.exe "agents/field_agents/text agent/fir_agent.py" --case-id CASE_ATM_107 --input cases_design/CASE_ATM_001/CASE_ATM_001/fir.txt --evidence-id E1 --output output/<dir>
.venv\Scripts\python.exe agents/case_brief_agent.py --fir-record output/<dir>/CASE_ATM_107_fir.json --output output/<dir>
.venv\Scripts\python.exe "agents/field_agents/text agent/text_agent.py" --case-id CASE_ATM_107_TEXT --manifest cases_design/CASE_ATM_001/CASE_ATM_001/case_manifest.json --schema output/fir_brief_check_v3/CASE_ATM_107_schema.json --reference-date 2026-11-20 --output output/<dir>
.venv\Scripts\python.exe agents/field_agents/audio_agent.py --input <wav> --case-id X --case-base-time 2026-11-23T14:00:00 --location "..." --source interview_01 --language en --output output/<dir>
.venv\Scripts\python.exe pipeline\run_case.py --case CASE_ATM_107 --manifest cases_design/CASE_ATM_001/CASE_ATM_001/case_manifest.json --enable-video
```

Video agent: see `agents/field_agents/video_agent/README.md` and `video_agent/run.py`; needs `GEMINI_API_KEY` in `.env`
and ffmpeg on PATH (both set up). The pipeline runs it via `pipeline/graph.py` (video intake node).

---

## 7. Outputs from this session (all under `output/`, git-ignored)

- `fir_brief_check/` (first FIR + brief, bugs), `fir_brief_check_v2/`, **`fir_brief_check_v3/`** (best; its
  `CASE_ATM_107_schema.json` is what the text agent was run with).
- `audio_check/` … `audio_check_v10/`, **`audio_check_final/`** (user's regenerated recording, with
  `transcript_with_speakers.txt`).
- `text_check/` … `text_check_v4/` (v4 = quota ran out), **`text_check_v5/`** (best).

---

## 8. Pending / next steps

1. **Test the video agent** on the 3 clips (main next task). Expected per ground truth: door cam (CAM_BLDG_07, 120 s slow,
   offset null) shows a person in grey CashLink jacket + navy cap + red toolbox entering (shown 08:59:05) and leaving
   with a full black backpack (shown 09:17:12), never a face; shop cam (correct clock) shows the rider leaving south at
   09:20:02, plate unreadable. Check: no face/identity claimed, times as shown + clock note, same-person cues, appearance.
2. **Commit** the session's work when the user says so (many files modified, see §9). Consider pushing to `forensynth`
   remote (`forensynth-main` branch) only if asked.
3. **Person-of-interest step ("Leads")** — designed, NOT built. Plan: after Roles, before Critique; code finds open acts
   (unnamed or disputed doer) and candidates; LLM lists what the doer needed (knowledge/means) per act and rates each
   candidate on needs + presence with cited evidence; code checks reasons and presence against Timeline windows; code
   assigns labels (suspect only with presence + means; person of interest; lower; ruled out with an overlapping alibi;
   no link) and ranks; report section "Persons of interest"; Critique "lead" item; Showrunner owner; `leads_runs` table.
4. Optional rerun of FIR + Case Brief to confirm bug 4 (bank as victim) on real data when Groq quota allows.
5. Optional: re-run audio on the final `interview_01.wav` (user said not now).
6. README is stale (describes old GENERATOR_FIXED evaluation); old scripts `pipeline/benchmark.py`, `evaluate_real.py`,
   `evaluate_traced.py` depend on deleted old cases — candidates for `legacy/` or deletion (user hasn't decided).
7. `cases_design/CASE_ATM_001/answer_keys/CASE_ATM_107_answer_key_with_scoring.json` is **not** matched by the
   `.gitignore` pattern `*_answer_key.json` — add `*answer_key*.json` before committing that folder.

---

## 9. Uncommitted changes (as of hand-over)

Modified: `.gitignore`, `RUNNING.md` (WHISPER_MODEL, AUDIO_GROQ_MODEL rows), `agents/case_brief_agent.py`,
`agents/event_graph.py`, `agents/field_agents/audio_agent.py`, `agents/field_agents/text agent/fir_agent.py`,
`agents/field_agents/text agent/text_agent.py`, `agents/identity_graph.py`, `agents/llm_client.py`,
`agents/report_builder.py`, `memory/memory_store.py`, `pipeline/graph.py`, `pipeline/run_case.py`, `pipeline/steps.py`,
`pipeline/test_extractors.py`, `pipeline/test_fir_agent.py`, `pipeline/test_timeline_llm.py`.
(`agents/field_agents/video_agent/.env.example` shows as modified — not changed by Claude; check with the user.)
New: `pipeline/test_case_brief.py`, `CONTEXT.md`, `cases_design/CASE_ATM_001/` (case files — contains answer keys, see §8.7),
`architecture_diagram.jpeg`, `interview_01_revised.wav` (old copy in repo root).
Deleted (by the user earlier, staged with `git add -u`): old `cases*/` folders, `reports.zip`, `videos.zip`.

Memory notes for Claude exist in the Claude projects memory folder (fresh-start-no-old-cases, critique design
decisions, new repo). The new account won't have them — this file replaces them.
