# v1 audit (proposal §13.1)

Done on 28 Nov 2026 against commit `e4ab452`, before v1's files were removed from the
`v2-design` branch. v1 is unchanged on `langraph+field_agents` and stays the baseline.

Classes: **L** = lesson, carried into v2 as a test that names no case; **C** = case tweak,
dropped; **S** = superseded by the v2 design, dropped.

## 1. The 86 `FIX:` comments, grouped

| Group | Where in v1 (file:line) | Class | What v2 does instead | v2 test |
|---|---|---|---|---|
| Free-tier rate limits, call budgets, request size | ER 108, 116, 122, 494, 505; Timeline 1620, 1747; video `backends.py` retry loop | L | One LLM client with backoff on 429/503, a per-case call budget, and an explicit "not processed" record when the budget runs out | `test_llm_client.py::test_budget_exhausted_is_recorded`, `::test_retry_on_rate_limit` |
| One timestamp parser for every component | shared 51, ER 1065, Timeline 3030 | L | `forensynth/times.py` is the only parser | `test_times.py` (formats, `+05:30`, `Z`, plain) |
| AM/PM correction from the spoken or written time text | text_agent `_fix_meridiem` | L | `times.fix_meridiem` | `test_times.py::test_meridiem` |
| Iteration order changed results with the hash seed | ER 1482 | L | Sorted iteration everywhere; the CLI re-runs itself with `PYTHONHASHSEED=0` | `test_determinism.py` |
| Same name string merged people across sources; exact alias treated as near-certain | ER 1556, 1837 | L | A name is one cue weighted by how rare it is (R5); a merge needs ID2 | `test_identity.py::test_common_name_alone_is_weak` |
| Over-merging people who were only present together | ER 1753, 2324 | L | Timing and co-presence are never identity evidence (I4, R4) | `test_identity.py::test_copresence_is_not_identity` |
| Role-count mismatch "resolved" by re-splitting; two suspects coordinating | ER 149, 644, 2410 | C | Dropped. Head-count problems become Critique findings | — |
| LLM score blended with heuristics (min/max veto) | ER 838, 851, 1907 | S | The LLM proposes, the identity checker decides | — |
| Conflict list handed between ER and Timeline in the wrong shape | ER 2647, Timeline 2593, 3217 | L | Every hand-off is a validated pydantic model (G7) | `test_models.py` |
| Silent fallbacks when normalisation failed | ER 1117, Timeline 2273 | L | No silent fallback: validation errors stop the stage with a message | `test_models.py::test_invalid_card_rejected` |
| ATM phrase banks and act rules "found via real CASE_ATM_002/004" | shared 227-346, 513, 1091; Timeline 178, 879, 2926 | C | Dropped. Event types live in `schemas/` | — |
| `CAUSAL_ACTION_RULES` (3 copies), `extract_action_tags`, semantic tag scorer | shared 205, 417, 875, 915, 1070; Timeline 157; Critique 56 | S | Expected order is schema data and never creates an edge (I11) | `test_timeline.py::test_expected_order_never_creates_edge` |
| Location string similarity | shared 569, 1040; Timeline 127, 1857 | S | Locations come from the manifest's location map | — |
| Confidence weights summing to 1.0 | shared 1048; Timeline 135 | S | Evidence levels (§5) replace confidence numbers | `test_levels.py` |
| Modality string canonicalisation | shared 146 | S | `kind` is an enumerated manifest field | `test_manifest.py` |
| Report layout fixes (PDF) | explainability_report_v2 1340, 1398 | S | New report built from graph facts | — |
| Whisper forced to English | audio_agent 1126 | L | The transcription language is a config value and recorded per source | `test_audio.py::test_language_recorded` |
| Version numbers in output file names; previous constraints passed to the next round | run_er 151; steps 218 | S | The run store versions every round | `test_store.py` |

## 2. Lessons from v1 behaviour (not `FIX:` comments)

| Lesson | v1 location | v2 test |
|---|---|---|
| "No one saw" is a claim about witnesses, not a denial | text_agent `_NO_WITNESS` | `test_text_agent.py::test_no_one_saw_is_claim_about_witnesses` |
| Machine-log field codes (DEV, SEC, TXN) are not actors | text_agent `_is_machine_log` | `test_text_agent.py::test_log_codes_not_actors` |
| A reported result ("something attached to the slot") is its own card | text/audio prompts | covered by the speech-act and basis fields |
| A manifest naming a missing file silently dropped evidence | audio_agent `load_manifest` | `test_manifest.py::test_missing_file_is_an_error` |
| Quotes must exist in the source (anti-hallucination) | llm_extract `verify_quote` | `test_text_agent.py::test_ungrounded_quote_rejected` |
| Voice prints from short clips are unreliable | ER voice rules | `test_identity.py::test_short_voice_is_id1` |
| The video agent merged people across clips itself | video `registry.py` | `test_video_agent.py::test_names_are_per_clip` |
| Chat event time was set to the message time | text_agent:402 | `test_text_agent.py::test_just_now_is_before_report` |
| Corroboration counted records, not informants | Timeline 2855 | `test_levels.py::test_same_informant_counts_once` |
| Roles vetoed merges | ER `_CONFLICTING_ROLES` | `test_identity.py::test_role_clash_is_finding_not_veto` |

## 3. Files: what happened to each on `v2-design`

| v1 path | Action | Replacement in v2 |
|---|---|---|
| `agents/entity_resolution.py` | Removed | `forensynth/er/` |
| `agents/timeline_agent.py` | Removed | `forensynth/timeline/` |
| `agents/critique_agent.py` | Removed | `forensynth/critique.py` |
| `agents/showrunner_agent.py` | Removed | `forensynth/showrunner.py` |
| `agents/shared.py` | Removed | `forensynth/times.py`, `forensynth/levels.py`, `schemas/` |
| `agents/explainability_report_v2.py`, `scene_planner.py`, `scene_reconstruction_v3.py` | Removed | `forensynth/report.py` |
| `agents/field_agents/text agent/*` | Removed | `forensynth/agents/text.py`, `forensynth/agents/case_brief.py`, `forensynth/textutil.py` (quote check ported) |
| `agents/field_agents/audio_agent.py`, `requirements-audio.txt` | Removed | `forensynth/agents/audio.py` (optional faster-whisper / pyannote backends) |
| `agents/field_agents/video_agent/*` (incl. clips, runs, ATM vocabulary) | Removed | `forensynth/agents/video.py` (frame sampling, clock-consistency check ported; provider-neutral) |
| `pipeline/*` (graph, steps, run scripts, evaluators, benchmark, api, tests) | Removed | `forensynth/graph.py`, `forensynth/cli.py`, `forensynth/eval/`, `tests/` |
| `pipeline/pipeline` (legacy orchestrator) | Removed | — |
| `memory/memory_store.py`, `setup/setupdb.py`, `STORAGE.py` | Removed | `forensynth/store.py`, `forensynth/locker.py` |
| `GENERATOR_FIXED/` | Removed | Not ported yet. It writes v1 observation files, not case bundles; it must emit bundles before it can feed v2 evaluation (proposal §11.1). |
| `cases/`, `cases_realistic/`, `cases_realistic_hard/`, `cases_scenarios/`, `cases_real/` | Removed | Old cases are no longer a reference. Fixture bundles in `tests/fixtures/`; the mentor's input will arrive as bundles. |
| `output/`, `videos.zip`, `reports.zip` | Removed | Run outputs go to `runs/` (git-ignored) |
| `forensynth_dashboard.html`, `check_er.py`, `debug_case.py`, `pyrightconfig.json`, `docs/pipeline_graph.md` | Removed | — |
| `samples/fir/*` | Kept | Sample first reports (chain snatching, burglary) for trying the Case Brief with a live model |
| `README.md`, `requirements.txt`, `.gitignore` | Rewritten | For v2 |
