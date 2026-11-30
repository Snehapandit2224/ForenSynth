# ForenSynth v2: work plan for two developers

| | |
|---|---|
| Version | 1.1, 28 Nov 2026 (v1.0: 27 Nov). v1.1 shares the critical path between both developers, moves the shared LLM client to the start, adds the tasks from proposal v1.1, and adopts a teammate's code map and incremental way of working. |
| Design | `docs/FORENSYNTH_V2_PROPOSAL.md` (v1.1). Section numbers (§) below refer to it. |
| People | **A** = owns *evidence in → people out*: ______ . **B** = owns *understanding and story*: ______ . Fill in the names; keep the split. |
| Branches | v1 (demo, baseline): `langraph+field_agents`. v2 (all new work): `v2-design`. |

Each task has an id, an owner, what it needs first, its size in working days, and when it's
"done". Plan for about 5 working days a week each; the late-December weeks are marked as
buffer, because holidays will eat some of them.

---

## 1. Ground rules

1. **Input is abstracted (§4.0, I15).** Code learns about a case only from a case bundle's
   `case.yaml`. No file names, case ids, camera labels, device ids, phone numbers, emails or
   person names in code. Guard G10 enforces this (task F8).
2. **Develop against fixtures, not real cases.** Until the mentor confirms the input, every
   component is built and tested on the hand-made fixture bundles (F2a, F2b). Fixtures test
   mechanics; nothing is tuned on them.
3. **The data model is shared property.** Files under `forensynth/models/` change only through a
   pull request both of you approve.
4. **Nothing from v1 is copied in without review.** Reuse follows `docs/V2_AUDIT.md` (F5, F6).
   Lessons come over as tests; case patches don't.
5. **Refactor and removal are separate pull requests.**
   - A **refactor** (moving a word list into a schema file, renaming, splitting a module) must
     not change any score. The pull request includes a before/after run showing identical
     output.
   - A **removal** (deleting a case patch) may change scores. The pull request records each
     change in `docs/V2_AUDIT.md`.

   Mixing the two hides which change moved the numbers.
6. **Small steps behind switches.** Each new feature lands on its own small branch, behind a
   config switch that starts **off**. When the feature is finished, the switch is turned on, the
   old code path is **deleted**, and the switch becomes an ablation setting with the documented
   "off" behaviour (§13.4). An old path never stays alive behind a switch, because it would
   carry the old patches with it.
7. **Run the fixtures and the benchmark before every merge,** and attach the result to the pull
   request.
8. **CI runs offline** (§8): recorded LLM responses and mocks, no API keys. Live-model runs are
   manual and logged.
9. **Decisions have a human owner and a date** (§16.1). An AI assistant's suggestion is a
   proposal until a person has checked it against the code.
10. **Every task ends with its tests passing** and a handoff entry (§5).

---

## 2. Task list

### Phase 0: before the 9 Dec review (v1 branch), while v2 foundations start

v1 tasks go on `langraph+field_agents`. F-tasks go on `v2-design` and don't touch v1, so both
can run in parallel. **Don't touch v1's LLM call sites before the demo.**

| Id | Owner | Task | Needs | Days | Done when |
|---|---|---|---|---|---|
| P0-A1 | A | Set `PYTHONHASHSEED=0` in every v1 entry point | — | 0.5 | Same case under 2 seeds gives identical output |
| P0-A2 | A | Check the mentor-confirmed input against §4.0 / §12.1; write its answer keys (current format plus new fields, §11.2) | Mentor's input | 2 | Keys committed **before** the first run on that input; `evaluate_real.py` loads them |
| P0-A3 | A | v1 check: a run on real evidence **fails** if it reads pre-written observations | — | 0.5 | Planted pre-written file makes the run stop with an error |
| P0-B1 | B | Lock the test split; run the v1 benchmark and save the baseline scores | — | 1 | Split file and scores committed |
| P0-B2 | B | Single long-context LLM baseline (`pipeline/baseline_single_llm.py`, same output format, same scorers) | — | 2 | Scores on the same split |
| P0-B3 | B | Showcase report and video; honest caveats (records counted, not informants; video agent merges across clips; no court-admissibility claim) | P0-B1 | 2 | Demo material ready |
| F1 | A | **Input contract**: pydantic models for `case.yaml` (incl. `manifest_version`, `declared_offset`, `case_window`), loader, every fallback in §4.0, example manifest | — | 2 | A bundle with only required fields loads; each missing field triggers its fallback and a "not supplied" note |
| F3 | A | Data model part 1: Source (incl. `timing`, recording gaps), Recorder, Entity (person/group/account/device/vehicle), Observation card (§4.1-4.4) | — | 2 | Models and validation tests |
| F4 | B | Data model part 2: Event, Claim, Edges, Finding, Constraint (cards/mentions only, never event ids), Hypothesis, ReviewQuestion, Trace (§4.5-4.10); `levels.py` (§5, incl. §5.4) | — | 2 | Models and level-rule tests |
| J0 | Both | **Contract freeze**: review F1, F3, F4 together | F1, F3, F4 | 0.5 | Tagged `v2-contract-1` |

If the mentor's input arrives late, P0-A2 moves and A carries on with F2a. Nothing else waits on
it.

### Foundations (v2-design)

| Id | Owner | Task | Needs | Days | Done when |
|---|---|---|---|---|---|
| F2a | A | Fixture **bundles**: 5 scenarios (double exit in 3 recorder versions, a denial vs footage, a wrong head-count, no first report, an email saying "just now"), plus one injection fixture | F1 | 1.5 | Each bundle loads; tiny or placeholder media |
| F2b | B | Fixture **cards and answer keys** for the same scenarios, with `undetermined` where the evidence can't decide | J0, F2a | 2 | Cards validate; keys follow §11.2 |
| F5 | A | Audit ER, `shared.py`, field agents (§13.1) → `docs/V2_AUDIT.md` | — | 2 | Every FIX / case reference / duplicate / dead-code item classified L / C / S |
| F6 | B | Audit Timeline, Critique, Showrunner, `pipeline/` → same file | — | 2 | Same |
| F7 | A | **Shared LLM client**: every LLM and VLM call goes through one client (the 6+ call sites in §6 of this plan); response cache keyed by model, prompt version and prompt; run manifest; config file; injection guard (I13); local model configuration (§9); determinism test | J0 | 4 | Same bundle under seeds 0-4 gives byte-identical output; the injection fixture changes nothing; the local configuration runs a fixture |
| F8 | A | **CI guards** G1-G10 (§13.2) incl. the domain-term list and the rename test; CI offline with recorded responses | F2a, F7 | 2 | CI fails on a planted violation of each guard, with no network access |

### Building blocks

| Id | Owner | Task | Needs | Days | Done when |
|---|---|---|---|---|---|
| A1 | A | **Evidence locker**: write-once tables in the shared SQLite file, hashes and fingerprints, recorders, declared offsets, coverage incl. recording gaps, duplicates, overlay **and container** timing cross-check, location map (§6.1) | F1, F3 | 3.5 | Update/delete on locker tables fails; duplicate, tampered-overlay and container-gap tests pass |
| A2 | A | **Field agents, pass A**: text, audio, video produce cards; per-clip naming (cross-clip becomes a proposal); speech acts; event time vs report time; name and number normalisation (§6.3) | A1, F7 | 4 | Fixture media produce valid cards; "just now" and speech-act tests pass |
| A4a | A | **Minimal ER** (exact identifiers only), to unblock the end-to-end run | A2 | 1 | Clusters in the agreed format |
| B1 | B | **STN solver** (§6.5.3): constraints incl. declared offsets, variable ranges, minimal clashing sets, 0-if-allowed, tie-break, relative-only recorders, windowed offsets | F4 | 3 | Double-exit fixtures give contradiction / unresolved / one exit for the 3 recorder versions |
| B2 | B | **Timeline**: T1 time reader (dated ranges, midnight), T3 same-moment proposals with compatibility evidence and `fit_only`, T5 labelling, post-solve checks, informant-based corroboration (§6.5) | B1, F2b | 4.5 | Runs on fixture cards; graph exported; a fit-only link lowers the level |
| B9 | B | **Schema library + Case Brief + labelling step** (§6.2): `atm_tamper@1`, `atm_robbery@1`, `chain_snatching@1`; watch-lists; claims to test; no-first-report path. The Brief can start on raw first-report text; labelling needs A2's cards. | F4; A2 for labelling | 4 | No-first-report fixture works; labelling re-runs alone after a schema change |

### Thin end-to-end

| Id | Owner | Task | Needs | Days | Done when |
|---|---|---|---|---|---|
| J1 | Both | One fixture bundle runs through locker → Case Brief → pass A → label → minimal ER → Timeline → rule-only Critique → plain report, in LangGraph | A4a, B2, B9 | 2 | The run completes, and every report line traces back to a file hash |

### Depth

| Id | Owner | Task | Needs | Days | Done when |
|---|---|---|---|---|---|
| A4 | A | **Full ER**: LLM proposals, identity checker R1-R5 (no role veto), whole-group check, split step, distinctiveness, soft clusters, attribution, accounts and devices; transliterated-name tests (§6.4) | J1, B1 (R2 travel check) | 5.5 | Lookout-posing-as-witness, two-black-hoodies, shared-phone, weak-chain and transliteration tests pass |
| A5 | A | **Pass B checklist** for video and audio, plus **RT-DETR person counts** (§6.3) | B9 (watch-lists) | 2.5 | Absent answers behave per I6; a count disagreement becomes a finding |
| B3 | B | **Rival explanations** + the suggested-offset rule, with offset status computed per explanation (§6.5.4) | B2 | 2 | One-shared-event fixture gives "unresolved" with both explanations |
| B4 | B | **Critique**, re-scoped (§6.6), head-count check using the detector counts | B2, B3, A5 | 3 | Planted findings in fixtures caught; nothing duplicates a checker verdict |
| B5 | B | **Showrunner planner**: whitelist, guards, budget, flip detection, rule fallback; `reexamine` node using the video agent's re-watch/zoom tools and audio segment re-transcription (§6.7) | B4; A2 for the real relook | 4 | The loop always terminates; a forced flip escalates |

### Outputs and evaluation

| Id | Owner | Task | Needs | Days | Done when |
|---|---|---|---|---|---|
| A7 | A | **Evaluation harness**: key converter, every §11.3 metric incl. the three-part report scoring and proposal precision, split handling, test-run log | J0, F2b | 4.5 | Scores fixtures; refuses a second locked-test run without a logged reason |
| A8 | A | **Ablation framework** (§13.4): switch registry and runner. Each owner adds the "off" path in their own component. | A7, all components | 1 | Every switch runs a fixture end to end |
| A10 | A | **External check: UCA** (UCF-Crime captions): score pass A on real surveillance video | A2, A7, D8 | 1.5 | Description scores reported with the licence noted |
| B6 | B | **Human review** pause and resume; a human answer inside a clash is reported and reopened (§6.8) | B5 | 3 | A fixture pauses, takes a JSON answer, resumes and logs it |
| B7 | B | **Report from the graph**: sentence checker, both levels per statement (§5.4), neutral labels; schematic scene labelled as a demonstrative aid (§6.9) | B2, F4 | 4 | Every sentence maps to graph facts; no identity stated above its link level |
| B10 | B | **External check: MEVA**: shift each camera's times by known amounts, check offset recovery | B1, A7, D8 | 1.5 | Offset error reported with the licence noted |
| A9 | A | *Optional, only if D9 says so:* Holmes-VAU segment picker for long footage | A2 | 2 | Skipped segments marked "not examined" |

### Results

| Id | Owner | Task | Needs | Days | Done when |
|---|---|---|---|---|---|
| J2 | Both | Write down the expected wins (§11.4) **before** testing; validation runs on the mentor's input; thresholds set on validation; **one** locked test run; v1 vs v2; ablations; archive the cache with the results | Everything; confirmed input and keys | 5 | Tables for the paper, with run manifest and cache snapshot attached |

**Totals (including Phase 0):** A ≈ 40 days, B ≈ 40 days, plus joint J0-J2. A9 is extra and
optional.

---

## 3. Dependencies

```
F1 ─┬─► F2a ─► F2b (+J0)
F3 ─┼─► J0 ──► F7 ──► F8 (+F2a)
F4 ─┘          │
               └────► A2
F1+F3 ─► A1 ─► A2 ─┬─► A4a ─────────────┐
                   └─► B9 (labelling) ──┤
F4 ─► B1 ─► B2 (+F2b) ──────────────────┼─► J1 ─► A4 (+B1)
F4 ─► B9 (brief part, early) ───────────┘
B9 ─► A5 ─► B4
B2 ─► B3 ─► B4 ─► B5 ─► B6
B2 ─► B7
J0 + F2b ─► A7 ─► A8 ─► J2
A7 ─► A10, B10
```

- **Critical path:** F1/F3/F4 → J0 → F7 → A1 → A2 → B9 labelling → J1 → A4 → B4 → B5 → B6 →
  J2. It now runs through **both** lanes, so neither person is the only one holding it up.
- **B starts without waiting on A:** B1 needs only F4, B2 runs on fixture cards, and the Case
  Brief part of B9 runs on raw first-report text.
- **Cross-person links:** A4's travel-time rule needs B1. A5 needs B9's watch-lists. B4 needs
  A5's counts. B5's `reexamine` calls A2 (stub it until A2 is ready). A8 needs every component's
  "off" path.

---

## 4. Timeline

| Week | Dates | A | B |
|---|---|---|---|
| 0 | 27 Nov - 9 Dec | P0-A1, P0-A3, F1, F3, F2a; P0-A2 when the input is confirmed | P0-B1, P0-B2, P0-B3 (demo first), F4 |
| | **9 Dec** | **Capstone review** (v1) | |
| 1 | 10 - 16 Dec | J0; F7 shared LLM client | J0; F6, F2b |
| 2 | 17 - 23 Dec | F5, F8 | B1; start B9 (schema library, Brief) |
| 3 | 24 - 30 Dec *(buffer)* | A1 | start B2 |
| 4 | 31 Dec - 6 Jan *(buffer)* | start A2 | finish B2; B9 Brief |
| 5 | 7 - 13 Jan | finish A2, A4a; **J1** | B9 labelling; **J1** |
| 6 | 14 - 20 Jan | A4 | B3, start B4 (rule checks) |
| 7 | 21 - 27 Jan | finish A4, A5 | finish B4 (head-count with counts), B5 |
| 8 | 28 Jan - 3 Feb | A7 | finish B5, B6 |
| 9 | 4 - 10 Feb | finish A7, A8, A10 | B7, B10 |
| 10 | 11 - 17 Feb | **J2** | **J2** |

If time runs short, cut in this order:
1. A10/B10, the external checks (report the limitation instead)
2. B3 rival explanations (keep the unresolved flag)
3. B5 planner (use the rule fallback)

Never cut evaluation (A7, J2), the guards (F8) or the shared LLM client (F7).

---

## 5. Git workflow

### Branches

- `v2-design` is the shared integration branch. Never commit to it directly.
- One branch per change, named `a/<id>-<short-name>` or `b/<id>-<short-name>`, for example
  `a/A1-evidence-locker`, `b/B1-stn-solver`. Large tasks may use several small branches.
- Merge into `v2-design` through a pull request that **the other person reviews**, with the
  fixture and benchmark run attached (rule 7).

### The cycle

```
git switch v2-design && git pull                      # 1. start from the latest
git switch -c a/A2-field-agents-pass-a                # 2. one branch per change
# ... work, with tests ...
git add -A && git commit -m "[A2] Pass A cards for text, audio, video"
# 3. add a handoff entry (below), commit it
git push -u origin a/A2-field-agents-pass-a           # 4. push, open a PR into v2-design
# 5. the other person reviews (with their Claude), approves, merges
```

Commit messages start with the task id: `[A2] ...`.

### Handoff entries: `docs/HANDOFF.md`

Every pull request adds an entry at the **top** of `docs/HANDOFF.md`. It is how the other
person, and their Claude, catches up without reading every diff:

```markdown
## [A2] Field agents, pass A — <name>, <date>
**Branch / PR:** a/A2-field-agents-pass-a → v2-design (#12)
**What changed:** ...
**Refactor or removal?** refactor (scores identical: <run>) / removal (audit rows: ...)
**Contract touched?** no / yes: <which model, why; needs both approvals>
**Switches:** <new switch, default off/on>
**How to run:** `pytest tests/field_agents -q`; `python -m forensynth.run --bundle fixtures/double_exit_shared`
**Tests added:** ...
**Known limits / TODO:** ...
**Unblocks:** B9 labelling can now use real cards
**Questions for the other person:** ...
```

### Asking your Claude about the other person's work

`CLAUDE.md` on `v2-design` loads the proposal, this plan and the handoff log automatically. After
pulling, ask something like:

> Read the newest entry in docs/HANDOFF.md and the diff of the merged PR. Explain what changed,
> check it against FORENSYNTH_V2_PROPOSAL.md (invariants, data model, my tasks' dependencies),
> and tell me what it means for my next task, <task id>.

For a review before merging:

> Review PR <branch> against FORENSYNTH_V2_PROPOSAL.md: invariants I1-I15, guards G1-G10, the
> data model, the refactor/removal rule, and the task's "done when" in docs/V2_WORK_PLAN.md.
> List anything that breaks them, with file and line.

Treat the answer as a proposal: check what it says against the code yourself before acting
(rule 9).

### Conflict rules

- `forensynth/models/` (the contract) changes only through a pull request both approve. Bump
  `schema_version` when a field changes meaning.
- Each person edits only their own components. Need a change in the other's area? Put it under
  "Questions" in the handoff, rather than editing it yourself.
- Pull `v2-design` before starting each change, and rebase the branch if it has fallen behind.

---

## 6. Code map: where v2 touches today's code

Line numbers as of commit `e4ab452` (verified 28 Nov). They drift as code changes; search by
name if a line has moved. Based on a teammate's migration plan.

| What | Where | Used by task |
|---|---|---|
| Graph state (add switches, `case_brief`) | `pipeline/graph.py:71` `ForenSynthState` | F1, B9, J1 |
| FIR intake node (passes only the date today) | `pipeline/graph.py:170` `fir_intake_node` | B9 |
| Human review node (prints and stops today) | `pipeline/graph.py:471` `human_review_node` | B6 |
| Routing after the Showrunner (add `reexamine`) | `pipeline/graph.py` `route_after_showrunner` | B5 |
| Observation record to extend or replace with the card | `agents/shared.py:617` `NormalizedObservation` | F3, A2 |
| ATM vocabulary to move into schemas | `agents/shared.py` `ACTION_TAG_FRAGMENTS`, `ACTION_NAME_TO_TAG`, canonical examples; `agents/timeline_agent.py:86` `_ACT_FAMILY`; Critique act-sequence checks; `agents/scene_planner.py` (ATM terms appear in **32** Python files under `agents/` and `pipeline/`) | F5, F6, B9 |
| Event basis (gains `inferred`) | `agents/timeline_agent.py:95` `_basis` | B2 |
| Clustering within one person only | `agents/timeline_agent.py:1175` `cluster_observations` | B2 |
| Corroboration counts records | `agents/timeline_agent.py:2855` | B2 |
| `derived_from` already means observation ids (don't reuse) | `agents/timeline_agent.py:404` | F3, F4 |
| Checks moving to the solver | `agents/critique_agent.py:288` `_check_causal_cycles`; `:797` `_check_result_before_act` and `:793` `_clock_slack` (use corrected times instead) | B1, B4 |
| Check moving to the identity checker | `agents/critique_agent.py:512` `_check_entity_contradictions` | A4 |
| Role veto to remove | `agents/entity_resolution.py:209` `_CONFLICTING_ROLES`, used at `:676` | A4 |
| Hash-seed ordering note | `agents/entity_resolution.py:1482` | F7 |
| LLM call sites for the shared client | `agents/entity_resolution.py:458` `_BatchLLMScorer`; `agents/timeline_agent.py:628` `LocalLLMFallback`, `:791` `CloudLLMFallback`; `agents/critique_agent.py:194` `CritiqueLLM`; `agents/field_agents/text agent/llm_extract.py`; `fir_agent.py`; `agents/field_agents/video_agent/` backends | F7 |
| Chat event time set to the message time | `agents/field_agents/text agent/text_agent.py:402` | A2 |
| Video agent's cross-clip registry | `agents/field_agents/video_agent/` (`people_registry.json` in runs) | A2 |
| `informant` already means the FIR complainant (don't reuse) | `agents/field_agents/text agent/fir_agent.py:84` | F3 |
| Keep with minor changes | `memory/memory_store.py`, `setup/setupdb.py`, `scene_reconstruction_v3.py`, the video tool loop, the audio chain, `pipeline/api.py`, existing `pipeline/test_*.py` | — |
