# ForenSynth v2: system proposal

| | |
|---|---|
| Status | **Final proposal v1.1, for the team.** 28 Nov 2026 (v1.0: 26 Nov). v1.1 adds the project critique and related-work review (§17 rows 30-52). |
| Based on | the code at commit `e4ab452` (branch `langraph+field_agents`), the enriched Case 001 evidence, the design review, and four rounds of review by a teammate. |
| Companions | `docs/ForenSynth_Design_Guide.docx` (plain-language guide, partly out of date: see §17), `docs/FORENSYNTH_CONTEXT.md` (short context file for AI assistants). |
| Where they disagree | **this document wins.** Anything not written here is not decided. |
| Changing it | propose changes as review points; accepted ones are added here, listed in §17 and mapped in §18. |

The headings run in the order you'd build the system: what we want, the rules, the data,
each component, the loop, how we prove it works, how we get there from today's code, and
what is still undecided. §18 maps every issue raised in review to the section that handles it.

---

## Contents

1. [Goals, scope and non-goals](#1-goals-scope-and-non-goals)
2. [Principles and system invariants](#2-principles-and-system-invariants)
3. [Architecture overview](#3-architecture-overview)
4. [Data model](#4-data-model)
5. [The evidence scales](#5-the-evidence-scales)
6. [Components](#6-components)
7. [Control flow, the loop and termination](#7-control-flow-the-loop-and-termination)
8. [Reproducibility](#8-reproducibility)
9. [Security and data handling](#9-security-and-data-handling)
10. [Models](#10-models)
11. [Evaluation](#11-evaluation)
12. [Input evidence requirements and Case 001](#12-input-evidence-requirements-and-case-001)
13. [Migrating today's codebase](#13-migrating-todays-codebase)
14. [Plan](#14-plan)
15. [Novelty and forensic fit](#15-novelty-and-forensic-fit)
16. [Risks and open decisions](#16-risks-and-open-decisions)
17. [Changes from earlier documents](#17-changes-from-earlier-documents)
18. [Traceability: every review point to its section](#18-traceability-every-review-point-to-its-section)

---

## 1. Goals, scope and non-goals

### 1.1 What the system does

The system takes the evidence of one incident: CCTV, call and statement recordings, emails,
SMS, chats, machine logs and a first report such as an FIR. It produces:

1. a **timeline**: events with time ranges, participants, evidence level and sources
2. an **explainability report**, where every sentence is traceable to evidence
3. a **schematic scene reconstruction**
4. a **decision trace**: every proposal, verdict and decision, with model and prompt versions

### 1.2 Scope

- **Until the capstone review on 9 Dec 2026:** ATM robbery, on today's system (v1) with the
  input fixed (§14).
- **v2, for the publication:** the robbery family. ATM tamper/skimming and chain snatching are
  developed fully; one robbery type is held out for testing. Other crime types appear only as a
  limitations probe.

### 1.3 Non-goals

- Deciding guilt, or producing any statement of culpability.
- Face recognition against identity databases.
- Photorealistic video reconstruction.
- Claiming the system works for every domain.
- Claiming court admissibility. Outputs are investigative aids; the scene is a **demonstrative
  aid, never a substitute for the evidence** (the framing VeriScene also uses, §15).

### 1.4 What we will claim in the paper (each needs §11 evidence)

| Claim | Evidence it needs |
|---|---|
| C1. Joint clock-offset estimation and event alignment across unsynchronised multimodal sources, explaining contradictions as small sets of clashing claims | Offset error, conflict-set accuracy, ablation |
| C2. Identity-evidence-gated ER that keeps identity separate from attribution | ER B³ F1 against v1 and the single-LLM baseline |
| C3. First-report-guided extraction whose bias is measured and bounded | Prompted-only rate, FIR-error detection, ablation of pass B |
| C4. A propose-and-check loop whose value is shown by ablation | Loop on vs off |
| C5. Reports where every claim carries an evidence level and a verification status, building on per-claim citation (VeriScene) and evidence binding (§15) | Unsupported-claim rate; supported findings and justified abstentions scored separately |

**Strength of each claim** (from the first related-work search, §15): C1 is the strongest, since
no work was found that estimates recorder clock offsets while aligning LLM-extracted multimodal
evidence. C2 is second. C5 overlaps with existing work and is presented as following it, not as
new. A full literature search is still to be done (§16).

---

## 2. Principles and system invariants

**Principle.** The LLM proposes; deterministic checkers decide; everything is logged.
Domain knowledge lives only in schema data, never in code.

The **invariants** below must always hold. Each one has an automated test (§11.6), and a
violation fails the build.

| # | Invariant |
|---|---|
| I1 | **Nothing is deleted.** Evidence, cards and claims are never removed by any stage or by the loop. Only *inferred* edges may be dropped. |
| I2 | **Full traceability.** Every timeline event, link and report sentence traces to card, then quote or frame, then file, then hash. |
| I3 | **Merges need identity evidence** (§6.4), checked across the whole resulting group. |
| I4 | **Timing, co-presence, same-moment links and roles are never identity evidence.** |
| I5 | **Event time and report time are separate.** Only event time is placed in the timeline. |
| I6 | **Absence counts only where the area was in view** (coverage). |
| I7 | **Constraints only accumulate.** Undoing one needs new evidence or a human. |
| I8 | **Same evidence + same cache + same config = same output**, byte for byte. |
| I9 | **The report states nothing the graph does not support,** at the graph's level. |
| I10 | **"Can't tell" is valid,** for the system and in answer keys. |
| I11 | **Expected order (from the schema) never creates an edge.** It can only raise a finding. |
| I12 | **The pipeline never reads answer keys.** |
| I13 | **Evidence text is data, never instructions** to an agent. |
| I14 | **One evidence scale** (§5), used by every component. |
| I15 | **Input only through the manifest.** The pipeline learns about a case only from its `case.yaml` and the files it lists (§4.0). No file name, path, case id, camera label, device id, person name or other case-specific value appears in code. Renaming every file and id in a bundle must leave the output unchanged, apart from the names themselves. |

---

## 3. Architecture overview

```
 raw files
    |
 [L0 Evidence locker]          no AI: hashes, sources, recorders/clocks, dependencies, coverage
    |
 [L1 Case Brief]               LLM picks + fills a schema from the library; watch-lists; claims to test
    |
 [L2 Field agents]             per file, in parallel
    |   pass A  open description (no schema, no FIR)
    |   label   map descriptions to schema event types (cheap, re-runnable)
    |   pass B  watch-list checklist: present / absent / can't tell (video + audio only)
    v
 [Observation cards]           §4.4
    |
 [L3 ER agent] <--> [identity checker]          who is who
    |
 [L4 Timeline agent] <--> [time solver (STN)]   what happened when
    |       T1 times -> ranges   T3 same-moment proposals   T2+T4 one solver
    |       T5 labelling + expectation flags     rival explanations
    |
 [L5 Critique]                 meaning + story problems only
    |
 [L6 Showrunner]               LLM planner over an action whitelist, inside fixed guards
    |   -> re-run ER | re-run Timeline | re-look (question) | revise schema | human review | finish
    |
 [L7 Outputs]                  timeline, report (built from the graph), scene, trace
```

**LangGraph nodes (v2).** `locker` → `case_brief` → `text|audio|video` (parallel) → `label` →
`checklist` → `merge` → `er` → `timeline` → `critique` → `showrunner` → (`er` | `timeline` |
`relook` | `case_brief` | `human_review` [interrupt] | `finalize`) → `report` → `scene` → `eval`
(evaluation runs only in benchmark mode).

---

## 4. Data model

### 4.0 Input contract: the case bundle

A case arrives as a **case bundle**: a folder holding the evidence files and a manifest,
`case.yaml`. The manifest is the only way input enters the system (I15). The input format is
still being confirmed with the mentor, so the contract keeps the required part minimal. Every
optional field has a defined fallback, so the system runs on whatever is supplied and reports
what it couldn't check. When the input is confirmed, the files are arranged to match the
manifest, or a small adapter writes the manifest. Nothing downstream changes.

| Field | Required? | If missing |
|---|---|---|
| `case_id` | Required | — |
| `sources[].path`, `sources[].kind` (video / audio / email / sms / chat / statement / first_report / machine_log / other) | Required | — |
| `sources[].start_time` (recordings) | Optional | Times inside the recording are relative only; flagged |
| `sources[].recorder_id` | Optional | Its own recorder, offset unconstrained (§5.3) |
| `sources[].camera_id`, `sources[].location_id` | Optional | No two-places-at-once check for this source; noted |
| `sources[].informant_id`, `sources[].depends_on` | Optional | Treated as its own informant; the report notes that corroboration may be overstated |
| `sources[].received_from`, `sources[].received_at` | Optional | Custody fields shown as "not supplied" |
| `sources[].meta` (email receipt time, call id and duration, …) | Optional | Only times found in the file are used |
| `recorders[]`: `id`, `kind`, `sync`, `timezone`, `format` | Optional | Unknown kind gets the widest offset bounds; case timezone used |
| `locations[]` and travel times | Optional | Travel-time checks skipped; noted |
| `first_report` (a `sources[]` entry of kind `first_report`) | Optional | The Case Brief skims all evidence instead (§6.2) |
| `timezone` | Optional | Asia/Kolkata |
| `domain_hint` | Optional | The Case Brief chooses the schema unaided |
| `recorders[].declared_offset` (with `declared_by`, `method`) | Optional | Not used. When supplied (an examiner's DVR clock check at export, as in NIST IR 8161), it becomes a solver constraint at a lower level than measured shared events (§6.5.3). |
| `case_window` (date range of the incident) | Optional | Taken from the earliest and latest dated source; used to date times that carry no date (§6.5.1) |
| `manifest_version` | Required | — (lets adapters and the loader handle format changes) |

- **Unknown kinds** are allowed (`other`) and are passed to the text agent as plain documents.
  A new evidence type means a new `kind` value plus a field-agent rule, not new pipeline code.
- **Answer keys are not part of the bundle.** They live in a separate folder, read only by the
  evaluation harness (I12).
- **Development fixtures:** 4-5 small hand-made bundles, each exercising one mechanism. They
  test that the mechanics work, never accuracy; no threshold is tuned on them.

All of these are pydantic models carrying `schema_version`, and every hand-off between
components validates them. Field names marked ⚠ deliberately avoid names already used in v1:
`derived_from` means observation ids at `timeline_agent.py:404`, and `informant` means the FIR
complainant in `fir_agent.py`.

### 4.1 Source (one per file)

| Field | Meaning |
|---|---|
| `source_id`, `path`, `sha256`, `received_at`, `received_from` | Chain of custody |
| `kind` | video / audio / email / sms / chat / statement / first_report / machine_log / … |
| `recorder_id` | The clock this file's times come from. **Per recorder (DVR, phone, server), not per camera.** Unknown → its own recorder, marked `recorder_known=false`. |
| `camera_id` / `device_id` | Physical sensor (may share a recorder) |
| `location_id` | From the case location map (§4.9) |
| ⚠ `source.informant_id` | Who this evidence ultimately comes from (person, device or account entity) |
| ⚠ `source.depends_on` | Other sources this one copies or derives from (the FIR's description of the CCTV; a re-export of a clip) |
| `content_fingerprint` | Perceptual or audio fingerprint, for detecting duplicates |
| `meta` | Duration, fps, resolution, sample rate; email `Date` and server receipt; call id, number, duration |
| `coverage` | Video: field of view, blocked periods, and **recording gaps** found from container timestamps (dropped frames, motion-triggered recording). Audio: whether it was recording. Used by I6. |
| `timing` | Video: container (PTS) frame timestamps and the overlay readings, with their cross-check result (§6.1) |

### 4.2 Recorder (clock)

`recorder_id`, `kind` (dvr / phone / mail_server / atm_terminal / telecom / unknown),
`sync` (network / manual / unknown), `timezone`, `format` (12h/24h, date order),
`max_abs_offset` (by kind: network ±2 s, phone ±60 s, DVR ±3600 s, unknown ±86400 s),
`is_reference` (at most one; network-synced is preferred).

### 4.3 Entity

| Type | Notes |
|---|---|
| `person` | |
| `group` | "two individuals"; carries a `count`, and can be split or linked |
| `account` | phone number, email address, social handle; linked by `used_by` to persons, never equal to a person |
| `device` | ATM terminal, phone handset |
| `vehicle` | For chain snatching: plate, which may be partial, make, colour |

Each entity has `aliases` (per-source names), `identity_cues` (with distinctiveness, §6.4) and
**no role**. Roles live on event participation (§4.5). This applies to v2's internal data only;
answer keys keep `people.<id>.role` until v2 ships (§11.2).

### 4.4 Observation card (one fact from one source)

| Field | Meaning |
|---|---|
| `card_id`, `source_id`, `pass` (A / B / A+B) | |
| `mention` | The name as used in this source; placeholder names are unique per card (`unknown#c17`) |
| `participants` | [{mention, part: actor / target / speaker / author / described / present}]. `present` means in view or mentioned, not doing this act; it implies no role (a lookout is present too) |
| `speech_act` | asserted / denied / question / hypothetical / quoted(by=…) / claim_about_witnesses |
| `description` | Pass A's free text, neutral, past tense |
| `event_type` | Set by the labelling step from the schema; `other`; `out_of_scope` |
| `count` | For group statements |
| `event_time` | Range [lo, hi] on `recorder_id`'s clock; `time_basis` = clock_overlay / explicit / relative(anchor=…) / vague / window / before_report |
| `report_time` | When the source was made or sent (its own clock) |
| `duration` | [min, max], when stated ("a minute or two") |
| `location_id` | |
| `basis` | observed / reported / claimed / inferred |
| `absent` | For checklist answers: the watch-list item, plus `coverage_ok` (bool) |
| `identity_cues` | Structured: top, headwear, build, carried items, voice id, name, number, … |
| `grounding` | Quote with character span, or frame ids with timestamps |
| `extractor` | Agent, model id, prompt version, call hash |

### 4.5 Event (a moment in the world)

`event_id`, `event_type`, `participants` [{entity_id, part, role_hint (per event, with
source)}], `start`/`end` (solver variables), `cards` (supporting card ids), `level` (§5),
`independent_informants`, `attributions` (inferred actor links, §6.4.5), `notes`.

### 4.6 Claim node

Denials, alibis, "I saw nobody", FIR allegations, officer assertions. Each has `claim_id`,
`card_id`, `about_event` (optional), `status` (supported / contradicted / untested /
unresolved). Claim nodes are **not** in the event order (I1 keeps them; T5 and the Critique
test them).

### 4.7 Edges (generic, no domain words)

| Edge | Meaning |
|---|---|
| `performed_by`, `participant` | Event to entity |
| `supported_by` | Event to card |
| `same_moment` | Card to card (proposal, then accepted or disputed) |
| `same_entity` | Mention to mention (ER, with identity level) |
| `used_by` | Account or device to person |
| `reads_clock` | Source to recorder |
| `contradicts` | Claim/card to event/card |
| `temporal` | Point constraints between event endpoints (§6.5.3) |
| `causal` | Only when a source states it, with the quote |
| `expected_before` | Schema expectation; annotation only (I11) |
| `inferred` | Attribution; always labelled, never identity |

### 4.8 Finding, constraint, hypothesis, review question

- **Finding:** `kind`, `severity` (blocking / major / minor), `evidence_ids` (required),
  `detail`, `raised_by`.
- **Constraint:** `must_merge` / `must_not_merge` / `fix_offset` / `accept_hypothesis` /
  `evidence_unreliable`. Carries `origin` (checker / planner / human), `case_version`, `reason`.
  Constraints are append-only (I7). **Constraints reference cards, mentions, sources and link
  sets only, never event ids.** Event ids change whenever grouping changes, so a constraint on
  an event id could silently attach to a different event in the next round and break flip
  detection.
- **Hypothesis:** the set of disputed links switched on, the solved times, the score vector
  (§6.5.6) and the cards it explains or contradicts.
- **Review question:** `question`, `evidence_ids`, `options` [{label, consequences}],
  `answer`, `answered_by`, `answered_at`, `reasoning`.

### 4.9 Case location map

Locations (camera fields of view, booth, pavement, road, the far side of the road), with
minimum travel times between them in seconds. This is supplied with the evidence or drafted by
the Case Brief, then confirmed.

### 4.10 Trace record

Every LLM call (model id, prompt version, prompt hash, response hash, cache hit), every checker
verdict (rule, inputs, result) and every planner decision (input findings, choice, reason).

---

## 5. The evidence scales

Defined once in `forensynth/levels.py` (I14). Every component reports levels; numbers are
used internally only for ranking and metrics.

### 5.1 Event level

| Level | Meaning |
|---|---|
| E5 | Observed by **two or more independent informants** |
| E4 | Observed by **one** informant |
| E3 | Reported, **and** backed by an independent source |
| E2 | A single report, **or** inferred |
| E1 | Claimed **only** in the first report (FIR) |

Rules:
- **An event's level** is the highest level that its cards satisfy.
- **Independent** means distinct `informant_id`s, none of which `depends_on` another. Two
  cameras count as two informants; two statements by Kamala count as one; the FIR's CCTV
  description adds nothing.
- **Machine logs** (an ATM terminal journal) count as an **observing** informant for events at
  the machine (the card-reader fault). They are never identity evidence for a person.
- **Prompted-only** (seen in pass B, not in pass A): drop one level, and **never count towards
  E5**.
- **Contradicted** by a card at the same or a higher level: mark it contradicted, keep the
  level, and raise a finding.

### 5.2 Identity level (for `same_entity` links)

| Level | Meaning |
|---|---|
| ID3 | Two independent strong cues (e.g. stated name and matching voice; the same phone number and name) |
| ID2 | One strong cue: exact account or number; a voice match with ≥8 s of speech on both sides; a full name with low name frequency; a highly distinctive appearance |
| ID1 | Weak cues only: common appearance, a partial name, a short voice clip |
| ID0 | No identity evidence |

Merges are allowed at ID2 and above. ID1 links are reported as "possibly the same person" and
never merged.

### 5.3 Offset status

| Status | Meaning |
|---|---|
| reference | The reference clock |
| established | ≥2 independent shared events support the offset |
| suggested | One shared event |
| unconstrained | No shared events; range = recorder bounds |
| relative only | Linked by shared events to other recorders, but not (through any chain) to the reference clock. Only offsets relative to each other are reported. |

Shared events depend on which same-moment links are switched on, so the status is computed
**separately inside each rival explanation** (§6.5.4), not once for the whole case.

**Sign and wording.** True time = reading + offset, so a clock running 30 s **ahead** has offset
**−30**. Reports always use words ("CAM-street recorder runs 24-36 s ahead"); signed numbers
appear only in the trace.

### 5.4 Combining the scales in a statement

An event's level (§5.1) and the identity level of who did it (§5.2) are separate, and every
statement shows both. **No statement asserts an identity more strongly than its link level.**
For example: "A man (possibly Person A, ID1) left the booth (E5)", not "Person A left the booth
(E5)". The same applies to inferred attributions (§6.4.5), which are always worded as inferred.

---

## 6. Components

For each component: job, inputs and outputs, method, the LLM's role, the checker's role,
failure modes handled, and tests.

### 6.1 Evidence locker (no AI)

- **Job:** chain of custody and the facts the rest of the system relies on.
- **Does:**
  - hashes and fingerprints each file
  - extracts metadata
  - records `recorder_id` (from metadata or the person submitting it; never guessed from OCR)
  - records the recorder's timezone and format
  - records coverage
  - detects duplicates and re-exports, filling `depends_on`
  - registers the location map
- **Overlay integrity:** read the overlay clock at ≥5 frames per clip and check that it
  advances one second per second (within 2%) and never goes backwards. A failure produces an
  integrity finding, and that clip's overlay time gets `time_basis=unreliable`. The solver never
  absorbs it as an offset.
- **Two clocks in every video file.** The overlay shows the recorder's displayed time; the
  container holds frame timestamps (PTS). Following SWGDE's guidance on time-based video
  analysis: use container timestamps for timing **within** a clip, the overlay for **absolute**
  time, and cross-check them. A mismatch (overlay jumps the container doesn't, or the reverse) is
  an integrity finding. Gaps in container timestamps (dropped frames, motion-triggered recording)
  are written to `coverage` as recording gaps.
- **Ambiguous dates** (`05/01`) become two candidate readings, resolved by the solver or by a
  human.
- **Late evidence:** adding a source creates a new `case_version`. Human answers carry their
  version, and any answer touching the new evidence is reopened.
- **Tests:** duplicate detection; a tampered overlay; ambiguous dates; hash stability.

### 6.2 Case Brief agent and the schema library

- **Schema library** (`schemas/`, versioned YAML, written by hand):
  - `atm_tamper@1`, `atm_robbery@1`, `chain_snatching@1`
  - each defines roles, event types (with definitions and the identity cues that matter),
    expected order (soft), entity types and typical locations
- **Job:**
  1. read the first report, or skim all the evidence if there is none
  2. **choose** a library schema (or `none-fits`)
  3. **fill it in**: names, descriptions, numbers, time window and places, each with its quote
  4. add up to 3 extra event types, each flagged `added`
  5. write **watch-lists** (video and audio only)
  6. write **claims to test**
- **If no schema fits:** generate a draft, flagged `generated`. It is used for this case and
  reviewed before joining the library. This path is evaluated separately on held-out domains.
- **Grounding:** every filled field cites a quote. An unquoted field is marked
  `general_knowledge`.
- **FIR window:** used for ranking only. **Nothing is filtered by it.**
- **Tests:**
  - schema choice accuracy on validation
  - the same input gives the same choice (cached)
  - a case with no FIR
  - a misleading FIR, where the open pass must still find what the FIR omits

### 6.3 Field agents

There are three steps for every file:

| Step | Input | Output | Notes |
|---|---|---|---|
| **Pass A, describe** | The file only | Free-text descriptions with grounding, participants, speech act, times as written | No schema, no FIR, no watch-list |
| **Label** | Pass A cards + schema | `event_type` per card (`other` / `out_of_scope` allowed) | Cheap; re-run alone when the schema changes |
| **Pass B, checklist** | File + watch-list | Present / absent / can't tell per item, with frame or quote, plus `coverage_ok` | Video and audio only. An absent answer on an FIR detail becomes a finding **about the FIR** and never lowers other cards. |
| **Person counts (no AI)** | Video frames | Number of people per frame from an open-source person detector (RT-DETR, Apache 2.0) | A deterministic check on the VLM: if the video agent's card and the detector's count disagree, that is a finding. The Critique's head-count check (§6.6) uses these counts. |

**Text agent:** documents, the first report, emails, SMS, chats, statements, machine logs.
- Quotes are checked (`verify_quote`).
- Headers give `report_time` and the author account.
- "Just now" / "a few minutes ago" become `event_time = [report_time − horizon, report_time]`.
- Questions are not events. Hypotheticals and quotes are labelled with their speech act.
- Machine-log codes are never actors; entries are attributed to `unknown#cN`.

**Audio agent:**
- Steps: transcription, diarization (with per-segment confidence), voice embeddings (only for
  segments ≥2 s; identity use only when ≥8 s in total), self-identification (names, numbers,
  normalised), and the same speech-act rules.
- In interviews, the officer's assertions are the officer's claims.

**Video agent:**
- Uses its tool loop (clock reading, zoom, re-watch, frames).
- Names people **per clip only**.
- "Looks like Person X from clip 1" becomes a `same_entity` **proposal** with appearance
  evidence, sent to ER. It is not decided by the agent, which fixes today's
  `people_registry.json`.
- Records coverage.
- **Optional, long footage only:** when a clip runs for hours, a segment picker (Holmes-VAU, an
  open ~2B surveillance-video model; licence and weights to be confirmed) selects the segments
  sent to the video agent, to save VLM calls. Segments it skips are recorded as "not examined"
  in coverage, so they can never support an absence (I6).

**Language handling:**
- Transliteration variants of names.
- Number normalisation ("nine eight four five zero" → 98450).
- The Whisper language is recorded.

**Tests:**
- Speech-act cases.
- Event time vs report time (email "just now").
- A pass-A run that has not seen the FIR.
- Checklist absence with and without coverage.
- An injection text in an email (§9).

### 6.4 Entity Resolution agent

#### 6.4.1 Candidate pairs

Blocking on shared accounts, name similarity (with transliteration), voice similarity, and
appearance similarity weighted by distinctiveness. Iteration is sorted (I8).

#### 6.4.2 LLM proposal

JSON: `{pair, decision: same | different | unsure, evidence: [{type, card_ids, quote_or_frame}]}`.

#### 6.4.3 Identity checker (rules)

| Rule | Check |
|---|---|
| R1 | Every evidence item is a real identity cue of an accepted type, **re-verified by a tool**: voice similarity recomputed, name normalised and compared, number exact, appearance attributes compared. The resulting level (§5.2) must be ≥ ID2. |
| R2 | **Cannot-link:** the two mentions are distinct people in the same frame or recording; they are at places whose travel time is impossible given the solver's windows; or a human `must_not_merge` exists. |
| R3 | **Whole-group check:** after a tentative merge, apply R2 to every pair in the new group. Chains of weak links never add up to a merge. |
| R4 | **Not evidence (I4):** same moment, role, co-presence, timing. A role clash on an accepted merge becomes a **finding** ("described as both witness and accomplice"), never a veto. This replaces v1's `_CONFLICTING_ROLES` rule-out. |
| R5 | **Distinctiveness:** cue weight = 1 − (how common it is in this case's mentions); name weight depends on name frequency. |

A rejected proposal goes back to the LLM with the failed rule. At most 2 retries per pair.

**Split step** (borrowed from the checker-splitter idea in ImCoref-CeS). After clustering, the LLM
reviews each group of three or more mentions and may propose **splitting** it, citing the
evidence. A split goes through the same rules: it is accepted when the group fails R2/R3, or when
the cited evidence shows two distinct people. Merges and splits are both logged as constraints
(I7).

#### 6.4.4 Outputs

Clusters from ≥ ID2 links; ID1 links listed as possible matches; `used_by` links for accounts
and devices; group entities with counts.

#### 6.4.5 Attribution

When an act is evidenced but its actor isn't identified (the ATM log), and exactly one
entity's solved presence window covers it, add an `inferred` attribution edge at level E2 with
that reason. It is never a `same_entity` link.

#### 6.4.6 Hints from other components

- The Timeline may only send "**re-examine this pair**".
- The Showrunner turns that into a re-look question for the field agent.
- New identity evidence goes through R1-R5 like any other.

#### 6.4.7 Tests

- Lookout posing as a witness: must merge on identity evidence despite the role clash.
- Two people in black hoodies: must not merge on appearance alone.
- A shared family phone.
- A weak-link chain.
- Placeholder names.
- **Transliterated names** (Kamala / Kamla, initials, reordered names). A study of LLM entity
  matching (OpenSanctions Pairs) found transliteration to be the main failure mode.
- Different hash seeds give the same output.

### 6.5 Timeline agent

#### 6.5.1 T1, time reader

Each card's time becomes a range on its recorder's clock:
- overlay: ±0.5 s, or the frame tolerance
- explicit: ±30 s
- relative: from the anchor, with the uncertainty of the stated amount
- vague: an LLM maps the phrase to a range, with the quote ("around five past ten" →
  [10:02, 10:08])
- window: the FIR's range
- before_report: [report − horizon, report]

Every range carries a **date**. A time with no date (an overlay showing only hh:mm:ss) is dated
from the source's metadata, or else from the manifest's `case_window`. If that window spans
midnight, the time gets both candidate dates and the solver keeps the one that fits.

#### 6.5.2 T3, same-moment proposals

The LLM proposes `same_moment(card_a, card_b)` for compatible event types with compatible
participants. These become **candidate** edges; the solver decides which are accepted.

**Fitting is not enough.** The solver checks consistency, not truth: two different exits a few
seconds apart would fit as one. So a candidate also needs **compatibility evidence**:
- the same event type after labelling, or a pair the schema lists as `compatible_types` (one happening labelled differently by different sources, e.g. "exit" and "flee")
- participants that don't contradict each other
- identity level ≥ ID1 between the actors (or one side unidentified)

A link accepted only because it fits, without compatibility evidence, is marked `fit_only`, and
events built on it are one level lower. The precision of same-moment proposals is measured
separately (§11.3). This limitation of the propose-and-check approach is stated in the paper.

#### 6.5.3 T2+T4, one solver (Simple Temporal Network)

**Variables** (seconds from the case origin Z):
- `s_e`, `f_e`: start and end of each card-event
- `o_k`: offset of each recorder k, defined as **true time = reading + o_k**

**Constraints** (every one has the form `x − y ∈ [lo, hi]`):

| Source | Constraint |
|---|---|
| Card time reading r ∈ [r_lo, r_hi] on recorder k | `s_e − o_k ∈ [r_lo − ε, r_hi + ε]` (similarly for `f_e` when the end is observed) |
| Duration | `f_e − s_e ∈ [d_min, d_max]`; default `[0, ∞)` |
| Reference recorder | `o_ref − Z ∈ [0, 0]` |
| Other recorders | `o_k − Z ∈ [−max_abs_offset_k, +max_abs_offset_k]` |
| Accepted same-moment | `s_a − s_b ∈ [−τ, τ]` and `f_a − f_b ∈ [−τ, τ]` (τ from the event type, default 5 s) |
| Event time vs report time | `f_e − report_e ≤ 0` (report on its own recorder: `report_e − o_j ∈ [rt − ε, rt + ε]`) |
| Explicit order stated in a source | `s_b − f_a ≥ 0`, with its quote |
| Declared offset (manifest, §4.0) | `o_k − Z ∈ [d − δ, d + δ]` (δ from `method`); a measured shared event outranks it when they clash |

**Clock drift is not modelled.** Each recorder has one constant offset, which is adequate for
incidents lasting minutes. Camera clocks drift noticeably within an hour (RocSync), and a drift
rate cannot be written as a difference constraint. For evidence spanning hours, the recorder is
split into time windows, each with its own offset variable, and the windows are linked by a
bound on how far the offset can change between them. Long incidents are a stated limitation.

**Not in the solver:** anything with an "or". "A before B, or B before A" and travel-time checks
between unordered events make the problem NP-hard (Allen's interval algebra in general). They
run **after** solving, as checks on the solved windows (6.5.5).

**Algorithm:**
1. Bellman-Ford over the distance graph (equivalently Floyd-Warshall at this size) gives
   feasibility and, from the shortest paths to and from Z, the **range of every variable**.
2. A negative cycle means a contradiction. Extract the cycle's constraints, then shrink them by
   deletion filtering (drop one, re-check, keep it out if still infeasible) to get a **minimal
   clashing set**. Report the cards behind it.

**Choosing offset values:**
1. Start with recorders in order: reference first, then `established`, then `suggested`. Ties
   within a status are broken by `recorder_id`, sorted, so the result is repeatable.
2. If 0 is in a recorder's range, fix it at 0; otherwise leave the range.
3. Recompute after each fix.
4. Recorders with status `relative only` are not fixed against the reference; only their offsets
   relative to each other are reported.
5. Always report the range and status (§5.3) next to the chosen value, for example "CAM-street
   recorder: runs 24-36 s ahead (offset −36…−24 s), suggested (1 shared event); 0 not possible".

**Size and cost:** for a case with ~100 cards, ~250 variables and ~1,000 constraints, one solve
takes milliseconds. The implementation is about 200-300 lines on networkx.

#### 6.5.4 Rival explanations

- **Disputed links** D = same-moment candidates flagged by the Critique ∪ candidates that
  appear in a minimal clashing set. All other candidates stay fixed. |D| ≤ 10; beyond that, the
  ones with the lowest proposal confidence are fixed off.
- Enumerate the subsets of D (≤1,024 solves) and keep the feasible ones.
- **Score each lexicographically:**
  1. fewest cards left contradicted
  2. fewest extra events, i.e. disputed links switched off (so "one exit" beats "two exits"
     when both fit)
  3. fewest non-zero offsets
  4. fewest `suggested` offsets used
- Report the top 3 with their differences.
- **A tie on (1)-(2)** means unresolved: the result is a review question (§6.8) and both
  explanations are kept in the report.
- **A winner must not rest on a suggested offset.** The ranking prefers fewer events, so on its
  own it would always choose "one exit, clocks apart" whenever the clocks are allowed to differ.
  That is the "explaining away" risk again. So, for the top explanation: force every offset it
  uses with status `suggested` (§5.3, computed **within this explanation**) to 0 and re-solve. If it is no longer feasible, its win
  depends on a single shared event, and the result is **unresolved**: both explanations are
  reported, and a review question is raised. Only `reference` and `established` offsets may
  decide a winner.

#### 6.5.5 Post-solve checks (on solved windows)

- **Two places at once:** for each entity, any two events at different locations whose windows
  force them less than the travel time apart.
- **Order expectations from the schema (I11):** if the solved windows force B before A where
  the schema expects A before B, raise a finding.
- **Missing expected step:** for example, nothing between "enter" and "exit"; a finding at
  "gap".

#### 6.5.6 T5, labelling

Event level (§5.1) from independent informants, basis and prompted status. Claim status for
each claim node (supported / contradicted / untested).

#### 6.5.7 Graph

NetworkX, kept from v1, with the nodes and edges of §4. It is exported for the report, the
scene and the dashboard.

#### 6.5.8 Tests

- **Double exit**, three versions:
  - shared recorder → contradiction finding
  - separate recorders, one shared event → **unresolved**: both explanations reported, offset
    `suggested`, review question raised
  - separate recorders, two or more shared events → one exit, offset `established`
- A tampered overlay is not absorbed.
- Email "just now" placed before the send time.
- Duration claims.
- No reference clock (times labelled relative).
- A forced two-places-at-once.
- Determinism.

### 6.6 Critique agent

- **Owns** meaning-level and story-level problems:
  - statement vs footage
  - claim nodes (denials, FIR allegations) vs events
  - head-count vs group and event participants, and vs the person detector's counts on the
    matching frames (§6.3)
  - prompted-only findings
  - FIR details answered absent
  - gaps in expected steps
  - integrity findings from the locker
  - a review of the **losing rival explanations** (is the winner winning for a good reason?)
  - single-source serious claims
- **Does not re-report** checker verdicts (identity rules, solver feasibility). It reads them;
  it doesn't duplicate them.
- **Method:** rules over the graph, plus one LLM pass for meaning-level contradictions. Every
  finding must cite evidence ids or it is dropped. Duplicates are removed by (kind, evidence id
  set).
- **Tests:** findings caught vs false alarms on the 30 planted-problem scenarios.

### 6.7 Showrunner (planner)

**Input:** the open findings, constraint history, budget left and round number. **It does not
see an overall score** (no score to game).

**Action whitelist:**

| Action | Precondition |
|---|---|
| `rerun_er(hints)` | Hints are re-examine pairs or must-not-merge from checkers or humans |
| `rerun_timeline(disputed)` | The disputed links changed |
| `relook(source, question)` | A specific identity or detail question; VLM budget left |
| `revise_schema(reason)` | Many `other` cards, or a repeated FIR/schema clash |
| `human_review(question)` | §6.8 triggers |
| `finish` | No blocking findings, or the guards stop the loop |

**Output:** JSON `{action, target, question, reason}`. An invalid choice is rejected and the
rule fallback is used.

**Guards (code, cannot be overridden):**
- ≤3 rounds
- budget per case (LLM and VLM calls)
- convergence (nothing changed → stop)
- recurrence (the same finding after its fix → human)
- **flip detection** (a decision undone without new evidence → human)
- blocking finding types that always go to a human

**Loop actions may drop inferred edges only (I1).** Contradictions are resolved by explanation
or by a human, never by deleting information.

**Rule fallback:** v1's rule table, kept for when the LLM is unavailable, and used as the
ablation baseline for C4.

### 6.8 Human review

- **Pauses** (LangGraph interrupt with a SQLite checkpointer) only for:
  - unresolved rival explanations (a tie)
  - an explanation left unresolved because its win depends on a `suggested` offset (§6.5.4)
  - an identity question that changes a finding with no evidence either way
  - a fused group that contradicts itself
  - guard stops
- **Report flags only** (no pause) for: single-source serious claims, integrity problems,
  processing failures.
- **Packet:** the question, the exact evidence (clip and time, transcript lines, scores), and
  the options with what each changes. No pre-selected answer (against automation bias).
- **Answer:** becomes a constraint (`origin=human`), with the reviewer's reasoning. The graph
  resumes and re-runs only the affected stages.
- **Revisiting:** answers are tied to a `case_version`. New evidence reopens them.
- **A human answer that clashes with the evidence:** if a human constraint appears in a minimal
  clashing set, the clash is reported **including** the human answer, and the question is
  reopened. Neither the answer nor the evidence is silently overridden.
- **No answer:** the case finishes; the question is listed as unresolved.
- **Metrics:** escalation rate, and the share of escalations a reviewer agreed were needed.

### 6.9 Outputs

**Timeline:**
- events with start/end ranges, level, participants with per-event role hints, sources and
  independent informants
- offsets with status
- rival explanations

**Report:**
- **Built from graph facts with sentence templates** and fixed level words.
- An LLM may only smooth the wording. A **sentence checker** then maps every sentence back to
  graph facts and removes any that don't match (I9).
- **Neutral labels** ("Person A"), with "described as the accused in the FIR" as a sourced
  attribute.
- **Both levels in every statement** (§5.4): no sentence states an identity more strongly than
  its link level.
- **Sections:**
  - summary
  - timeline
  - people and identity links (with levels)
  - contradictions and clashing sets
  - rival explanations
  - gaps
  - first-report claims and their status
  - prompted-only findings
  - unresolved questions
  - method and provenance (models, prompt versions, offsets)

**Scene:**
- A schematic 2D layout from the location map.
- Positions over time from solved windows, with uncertainty shown.
- Inferred segments marked.
- Labelled "illustrative: a demonstrative aid, not a substitute for the evidence".

**Trace:** §4.10, exported with the run manifest (§8).

---

## 7. Control flow, the loop and termination

- **Order:**
  - one pass: locker → brief → field agents → label → checklist → ER → timeline → critique
  - then at most 3 planner rounds
- **Termination is guaranteed** by: the round cap, the budget, the convergence check,
  append-only constraints (a finite number of possible constraints), and flip detection.
- **Re-runs are partial:**
  - `rerun_er` re-runs ER, Timeline and Critique
  - `rerun_timeline` re-runs Timeline and Critique
  - `relook` re-runs one source's field agent, then label, ER, Timeline and Critique
  - `revise_schema` re-runs label (not pass A) onwards
- **Every round is versioned** in the memory store (kept from v1).

---

## 8. Reproducibility

- **LLM cache** keyed by `hash(model_id, prompt_version, rendered_prompt, params)`. The cache is
  the guarantee: temperature 0 on hosted APIs is **not** deterministic, and the paper says so.
- **Run manifest:** git commit, config, the hash of every evidence file, model ids, prompt
  versions, cache snapshot id.
- **Determinism:** `PYTHONHASHSEED=0` set by every entry point. Sort before every tie-break and
  every iteration over a set or dict. A test runs the same case under seeds 0-4 and compares the
  output byte for byte. (v1 already changed results with the hash seed; see the comment at
  `entity_resolution.py:1482`.)
- **Thresholds** (ε, τ, voice similarity, max offsets, budgets) live in one config file, are
  set on validation only, and are printed in the manifest.
- **Archived caches.** Hosted providers retire models; once a model is gone, the cache is the
  only way to reproduce a result. Every result reported in the paper is published with its cache
  snapshot and run manifest, and the manifest notes any model that has since been retired.
- **CI runs offline.** CI uses recorded LLM responses (the cache) and mocks only: no API keys,
  no cost, deterministic. Tests against live models run by hand and are logged.

---

## 9. Security and data handling

- **Prompt injection (I13):**
  - evidence is passed inside clearly marked data blocks
  - system prompts state that evidence content is never an instruction
  - only schema-validated JSON is accepted
  - tool calls are chosen by the agent loop, never by evidence text
  - planted-injection test cases are part of the test suite, following the design of the
    evidence-borne injection study (Kim, Kim & Min, DFRWS APAC 2026): clean items plus injected
    variants of each, measuring **both** directions (pushing innocent evidence towards
    "suspicious", which succeeded 54% of the time in that study, and hiding suspicious
    evidence). That study found treating evidence as untrusted data cut attack success from
    31.3% to 0.6%; our tests check we get a comparable reduction.
- **Privacy:** hosted APIs (Groq, Gemini) are acceptable for synthetic and semi-synthetic
  research data only. Real police evidence requires the **fully local configuration**
  (open-weight LLM, Qwen-VL, Whisper, pyannote), which must stay working and is tested. India's
  DPDP Act 2023 is noted in the paper.
- **Access:** answer keys are stored outside the pipeline's read paths (I12), with a runtime
  guard that raises an error if a pipeline module opens them.
- **Licences and ethics.** A licence table (`docs/LICENCES.md`) lists every model and dataset
  with its licence and any conditions: pyannote models are gated behind a licence agreement;
  Gemini's terms apply to evidence sent to it; YOLO is AGPL (not used; RT-DETR is Apache 2.0);
  MEVA and UCF-Crime/UCA have their own terms. Any real police data needs institutional ethics
  approval and a data agreement before it is used.

---

## 10. Models

| Job | Default (research) | Local configuration |
|---|---|---|
| Case Brief, ER proposals, same-moment, Critique, planner | gpt-oss-120b via Groq (gpt-oss-20b for cheap calls) | gpt-oss-20b or a Qwen 7-8B instruct model on Colab |
| Text extraction | gpt-oss-20b via Groq | same as above |
| Video | **One model for all reported numbers.** Gemini Flash for the 9 Dec results; Qwen2.5-VL-7B / Qwen3-VL-8B for the paper (re-run everything, or report the two as separate configurations) | Qwen-VL on Colab; 3B 4-bit on the laptop for development |
| Speech | faster-whisper small/medium, pyannote 3.1, ECAPA embeddings | same |
| Embeddings | all-MiniLM-L6-v2 / bge-small | same |
| Person counts (checker, no AI judgement) | RT-DETR (Apache 2.0) | same; runs on the laptop |
| Segment picker for long footage (optional) | Holmes-VAU (~2B; licence and weights to be confirmed) | same, on Colab |

Every component in this table has an open-weight option, so v2 can run with no closed API at all
(the local configuration, §9).

The laptop (6 GB GPU, 16 GB RAM) is for development and small models. Colab is opened through
the official VS Code extension; never tunnelled. Check model names are current before use.

---

## 11. Evaluation

### 11.1 Data

| Set | Contents | Use |
|---|---|---|
| Dev | Old generator sets; Cases 001, 009, 010 | Building and debugging |
| Validation | New generator cases (new seeds); the 30 planted-problem scenarios | Setting thresholds; statistics |
| Locked test | New generator cases with paraphrased evidence; held-out robbery type; new semi-synthetic cases made by someone who doesn't tune the pipeline | Run once at the end; every run logged |
| **External real data** (component checks) | **MEVA** (multi-camera surveillance video with activity labels): shift each camera's times by known amounts and check the solver recovers the offsets. **UCF-Crime with UCA's human captions**: score the video agent's pass A on real surveillance footage. | Answers "it only works on data the authors made", for the two components where real labelled data exists. Check both licences (§9). |

State plainly that the team wrote both the generator and the pipeline. **The person who makes
the held-out cases is named in §16.1 (D7).** If no such person is available, held-out cases are
written by a **different LLM** from a written brief that the developers never see.

### 11.2 Answer-key format

- **People and entities:** accounts, devices, groups.
- **Recorders:** with `true_offset`, and which cameras share them.
- **Events:** type, participants, start/end **ranges**, supporting sources, expected level.
- **Temporal relations.**
- **Identity links:** each with its proof, or `undetermined`.
- **Attributions.**
- **Claims:** first-report claims with their status.
- **Expected findings.**
- **Gold schema** (library id and filled fields).
- **Coverage notes.**
- **Rule:** written from the evidence, and committed **before** the first run on that case.
- **Compatibility:** keys are written in the **current format** (`cases_real/*_answer_key.json`),
  with the new fields added alongside (`informant_id`, `depends_on`, `recorder_id`,
  `undetermined`, `time_range`). The v1 scorer (`pipeline/evaluate_real.py`) ignores fields it
  doesn't know, so the same keys score v1 now. The v2 harness converts them to the full
  structure above. There is one set of keys, not two.
- **Required until v2 ships.** The v1 scorer fails if any of these is missing or changes shape.
  New information goes into **new** fields; these are never replaced:

  | Field | Shape |
  |---|---|
  | `case_id` | string |
  | `people.<id>.role` | string |
  | `people.<id>.description` (or `match_appearance`) | string |
  | `evidence` | dict of items, each with `modality` |
  | video items | `window` [start, end] and `camera` |
  | audio items | `audio_file` |
  | text items | `source_doc` |
  | `evidence.<id>.people[]` | `person`, `part`, `event` |
  | claim items | `claims[]` with `sentences`, `says`, `event`, `person` or `persons` (optional `category`), plus `author` on the item |
  | `events[]` | `event_id`, `person`, `action`, `time` (**one timestamp**; a range goes in `time_range`) |

### 11.3 Metrics

| Component | Metric |
|---|---|
| Events | Moment-level precision, recall, F1 (**primary**) |
| ER | B³ F1 (**primary**); identity-link precision by level; abstention credit on `undetermined` |
| Timeline | Pairwise temporal-relation F1; time-range coverage of the true time; offset error and status calibration |
| Rival explanations | Is the true explanation ranked top 1 or in the top 3 |
| Report | **Unsupported-claim rate** (primary); level accuracy. Scored in three separate parts, following the evidence-binding study (§15): **supported findings**, **justified abstentions** (saying "can't tell" where the key says `undetermined`), and **factual agreement** with the key |
| Proposals | Precision of LLM same-moment proposals and of ER merge proposals, measured separately from the checkers' verdicts (a feasible proposal can still be wrong, §6.5.2) |
| External checks | Offset recovery error on MEVA; pass-A description quality against UCA captions |
| Critique | Expected findings caught; false alarms |
| Human review | Escalation rate; justified-escalation rate |
| Case Brief | Schema choice accuracy; prompted-only rate; FIR-error detection |
| Cost | LLM/VLM calls and seconds per case |

### 11.4 Baselines and ablations

- **Baselines:**
  - v1 (today's system)
  - a single long-context multimodal LLM given all the evidence
- **Ablations, removing:**
  - the identity checker
  - the solver (use raw timestamps)
  - clock offsets (all fixed at zero)
  - pass B
  - the Case Brief (generic prompts)
  - the planner (rule fallback)
  - the whole loop
  - each modality

**Expected results, written down before any test run.** v2 is not expected to win on every
metric. A single large model may match it on event F1. Where v2 is expected to win, fixed in
advance: unsupported-claim rate, consistency (no clashing claims left unexplained), offset
recovery, justified abstentions, and traceability. The paper reports all metrics, including
those where v2 does not win.

### 11.5 Statistics

- Per-case results for the semi-synthetic cases (too few for confidence intervals).
- Bootstrap confidence intervals and paired tests over the scenarios and generator sets. 30
  scenarios are too few for ablation differences of a few points, so generate more scenarios
  from new seeds for validation and test, and report **effect sizes with intervals**, not only
  p-values.
- 3-5 repeated runs with the cache disabled, to measure LLM variance separately.

### 11.6 Tests

- **Invariant tests:** I1-I15, run in CI.
- **Metamorphic tests:**
  - rename people
  - shuffle input order
  - shift every clock by a constant (output times must shift and nothing else change)
  - swap domain vocabulary
  - drop a modality
  - plant a contradiction (it must be found)
- **Component benchmarks: not run.** Public benchmarks (AMI, MATRES, ECB+, VIRAT) don't test
  claims C1-C5. For off-the-shelf parts (pyannote's diarization error, Whisper's word error),
  cite the published numbers if reviewers ask.

---

## 12. Input evidence requirements and Case 001

### 12.1 Every case must provide

- The **raw files only**. No pre-written observations in what the pipeline reads.
- For every file: recorder, camera/device, location, received from and when, informant, and
  `depends_on` where applicable.
- **At least two shared anchor events per recorder pair** whose offset should be testable (for
  example, a person visible on both cameras, or a door-sensor log against a camera entry).
- Email `Date` and server receipt times; call id, number and duration; recording start times.
- A location map with rough travel times.
- An answer key in the §11.2 format, written before any run.

### 12.2 Case 001 decisions and fixes

| Item | Decision needed / fix |
|---|---|
| **Recorders** | **Decide:** CAM 01 and CAM 03 on **separate recorders** (the double exit tests the offset solver) **or one shared recorder** (it stays a real contradiction). The answer key must say which. |
| Anchors | If separate: add a second shared event (Kamala visible on both cameras, or match the ATM door-sensor time to the CAM 01 entry). |
| Clocks | ATM log = reference (network). Recorder offsets as decided above. Email `Date` ≈10:10 plus a server receipt ≈20 s later. Call record with id and 35 s duration. FIR copies the CCTV times. |
| Audio 1 | Move to ≈10:30 (first questions by a beat constable); check it uses the same voice as Audios 2-3. At 4.2 s with no name it can only reach ID1 (§5.2), so the key marks its link to Kamala as **possible / `undetermined`**, never as a merge. |
| Audios 2-3 | Add the dispatcher and officer voices (diarization test); lengthen Audio 3 to 45-60 s. |
| FIR | Remove the answer leaks (full witness outfit and phone number; full CCTV description). |
| Kamala's position | Check clip 2 (10:03:34): she says she was waiting before he went in. Either she is visible, or her statement needs adjusting, or keep it as a deliberate contradiction. |
| Clip 4 format | Re-export it to match CAM 01, or keep it as a deliberate integrity test, and state which in the key. |
| Generator leftovers | Remove noise tags and confidences from the evidence files. |
| ATM log | Key: an **attribution** to the man in the booth, not an alias. |
| Answer key | Rewrite `cases_real/CASE_001_answer_key.json` in the §11.2 format (it still describes the old story). |
| Vague times | Add the range as `time_range`; keep `time` as one timestamp for the v1 scorer (§11.2). |

Cases 009 and 010 follow the same checklist.

---

## 13. Migrating today's codebase

The decision is to **modify the existing codebase** on branch `v2-design`. `langraph+field_agents`
stays runnable for the 9 Dec demo and as the v1 baseline. Patch fixes, dead code and unnecessary
code are **not** carried over.

### 13.1 Sanity audit (before any feature work)

1. **Inventory every `FIX:` comment and case reference** (≈70 FIX comments in ER, shared.py and
   Timeline; comments citing "found via real CASE_ATM_002/004"; any `CASE_` ids in code). Classify
   each one:
   - **L (lesson):** a real-world behaviour. Becomes a test that names no case; the code may stay
     if the new design keeps that path.
   - **C (case tweak):** exists to make one case pass. Removed.
   - **S (superseded):** replaced by the v2 design. Removed when its replacement lands.
2. **Dead code:** static analysis (vulture) plus coverage from running the test suite and a
   benchmark. Remove anything unreachable or unused, for example the code after `return` in
   `ContextScoringAgent.precompute_batch_scores` and the legacy `pipeline/pipeline`.
3. **Duplicates:** one definition per concept. `CAUSAL_ACTION_RULES` has three copies, and it is
   removed entirely by I11.
4. **Vocabulary:** list every domain word list in code (`ACTION_TAG_FRAGMENTS`,
   `ACTION_NAME_TO_TAG`, `ACTIONS`, ER `ACTION_TOKENS`, topical sets, appearance word lists, the
   reliability table, the renderer's ATM floor plan). Each moves to schema data or is deleted.
5. **Known bugs** carried into tests:
   - `[local-LLM]` label on cloud edges
   - role-difference prefilter at 0.05
   - ER LLM-key check
   - the stale model comment
   - the FIR-detection regression
   - corroboration counting records (`timeline_agent.py:2855`)
   - video cross-clip registry
   - chat event time = message time (`text_agent.py:402`)
6. The audit result is written to `docs/V2_AUDIT.md`: one row per item with file:line, class and
   action. Reviewed by the team before deletions start.

### 13.2 Guard checks (CI; the build fails on any)

| Check | Catches |
|---|---|
| G1 | A case id pattern (`CASE_[A-Z]+_\d+`, real case names) in non-test code or comments |
| G2 | A term from an explicit **domain-only term list** (`schemas/domain_terms.txt`: atm, card reader, skimmer, fascia, terminal ids, …) outside `schemas/` and tests. Generic words ("enter", "door") are never on the list. |
| G3 | A `FIX:` comment (fixes go in commit messages and tests, not code comments) |
| G4 | The same constant name defined in two modules |
| G5 | An entry point that doesn't set `PYTHONHASHSEED` |
| G6 | Pipeline code that opens the answer-key directory (static check plus runtime guard) |
| G7 | Unvalidated hand-offs: every stage boundary loads through the pydantic models |
| G8 | The invariant tests (I1-I15) and metamorphic tests |
| G9 | A new fix merged without a test that names no case |
| G10 | **Input-specific literals in code** (I15): evidence file names or extensions tied to one case, case folder paths, camera labels ("CAM 01"), device or terminal ids, phone numbers, email addresses, person names. Plus the rename metamorphic test: rename everything in a fixture bundle and compare the outputs. |

### 13.3 Reuse, rebuild, drop

| Reuse (adapt) | Rebuild | Drop |
|---|---|---|
| LangGraph graph structure | Data model (§4); evidence locker | ATM vocabularies in code |
| Whisper, pyannote, voice wrappers | Case Brief and schema library | Case-driven patches (class C) |
| Video tool loop and backends | Field-agent pass A / label / pass B split | Expected-order edge creation |
| `verify_quote`, LLM JSON client | ER propose-check | Timeline stages 3-6 internals |
| SQLite versioned memory store | STN solver, moments, rival explanations | `_CONFLICTING_ROLES` veto |
| NetworkX graph and export | Critique scope; planner; human review | Video `people_registry` merging |
| Evaluation scripts (rewritten for the new keys) | Report from graph; sentence checker | `pipeline/pipeline`; monolithic `shared.py` |
| Generator (dev data only) | Levels module; config; trace | Pre-written observations in real case files |

### 13.4 Ablation switches inside v2

Every component in §11.4 gets a config switch, `ablation.<name>`, recorded in the run manifest.
Each "off" setting is a **simple, documented behaviour written for v2**, never a preserved v1 code
path. Old paths carry the case patches §13.1 removes. v1 is a separate baseline on its own
branch, not a switch.

| Switch | "Off" means |
|---|---|
| `identity_checker` | LLM merge proposals accepted as proposed (no R1-R5) |
| `solver` | Raw timestamps, every offset 0, point times, ordered by timestamp; no clash sets |
| `offsets` | Solver runs with every offset fixed at 0 |
| `same_moment` | No cross-source grouping; each card is its own event |
| `rival_explanations` | Only the top-scoring configuration is kept; no unresolved results from ties |
| `pass_b` | No watch-lists, no checklist |
| `case_brief` | No watch-lists or claims to test; the schema is chosen by a fixed rule (the case's declared domain), not by the agent |
| `planner` | The rule fallback (§6.7) chooses actions |
| `loop` | A single pass, no Showrunner rounds |
| `modality.<text/audio/video>` | Sources of that kind are not loaded |

Each off setting has a test that it runs end to end. Switches are only for evaluation; the
default configuration has everything on.

### 13.5 Order of work

1. Audit and guards (§13.1-13.2).
2. Data model, levels and config.
3. Evidence locker.
4. Evaluation harness with the new answer keys and the locked split.
5. Field agents (pass A / label / checklist).
6. Case Brief and library.
7. ER.
8. Solver and Timeline.
9. Critique.
10. Planner and human review.
11. Report and scene.

Each step ends with tests passing and a validation run. Build a thin end-to-end version early:
one case, the simplest form of each step.

---

## 14. Plan

**The task-level plan (who does what, in which order, with dependencies and the git workflow) is
`docs/V2_WORK_PLAN.md`.** The table below is the phase-level summary.

| When | Work |
|---|---|
| **Now to 9 Dec** (on `langraph+field_agents`) | Phase 0: check the input confirmed with the mentor against §4.0 and §12.1; write its answer keys **in the current format with the new fields added** (§11.2, Compatibility), so `evaluate_real.py` can score them unchanged; lock the test set; honest v1 numbers, stating that v1 **counts corroborating records, not independent informants** (fixed in v2) and that the video agent merges across clips; single-LLM baseline; showcase report and video. **Optional, only if the input is done by ≈3 Dec:** the standalone STN solver module (§6.5.3), which carries over to v2 unchanged. |
| 10 Dec - mid Jan | Contract freeze; shared LLM client; audit and guards; locker; field agents; solver; Timeline; Case Brief; first end-to-end run |
| Mid Jan - early Feb | Full ER; pass B and person counts; rival explanations; Critique; planner; human review; report; evaluation harness |
| Early - mid Feb | External checks (MEVA, UCA); validation runs; **one** locked test run; v1 vs v2; ablations |
| Then | Chain-snatching data; held-out robbery type; paper |

Week-by-week dates and owners are in `docs/V2_WORK_PLAN.md` §4. The added scope in v1.1 extends
the plan by about a week compared with v1.0.

**Rule if time runs short:** cut features (rival explanations, then the planner), never the
evaluation discipline or the invariants.

---

## 15. Novelty and forensic fit

**Related work found so far** (from abstracts and search summaries; read each paper before
citing it):

| Work | What it does | How ForenSynth relates |
|---|---|---|
| VeriScene (arXiv 2609.08342) | LLM agent builds crime scenes from forensic photos and witness statements, with per-claim citations and a re-enactment video; framed as a demonstrative aid | Closest work. ForenSynth differs in modalities (CCTV, audio, logs), clock solving, identity gating and evaluation. C5 follows its per-claim practice. |
| Studiawan, Breitinger & Scanlon 2025 (FSI: Digital Investigation) | Standard methodology and dataset for evaluating LLM forensic timeline analysis on Plaso logs; recommends BLEU/ROUGE | Evaluation precedent. Our structured metrics are argued to be stronger than text-overlap scores. |
| GenDFIR (arXiv 2409.02572) | Rules plus an LLM with retrieval for cyber-incident timelines, on synthetic data | Same "rules plus LLM" idea, for logs only |
| Evidence binding in forensic reconstruction (arXiv 2610.09581) | LLMs gave correct answers with unsupported citations; explicit bindings and abstention fixed it | Supports I2, I9, I10; source of the three-part report scoring (§11.3) |
| Evidence-borne prompt injection (arXiv 2610.29747; DFRWS APAC 2026) | Injected instructions in evidence steer LLM investigators; treating evidence as untrusted data largely stops it | Supports I13; source of the injection test design (§9) |
| SWGDE time-based video analysis; NIST IR 8161; SAE 2025 DVR timestamp study | Examiners must verify a recorder's displayed time and offset by hand; NIST records a DVR clock offset at export | Motivation for C1: automating a step practitioners do manually, with stated uncertainty. Source of the two-clock rule (§6.1) and `declared_offset` (§4.0). |
| RocSync (arXiv 2511.14948) | Per-camera offset and drift from a filmed LED clock | Lab-setting method that needs hardware; ForenSynth works from evidence alone. Source of the drift limitation (§6.5.3). |
| TReMu (arXiv 2502.01630); LLM + STN multi-robot planning (arXiv 2502.19135) | LLMs feeding symbolic or STN solvers | **The STN itself is not the novelty.** The novelty is the formulation: recorder offsets as variables over multimodal evidence, minimal clashing sets, the suggested-offset rule. |
| Holmes-VAD / Holmes-VAU; UCA | Multimodal LLMs for explainable anomaly detection in surveillance video; human captions for UCF-Crime | Optional segment picker (§6.3); real-data check for the video agent (§11.1) |
| LLM-CER (PVLDB); ImCoref-CeS (arXiv 2510.10241); OpenSanctions Pairs (arXiv 2603.11051) | LLM clustering with lightweight checks; an LLM checker-splitter; LLM matching fails mostly on transliteration | Supports propose-and-check ER; source of the split step and the transliteration tests (§6.4) |
| CrimeVision AI (several GitHub student projects) | CCTV + Whisper + an LLM producing timelines and "court-admissible" reports | Looks similar on the surface. ForenSynth's difference is verification, clock solving, stated uncertainty and evaluation; it never claims admissibility (§1.3). |

**Still to search:** temporal constraint networks (Dechter, Meiri & Pearl 1991); clock skew in
digital forensics (super-timelines, log2timeline); event coreference (ECB+); LLM-Modulo /
verifier-in-the-loop agents (Kambhampati et al. 2024); ACH (Heuer); multimodal event
extraction.

**Forensic fit:**

| Requirement | How v2 meets it |
|---|---|
| Known error rates (Daubert) | §11 |
| Chain of custody (ISO/IEC 27037) | §6.1 |
| No fabrication | I2, I9 |
| Uncertainty stated | Ranges, offset status, levels, rival explanations |
| Bias control | Pass A without the FIR; prompted-only marking |
| Neutral language | §6.9 |
| A human decides | §6.8 |
| Repeatable | §8 |

---

## 16. Risks and open decisions

### 16.1 Decisions needed from the team

Every decision has a **human owner and a date**. A review point, whether from a person or an AI
assistant, is accepted only after a person has checked it against the code or the evidence.

| # | Decision | Default if undecided | Owner | Decided on |
|---|---|---|---|---|
| D1 | Recorders in the mentor's input: shared or separate (Case 001 is no longer a reference) | Ask the mentor for recorder metadata | | |
| D2 | Initial schema library contents | `atm_tamper@1`, `atm_robbery@1`, `chain_snatching@1` | | |
| D3 | Video model for the reported numbers | Gemini for 9 Dec; Qwen for the paper | | |
| D4 | Who builds the held-out cases | A named person not tuning the pipeline; otherwise a different LLM from a sealed brief | | |
| D5 | Report language for levels | The §5 wording | | |
| D6 | Location maps: supplied with evidence or drafted by the Case Brief | Supplied | | |
| D7 | Name of the held-out case author | — | | |
| D8 | Use MEVA and UCA (licences checked) | Yes, if the licences allow it | | |
| D9 | Use the Holmes-VAU segment picker | Only if the input includes footage longer than about an hour | | |

### 16.2 Risks

| Risk | Mitigation |
|---|---|
| v2 not finished for the paper | Thin end-to-end first; cut features, not evaluation |
| LLM same-moment proposals too noisy | The solver rejects infeasible ones; rival explanations; measure proposal precision |
| Too few real cases | Per-case reporting; scenarios for statistics; held-out generator domain |
| Overlay OCR failures | Integrity check; manual time entry as a reviewed fallback |
| Hosted-model changes | Cache plus manifest; local configuration |
| Generator circularity | Paraphrased test evidence; held-out cases by someone else; stated as a limitation |
| Thresholds overfitted | Set on validation only; recorded in the manifest |
| Feasible but wrong proposals pass the checkers | Compatibility evidence for same-moment links; `fit_only` marking; proposal precision measured (§6.5.2, §11.3) |
| A single large model matches v2 on F1 | Expected wins fixed in advance (§11.4); all metrics reported |
| Long incidents with clock drift | Windowed offsets (§6.5.3); stated as a limitation |
| AI assistants agreeing with each other | Human owner and date on every decision (§16.1) |
| Documents drifting apart | Only this proposal and the work plan are maintained; other documents are marked superseded |
| Critical path in one person's lane | Case Brief and labelling moved to B in the work plan |

---

## 17. Changes from earlier documents

The design guide (`ForenSynth_Design_Guide.docx`) predates these corrections:

| # | Change |
|---|---|
| 1 | Clocks are **per recorder**, not per camera; the double exit depends on the recorder decision (D1). |
| 2 | T2 and T4 are **one STN solver** with offsets as variables. There is no general Allen reasoning; disjunctive checks run after solving. |
| 3 | Offsets: 0 if allowed, otherwise a range; status `established` / `suggested`; per-recorder bounds; ATM log as reference. |
| 4 | Timeline hints to ER are "**re-examine this pair**", not must-merge. |
| 5 | Corroboration counts **independent informants** (`source.informant_id`, `source.depends_on`), not files. |
| 6 | **Schema library first**; generation only when nothing fits. |
| 7 | Pass B is a **checklist**, video and audio only; pass A has no schema; labelling is a separate step. |
| 8 | Basis gains **inferred**; attribution is separate from identity. |
| 9 | Cards gain `absent`, coverage, speech act, event time vs report time, duration, count, location. |
| 10 | **Levels** replace raw confidence (one scale, §5). |
| 11 | The Critique doesn't repeat checker verdicts and reviews losing explanations. |
| 12 | Roles never veto merges. Accounts and devices are entities. Groups exist. |
| 13 | The video agent stops merging across clips. |
| 14 | The planner never sees a score. Flip detection. The loop never deletes evidence. |
| 15 | The report is built from the graph, checked sentence by sentence, with neutral labels. |
| 16 | Answer keys allow `undetermined`. One video model per reported result. The cache is the reproducibility guarantee. |
| 17 | A rival explanation that depends on a `suggested` offset can't win; the result is unresolved (§6.5.4). |
| 18 | Answer keys stay in the current format with new fields added, so v1 can be scored for 9 Dec (§11.2). |
| 19 | Ablation switches inside v2, with documented "off" behaviours, not old code paths (§13.4). |
| 20 | The v1 scorer's required answer-key fields are listed; `time` stays one timestamp, ranges go in `time_range`; keys keep `role` (§11.2). |
| 21 | Human review also pauses for "unresolved because it depends on a suggested offset" (§6.8). |
| 22 | Offset status is computed inside each rival explanation (§5.3, §6.5.4). |
| 23 | Offset sign fixed (ahead = negative); reports use "runs X s ahead" (§5.3, §6.5.3). |
| 24 | Recorder tie-break by `recorder_id`; "relative only" status for recorders not linked to the reference (§5.3, §6.5.3). |
| 25 | Level rules: highest card level; machine logs observe; prompted cards never count towards E5 (§5.1). |
| 26 | Case 001 Audio 1 link is possible / `undetermined` (§12.2). G2 uses an explicit domain-term list (§13.2). |
| 27 | Component benchmarks dropped; published numbers cited instead (§11.6). |
| 28 | **Input is abstracted**: a case bundle with a `case.yaml` manifest, minimal required fields and a fallback for every optional one (§4.0). New invariant I15 and guard G10 forbid case-specific values in code. The old real cases (001/009/010) are no longer a reference; new input will come from the mentor. |
| 29 | Task-level work plan for the two developers in `docs/V2_WORK_PLAN.md` (§14). |
| 30 | Non-goal added: no claim of court admissibility; the scene is a demonstrative aid (§1.3, §6.9). |
| 31 | C5 narrowed; strength of each claim stated (§1.4). |
| 32 | Manifest gains `declared_offset`, `case_window`, `manifest_version` (§4.0). |
| 33 | Coverage includes recording gaps; sources record container and overlay timing (§4.1). |
| 34 | Constraints never reference event ids (§4.8). |
| 35 | §5.4: event level and identity level shown separately in every statement. |
| 36 | Two clocks in every video file, cross-checked (§6.1). |
| 37 | Person counts from RT-DETR as a deterministic checker (§6.3, §6.6, §10). |
| 38 | Optional Holmes-VAU segment picker for long footage; skipped segments are "not examined" (§6.3, §10). |
| 39 | ER split step, after the checker-splitter idea (§6.4.3). |
| 40 | Transliterated-name tests (§6.4.7). |
| 41 | Every time range carries a date; midnight handling (§6.5.1). |
| 42 | Same-moment links need compatibility evidence; `fit_only` links lower the level (§6.5.2). |
| 43 | Declared offsets as weak solver constraints; drift not modelled, windowed offsets for long incidents (§6.5.3). |
| 44 | A human answer inside a clash is reported and reopened (§6.8). |
| 45 | Archived caches; offline CI (§8). |
| 46 | Injection tests follow the DFRWS APAC 2026 design; licence table and ethics note (§9). |
| 47 | Open-weight option for every component (§10). |
| 48 | External real-data checks on MEVA and UCA; held-out author named or a different LLM (§11.1). |
| 49 | Three-part report scoring; proposal precision; external-check metrics (§11.3). |
| 50 | Expected wins fixed before testing (§11.4); more scenarios, effect sizes (§11.5). |
| 51 | Related-work table and novelty positioning (§15). |
| 52 | Decisions get a human owner and date; D7-D9 added; new risks (§16). |
| 53 | Participation part `bystander` renamed `present`; a "nobody saw" claim is contradicted only by a person a source states is a witness, otherwise unresolved (§4.4). |
| 54 | Same-moment candidates may pair schema-listed compatible event types (§6.5.2). Overlay clock cross-checked by free OCR when installed; a disagreement makes the overlay unusable for that clip (§6.1). Field agents cannot spend calls reserved for the reasoning stages (§8). |

---

## 18. Traceability: every review point to its section

**Teammate review 1**

| Point | Section |
|---|---|
| 1 Clock fixer explains away contradictions | §6.5.3, §6.5.4, §5.3, §12.2 |
| 2 T2/T3 dependency; one STN solver | §6.5.2-6.5.3 |
| 3 Must-merge from timing breaks the ER rule | §6.4.6, I4 |
| 4 Corroboration counts files | §4.1, §5.1 |
| 5 Schema library | §6.2 |
| 6 Pass B as a checklist | §6.3 |
| 7 Inferred label | §4.4, §6.4.5 |
| 8 Absent field, camera/location | §4.4, I6 |
| 9 Levels instead of numbers | §5 |
| 10 Checkers vs Critique split | §6.6 |
| Evaluation: few cases, one video model, cache | §11.5, §10, §8 |

**Teammate review 2**

| Point | Section |
|---|---|
| 1 Recorder, not camera | §4.1-4.2, §12.2 D1 |
| 2 Zero-if-allowed rule | §6.5.3 |
| 3 Field names already in use | §4 note, §4.1 |
| 4 Toggle only disputed links | §6.5.4 |
| 5 One written scale | §5 |

**Teammate review 3**

| Point | Section |
|---|---|
| 1 Ranking always picks "one exit" | §6.5.4 (suggested-offset rule), §6.5.8 |
| 2 9 Dec keys can't be scored; corroboration | §11.2 Compatibility, §14 |
| 3 Ablation switches inside v2 | §13.4 |

**Teammate review 4**

| Point | Section |
|---|---|
| 1 v1 scorer's required fields | §11.2 (required table), §4.3, §12.2 |
| 2 Pause for suggested-offset unresolved | §6.8 |
| 3 Offset status per explanation | §5.3, §6.5.4 |
| Offset sign | §5.3, §6.5.3 |
| Tie-break; relative-only recorders | §5.3, §6.5.3 |
| Level rules | §5.1 |
| Audio 1 in the key | §12.2 |
| Guard G2 | §13.2 |
| Component benchmarks | §11.6 |
| File references | The files are in `docs/` but weren't committed when reviewed; not a document change |

**Project critique and related-work review** (28 Nov)

| Point | Section |
|---|---|
| No real labelled data | §11.1 (MEVA, UCA) |
| Checkers test consistency, not truth | §6.5.2, §11.3 |
| Single-LLM baseline may match F1 | §11.4 |
| Statistical power | §11.5 |
| Unnamed held-out author | §11.1, §16.1 D4/D7 |
| Constraints on event ids | §4.8 |
| Event vs identity level in statements | §5.4, §6.9 |
| Human answer in a clash | §6.8 |
| Two clocks in a video file; recording gaps | §6.1, §4.1 |
| Clock drift | §6.5.3 |
| Examiner-declared offsets | §4.0, §6.5.3 |
| Midnight rollover | §6.5.1, §4.0 |
| Retired models | §8 |
| Critical path in one lane | Work plan |
| CI design | §8, work plan |
| Document drift | §16.2; other documents marked superseded |
| AI reviewing AI | §16.1 |
| Manifest versioning | §4.0 |
| Licences and ethics | §9 |
| Borrowed: scoring split, injection test design, SWGDE/NIST timing, RT-DETR, Holmes-VAU, split step, transliteration tests, demonstrative-aid framing | §11.3, §9, §6.1, §6.3, §6.4, §1.3 |

**Gap review** (40 items)

| Items | Topic | Section |
|---|---|---|
| 1-7 | Intake: device ids, overlay integrity, time formats, duplicates, injection, name/number forms, late evidence | §6.1, §9 |
| 8-11 | Brief: pass A without schema, FIR absence, window not a filter, out of scope | §6.2-6.3 |
| 12-17 | Cards: video registry, event vs report time, speech acts, counts, durations, placeholders | §6.3, §4.4 |
| 18-21 | ER: role veto, weak chains, distinctiveness, accounts | §6.4 |
| 22-26 | Timeline: combinations, multiple valid timelines, no reference clock, places, claim nodes | §6.5, §4.6, §4.9 |
| 27-30 | Loop: no deletion, score gaming, flips, budget | §6.7, §7 |
| 31-34 | Outputs: report wording, labels, scene certainty, human bias | §6.8-6.9 |
| 35-37 | Evaluation: undetermined, new metrics, leakage | §11, I12 |
| 38-40 | Engineering: hash seed, contract versions, privacy | §8, §4, §9 |

---

*This is the author's understanding as of 26 Nov 2026. Items marked "decide" in §16.1, model
names, and the novelty claims must be confirmed before implementation or publication.*
