# ForenSynth evaluation

Compares a finished pipeline run with independently annotated ground truth, at the level of high-level forensic
events. It is **independent of the pipeline**: it imports nothing from `agents/` or `pipeline/` (a test checks this),
only reads the run's SQLite database, and the ground truth is never given to the agents. The default is
**deterministic, local, with zero API calls**: MiniLM runs from local files, and borderline items go to a human
review queue. An optional local Ollama judge exists; it is off by default.

Thresholds and rules are in `config.json` (version `eval-1.0`). They were fixed before any case was scored and are
not tuned on evaluated cases. Every report records the config hash, and cases scored with different configs are
flagged as not comparable.

## Commands

```
:: evaluate a finished run (from the project folder)
.venv\Scripts\python.exe -m evaluation.run_eval evaluate --key cases_design\CASE_ATM_107\answer_keys\CASE_ATM_107_answer_key_with_scoring.json ^
    --db forensynth.db --manifest cases_design\CASE_ATM_107\CASE_ATM_107\case_manifest.json ^
    [--overlay <case>_gt_annotations.json] [--reviews <case>_reviews.json] [--out output\evaluation]

:: an empty annotation overlay for a human annotator
.venv\Scripts\python.exe -m evaluation.run_eval template --key <answer key> --out <case>_gt_annotations.json

:: across cases (per case, macro, micro; text-only vs multimodal) / runs side by side / annotator agreement
.venv\Scripts\python.exe -m evaluation.run_eval aggregate output\evaluation\*_eval.json
.venv\Scripts\python.exe -m evaluation.run_eval compare runA_eval.json runB_eval.json
.venv\Scripts\python.exe -m evaluation.run_eval agreement reviews_annotator1.json reviews_annotator2.json

:: tests (hand-made examples with known scores; network blocked in the end-to-end test)
.venv\Scripts\python.exe -m pytest evaluation\tests -q
```

The dashboard does the same after a run when an answer key is added under Case Evidence. The key is uploaded only
once the run has finished. Without a key, evaluation is skipped.

Outputs (in `--out`): `<case>_eval.json` (everything), `<case>_eval.md` (summary), `<case>_eval.png` (figures),
`<case>_event_matches.csv`, `<case>_temporal_errors.csv`, `<case>_rounds.csv`, and `<case>_review_queue.json` when
something needs a human decision.

## Ground truth (schema `gt-1`, `schema.py`)

Existing answer keys are never edited. `convert_key.py` reads both existing formats, the designed cases' and the text
scenarios'. What the keys lack comes from an **overlay** file written by a human; `template` makes an empty one.

| Field | Meaning |
|---|---|
| `occurred` | yes / no / unknown: what actually happened |
| `basis` | observed / inferred / reported / alleged: how the evidence supports it |
| `reconstructable` | full / partial / none: can the supplied evidence establish it |
| `confirmed` | a confirmed case fact |
| `time` | point and/or earliest–latest: uncertainty about **when** |
| `duration` | start–end: how long the event **lasted** (separate from uncertainty) |
| `participants`, `objects`, `location`, `evidence` (+ locators) | who, what, where, and which evidence items show it |
| `temporal` | before / after / simultaneous / overlaps / during / contains, or **unknowable** |
| `causal`, `claims` (accepted labels), people's `roles` and `mentions`, `uncertainty` (expected "cannot be determined") | |

These are separate fields, not one status, so an event can, for example, have occurred, be known only from an
allegation, and be partly reconstructable.

### Annotations required per case

The key alone works, with a warning. For the full set of metrics, a human fills in the overlay:
- For each event: `occurred`, `basis`, `reconstructable`, `confirmed`; time uncertainty (earliest/latest) where the
  time is not exact; `duration` for events that last; optionally objects, place and evidence locators.
- Pairs the evidence cannot order (`relation: unknowable`).
- Any extra facts that should be answered "cannot be determined".
- After the first evaluation: the decisions in `<case>_review_queue.json` (borderline event matches, citation
  support, borderline rubric checks, uncertainty items). Saved as `<case>_reviews.json`.

Keep overlays, reviews and queues **next to the answer key** (`answer_keys/`, which git ignores). They contain answers.

## Alignment

**Entities.** A ground-truth mention is one person in one evidence item. Inside each evidence item, the system's ER
mentions are assigned one-to-one to ground-truth mentions (Hungarian, name and description similarity). Pipeline
entity ids never need to match ground-truth ids. A mention the system missed stays in the evaluation and lowers recall.

**Events.** Each pair is scored by a weighted mean of four features. A feature the ground truth lacks is left out
and the weights are renormalised:

| Feature | Weight |
|---|---|
| semantic (MiniLM) | 0.45 |
| participants (through the entity alignment) | 0.20 |
| shared evidence items | 0.25 |
| object and place words | 0.10 |

- **Negation:** a mismatch vetoes the pair.
- **Time:** only a tie-break (at most 0.02), so a repeated action matches its own occurrence. A wrong timestamp
  never blocks a match.
- **Order:** never used.

Match classes:

| Class | Criteria |
|---|---|
| **Full** | score ≥ 0.60, semantic ≥ 0.45, participants ≥ 0.5 and at least one shared evidence item (when the ground truth has them) |
| **Partial** | score ≥ 0.45 and semantic ≥ 0.35, but not full |
| **Incorrect / unmatched** | below partial |

Steps:
1. One-to-one assignment (SciPy).
2. Each left-over prediction is classified as one of:
   - **duplicate** of the prediction already matched to that event;
   - **over-segment**: another part of a matched event (one-to-many);
   - a further match;
   - **unsupported**: no evidence, or a FIR allegation presented as observed;
   - **incorrect**.
3. A matched prediction that also covers a still-unmatched event **under-segments** it (many-to-one).

Pairs within 0.05 of a threshold go to the review queue. A stored decision is bound to the prediction's content
fingerprint, the ground-truth version and the config hash. If any of them changed, it is not applied and is
reported as stale.

## Metric definitions

An unmeasurable metric is **N/A, never 0**. `c` = partial credit, 0.5.

### Events
**Denominators:**
- `G_eval` = events that occurred and are reconstructable.
- `D` = predictions − over-segments − correctly labelled allegations.
- Duplicates stay in `D`.

**Formulas:**
- Strict: P = full / D, R = full / |G_eval|.
- Relaxed: P = (full + c·partial) / D, R = (full + c·(partial + under-segmented)) / |G_eval|.
- F1 = 2PR/(P+R).
- Unsupported rate = unsupported / predictions; duplicate rate = duplicates / predictions.
- Over-segmentation = over-segments / predictions; under-segmentation = under-segmented / |G_eval|.
- Recall is also reported over all case facts, and by basis and reconstructability.

Over-segments neither raise nor lower P or R, so splitting events cannot improve a score.

### Time
- **Ground-truth relations** come from three sources:
  - times: instants with an uncertainty interval, or durations (interval relations);
  - explicit annotations;
  - transitive closure (NetworkX, through simultaneous groups).
- **Establishable pairs** have a definite relation and are not unknowable.
- **Undetermined pairs** (not annotated, and the times don't settle them) are left out and counted.
- **System relations** come only from the timeline's asserted BEFORE / SIMULTANEOUS edges and their closure, never
  from display order.

| Metric | Formula |
|---|---|
| Ordering accuracy | correct / establishable pairs with both events matched (a missing relation counts as incorrect) |
| End-to-end recall | correct / all establishable pairs |
| Relation P / R / F1 | asserted = definite system relations between matched events, **including on unknowable pairs** (an unsupported definite order is a false positive); P = correct/asserted, R = correct/establishable matched pairs; also per type: before, after, simultaneous, overlaps |
| MAE | mean distance from the predicted time to the true interval (0 inside it) |
| Accuracy within 5 s / 30 s / 1 min / 5 min | only over events whose ground-truth precision is that fine; otherwise N/A |
| Temporal IoU | intersection / union, only where both sides have a duration |

### Entities
Units are ground-truth mentions; a missed mention is a singleton.
- **Pairwise:** P = pairs same-gold-and-same-system / pairs same-system; R = … / pairs same-gold.
- **B-cubed:** per-mention means of |S∩G|/|S| (precision) and |S∩G|/|G| (recall).
- **Incorrect merges** = Σ(gold people per system entity − 1).
- **Incorrect splits** = Σ(system entities per gold person − 1).
- **Mention coverage** = mentions found / ground-truth mentions.
- **Event–entity association:** P/R/F1 over (event, person) pairs; the role-aware variant also requires the role.
  Accuracy = matched events with exactly the right people.

### Evidence and reasoning
- **Citations**, checked per modality against the case's files:
  - **exists:** stored, in the manifest, has a locator;
  - **correct:**
    - text/FIR: the quote is in the document and the attributed person is named there;
    - log: the record exists, with its time as written and its actor;
    - audio: the segment is inside the recording, has a speaker label, and its time agrees with the recording's
      start plus offset (±2 s);
    - video: the interval is inside the clip and the citation names that clip;
  - **supports the conclusion:** human review or the judge only, never assumed.
- **Citation P/R** vs the ground truth's evidence items.
- **Grounding:**
  - deterministic: every citation exists and is correct;
  - semantic: reviewed.
- **Unsupported conclusion rate** = events, definite verdicts and definite roles with no valid citation /
  conclusions.
- **Claims:** macro-F1 (scikit-learn) over the classes present, with per-class support. A claim group with no verdict
  at all is N/A. Accepted alternative labels count as correct.
- **Contradiction detection:** P/R/F1, where the positive class is contradicted.
- **Allegations:** listed when presented as observed, or accepted without support.
- **Causal links:** direction-strict and kind-strict P/R/F1 over links mapped through the alignment. Plain
  precedence is not causal. Possible (weak) links are reported apart.
- **Roles:** macro-F1.
- **Uncertainty handling:** accuracy = correct abstentions / facts addressed; coverage = addressed / facts.
  Over-abstention = definite claims left unresolved.

### Critique and Showrunner
Every stored round is evaluated, plus the round that was kept. Errors and correct conclusions are keyed by
ground-truth ids, so every round is compared through the same mapping.

| Metric | Formula |
|---|---|
| Detection P | findings pointing at a real error / mappable findings |
| Detection R | errors flagged / errors |
| Correction rate (all) | errors fixed in the next round / this round's errors |
| Correction rate (flagged) | flagged errors fixed / flagged errors |
| New errors | errors in the next round not in this one |
| Preservation | correct conclusions still correct / correct conclusions |

Also reported: the change per round in event F1, ordering, grounding, ER and claims; reruns; the Critique score per
round; and whether the kept round is the best by ground truth.

### Cost
Per agent and in total:
- calls, cache hits and misses, failed answers, models used, fallbacks and escalations: from the reasoning trails;
- time: from `pipeline_runs`;
- tokens (input, reasoning, output, cached) and quota by group: from the quota ledger, within the run's time window;
- rounds and execution profile.

`compare` puts batched and unbatched runs side by side.

## What is automatic and what is reviewed

| Automatic, deterministic | Human (or optional judge) |
|---|---|
| alignment above and below thresholds, every count and formula, time, ER, citation existence and correctness, claims, causal links, roles, per-round changes, cost | borderline event matches, whether a citation semantically supports its conclusion, borderline rubric checks, uncertainty items not matched, the overlay annotations |

## Ablations

| Configuration | Extra API cost |
|---|---|
| no Critique (round 1) vs full (kept round) | none: same run |
| one Critique round | none: same run |
| always the last round instead of the Showrunner's choice | none: same run |
| batched (`FORENSYNTH_PROFILE=optimized`) vs baseline | one more full run |
| full Critique every round vs targeted | mostly the Critique's tokens again |

## Limits

- **Few cases.** Five cases (one multimodal, four text-only) make a **preliminary case study**, not evidence of
  general performance. `aggregate` reports text-only and multimodal cases separately.
- **Scenario keys have less to align on.** They give no times, participants or evidence references, so alignment
  there rests on meaning alone, and more items go to review.
- **Audio and video correctness is checked against the agents' own segments and intervals.** Whether the words or
  the scene are right needs human review.
- **Inter-annotator agreement** (`agreement`, Cohen's kappa) needs a second, independent annotator.
