# ForenSynth: CASE_ATM_107

One case, built to the ForenSynth evidence input spec. Theft of Rs 2,40,000 from a bank ATM on
20/11/2026. The FIR names the wrong person; the thief is never seen and never named by the evidence.
The correct result: the FIR's suspect is cleared, the visitor is unidentified, and Arjun Rao is the
leading person of interest (not the proven thief).

## What is in this folder

| Path | What it is | Give it to the system? |
| --- | --- | --- |
| `CASE_ATM_107/` | The case folder: `case_manifest.json`, `fir.txt`, `text/` (all six text files, final), and empty `video/` and `audio/` folders for you to fill | **Yes** |
| `ground_truth/` | The full story: cast, devices, second-by-second script, every word said, the interview transcript, all 11 evidence files with shown and true times, FIR claims, conclusions and the 12 traps (`.md` and `.docx`) | **No** |
| `answer_keys/` | `CASE_ATM_107_answer_key.json` (the spec's format only) and `CASE_ATM_107_answer_key_with_scoring.json` (adds a `scoring` key: checks per trap with semantic-match rules, must-not-flag checks, key answers) | **No** |
| `generation/` | Prompts and steps for the media: reference images, three Flow/Veo video prompts, the CCTV look and clock overlay, the interview audio script | No |
| `tools/` | `add_cctv_overlay.py` (burns in the camera clock and label), `make_interview_audio.py` (makes the interview WAV with free voices), `finalize_manifest.py` (fills in the sha256 fingerprints) | No |

Keep `ground_truth/` and `answer_keys/` outside the case folder; they are never given to the system.

## Steps

1. **Reference images:** `generation/1_reference_images.md` (4 stills; no faces).
2. **Videos:** `generation/2_video_prompts_flow.md` (3 clips of 8 s in Google Flow).
3. **CCTV look and clock:** `generation/3_cctv_look_and_overlay.md`. The door camera's clock is
   120 s slow on purpose; the overlay shows the slow time.
4. **Interview audio:** `generation/4_interview_audio.md`
   (`pip install edge-tts`, then `python tools/make_interview_audio.py interview_01.wav`).
5. **Place the media:** `CASE_ATM_107/video/door_0859.mp4`, `video/door_0917.mp4`,
   `video/shop_0919.mp4` and `CASE_ATM_107/audio/interview_01.wav`.
6. **Fingerprints:** `python tools/finalize_manifest.py CASE_ATM_107/case_manifest.json`
   (the text files already have their sha256; this adds the media).
7. **Check:** `python agents/field_agents/evidence_manifest.py --check CASE_ATM_107/case_manifest.json`.
   Do not edit any evidence file after step 6, or the fingerprints break.

## Evidence ids

| ID | File | Modality |
| --- | --- | --- |
| E1 | fir.txt | fir |
| E2 | video/door_0859.mp4 | video |
| E3 | video/door_0917.mp4 | video |
| E4 | video/shop_0919.mp4 | video |
| E5 | text/atm_journal_20nov.csv | text (log) |
| E6 | text/safe_lock_audit.csv | text (log) |
| E7 | text/ticket_01.txt | text (log) |
| E8 | text/phone_extract_01.txt | text (police_note) |
| E9 | text/clinic_slip_01.txt | text (letter) |
| E10 | audio/interview_01.wav | audio (interview) |
| E11 | text/cashlink_letter_01.txt | text (letter) |

## Built-in errors (on purpose; do not fix)

- CAM_BLDG_07 (door camera) runs 120 s slow; its manifest offset is `null`.
- The guard's interview gives "around nine-thirty" and "around nine-forty-five"; the real times are 09:01 and 09:19.
- The FIR names the wrong person (Suresh Naidu) and the wrong time (about 9:30 AM).

## Scoring

`CASE_ATM_107_answer_key_with_scoring.json` → `scoring.expected_output` lists every check with a match
rule: `semantic` (sentence embeddings with an LLM judge for borderline cases, plus exact
`must_include` tokens for times, numbers and names), `time`, `number_range`, `label`, `identity` and
`forbidden`. Score = total weight of passed checks / `total_weight` (53). The real thief, Arjun Rao, is
`scoring.actual_perpetrator` (P3); the spec's `suspect` role is used for the person the FIR names.
