# CASE_CORP_301 — the Kestrel leak (corporate espionage)

A test case built so that **no single modality, no single agent and no single pass gets it right**, and the full system
does. It is fiction: the company, people, domains and numbers are made up.

```
cases_design/CASE_CORP_301/
  evidence/                     <- give ONLY this folder to the system
    case_manifest.json          collection facts for all 15 files
    fir_complaint.txt           the FIR (written)
    text/                       badge log, DLP log, Telegram export, audit email, HR note, a statement (written)
    audio/                      3 recordings  (to be made: production/production_guide.md)
    video/                      5 CCTV clips  (to be made: production/production_guide.md)
  production/production_guide.md   audio scripts and video shot lists, with exact times
  CASE_CORP_301_answer_key.json    the truth, for scoring (never given to the system)
```

## The story (the truth)

On 18/11/2026, Karan Rao, a contract lab technician, came back to the Veltrix office at night after a call with an
outside buyer, Vikram. He used the badge and the password of a senior engineer, Arjun Mehta, who was away at a wedding
in Mysuru, opened the server room, uploaded the robotic-gripper design to an outside site, told Vikram "done", and left
on a scooter. The next morning the security head saw Arjun's badge and account in the logs and filed an FIR **against
Arjun**.

## Why it needs everything

| Looking at only... | What it concludes | Why that is wrong or not enough |
|---|---|---|
| **Text** (badge log, DLP log, the FIR, the audit email) | Arjun did it: his badge opened the room, his account uploaded the file | The badge and the account were **used by someone else**; the HR note even says Arjun was on leave — text alone leaves a contradiction it cannot resolve |
| **Video** | A man in a grey hoodie and cap went into the server room and came out with a fuller bag | No name, no badge, nothing about what was taken; and a second man in the same grey hoodie appears earlier |
| **Audio** | Two men planned to copy "the Kestrel folder" using "Mehta's card" | A plan is not proof that it happened, or when |
| **No ER** (each file's people kept apart) | Seven unconnected "people": the hoodie man, BADGE_7731, "Karan", "V", "Vikram", BADGE_4412's owner ... | The case only exists once they are joined — and once the look-alike is kept apart |
| **ER that trusts names and owners** | BADGE_4412 and `amehta` are Arjun, so Arjun is the man on camera | Puts Arjun in the server room and at a wedding 150 km away at the same time |
| **One pass, no review** | Whatever the first pass joined stays joined | The Critique's "one person in two places at once" check is what catches that join, and ER is rerun with the objection |

What only the combination shows: the man on camera (video) entered with **BADGE_7731** (text, same second), which is
**Karan's** (HR note); "Karan" in the call (audio) said he would use **Mehta's card** — and BADGE_4412 opened the room
while the camera shows Karan at the door (video + text, after correcting the camera's 95 s clock). Arjun was in Mysuru
(audio + HR note). "V" in the chat (text) says what "Vikram" said in the call (audio).

## What the run should produce (from the answer key)

- **ER:** Karan = hoodie man (E3, E4, E5, E6) = BADGE_7731 = "Karan" (call, chat, HR note). Vikram = "V". Arjun kept apart
  from the man on camera; BADGE_4412 and `amehta` **used by** Karan that night, owned by Arjun. Dev **not** joined with
  Karan.
- **Timeline:** entry 21:58:05 → server room 22:36:02 (badge and corrected camera agree) → upload 22:41:03 → "done"
  22:47 → out of the room 22:51:40 → lobby 22:54:30 → parking after that (its clock is uncertain). Causes: call → access
  → upload → "done".
- **Claims:** "Arjun entered the server room" **contradicted**; "files uploaded from amehta" **supported**; "a contract
  technician was in the building" **supported**; "sold to a competitor" **not tested** (money is mentioned, no competitor).
- **Roles:** Karan and Vikram suspect; Arjun other (his badge and account were misused); Suresh witness; Priya
  complainant; Veltrix victim; Dev other.
- **Review:** if the first pass joins Arjun with the man on camera, the Critique should flag one person in two places,
  the Showrunner should rerun ER with that objection, and the report's System Decisions should show the split.

## Proving the need: run it several ways

One full run shows the system works; **ablations show each part is needed.** Run the case as follows and score each run
against the answer key (people joined correctly, events, order, claims, roles):

| Run | How | Expected |
|---|---|---|
| Full system | the whole `evidence/` folder | close to the answer key |
| Text only | remove the audio and video entries from a copy of the manifest | blames Arjun or leaves him unresolved; Karan barely appears |
| No video | remove the video entries | cannot place Karan at the door; who used BADGE_4412 rests on the call alone |
| No audio | remove the audio entries | no plan, no Vikram, no alibi beyond the HR note |
| No review loop | run with one round (Showrunner `MAX_ROUNDS = 1`) | first-pass mistakes, if any, stay in the result |
| No LLM for ER | `--no-llm` for ER (rules only) | almost nobody joined: the case falls apart |

Report the table of scores. That comparison — not one good run — is what shows the project is needed.

**Be honest about what this case can and cannot show.** No case makes a system *irrefutable*. The review loop only shows
its value when the first pass makes a mistake; this case is built so that the obvious first reading (the FIR's and the
logs') is wrong, which makes such a mistake likely, but an LLM may also get it right first time — then the run shows the
loop confirming the result instead. Run it more than once, and report what happened each time.

## Making and running it

1. Make the audio and video: `production/production_guide.md`.
2. `python agents/field_agents/evidence_manifest.py --fingerprint cases_design/CASE_CORP_301/evidence/case_manifest.json`
3. `python agents/field_agents/evidence_manifest.py --check cases_design/CASE_CORP_301/evidence/case_manifest.json`
4. `python pipeline/run_case.py --manifest cases_design/CASE_CORP_301/evidence/case_manifest.json --enable-video`
5. Open `output/reports/CASE_CORP_301_report.html` (and the PDF), and compare with the answer key.
