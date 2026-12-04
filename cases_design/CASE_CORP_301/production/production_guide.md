# CASE_CORP_301 — production guide (audio and video)

The text evidence and the FIR are written (`../evidence/`). This guide is for making the **3 audio files and 5 video clips**.
Their times must match the manifest exactly: the reasoning depends on them.

**Keep this file and the answer key out of `evidence/`.** Nothing in the evidence may name roles or say what happened.

When everything is made:

```bash
python agents/field_agents/evidence_manifest.py --fingerprint cases_design/CASE_CORP_301/evidence/case_manifest.json
python agents/field_agents/evidence_manifest.py --check       cases_design/CASE_CORP_301/evidence/case_manifest.json
```

---

## Cast

| Person | Look (keep identical in every clip they are in) | Voice |
|---|---|---|
| **Karan** | Medium height and build, clean-shaven. **Grey hoodie, blue cap worn low, black laptop bag on the right shoulder**, dark jeans | Male, younger, a little nervous |
| **Dev** | Slim. **Grey hoodie (same colour as Karan's), no cap, a backpack**, white wired earphones | (no lines) |
| **Guard (Suresh)** | Security uniform, walks a round | Male, older, polite ("madam") |
| **Vikram** | Never seen | Male, calm, older |
| **Arjun** | Never seen | Male, warm |
| **Priya** | Never seen | Female, businesslike |

Karan and Dev **must look alike at a glance** (same grey hoodie) but differ in cap, bag and build. That is a trap for ER.
Faces need not be recognisable; nobody's face should be clearly visible.

---

## Audio (`evidence/audio/`)

Record as WAV, 16 kHz or more, mono is fine. Real voices or text-to-speech with **clearly different voices per speaker**.
One speaker at a time, no overlap. Times in brackets are offsets into the recording.

### E7 `call_2115.wav` — phone call, starts 18/11/2026 21:15:00, about 2 min

Phone-call quality (slightly band-limited) for both sides.

```
[00:00] VIKRAM: Karan, are we on for tonight?
[00:04] KARAN:  Yes. After ten, once the floor is empty. The guard does his round around half past.
[00:12] VIKRAM: The gripper files. The whole Kestrel folder, not just the drawings.
[00:18] KARAN:  It's one zip, around eighty MB. I'll put it on the file drop link you sent.
[00:26] VIKRAM: Don't use your own badge for the server room. They log everything.
[00:31] KARAN:  I know. Mehta is on leave this week. He leaves his card in his desk drawer,
                and his password is on a sticky note under the keyboard.
[00:42] VIKRAM: Good. Message me on Telegram when it's done. Two lakh, like we said, tomorrow.
[00:50] KARAN:  Okay. I'll come in through the lobby around ten.
[00:55] VIKRAM: And wear something plain. A hoodie.
[00:59] KARAN:  Fine. Bye.
```

### E8 `voice_note_2240.wav` — voice note, starts 18/11/2026 22:40:10, about 20 s

**Loud wedding music and a crowd in the background** throughout (keep the voice understandable).

```
[00:00] ARJUN: Hi Sanjay sir, Arjun here. I'm at my cousin's wedding in Mysuru, it's very loud here, sorry.
               I won't be able to send the test report tonight; I'll send it first thing on Friday when I'm back.
               Thanks, sir.
```

### E9 `interview_guard.wav` — interview, starts 19/11/2026 10:00:00, about 2–3 min

A quiet office.

```
[00:00] PRIYA:  This is Priya Nair. It is the nineteenth, ten in the morning. Suresh, tell me about last night.
[00:07] SURESH: Madam, I was on the night shift, from eight. I do my rounds every hour.
[00:13] PRIYA:  Did you see anyone on the third floor?
[00:16] SURESH: Yes madam. Around ten fifteen, maybe ten thirty, I saw one man near the server room.
                Grey hoodie, a blue cap, a black bag on his shoulder. He showed a card at the door and went in.
[00:30] PRIYA:  Did you see his face?
[00:32] SURESH: No madam, the cap was low. Medium height. He did not have a beard, I think.
[00:39] PRIYA:  Was it Arjun?
[00:41] SURESH: Arjun sir is very tall, madam, with a beard. This man was not that tall.
                And Arjun sir's car was not in the parking.
[00:50] PRIYA:  Anything else?
[00:52] SURESH: Raju from the canteen told me some fellow left on a scooter after eleven. I did not see that myself.
[00:59] PRIYA:  Okay. Thank you, Suresh.
```

---

## Video (`evidence/video/`)

MP4, 720p or more, 10–30 fps, a fixed camera high in a corner (CCTV angle), no sound needed.
**Every clip needs a burned-in clock** in the top-left corner showing `CAMERA_LABEL  YYYY-MM-DD HH:MM:SS`, ticking with
the video. The clock shows **what the camera's own clock says** — for CAM_RD_14 that is 95 s *behind* real time, for
CAM_PARK_02 about 100 s behind; that is deliberate.

Add the clock with ffmpeg (EPOCH = the start below; `localtime` uses the computer's time zone, so run it on a computer set
to India time, or use `gmtime` with the epoch shifted by 19800):

```bash
ffmpeg -i raw.mp4 -vf "drawtext=fontfile=C\\:/Windows/Fonts/arial.ttf:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.55:x=16:y=16:text='CAM_LOBBY_01  %{pts\:localtime\:EPOCH\:%Y-%m-%d %H\\\:%M\\\:%S}'" -an out.mp4
```

| File | Camera label | Clock starts at (shown) | EPOCH | Length |
|---|---|---|---|---|
| `lobby_2003.mp4` | CAM_LOBBY_01 | 2026-11-18 20:03:30 | 1795012410 | 2:00 |
| `lobby_2157.mp4` | CAM_LOBBY_01 | 2026-11-18 21:57:00 | 1795019220 | 2:00 |
| `rd_corridor_2231.mp4` | CAM_RD_14 | 2026-11-18 22:31:25 | 1795021285 | 5:00 |
| `rd_corridor_2249.mp4` | CAM_RD_14 | 2026-11-18 22:49:25 | 1795022365 | 2:00 |
| `parking_2254.mp4` | CAM_PARK_02 | 2026-11-18 22:54:20 | 1795022660 | 2:00 |

### Shot list (offsets into each clip)

**E2 `lobby_2003.mp4`** — lobby, from inside, turnstiles and main door
- 0:00–0:35 empty lobby.
- 0:35 **Dev** walks from the lifts to the turnstile; **0:42 taps a badge** (green light); walks out of the main door by 0:50.
- Nothing else.

**E3 `lobby_2157.mp4`** — same camera
- 0:00–0:50 empty lobby.
- 0:55 **Karan** comes in through the main door; **1:05 taps a badge** at the turnstile; walks to the lifts, gone by 1:15.

**E4 `rd_corridor_2231.mp4`** — 3rd floor corridor, from the lift end, the server room door at the far end
- 0:00–2:35 empty corridor.
- 2:40 **Karan** walks in from the lift end towards the server room door.
- **3:02 holds a card to the reader** (green light), **3:05 goes in**; the door closes.
- 4:05 the **guard** walks across the far end of the corridor, glances at the door, walks on (does not stop).
- to 5:00 empty.

**E5 `rd_corridor_2249.mp4`** — same camera
- 0:00–0:38 empty.
- **0:40 the server room door opens from inside**; **Karan** comes out, the black bag now visibly fuller, walks to the lifts,
  gone by 0:55.

**E6 `parking_2254.mp4`** — two-wheeler parking and the exit gate
- 0:00–0:45 parked scooters, nobody.
- **0:50 Karan** (hoodie, cap, bag) rides a scooter out through the gate. The number plate must **not** be readable.

---

## Why each detail is there (do not change these)

| Detail | What it tests |
|---|---|
| Same grey hoodie on Dev and Karan, different cap, bag and build | ER must keep two look-alikes apart |
| Karan never says his badge number; the log never says his name | ER must link `BADGE_7731` to the man on camera and to "Karan" in the call |
| Badge 4412 and account `amehta` are Arjun's, but the man on camera is Karan | ER: an account or badge **used by** someone other than its owner |
| Arjun's voice note at 22:40 from Mysuru, and the HR leave record | The FIR's accusation is contradicted; merging Arjun with the man on camera puts one person in two places at once |
| CAM_RD_14 runs 95 s slow (known); CAM_PARK_02 slow by an unknown amount | Timeline must correct one clock and treat the other as uncertain |
| "V" in the chat, "Vikram" in the call | ER across modalities, from what they say, not a shared name |
| The guard's "around ten fifteen, maybe ten thirty" and the canteen hearsay "after eleven" | Approximate times; hearsay that is wrong |
| Two clips of one camera | One camera is one source: no double counting |
