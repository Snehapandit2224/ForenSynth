# Real case run: ATM attack CCTV clip (YouTube news copy)

The video agent run on one real, publicly broadcast CCTV clip, after the agent was switched to PaddleOCR for
reading burned-in clocks. It is a test of the video agent alone: no FIR, no other evidence, no later agents.

## The clip (not included)

- Title: *Bangalore: Woman attacked and looted inside ATM, crime caught on CCTV*, an ABP News broadcast on YouTube
- 75.6 s, 640x480, 29.97 fps, 7.2 MB; sha256 `cdecc7d0311277bab9a694d9e9624e823f680010ea018d8bece88e6c0ee0c7d1`
  (also in `case_manifest.json`)
- Opens on 3 s of the news studio, then CCTV from inside an ATM booth with a burned-in clock in the top-left corner
  (`11-19-2013 Tue 07:10:12`) and a camera label

The clip and the reference stills of the two people the agent saves (`people/E1_A.jpg`, `people/E1_B.jpg`) are
left out of the repository: the footage is a news channel's broadcast, and it shows a real, identifiable victim. For
the same reason `reference_still` is `null` in the observations. To run it again, download the clip yourself, check
its sha256 against the one above, and put it at `video/atm_cctv.mp4` next to `case_manifest.json`.

## How it was run

```
cd agents\field_agents\video_agent
python run_clip.py <folder>\case_manifest.json E1 --fps 2
```

- Model: `gemini-3.8-flash` at 2 frames/s. At the default 4 frames/s Gemini timed out (`504 DEADLINE_EXCEEDED`)
  on every try.
- Clock: OCR with PaddleOCR (PP-OCRv6), Tesseract as the fallback. The manifest gives no `start_time`, so every
  time comes from the clock.

## Result

PaddleOCR found the clock in the top-left corner and read it at four moments; three agreed (one was 2 s off and was
outvoted). The clock is **verified**: the clip's first frame is **2013-11-19 07:09:50**. Gemini, told the clock was
verified, answered in one request with no tool calls.

| Clip time | Clock time | Type | Observation |
|---|---|---|---|
| 3–7 s | 07:09:53 | ENTER | Person A enters the booth carrying a bag and goes to the ATM |
| 7–16 s | 07:09:57 | USE | A searches through her bag at the ATM |
| 16–23 s | 07:10:06 | ENTER | Person B enters, pulls down the rolling shutter, confronts A |
| 26–32 s | 07:10:16 | ATTACK | B grabs A and pushes her against the wall |
| 33–46 s | 07:10:23 | USE | B opens his backpack in front of A |
| 46–54 s | 07:10:36 | ATTACK | B takes out a long knife or cleaver and brandishes it at A |
| 55–62 s | 07:10:45 | MOVE | B bends down near the floor beside A |
| 63–75 s | 07:10:53 | ATTACK | B stands holding the blade and gestures at A |

Limits of this run:

- **Footage quality.** Measured image quality is 0.17 of 1 (low resolution, blur, re-encoded by the broadcaster),
  so confidence per observation is only 0.63–0.70.
- **What the clip covers.** It ends at 75 s, while A is still searching her bag: no money or card is seen being taken.
- **Edits.** It is an edited news copy, not the DVR export. The clock was consistent across the moments read, but
  edits elsewhere in the clip cannot be ruled out.
- **Place.** `capture_location` says only "ATM booth, Bengaluru": the exact address is not stated in the clip.

Before the PaddleOCR change, the same clip gave no time at all (`timestamp_unreadable`). Tesseract read the clock
correctly in 1 of 24 frames; PaddleOCR in 7 of 24 and the date in all 24.

## Files

| File | What |
|---|---|
| `case_manifest.json` | The clip's manifest entry (what was known about it before the run) |
| `CASE_ATM_BLR_video_obs_only.json` | The observations: what happens, who (with clothing and appearance), when, where |
| `CASE_ATM_BLR_video_log.json` | Per clip: image quality, the OCR clock readings, the model's full answer, review flags |
| `CASE_ATM_BLR_video_trail.json` | Every request to the model and its answer |
