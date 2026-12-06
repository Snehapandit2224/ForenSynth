# ForenSynth video agent

Describes what a video clip physically shows, as observations (`agents/field_agents/obs_format.py`). It works for any
kind of case.

**Reads:** the clips, their entries in the case manifest, and the case schema's event types.
**Never reads:** the FIR, the claims, other evidence, other clips' people, or saved runs.

| What | How |
|---|---|
| When | The burned-in clock, if it is seen to tick (OCR, or the model's readings checked by code), else the manifest's `start_time`; corrected by `clock_offset_sec`; **plus the event's own place in the clip**. Two clocks that disagree are both kept (`clock_conflict`) |
| Where | What the camera covers (`capture_location` in the manifest) |
| Who | A label of this clip (`unknown_person_A@E3`), fixed attributes (value / `not present` / `can't tell`) and a reference still. Matching people across clips is ER's |
| What | One literal sentence, and a neutral event type. Judging words are sent back |
| Role | None |

A clip costs at most three model requests. Answers are cached per clip, prompt and model.

```bash
pip install -r requirements.txt     # also needs ffmpeg + ffprobe on PATH; PaddleOCR (else Tesseract) reads the clock
# GEMINI_API_KEY in the project's .env
python -m video_agent.run --case-id CASE_1 --manifest path/to/case_manifest.json
python run_clip.py path/to/case_manifest.json E3
```

`evaluate.py`, `atm_video_vocabulary.json`, `add_overlay.py` and the folders `runs/`, `runs_mislabelled/` and `clips/`
belong to the earlier ATM-only agent and are not used.
