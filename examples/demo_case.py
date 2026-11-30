"""Builds a made-up demonstration case bundle with scripted model replies and an answer key.

It exercises every mechanism (mechanics, not accuracy; nothing is tuned on it): a first report,
an email saying "just now", a witness statement and a phone call from the same person, two CCTV
clips on separate recorders whose exit times differ by 30 s, and a network-synced machine log.
All names, numbers and addresses are invented.
"""
from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import yaml

from forensynth.media import sha256_file

FIRST_REPORT = """FIRST REPORT (demonstration)
Date and time of report: 15/01/2024 11:40
The bank's machine logged a reader fault between about 10:04 and 10:05.
On CCTV a man in a pink cap and a grey hoodie went inside and came out quickly.
Two persons reported what they saw."""

EMAIL = """From: walker88@example.com
Date: Mon, 15 Jan 2024 10:10:40 +0530
Subject: something odd

I was across the road just now and saw something odd. Two individuals left together quickly.
Couldn't see their faces from there."""

STATEMENT = """Statement of Kamala Iyer, recorded at the scene.
It was around five past ten. A boy in a pink cap and a grey hoodie was standing near the booth.
Then he went inside. After a minute or two he came out quickly and walked off.
It was only him, nobody else with him. My number is 98450 62137."""

LOG = """2024-01-15 10:04:30  DEV  reader fault - reader not responding
2024-01-15 10:04:41  SEC  sensor open on the front panel"""


def _video(path: Path, seconds: float, seed: int) -> None:
    import cv2
    import numpy as np
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(int(seconds * 10)):
        frame = np.full((120, 160, 3), 50 + seed * 40, dtype=np.uint8)
        frame[20 + seed * 15:40 + seed * 15, (i * 5) % 140:(i * 5) % 140 + 20] = 255
        w.write(frame)
    w.release()


def _wav(path: Path, seconds: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * 180 * i / 16000)))
                               for i in range(int(seconds * 16000))))


def build_demo(root: Path) -> Path:
    """Write bundle/, script.json and key.json under root. Returns the bundle path."""
    bundle = root / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "first_report.txt").write_text(FIRST_REPORT, encoding="utf-8")
    (bundle / "email.txt").write_text(EMAIL, encoding="utf-8")
    (bundle / "statement.txt").write_text(STATEMENT, encoding="utf-8")
    (bundle / "terminal_log.txt").write_text(LOG, encoding="utf-8")
    _wav(bundle / "call.wav", 20)
    _video(bundle / "cam_entrance.mp4", 6, 0)
    _video(bundle / "cam_street.mp4", 6, 2)
    _video(bundle / "cam_entrance_2.mp4", 6, 1)
    manifest = {
        "manifest_version": "1", "case_id": "DEMO-1", "timezone": "Asia/Kolkata", "domain_hint": "atm_tamper@1",
        "case_window": ["2024-01-15T09:55:00+05:30", "2024-01-15T12:00:00+05:30"],
        "recorders": [{"id": "terminal", "kind": "terminal", "sync": "network"},
                      {"id": "dvr_entrance", "kind": "dvr"}, {"id": "dvr_street", "kind": "dvr"},
                      {"id": "telecom", "kind": "telecom", "sync": "network"},
                      {"id": "mail", "kind": "mail_server", "sync": "network"}],
        "locations": [{"id": "booth", "travel_s": {"pavement": 5, "across_road": 30}},
                      {"id": "pavement", "travel_s": {"across_road": 25}}, {"id": "across_road"}],
        "sources": [
            {"id": "S01", "path": "first_report.txt", "kind": "first_report", "informant_id": "complainant",
             "received_from": "police station", "received_at": "2024-01-15T11:40:00+05:30"},
            {"id": "S02", "path": "email.txt", "kind": "email", "recorder_id": "mail", "informant_id": "walker88",
             "location_id": "across_road"},
            {"id": "S03", "path": "statement.txt", "kind": "statement", "informant_id": "kamala"},
            {"id": "S04", "path": "call.wav", "kind": "audio", "recorder_id": "telecom", "informant_id": "kamala",
             "start_time": "2024-01-15T10:07:10+05:30", "language": "en"},
            {"id": "S05", "path": "cam_entrance.mp4", "kind": "video", "recorder_id": "dvr_entrance",
             "camera_id": "entrance", "location_id": "booth"},
            {"id": "S06", "path": "cam_street.mp4", "kind": "video", "recorder_id": "dvr_street",
             "camera_id": "street", "location_id": "pavement"},
            {"id": "S07", "path": "terminal_log.txt", "kind": "machine_log", "recorder_id": "terminal",
             "location_id": "booth", "informant_id": "terminal"},
            {"id": "S08", "path": "cam_entrance_2.mp4", "kind": "video", "recorder_id": "dvr_entrance",
             "camera_id": "entrance", "location_id": "booth"}]}
    (bundle / "case.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    h = {p: sha256_file(bundle / p) for p in ("first_report.txt", "email.txt", "statement.txt", "terminal_log.txt",
                                              "call.wav", "cam_entrance.mp4", "cam_street.mp4", "cam_entrance_2.mp4")}
    look = {"headwear": "pink cap", "top": "grey hoodie", "carried": "black backpack"}
    script = {
        "case_brief|*": {
            "schema_id": "atm_tamper@1",
            "filled": [{"field": "accused appearance", "value": "pink cap, grey hoodie",
                        "quote": "a man in a pink cap and a grey hoodie went inside and came out quickly"}],
            "time_window": {"lo_iso": "2024-01-15T10:04:00+05:30", "hi_iso": "2024-01-15T10:05:00+05:30",
                            "quote": "between about 10:04 and 10:05"},
            "watch_lists": {"video": ["pink cap", "a second person leaving with him"], "audio": ["a phone number"]},
            "claims_to_test": [{"claim": "two persons reported it", "quote": "Two persons reported what they saw."},
                               {"claim": "the man went inside and came out quickly",
                                "quote": "went inside and came out quickly"}]},
        f"text.describe|{h['first_report.txt']}": {"cards": [
            {"mention": "a man in a pink cap", "description": "A man went inside and came out quickly.",
             "quote": "a man in a pink cap and a grey hoodie went inside and came out quickly",
             "time_lo_iso": "2024-01-15T10:04:00+05:30", "time_hi_iso": "2024-01-15T10:06:00+05:30",
             "time_basis": "vague", "identity_cues": {"headwear": "pink cap", "top": "grey hoodie"}}]},
        f"text.describe|{h['email.txt']}": {"cards": [
            {"mention": "unknown", "description": "Two people left the booth together quickly.",
             "quote": "Two individuals left together quickly.", "time_basis": "before_report", "count": 2}]},
        f"text.describe|{h['statement.txt']}": {"cards": [
            {"mention": "a boy in a pink cap", "description": "A boy came out of the booth quickly.",
             "quote": "he came out quickly and walked off", "time_text": "around five past ten",
             "time_lo_iso": "2024-01-15T10:03:00+05:30", "time_hi_iso": "2024-01-15T10:08:00+05:30",
             "time_basis": "vague", "identity_cues": {"headwear": "pink cap", "top": "grey hoodie"}},
            {"mention": "Kamala Iyer", "description": "The witness says nobody was with him.",
             "quote": "nobody else with him", "speech_act": "asserted",
             "identity_cues": {"name": "Kamala Iyer", "phone": "98450 62137"}}]},
        f"text.describe|{h['terminal_log.txt']}": {"cards": [
            {"mention": "DEV", "description": "The reader reported a fault.", "quote": "reader fault - reader not responding",
             "time_iso": "2024-01-15T10:04:30+05:30", "time_basis": "explicit"},
            {"mention": "SEC", "description": "A sensor on the front panel opened.",
             "quote": "sensor open on the front panel", "time_iso": "2024-01-15T10:04:41+05:30",
             "time_basis": "explicit"}]},
        f"asr|{h['call.wav']}": {"segments": [
            {"start": 0, "end": 10, "speaker": "SPEAKER_00",
             "text": "Hello police, my name is Kamala Iyer. A young man just came out of the booth and walked off fast."},
            {"start": 10, "end": 18, "speaker": "SPEAKER_00",
             "text": "You can call me back on nine eight four five zero six two one three seven."}]},
        f"audio.describe|{h['call.wav']}": {
            "speakers": {"SPEAKER_00": {"name": "Kamala Iyer", "phone": "nine eight four five zero six two one three seven"}},
            "cards": [{"mention": "a young man", "description": "A young man came out of the booth and walked off fast.",
                       "quote": "A young man just came out of the booth and walked off fast", "time_basis": "before_report",
                       "segment": [0, 10]},
                      {"mention": "SPEAKER_00", "description": "The caller reported the incident to the police.",
                       "quote": "Hello police, my name is Kamala Iyer", "segment": [0, 10]}]},
        f"video.describe|{h['cam_entrance.mp4']}": {
            "overlay_readings": [{"t": 0.0, "text": "2024-01-15 10:04:28"}, {"t": 5.0, "text": "2024-01-15 10:04:33"}],
            "people": [{"label": "P1", "appearance": look}],
            "cards": [{"mention": "P1", "description": "P1 worked on the front of the machine.", "start_s": 1.0, "end_s": 5.0}],
            "max_people_visible": 1},
        f"video.describe|{h['cam_street.mp4']}": {
            "overlay_readings": [{"t": 0.0, "text": "2024-01-15 10:05:48"}, {"t": 5.0, "text": "2024-01-15 10:05:53"}],
            "people": [{"label": "P1", "appearance": look},
                       {"label": "P2", "appearance": {"top": "mustard kurta", "carried": "green bag"}}],
            "cards": [{"mention": "P1", "description": "P1 came out of the booth and walked away.", "start_s": 1.0,
                       "end_s": 3.0, "participants": [{"mention": "P2", "part": "present"}]}],
            "max_people_visible": 2},
        f"video.describe|{h['cam_entrance_2.mp4']}": {
            "overlay_readings": [{"t": 0.0, "text": "2024-01-15 10:05:18"}, {"t": 5.0, "text": "2024-01-15 10:05:23"}],
            "people": [{"label": "P1", "appearance": look}],
            "cards": [{"mention": "P1", "description": "P1 came out of the booth.", "start_s": 2.0, "end_s": 3.0}],
            "max_people_visible": 1},
        f"checklist|{h['cam_entrance.mp4']}": {"answers": [
            {"item": "pink cap", "answer": "present", "frames_s": [2.0]},
            {"item": "a second person leaving with him", "answer": "cant_tell"}]},
        f"checklist|{h['cam_street.mp4']}": {"answers": [
            {"item": "pink cap", "answer": "present", "frames_s": [1.0]},
            {"item": "a second person leaving with him", "answer": "absent", "frames_s": [1.0, 3.0]}]},
        f"checklist|{h['call.wav']}": {"answers": [
            {"item": "a phone number", "answer": "present", "quote": "nine eight four five zero"}]},
        "label|atm_tamper@1": {"labels": {
            "S01.A001": "exit", "S02.A001": "exit", "S03.A001": "exit", "S03.A002": "other",
            "S04.A001": "exit", "S04.A002": "report", "S05.A001": "tamper_device", "S06.A001": "exit",
            "S07.A001": "tamper_device", "S07.A002": "tamper_device", "S08.A001": "exit"}},
        f"detect|{h['cam_entrance.mp4']}": {"max_people": 1},
        f"detect|{h['cam_street.mp4']}": {"max_people": 2},
        f"detect|{h['cam_entrance_2.mp4']}": {"max_people": 1},
    }
    (root / "script.json").write_text(json.dumps(script, indent=2), encoding="utf-8")
    key = {"case_id": "DEMO-1", "note": "answer key for the demonstration case (mechanics only)",
           "people": {"p_accused": {"mentions": ["S05:P1", "S06:P1", "S08:P1", "S01:a man in a pink cap", "S03:a boy in a pink cap",
                                                 "S04:a young man"]},
                      "p_witness": {"mentions": ["S03:Kamala Iyer", "S04:SPEAKER_00", "S06:P2"]},
                      "p_writer": {"mentions": ["S02:walker88@example.com"]}},
           "identity_links": [{"a": "S03:Kamala Iyer", "b": "S04:SPEAKER_00", "same": True},
                              {"a": "S06:P2", "b": "S03:Kamala Iyer", "same": "undetermined"}],
           "events": [{"type": "tamper_device", "sources": ["S05", "S07"], "time_range": ["2024-01-15T10:04:25+05:30", "2024-01-15T10:05:15+05:30"]},
                      {"type": "exit", "sources": ["S08", "S06", "S03", "S04", "S02", "S01"],
                       "time_range": ["2024-01-15T10:05:10+05:30", "2024-01-15T10:05:30+05:30"]},
                      {"type": "report", "sources": ["S04"], "time_range": ["2024-01-15T10:07:00+05:30", "2024-01-15T10:07:30+05:30"]}],
           "recorders": {"dvr_entrance": {"true_offset": 0}, "dvr_street": {"true_offset": -30}},
           "note_double_exit": "the entrance and street recorders show the exit 30 s apart; one shared event "
                               "only, so the correct system output is UNRESOLVED (both explanations reported)",
           "expected_findings": ["head_count_mismatch", "unresolved_explanations", "first_report_claim_unsupported"]}
    (root / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    return bundle
