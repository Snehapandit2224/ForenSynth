"""Audio agent, pass A (§6.3): recordings in, observation cards out.

Speech-to-text and speaker separation are pluggable, free backends:
- "faster_whisper": local Whisper (pip install faster-whisper); diarization with pyannote 3.1
  when `diarization: true` (pip install pyannote.audio; needs a free Hugging Face token and the
  model licence accepted)
- "scripted": transcripts from the fixture script (tests only)
- "none": recordings are not processed and a finding says so

Voice prints are used for identity only with >= voice_min_speech_s of speech (§5.2).
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, ConfigDict, Field

from forensynth.agents.base import (PARTS, PLACEHOLDERS, SPEECH_ACTS, AgentContext, AgentOutput, LLMCard,
                                    card_id, failure, point_range, stated_roles)
from forensynth.agents.timing import resolve_event_time
from forensynth.llm import LLMOutputInvalid, LLMUnavailable, scan, wrap
from forensynth.models import Card, ExtractorInfo, Finding, Grounding, Participant, TimeRange
from forensynth.prompts import prompt
from forensynth.textutil import name_key, norm, normalize_phone, verify_quote


class Segment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    start: float
    end: float
    speaker: str = "SPEAKER_00"
    text: str


class AudioCards(BaseModel):
    model_config = ConfigDict(extra="ignore")
    cards: List[LLMCard] = Field(default_factory=list)
    speakers: Dict[str, Dict[str, str]] = Field(default_factory=dict)


class ASRUnavailable(RuntimeError):
    pass


def transcribe(ctx: AgentContext, path: Path, sha: str, language) -> Tuple[List[Segment], Dict[str, List[float]]]:
    """(segments, speaker embeddings). Embeddings are empty unless a voice backend ran."""
    backend = ctx.cfg.asr_backend
    if backend == "none":
        raise ASRUnavailable("no speech-to-text backend configured (asr_backend: faster_whisper)")
    if backend == "scripted":
        script = json.loads(Path(ctx.cfg.llm.script_path or "").read_text(encoding="utf-8"))
        entry = script.get(f"asr|{sha}")
        if entry is None:
            raise ASRUnavailable(f"script has no transcript for {sha[:12]}")
        return [Segment.model_validate(s) for s in entry["segments"]], entry.get("embeddings", {})
    if backend == "faster_whisper":
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise ASRUnavailable("faster-whisper not installed (pip install faster-whisper)") from e
        model = WhisperModel(ctx.cfg.asr_model, device="auto", compute_type="int8")
        segs, _info = model.transcribe(str(path), language=language, vad_filter=True)
        out = [Segment(start=s.start, end=s.end, text=s.text.strip()) for s in segs]
        if ctx.cfg.diarization:
            out = _diarize(path, out)
        return out, {}
    raise ASRUnavailable(f"unknown asr_backend {backend!r}")


def _diarize(path: Path, segs: List[Segment]) -> List[Segment]:
    import os
    from pyannote.audio import Pipeline
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=os.environ.get("HF_TOKEN"))
    turns = [(t.start, t.end, spk) for t, _, spk in pipe(str(path)).itertracks(yield_label=True)]
    for s in segs:
        mid = (s.start + s.end) / 2
        s.speaker = next((spk for a, b, spk in turns if a <= mid <= b), s.speaker)
    return segs


class VoiceUnavailable(RuntimeError):
    pass


_ECAPA = {}


def voice_prints(ctx: AgentContext, path: Path, sha: str, segs: List[Segment]) -> Dict[str, List[float]]:
    """One voice print per speaker label, from that speaker's segments of at least
    `voice_min_segment_s` seconds. Backends: "speechbrain" (ECAPA, free and local:
    pip install speechbrain; the model downloads once from Hugging Face), "scripted" (tests),
    "none"."""
    backend = ctx.cfg.voice_backend
    if backend == "none":
        raise VoiceUnavailable("no voice-print backend configured (voice_backend: speechbrain)")
    if backend == "scripted":
        script = json.loads(Path(ctx.cfg.llm.script_path or "").read_text(encoding="utf-8"))
        return dict(script.get(f"voice|{sha}", {}))
    try:
        import torch
        import torchaudio
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:                      # speechbrain < 1.0
            from speechbrain.pretrained import EncoderClassifier
    except ImportError as e:
        raise VoiceUnavailable("speechbrain not installed (pip install speechbrain)") from e
    if "model" not in _ECAPA:
        _ECAPA["model"] = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    wav, rate = torchaudio.load(str(path))
    wav = wav.mean(dim=0)                        # mono
    if rate != 16000:
        wav = torchaudio.functional.resample(wav, rate, 16000)
        rate = 16000
    out: Dict[str, List[float]] = {}
    for spk in sorted({s.speaker for s in segs}):
        pieces = voice_segments(segs, spk, ctx.cfg.thresholds.voice_min_segment_s)
        if not pieces:
            continue
        audio = torch.cat([wav[int(a * rate):int(b * rate)] for a, b in pieces])
        emb = _ECAPA["model"].encode_batch(audio.unsqueeze(0)).squeeze()
        out[spk] = [round(float(x), 6) for x in emb.tolist()]
    return out


def voice_segments(segs: List[Segment], speaker: str, min_s: float) -> List[Tuple[float, float]]:
    """The (start, end) of a speaker's segments long enough to carry a voice."""
    return [(s.start, s.end) for s in segs if s.speaker == speaker and s.end - s.start >= min_s]


def _diarized(ctx: AgentContext, src, segs: List[Segment]) -> bool:
    """Were speakers separated? True if diarization ran, the manifest says one speaker, or the
    transcript has several labels (a diarizing backend produced them)."""
    if ctx.cfg.diarization or src.meta.get("speakers") == 1:
        return True
    return len({s.speaker for s in segs}) > 1


def _line_chunks(transcript: str, max_chars: int) -> List[str]:
    """Split a transcript at whole lines (never inside a segment)."""
    parts, cur, size = [], [], 0
    for line in transcript.splitlines():
        if cur and size + len(line) + 1 > max_chars:
            parts.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        parts.append("\n".join(cur))
    return parts or [""]


def run_audio(ctx: AgentContext, source_ids: List[str]) -> AgentOutput:
    out = AgentOutput()
    pv, system = prompt("audio.describe")
    th = ctx.cfg.thresholds
    for sid in source_ids:
        src = ctx.sources[sid]
        try:
            language = src.language or ctx.cfg.asr_language
            segs, embeddings = transcribe(ctx, ctx.bundle.root / src.path, src.sha256, language)
        except ASRUnavailable as e:
            out.findings.append(failure(sid, "audio_agent", e))
            continue
        out.transcripts[sid] = [s.model_dump() for s in segs]
        out.notes.append(f"{sid}: transcription language {language or 'auto-detected'}")
        speech_s: Dict[str, float] = {}
        for s in segs:
            speech_s[s.speaker] = speech_s.get(s.speaker, 0.0) + max(0.0, s.end - s.start)
        if not embeddings:
            try:
                embeddings = voice_prints(ctx, ctx.bundle.root / src.path, src.sha256, segs)
            except VoiceUnavailable as e:
                out.notes.append(f"{sid}: no voice prints ({e})")
                embeddings = {}
        diarized = _diarized(ctx, src, segs)
        if embeddings and not diarized:
            out.notes.append(f"{sid}: speakers not separated: voice prints may mix voices and count only as weak cues")
        for spk, secs in speech_s.items():
            out.voices[f"{sid}:{spk}"] = {"speech_s": round(secs, 2), "embedding": embeddings.get(spk),
                                          "diarized": diarized}
        transcript = "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.speaker}: {s.text}" for s in segs)
        injection = scan(transcript)
        if injection:
            out.findings.append(Finding(finding_id=f"inject:{sid}", kind="possible_injection", severity="major",
                                        evidence_ids=[sid], detail=f"instruction-like speech: {injection}",
                                        raised_by="audio_agent"))
        parts = _line_chunks(transcript, th.chunk_chars)
        replies = []
        for ci, part in enumerate(parts):
            note = f"Part {ci + 1} of {len(parts)} of a long recording.\n" if len(parts) > 1 else ""
            try:
                replies.append(ctx.llm.call("audio.describe", pv, system, note + wrap(sid, part), schema=AudioCards,
                                            script_key=src.sha256 if ci == 0 else f"{src.sha256}#c{ci}"))
            except (LLMUnavailable, LLMOutputInvalid) as e:
                f = failure(sid, "audio_agent", e)
                if len(parts) > 1:
                    f = f.model_copy(update={"finding_id": f"{f.finding_id}#c{ci}",
                                             "detail": f"part {ci + 1} of {len(parts)}: {f.detail}"})
                out.findings.append(f)
        if not replies:
            continue
        res = replies[0]
        parsed = [AudioCards.model_validate(r.data) for r in replies]
        data = AudioCards(cards=[c for d in parsed for c in d.cards],
                          speakers={k: v for d in parsed for k, v in d.speakers.items()})
        speaker_cues = {spk: {k: v for k, v in cues.items() if v} for spk, cues in data.speakers.items()}
        for spk, cues in speaker_cues.items():
            if "phone" in cues:
                cues["phone"] = normalize_phone(cues["phone"]) or cues["phone"]
            if "name" in cues:
                cues["name_key"] = name_key(cues["name"])
        seen = set()
        for i, raw in enumerate(data.cards, start=1):
            if not verify_quote(raw.quote, transcript):
                out.notes.append(f"{sid}: dropped a card whose quote is not in the transcript: {raw.quote!r}")
                continue
            dedup = (norm(raw.quote or ""), norm(raw.description))
            if dedup in seen:                         # repeated across two parts
                continue
            seen.add(dedup)
            cid = card_id(sid, i)
            seg = raw.segment or _segment_for(raw.quote or "", segs)
            spoken: TimeRange = None
            if src.start_time and seg:
                spoken = TimeRange(lo=src.start_time + timedelta(seconds=seg[0]),
                                   hi=src.start_time + timedelta(seconds=seg[1]), basis="explicit",
                                   recorder_id=src.recorder_id, text="recording time")
            event_time = resolve_event_time(raw, report_time=spoken, machine_recorder=None, th=th, tz=ctx.tz,
                                            window=ctx.bundle.case_window)
            mention = raw.mention.strip()
            if mention.lower() in PLACEHOLDERS:
                mention = f"unknown#{cid}"
            if event_time is None and mention in speech_s and spoken is not None:
                event_time = spoken           # the speaker's own act (calling, reporting) happens as they speak
            cues = dict(speaker_cues.get(mention, {}))
            cues.update({k: v for k, v in raw.identity_cues.items() if v})
            if mention in speech_s:
                cues["voice"] = f"{sid}:{mention}"
                cues["speech_s"] = f"{speech_s[mention]:.1f}"
            participants = [Participant(mention=p.mention, part=p.part if p.part in PARTS else "described")
                            for p in raw.participants]
            out.cards.append(Card(
                card_id=cid, source_id=sid, mention=mention, participants=participants,
                speech_act=raw.speech_act if raw.speech_act in SPEECH_ACTS else "asserted",
                quoted_by=raw.quoted_by, description=raw.description, count=raw.count,
                event_time=event_time, report_time=spoken, location_id=src.location_id, basis="reported",
                identity_cues=cues, grounding=Grounding(quote=raw.quote, segment_s=tuple(seg) if seg else None),
                extractor=ExtractorInfo(agent="audio_agent", model_id=res.model_id,
                                        prompt_version=res.prompt_version, call_hash=res.call_hash),
                flags=["possible_injection"] if injection else [],
                described_roles=stated_roles(raw.described_roles, transcript,
                                             lambda m: mention if m == raw.mention else m)))
    return out


def _segment_for(quote: str, segs: List[Segment]):
    for s in segs:
        if verify_quote(quote, s.text):
            return (s.start, s.end)
    return None
