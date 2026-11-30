"""One config: providers, budgets, thresholds and ablation switches (§8, §13.4).

Thresholds are set on validation data only and printed in every run manifest. All providers
are free: Groq's and Gemini's free tiers (keys from their consoles), or Ollama on your own
machine. Free tiers may log prompts: send synthetic or semi-synthetic data only (§9).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

Provider = Literal["groq", "gemini", "ollama", "scripted", "replay", "none"]

ABLATION_SWITCHES = ("identity_checker", "solver", "offsets", "same_moment", "rival_explanations",
                     "pass_b", "case_brief", "planner", "loop", "modality.text", "modality.audio",
                     "modality.video")


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Provider = "none"
    text_model: str = "openai/gpt-oss-20b"          # Groq free tier
    reasoning_model: str = "openai/gpt-oss-120b"
    vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    gemini_model: str = "gemini-2.5-flash"
    ollama_text_model: str = "qwen2.5:3b"
    ollama_vision_model: str = "qwen2.5vl:3b"
    ollama_url: str = "http://localhost:11434"
    script_path: Optional[str] = None               # scripted provider (tests, fixtures)
    cache_dir: str = ".cache/llm"
    budget_calls: int = 60                           # per case, network calls only
    # calls field agents may not use, kept for the Brief, labelling, ER, same-moment, Critique and the
    # planner. Applies to the client that runs those stages (not a separate video client).
    reserve_calls: int = 20
    stage_budgets: Dict[str, int] = Field(default_factory=lambda: {"er.propose": 15, "moment.propose": 15})
    batch_size: int = 20                             # items per batched call (pairs, cards)
    batch_size_ollama: int = 10                      # small local models get shorter lists
    rpm: Optional[int] = None                        # requests/min; None = provider default
    tpm: Optional[int] = None                        # tokens/min; None = provider default
    retries: int = 5
    temperature: float = 0.0
    seed: int = 7                                    # Ollama: fixed seed for repeatable output
    num_ctx: int = 8192                              # Ollama: context window (its default truncates)

    def limits(self):
        """(requests/min, tokens/min) for the throttle; None means no limit. Free-tier defaults
        are conservative: check your provider console and override rpm / tpm if they differ."""
        defaults = {"groq": (30, 8000), "gemini": (10, 250000)}
        rpm, tpm = defaults.get(self.provider, (None, None))
        rpm = self.rpm if self.rpm is not None else rpm
        tpm = self.tpm if self.tpm is not None else tpm
        return (rpm or None, tpm or None)                 # 0 means no limit (local servers, tests)

    def effective_batch_size(self) -> int:
        return self.batch_size_ollama if self.provider == "ollama" else self.batch_size


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    eps_overlay_s: float = 1.0
    eps_explicit_s: float = 30.0
    tau_same_moment_s: float = 5.0
    near_miss_window_s: float = 120.0      # report same-looking acts this far beyond what clocks explain
    just_now_horizon_s: float = 900.0
    voice_similarity: float = 0.72
    voice_min_speech_s: float = 8.0
    appearance_min_overlap: int = 2
    max_disputed_links: int = 10
    max_rounds: int = 3
    chunk_chars: int = 10000               # ~2,500 tokens: fits an 8k context with prompt and reply
    chunk_overlap_chars: int = 400
    short_text_chars: int = 2000           # documents up to this size are read several to a call
    voice_min_segment_s: float = 2.0       # segments shorter than this don't feed a voice print
    video_sample_fps: float = 1.0
    video_max_frames: int = 16
    detector_min_score: float = 0.5


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    llm: LLMConfig = Field(default_factory=LLMConfig)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    ablation: Dict[str, bool] = Field(default_factory=lambda: dict.fromkeys(ABLATION_SWITCHES, True))
    asr_backend: Literal["none", "faster_whisper", "scripted"] = "none"
    asr_model: str = "small"
    asr_language: Optional[str] = "en"     # English by default; a source's own `language` overrides it
    diarization: bool = False
    voice_backend: Literal["none", "speechbrain", "scripted"] = "none"   # ECAPA voice prints (free, local)
    detector: Literal["none", "rtdetr", "scripted"] = "none"
    ocr_backend: Literal["none", "tesseract", "scripted"] = "none"   # overlay clock cross-check (free, local)
    segment_picker: Literal["none", "holmes_vau"] = "none"
    # Video model, separate from the text model. None = use `llm`. Typical: Gemini for video
    # with a local Qwen-VL fallback. Real evidence: set video_llm to ollama (nothing leaves the machine).
    video_llm: Optional[LLMConfig] = None
    video_fallback_llm: Optional[LLMConfig] = None
    # "case": if the video model fails on any clip, EVERY clip of the case is re-read with the
    # fallback, so one case never mixes video models. "off": no fallback (evaluation runs).
    video_fallback: Literal["case", "off"] = "case"
    frame_selection: Literal["even", "activity"] = "activity"   # how the 16 overview frames are chosen
    video_max_steps: int = 4               # tool-loop calls per clip (the last one must answer)
    pause_for_review: bool = False
    runs_dir: str = "runs"

    def on(self, switch: str) -> bool:
        if switch not in ABLATION_SWITCHES:
            raise KeyError(f"unknown ablation switch {switch!r}")
        return self.ablation.get(switch, True)


def load_config(path: Optional[str] = None) -> Config:
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = Config.model_validate(data)
    env_provider = os.environ.get("FORENSYNTH_LLM_PROVIDER")
    if env_provider:
        cfg.llm.provider = env_provider  # type: ignore[assignment]
    unknown = set(cfg.ablation) - set(ABLATION_SWITCHES)
    if unknown:
        raise ValueError(f"unknown ablation switches: {sorted(unknown)}")
    return cfg
