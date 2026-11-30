"""Build an AgentContext over a bundle with a scripted model (no network)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from forensynth.agents.base import AgentContext
from forensynth.config import Config, LLMConfig
from forensynth.llm import LLMClient
from forensynth.locker import Locker
from forensynth.manifest import load_bundle
from forensynth.media import sha256_file


def sha(root: Path, rel: str) -> str:
    return sha256_file(root / rel)


def make_ctx(root: Path, script: Optional[dict] = None, **cfg_updates) -> AgentContext:
    cfg = Config()
    if script is not None:
        sp = root.parent / f"{root.name}_script.json"
        sp.write_text(json.dumps(script), encoding="utf-8")
        cfg.llm = LLMConfig(provider="scripted", script_path=str(sp))
    for k, v in cfg_updates.items():
        setattr(cfg, k, v)
    bundle = load_bundle(root)
    res = Locker(root.parent / f"{root.name}.sqlite").register(bundle)
    return AgentContext(cfg=cfg, llm=LLMClient(cfg.llm), bundle=bundle, sources=res.sources,
                        recorders=res.recorders)
