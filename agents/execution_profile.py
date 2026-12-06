"""
ForenSynth - execution profiles (config/execution_profiles.json): baseline (no batching, full Critique each round)
or optimized (batching, targeted Critique reruns), chosen by FORENSYNTH_PROFILE.

Precedence: a variable exported in the shell > the profile > .env. snapshot() is taken before .env is loaded (by
llm_client, at import), so what came from the shell can be told from what came from .env. apply() is called once,
after .env is loaded and before any agent reads its settings (agents read them when they are imported, after
llm_client).
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("forensynth.profile")

PROFILES_FILE = Path(__file__).resolve().parents[1] / "config" / "execution_profiles.json"
_SHELL: set[str] | None = None
_APPLIED: dict = {}


def snapshot() -> None:
    """Remember which variables the shell set (call before loading .env)."""
    global _SHELL
    if _SHELL is None:
        _SHELL = set(os.environ)


def profiles() -> dict:
    data = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def apply(name: str | None = None) -> dict:
    """Set the profile's variables, except those exported in the shell. Returns what was decided, for the run's
    record: {"profile", "settings": {var: value}, "from_shell": [var], "replaced_env_file": [var]}."""
    global _APPLIED
    name = (name or os.environ.get("FORENSYNTH_PROFILE") or "baseline").strip().lower()
    table = profiles()
    if name not in table:
        log.warning("Unknown FORENSYNTH_PROFILE %r - using baseline (known: %s)", name, ", ".join(table))
        name = "baseline"
    shell = _SHELL if _SHELL is not None else set()
    out = {"profile": name, "settings": {}, "from_shell": [], "replaced_env_file": []}
    for var, value in table[name].items():
        if var in shell:
            out["from_shell"].append(var)
            out["settings"][var] = os.environ.get(var, "")
            continue
        if var in os.environ and os.environ[var] != value:
            out["replaced_env_file"].append(var)
        os.environ[var] = str(value)
        out["settings"][var] = str(value)
    _APPLIED = out
    return out


def applied() -> dict:
    """The profile as applied in this process (empty if apply() was never called)."""
    return dict(_APPLIED)
