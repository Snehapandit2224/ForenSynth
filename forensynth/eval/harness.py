"""Evaluation harness (§11) and ablation runner (§13.4).

- `evaluate_run` scores one finished run against an answer key
- `run_split` runs every bundle in a split; the LOCKED test split may run once: every attempt is
  logged and a second run needs a written reason
- `ablate` re-runs a bundle with each switch off (cache makes this nearly free)
The pipeline never imports this module (I12): only the harness reads answer keys.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from forensynth.config import ABLATION_SWITCHES, Config
from forensynth.eval import metrics


def evaluate_run(out_dir: Path, key_path: Path) -> Dict[str, Any]:
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    tl = json.loads((out_dir / "timeline.json").read_text(encoding="utf-8"))
    cards = {c["card_id"]: c for c in json.loads((out_dir / "cards.json").read_text(encoding="utf-8"))}
    ents = json.loads((out_dir / "entities.json").read_text(encoding="utf-8"))
    findings = json.loads((out_dir / "findings.json").read_text(encoding="utf-8"))
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    mention_entity = {m: e["entity_id"] for e in ents["entities"] for m in e["mentions"]}
    return {
        "case_id": key.get("case_id"),
        "events": metrics.moment_scores(tl["events"], cards, key),
        "identity_b3": metrics.b_cubed(mention_entity, key),
        "identity_links": metrics.identity_links_scores(mention_entity, ents["links"], key),
        "offsets": metrics.offset_scores(tl["offsets"], key),
        "findings": metrics.finding_scores(findings, key),
        "unresolved": tl["unresolved"],
        "complete": not any(f["kind"] == "processing_failure" for f in findings),
        "video_model": manifest.get("video_model"),
        "report": manifest["report"],
        "cost": {"llm_calls": manifest["llm_calls"], "cache_hits": manifest["cache_hits"]},
    }


def _log_path(cfg: Config) -> Path:
    return Path(cfg.runs_dir) / "locked_test_log.jsonl"


def run_split(cfg: Config, cases: Sequence[Dict[str, str]], split: str, reason: Optional[str] = None) -> List[Dict[str, Any]]:
    """cases: [{"bundle": path, "key": path}]. The locked test split runs once unless a reason is given."""
    from forensynth.pipeline import run_bundle
    cfg = cfg.model_copy(update={"video_fallback": "off"})   # one video model per reported result
    if split == "test":
        log = _log_path(cfg)
        previous = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
        if previous and not reason:
            raise PermissionError("the locked test split has already been run; give a written reason to run it again")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "cases": [c["bundle"] for c in cases],
                                "reason": reason or "first run", "config": json.loads(cfg.model_dump_json())}) + "\n")
    results = []
    for c in cases:
        p = run_bundle(cfg, Path(c["bundle"]))
        results.append(evaluate_run(p.out_dir, Path(c["key"])))
    return results


def ablate(cfg: Config, bundle: Path, key: Path, switches: Sequence[str] = ABLATION_SWITCHES) -> Dict[str, Any]:
    from forensynth.pipeline import run_bundle
    cfg = cfg.model_copy(update={"video_fallback": "off"})   # one video model per reported result
    table = {"all_on": evaluate_run(run_bundle(cfg, bundle).out_dir, key)}
    for sw in switches:
        c = cfg.model_copy(deep=True)
        c.ablation[sw] = False
        table[f"{sw}_off"] = evaluate_run(run_bundle(c, bundle).out_dir, key)
    return table
