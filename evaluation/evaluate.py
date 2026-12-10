"""Evaluate one case: every stored round, the round the Showrunner kept, the Critique's effect, cost and rubric."""
from __future__ import annotations

import time
from typing import Optional

from . import (align_entities, align_events, efficiency, grounding, load_run, metrics_critique, metrics_er,
               metrics_events, metrics_reasoning, metrics_temporal, rubric)
from .common import Similarity, load_config, sha
from .convert_key import load as load_gt
from .reviews import Reviews

EVALUATOR_VERSION = "1.0"


def evaluate_round(gt, run, rnd, sim, cfg, reviews, ev) -> tuple[dict, object, object]:
    ea = align_entities.align(gt, rnd.er, sim, cfg)
    al = align_events.align(gt, rnd.tl, run.observations, ea.entity_to_person, sim, cfg, reviews)
    res = {
        "round": rnd.round, "critique_version": rnd.critique_version,
        "er_version": rnd.er.get("run_version"), "timeline_version": rnd.tl.get("timeline_version"),
        "events": metrics_events.evaluate(gt, al, cfg),
        "temporal": metrics_temporal.evaluate(gt, al, rnd.tl, cfg),
        "er": metrics_er.evaluate(ea.units, ea.extra_mentions),
        "event_entity": metrics_er.event_entity(gt, al, cfg),
        "claims": metrics_reasoning.claims(gt, rnd.tl, sim, cfg),
        "roles": metrics_reasoning.roles(gt, rnd.roles, ea.entity_to_person, cfg),
        "causal": metrics_reasoning.causal(gt, al, rnd.tl, cfg),
        "uncertainty": metrics_reasoning.uncertainty(gt, rnd, sim, cfg, reviews),
        "grounding": grounding.evaluate(gt, rnd, run.observations, al, ev, cfg, reviews),
    }
    return res, al, ea


def evaluate_case(key: str, db: str, case_id: Optional[str] = None, overlay: Optional[str] = None,
                  manifest: Optional[str] = None, reviews_path: Optional[str] = None, ledger: Optional[str] = None,
                  config: Optional[str] = None, similarity: str = "minilm", judge=None) -> tuple[dict, Reviews]:
    cfg = load_config(config)
    gt = load_gt(key, overlay, manifest, cfg)
    case_id = case_id or gt.case_id
    if case_id != gt.case_id:
        raise ValueError(f"the ground truth is for {gt.case_id}, not {case_id}")
    run = load_run.load(db, case_id)
    sim = Similarity(similarity, cfg["similarity_model"])
    ev = grounding.Evidence(manifest)
    gt_version = sha(gt.model_dump(mode="json"))

    def one_pass(extra_decisions=()):
        reviews = Reviews(reviews_path, gt_version, cfg["_hash"])
        reviews.extend(list(extra_decisions))
        rounds = []
        for rnd in run.rounds:
            res, al, ea = evaluate_round(gt, run, rnd, sim, cfg, reviews, ev)
            errs, corr = metrics_critique.units(res, al, ea)
            rounds.append((res, al, ea, errs, corr, run.observations))
        return reviews, rounds

    reviews, rounds = one_pass()
    judged = []
    if judge is not None and reviews.queue:
        judged = judge.answer(reviews.queue)
        reviews, rounds = one_pass(judged)
    kept = rounds[run.kept_index]
    seen = {p.fp for r in rounds for p in r[1].preds.values()}
    report = {
        "meta": {"case_id": case_id, "evaluator_version": EVALUATOR_VERSION, "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "ground_truth": gt.source, "ground_truth_version": gt_version, "config_version": cfg["version"],
                 "config_hash": cfg["_hash"], "similarity": f"{similarity}:{cfg['similarity_model']}" if similarity == "minilm" else similarity,
                 "judge": getattr(judge, "model", None), "judge_decisions": len(judged),
                 "case_type": "multimodal" if gt.multimodal else ("text-only" if gt.modalities else "unknown"),
                 "modalities": gt.modalities, "db": db, "warnings": gt.warnings,
                 "external_api_calls": 0},
        "kept_round": run.kept_index + 1,
        "final": kept[0],
        "rounds": [r[0] for r in rounds],
        "critique": metrics_critique.evaluate(rounds, [r.critique for r in run.rounds], run.kept_index, run.decisions),
        "efficiency": efficiency.evaluate(run, ledger),
        "rubric": rubric.run(gt, run.kept, run.report, kept[2], kept[1], sim, cfg, reviews, run.observations),
        "reviews": {"applied": len(reviews.applied), "stale": reviews.stale + reviews.unused(seen),
                    "queued": len(reviews.queue)},
    }
    return report, reviews
