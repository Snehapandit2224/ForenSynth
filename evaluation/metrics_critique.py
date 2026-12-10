"""Critique and Showrunner: what each round got wrong and right, what the Critique flagged, what the next round
fixed or broke.

Error and correct units are keyed by ground-truth ids (event, event pair, person, claim, causal link), so every
round is compared through the same mapping even though the pipeline renumbers its events each round. Wrong
predictions with no ground-truth counterpart are keyed by a fingerprint of their content.

  errors(r)    missed or partial events, wrong / unsupported / duplicate predictions, wrong participants,
               wrong order, merged or split people, wrong claim verdicts, wrong roles, missed / wrong causal links
  correct(r)   fully matched events, correct orders, correct verdicts, correct roles, correct causal links

  detection P  = findings that point at an error / findings that can be mapped to ground-truth units
  detection R  = errors some finding points at / errors (of the kinds the Critique checks)
  correction rate (all errors)      = |errors(r) - errors(r+1)| / |errors(r)|
  correction rate (flagged errors)  = |flagged ∩ fixed| / |flagged errors|
  new errors                        = |errors(r+1) - errors(r)|
  preservation                      = |correct(r) ∩ correct(r+1)| / |correct(r)|
plus the change in event F1, ordering accuracy, grounding, ER F1 and claim macro-F1, the number of reruns, the
Critique score per round, which round the Showrunner kept and whether it is the best round by ground truth.
"""
from __future__ import annotations

import json
import re
from itertools import combinations

from .common import ratio

FLAGGABLE = {"event_partial", "event_wrong", "participants", "order", "merge", "split", "claim", "role",
             "causal_missed", "causal_wrong"}


def units(res: dict, al, ea) -> tuple[set, set]:
    errors, correct = set(), set()
    ev = res["events"]["lists"]
    errors |= {("event_missing", g) for g in ev["missing"]}
    errors |= {("event_partial", g) for _, g, _ in ev["partial"]}
    for pid in ev["incorrect"] + ev["unsupported"] + [d["pred"] for d in ev["duplicates"]]:
        errors.add(("event_wrong", al.preds[pid].fp))
    correct |= {("event", g) for _, g, _ in ev["full"]}
    errors |= {("participants", r["gt"]) for r in res["event_entity"]["errors"]}
    errors |= {("order",) + tuple(sorted((w["a"], w["b"]))) for w in res["temporal"]["incorrect_relations"]}
    for (a, b) in res["temporal"].get("correct_pairs", []):
        correct.add(("order",) + tuple(sorted((a, b))))
    for m in res["er"]["merge_list"]:
        errors |= {("merge",) + tuple(sorted(p)) for p in combinations(m["people"], 2)}
    errors |= {("split", s["person"]) for s in res["er"]["split_list"]}
    for r in res["claims"]["rows"]:
        (correct if r["gold"] == r["pred"] else errors).add(("claim", r["claim_id"]))
    for r in res["roles"].get("rows", []):
        (correct if r["gold"] == r["pred"] else errors).add(("role", r["person"]))
    cz = res["causal"]
    if cz.get("direction"):
        errors |= {("causal_missed",) + tuple(x["link"]) for x in cz["missed"]}
        errors |= {("causal_wrong",) + tuple(x["link"]) for x in cz["wrong"]}
    return errors, correct


def finding_units(f: dict, al, ea, claim_rows: list, observations: dict) -> set:
    """Ground-truth units a Critique finding points at."""
    blob = json.dumps(f, ensure_ascii=False)
    obs = set(re.findall(r"\bO\d+\b", blob))
    ents = set(re.findall(r"\bENT_\d+\b", blob))
    ments = set(re.findall(r"\bM\d+\b", blob))
    about = f.get("about")
    preds = [p for p in al.preds.values() if obs & set(p.raw.get("obs_ids", []))]
    gts = sorted({al.gt_of_pred[p.id] for p in preds if p.id in al.gt_of_pred})
    persons = {ea.entity_to_person[e] for e in ents if e in ea.entity_to_person}
    persons |= {ea.by_mention[m].gold for m in ments if m in ea.by_mention}
    out = set()
    if about == "identity":
        out |= {("merge",) + tuple(sorted(p)) for p in combinations(sorted(persons), 2)}
        out |= {("split", p) for p in persons}
    elif about == "same_event":
        out |= {("event_partial", g) for g in gts} | {("participants", g) for g in gts}
        out |= {("event_wrong", p.fp) for p in preds if p.id not in al.gt_of_pred}
    elif about in ("order", "cause"):
        for a, b in combinations(gts, 2):
            a, b = sorted((a, b))
            out |= {("order", a, b)} if about == "order" else {("causal_missed", a, b), ("causal_missed", b, a),
                                                                ("causal_wrong", a, b), ("causal_wrong", b, a)}
        out |= {("event_wrong", p.fp) for p in preds if p.id not in al.gt_of_pred}
    elif about == "claim":
        cid = None
        m = re.search(r'"claim_id":\s*"([^"]+)"', blob)
        if m:
            cid = m.group(1)
        texts = [str((f.get("target") or {}).get("claim", {}).get("claim", ""))] if isinstance((f.get("target") or {}).get("claim"), dict) else []
        for r in claim_rows:
            if r.get("pred_claim") and any(t and t[:60] in r["pred_claim"] or r["pred_claim"][:60] in t for t in texts):
                out.add(("claim", r["claim_id"]))
        if cid and not out:
            out |= {("claim", r["claim_id"]) for r in claim_rows if r.get("pred_claim") and cid in blob}
    elif about in ("role", "role_vs_fir"):
        out |= {("role", p) for p in persons}
    return out


def evaluate(rounds: list, critiques_by_round: list, kept_index: int, decisions: list) -> dict:
    """rounds: [(res, al, ea, errors, correct, observations)]; critiques_by_round: Critique output of each round."""
    per_round = []
    for i, ((res, al, ea, errs, corr, obs), crit) in enumerate(zip(rounds, critiques_by_round)):
        findings = [f for f in (crit or {}).get("findings", []) if f.get("severity") in ("blocking", "warning")]
        mapped, hits, flagged = 0, 0, set()
        for f in findings:
            u = finding_units(f, al, ea, res["claims"]["rows"], obs)
            if not u:
                continue
            mapped += 1
            hit = u & errs
            hits += bool(hit)
            flagged |= hit
        flaggable = {e for e in errs if e[0] in FLAGGABLE}
        per_round.append({"round": i + 1, "findings": len(findings), "findings_mapped": mapped,
                          "detection": {"precision": ratio(hits, mapped), "recall": ratio(len(flagged & flaggable), len(flaggable)),
                                        "true_findings": hits, "errors_flagged": len(flagged & flaggable),
                                        "errors": len(flaggable)},
                          "errors": len(errs), "correct": len(corr), "_flagged": flagged})
    changes = []
    for i in range(len(rounds) - 1):
        e0, c0, e1, c1 = rounds[i][3], rounds[i][4], rounds[i + 1][3], rounds[i + 1][4]
        r0, r1 = rounds[i][0], rounds[i + 1][0]
        d = lambda path: _delta(r0, r1, path)
        changes.append({"from_round": i + 1, "to_round": i + 2, **round_change(e0, c0, e1, c1, per_round[i]["_flagged"]),
                        "delta": {"event_f1_strict": d(("events", "strict", "f1")),
                                  "event_f1_relaxed": d(("events", "relaxed", "f1")),
                                  "ordering_accuracy": d(("temporal", "ordering_accuracy")),
                                  "grounding": d(("grounding", "grounding_deterministic")),
                                  "er_pairwise_f1": d(("er", "pairwise", "f1")),
                                  "claim_macro_f1": d(("claims", "overall", "macro_f1"))}})
    for r in per_round:
        r.pop("_flagged")
    last = decisions[-1] if decisions else {}
    scores = [r[0]["events"]["relaxed"]["f1"] for r in rounds]
    best = max(range(len(scores)), key=lambda i: (scores[i] or -1)) if scores else None
    return {"rounds": per_round, "changes": changes, "reruns": max(0, len(rounds) - 1),
            "kept_round": kept_index + 1 if rounds else None,
            "best_round_by_event_f1": best + 1 if best is not None else None,
            "kept_is_best_by_ground_truth": (best == kept_index) if best is not None else None,
            "critique_score_per_round": [r.get("score") for r in (last.get("rounds") or [])] or None,
            "stop_reason": last.get("stop_reason"), "status": last.get("status")}


def round_change(e0: set, c0: set, e1: set, c1: set, flagged: set) -> dict:
    """What the next round did with this round's errors and correct conclusions."""
    fixed = e0 - e1
    flagged = flagged & e0
    return {"correction_rate_all": ratio(len(fixed), len(e0)),
            "correction_rate_flagged": ratio(len(flagged & fixed), len(flagged)),
            "new_errors": len(e1 - e0), "new_error_list": sorted(map(list, e1 - e0))[:100],
            "preservation": ratio(len(c0 & c1), len(c0))}


def _delta(a: dict, b: dict, path: tuple):
    def get(d):
        for k in path:
            d = (d or {}).get(k) if isinstance(d, dict) else None
        return d
    x, y = get(a), get(b)
    return None if x is None or y is None else round(y - x, 4)
