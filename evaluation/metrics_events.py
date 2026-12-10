"""Event reconstruction metrics (strict and relaxed).

Ground-truth events in the denominator: those that occurred and are reconstructable from the evidence
(reconstructable != none). Recall over all case facts (every event that occurred) is reported as well.

    D           = predictions - over-segments - neutral allegations
                  (over-segments neither help nor hurt precision; duplicates stay in D and count as wrong)
    strict  P   = full / D                         R = full / |G_eval|
    relaxed P   = (full + c*partial) / D           R = (full + c*partial + c*under_segmented) / |G_eval|
    F1          = 2PR / (P + R);   c = partial_credit (0.5)
    unsupported rate = unsupported / predictions;  duplicate rate = duplicates / predictions
    over-segmentation rate = over-segments / predictions;  under-segmentation rate = under-segmented / |G_eval|

A match to an event that did not happen (occurred=no) counts as wrong, unless the prediction presents it as a
claim or report (then it is a correctly-labelled allegation and left out of D).
"""
from __future__ import annotations

from collections import Counter

from .common import f1, ratio


def evaluate(gt, al, cfg: dict) -> dict:
    c = cfg["event_alignment"]["partial_credit"]
    events = {e.event_id: e for e in gt.events}
    eligible = {e.event_id for e in gt.events if e.occurred != "no" and e.reconstructable != "none"}
    facts = {e.event_id for e in gt.events if e.occurred == "yes"}
    neutral, wrong_fact = [], []
    full = partial = 0
    for m in al.matches:
        e, p = events[m["gt"]], al.preds[m["pred"]]
        if e.occurred == "no":
            (neutral if p.basis in ("claim", "reported") else wrong_fact).append(m["pred"])
            continue
        if m["cls"] == "full":
            full += 1
        else:
            partial += 1
    full_e = sum(1 for m in al.matches if m["cls"] == "full" and m["gt"] in eligible)
    part_e = sum(1 for m in al.matches if m["cls"] == "partial" and m["gt"] in eligible)
    under_e = sum(1 for u in al.under_segments if u["gt"] in eligible)
    n_pred = len(al.preds)
    D = n_pred - len(al.over_segments) - len(neutral)
    sp, sr = ratio(full, D), ratio(full_e, len(eligible))
    rp, rr = ratio(full + c * partial, D), ratio(full_e + c * (part_e + under_e), len(eligible))
    by_cat = {}
    for attr in ("basis", "reconstructable"):
        groups = Counter(str(getattr(e, attr)) for e in gt.events if e.event_id in eligible)
        hit = Counter(str(getattr(events[m["gt"]], attr)) for m in al.matches if m["gt"] in eligible)
        by_cat[attr] = {k: {"events": n, "matched": hit.get(k, 0), "recall": ratio(hit.get(k, 0), n)}
                        for k, n in sorted(groups.items())}
    return {
        "strict": {"precision": sp, "recall": sr, "f1": f1(sp, sr)},
        "relaxed": {"precision": rp, "recall": rr, "f1": f1(rp, rr), "partial_credit": c},
        "recall_all_facts": {"strict": ratio(sum(1 for m in al.matches if m["cls"] == "full" and m["gt"] in facts), len(facts)),
                             "facts": len(facts)},
        "unsupported_rate": ratio(len(al.unsupported), n_pred),
        "duplicate_rate": ratio(len(al.duplicates), n_pred),
        "over_segmentation_rate": ratio(len(al.over_segments), n_pred),
        "under_segmentation_rate": ratio(under_e, len(eligible)),
        "counts": {"predicted": n_pred, "precision_denominator": D, "gt_events": len(gt.events), "gt_eligible": len(eligible),
                   "full": full, "partial": partial, "missing": len(al.missing), "incorrect": len(al.incorrect) + len(wrong_fact),
                   "unsupported": len(al.unsupported), "duplicates": len(al.duplicates),
                   "over_segments": len(al.over_segments), "under_segments": len(al.under_segments),
                   "neutral_allegations": len(neutral), "ambiguous": len(al.ambiguous)},
        "by_category": by_cat,
        "lists": {"full": [(m["pred"], m["gt"], m["score"]) for m in al.matches if m["cls"] == "full"],
                  "partial": [(m["pred"], m["gt"], m["score"]) for m in al.matches if m["cls"] == "partial"],
                  "missing": al.missing, "incorrect": al.incorrect + wrong_fact, "unsupported": al.unsupported,
                  "duplicates": al.duplicates, "over_segments": al.over_segments, "under_segments": al.under_segments,
                  "ambiguous": al.ambiguous},
    }
