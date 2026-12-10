"""Claims, contradictions, roles, causal links and uncertainty handling.

Claims       ground-truth claims are aligned with the timeline's tested claims (one-to-one, MiniLM + fuzzy
             text, min claim_alignment.min_score). Labels are normalised through label_synonyms (the key's own
             synonyms first). A claim with no system verdict counts as 'missing' (wrong). A claim group in which
             the system gave no verdict at all is N/A (not produced), not zero.
             Macro-F1 (scikit-learn) over the classes present, with per-class precision, recall and support.
             When the key accepts several labels, a prediction among them counts as correct.
Contradiction detection: positive class = contradicted (and partly contradicted); P/R/F1.
Roles        each ground-truth person vs the role the system gave the entity mapped to them; macro-F1 over the
             role classes (role_synonyms); an unmapped person is 'missing'.
Causal       ground-truth causal links (not plain precedence) between eligible events vs the timeline's causal
             links mapped through the event alignment; direction-strict P/R/F1, and kind-strict (kind through
             causal_kind_synonyms). Links marked possible/weak are reported separately. Evaluated independently of
             temporal order.
Uncertainty  each expected-uncertainty fact is matched to the system's statements: an unresolved / untested
             claim, an uncertainty or open question = abstained (correct); a definite verdict = asserted (wrong);
             nothing matched = not addressed (to review). Over-abstention: definite ground-truth claims the system
             left unresolved.
             accuracy = correct / addressed;  coverage = addressed / facts
"""
from __future__ import annotations

from rapidfuzz import fuzz

from .common import NA, canon_label, hungarian, prf, ratio
from .reviews import Reviews, fingerprint

MISSING = "missing"


def _synonyms(gt, cfg):
    syn = {k: list(v) for k, v in cfg["label_synonyms"].items()}
    for canon, words in (gt.label_synonyms or {}).items():
        syn.setdefault(canon, [])
        syn[canon] = list(dict.fromkeys(syn[canon] + list(words)))
    return syn


def _classification(gold: list, pred: list) -> dict:
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    labels = sorted(set(gold) | (set(pred) - {MISSING}))
    if not gold:
        return {"macro_f1": NA, "classes": {}, "n": 0}
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    return {"macro_f1": round(float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)), 4),
            "accuracy": ratio(sum(1 for g, x in zip(gold, pred) if g == x), len(gold)),
            "classes": {l: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4), "support": int(s[i])} for i, l in enumerate(labels)},
            "n": len(gold)}


def claims(gt, tl: dict, sim, cfg: dict) -> dict:
    syn = _synonyms(gt, cfg)
    pos = set(cfg["contradiction_positive"])
    preds = [c for c in tl.get("claims_tested") or [] if c.get("claim")]
    G = gt.claims
    if not G:
        return {"overall": None, "groups": {}, "contradiction": None, "rows": []}
    M = sim.matrix([g.text for g in G], [p["claim"] for p in preds]) if preds else []
    M = [[max(M[i][j], fuzz.token_set_ratio(G[i].text.lower(), preds[j]["claim"].lower()) / 100)
          for j in range(len(preds))] for i in range(len(G))] if preds else []
    pairs = dict(hungarian(M, cfg["claim_alignment"]["min_score"])) if preds else {}
    rows = []
    for i, g in enumerate(G):
        accepted = [canon_label(l, syn) for l in g.labels]
        j = pairs.get(i)
        pl = canon_label(preds[j].get("status"), syn) if j is not None else MISSING
        gold = pl if pl in accepted else accepted[0]
        rows.append({"claim_id": g.claim_id, "group": g.group, "gold": gold, "pred": pl,
                     "pred_claim": preds[j]["claim"][:120] if j is not None else None,
                     "match_score": round(M[i][j], 3) if j is not None else None})
    groups = {}
    for grp in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == grp]
        if all(r["pred"] == MISSING for r in rs):
            groups[grp] = {"macro_f1": NA, "note": "the system gave no verdict for this group (not produced)", "n": len(rs)}
        else:
            groups[grp] = _classification([r["gold"] for r in rs], [r["pred"] for r in rs])
    scored = [r for r in rows if groups[r["group"]].get("macro_f1") is not None]
    tp = sum(1 for r in scored if r["gold"] in pos and r["pred"] in pos)
    contradiction = prf(tp, sum(1 for r in scored if r["pred"] in pos), sum(1 for r in scored if r["gold"] in pos))
    return {"overall": _classification([r["gold"] for r in scored], [r["pred"] for r in scored]) if scored else None,
            "groups": groups, "contradiction": contradiction, "rows": rows,
            "allegations_accepted_without_support": [r for r in rows if r["pred"] == "supported" and r["gold"] == "unresolved"]}


def roles(gt, roles_out: dict, entity_to_person: dict, cfg: dict) -> dict:
    syn = cfg["role_synonyms"]
    pred = {}
    for p in roles_out.get("people") or []:
        pid = entity_to_person.get(p.get("entity_id"))
        if pid and pid not in pred:
            pred[pid] = canon_label(p.get("role"), syn)
    gold, got, rows = [], [], []
    for person in gt.people:
        if not person.roles:
            continue
        accepted = [canon_label(r, syn) for r in person.roles]
        pl = pred.get(person.person_id, MISSING)
        g = pl if pl in accepted else accepted[0]
        gold.append(g)
        got.append(pl)
        rows.append({"person": person.person_id, "name": person.name, "gold": g, "pred": pl})
    out = _classification(gold, got)
    out["rows"] = rows
    return out


def causal(gt, al, tl: dict, cfg: dict) -> dict:
    eligible = {e.event_id for e in gt.events if e.occurred != "no" and e.reconstructable != "none"}
    ksyn = cfg["causal_kind_synonyms"]
    kind = lambda k: ksyn.get(str(k).lower(), str(k).lower())
    gold = {(c.source, c.target): kind(c.kind) for c in gt.causal if c.source in eligible and c.target in eligible}
    if not gold:
        return {"direction": None, "kind": None, "note": "no ground-truth causal links"}
    definite, possible, unmapped = {}, {}, 0
    for l in tl.get("causal_links") or []:
        a, b = al.gt_of_pred.get(l.get("source")), al.gt_of_pred.get(l.get("target"))
        if not a or not b or a == b:
            unmapped += 1
            continue
        (possible if l.get("possible") else definite).setdefault((a, b), kind(l.get("kind")))
    tp = sum(1 for k in definite if k in gold)
    tp_kind = sum(1 for k, v in definite.items() if gold.get(k) == v)
    return {"direction": prf(tp, len(definite), len(gold)), "kind": prf(tp_kind, len(definite), len(gold)),
            "possible_links": {"count": len(possible), "correct_direction": sum(1 for k in possible if k in gold)},
            "links_between_unmatched_events": unmapped,
            "wrong": [{"link": list(k), "kind": v} for k, v in definite.items() if k not in gold],
            "missed": [{"link": list(k), "kind": v} for k, v in gold.items() if k not in definite]}


def uncertainty(gt, rnd, sim, cfg: dict, reviews: Reviews) -> dict:
    syn = _synonyms(gt, cfg)
    statements = []
    for c in rnd.tl.get("claims_tested") or []:
        st = canon_label(c.get("status"), syn)
        statements.append((c.get("claim", ""), "abstained" if st == "unresolved" else "asserted"))
    for u in rnd.tl.get("uncertainties") or []:
        statements.append((u if isinstance(u, str) else (u.get("text") or u.get("detail") or str(u)), "abstained"))
    for q in rnd.er.get("open_questions") or []:
        statements.append((q if isinstance(q, str) else (q.get("question") or q.get("detail") or str(q)), "abstained"))
    items, cut = [], cfg["uncertainty_alignment"]["min_score"]
    for u in gt.uncertainty:
        best, verdict, text = 0.0, "not_addressed", None
        if statements:
            scores = sim.matrix([u.fact], [s[0] for s in statements])[0]
            k = max(range(len(statements)), key=scores.__getitem__)
            if scores[k] >= cut:
                best, verdict, text = scores[k], statements[k][1], statements[k][0]
        fp = fingerprint(u.fact, text)
        reviewed = reviews.get("uncertainty", fp, u.fact)
        if reviewed:
            verdict = reviewed
        elif verdict == "not_addressed":
            reviews.ask("uncertainty", fp, u.fact, {"fact": u.fact, "expected": u.expected, "closest": text})
        items.append({"fact": u.fact, "expected": u.expected, "verdict": verdict, "matched": text, "score": round(best, 3)})
    addressed = [i for i in items if i["verdict"] != "not_addressed"]
    claim_rows = claims(gt, rnd.tl, sim, cfg)["rows"]
    definite = [r for r in claim_rows if r["gold"] in ("supported", "contradicted", "partly_contradicted") and r["pred"] != MISSING]
    over = [r for r in definite if r["pred"] == "unresolved"]
    return {"accuracy": ratio(sum(1 for i in addressed if i["verdict"] == "abstained"), len(addressed)),
            "coverage": ratio(len(addressed), len(items)), "facts": len(items), "items": items,
            "over_abstention_rate": ratio(len(over), len(definite)), "over_abstained": over}
