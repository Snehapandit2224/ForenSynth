"""Entity resolution metrics over ground-truth mentions, plus event-entity association.

Units are ground-truth mentions (person, evidence item). Each carries its gold person and the system entity the
system put it in; a mention the system never produced gets its own singleton system label, so it is counted
(lowers recall) rather than excluded.

    pairwise  P = |pairs same gold ∧ same sys| / |pairs same sys|     R = ... / |pairs same gold|
    B-cubed   P = mean over units of |cluster_sys(u) ∩ cluster_gold(u)| / |cluster_sys(u)|
              R = mean over units of |cluster_sys(u) ∩ cluster_gold(u)| / |cluster_gold(u)|
    incorrect merges = Σ over system entities (distinct gold people among its mentions - 1)
    incorrect splits = Σ over gold people (distinct system entities among their found mentions - 1)
    mention coverage = found mentions / ground-truth mentions

Event-entity association, over matched events (full or partial): the (event, person) pairs the prediction names
vs the ground truth's participants -> P/R/F1; the role-aware variant also requires the participant's role
(normalised through role_synonyms); accuracy = share of matched events whose person set is exactly right.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from .common import canon_label, f1, mean, prf, ratio


def cluster_metrics(units) -> dict:
    labels = [(u.gold, u.sys if u.sys else f"__missing_{i}") for i, u in enumerate(units)]
    if len(labels) < 1:
        return {"pairwise": None, "bcubed": None}
    tp = same_sys = same_gold = 0
    for (g1, s1), (g2, s2) in combinations(labels, 2):
        same_sys += s1 == s2
        same_gold += g1 == g2
        tp += s1 == s2 and g1 == g2
    pw = prf(tp, same_sys, same_gold)
    by_sys, by_gold = defaultdict(set), defaultdict(set)
    for i, (g, s) in enumerate(labels):
        by_sys[s].add(i)
        by_gold[g].add(i)
    bp = mean([len(by_sys[s] & by_gold[g]) / len(by_sys[s]) for g, s in labels])
    br = mean([len(by_sys[s] & by_gold[g]) / len(by_gold[g]) for g, s in labels])
    return {"pairwise": pw, "bcubed": {"precision": bp, "recall": br, "f1": f1(bp, br)}}


def evaluate(units, extra_mentions) -> dict:
    out = cluster_metrics(units)
    golds_in = defaultdict(set)
    ents_of = defaultdict(set)
    for u in units:
        if u.sys:
            golds_in[u.sys].add(u.gold)
            ents_of[u.gold].add(u.sys)
    merges = [{"entity": e, "people": sorted(g)} for e, g in golds_in.items() if len(g) > 1]
    splits = [{"person": p, "entities": sorted(e)} for p, e in ents_of.items() if len(e) > 1]
    found = sum(1 for u in units if u.sys)
    out.update({
        "incorrect_merges": sum(len(m["people"]) - 1 for m in merges), "merge_list": merges,
        "incorrect_splits": sum(len(s["entities"]) - 1 for s in splits), "split_list": splits,
        "mention_coverage": ratio(found, len(units)), "mentions": len(units), "mentions_found": found,
        "missing_mentions": [(u.gold, u.evidence_id, u.description) for u in units if not u.sys],
        "extra_system_mentions": len(extra_mentions),
    })
    return out


def event_entity(gt, al, cfg: dict) -> dict:
    events = {e.event_id: e for e in gt.events}
    syn = cfg["role_synonyms"]
    tp = n_pred = n_gold = tp_r = 0
    exact, rows, compared = 0, [], 0
    for m in al.matches:
        g, p = events[m["gt"]], al.preds[m["pred"]]
        gold = {x.person_id: canon_label(x.role, syn) for x in g.participants}
        if not gold:
            continue
        compared += 1
        pred = {pid: canon_label(p.roles.get(pid), syn) for pid in p.persons}
        hit = set(gold) & set(pred)
        tp += len(hit)
        tp_r += sum(1 for pid in hit if gold[pid] and pred[pid] == gold[pid])
        n_pred, n_gold = n_pred + len(pred), n_gold + len(gold)
        exact += set(gold) == set(pred)
        if set(gold) != set(pred):
            rows.append({"gt": g.event_id, "pred": p.id, "missing": sorted(set(gold) - set(pred)),
                         "extra": sorted(set(pred) - set(gold))})
    return {"persons": prf(tp, n_pred, n_gold), "persons_with_roles": prf(tp_r, n_pred, n_gold),
            "accuracy": ratio(exact, compared), "events_compared": compared, "errors": rows}
