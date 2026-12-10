"""A key's own weighted checks (expected_output: traps + must_not_flag), run on the kept round.

score = weight of passed checks / total_weight. Methods, as the key defines them:
  semantic      best MiniLM similarity of a system statement to an expected sentence >= threshold, and every
                must_include token in that statement (normalised: case, spaces, Rs/₹, digit grouping). Inside the
                key's judge band: borderline -> review queue (or the optional judge).
  forbidden     fails if any system statement is >= threshold to a forbidden sentence with the same polarity
                (a negated statement never matches an affirmative one).
  time          each named event is matched to a predicted event (similarity); pass if every |t - expected| <=
                tolerance_sec.
  label         'field': the system statement best matching the field, its label through label_synonyms ==
                expected. 'per_claim': claims aligned (similarity), share correct (partial credit when the key
                says it scores a share), else all must be right.
  identity      must_merge mention pairs (evidence:description) in one system entity: credit = share; any
                must_not_merge pair in one entity -> 0.
  number_range  the device's field value in the system output within [min, max]; otherwise borderline when the
                key gives a partial rule (review), else fail.
Borderline checks are reported as a range: [score with all failing, score with all passing].
"""
from __future__ import annotations

import re

from .align_entities import entity_for, system_mentions
from .common import canon_label, negated, norm, parse_time, ratio, tz_of
from .reviews import Reviews, fingerprint


def statements(rnd, report: dict | None) -> list[tuple[str, str]]:
    """(text, kind) the system asserted: events, claim verdicts, roles, narrative, uncertainties, report text."""
    out = []
    for e in rnd.tl.get("events", []):
        out.append((f"{e.get('content', '')} at {e.get('timestamp') or 'unknown time'}", "event"))
    for c in rnd.tl.get("claims_tested") or []:
        out.append((f"{c.get('claim', '')} — {c.get('status')}", f"claim:{c.get('status')}"))
    for p in rnd.roles.get("people") or []:
        out.append((f"{p.get('primary_alias')} is {p.get('role')}", f"role:{p.get('role')}"))
        out += [(str(r), "role_reason") for r in (p.get("role_reasons") or [])]
    narr = rnd.tl.get("narrative")
    for part in (narr if isinstance(narr, list) else re.split(r"(?<=[.!?])\s+", str(narr or ""))):
        if isinstance(part, str) and len(part) > 15:
            out.append((part, "narrative"))
        elif isinstance(part, dict):
            out.append((str(part.get("text") or part), "narrative"))
    for u in rnd.tl.get("uncertainties") or []:
        out.append((u if isinstance(u, str) else str(u.get("text") or u), "uncertainty"))
    def walk(x):
        if isinstance(x, str) and len(x) >= 25:
            out.append((x, "report"))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(report or {})
    seen, uniq = set(), []
    for t, k in out:
        if t not in seen:
            seen.add(t)
            uniq.append((t, k))
    return uniq


def run(gt, rnd, report, ea, al, sim, cfg: dict, reviews: Reviews, observations: dict | None = None) -> dict | None:
    rub = gt.rubric
    if not rub or not rub.get("total_weight"):
        return None
    tz = tz_of(gt.timezone or "")
    syn = {k: v for k, v in (rub.get("label_synonyms") or gt.label_synonyms or {}).items()}
    sts = statements(rnd, report)
    texts = [t for t, _ in sts]
    sys_ms = system_mentions(rnd.er)
    rc = cfg["rubric"]
    rows = []

    def best(query: str, kinds=None):
        cand = [(t, k) for t, k in sts if not kinds or any(k.startswith(x) for x in kinds)]
        if not cand:
            return 0.0, None, None
        sc = sim.matrix([query], [t for t, _ in cand])[0]
        i = max(range(len(cand)), key=sc.__getitem__)
        return sc[i], cand[i][0], cand[i][1]

    checks = [(t.get("trap_id"), c) for t in rub.get("traps", []) for c in t.get("checks", [])]
    checks += [("must_not_flag", c) for c in rub.get("must_not_flag", [])]
    for trap, c in checks:
        m, w = c["match"], c.get("weight", 0)
        method, credit, borderline, why = m.get("method"), 0.0, False, ""
        if method == "semantic":
            thr = m.get("threshold", rc["semantic_threshold"])
            band = m.get("judge_band") or [thr, thr]
            must = [norm(x) for x in m.get("must_include", [])]
            top = 0.0
            for exp in m.get("expected", []):
                sc = sim.matrix([exp], texts)[0] if texts else []
                for i in sorted(range(len(sc)), key=lambda i: -sc[i]):
                    if sc[i] < band[0]:
                        break
                    if all(x in norm(texts[i]) for x in must):
                        top = max(top, sc[i])
                        if sc[i] >= thr:
                            credit, why = 1.0, texts[i][:160]
                        break
                if credit:
                    break
            if not credit and top >= band[0]:
                fp = fingerprint(c["check_id"], top)
                d = reviews.get("rubric", fp, c["check_id"])
                credit, borderline = (1.0 if d == "pass" else 0.0), d is None
                if d is None:
                    reviews.ask("rubric", fp, c["check_id"], {"must": c.get("system_must"), "best_score": top})
                why = why or f"best similarity {top:.2f} in the judge band"
        elif method == "forbidden":
            thr = m.get("threshold", rc["semantic_threshold"])
            hit = None
            for bad in m.get("forbidden", []):
                sc = sim.matrix([bad], texts)[0] if texts else []
                for i, s in enumerate(sc):
                    if s >= thr and negated(texts[i]) == negated(bad):
                        hit = texts[i][:160]
                        break
                if hit:
                    break
            credit, why = (0.0, f"says: {hit}") if hit else (1.0, "")
        elif method == "time":
            tol, ok, notes = m.get("tolerance_sec", 60), True, []
            for name, expected in (m.get("events") or {}).items():
                q = name.replace("_", " ")
                cands = [(p, sim.pair(q, p.text)) for p in al.preds.values() if p.time]
                p, s = max(cands, key=lambda x: x[1], default=(None, 0))
                exp = parse_time(expected, tz)
                if not p or s < rc["time_event_match"] or not exp:
                    ok = False
                    notes.append(f"{name}: no matching event")
                    continue
                err = abs((p.time - exp).total_seconds())
                ok &= err <= tol
                notes.append(f"{name}: {p.id} off by {err:.0f}s")
            credit, why = (1.0 if ok else 0.0), "; ".join(notes)
        elif method == "label":
            if m.get("per_claim"):
                res = []
                for pc in m["per_claim"]:
                    s, t, k = best(pc["claim"], ["claim:"])
                    got = canon_label(k.split(":", 1)[1], syn) if t and s >= rc["label_match"] else None
                    res.append(got == canon_label(pc["expected"], syn))
                credit = (sum(res) / len(res)) if "score" in m else float(all(res))
                why = f"{sum(res)}/{len(res)} claims right"
            else:
                s, t, k = best(m.get("field", ""), ["claim:", "role:"])
                got = canon_label(k.split(":", 1)[1], syn) if t and s >= rc["label_match"] else None
                credit = float(got == canon_label(m.get("expected"), syn))
                why = f"system label {got!r} ({(t or '')[:80]})"
                if got is None:
                    fp = fingerprint(c["check_id"], t)
                    d = reviews.get("rubric", fp, c["check_id"])
                    credit, borderline = (1.0 if d == "pass" else 0.0), d is None
                    if d is None:
                        reviews.ask("rubric", fp, c["check_id"], {"must": c.get("system_must"), "closest": t})
        elif method == "identity":
            def ent(ref):
                ev, _, desc = ref.partition(":")
                return entity_for(ea, sys_ms, ev.strip() or None, desc.strip(), sim, cfg["entity_alignment"]["min_score"])
            merges = [(ent(a), ent(b)) for a, b in m.get("must_merge", [])]
            bad = [(a, b) for a, b in (tuple(map(ent, p)) for p in m.get("must_not_merge", [])) if a and a == b]
            good = sum(1 for a, b in merges if a and a == b)
            credit = 0.0 if bad else (good / len(merges) if merges else 1.0)
            why = f"{good}/{len(merges)} required merges; {len(bad)} forbidden merges"
        elif method == "number_range":
            vals = []
            for o in (observations or {}).values():
                if m.get("device") in (o.get("device_id"), o.get("entity")) and isinstance(o.get(m.get("field")), (int, float)):
                    vals.append(float(o[m["field"]]))
            if vals:
                v = sorted(vals)[len(vals) // 2]
                credit, why = float(m["min"] <= v <= m["max"]), f"system value {v}"
            if not credit and m.get("partial"):
                fp = fingerprint(c["check_id"], vals)
                d = reviews.get("rubric", fp, c["check_id"])
                if d is None:
                    borderline = True
                    reviews.ask("rubric", fp, c["check_id"], {"must": c.get("system_must"), "partial_rule": m["partial"],
                                                             "values": vals})
                else:
                    credit = m["partial"].get("weight_share", 0.5) if d == "pass" else 0.0
                why = why or "no system value found"
        else:
            why = f"unknown method {method}"
        rows.append({"check_id": c["check_id"], "trap": trap, "method": method, "weight": w,
                     "credit": round(credit, 3), "borderline": borderline, "why": why})
    total = rub["total_weight"]
    got = sum(r["weight"] * r["credit"] for r in rows)
    border = sum(r["weight"] * (1 - r["credit"]) for r in rows if r["borderline"])
    return {"score": ratio(got, total), "score_range": [ratio(got, total), ratio(got + border, total)],
            "points": round(got, 2), "total_weight": total, "borderline": sum(r["borderline"] for r in rows),
            "checks": rows}

