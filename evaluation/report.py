"""Write an evaluation: the full JSON, a Markdown summary, CSV tables (pandas) and figures (Matplotlib)."""
from __future__ import annotations

import json
from pathlib import Path


def fmt(x, pct=False) -> str:
    if x is None:
        return "N/A"
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def summary(rep: dict) -> str:
    m, f = rep["meta"], rep["final"]
    ev, tp, er, gr = f["events"], f["temporal"], f["er"], f["grounding"]
    cl, ro, ca, un, ee = f["claims"], f["roles"], f["causal"], f["uncertainty"], f["event_entity"]
    c = ev["counts"]
    L = [f"# Evaluation — {m['case_id']}",
         "",
         f"Kept round {rep['kept_round']} of {len(rep['rounds'])} · {m['case_type']} · ground truth "
         f"{m['ground_truth'].get('key')}" + (f" + {m['ground_truth']['overlay']}" if m['ground_truth'].get('overlay') else " (no overlay)") +
         f" · config {m['config_version']} ({m['config_hash']}) · similarity {m['similarity']} · judge {m['judge'] or 'off'}"
         f" · external API calls {m['external_api_calls']}",
         ""]
    if m["warnings"]:
        L += [f"> {w}" for w in m["warnings"]] + [""]
    L += ["## Events",
          "| | Precision | Recall | F1 |", "|---|---|---|---|",
          f"| strict | {fmt(ev['strict']['precision'])} | {fmt(ev['strict']['recall'])} | {fmt(ev['strict']['f1'])} |",
          f"| relaxed (partial = {ev['relaxed']['partial_credit']}) | {fmt(ev['relaxed']['precision'])} | {fmt(ev['relaxed']['recall'])} | {fmt(ev['relaxed']['f1'])} |",
          "",
          f"Matched {c['full']} full, {c['partial']} partial · missing {c['missing']} · incorrect {c['incorrect']} · "
          f"unsupported {c['unsupported']} (rate {fmt(ev['unsupported_rate'])}) · duplicates {c['duplicates']} "
          f"(rate {fmt(ev['duplicate_rate'])}) · over-segments {c['over_segments']} · under-segmented {c['under_segments']} · "
          f"to review {c['ambiguous']} · recall over all case facts {fmt(ev['recall_all_facts']['strict'])}",
          f"Missing: {', '.join(ev['lists']['missing']) or 'none'}",
          "",
          "## Time",
          f"Ordering accuracy {fmt(tp['ordering_accuracy'])} ({tp['pairs']['establishable_matched']} matched pairs) · "
          f"end-to-end recall {fmt(tp['end_to_end_recall'])} ({tp['pairs']['establishable']} establishable, "
          f"{tp['pairs']['implied_by_transitivity']} implied, {tp['pairs']['unknowable']} unknowable, "
          f"{tp['pairs']['undetermined_excluded']} undetermined excluded)",
          f"Relations P {fmt(tp['relations']['precision'])} R {fmt(tp['relations']['recall'])} F1 {fmt(tp['relations']['f1'])} · "
          + " · ".join(f"{k} F1 {fmt(v['f1'])}" for k, v in tp["relations_by_type"].items()),
          f"MAE {fmt(tp['mae_sec'])} s · median {fmt(tp['median_error_sec'])} s · "
          + " · ".join(f"≤{k} {fmt(v['accuracy'])} (n={v['events']})" for k, v in tp["accuracy_within"].items())
          + f" · temporal IoU {fmt(tp['temporal_iou'])}",
          f"Incorrect relations: {len(tp['incorrect_relations'])} · unsupported definite orders: {len(tp['unsupported_definite_assertions'])}",
          "",
          "## Entities",
          f"Pairwise F1 {fmt((er['pairwise'] or {}).get('f1'))} · B-cubed F1 {fmt((er['bcubed'] or {}).get('f1'))} · "
          f"incorrect merges {er['incorrect_merges']} · incorrect splits {er['incorrect_splits']} · mention coverage "
          f"{fmt(er['mention_coverage'])} ({er['mentions_found']}/{er['mentions']})",
          f"Event-entity association F1 {fmt(ee['persons']['f1'])} · with roles {fmt(ee['persons_with_roles']['f1'])} · "
          f"exact {fmt(ee['accuracy'])}",
          "",
          "## Evidence and reasoning",
          f"Citations: exist {fmt(gr['existence_rate'])} · correct {fmt(gr['correctness_rate'])} · vs ground truth P "
          f"{fmt(gr['citation_vs_gold'].get('precision'))} R {fmt(gr['citation_vs_gold'].get('recall'))}",
          f"Grounding deterministic {fmt(gr['grounding_deterministic'])} · semantic {fmt(gr['grounding_semantic'])} "
          f"({gr['semantic_reviewed']} reviewed) · unsupported conclusions {fmt(gr['unsupported_conclusion_rate'])} · "
          f"allegations presented as observed {len(gr['allegations_as_established'])}",
          f"Claims macro-F1 {fmt((cl['overall'] or {}).get('macro_f1'))} · contradiction detection F1 "
          f"{fmt((cl['contradiction'] or {}).get('f1'))} · "
          + " · ".join(f"{g}: {fmt(v.get('macro_f1'))}" for g, v in cl["groups"].items()),
          f"Roles macro-F1 {fmt(ro.get('macro_f1'))} · causal F1 direction {fmt((ca.get('direction') or {}).get('f1'))} "
          f"kind {fmt((ca.get('kind') or {}).get('f1'))} · uncertainty accuracy {fmt(un['accuracy'])} "
          f"(coverage {fmt(un['coverage'])}, over-abstention {fmt(un['over_abstention_rate'])})",
          "",
          "## Critique and Showrunner"]
    cr = rep["critique"]
    for r in cr["rounds"]:
        d = r["detection"]
        L.append(f"Round {r['round']}: {r['findings']} findings ({r['findings_mapped']} mapped) · detection P "
                 f"{fmt(d['precision'])} R {fmt(d['recall'])} · errors {r['errors']} · correct {r['correct']}")
    for ch in cr["changes"]:
        L.append(f"Round {ch['from_round']}→{ch['to_round']}: corrected {fmt(ch['correction_rate_all'])} of all errors, "
                 f"{fmt(ch['correction_rate_flagged'])} of flagged · new errors {ch['new_errors']} · preservation "
                 f"{fmt(ch['preservation'])} · Δ event F1 {fmt(ch['delta']['event_f1_relaxed'])} · Δ ordering "
                 f"{fmt(ch['delta']['ordering_accuracy'])} · Δ grounding {fmt(ch['delta']['grounding'])}")
    L += [f"Reruns {cr['reruns']} · kept round {cr['kept_round']} · best by ground truth {cr['best_round_by_event_f1']} · "
          f"stop: {cr['stop_reason']}", ""]
    effi = rep["efficiency"]["total"]
    tok = effi["tokens"] or {}
    L += ["## Cost",
          f"Calls {effi['calls']} · cache hits {effi['cache_hits']} · failed answers {effi['failed_answers']} · tokens "
          f"{fmt(tok.get('total') if tok else None)} (in {fmt(tok.get('input') if tok else None)}, reasoning "
          f"{fmt(tok.get('reasoning') if tok else None)}, out {fmt(tok.get('output') if tok else None)}) · wall time "
          f"{fmt(effi['wall_time_sec'])} s · rounds {rep['efficiency']['correction_rounds']}", ""]
    if rep["rubric"]:
        rb = rep["rubric"]
        L += ["## Key rubric", f"{rb['points']} / {rb['total_weight']} = {fmt(rb['score'])} "
              f"(range {fmt(rb['score_range'][0])}–{fmt(rb['score_range'][1])}, {rb['borderline']} borderline)", ""]
    rv = rep["reviews"]
    L += ["## Review", f"Applied decisions {rv['applied']} · stale (not applied) {len(rv['stale'])} · queued for review {rv['queued']}"]
    return "\n".join(L) + "\n"


def write(rep: dict, out_dir: str, reviews=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    case = rep["meta"]["case_id"]
    paths = {"json": out / f"{case}_eval.json", "markdown": out / f"{case}_eval.md"}
    paths["json"].write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    paths["markdown"].write_text(summary(rep), encoding="utf-8")
    if reviews is not None:
        q = reviews.write_queue(str(out / f"{case}_review_queue.json"))
        if q:
            paths["review_queue"] = Path(q)
    try:
        import pandas as pd
        f = rep["final"]
        pd.DataFrame([{"pred": p, "gt": g, "score": s, "class": "full"} for p, g, s in f["events"]["lists"]["full"]] +
                     [{"pred": p, "gt": g, "score": s, "class": "partial"} for p, g, s in f["events"]["lists"]["partial"]]
                     ).to_csv(out / f"{case}_event_matches.csv", index=False)
        pd.DataFrame(f["temporal"]["incorrect_relations"]).to_csv(out / f"{case}_temporal_errors.csv", index=False)
        pd.DataFrame([{"round": r["round"], "event_f1_strict": r["events"]["strict"]["f1"],
                       "event_f1_relaxed": r["events"]["relaxed"]["f1"], "ordering": r["temporal"]["ordering_accuracy"],
                       "er_f1": (r["er"]["pairwise"] or {}).get("f1"), "grounding": r["grounding"]["grounding_deterministic"],
                       "claims_macro_f1": (r["claims"]["overall"] or {}).get("macro_f1")} for r in rep["rounds"]]
                     ).to_csv(out / f"{case}_rounds.csv", index=False)
        paths["csv"] = out
    except Exception as exc:                 # tables are a convenience; the JSON is the record
        paths["csv_error"] = str(exc)
    try:
        paths["figures"] = figures(rep, out)
    except Exception as exc:
        paths["figure_error"] = str(exc)
    try:
        from .pdf import write_pdf
        paths["pdf"] = write_pdf(rep, out / f"{case}_eval.pdf", paths.get("figures"))
    except Exception as exc:
        paths["pdf_error"] = str(exc)
    return {k: str(v) for k, v in paths.items()}


def figures(rep: dict, out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    case = rep["meta"]["case_id"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    rs = rep["rounds"]
    x = [r["round"] for r in rs]
    for label, get in (("event F1 (relaxed)", lambda r: r["events"]["relaxed"]["f1"]),
                       ("ordering accuracy", lambda r: r["temporal"]["ordering_accuracy"]),
                       ("grounding", lambda r: r["grounding"]["grounding_deterministic"]),
                       ("ER pairwise F1", lambda r: (r["er"]["pairwise"] or {}).get("f1"))):
        y = [get(r) for r in rs]
        if any(v is not None for v in y):
            axes[0].plot(x, [v if v is not None else float("nan") for v in y], marker="o", label=label)
    axes[0].axvline(rep["kept_round"], ls="--", c="grey", lw=0.8)
    axes[0].set(title="Per round (dashed: kept)", xlabel="round", ylim=(0, 1.05), xticks=x)
    axes[0].legend(fontsize=7)
    c = rep["final"]["events"]["counts"]
    names = ["full", "partial", "missing", "incorrect", "unsupported", "duplicates", "over_segments"]
    axes[1].bar(names, [c[n] for n in names], color="#4a6fa5")
    axes[1].set_title("Events (kept round)")
    axes[1].tick_params(axis="x", rotation=40, labelsize=7)
    acc = rep["final"]["temporal"]["accuracy_within"]
    tol = [k for k, v in acc.items() if v["accuracy"] is not None]
    axes[2].plot(tol, [acc[k]["accuracy"] for k in tol], marker="o")
    axes[2].set(title="Timestamp accuracy within tolerance", ylim=(0, 1.05))
    fig.tight_layout()
    path = out / f"{case}_eval.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def headline(rep: dict) -> list[dict]:
    """The main figures as [{metric, value}] (None = N/A), for the dashboard and quick reading."""
    f = rep["final"]
    g = lambda *path: _dig(f, path)
    rb = rep.get("rubric")
    rows = [
        ("Event F1 (strict)", g("events", "strict", "f1")), ("Event F1 (relaxed)", g("events", "relaxed", "f1")),
        ("Event precision (strict)", g("events", "strict", "precision")), ("Event recall (strict)", g("events", "strict", "recall")),
        ("Unsupported event rate", g("events", "unsupported_rate")), ("Duplicate event rate", g("events", "duplicate_rate")),
        ("Temporal ordering accuracy", g("temporal", "ordering_accuracy")),
        ("End-to-end temporal recall", g("temporal", "end_to_end_recall")),
        ("Temporal relation F1", g("temporal", "relations", "f1")), ("Timestamp MAE (s)", g("temporal", "mae_sec")),
        ("ER pairwise F1", g("er", "pairwise", "f1")), ("ER B-cubed F1", g("er", "bcubed", "f1")),
        ("Incorrect merges", g("er", "incorrect_merges")), ("Incorrect splits", g("er", "incorrect_splits")),
        ("Event-entity F1 (with roles)", g("event_entity", "persons_with_roles", "f1")),
        ("Claim verification macro-F1", g("claims", "overall", "macro_f1")),
        ("Contradiction detection F1", g("claims", "contradiction", "f1")), ("Role macro-F1", g("roles", "macro_f1")),
        ("Causal F1 (direction)", g("causal", "direction", "f1")),
        ("Evidence grounding (deterministic)", g("grounding", "grounding_deterministic")),
        ("Citation correctness", g("grounding", "correctness_rate")),
        ("Unsupported conclusion rate", g("grounding", "unsupported_conclusion_rate")),
        ("Uncertainty handling accuracy", g("uncertainty", "accuracy")),
        ("Kept round / rounds", f"{rep['kept_round']} / {len(rep['rounds'])}"),
    ]
    if rb:
        rows.append(("Key rubric score", rb["score"]))
        rows.append(("Key rubric range (borderline)", f"{fmt(rb['score_range'][0])}–{fmt(rb['score_range'][1])}"))
    return [{"metric": m, "value": v} for m, v in rows]


def _dig(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d
