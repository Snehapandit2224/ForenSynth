"""Metric correctness on hand-made examples whose scores are worked out by hand (in the comments).

    python -m pytest evaluation/tests -q
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import metrics_critique, metrics_er, metrics_events, metrics_reasoning, metrics_temporal  # noqa: E402
from evaluation.align_entities import Unit  # noqa: E402
from evaluation.align_events import EventAlignment, PredEvent  # noqa: E402
from evaluation.common import load_config, parse_time  # noqa: E402
from evaluation.schema import (CausalRelation, Claim, Event, EvidenceRef, GroundTruth, Participant, Person,  # noqa: E402
                               TemporalRelation, TimeSpec)

CFG = load_config()


class Sim:
    """1.0 for identical text, else word overlap: fully predictable."""
    backend = "test"

    def matrix(self, xs, ys):
        def j(a, b):
            if a == b:
                return 1.0
            ta, tb = set(a.lower().split()), set(b.lower().split())
            return len(ta & tb) / len(ta | tb) if ta | tb else 0.0
        return [[j(a, b) for b in ys] for a in xs]

    def pair(self, a, b):
        return self.matrix([a], [b])[0][0]


def pe(pid, text="x", time=None, basis="observed", persons=(), evidence=("E1",), obs=None):
    return PredEvent(pid, text, set(persons), {}, set(evidence), parse_time(time), False, True, basis,
                     {"obs_ids": list(obs or [pid + "o"]), "event_id": pid}, pid + "fp")


def gt_events(n, **kw):
    return [Event(event_id=f"g{i}", description=f"event {i}", **kw) for i in range(1, n + 1)]


# ── entity resolution ───────────────────────────────────────────────────────
def test_pairwise_and_bcubed_on_a_wrong_merge():
    # gold A,A,B all put in one system entity X.
    # pairwise: pairs (1,2) TP, (1,3), (2,3) same sys only -> P = 1/3, R = 1/1, F1 = 0.5
    # B-cubed: P = (2/3 + 2/3 + 1/3) / 3 = 5/9, R = 1
    units = [Unit("A", "X", "E1", "a"), Unit("A", "X", "E2", "a"), Unit("B", "X", "E3", "b")]
    m = metrics_er.evaluate(units, [])
    assert m["pairwise"]["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["pairwise"]["recall"] == 1.0 and m["pairwise"]["f1"] == 0.5
    assert m["bcubed"]["precision"] == pytest.approx(5 / 9, abs=1e-4) and m["bcubed"]["recall"] == 1.0
    assert m["incorrect_merges"] == 1 and m["incorrect_splits"] == 0


def test_missing_mentions_are_counted_not_dropped():
    # gold A,A; the system found only the first: the second is a singleton -> pairwise R = 0, coverage 1/2
    units = [Unit("A", "X", "E1", "a"), Unit("A", None, "E2", "a")]
    m = metrics_er.evaluate(units, [])
    assert m["pairwise"]["recall"] == 0.0 and m["pairwise"]["precision"] is None      # N/A, not 0
    assert m["mention_coverage"] == 0.5 and m["missing_mentions"] == [("A", "E2", "a")]


def test_splits_are_counted():
    units = [Unit("A", "X", "E1", "a"), Unit("A", "Y", "E2", "a"), Unit("A", "Z", "E3", "a")]
    assert metrics_er.evaluate(units, [])["incorrect_splits"] == 2


# ── events ──────────────────────────────────────────────────────────────────
def _alignment():
    # p1-g1 full, p2-g2 partial, p3 duplicate of p1, p4 over-segment of g2, p5 incorrect; g3 missing,
    # g4 under-segmented by p1.
    al = EventAlignment()
    al.preds = {p: pe(p) for p in ("p1", "p2", "p3", "p4", "p5")}
    al.matches = [{"pred": "p1", "gt": "g1", "cls": "full", "score": 0.9, "features": {}},
                  {"pred": "p2", "gt": "g2", "cls": "partial", "score": 0.5, "features": {}}]
    al.duplicates = [{"pred": "p3", "gt": "g1", "of": "p1"}]
    al.over_segments = [{"pred": "p4", "gt": "g2"}]
    al.incorrect, al.missing = ["p5"], ["g3"]
    al.under_segments = [{"pred": "p1", "gt": "g4"}]
    return al


def test_strict_and_relaxed_event_scores():
    # D = 5 - 1 over-segment = 4
    # strict  P = 1/4, R = 1/4, F1 = 0.25
    # relaxed P = (1 + .5)/4 = .375, R = (1 + .5*(1 partial + 1 under-segmented))/4 = .5, F1 = .75/1.75
    gt = GroundTruth(case_id="T", events=gt_events(4))
    m = metrics_events.evaluate(gt, _alignment(), CFG)
    assert m["strict"] == {"precision": 0.25, "recall": 0.25, "f1": 0.25}
    assert m["relaxed"]["precision"] == 0.375 and m["relaxed"]["recall"] == 0.5
    assert m["relaxed"]["f1"] == pytest.approx(0.75 / 1.75, abs=1e-4)
    assert m["duplicate_rate"] == 0.2 and m["over_segmentation_rate"] == 0.2 and m["under_segmentation_rate"] == 0.25


def test_over_segmentation_cannot_raise_precision_or_recall():
    gt = GroundTruth(case_id="T", events=gt_events(4))
    base = metrics_events.evaluate(gt, _alignment(), CFG)
    al = _alignment()
    for i in range(10):                                      # ten more slivers of event g2
        al.preds[f"s{i}"] = pe(f"s{i}")
        al.over_segments.append({"pred": f"s{i}", "gt": "g2"})
    more = metrics_events.evaluate(gt, al, CFG)
    assert more["strict"] == base["strict"] and more["relaxed"]["precision"] == base["relaxed"]["precision"]
    assert more["relaxed"]["recall"] == base["relaxed"]["recall"]


def test_duplicates_lower_precision_and_never_add_coverage():
    gt = GroundTruth(case_id="T", events=gt_events(4))
    al = _alignment()
    al.preds["p6"] = pe("p6")
    al.duplicates.append({"pred": "p6", "gt": "g1", "of": "p1"})
    m = metrics_events.evaluate(gt, al, CFG)
    assert m["strict"]["precision"] == 0.2 and m["strict"]["recall"] == 0.25     # 1/5 ; recall unchanged


def test_unreconstructable_events_leave_the_recall_denominator():
    ev = gt_events(4)
    ev[2].reconstructable = "none"                             # g3 (the missing one) cannot be reconstructed
    m = metrics_events.evaluate(GroundTruth(case_id="T", events=ev), _alignment(), CFG)
    assert m["strict"]["recall"] == pytest.approx(1 / 3, abs=1e-4) and m["counts"]["gt_eligible"] == 3


def test_nothing_to_score_is_na_not_zero():
    m = metrics_events.evaluate(GroundTruth(case_id="T", events=[]), EventAlignment(), CFG)
    assert m["strict"] == {"precision": None, "recall": None, "f1": None}


# ── time ────────────────────────────────────────────────────────────────────
def _temporal_case():
    ev = [Event(event_id="A", description="a", time=TimeSpec(point="2026-01-01T09:00:00", precision_sec=1)),
          Event(event_id="B", description="b", time=TimeSpec(point="2026-01-01T09:05:00", precision_sec=1)),
          Event(event_id="C", description="c", time=TimeSpec(point="2026-01-01T09:10:00", precision_sec=1)),
          Event(event_id="D", description="d", time=TimeSpec(earliest="2026-01-01T09:06:00", latest="2026-01-01T09:20:00"))]
    # the annotator says the evidence cannot order A and B
    return GroundTruth(case_id="T", events=ev, temporal=[TemporalRelation(a="A", b="B", relation="unknowable")])


def test_ground_truth_relations_from_times_annotations_and_closure():
    rel, unknown, implied = metrics_temporal.gold_relations(_temporal_case(), CFG)
    assert rel == {("A", "C"): "before", ("B", "C"): "before", ("A", "D"): "before", ("B", "D"): "before"}
    assert unknown == {("A", "B"): "unknowable", ("C", "D"): "undetermined"}


def test_transitive_relations_are_implied():
    ev = gt_events(3)
    gt = GroundTruth(case_id="T", events=ev, temporal=[TemporalRelation(a="g1", b="g2", relation="before"),
                                                         TemporalRelation(a="g2", b="g3", relation="before")])
    rel, _, implied = metrics_temporal.gold_relations(gt, CFG)
    assert rel[("g1", "g3")] == "before" and implied == 1


def test_ordering_accuracy_recall_and_relation_precision():
    # matched: A->pa, B->pb, C->pc; D unmatched. System edges: pa<pb (on the unknowable pair: a false positive),
    # pa<pc (correct), pc<pb (says C before B: wrong).
    # establishable matched pairs: A-C (correct), B-C (wrong) -> ordering accuracy 1/2; all establishable: 4 -> 1/4
    # asserted 3 (A-B, A-C, B-C), correct 1 -> P = 1/3, R = 1/2, F1 = 0.4
    gt = _temporal_case()
    al = EventAlignment()
    al.preds = {"pa": pe("pa", time="2026-01-01T09:00:30"), "pb": pe("pb", time="2026-01-01T09:05:00"),
                "pc": pe("pc", time="2026-01-01T09:09:00")}
    al.pred_of_gt = {"A": "pa", "B": "pb", "C": "pc"}
    tl = {"timeline_graph": {"edges": [{"source": "pa", "target": "pb", "relation": "BEFORE"},
                                       {"source": "pa", "target": "pc", "relation": "BEFORE"},
                                       {"source": "pc", "target": "pb", "relation": "BEFORE"}]}, "events": []}
    m = metrics_temporal.evaluate(gt, al, tl, CFG)
    assert m["ordering_accuracy"] == 0.5 and m["end_to_end_recall"] == 0.25
    assert m["relations"]["precision"] == pytest.approx(1 / 3, abs=1e-4) and m["relations"]["recall"] == 0.5
    assert m["relations"]["f1"] == 0.4
    assert m["unsupported_definite_assertions"] == [{"a": "A", "b": "B", "gold": "unknowable", "pred": "before"}]
    assert {(w["a"], w["b"], w["pred"]) for w in m["incorrect_relations"]} == {("B", "C", "after")}
    # timestamps: errors 30 s, 0 s, 60 s -> MAE 30; within 5 s 1/3, 30 s 2/3, 60 s 3/3
    assert m["mae_sec"] == 30.0
    assert [m["accuracy_within"][k]["accuracy"] for k in ("5s", "30s", "60s", "300s")] == [
        pytest.approx(1 / 3, abs=1e-4), pytest.approx(2 / 3, abs=1e-4), 1.0, 1.0]


def test_a_missing_relation_between_matched_events_is_incorrect():
    gt = _temporal_case()
    al = EventAlignment()
    al.preds = {"pa": pe("pa"), "pc": pe("pc")}
    al.pred_of_gt = {"A": "pa", "C": "pc"}
    m = metrics_temporal.evaluate(gt, al, {"timeline_graph": {"edges": []}, "events": []}, CFG)
    assert m["ordering_accuracy"] == 0.0 and m["incorrect_relations"][0]["pred"] == "no relation"


def test_display_order_alone_asserts_nothing():
    gt = _temporal_case()
    al = EventAlignment()
    al.preds = {"pa": pe("pa"), "pc": pe("pc")}
    al.pred_of_gt = {"A": "pa", "C": "pc"}
    tl = {"timeline_graph": {"edges": []}, "events": [{"event_id": "pa"}, {"event_id": "pc"}]}   # listed in order
    assert metrics_temporal.evaluate(gt, al, tl, CFG)["relations"]["predicted"] == 0


def test_tolerances_finer_than_the_ground_truth_are_na():
    ev = [Event(event_id="A", description="a", time=TimeSpec(point="2026-01-01T09:00", precision_sec=60))]
    al = EventAlignment()
    al.preds = {"pa": pe("pa", time="2026-01-01T09:00:20")}
    al.pred_of_gt = {"A": "pa"}
    m = metrics_temporal.evaluate(GroundTruth(case_id="T", events=ev), al, {"timeline_graph": {"edges": []}}, CFG)
    assert m["accuracy_within"]["5s"]["accuracy"] is None and m["accuracy_within"]["60s"]["accuracy"] == 1.0


def test_temporal_iou_for_durations():
    from evaluation.schema import Duration
    ev = [Event(event_id="A", description="a", duration=Duration(start="2026-01-01T09:00:00", end="2026-01-01T09:10:00"))]
    al = EventAlignment()
    p = pe("pa")
    p.raw["duration"] = {"start": "2026-01-01T09:05:00", "end": "2026-01-01T09:15:00"}
    al.preds, al.pred_of_gt = {"pa": p}, {"A": "pa"}
    m = metrics_temporal.evaluate(GroundTruth(case_id="T", events=ev), al, {"timeline_graph": {"edges": []}}, CFG)
    assert m["temporal_iou"] == pytest.approx(5 / 15, abs=1e-4)          # 5 min overlap / 15 min union


# ── claims, causal ──────────────────────────────────────────────────────────
def test_claim_macro_f1_and_contradiction_detection():
    # gold [supported, contradicted, contradicted]; system [supported, supported, contradicted]
    # supported: P 1/2 R 1 F1 2/3; contradicted: P 1 R 1/2 F1 2/3 -> macro 2/3
    # contradiction detection: tp 1, predicted 1, gold 2 -> P 1, R .5, F1 2/3
    gt = GroundTruth(case_id="T", claims=[Claim(claim_id=f"c{i}", text=f"claim number {i}", labels=[l])
                                          for i, l in enumerate(["supported", "contradicted", "contradicted"], 1)])
    tl = {"claims_tested": [{"claim": f"claim number {i}", "status": s}
                            for i, s in enumerate(["supported", "supported", "contradicted"], 1)]}
    m = metrics_reasoning.claims(gt, tl, Sim(), CFG)
    assert m["overall"]["macro_f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["contradiction"]["precision"] == 1.0 and m["contradiction"]["recall"] == 0.5
    assert m["overall"]["classes"]["contradicted"]["support"] == 2


def test_a_claim_group_without_any_verdict_is_na():
    gt = GroundTruth(case_id="T", claims=[Claim(claim_id="s1", text="a statement", group="statements", labels=["supported"])])
    m = metrics_reasoning.claims(gt, {"claims_tested": []}, Sim(), CFG)
    assert m["groups"]["statements"]["macro_f1"] is None and m["overall"] is None


def test_causal_direction_and_kind():
    # gold A->B causes, B->C enables; plain precedence is not causal. System: pa->pb causes (right), pc->pb (wrong
    # direction). Direction: tp 1, predicted 2, gold 2 -> 0.5 each. Kind: tp 1 -> 0.5.
    gt = GroundTruth(case_id="T", events=gt_events(3), causal=[CausalRelation(source="g1", target="g2", kind="causes"),
                                                               CausalRelation(source="g2", target="g3", kind="enables")])
    al = EventAlignment()
    al.gt_of_pred = {"pa": "g1", "pb": "g2", "pc": "g3"}
    tl = {"causal_links": [{"source": "pa", "target": "pb", "kind": "causes"}, {"source": "pc", "target": "pb", "kind": "enables"}]}
    m = metrics_reasoning.causal(gt, al, tl, CFG)
    assert m["direction"]["f1"] == 0.5 and m["kind"]["f1"] == 0.5


# ── critique ────────────────────────────────────────────────────────────────
def test_correction_new_errors_and_preservation():
    # round 1 errors {a,b,c}, correct {x,y}; round 2 errors {c,d}, correct {x,z}; the Critique flagged a and c.
    # corrected all: {a,b}/3; flagged: {a}/{a,c} = 1/2; new: {d}; preservation: {x}/{x,y} = 1/2
    ch = metrics_critique.round_change({"a", "b", "c"}, {"x", "y"}, {"c", "d"}, {"x", "z"}, {"a", "c"})
    assert ch["correction_rate_all"] == pytest.approx(2 / 3, abs=1e-4)
    assert ch["correction_rate_flagged"] == 0.5 and ch["new_errors"] == 1 and ch["preservation"] == 0.5
