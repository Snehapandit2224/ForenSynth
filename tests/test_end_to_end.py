"""J1: the demonstration bundle runs through every stage with scripted model replies."""
import json

import pytest

from examples.demo_case import build_demo
from forensynth.config import Config, LLMConfig
from forensynth.pipeline import run_bundle, run_interactive


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    bundle = build_demo(root)
    cfg = Config(llm=LLMConfig(provider="scripted", script_path=str(root / "script.json")),
                 asr_backend="scripted", detector="scripted", runs_dir=str(root / "runs"))
    return root, bundle, cfg


def test_full_run(demo):
    root, bundle, cfg = demo
    p = run_bundle(cfg, bundle)
    out = p.out_dir
    for name in ("report.md", "facts.json", "timeline.json", "cards.json", "entities.json", "findings.json",
                 "scene.svg", "trace.json", "run_manifest.json", "questions.json"):
        assert (out / name).is_file(), name
    tl = p.tl
    # the entrance camera is tied to the network-synced log by two shared events: established;
    # the street camera's exit is the only link to the rest: suggested -> unresolved
    status = {o.recorder_id: o.status for o in tl.offsets}
    assert status["terminal"] == "reference"
    assert tl.unresolved and "single shared event" in tl.unresolved_reason
    assert tl.review_questions
    kinds = {f.kind for f in p.cr.findings}
    assert "head_count_mismatch" in kinds              # "two individuals" vs at most 2 seen, one leaving
    assert "unresolved_explanations" in kinds
    # Kamala's statement and call: same person (name + phone), merged
    ent = p.er.mention_entity
    assert ent["S03:Kamala Iyer"] == ent["S04:SPEAKER_00"]
    # the report has no unsupported sentences and never names a guilty party
    assert p.store is not None
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["report"]["unsupported_dropped"] == 0
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "does not decide guilt" in report and "guilty" not in report.lower().replace("does not decide guilt", "")
    assert [d.action for d in p.loop.history][-1] in ("human_review", "finish")


def test_rerun_is_identical(demo):
    root, bundle, cfg = demo
    a = run_bundle(cfg, bundle)
    b = run_bundle(cfg, bundle)
    for name in ("report.md", "timeline.json", "entities.json", "findings.json"):
        assert (a.out_dir / name).read_text(encoding="utf-8") == (b.out_dir / name).read_text(encoding="utf-8"), name


def test_interactive_answer_resolves(demo):
    root, bundle, cfg = demo
    cfg2 = cfg.model_copy(update={"pause_for_review": True})
    asked = []

    def ask(questions):
        asked.append(questions)
        q = next(q for q in questions if q["question_id"] == "Q-explanations")
        return {"question_id": q["question_id"], "option": q["options"][0]["label"], "by": "reviewer",
                "reason": "test"}
    p = run_interactive(cfg2, bundle, ask)
    assert asked
    assert not p.tl.unresolved and p.tl.unresolved_reason == "explanation chosen by a reviewer"
    assert p.answers and p.answers[0]["by"] == "reviewer"
