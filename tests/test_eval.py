"""Evaluation harness, locked test log and every ablation switch end to end (on the demo)."""
import pytest

from examples.demo_case import build_demo
from forensynth.config import ABLATION_SWITCHES, Config, LLMConfig
from forensynth.eval import metrics
from forensynth.eval.harness import ablate, evaluate_run, run_split
from forensynth.pipeline import run_bundle


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("evaldemo")
    bundle = build_demo(root)
    cfg = Config(llm=LLMConfig(provider="scripted", script_path=str(root / "script.json")),
                 asr_backend="scripted", detector="scripted", runs_dir=str(root / "runs"))
    return root, bundle, cfg


def test_metrics_units():
    key = {"people": {"a": {"mentions": ["S1:x", "S2:y"]}, "b": {"mentions": ["S3:z"]}},
           "identity_links": [{"a": "S1:x", "b": "S2:y", "same": True}, {"a": "S1:x", "b": "S3:z", "same": "undetermined"}]}
    perfect = {"S1:x": "e1", "S2:y": "e1", "S3:z": "e2"}
    assert metrics.b_cubed(perfect, key)["f1"] == 1.0
    over = {"S1:x": "e1", "S2:y": "e1", "S3:z": "e1"}
    scores = metrics.identity_links_scores(over, [], key)
    assert scores["overclaims"] == 1 and scores["correct"] == 1
    assert metrics.identity_links_scores(perfect, [], key)["justified_abstentions"] == 1


def test_evaluate_demo_run(demo):
    root, bundle, cfg = demo
    res = evaluate_run(run_bundle(cfg, bundle).out_dir, root / "key.json")
    assert res["events"]["recall"] > 0
    assert res["identity_links"]["justified_abstentions"] == 1          # P2 vs Kamala: not merged
    assert res["offsets"]["dvr_street"]["covered"] is True              # -30 s inside the reported range
    assert "unresolved_explanations" in res["findings"]["caught"]
    assert res["report"]["unsupported_dropped"] == 0


def test_locked_test_runs_once(demo):
    root, bundle, cfg = demo
    cases = [{"bundle": str(bundle), "key": str(root / "key.json")}]
    run_split(cfg, cases, "test")
    with pytest.raises(PermissionError):
        run_split(cfg, cases, "test")
    assert run_split(cfg, cases, "test", reason="bug fix in the scorer, documented")


def test_every_ablation_switch_runs(demo):
    root, bundle, cfg = demo
    table = ablate(cfg, bundle, root / "key.json")
    assert set(table) == {"all_on"} | {f"{s}_off" for s in ABLATION_SWITCHES}
    assert table["solver_off"]["unresolved"] is False                   # raw times: no explanations to weigh
    assert table["modality.video_off"]["offsets"]["dvr_street"]["status"] == "absent"
