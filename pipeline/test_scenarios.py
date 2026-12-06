"""
Phase 4: the neutral multi-domain scenario set (scenarios/) and an offline end-to-end run. No model, no network:
the end-to-end run goes through pipeline/offline_run.py, which blocks every outbound connection.

    python -m pytest pipeline/test_scenarios.py
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents"), str(_root / "scenarios"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_scenarios as B  # noqa: E402
import evidence_manifest as M  # noqa: E402
import score_scenarios as SC  # noqa: E402

SCN = _root / "scenarios"
CASES = sorted(B.SCENARIOS)


def test_there_are_several_domains_and_time_zones():
    assert len(CASES) >= 4
    assert len({B.SCENARIOS[c]["timezone"] for c in CASES}) >= 3


def test_every_manifest_is_valid_and_matches_its_files():
    for c in CASES:
        folder = SCN / c
        data = json.loads((folder / "case_manifest.json").read_text(encoding="utf-8"))
        errors, _ = M.check_manifest(data, folder, hashes=True)
        assert not errors, (c, errors)
        assert sum(e["modality"] == "fir" for e in data["evidence"]) == 1


def test_the_files_on_disk_are_what_the_builder_writes():
    for c in CASES:
        for rel, text in B.SCENARIOS[c]["files"].items():
            assert (SCN / c / rel).read_text(encoding="utf-8") == text, (c, rel)


def test_answer_keys_are_outside_the_cases_and_read_by_no_agent():
    for c in CASES:
        assert not list((SCN / c).rglob("*answer*")), c
        manifest = (SCN / c / "case_manifest.json").read_text(encoding="utf-8")
        assert "answer" not in manifest.lower()
        assert (SCN / "answer_keys" / f"{c}_answer_key.json").exists()
    for folder in ("agents", "pipeline"):
        for p in (_root / folder).rglob("*.py"):
            if p.name.startswith("test_"):
                continue
            assert "scenarios/answer_keys" not in p.read_text(encoding="utf-8", errors="ignore").replace("\\", "/"), p


# nothing from the test case's domain: the scenarios test general behaviour, not one case
TEST_CASE_WORDS = re.compile(r"(?i)\b(?:atm|cassette|skimm\w*|cashlink|indiranagar|bengaluru|deccan|journal)\b")


def test_scenarios_hold_nothing_from_the_test_case():
    for c in CASES:
        for rel, text in B.SCENARIOS[c]["files"].items():
            assert not TEST_CASE_WORDS.search(text), (c, rel, TEST_CASE_WORDS.search(text).group(0))


def test_each_scenario_lists_the_traps_it_exercises():
    for c in CASES:
        key = B.SCENARIOS[c]["answer_key"]
        assert key["traps"] and key["claims"] and key["roles"] and key["key_events_in_order"]
        assert all(set(v) <= {"supported", "contradicted", "not_tested", "unresolved"} for v in key["claims"].values())


def test_the_scorer_matches_claims_and_roles_by_words():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        (out / "timelines").mkdir()
        (out / "roles").mkdir()
        (out / "timelines" / "SCN_PARCEL_timeline_V1.json").write_text(json.dumps({"claims_tested": [
            {"claim": "The driver Kevin Doyle kept the parcel.", "status": "contradicted"},
            {"claim": "The parcel was marked as delivered at 14:12.", "status": "unresolved"}]}), encoding="utf-8")
        (out / "roles" / "SCN_PARCEL_roles_round1.json").write_text(json.dumps({"people": [
            {"primary_alias": "Hannah Price", "roles": ["witness"]}]}), encoding="utf-8")
        res = SC.score("SCN_PARCEL", out)
    v = {r["key"]: r["verdict"] for r in res["rows"]}
    assert v["Kevin Doyle kept the parcel"] == "matched"
    assert v["the parcel was marked delivered at 14:12"] == "wrong"
    assert v["Hannah Price"] == "matched" and v["Amara Nwosu"] == "missing"


def test_offline_end_to_end_run_completes_without_network():
    with tempfile.TemporaryDirectory() as d:
        cmd = [sys.executable, str(_root / "pipeline" / "offline_run.py"), "--case", "SCN_PARCEL",
               "--manifest", str(SCN / "SCN_PARCEL" / "case_manifest.json"), "--no-llm", "--output", d,
               "--db", str(Path(d) / "f.db"), "--skip-report", "--skip-eval"]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(_root))
        log = run.stdout + run.stderr
        assert run.returncode == 0, log[-2000:]
        assert "NetworkBlocked" not in log
        for sub in ("er", "timelines", "roles", "critiques", "showrunner"):
            assert list((Path(d) / sub).glob("SCN_PARCEL_*.json")), sub
        tl = json.loads((Path(d) / "timelines" / "SCN_PARCEL_timeline_V1.json").read_text(encoding="utf-8"))
        for field in ("placements", "claim_retrieval", "informant_statements"):
            assert field in tl
        assert not re.search(r"gsk_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_\-]{20,}", log)     # no key in the log
