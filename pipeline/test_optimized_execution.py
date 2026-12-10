"""
Credential pools and failover, execution profiles, the Critique's token work (claim sweep, token-bounded batches,
items settled by code, targeted story windows) and the quota plan. Mocked: no model, no network, no key.

    python -m pytest pipeline/test_optimized_execution.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import critique_checks as K  # noqa: E402
import critique_llm_agent as C  # noqa: E402
import execution_profile as EP  # noqa: E402
import llm_client as LC  # noqa: E402
import llm_router as R  # noqa: E402
import quota_plan as QP  # noqa: E402
from test_llm_router import REG, Clock, FakeGroq, HTTPError  # noqa: E402

# ── credential pools ─────────────────────────────────────────────────────────

POOLED = json.loads(json.dumps(REG))
POOLED["credentials"] = {"critique": {"groq": ["CRIT_KEY", "CRIT_BACKUP_KEY"]}}
POOLED["projects"] = {"CRIT_KEY": "org-a", "CRIT_BACKUP_KEY": "org-b"}
POOLED["routes"]["critique"] = ["oss-120"]


@pytest.fixture
def penv(tmp_path, monkeypatch):
    monkeypatch.setenv("CRIT_KEY", "k-primary")
    monkeypatch.setenv("CRIT_BACKUP_KEY", "k-backup")
    clock, slept = Clock(), []

    def sleep(s):
        slept.append(s)
        clock.t += s
    reg = R.ModelRegistry(data=json.loads(json.dumps(POOLED)))
    led = R.QuotaLedger(tmp_path / "ledger.json", registry=reg, clock=clock, sleep=sleep)
    return NS(reg=reg, led=led, sleep=sleep, slept=slept, path=tmp_path / "ledger.json")


def _router(penv, primary, backup):
    return R.Router("critique", ["oss-120"], penv.reg, penv.led,
                    {"oss-120": primary, "oss-120@CRIT_BACKUP_KEY": backup}, penv.sleep)


def test_two_pools_are_two_quota_groups(penv):
    assert penv.reg.key_envs("critique", "groq") == ["CRIT_KEY", "CRIT_BACKUP_KEY"]
    assert penv.reg.quota_group("oss-120", "critique", "CRIT_KEY") == "org-a|oss-120"
    assert penv.reg.quota_group("oss-120", "critique", "CRIT_BACKUP_KEY") == "org-b|oss-120"


def test_an_unset_backup_is_no_pool(penv, monkeypatch):
    monkeypatch.delenv("CRIT_BACKUP_KEY")
    assert penv.reg.key_envs("critique", "groq") == ["CRIT_KEY"]


def test_an_outage_moves_the_same_question_to_the_backup(penv):
    down = [HTTPError(503, "service unavailable")] * 3
    primary, backup = FakeGroq(down), FakeGroq([{"verdict": "holds"}])
    r = _router(penv, primary, backup)
    assert r.ask("s", "u", schema=None) == {"verdict": "holds"}
    assert r.last_used["credential_pool"] == "org-b" and r.last_used["pool_failover_from"] == "org-a"
    assert len(backup.calls) == 1
    data = json.loads(penv.path.read_text())
    assert "org-b|oss-120" in data and len(data["org-b|oss-120"]["events"]) == 1
    # the pool stays down for the run: the next question goes straight to the backup
    assert r.ask("s", "u2", schema=None) == {"ok": True} and len(primary.calls) == 3


def test_a_refused_key_moves_to_the_backup(penv):
    primary, backup = FakeGroq([HTTPError(401, "invalid api key")]), FakeGroq([{"a": 1}])
    r = _router(penv, primary, backup)
    assert r.ask("s", "u") == {"a": 1} and r.last_used["credential_pool"] == "org-b"


def test_a_daily_limit_never_moves_to_the_backup(penv):
    primary = FakeGroq([HTTPError(429, "rate limit reached: tokens per day (TPD)")])
    backup = FakeGroq([{"never": True}])
    r = _router(penv, primary, backup)
    assert r.ask("s", "u") is None
    assert backup.calls == []                                  # quota is not an outage: no account switch


def test_a_full_ledger_day_never_moves_to_the_backup(penv):
    penv.led.mark_exhausted("oss-120", agent="critique", pool="CRIT_KEY")
    backup = FakeGroq([{"never": True}])
    r = _router(penv, FakeGroq([]), backup)
    assert r.ask("s", "u") is None and backup.calls == []
    assert r.available is False


def _day_failover(penv):
    penv.reg.data["daily_limit_failover"] = {"critique": True}


def test_with_daily_failover_a_provider_daily_limit_moves_to_the_backup(penv):
    _day_failover(penv)
    primary = FakeGroq([HTTPError(429, "rate limit reached: tokens per day (TPD)")])
    backup = FakeGroq([{"verdict": "holds"}, {"verdict": "fails"}])
    r = _router(penv, primary, backup)
    assert r.ask("s", "u") == {"verdict": "holds"}
    assert r.last_used["credential_pool"] == "org-b" and r.last_used["pool_failover_from"] == "org-a"
    assert r.ask("s", "u2") == {"verdict": "fails"} and len(primary.calls) == 1     # the full account is not asked again


def test_with_daily_failover_a_full_ledger_day_goes_straight_to_the_backup(penv):
    _day_failover(penv)
    penv.led.mark_exhausted("oss-120", agent="critique", pool="CRIT_KEY")
    primary, backup = FakeGroq([{"never": True}]), FakeGroq([{"ok": 1}])
    r = _router(penv, primary, backup)
    assert r.available is True
    assert r.ask("s", "u") == {"ok": 1} and primary.calls == []


def test_with_daily_failover_both_days_full_stops(penv):
    _day_failover(penv)
    penv.led.mark_exhausted("oss-120", agent="critique", pool="CRIT_KEY")
    penv.led.mark_exhausted("oss-120", agent="critique", pool="CRIT_BACKUP_KEY")
    r = _router(penv, FakeGroq([{"never": True}]), FakeGroq([{"never": True}]))
    assert r.available is False and r.ask("s", "u") is None


def test_daily_failover_is_only_for_the_agents_named(penv):
    penv.reg.data["daily_limit_failover"] = {"er": True}
    primary = FakeGroq([HTTPError(429, "rate limit reached: tokens per day (TPD)")])
    backup = FakeGroq([{"never": True}])
    assert _router(penv, primary, backup).ask("s", "u") is None and backup.calls == []


def test_with_daily_failover_a_minute_limit_still_waits_on_the_same_pool(penv):
    _day_failover(penv)
    primary = FakeGroq([HTTPError(429, "rate limit: tokens per minute", retry_after=5), {"ok": 1}])
    backup = FakeGroq([{"never": True}])
    assert _router(penv, primary, backup).ask("s", "u") == {"ok": 1} and backup.calls == []


def test_the_real_config_lets_only_the_critique_use_its_backup_for_the_day():
    cfg = json.loads((_root / "config" / "llm_models.json").read_text(encoding="utf-8"))
    on = {k for k, v in cfg["daily_limit_failover"].items() if not k.startswith("_") and v}
    assert on == {"critique"}


def test_a_minute_limit_waits_on_the_same_pool(penv):
    primary = FakeGroq([HTTPError(429, "rate limit: tokens per minute", retry_after=5), {"ok": 1}])
    backup = FakeGroq([{"never": True}])
    r = _router(penv, primary, backup)
    assert r.ask("s", "u") == {"ok": 1} and backup.calls == [] and penv.slept


def test_cached_answers_survive_a_failover_and_record_the_pool(penv, tmp_path):
    down = [HTTPError(503, "unavailable")] * 3
    r = _router(penv, FakeGroq(down), FakeGroq([{"v": 1}]))
    cache = LC.CachedLLM(r, tmp_path / "c.json", agent="critique")
    assert cache.ask("s", "u", {"type": "object"}) == {"v": 1}
    meta = json.loads((tmp_path / "c.json").read_text())["_meta"]
    entry = next(iter(meta.values()))
    assert entry["credential_pool"] == "org-b" and entry["pool_failover_from"] == "org-a"
    assert "k-backup" not in (tmp_path / "c.json").read_text() and "k-primary" not in (tmp_path / "c.json").read_text()
    # asked again (a resumed run): from the cache, no call at all
    again = LC.CachedLLM(_router(penv, FakeGroq([]), FakeGroq([])), tmp_path / "c.json", agent="critique")
    assert again.ask("s", "u", {"type": "object"}) == {"v": 1} and again.calls == 0


def test_provider_usage_detail_is_recorded(penv):
    class WithUsage(FakeGroq):
        def create(self, **kw):
            r = super().create(**kw)
            r.usage = NS(total_tokens=900, prompt_tokens=500, completion_tokens=400,
                         completion_tokens_details=NS(reasoning_tokens=250), prompt_tokens_details=NS(cached_tokens=100))
            return r
    r = _router(penv, WithUsage([{"ok": 1}]), FakeGroq([]))
    r.ask("s", "u")
    ev = json.loads(penv.path.read_text())["org-a|oss-120"]["events"][0]
    assert ev[1] == 900 and ev[3] == {"input": 500, "output": 400, "reasoning": 250, "cached": 100, "total": 900}


def test_pinning_keeps_only_the_preferred_model(monkeypatch):
    monkeypatch.setenv("LLM_ROUTING", "cloud")
    monkeypatch.setenv("LLM_PIN_PREFERRED", "1")
    monkeypatch.setenv("GROQ_CRITIQUE_API_KEY", "x")
    r = R.make_llm("critique", clients={"openai/gpt-oss-120b": FakeGroq([])})
    assert r.order == ["openai/gpt-oss-120b"]


# ── execution profiles ───────────────────────────────────────────────────────

def test_profiles_exist_and_baseline_is_unbatched():
    p = EP.profiles()
    assert set(p) >= {"baseline", "optimized"}
    assert all(v in ("1", "0") for v in p["baseline"].values())
    assert int(p["optimized"]["FORENSYNTH_CRITIQUE_BATCH"]) > 1 and p["optimized"]["FORENSYNTH_CRITIQUE_TARGETED"] == "1"


def test_the_shell_wins_and_the_profile_beats_env_file_values(monkeypatch):
    monkeypatch.setattr(EP, "_SHELL", {"FORENSYNTH_ROLE_BATCH"})
    monkeypatch.setenv("FORENSYNTH_ROLE_BATCH", "7")          # exported in the shell
    monkeypatch.setenv("FORENSYNTH_CLAIM_BATCH", "1")         # as if from .env
    got = EP.apply("optimized")
    assert got["settings"]["FORENSYNTH_ROLE_BATCH"] == "7" and "FORENSYNTH_ROLE_BATCH" in got["from_shell"]
    assert got["settings"]["FORENSYNTH_CLAIM_BATCH"] == "4" and "FORENSYNTH_CLAIM_BATCH" in got["replaced_env_file"]
    EP.apply("baseline")


# ── the Critique's token work ────────────────────────────────────────────────

def test_batches_are_bounded_by_tokens_and_count():
    items = {f"Q{i}": "x" * 3000 for i in range(5)}            # ~1000 tokens each (chars / 3)
    chunks = C.token_chunks(items, fixed=500, max_count=3, budget=2600)
    assert [len(c) for c in chunks] == [2, 2, 1]
    assert C.token_chunks({"big": "x" * 30000}, 500, 3, 2600) == [{"big": "x" * 30000}]   # too big: alone


import test_critique as TC  # noqa: E402


def test_the_sweep_replaces_the_index_in_each_claim_question():
    llm = TC.Script()
    TC._run(llm)
    claims = [u for a, u in llm.users if a == "claim"]
    sweeps = [u for a, u in llm.users if a == "sweep"]
    assert sweeps and all("INDEX OF THE CASE" in u for u in sweeps)
    assert claims and all("INDEX OF THE CASE" not in u for u in claims)
    assert all("OTHER EVENTS" in u for u in claims)


def test_a_failed_sweep_falls_back_to_the_index():
    class NoSweep(TC.Script):
        def ask(self, system, user, max_tokens=0, schema=None):
            if system == C.SWEEP_PROMPT:
                self.users.append(("sweep", user))
                return {"links": []}                          # missing every claim: refused twice
            return super().ask(system, user, max_tokens, schema)
    llm = NoSweep()
    TC._run(llm)
    claims = [u for a, u in llm.users if a == "claim"]
    assert claims and all("INDEX OF THE CASE" in u for u in claims)


def test_items_the_code_already_settled_are_not_asked():
    findings = [{"finding_id": K.stable_id("fir_only", "C1"), "checked_by": "code",
                 "fix": {"disputes": [{"about": "claim", "claim_id": "C1"}]}},
                {"finding_id": K.stable_id("backwards", ["O1"], ["O2"]), "checked_by": "code",
                 "fix": {"disputes": [{"about": "cause", "obs": ["O1"], "obs_b": ["O2"]}]}},
                {"finding_id": "F-claim-x", "checked_by": "llm", "fix": {"disputes": [{"about": "claim", "claim_id": "C2"}]}}]
    assert C.settled_by_code(findings, None) == {K.stable_id("claim", "C1"), K.stable_id("cause", ["O1"], ["O2"])}


def test_targeted_rounds_skip_unchanged_story_windows_and_carry_held(monkeypatch):
    monkeypatch.setattr(C, "CRITIQUE_TARGETED", True)
    llm = TC.Script()
    first = TC._run(llm)
    assert first["story_fingerprints"]
    asked_before = sum(1 for a, _ in llm.users if a == "story")
    llm2 = TC.Script()
    second = TC._run(llm2, previous=[first])
    assert sum(1 for a, _ in llm2.users if a == "story") == 0 < asked_before
    assert all(h.get("carried_over") for h in second["held"]) and len(second["held"]) >= len(first["held"]) > 0


# ── the quota plan ───────────────────────────────────────────────────────────

def test_a_missing_trail_is_unavailable_not_zero():
    p = QP.plan(case="NO_SUCH_CASE", profile="baseline", rounds=1)
    audio = next(r for r in p["rows"] if r["agent"] == "audio")
    assert audio.get("unavailable") and "not zero" in audio["unavailable"]


def test_every_figure_says_where_it_comes_from():
    p = QP.plan(case="NO_SUCH_CASE", profile="optimized", rounds=2, overrides={"fir": 6, "text": 8, "audio": 0})
    for r in p["rows"]:
        if r.get("unavailable"):
            continue
        for k in ("calls", "input", "output", "reasoning", "retries", "rounds"):
            assert any(r["sources"][k].startswith(x) for x in
                       ("measured", "offline", "historical", "assumed", "given", "unavailable", "first pass",
                        "baseline", "local")), (r["agent"], k, r["sources"][k])
        s = r["scenarios"]
        assert s["optimistic"]["total"] <= s["expected"]["total"] <= s["worst"]["total"]


def test_batching_saves_requests_more_than_tokens():
    base = QP.plan(case="NO_SUCH_CASE", profile="baseline", rounds=1, overrides={"roles": 30})
    opt = QP.plan(case="NO_SUCH_CASE", profile="optimized", rounds=1, overrides={"roles": 30})
    b = next(r for r in base["rows"] if r["agent"] == "roles")["scenarios"]["expected"]
    o = next(r for r in opt["rows"] if r["agent"] == "roles")["scenarios"]["expected"]
    assert o["requests"] < b["requests"] * 0.5
    assert o["total"] > b["total"] * 0.7                        # tokens fall far less than requests


def test_a_backup_pool_is_failover_only_in_the_plan(monkeypatch):
    monkeypatch.setenv("GROQ_CRITIQUE_API_KEY", "x")
    monkeypatch.setenv("GROQ_CRITIQUE_BACKUP_API_KEY", "y")
    p = QP.plan(case="NO_SUCH_CASE", profile="optimized", rounds=1, overrides={"critique": 30})
    g = next(v for k, v in p["pools"].items() if k.startswith("groq-critique-2|"))
    assert g["failover_only"] == ["groq-critique-backup|openai/gpt-oss-120b"]
    assert not any(k.startswith("groq-critique-backup|") for k in p["pools"])     # never counted as capacity


# ── the best round ───────────────────────────────────────────────────────────

def test_a_round_checked_less_never_looks_better():
    import showrunner_v2 as S
    full = {"findings": [{"severity": "warning"}], "not_checked": []}
    starved = {"findings": [], "not_checked": [{"id": "Q-1"}, {"id": "Q-2"}]}       # quota ran out mid-round
    rounds = [{"round": 1, "score": S.round_score(full, [])}, {"round": 2, "score": S.round_score(starved, [])}]
    assert S.best_round(rounds)["round"] == 1
    assert "2 not checked" in S.score_text(rounds[1]["score"])
