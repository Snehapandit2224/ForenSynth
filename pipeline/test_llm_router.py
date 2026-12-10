"""
Quota-aware routing (agents/llm_router.py) and the cache (agents/llm_client.py CachedLLM) with MOCKED providers:
no API key, no network, no quota used. Covers the ledger, Gemini and Groq answers, 429 per minute vs per day, 503,
401, 404, malformed JSON, fallback, zero-cost and local-only modes, the Critique's family rule, and batches with
missing, duplicate and stray items.

    python -m pytest pipeline/test_llm_router.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402

import llm_client as LC  # noqa: E402
import llm_router as R  # noqa: E402


# ── fakes ────────────────────────────────────────────────────────────────────

class HTTPError(Exception):
    def __init__(self, code, msg, retry_after=None):
        super().__init__(msg)
        self.code = self.status_code = code
        self.response = NS(headers={"retry-after": str(retry_after)} if retry_after is not None else {})


class FakeGemini:
    """google-genai shaped: client.models.generate_content(...) -> .text, .usage_metadata.total_token_count."""
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        step = self.script.pop(0) if self.script else {"ok": True}
        if isinstance(step, Exception):
            raise step
        text = step if isinstance(step, str) else json.dumps(step)
        return NS(text=text, usage_metadata=NS(total_token_count=120))


class FakeGroq:
    """groq shaped: client.chat.completions.create(...) -> .choices[0].message.content, .usage.total_tokens."""
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = NS(completions=self)

    def create(self, **kw):
        self.calls.append(kw)
        step = self.script.pop(0) if self.script else {"ok": True}
        if isinstance(step, Exception):
            raise step
        text = step if isinstance(step, str) else json.dumps(step)
        return NS(choices=[NS(message=NS(content=text))], usage=NS(total_tokens=200))


class FakeLocal:
    available = True

    def __init__(self, answer=None):
        self.answer, self.calls = answer or {"local": True}, 0

    def ask(self, system, user, max_tokens=0, schema=None):
        self.calls += 1
        return self.answer


REG = {
    "safety_margin": 0.2,
    "models": {
        "g-lite": {"provider": "gemini", "family": "google-gemini", "free": True, "rpm": 10, "rpd": 100, "tpm": None,
                   "tpd": None, "quota_group": "g-lite", "context": 100000, "max_output": 8000, "reasoning": "low",
                   "day_reset": "pacific_midnight"},
        "g-big": {"provider": "gemini", "family": "google-gemini", "free": True, "rpm": None, "rpd": None,
                  "quota_group": "g-big", "context": 100000, "max_output": 8000, "day_reset": "pacific_midnight"},
        "oss-120": {"provider": "groq", "family": "openai-gpt-oss", "free": True, "rpm": 30, "rpd": 1000, "tpm": 8000,
                    "tpd": 200000, "quota_group": "oss-120", "context": 131072, "max_output": 8000,
                    "day_reset": "rolling_24h", "reserve_max_tokens": True},
        "oss-20": {"provider": "groq", "family": "openai-gpt-oss", "free": True, "rpm": 30, "rpd": 1000, "tpm": 8000,
                   "tpd": 200000, "quota_group": "oss-20", "context": 131072, "max_output": 8000,
                   "day_reset": "rolling_24h", "reserve_max_tokens": True},
        "paid": {"provider": "groq", "family": "other", "free": False, "quota_group": "paid", "context": 131072},
        "ollama:llama": {"provider": "ollama", "family": "meta-llama", "free": True, "local": True,
                         "quota_group": "local", "context": 8192, "max_output": 4096},
        "ollama:qwen": {"provider": "ollama", "family": "alibaba-qwen", "free": True, "local": True,
                        "quota_group": "local", "context": 8192, "max_output": 4096},
    },
    "routes": {"timeline": ["g-lite", "ollama:qwen"],
               "critique": ["g-lite", "oss-120", "oss-20", "ollama:llama"],
               "paid_route": ["paid", "g-lite"],
               "escalation": ["g-big"]},
    "critique_independent_of": ["timeline", "escalation"],
    "escalation_max_calls": 2,
}


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def env(tmp_path):
    clock, slept = Clock(), []

    def sleep(s):
        slept.append(s)
        clock.t += s
    reg = R.ModelRegistry(data=json.loads(json.dumps(REG)))
    led = R.QuotaLedger(tmp_path / "ledger.json", registry=reg, clock=clock, sleep=sleep)
    return NS(reg=reg, led=led, clock=clock, sleep=sleep, slept=slept, path=tmp_path / "ledger.json")


def router(env, agent, clients, models=None):
    models = models or env.reg.route(agent)[0]
    return R.Router(agent, models, env.reg, env.led, clients, env.sleep)


# ── errors ───────────────────────────────────────────────────────────────────

def test_errors_are_told_apart():
    assert isinstance(R.classify(429, "Rate limit reached on tokens per minute (TPM)"), R.MinuteLimit)
    assert isinstance(R.classify(429, "Rate limit reached on requests per day (RPD)"), R.DayLimit)
    assert isinstance(R.classify(429, "RESOURCE_EXHAUSTED: quota PerDay exceeded"), R.DayLimit)
    assert isinstance(R.classify(503, "UNAVAILABLE: model overloaded"), R.Unavailable)
    assert isinstance(R.classify(401, "invalid API key"), R.BadKey)
    assert isinstance(R.classify(404, "model not found"), R.UnknownModel)
    assert isinstance(R.classify(400, "context length exceeded"), R.TooLong)
    assert R.classify(429, "x", retry_after=7).retry_after == 7


# ── registry and ledger ──────────────────────────────────────────────────────

def test_limits_keep_the_safety_margin(env):
    assert env.reg.limit("oss-120", "rpm") == 24 and env.reg.limit("oss-120", "tpd") == 160000
    assert env.reg.limit("g-big", "rpm") is None                      # unknown: not enforced by us


def test_the_ledger_counts_per_minute_and_per_day_and_survives_a_restart(env):
    for _ in range(8):                                                # g-lite: 10 rpm -> 8 with the margin
        assert env.led.check("g-lite", 10)[0] == "ok"
        env.led.record("g-lite", 10, "timeline")
    state, wait = env.led.check("g-lite", 10)
    assert state == "wait" and 0 < wait <= 60
    again = R.QuotaLedger(env.path, registry=env.reg, clock=env.clock)         # a new process reads the same file
    assert again.usage("g-lite")["rpm"] == 8
    env.clock.t += 61
    assert again.check("g-lite", 10)[0] == "ok"
    again.mark_exhausted("g-lite")
    assert again.check("g-lite", 10)[0] == "day"


def test_groq_tokens_per_minute_count_prompt_and_max_tokens(env):
    env.led.record("oss-120", 6000, "critique")                       # 8000 tpm -> 6400 with the margin
    assert env.led.check("oss-120", 1000)[0] == "wait"
    assert env.led.check("oss-120", 300)[0] == "ok"


def test_one_request_may_use_a_whole_empty_minute_but_never_more_than_the_providers(env):
    # 8000 tpm -> 6400 with the margin: a 7800-token request waits for an empty minute; it is not "used up"
    assert env.led.check("oss-120", 7800)[0] == "ok"
    env.led.record("oss-120", 500, "audio")
    state, wait = env.led.check("oss-120", 7800)
    assert state == "wait" and 0 < wait <= 60
    env.clock.t += 61
    assert env.led.check("oss-120", 7800)[0] == "ok"
    assert env.led.check("oss-120", 8001)[0] == "day"              # bigger than the provider's minute: never fits


def test_ledger_off_records_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_QUOTA_LEDGER", "off")
    R.record_usage("oss-120", 100, "text")                            # never raises, writes nothing
    assert not list(tmp_path.iterdir())


# ── providers through the router ─────────────────────────────────────────────

def test_gemini_answer_records_tokens_and_the_model(env):
    g = FakeGemini([{"answer": 1}])
    r = router(env, "timeline", {"g-lite": g, "ollama:qwen": FakeLocal()})
    assert r.ask("sys", "user", 500, {"type": "object"}) == {"answer": 1}
    assert r.last_used["model"] == "g-lite" and r.last_used["fallback_from"] is None
    assert env.led.usage("g-lite")["rpd"] == 1 and env.led.usage("g-lite")["tpd"] == 120


def test_groq_answer_and_reasoning_effort(env):
    q = FakeGroq([{"v": 2}])
    r = router(env, "x", {"oss-120": q}, models=["oss-120"])
    assert r.ask("sys", "user", 500) == {"v": 2}
    assert q.calls[0]["response_format"] == {"type": "json_object"} and q.calls[0]["max_tokens"] <= 6400


def test_429_per_minute_waits_and_asks_the_same_model_again(env):
    g = FakeGemini([HTTPError(429, "Rate limit per minute", retry_after=5), {"ok": 1}])
    r = router(env, "timeline", {"g-lite": g, "ollama:qwen": FakeLocal()})
    assert r.ask("s", "u") == {"ok": 1} and r.last_used["model"] == "g-lite" and 5 in env.slept


def test_429_per_day_falls_back_and_the_model_stays_off_until_reset(env):
    g, local = FakeGemini([HTTPError(429, "Quota exceeded: requests per day")]), FakeLocal({"from": "local"})
    r = router(env, "timeline", {"g-lite": g, "ollama:qwen": local})
    assert r.ask("s", "u") == {"from": "local"}
    assert r.last_used == {**r.last_used, "model": "ollama:qwen", "fallback_from": "g-lite"}
    assert env.led.check("g-lite", 0)[0] == "day" and "g-lite" not in r.usable()
    r2 = router(env, "timeline", {"g-lite": FakeGemini([]), "ollama:qwen": local})   # next run, same day
    assert r2.model == "ollama:qwen"


def test_503_backs_off_a_bounded_number_of_times_then_falls_back(env):
    g = FakeGemini([HTTPError(503, "UNAVAILABLE")] * 5)
    r = router(env, "timeline", {"g-lite": g, "ollama:qwen": FakeLocal()})
    assert r.ask("s", "u") == {"local": True}
    assert len(g.calls) == R.MAX_UNAVAILABLE_RETRIES and "g-lite" in r.down


def test_a_refused_key_or_unknown_model_is_not_asked_again(env):
    for err in (HTTPError(401, "invalid API key"), HTTPError(404, "model not found")):
        g = FakeGemini([err, {"never": 1}])
        r = router(env, "timeline", {"g-lite": g, "ollama:qwen": FakeLocal()})
        assert r.ask("s", "u") == {"local": True} and r.ask("s", "u") == {"local": True}
        assert len(g.calls) == 1 and "g-lite" in r.down


def test_malformed_json_is_asked_once_more_then_the_next_model(env):
    g = FakeGemini(["not json", {"fixed": 1}])
    r = router(env, "timeline", {"g-lite": g, "ollama:qwen": FakeLocal()})
    assert r.ask("s", "u") == {"fixed": 1}
    g2 = FakeGemini(["nope", "still nope"])
    r2 = router(env, "timeline", {"g-lite": g2, "ollama:qwen": FakeLocal()})
    assert r2.ask("s", "u") == {"local": True} and len(g2.calls) == 2


def test_critique_falls_back_through_its_own_family_and_never_to_a_generators(env):
    models, dropped = env.reg.route("critique")
    assert models == ["oss-120", "oss-20", "ollama:llama"]                  # g-lite: the Timeline's family
    assert any("same family" in d for d in dropped)
    q1, q2 = FakeGroq([HTTPError(429, "requests per day (RPD)")]), FakeGroq([{"verdict": "holds"}])
    r = router(env, "critique", {"oss-120": q1, "oss-20": q2, "ollama:qwen": FakeLocal()})
    assert r.ask("s", "u") == {"verdict": "holds"} and r.last_used["model"] == "oss-20"


def test_zero_cost_and_local_only_modes(env):
    assert env.reg.route("paid_route", zero_cost=True)[0] == ["g-lite"]
    assert env.reg.route("paid_route", zero_cost=False)[0] == ["paid", "g-lite"]
    assert env.reg.route("timeline", local_only=True)[0] == ["ollama:qwen"]
    assert env.reg.route("critique", local_only=True)[0] == ["ollama:llama"]


def test_a_prompt_too_big_for_a_model_goes_to_the_next(env):
    local = FakeLocal()
    r = router(env, "timeline", {"g-lite": FakeGemini([{"g": 1}]), "ollama:qwen": local}, models=["ollama:qwen", "g-lite"])
    assert r.ask("s", "x " * 40000) == {"g": 1} and local.calls == 0


def test_no_model_left_is_no_answer_not_an_error(env):
    r = router(env, "timeline", {"g-lite": FakeGemini([HTTPError(401, "bad key")]),
                                 "ollama:qwen": NS(available=False)})
    assert r.ask("s", "u") is None and r.last_used["model"] is None


# ── which client an agent gets ───────────────────────────────────────────────

def test_local_mode_is_the_old_behaviour(monkeypatch):
    monkeypatch.setenv("LLM_ROUTING", "local")
    assert isinstance(R.make_llm("timeline", "qwen3.5:9b"), LC.OllamaJSON)
    assert R.make_escalation() is None


def test_cloud_mode_without_keys_falls_back_to_local(monkeypatch, env):
    monkeypatch.setenv("LLM_ROUTING", "cloud")
    r = R.make_llm("timeline", registry=env.reg, clients={"ollama:qwen": FakeLocal()}, ledger_=env.led)
    assert isinstance(r, R.Router) and r.model == "ollama:qwen"             # no GEMINI_API_KEY: Gemini unavailable
    monkeypatch.setenv("LLM_LOCAL_ONLY", "1")
    assert isinstance(R.make_llm("timeline", "qwen3.5:9b"), LC.OllamaJSON)


def test_escalation_needs_cloud_mode_and_the_flag_and_is_bounded(monkeypatch, env):
    monkeypatch.setenv("LLM_ROUTING", "cloud")
    assert R.make_escalation(env.reg, {"g-big": FakeGemini([])}, env.led) is None
    monkeypatch.setenv("LLM_ESCALATE", "1")
    esc = R.make_escalation(env.reg, {"g-big": FakeGemini([{"a": 1}] * 5)}, env.led, env.sleep)
    assert esc.max_calls == 2 and esc.ask("s", "u") == {"a": 1}
    esc.ask("s", "u")
    assert esc.ask("s", "u") is None


# ── the cache, and batches ───────────────────────────────────────────────────

class Batcher:
    """Answers {"items": [...]} from a list of scripted replies (functions of the ids asked)."""
    available, model = True, "fake-model"

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def ask(self, system, user, max_tokens=0, schema=None):
        ids = [line.split()[1] for line in user.splitlines() if line.startswith("ITEM ")]
        self.asked.append(ids)
        reply = self.replies.pop(0) if self.replies else (lambda ids: [{"id": i, "v": 1} for i in ids])
        return {"items": reply(ids)}


def _render(header, items):
    return header + "\n" + "\n".join(f"ITEM {i}\n{t}" for i, t in items.items())


ITEM_FMT = {"type": "object", "properties": {"id": {"type": "string"}, "v": {"type": "integer"}}, "required": ["id", "v"]}


def _ok(i, a):
    return [] if a.get("v") == 1 else ["v must be 1"]


def test_a_batch_retries_only_the_missing_duplicate_and_wrong_items(tmp_path):
    first = lambda ids: [{"id": "a", "v": 1}, {"id": "b", "v": 1}, {"id": "b", "v": 1},     # b twice
                         {"id": "c", "v": 2}, {"id": "zz", "v": 1}]                          # c wrong, d missing, zz stray
    llm = Batcher(first)
    c = LC.CachedLLM(llm, tmp_path / "cache.json", agent="t")
    failed = c.ask_items("sys", "HEAD", {i: f"text {i}" for i in "abcd"}, _render, ITEM_FMT, _ok, batch_size=4)
    assert failed == {} and llm.asked == [["a", "b", "c", "d"], ["b", "c", "d"]]
    assert c.models_used == {"fake-model": 4}


def test_a_batch_item_that_keeps_failing_is_reported_not_guessed(tmp_path):
    bad = lambda ids: [{"id": i, "v": 2 if i == "b" else 1} for i in ids]
    c = LC.CachedLLM(Batcher(bad, bad), tmp_path / "c.json", agent="t")
    failed = c.ask_items("sys", "", {"a": "x", "b": "y"}, _render, ITEM_FMT, _ok, batch_size=4, retries=1)
    assert list(failed) == ["b"]


def test_cached_items_are_not_asked_again_and_a_changed_item_is(tmp_path):
    llm = Batcher()
    c = LC.CachedLLM(llm, tmp_path / "c.json", agent="t")
    c.ask_items("sys", "", {"a": "x", "b": "y", "c": "z"}, _render, ITEM_FMT, _ok, batch_size=2)
    assert llm.asked == [["a", "b"], ["c"]]
    c2 = LC.CachedLLM(llm, tmp_path / "c.json", agent="t")
    c2.ask_items("sys", "", {"a": "x", "b": "CHANGED", "c": "z"}, _render, ITEM_FMT, _ok, batch_size=2)
    assert llm.asked[2:] == [["b"]] and c2.cached == 2


def test_the_cache_key_holds_the_model_and_the_schema(tmp_path):
    c = LC.CachedLLM(Batcher(), None, agent="t")
    assert c.key("s", "u", {"a": 1}) != c.key("s", "u", {"a": 2})
    assert c.key("s", "u", None, "m1") != c.key("s", "u", None, "m2")


def test_no_model_means_every_item_is_reported_unasked(tmp_path):
    c = LC.CachedLLM(None, None, agent="t")
    failed = c.ask_items("s", "", {"a": "x"}, _render, ITEM_FMT, _ok)
    assert "a" in failed and "not asked" in failed["a"][0]
