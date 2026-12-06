"""
Phase 1 (infrastructure), mocked: per-agent keys and quota groups by project, the configured limits, Gemini without
temperature, Groq strict schemas, truncated answers, answer budgets, the GPU guard on the Ollama fallback, made-up
citations, cache keys with settings and the cache switch, adaptive batches, the video agent's single key, and no key
in any message. No API key, no network.

    python -m pytest pipeline/test_llm_phase1.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "pipeline"), str(_root / "agents" / "field_agents" / "video_agent"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402

import llm_client as LC  # noqa: E402
import llm_router as R  # noqa: E402
from test_llm_router import REG, Clock, FakeGemini, FakeGroq, FakeLocal, HTTPError  # noqa: E402


@pytest.fixture
def env(tmp_path):
    clock, slept = Clock(), []

    def sleep(s):
        slept.append(s)
        clock.t += s
    data = json.loads(json.dumps(REG))
    data["credentials"] = {"timeline": {"gemini": "GEMINI_TIMELINE_API_KEY"}, "er": {"gemini": "GEMINI_ER_API_KEY"},
                           "critique": {"groq": "GROQ_CRITIQUE_API_KEY"}}
    data["shared_keys"] = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
    data["projects"] = {"GEMINI_TIMELINE_API_KEY": "gemini-shared", "GEMINI_ER_API_KEY": "gemini-shared"}
    data["models"]["g-lite"].update(answer_budget=8000, thinking_level="low", temperature=None)
    data["models"]["oss-120"].update(strict_schema=True, temperature=0.0, reasoning_effort="medium")
    reg = R.ModelRegistry(data=data)
    led = R.QuotaLedger(tmp_path / "ledger.json", registry=reg, clock=clock, sleep=sleep)
    return NS(reg=reg, led=led, clock=clock, sleep=sleep, slept=slept, data=data, tmp=tmp_path)


def router(env, agent, clients, models):
    return R.Router(agent, models, env.reg, env.led, clients, env.sleep)


# ── the configured limits and routes ─────────────────────────────────────────

def test_the_configured_limits_and_the_video_only_model():
    reg = R.ModelRegistry()
    m = reg.models
    assert (m["gemini-3.5-flash-lite"]["rpm"], m["gemini-3.5-flash-lite"]["rpd"]) == (15, 500)
    assert (m["gemini-3.8-flash"]["rpm"], m["gemini-3.8-flash"]["rpd"]) == (5, 20)
    assert (m["openai/gpt-oss-120b"]["rpm"], m["openai/gpt-oss-120b"]["rpd"]) == (30, 1000)
    assert not any("gemini-3.8-flash" in (r or []) for r in reg.routes.values() if isinstance(r, list))
    assert reg.route("escalation")[0] == []
    for agent, provider, name in [("case_brief", "gemini", "GEMINI_BRIEF_API_KEY"), ("er", "gemini", "GEMINI_ER_API_KEY"),
                                  ("timeline", "gemini", "GEMINI_TIMELINE_API_KEY"), ("roles", "gemini", "GEMINI_ROLES_API_KEY"),
                                  ("video", "gemini", "GEMINI_VIDEO_API_KEY"), ("fir", "groq", "GROQ_FIR_API_KEY"),
                                  ("text", "groq", "GROQ_TEXT_API_KEY"), ("audio", "groq", "GROQ_AUDIO_API_KEY"),
                                  ("critique", "groq", "GROQ_CRITIQUE_API_KEY")]:
        got = reg.credentials[agent][provider]
        assert (got if isinstance(got, str) else got[0]) == name          # the primary first (a list adds backups)
    assert reg.credentials["critique"]["groq"] == ["GROQ_CRITIQUE_API_KEY", "GROQ_CRITIQUE_BACKUP_API_KEY"]
    assert reg.projects["GROQ_CRITIQUE_BACKUP_API_KEY"] != reg.projects["GROQ_CRITIQUE_API_KEY"]


def test_escalation_is_off_even_with_the_flag(monkeypatch):
    monkeypatch.setenv("LLM_ROUTING", "cloud")
    monkeypatch.setenv("LLM_ESCALATE", "1")
    assert R.make_escalation() is None


# ── keys and quota groups ────────────────────────────────────────────────────

def test_each_agent_uses_its_own_key_else_the_shared_one(env, monkeypatch):
    assert env.reg.key_env("timeline", "gemini") == "GEMINI_TIMELINE_API_KEY"          # nothing set: its own name
    monkeypatch.setenv("GEMINI_API_KEY", "shared-test")
    assert env.reg.key_env("timeline", "gemini") == "GEMINI_API_KEY"
    monkeypatch.setenv("GEMINI_TIMELINE_API_KEY", "own-test")
    assert env.reg.key_env("timeline", "gemini") == "GEMINI_TIMELINE_API_KEY"


def test_keys_of_one_project_share_one_quota_and_of_two_projects_do_not(env, monkeypatch):
    monkeypatch.setenv("GEMINI_TIMELINE_API_KEY", "a")
    monkeypatch.setenv("GEMINI_ER_API_KEY", "b")
    assert env.reg.quota_group("g-lite", "timeline") == env.reg.quota_group("g-lite", "er")     # one project: shared
    for _ in range(8):                                                   # g-lite: 10 rpm -> 8 with the margin
        env.led.record("g-lite", 10, "timeline")
    assert env.led.check("g-lite", 10, "er")[0] == "wait"                # the ER's key shares the Timeline's minute
    monkeypatch.setenv("LLM_KEY_PROJECTS", "GEMINI_ER_API_KEY=gemini-project-b")
    reg2 = R.ModelRegistry(data=env.data)
    led2 = R.QuotaLedger(env.tmp / "ledger.json", registry=reg2, clock=env.clock)
    assert reg2.quota_group("g-lite", "er") != reg2.quota_group("g-lite", "timeline")
    assert led2.check("g-lite", 10, "er")[0] == "ok"                     # its own project: its own quota
    assert reg2.quota_group("ollama:llama", "er") == "local"


def test_a_model_may_keep_its_own_safety_margin(env):
    env.data["models"]["g-lite"]["safety_margin"] = 0.0
    assert R.ModelRegistry(data=env.data).limit("g-lite", "rpm") == 10


# ── the provider requests ────────────────────────────────────────────────────

def test_gemini_gets_no_temperature_and_its_thinking_level_and_budget(env):
    g = FakeGemini([{"a": 1}])
    r = router(env, "timeline", {"g-lite": g}, ["g-lite"])
    assert r.ask("s", "u", 2500, {"type": "object"}) == {"a": 1}
    _, _, config = g.calls[0]
    text = repr(config)
    assert "temperature" not in text and "low" in text.lower()
    assert getattr(config, "max_output_tokens", None) == 8000 or "8000" in text   # raised to the answer budget


def test_groq_uses_a_strict_schema_where_supported():
    schema = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["a", "b"]}, "note": {"type": "string"},
                                               "items": {"type": "array", "items": {"type": "object",
                                                         "properties": {"x": {"type": "string"}}, "required": ["x"]}}},
              "required": ["verdict", "items"]}
    s = R.strict_schema(schema)
    assert s["additionalProperties"] is False and s["required"] == ["verdict", "note", "items"]
    assert s["properties"]["note"]["type"] == ["string", "null"]                 # optional: may be null
    assert s["properties"]["items"]["items"]["additionalProperties"] is False
    q = FakeGroq([{"verdict": "a", "note": None, "items": []}])
    c = R.GroqChatJSON("oss-120", client=q, settings={"strict_schema": True, "temperature": 0.0, "reasoning_effort": "medium"})
    c.call("sys", "user", 1000, schema)
    rf = q.calls[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert q.calls[0]["temperature"] == 0.0 and q.calls[0]["reasoning_effort"] == "medium"


def test_groq_json_mode_asks_for_json_in_the_prompt():
    q = FakeGroq([{"ok": 1}])
    R.GroqChatJSON("m", client=q, settings={}).call("Decide.", "data", 1000, None)
    assert q.calls[0]["response_format"] == {"type": "json_object"}
    assert "json" in q.calls[0]["messages"][0]["content"].lower()


class _Cut:
    """An answer cut off at the output limit, then a whole one."""
    def __init__(self, provider):
        self.provider, self.calls = provider, []
        self.models = self
        self.chat = NS(completions=self)

    def generate_content(self, model, contents, config):
        self.calls.append(config)
        if len(self.calls) == 1:
            return NS(text='{"a": ', usage_metadata=NS(total_token_count=8000), candidates=[NS(finish_reason="MAX_TOKENS")])
        return NS(text='{"a": 1}', usage_metadata=NS(total_token_count=900), candidates=[NS(finish_reason="STOP")])

    def create(self, **kw):
        self.calls.append(kw)
        fin = "length" if len(self.calls) == 1 else "stop"
        return NS(choices=[NS(message=NS(content='{"a": 1}' if fin == "stop" else '{"a"'), finish_reason=fin)],
                  usage=NS(total_tokens=3000))


def test_a_cut_off_answer_is_asked_again_with_a_bigger_budget_and_its_tokens_count(env):
    cut = _Cut("gemini")
    env.data["models"]["g-lite"]["answer_budget"] = 4000
    reg = R.ModelRegistry(data=env.data)
    r = R.Router("timeline", ["g-lite"], reg, env.led, {"g-lite": cut}, env.sleep)
    assert r.ask("s", "u", 1000) == {"a": 1}
    assert len(cut.calls) == 2
    assert env.led.usage("g-lite", "timeline")["tpd"] == 8000 + 900                  # the cut-off one counted too
    q = _Cut("groq")
    r2 = router(env, "critique", {"oss-120": q}, ["oss-120"])
    assert r2.ask("s", "u", 1000) == {"a": 1} and q.calls[1]["max_tokens"] > q.calls[0]["max_tokens"]


def test_groq_budget_is_what_the_minute_leaves_and_never_a_forced_minimum(env):
    q, local = FakeGroq([{"never": 1}]), FakeLocal({"from": "local"})
    r = router(env, "critique", {"oss-120": q, "ollama:llama": local}, ["oss-120", "ollama:llama"])
    big = "x " * 10700                                       # ~6100 tokens: 6400 tpm (margin) leaves < 512; fits 8k local
    assert r.ask("s", big, 4000) == {"from": "local"} and not q.calls
    assert any("no room for an answer" in e["why"] for e in r.events)


# ── the local fallback ───────────────────────────────────────────────────────

def test_the_ollama_fallback_runs_the_gpu_guard_and_has_no_rate_limit(env, monkeypatch):
    hot = []
    monkeypatch.setattr(R, "wait_if_hot", lambda: hot.append(1))

    class Local:
        available = True

        def _ask(self, system, user, max_tokens, schema):
            return {"local": 1}
    r = router(env, "timeline", {"g-lite": FakeGemini([HTTPError(401, "bad key")]), "ollama:llama": Local()},
               ["g-lite", "ollama:llama"])
    for _ in range(20):                                      # more than any minute limit: never waits
        assert r.ask("s", "u") == {"local": 1}
    assert len(hot) == 20 and not env.slept
    assert env.led.summary().get("local") is None            # local calls never enter the ledger


# ── citations ────────────────────────────────────────────────────────────────

def test_a_made_up_observation_id_is_refused_even_beside_a_real_one():
    kept, problems = LC.check_reasons(["O1, O999: both show it"], {"O1", "O2"}, {"O1", "O2", "O3"})
    assert not kept and "O999" in problems[0]
    kept, _ = LC.check_reasons(["O1: at 09:05 on the 3rd"], {"O1"}, {"O1", "O2"})       # times are not ids
    assert kept


# ── the cache ────────────────────────────────────────────────────────────────

def test_the_settings_are_part_of_the_cache_key(env):
    r = router(env, "timeline", {"g-lite": FakeGemini([])}, ["g-lite"])
    c = LC.CachedLLM(r, None, agent="timeline")
    k1 = c.key("s", "u", None, "g-lite")
    env.data["models"]["g-lite"]["thinking_level"] = "medium"
    r2 = R.Router("timeline", ["g-lite"], R.ModelRegistry(data=env.data), env.led, {"g-lite": FakeGemini([])}, env.sleep)
    assert LC.CachedLLM(r2, None, agent="timeline").key("s", "u", None, "g-lite") != k1


def test_a_local_models_old_cache_keys_are_unchanged():
    class Plain:
        available, model = True, "qwen3.5:9b"
    import hashlib
    c = LC.CachedLLM(Plain(), None, agent="er")
    old = hashlib.sha256(json.dumps([LC.CACHE_VERSION, "qwen3.5:9b", "er", LC._schema_hash(None), "s", "u"],
                                    ensure_ascii=False).encode()).hexdigest()[:32]
    assert c.key("s", "u") == old


def test_the_cache_can_be_switched_off(tmp_path, monkeypatch):
    calls = []

    class Count:
        available, model = True, "m"

        def ask(self, system, user, max_tokens=0, schema=None):
            calls.append(1)
            return {"v": 1}
    path = tmp_path / "c.json"
    LC.CachedLLM(Count(), path, agent="t").ask("s", "u", None)
    LC.CachedLLM(Count(), path, agent="t").ask("s", "u", None)
    assert len(calls) == 1                                   # second from the cache
    monkeypatch.setenv("LLM_CACHE", "off")
    LC.CachedLLM(Count(), path, agent="t").ask("s", "u", None)
    assert len(calls) == 2                                   # asked again, not read


def test_a_local_model_is_asked_one_item_at_a_time():
    from test_llm_router import ITEM_FMT, Batcher, _ok, _render
    b = Batcher()
    b.local = True
    LC.CachedLLM(b, None, agent="t").ask_items("s", "", {"a": "x", "b": "y", "c": "z"}, _render, ITEM_FMT, _ok, batch_size=4)
    assert b.asked == [["a"], ["b"], ["c"]]


# ── the field agents' Groq client ────────────────────────────────────────────

def test_a_field_agent_uses_its_own_groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_FIR_API_KEY", "fir-test-key")
    assert LC._groq_key("fir") == ("fir-test-key", "GROQ_FIR_API_KEY")
    monkeypatch.delenv("GROQ_FIR_API_KEY")
    monkeypatch.setenv("GROQ_API_KEY", "shared-test-key")
    assert LC._groq_key("fir") == ("shared-test-key", "GROQ_API_KEY")


def test_the_field_client_never_forces_an_answer_budget_past_the_minute(monkeypatch):
    monkeypatch.setenv("GROQ_TEXT_API_KEY", "text-test-key")
    llm = LC.GroqJSON(agent="text")
    sent = []
    llm._client = NS(chat=NS(completions=NS(create=lambda **kw: sent.append(kw))))
    assert llm.ask("s", "x " * 14000) is None and not sent          # ~8700 tokens: more than a minute's 8000


def test_the_field_client_stops_when_the_ledger_says_the_day_is_used_up(monkeypatch):
    monkeypatch.setenv("GROQ_AUDIO_API_KEY", "audio-test-key")
    led = R.ledger()
    led.mark_exhausted("openai/gpt-oss-120b", agent="audio")
    llm = LC.GroqJSON(model="openai/gpt-oss-120b", agent="audio")
    sent = []
    llm._client = NS(chat=NS(completions=NS(create=lambda **kw: sent.append(kw))))
    assert llm.ask("s", "u") is None and not sent


# ── the video agent ──────────────────────────────────────────────────────────

def test_the_video_agent_has_one_key_and_no_rotation(monkeypatch):
    from video_agent import backends as B
    monkeypatch.setenv("GEMINI_VIDEO_API_KEY", "video-test-key")
    monkeypatch.setenv("GEMINI_API_KEY_2", "should-never-be-used")
    b = B.GeminiBackend("gemini-3.8-flash", fps=1)
    assert b.key == "video-test-key" and b.key_env == "GEMINI_VIDEO_API_KEY"
    assert not hasattr(b, "keys") and not hasattr(b, "_next_key")


def test_the_video_agent_stops_at_the_daily_limit_and_retries_a_minute_limit(monkeypatch):
    from video_agent import backends as B
    monkeypatch.setenv("GEMINI_VIDEO_API_KEY", "video-test-key")
    monkeypatch.setattr(B.time, "sleep", lambda s: None)
    b = B.GeminiBackend("gemini-3.8-flash", fps=1)
    b._contents = lambda turns: []
    replies = [HTTPError(429, "Resource exhausted: requests per minute"), NS(text='{"final": {}}', usage_metadata=None)]

    def gen(model, contents, config):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    b.client = NS(models=NS(generate_content=gen))
    assert b.chat("sys", []) == '{"final": {}}'
    b.client = NS(models=NS(generate_content=lambda **k: (_ for _ in ()).throw(HTTPError(429, "Quota exceeded: requests per day"))))
    with pytest.raises(B.QuotaUsedUp):
        b.chat("sys", [])
    with pytest.raises(B.QuotaUsedUp):                       # the ledger now knows: not even asked
        b.chat("sys", [])


# ── secrets ──────────────────────────────────────────────────────────────────

def test_keys_never_reach_a_message():
    msg = "401: invalid key gsk_abcdefghijklmnop1234 and AIzaSyA1234567890abcdefghijklmnop, api_key=xyz123"
    out = R._redact(msg)
    assert "gsk_abc" not in out and "AIzaSy" not in out and "xyz123" not in out
