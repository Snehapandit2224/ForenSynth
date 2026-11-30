"""The batching fix: batched calls, pre-filtering, throttle, stage budgets, Ollama options."""
import json
import re

import pytest
from pydantic import BaseModel

from forensynth.config import LLMConfig
from forensynth.llm import client as client_mod
from forensynth.llm.client import LLMClient


class Item(BaseModel):
    decision: str


class _Resp:
    def __init__(self, payload, status=200):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class FakeGroq:
    """Answers every numbered item in a batched prompt; counts HTTP calls."""
    def __init__(self, decide=lambda text: "same", skip_ids=()):
        self.calls, self.decide, self.skip_ids = [], decide, set(skip_ids)

    def __call__(self, url, **kw):
        user = kw["json"]["messages"][1]["content"]
        self.calls.append(user)
        items = re.findall(r"^(\d+)\. \[key=([^\]]+)\] (.*)$", user, flags=re.M)
        answers = [{"key": k, "decision": self.decide(t), "evidence": [{"type": "name"}]}
                   for i, k, t in items if int(i) not in self.skip_ids]
        answers.append({"key": "not-an-item", "decision": "same"})       # unknown key: discarded
        return _Resp({"choices": [{"message": {"content": json.dumps({"answers": answers})}}]})


@pytest.fixture
def groq_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    return LLMConfig(provider="groq", cache_dir=str(tmp_path / "c"), budget_calls=100, rpm=0, tpm=0,
                     stage_budgets={})


def test_batches_of_twenty(groq_cfg, monkeypatch):
    fake = FakeGroq(skip_ids={3})
    monkeypatch.setattr(client_mod.requests, "post", fake)
    groq_cfg.rpm = groq_cfg.tpm = None
    c = LLMClient(groq_cfg)
    items = [(f"k{i:02d}", f"item {i}") for i in range(45)]
    out = c.call_batch("er.propose", "v1", "sys", "hdr", items, item_schema=Item)
    assert len(fake.calls) == 3                                           # 20 + 20 + 5
    assert out["k00"] == {"decision": "same"}
    assert out["k02"] is None                                             # item 3 of the first batch unanswered
    assert sum(v is None for v in out.values()) == 3                      # id 3 skipped in every batch
    # same items again: all from the cache, no new HTTP call
    c.call_batch("er.propose", "v1", "sys", "hdr", list(reversed(items)), item_schema=Item)
    assert len(fake.calls) == 3


def test_invalid_item_falls_back(groq_cfg, monkeypatch):
    monkeypatch.setattr(client_mod.requests, "post", lambda url, **kw: _Resp(
        {"choices": [{"message": {"content": json.dumps({"answers": [{"key": "a", "wrong": 1}, {"key": "b", "decision": "x"}]})}}]}))
    groq_cfg.rpm = groq_cfg.tpm = None
    out = LLMClient(groq_cfg).call_batch("t", "v1", "s", "h", [("a", "1"), ("b", "2")], item_schema=Item)
    assert out == {"a": None, "b": {"decision": "x"}}


def test_scripted_batch_is_per_item(tmp_path):
    script = tmp_path / "s.json"
    script.write_text(json.dumps({"t|a": {"decision": "same"}, "t|*": {"decision": "unsure"}}))
    c = LLMClient(LLMConfig(provider="scripted", script_path=str(script)))
    assert c.call_batch("t", "v1", "s", "h", [("a", "x"), ("b", "y")], item_schema=Item) == \
        {"a": {"decision": "same"}, "b": {"decision": "unsure"}}


def test_throttle_waits_before_calling(groq_cfg, monkeypatch):
    monkeypatch.setattr(client_mod.requests, "post", lambda url, **kw: _Resp(
        {"choices": [{"message": {"content": "{}"}}]}))
    now = {"t": 0.0}
    slept = []

    def sleep(s):
        slept.append(round(s, 2))
        now["t"] += s
    groq_cfg.rpm, groq_cfg.tpm = 2, None
    c = LLMClient(groq_cfg, sleep=sleep, clock=lambda: now["t"])
    for i in range(3):
        c.call("t", "v1", "s", f"u{i}")
    assert slept and 59 < slept[0] <= 60.1                                # third call waited for the window


def test_token_limit_throttles(groq_cfg, monkeypatch):
    monkeypatch.setattr(client_mod.requests, "post", lambda url, **kw: _Resp(
        {"choices": [{"message": {"content": "{}"}}]}))
    now = {"t": 0.0}
    slept = []
    groq_cfg.rpm, groq_cfg.tpm = None, 1500
    c = LLMClient(groq_cfg, sleep=lambda s: (slept.append(s), now.__setitem__("t", now["t"] + s)),
                  clock=lambda: now["t"])
    c.call("t", "v1", "s", "x" * 2000)          # ~1100 tokens
    c.call("t", "v1", "s", "y" * 2000)          # would exceed 1500 in the same minute
    assert slept


def test_provider_default_limits():
    assert LLMConfig(provider="groq").limits() == (30, 8000)
    assert LLMConfig(provider="ollama").limits() == (None, None)
    assert LLMConfig(provider="groq", rpm=10).limits() == (10, 8000)


def test_stage_budget(groq_cfg, monkeypatch):
    fake = FakeGroq()
    monkeypatch.setattr(client_mod.requests, "post", fake)
    groq_cfg.rpm = groq_cfg.tpm = None
    groq_cfg.stage_budgets = {"er.propose": 1}
    c = LLMClient(groq_cfg)
    out = c.call_batch("er.propose", "v1", "s", "h", [(f"k{i:02d}", str(i)) for i in range(30)], item_schema=Item)
    assert len(fake.calls) == 1                                           # second batch refused by the budget
    assert sum(v is None for v in out.values()) == 10
    assert any("stage budget" in t.get("error", "") for t in c.trace)


def test_ollama_request_options(tmp_path, monkeypatch):
    seen = {}

    def post(url, **kw):
        seen.update(kw["json"])
        return _Resp({"message": {"content": "{\"decision\": \"same\"}"}})
    monkeypatch.setattr(client_mod.requests, "post", post)
    c = LLMClient(LLMConfig(provider="ollama", cache_dir=str(tmp_path)))
    c.call("t", "v1", "s", "u", schema=Item)
    assert seen["options"]["num_ctx"] == 8192 and seen["options"]["seed"] == 7
    assert seen["format"]["properties"]["decision"]                       # schema-constrained output
    assert LLMConfig(provider="ollama").effective_batch_size() == 10


def test_er_asks_only_pairs_the_model_can_change(tmp_path, monkeypatch, bundle_factory):
    """No identity cue -> rejected without asking; ambiguous pairs -> one batched call."""
    from tests.helpers import make_ctx
    from tests.test_er import card
    from forensynth.er.resolver import resolve
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
        {"path": f"{i}.txt", "kind": "statement"} for i in range(6)]}, {f"{i}.txt": str(i) for i in range(6)})
    monkeypatch.setenv("GROQ_API_KEY", "k")
    ctx = make_ctx(root)
    ctx.cfg.llm = LLMConfig(provider="groq", cache_dir=str(tmp_path / "cache"), rpm=None, tpm=None)
    ctx.llm = LLMClient(ctx.cfg.llm)
    fake = FakeGroq()
    monkeypatch.setattr(client_mod.requests, "post", fake)
    cards = [card(f"c{i}", f"S0{i + 1}", "Ravi", {"name": "Ravi"}) for i in range(6)]          # 15 ambiguous pairs
    cards += [card(f"u{i}", f"S0{i + 1}", f"someone{i}") for i in range(6)]                      # no cues at all
    res = resolve(ctx, cards, {}, [])
    assert len(fake.calls) == 1                                                                 # 15 pairs, one batch
    asked = re.findall(r"^\d+\. ", fake.calls[0], flags=re.M)
    assert len(asked) == 15
    assert "someone" not in fake.calls[0]                                                       # no-cue pairs never asked
    assert all(lk.status == "possible" for lk in res.links if "Ravi" in lk.a)                  # single name: ID1


def test_er_proposal_without_cited_evidence_counts_for_nothing(tmp_path, monkeypatch, bundle_factory):
    """R1: a 'same' with no cited evidence type verifies nothing."""
    from tests.helpers import make_ctx
    from tests.test_er import card
    from forensynth.er.resolver import resolve
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
        {"path": "a.txt", "kind": "statement"}, {"path": "b.txt", "kind": "statement"}]}, {"a.txt": "a", "b.txt": "b"})
    monkeypatch.setenv("GROQ_API_KEY", "k")
    ctx = make_ctx(root)
    ctx.cfg.llm = LLMConfig(provider="groq", cache_dir=str(tmp_path / "cache"), rpm=None, tpm=None)
    ctx.llm = LLMClient(ctx.cfg.llm)
    monkeypatch.setattr(client_mod.requests, "post", lambda url, **kw: _Resp({"choices": [{"message": {
        "content": json.dumps({"answers": [{"key": "S01:Ravi Kumar|S02:Ravi Kumar", "decision": "same",
                                            "evidence": []}]})}}]}))
    res = resolve(ctx, [card("a", "S01", "Ravi Kumar", {"name": "Ravi Kumar"}),
                        card("b", "S02", "Ravi Kumar", {"name": "Ravi Kumar"})], {}, [])
    assert res.links[0].status == "rejected"


def test_answers_matched_by_key_not_position(groq_cfg, monkeypatch):
    """A model that answers out of order, repeats a key, or invents one: answers land only on the
    item whose key they carry; everything else becomes 'no answer'."""
    reply = {"answers": [{"key": "b", "decision": "B"}, {"key": "a", "decision": "A"},
                         {"key": "a", "decision": "A-again"}, {"key": "zzz", "decision": "?"},
                         {"id": 3, "decision": "position only"}]}
    monkeypatch.setattr(client_mod.requests, "post", lambda url, **kw: _Resp(
        {"choices": [{"message": {"content": json.dumps(reply)}}]}))
    groq_cfg.rpm = groq_cfg.tpm = None
    c = LLMClient(groq_cfg)
    out = c.call_batch("t", "v1", "s", "h", [("a", "1"), ("b", "2"), ("c", "3")], item_schema=Item)
    assert out == {"a": {"decision": "A"}, "b": {"decision": "B"}, "c": None}
    assert any(t.get("discarded_answers") == 3 for t in c.trace)


def test_whole_half_hours():
    from forensynth.timeline.moments import whole_half_hours
    assert whole_half_hours(12 * 3600 + 20, 40) == 12.0          # AM/PM
    assert whole_half_hours(5.5 * 3600 - 15, 40) == 5.5          # UTC vs India
    assert whole_half_hours(3 * 3600 + 13 * 60, 40) is None      # not a whole number of half-hours
    assert whole_half_hours(30 * 60, 40) is None                 # under an hour: not a clock signature
