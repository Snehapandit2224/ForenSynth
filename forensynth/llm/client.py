"""The one LLM client (F7). Every model call in ForenSynth goes through `LLMClient.call`.

- providers: groq / gemini (free tiers, API keys from their consoles), ollama (local, free),
  scripted (tests and fixtures), replay (cache only: offline CI), none (no model available)
- cache keyed by hash(provider, model, prompt version, prompt, images, params); the cache is the
  reproducibility guarantee (§8): temperature 0 on hosted APIs is not deterministic
- per-case call budget; retry with backoff on rate limits (v1 lesson)
- every call is traced with model id, prompt version, prompt hash and cache hit
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import requests
from pydantic import BaseModel, ValidationError

from forensynth.config import LLMConfig
from forensynth.llm.guard import SYSTEM_RULE


FIELD_TASKS = frozenset({"text.describe", "audio.describe", "video.describe", "checklist"})


class LLMUnavailable(RuntimeError):
    """No provider configured, or a replay cache miss. Callers record 'not processed'."""


class BudgetExhausted(LLMUnavailable):
    pass


class LLMOutputInvalid(RuntimeError):
    pass


@dataclass
class LLMResult:
    data: Dict[str, Any]
    model_id: str
    prompt_version: str
    call_hash: str
    cache_hit: bool


def parse_json_object(text: str) -> Dict[str, Any]:
    """The first JSON object in a model's reply (code fences tolerated)."""
    if not text:
        raise LLMOutputInvalid("empty reply")
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        start = t.find("{")
        if start < 0:
            raise LLMOutputInvalid(f"no JSON object in reply: {text[:200]!r}")
        depth = 0
        for i, ch in enumerate(t[start:], start):
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0:
                obj = json.loads(t[start:i + 1])
                break
        else:
            raise LLMOutputInvalid("unterminated JSON object")
    if not isinstance(obj, dict):
        raise LLMOutputInvalid("reply is not a JSON object")
    return obj


def estimate_tokens(system: str, user: str, images: List[bytes]) -> int:
    """Rough tokens for the throttle: ~4 characters a token, ~800 per image, ~600 for the reply."""
    return (len(system) + len(user)) // 4 + 800 * len(images) + 600


@dataclass
class LLMClient:
    cfg: LLMConfig
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    trace: List[Dict[str, Any]] = field(default_factory=list)
    calls_made: int = 0
    reasoning: bool = True            # False for a separate video client: no reasoning stages to reserve for
    stage_calls: Dict[str, int] = field(default_factory=dict)
    _script: Optional[Dict[str, Any]] = None
    _window: List[Tuple[float, int]] = field(default_factory=list)   # (time, tokens) of recent calls

    # ------------------------------------------------------------------ public
    @property
    def available(self) -> bool:
        return self.cfg.provider != "none"

    def model_for(self, kind: str) -> str:
        p = self.cfg.provider
        if p in ("scripted", "none"):
            return p
        if p == "gemini":
            return self.cfg.gemini_model
        if p == "ollama":
            return self.cfg.ollama_vision_model if kind == "vision" else self.cfg.ollama_text_model
        if kind == "vision":
            return self.cfg.vision_model
        if kind == "reasoning":
            return self.cfg.reasoning_model
        return self.cfg.text_model

    def call(self, task: str, prompt_version: str, system: str, user: str, *, kind: str = "text",
             images: Optional[List[bytes]] = None, script_key: str = "",
             schema: Optional[Type[BaseModel]] = None) -> LLMResult:
        """One model call. `script_key` identifies the input for the scripted provider (e.g. a
        source's sha256), so test scripts don't break when prompt wording changes."""
        images = images or []
        model = self.model_for(kind)
        system = f"{system}\n\n{SYSTEM_RULE}"
        h = self._hash(model, prompt_version, system, user, images)
        provider = self.cfg.provider

        if provider == "none":
            raise LLMUnavailable("no LLM provider configured (set llm.provider or FORENSYNTH_LLM_PROVIDER)")
        if provider == "scripted":
            data = self._scripted(task, script_key)
            return self._finish(task, data, model, prompt_version, h, cache_hit=False, schema=schema)

        cached = self._cache_get(h)
        if cached is not None:
            return self._finish(task, cached, model, prompt_version, h, cache_hit=True, schema=schema)
        if provider == "replay":
            raise LLMUnavailable(f"replay mode: no cached response for {task} ({h[:12]})")
        if self.calls_made >= self.cfg.budget_calls:
            raise BudgetExhausted(f"call budget of {self.cfg.budget_calls} used up")
        reserve = self.cfg.reserve_calls if self.reasoning else 0
        if task in FIELD_TASKS and self.calls_made >= self.cfg.budget_calls - reserve:
            raise BudgetExhausted(f"{task}: field agents may use {self.cfg.budget_calls - reserve} of "
                                  f"{self.cfg.budget_calls} calls; {reserve} are kept for the reasoning stages")
        stage_cap = self.cfg.stage_budgets.get(task)
        if stage_cap is not None and self.stage_calls.get(task, 0) >= stage_cap:
            raise BudgetExhausted(f"{task}: stage budget of {stage_cap} calls used up")
        self.calls_made += 1
        self.stage_calls[task] = self.stage_calls.get(task, 0) + 1
        self._throttle(estimate_tokens(system, user, images))
        schema_json = schema.model_json_schema() if schema is not None else None
        text = self._with_retries(lambda: self._send(provider, model, system, user, images, schema_json))
        data = parse_json_object(text)
        self._cache_put(h, data)
        return self._finish(task, data, model, prompt_version, h, cache_hit=False, schema=schema)

    def call_batch(self, task: str, prompt_version: str, system: str, header: str,
                   items: Sequence[Tuple[str, str]], *, item_schema: Type[BaseModel],
                   kind: str = "text", max_chars: Optional[int] = None,
                   results: Optional[Dict[str, "LLMResult"]] = None) -> Dict[str, Optional[Dict[str, Any]]]:
        """Ask about many items in few calls. `items` are (key, text); keys must be stable (they
        are also the scripted provider's per-item keys). Returns key -> validated answer, or None
        when the model gave no valid answer for that item (callers fall back to the checker).
        Items are sent in sorted order and fixed-size chunks, so batches (and cache keys) are
        the same every run. `max_chars` also caps a chunk's total item text (long items get a call
        of their own). `results`, if given, receives each answered item's call record (model, prompt
        version, call hash) for provenance.

        Answers are matched by the KEY the model repeats back, never by position: an answer
        with a missing or unknown key is discarded, so a numbering slip becomes "no answer"
        instead of one item's answer landing on another item."""
        items = sorted(items)
        out: Dict[str, Optional[Dict[str, Any]]] = dict.fromkeys((k for k, _ in items), None)
        if not items or self.cfg.provider == "none":
            return out
        if self.cfg.provider == "scripted":            # per-item replies keep test scripts readable
            for k, _ in items:
                try:
                    r = self.call(task, prompt_version, system, "", script_key=k, schema=item_schema)
                    out[k] = r.data
                    if results is not None:
                        results[k] = r
                except (LLMUnavailable, LLMOutputInvalid):
                    out[k] = None
            return out
        size = max(1, self.cfg.effective_batch_size())
        chunks: List[List[Tuple[str, str]]] = [[]]
        for k, text in items:                            # fixed order, so chunks are the same every run
            cur = chunks[-1]
            if cur and (len(cur) >= size or (max_chars and sum(len(t) for _, t in cur) + len(text) > max_chars)):
                chunks.append([])
            chunks[-1].append((k, text))
        for chunk in chunks:
            keys = {k for k, _ in chunk}
            listing = "\n".join(f"{i}. [key={k}] {text}" for i, (k, text) in enumerate(chunk, start=1))
            user = (f"{header}\n\nAnswer EVERY numbered item. Return JSON: {{\"answers\": [{{\"key\": <the item's key, "
                    f"copied exactly>, ...fields...}}]}} with these fields per item: "
                    f"{list(item_schema.model_fields)}.\n\n{listing}")
            try:
                res = self.call(task, prompt_version, system, user, kind=kind, schema=_BatchReply)
            except (LLMUnavailable, LLMOutputInvalid) as e:
                self.trace.append({"task": task, "batch": len(chunk), "error": str(e)[:200]})
                continue
            discarded = 0
            for ans in res.data.get("answers", []):
                key = ans.get("key")
                if key not in keys or out.get(key) is not None:
                    discarded += 1                      # missing, unknown or repeated key: no answer
                    continue
                try:
                    out[key] = item_schema.model_validate(ans).model_dump()
                    if results is not None:
                        results[key] = LLMResult(out[key], res.model_id, res.prompt_version, res.call_hash, res.cache_hit)
                except ValidationError:
                    discarded += 1                      # that item falls back to the checker
            if discarded:
                self.trace.append({"task": task, "batch": len(chunk), "discarded_answers": discarded})
        return out

    def _throttle(self, tokens: int) -> None:
        """Wait BEFORE a call that would cross the requests/min or tokens/min limit, instead of
        retrying after a 429 (where a long burst can exhaust retries and silently degrade)."""
        rpm, tpm = self.cfg.limits()
        if rpm is None and tpm is None:
            return
        while True:
            now = self.clock()
            self._window = [(t, n) for t, n in self._window if now - t < 60.0]
            over_rpm = rpm is not None and len(self._window) >= rpm
            over_tpm = tpm is not None and self._window and sum(n for _, n in self._window) + tokens > tpm
            if not (over_rpm or over_tpm):
                break
            self.sleep(max(0.05, 60.0 - (now - self._window[0][0]) + 0.05))
        self._window.append((self.clock(), tokens))

    # ------------------------------------------------------------------ internals
    def _finish(self, task, data, model, pv, h, cache_hit, schema) -> LLMResult:
        if schema is not None:
            try:
                data = schema.model_validate(data).model_dump(by_alias=True)
            except ValidationError as e:
                self.trace.append({"task": task, "model_id": model, "prompt_version": pv,
                                   "call_hash": h, "cache_hit": cache_hit, "valid": False})
                raise LLMOutputInvalid(f"{task}: reply failed validation: {e.errors()[:3]}") from e
        self.trace.append({"task": task, "model_id": model, "prompt_version": pv, "call_hash": h,
                           "cache_hit": cache_hit, "valid": True,
                           "response_hash": hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()})
        return LLMResult(data=data, model_id=model, prompt_version=pv, call_hash=h, cache_hit=cache_hit)

    def _hash(self, model, pv, system, user, images) -> str:
        payload = json.dumps({"provider": self.cfg.provider if self.cfg.provider != "replay" else "any",
                              "model": model, "pv": pv, "system": system, "user": user,
                              "images": [hashlib.sha256(i).hexdigest() for i in images],
                              "temperature": self.cfg.temperature}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _cache_path(self, h: str) -> Path:
        return Path(self.cfg.cache_dir) / h[:2] / f"{h}.json"

    def _cache_get(self, h: str) -> Optional[Dict[str, Any]]:
        p = self._cache_path(h)
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _cache_put(self, h: str, data: Dict[str, Any]) -> None:
        p = self._cache_path(h)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False), encoding="utf-8")

    def _scripted(self, task: str, key: str) -> Dict[str, Any]:
        if self._script is None:
            if not self.cfg.script_path:
                raise LLMUnavailable("scripted provider needs llm.script_path")
            self._script = json.loads(Path(self.cfg.script_path).read_text(encoding="utf-8"))
        for k in (f"{task}|{key}", f"{task}|*"):
            if k in self._script:
                return self._script[k]
        raise LLMUnavailable(f"script has no response for {task}|{key}")

    def _with_retries(self, fn: Callable[[], str]) -> str:
        delay = 2.0
        for attempt in range(self.cfg.retries):
            try:
                return fn()
            except _Retryable as e:
                if attempt == self.cfg.retries - 1:
                    raise LLMUnavailable(f"provider still rate-limited after {self.cfg.retries} tries: {e}")
                self.sleep(delay)
                delay = min(delay * 2, 60.0)
        raise LLMUnavailable("unreachable")

    def _send(self, provider: str, model: str, system: str, user: str, images: List[bytes],
              schema_json: Optional[Dict[str, Any]] = None) -> str:
        if provider == "groq":
            return self._openai_compatible("https://api.groq.com/openai/v1/chat/completions",
                                           os.environ.get("GROQ_API_KEY"), model, system, user, images)
        if provider == "gemini":
            return self._gemini(model, system, user, images)
        if provider == "ollama":
            return self._ollama(model, system, user, images, schema_json)
        raise LLMUnavailable(f"unknown provider {provider!r}")

    def _post(self, url: str, **kw) -> Dict[str, Any]:
        resp = requests.post(url, timeout=120, **kw)
        if resp.status_code in (429, 500, 502, 503, 504):
            raise _Retryable(f"HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code >= 400:
            raise LLMUnavailable(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    def _openai_compatible(self, url, key, model, system, user, images) -> str:
        if not key:
            raise LLMUnavailable("GROQ_API_KEY not set (free key: https://console.groq.com/keys)")
        content: Any = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(i).decode()}}
                for i in images]
        body = {"model": model, "temperature": self.cfg.temperature,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        data = self._post(url, headers={"Authorization": f"Bearer {key}"}, json=body)
        return data["choices"][0]["message"]["content"] or ""

    def _gemini(self, model, system, user, images) -> str:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMUnavailable("GEMINI_API_KEY not set (free key: https://aistudio.google.com/apikey)")
        parts: List[Dict[str, Any]] = [{"text": user}]
        parts += [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(i).decode()}} for i in images]
        body = {"system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": self.cfg.temperature, "responseMimeType": "application/json"}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        data = self._post(url, params={"key": key}, json=body)
        try:
            return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as e:
            raise LLMOutputInvalid(f"unexpected Gemini reply: {str(data)[:300]}") from e

    def _ollama(self, model, system, user, images, schema_json=None) -> str:
        """Local and free. num_ctx is set explicitly: Ollama's small default context window
        silently truncates long prompts. A JSON schema in `format` constrains small models'
        output (Ollama >= 0.5); a fixed seed makes runs repeatable."""
        msg: Dict[str, Any] = {"role": "user", "content": user}
        if images:
            msg["images"] = [base64.b64encode(i).decode() for i in images]
        body = {"model": model, "stream": False, "format": schema_json or "json", "keep_alive": "30m",
                "options": {"temperature": self.cfg.temperature, "seed": self.cfg.seed, "num_ctx": self.cfg.num_ctx},
                "messages": [{"role": "system", "content": system}, msg]}
        try:
            data = self._post(f"{self.cfg.ollama_url}/api/chat", json=body)
        except requests.ConnectionError as e:
            raise LLMUnavailable(f"Ollama not running at {self.cfg.ollama_url}") from e
        return data["message"]["content"]


class _Retryable(Exception):
    pass


class _BatchReply(BaseModel):
    model_config = {"extra": "ignore"}
    answers: List[Dict[str, Any]] = []
