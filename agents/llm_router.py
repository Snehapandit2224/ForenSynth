"""
ForenSynth - which model answers a question, within each provider's free limits.

  ModelRegistry  config/llm_models.json: every model's provider, family, limits (per quota group) and the routes
                 (agent -> models to try, in order)
  QuotaLedger    what has been used, on disk (survives restarts, shared by every agent and process): requests and
                 tokens per minute and per day, per quota group; a model whose day is used up is skipped until its
                 reset
  GeminiJSON     Gemini (google-genai SDK) with a JSON schema and a thinking level
  GroqChatJSON   Groq chat completions with a JSON answer and a reasoning effort
  Router         the same ask() as OllamaJSON: tries the route's models in order, waits when a minute is full,
                 moves on when a day is used up, a provider is down, a key is refused or a model id is unknown;
                 records which model answered and why any other did not

make_llm(agent) gives an agent its client: OllamaJSON as before (LLM_ROUTING=local, the default) or a Router over the
agent's route (LLM_ROUTING=cloud). LLM_LOCAL_ONLY=1 keeps everything on this machine; LLM_ZERO_COST=1 (default) uses
only models marked free. The Critique's route never contains a model of the same family as the agents it checks.

No API key is needed to import or test this module: clients take an injected SDK client.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from llm_client import CRITIQUE_MODEL, OLLAMA_MODEL, OllamaJSON, note, parse_json_object, record_call, wait_if_hot

log = logging.getLogger("forensynth.llm_router")

ROOT = Path(__file__).resolve().parents[1]
MODELS_FILE = Path(os.environ.get("LLM_MODELS_FILE", ROOT / "config" / "llm_models.json"))
LEDGER_FILE = Path(os.environ.get("LLM_QUOTA_LEDGER", ROOT / "output" / "_quota" / "ledger.json"))
MAX_WAIT_SEC = float(os.environ.get("LLM_MAX_WAIT_SEC", "90"))        # longest wait for a per-minute slot
MAX_UNAVAILABLE_RETRIES = 3                                            # 5xx: 2, 4, 8 s, then the next model
MAX_MINUTE_RETRIES = 3                                                 # 429 per minute: wait, then again


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _tokens(text: str) -> int:
    """A rough count before a call (providers report the real one after)."""
    return math.ceil(len(text or "") / 3.5)


# =============================================================================
# Errors: what went wrong decides what happens next
# =============================================================================

class LLMError(Exception):
    kind = "error"

    def __init__(self, message: str = "", retry_after: float | None = None, tokens: int = 0):
        super().__init__(message)
        self.retry_after = retry_after
        self.tokens = tokens


class MinuteLimit(LLMError):            # 429, a per-minute limit: wait and ask the same model again
    kind = "minute_limit"


class DayLimit(LLMError):               # 429, a per-day limit: this model is done until its reset
    kind = "day_limit"


class Unavailable(LLMError):            # 500/502/503/504, timeouts: back off, then another model
    kind = "unavailable"


class BadKey(LLMError):                 # 401/403: no use asking again in this run
    kind = "bad_key"


class UnknownModel(LLMError):           # 404: wrong model id
    kind = "unknown_model"


class TooLong(LLMError):                # 400, the prompt does not fit
    kind = "too_long"


class BadRequest(LLMError):
    kind = "bad_request"


class Truncated(LLMError):              # the answer was cut off at the output limit (thinking counts towards it)
    pass


class Malformed(LLMError):              # an answer that is not a JSON object
    kind = "malformed"


_DAY = re.compile(r"per.?day|perday|\brpd\b|\btpd\b|daily", re.I)
_TOO_LONG = re.compile(r"context.?length|too long|maximum.*tokens|token count|exceeds", re.I)


def classify(status: int | None, message: str, retry_after: float | None = None) -> LLMError:
    """One HTTP failure -> the error it is."""
    msg = message or ""
    if status == 429 or "RESOURCE_EXHAUSTED" in msg or "rate limit" in msg.lower():
        return DayLimit(msg, retry_after) if _DAY.search(msg) else MinuteLimit(msg, retry_after)
    if status in (500, 502, 503, 504) or "UNAVAILABLE" in msg or "timed out" in msg.lower() or "overloaded" in msg.lower():
        return Unavailable(msg, retry_after)
    if status in (401, 403) or "API key" in msg or "PERMISSION_DENIED" in msg:
        return BadKey(msg)
    if status == 404 or "NOT_FOUND" in msg:
        return UnknownModel(msg)
    if status in (400, 413) and _TOO_LONG.search(msg):
        return TooLong(msg)
    if status in (400, 413, 422):
        return BadRequest(msg)
    return Unavailable(msg, retry_after)         # unknown: treat as passing trouble, bounded


# =============================================================================
# The registry
# =============================================================================

class ModelRegistry:
    def __init__(self, data: dict | None = None, path: Path | None = None):
        if data is None:
            path = Path(path or MODELS_FILE)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.data = data
        self.models: dict[str, dict] = data.get("models", {})
        self.routes: dict[str, list[str]] = data.get("routes", {})
        self.margin = float(os.environ.get("LLM_SAFETY_MARGIN", data.get("safety_margin", 0.2)))
        self.escalation_max = int(data.get("escalation_max_calls", 10))
        self.credentials = {a: v for a, v in data.get("credentials", {}).items() if not a.startswith("_")}
        self.shared_keys = data.get("shared_keys", {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"})
        self.projects = {k: v for k, v in data.get("projects", {}).items() if not k.startswith("_")}
        for pair in os.environ.get("LLM_KEY_PROJECTS", "").split(","):       # KEY_ENV=project,...
            if "=" in pair:
                k, v = pair.split("=", 1)
                self.projects[k.strip()] = v.strip()
        self.agent_settings = {a: v for a, v in data.get("agent_settings", {}).items() if not a.startswith("_")}

    # ── credentials and quota groups ─────────────────────────────────────────
    def key_envs(self, agent: str, provider: str) -> list[str]:
        """The credential pools of this agent for this provider, in order: its own key(s) that are set (a list in
        `credentials` gives a primary and backups), else the shared key if set, else its own primary's name (unset:
        the client reports no key). Each pool is a separate quota boundary (its own project / organisation)."""
        own = (self.credentials.get(agent) or {}).get(provider)
        own = [own] if isinstance(own, str) else list(own or [])
        shared = self.shared_keys.get(provider)
        found = [n for n in own if n and os.environ.get(n, "").strip()]
        if found:
            return found
        if shared and os.environ.get(shared, "").strip():
            return [shared]
        return [own[0]] if own else ([shared] if shared else [""])

    def key_env(self, agent: str, provider: str) -> str:
        """The environment variable holding this agent's (primary) key for this provider."""
        return self.key_envs(agent, provider)[0]

    def project(self, agent: str, provider: str, key_env: str | None = None) -> str:
        """The Google project / Groq organisation a key belongs to (its quota boundary): the agent's primary, or the
        pool named by key_env."""
        return self.projects.get(key_env or self.key_env(agent, provider)) or f"{provider}-shared"

    def quota_group(self, model: str, agent: str = "", key_env: str | None = None) -> str:
        spec = self.models.get(model)
        if spec is None:
            return model
        if spec.get("provider") == "ollama":
            return "local"
        return f"{self.project(agent, spec['provider'], key_env)}|{model}"

    def settings(self, agent: str, model: str) -> dict:
        """answer_budget, thinking_level, reasoning_effort, temperature, strict_schema: the model's, with the agent's
        overrides."""
        spec = self.models.get(model, {})
        out = {k: spec.get(k) for k in ("answer_budget", "thinking_level", "reasoning_effort", "temperature", "strict_schema")}
        out.update({k: v for k, v in ((self.agent_settings.get(agent) or {}).get(model) or {}).items() if not k.startswith("_")})
        return out

    def spec(self, model: str) -> dict:
        if model not in self.models:
            raise KeyError(f"model {model!r} is not in the registry ({MODELS_FILE.name})")
        return {"id": model, **self.models[model]}

    def limit(self, model: str, what: str) -> int | None:
        """A limit with the safety margin taken off (the model's own margin if it sets one); None if not known."""
        spec = self.models.get(model, {})
        v = spec.get(what)
        margin = float(spec.get("safety_margin", self.margin))
        return None if v in (None, 0) else max(1, int(v * (1 - margin)))

    def families(self, agents) -> set[str]:
        return {self.models[m]["family"] for a in agents for m in (self.routes.get(a) or []) if m in self.models}

    def route(self, agent: str, local_only: bool = False, zero_cost: bool = True) -> tuple[list[str], list[str]]:
        """(the models this agent may use, in order; why any listed one was left out)."""
        out, dropped = [], []
        forbid = self.families(self.data.get("critique_independent_of", [])) if agent == "critique" else set()
        for m in self.routes.get(agent, []) if isinstance(self.routes.get(agent), list) else []:
            s = self.models.get(m)
            if s is None:
                dropped.append(f"{m}: not in the registry")
            elif local_only and s.get("provider") != "ollama":
                dropped.append(f"{m}: local-only mode")
            elif zero_cost and not s.get("free"):
                dropped.append(f"{m}: not free (zero-cost mode)")
            elif s["family"] in forbid:
                dropped.append(f"{m}: same family ({s['family']}) as an agent the Critique checks")
            else:
                out.append(m)
        return out, dropped


# =============================================================================
# The ledger
# =============================================================================

def _pacific_midnight_after(t: float) -> float:
    """The next midnight in Pacific time (Gemini's daily reset)."""
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/Los_Angeles")
    except Exception:                                   # no tz database (Windows without tzdata): UTC-8
        tz = timezone(timedelta(hours=-8))
    now = datetime.fromtimestamp(t, tz)
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return nxt.timestamp()


class QuotaLedger:
    """Requests and tokens per quota group, on disk. Thread-safe; a lock file keeps two processes (two field agents
    at once) from losing each other's counts."""

    def __init__(self, path: Path | None = None, registry: ModelRegistry | None = None, clock=time.time, sleep=time.sleep):
        self.path = Path(path or LEDGER_FILE)
        self.registry = registry or ModelRegistry()
        self.clock, self.sleep = clock, sleep
        self._lock = threading.Lock()

    # ── storage ──────────────────────────────────────────────────────────────
    def _locked(self, fn):
        with self._lock:
            lock = self.path.with_suffix(".lock")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            start = time.time()
            while True:
                try:
                    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    break
                except FileExistsError:
                    if time.time() - start > 10:            # a crashed process left it: take it over
                        try:
                            os.remove(lock)
                        except OSError:
                            pass
                    time.sleep(0.05)
            try:
                data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
                result, changed = fn(data)
                if changed:
                    tmp = self.path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
                    os.replace(tmp, self.path)
                return result
            finally:
                os.close(fd)
                try:
                    os.remove(lock)
                except OSError:
                    pass

    def _group(self, model: str, agent: str = "", pool: str | None = None) -> str:
        return self.registry.quota_group(model, agent, pool)

    def _day_start(self, model: str, now: float) -> float:
        how = self.registry.models.get(model, {}).get("day_reset", "rolling_24h")
        if how == "pacific_midnight":
            return _pacific_midnight_after(now) - 86400
        if how == "utc_midnight":
            return datetime.fromtimestamp(now, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        return now - 86400

    def _next_reset(self, model: str, now: float) -> float:
        how = self.registry.models.get(model, {}).get("day_reset", "rolling_24h")
        if how == "pacific_midnight":
            return _pacific_midnight_after(now)
        if how == "utc_midnight":
            return self._day_start(model, now) + 86400
        return now + 3600                                   # rolling: look again in an hour

    @staticmethod
    def _prune(g: dict, now: float) -> None:
        g["events"] = [e for e in g.get("events", []) if now - e[0] < 86400]

    # ── reading ──────────────────────────────────────────────────────────────
    def usage(self, model: str, agent: str = "", pool: str | None = None) -> dict:
        now = self.clock()
        group = self._group(model, agent, pool)

        def read(data):
            g = data.get(group, {"events": []})
            ev = g.get("events", [])
            day0 = self._day_start(model, now)
            minute = [e for e in ev if now - e[0] < 60]
            day = [e for e in ev if e[0] >= day0]
            return {"rpm": len(minute), "tpm": sum(e[1] for e in minute), "rpd": len(day), "tpd": sum(e[1] for e in day),
                    "exhausted_until": g.get("exhausted_until", 0)}, False
        return self._locked(read)

    def check(self, model: str, tokens: int, agent: str = "", pool: str | None = None) -> tuple[str, float]:
        """("ok", 0) | ("wait", seconds) when a minute is full | ("day", reset time) when the day is used up."""
        now = self.clock()
        u = self.usage(model, agent, pool)
        if u["exhausted_until"] > now:
            return "day", u["exhausted_until"]
        lim = {k: self.registry.limit(model, k) for k in ("rpm", "rpd", "tpm", "tpd")}
        if (lim["rpd"] and u["rpd"] + 1 > lim["rpd"]) or (lim["tpd"] and u["tpd"] + tokens > lim["tpd"]):
            return "day", self._next_reset(model, now)
        # the margin is for the minute's running total: one request may use the provider's whole minute, but only
        # an empty one. Only a request bigger than the provider's own minute can never fit this model.
        raw_tpm = self.registry.models.get(model, {}).get("tpm") or None
        if raw_tpm and tokens > raw_tpm:
            return "day", now                               # can never fit this model's minute: not this model
        alone = bool(lim["tpm"]) and tokens > lim["tpm"] and u["tpm"] == 0
        if (lim["rpm"] and u["rpm"] + 1 > lim["rpm"]) or (lim["tpm"] and u["tpm"] + tokens > lim["tpm"] and not alone):
            group = self._group(model, agent, pool)

            def oldest(data):
                ev = [e for e in data.get(group, {}).get("events", []) if now - e[0] < 60]
                return (min(e[0] for e in ev) + 60 - now) if ev else 1.0, False
            return "wait", max(0.5, self._locked(oldest))
        return "ok", 0.0

    def wait_for(self, model: str, tokens: int, max_wait: float = MAX_WAIT_SEC, agent: str = "",
                 pool: str | None = None) -> tuple[str, float]:
        """Wait while a minute is full (up to max_wait); then ("ok", 0) or ("day", reset) or ("wait", s) if too long."""
        waited = 0.0
        while True:
            state, value = self.check(model, tokens, agent, pool)
            if state != "wait":
                return state, value
            if waited + value > max_wait:
                return state, value
            self.sleep(value)
            waited += value

    # ── writing ──────────────────────────────────────────────────────────────
    def record(self, model: str, tokens: int, agent: str = "", pool: str | None = None, detail: dict | None = None) -> None:
        """One call. detail (optional): {"input", "output", "reasoning", "cached"} tokens as the provider counted
        them, kept beside the total for the quota plan's measured values."""
        now, group = self.clock(), self._group(model, agent, pool)

        def write(data):
            g = data.setdefault(group, {"events": []})
            self._prune(g, now)
            g["events"].append([round(now, 3), int(tokens), agent] + ([detail] if detail else []))
            return None, True
        self._locked(write)

    def mark_exhausted(self, model: str, until: float | None = None, agent: str = "", pool: str | None = None) -> None:
        now, group = self.clock(), self._group(model, agent, pool)
        until = until or self._next_reset(model, now)

        def write(data):
            data.setdefault(group, {"events": []})["exhausted_until"] = until
            return None, True
        self._locked(write)

    def summary(self) -> dict:
        """Use per quota group on file, against its model's limits (for the plan and the benchmark)."""
        def read(data):
            return {g: len(v.get("events", [])) for g, v in data.items()}, False
        return self._locked(read)


_LEDGER: QuotaLedger | None = None


def ledger() -> QuotaLedger:
    """The shared ledger, at LLM_QUOTA_LEDGER (read each time, so a test can point it elsewhere)."""
    global _LEDGER
    path = Path(os.environ.get("LLM_QUOTA_LEDGER", LEDGER_FILE))
    if _LEDGER is None or _LEDGER.path != path:
        _LEDGER = QuotaLedger(path)
    return _LEDGER


def record_usage(model: str, tokens: int, agent: str = "") -> None:
    """For the field agents' own clients: count a call in the shared ledger (a model not in the registry is
    counted under its own name). Never raises. LLM_QUOTA_LEDGER=off: not counted."""
    if os.environ.get("LLM_QUOTA_LEDGER", "").lower() == "off":
        return
    try:
        ledger().record(model, tokens, agent)
    except Exception as exc:                              # counting must never stop an agent
        log.warning("Could not record quota use for %s: %s", model, exc)


def reserve(model: str, tokens: int, agent: str = "", max_wait: float = MAX_WAIT_SEC) -> tuple[str, float]:
    """For the field agents' own clients, before a call: wait while the minute is full; ("ok", 0) to go ahead,
    ("day", reset) when the day's quota is used up, ("wait", s) when the wait would be too long. A model not in the
    registry, or LLM_QUOTA_LEDGER=off: always ok."""
    if os.environ.get("LLM_QUOTA_LEDGER", "").lower() == "off":
        return "ok", 0.0
    try:
        led = ledger()
        if model not in led.registry.models:
            return "ok", 0.0
        return led.wait_for(model, tokens, max_wait, agent)
    except Exception as exc:
        log.warning("Could not check quota for %s: %s", model, exc)
        return "ok", 0.0


def key_for(agent: str, provider: str) -> tuple[str, str]:
    """(the key, the name of the variable it came from) for an agent's provider; ("", name) when unset. The value
    is never logged."""
    try:
        name = ModelRegistry().key_env(agent, provider)
    except Exception:
        name = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}.get(provider, "")
    return os.environ.get(name, "").strip(), name


# =============================================================================
# Provider clients: one question, one answer or one LLMError
# =============================================================================

def _num(obj, *names) -> int:
    for n in names:
        v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
        if v:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return 0


def gemini_usage(usage) -> dict | None:
    """Gemini usage_metadata -> {input, output, reasoning, cached, total} (thinking is billed as output)."""
    if not usage:
        return None
    return {"input": _num(usage, "prompt_token_count"), "output": _num(usage, "candidates_token_count"),
            "reasoning": _num(usage, "thoughts_token_count"), "cached": _num(usage, "cached_content_token_count"),
            "total": _num(usage, "total_token_count")}


def groq_usage(usage) -> dict | None:
    """Groq usage -> {input, output, reasoning, cached, total}; output includes reasoning on reasoning models."""
    if not usage:
        return None
    out_details = getattr(usage, "completion_tokens_details", None) or (usage.get("completion_tokens_details")
                                                                        if isinstance(usage, dict) else None)
    in_details = getattr(usage, "prompt_tokens_details", None) or (usage.get("prompt_tokens_details")
                                                                   if isinstance(usage, dict) else None)
    return {"input": _num(usage, "prompt_tokens"), "output": _num(usage, "completion_tokens"),
            "reasoning": _num(out_details, "reasoning_tokens") if out_details else 0,
            "cached": _num(in_details, "cached_tokens") if in_details else 0, "total": _num(usage, "total_tokens")}

def strict_schema(schema: dict) -> dict:
    """A schema in the form Groq's strict mode requires: every object lists all its properties as required and
    allows no others; a property that was optional may also be null."""
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties") or {}
        was = set(out.get("required") or [])
        new_props = {}
        for k, v in props.items():
            v = strict_schema(v)
            if k not in was:
                v = dict(v)
                t = v.get("type")
                if isinstance(t, str):
                    v["type"] = [t, "null"]
                if "enum" in v and None not in v["enum"]:
                    v["enum"] = list(v["enum"]) + [None]
            new_props[k] = v
        out["properties"] = new_props
        out["required"] = list(new_props)
        out["additionalProperties"] = False
    if out.get("type") == "array" and isinstance(out.get("items"), dict):
        out["items"] = strict_schema(out["items"])
    return out


def _ask_for_json(system: str, user: str) -> str:
    """JSON mode wants the prompt to ask for JSON: say so where it does not."""
    return system if "json" in (system + user).lower() else system + "\nAnswer with one JSON object."


class GeminiJSON:
    """Gemini via the google-genai SDK: a JSON answer (with the schema when given) and a thinking level. No
    temperature is sent: Google deprecates and ignores it on Gemini 3.5 and later."""
    provider = "gemini"

    def __init__(self, model: str, client=None, reasoning: str | None = None, api_key_env: str = "GEMINI_API_KEY",
                 settings: dict | None = None):
        self.model = model
        self.settings = dict(settings or {})
        self.reasoning = self.settings.get("thinking_level") or reasoning
        self._client = client
        self.key_env = api_key_env
        if self._client is None:
            key = os.environ.get(api_key_env, "").strip()
            if key:
                try:
                    from google import genai
                    self._client = genai.Client(api_key=key)
                except Exception as exc:
                    log.warning("google-genai unavailable: %s", type(exc).__name__)

    @property
    def available(self) -> bool:
        return self._client is not None

    def call(self, system: str, user: str, max_tokens: int, schema: dict | None) -> tuple[dict, int]:
        """(answer, tokens used incl. thinking) or LLMError."""
        try:
            from google.genai import types
            cfg = {"system_instruction": system, "response_mime_type": "application/json", "max_output_tokens": max_tokens}
            if schema:
                cfg["response_json_schema"] = schema
            if self.reasoning:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=self.reasoning)
            config = types.GenerateContentConfig(**cfg)
        except ImportError:                                  # tests with an injected client and no SDK
            config = {"system_instruction": system, "max_output_tokens": max_tokens, "schema": schema,
                      "thinking_level": self.reasoning}
        try:
            resp = self._client.models.generate_content(model=self.model, contents=user, config=config)
        except LLMError:
            raise
        except Exception as exc:
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            raise classify(int(code) if str(code or "").isdigit() else None, _redact(str(exc)), _retry_after(exc)) from exc
        usage = getattr(resp, "usage_metadata", None)
        tokens = int(getattr(usage, "total_token_count", 0) or 0) if usage else 0
        self.last_usage = gemini_usage(usage)
        text = getattr(resp, "text", None) or ""
        finish = " ".join(str(getattr(c, "finish_reason", "") or "") for c in (getattr(resp, "candidates", None) or []))
        if "MAX_TOKENS" in finish.upper() or str(getattr(resp, "status", "")).lower() == "incomplete":
            raise Truncated(f"cut off at {max_tokens} output tokens (thinking included)", tokens=tokens)
        parsed = parse_json_object(text)
        if parsed is None:
            raise Malformed(f"not a JSON object: {text[:200]}")
        return parsed, tokens or _tokens(system + user + text)


class GroqChatJSON:
    """Groq chat completions (groq SDK): strict JSON schema where the model supports it, else JSON mode; reasoning
    effort and temperature from the settings."""
    provider = "groq"

    def __init__(self, model: str, client=None, reasoning: str | None = None, api_key_env: str = "GROQ_API_KEY",
                 settings: dict | None = None):
        self.model = model
        self.settings = dict(settings or {})
        self.reasoning = self.settings.get("reasoning_effort") or reasoning
        self._client = client
        self.key_env = api_key_env
        if self._client is None:
            key = os.environ.get(api_key_env, "").strip()
            if key:
                try:
                    from groq import Groq
                    self._client = Groq(api_key=key)
                except Exception as exc:
                    log.warning("groq unavailable: %s", type(exc).__name__)

    @property
    def available(self) -> bool:
        return self._client is not None

    def call(self, system: str, user: str, max_tokens: int, schema: dict | None) -> tuple[dict, int]:
        strict = bool(schema) and bool(self.settings.get("strict_schema"))
        kw = {"model": self.model, "max_tokens": max_tokens,
              "messages": [{"role": "system", "content": system if strict else _ask_for_json(system, user)},
                           {"role": "user", "content": user}],
              "response_format": ({"type": "json_schema", "json_schema": {"name": "answer", "strict": True,
                                                                          "schema": strict_schema(schema)}}
                                  if strict else {"type": "json_object"})}
        if self.settings.get("temperature") is not None:
            kw["temperature"] = float(self.settings["temperature"])
        if self.reasoning:
            kw["reasoning_effort"] = self.reasoning
        try:
            resp = self._client.chat.completions.create(**kw)
        except LLMError:
            raise
        except Exception as exc:
            body = getattr(exc, "body", None)
            failed = (body.get("error", body) if isinstance(body, dict) else {}).get("failed_generation") \
                if isinstance(body, dict) else None
            if failed and parse_json_object(failed) is not None:      # JSON mode refused salvageable output: the
                return parse_json_object(failed), _tokens(system + user + failed)   # caller's checks still apply
            code = getattr(exc, "status_code", None)
            raise classify(code, _redact(str(exc)), _retry_after(exc)) from exc
        usage = getattr(resp, "usage", None)
        tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
        self.last_usage = groq_usage(usage)
        choice = resp.choices[0]
        text = choice.message.content or ""
        if str(getattr(choice, "finish_reason", "") or "") == "length":
            raise Truncated(f"cut off at {max_tokens} output tokens (reasoning included)", tokens=tokens)
        parsed = parse_json_object(text)
        if parsed is None:
            raise Malformed(f"not a JSON object: {text[:200]}")
        return parsed, tokens or _tokens(system + user + text)


class OllamaChat:
    """The local model as a provider (OllamaJSON underneath): no quota and no rate limit, the text stays here, and
    the GPU temperature guard runs before every call, as when OllamaJSON is used directly."""
    provider = "ollama"

    def __init__(self, model: str, client=None, **_):
        self.model = model
        self._llm = client if client is not None else OllamaJSON(model=model)

    @property
    def available(self) -> bool:
        return bool(self._llm and self._llm.available)

    def call(self, system: str, user: str, max_tokens: int, schema: dict | None) -> tuple[dict, int]:
        if hasattr(self._llm, "_ask"):
            wait_if_hot()                                    # never load the GPU further while it is hot
            answer = self._llm._ask(system, user, max_tokens, schema)
        else:
            answer = self._llm.ask(system, user, max_tokens, schema)
        if answer is None:
            raise Unavailable("no answer from the local model")
        return answer, _tokens(system + user + json.dumps(answer))


_SECRET = re.compile(r"(gsk_[A-Za-z0-9]{8,}|AIza[0-9A-Za-z_\-]{20,}|(?i:api[_-]?key)[=: ]+\S+)")


def _redact(text: str) -> str:
    """No API key in an error message, a log or a trail."""
    return _SECRET.sub("[redacted]", text or "")


def _retry_after(exc) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        v = headers.get("retry-after") or headers.get("Retry-After")
        return float(v) if v is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


PROVIDERS = {"gemini": GeminiJSON, "groq": GroqChatJSON, "ollama": OllamaChat}


# =============================================================================
# The router
# =============================================================================

MIN_ANSWER_TOKENS = 512        # below this an answer cannot be written: wait for the minute or use another model


class Router:
    """ask() like OllamaJSON's, over the models of one route."""
    records_calls = True                                # record_call is made here, with the model that answered

    def __init__(self, agent: str, models: list[str], registry: ModelRegistry, ledger_: QuotaLedger | None = None,
                 clients: dict | None = None, sleep=time.sleep, max_calls: int = 1000, dropped: list[str] | None = None):
        self.agent, self.label = agent, agent
        self.registry = registry
        self.ledger = ledger_ or QuotaLedger(Path(os.environ.get("LLM_QUOTA_LEDGER", LEDGER_FILE)), registry=registry)
        self.sleep = sleep
        self.max_calls, self.calls_made = max_calls, 0
        self.order = list(models)
        self.dropped = list(dropped or [])
        self.down: dict[str, str] = {}                  # model -> why it is not used again in this run
        self.clients = {}
        # model -> its credential pools, in order: [{"env": key variable, "project": quota boundary, "client"}]. A
        # backup pool answers only when every pool before it is down for AVAILABILITY or a refused key - never
        # because a pool's per-minute or daily limit was reached (that would be getting round the provider's limits)
        self.pools: dict[str, list[dict]] = {}
        self.pool_down: dict[tuple, str] = {}           # (model, key variable) -> why it is not used again
        for m in models:
            spec = registry.spec(m)
            injected = (clients or {}).get(m)
            if spec["provider"] == "ollama":
                self.clients[m] = OllamaChat(m.split(":", 1)[1], client=injected)
                self.pools[m] = [{"env": "", "project": "local", "client": self.clients[m]}]
                continue
            pools = []
            for n, env in enumerate(registry.key_envs(agent, spec["provider"])):
                inj = injected if n == 0 else (clients or {}).get(f"{m}@{env}")
                pools.append({"env": env, "project": registry.project(agent, spec["provider"], env),
                              "client": PROVIDERS[spec["provider"]](m, client=inj, api_key_env=env,
                                                                    settings=registry.settings(agent, m))})
            self.pools[m] = pools
            self.clients[m] = pools[0]["client"]
        self.used = Counter()                           # model -> answers given
        self.last_used: dict = {}
        self.events: list[dict] = []                    # every fallback, with its reason
        self.answered_pool: dict | None = None          # the pool of the last answer (project and variable name)
        # agents whose next pool (a separate account) may answer once a pool's DAILY limit is reached - only where
        # the user has decided so in config/llm_models.json (daily_limit_failover); per-minute limits still wait
        self.day_failover = bool((registry.data.get("daily_limit_failover") or {}).get(agent))

    def _day_full(self, m: str, pool: dict) -> bool:
        return self.registry.models.get(m, {}).get("provider") != "ollama" and             self.ledger.check(m, 0, self.agent, pool["env"] or None)[0] == "day"

    # ── what the cache and the agents read ───────────────────────────────────
    def active_pool(self, m: str) -> dict | None:
        """The pool that answers for this model now: the first that is not down (availability or a refused key) and
        has a client. A pool that only reached its quota is NOT down: no later pool is used in its place."""
        full = None
        for p in self.pools.get(m, []):
            if (m, p["env"]) in self.pool_down or not p["client"].available:
                continue
            if self.day_failover and self._day_full(m, p):
                full = full or p                    # this account's day is used up: the next account, if any
                continue
            return p
        return full

    def usable(self) -> list[str]:
        out = []
        for m in self.order:
            pool = self.active_pool(m)
            if m in self.down or pool is None:
                continue
            state, _ = self.ledger.check(m, 0, self.agent, pool["env"]) \
                if self.registry.models[m].get("provider") != "ollama" else ("ok", 0)
            if state == "day":
                continue
            out.append(m)
        return out

    @property
    def model(self) -> str | None:
        """The model that would answer now (the cache keys answers by it)."""
        u = self.usable()
        return u[0] if u else (self.order[0] if self.order else None)

    @property
    def available(self) -> bool:
        return bool(self.usable())

    @property
    def context_tokens(self) -> int:
        m = self.model
        return int(self.registry.models.get(m, {}).get("context") or 8192) if m else 8192

    @property
    def local(self) -> bool:
        """The model that would answer now is a local one (small context): the agents keep their prompts compact."""
        m = self.model
        return bool(m and self.registry.models.get(m, {}).get("provider") == "ollama")

    def settings_fingerprint(self, model: str | None = None) -> str:
        """What changes an answer besides the prompt (for the cache key): temperature, thinking, reasoning, strict."""
        m = model or self.model
        if not m or self.registry.models.get(m, {}).get("provider") == "ollama":
            return ""
        st = self.registry.settings(self.agent, m)
        return json.dumps({k: st.get(k) for k in ("temperature", "thinking_level", "reasoning_effort", "strict_schema")},
                          sort_keys=True)

    def make_room(self) -> None:
        for m in self.order:
            c = self.clients[m]
            if isinstance(c, OllamaChat) and hasattr(c._llm, "make_room"):
                c._llm.make_room()

    def unload(self) -> None:
        for m in self.order:
            c = self.clients[m]
            if isinstance(c, OllamaChat) and hasattr(c._llm, "unload"):
                c._llm.unload()

    # ── asking ───────────────────────────────────────────────────────────────
    def _skip(self, m: str, why: str, down: bool = True) -> None:
        if down:
            self.down[m] = why
        self.events.append({"model": m, "why": why, "at": time.time()})
        note(self.label, "model", m, "changed", why, "next model in the route")
        log.warning("%s: %s - %s", self.label, m, why)

    def budget(self, m: str, max_tokens: int, prompt_tokens: int) -> int | None:
        """The answer budget for this model: the caller's, raised to the model's answer_budget (a thinking model
        spends part of it thinking), within its max output; for Groq, within what the minute's tokens leave after
        the prompt. None if not even MIN_ANSWER_TOKENS fit."""
        spec = self.registry.models[m]
        st = self.registry.settings(self.agent, m)
        out = max(max_tokens, int(st.get("answer_budget") or 0))
        out = min(out, int(spec.get("max_output") or out))
        tpm = self.registry.limit(m, "tpm")
        if spec.get("reserve_max_tokens") and tpm and tpm - prompt_tokens - 100 < out:
            out = tpm - prompt_tokens - 100
            if out < min(MIN_ANSWER_TOKENS, max_tokens):         # squeezed below a usable answer by the minute
                return None
        return out

    def ask(self, system: str, user: str, max_tokens: int = 4096, schema: dict | None = None) -> dict | None:
        if self.calls_made >= self.max_calls:
            log.warning("%s: call budget (%d) used up", self.label, self.max_calls)
            return None
        first = self.model
        for m in list(self.order):
            if m in self.down or self.active_pool(m) is None:
                continue
            spec = self.registry.models[m]
            prompt_tokens = _tokens(system + user)
            if prompt_tokens + MIN_ANSWER_TOKENS > int(spec.get("context") or 8192):
                self._skip(m, f"the prompt (~{prompt_tokens} tokens) does not fit its context", down=False)
                continue
            out_tokens = self.budget(m, max_tokens, prompt_tokens)
            if out_tokens is None:
                self._skip(m, f"the prompt (~{prompt_tokens} tokens) leaves no room for an answer in its "
                              f"per-minute token limit", down=False)
                continue
            answer = self._ask_one(m, spec, system, user, out_tokens, schema, prompt_tokens)
            if answer is not None:
                self.used[m] += 1
                pool = self.answered_pool or {}
                self.last_used = {"model": m, "provider": spec["provider"], "family": spec["family"],
                                  # the quota boundary that answered (a project / organisation name, never a key)
                                  "credential_pool": pool.get("project"), "credential_env": pool.get("env"),
                                  "pool_failover_from": pool.get("failover_from"),
                                  "usage": pool.get("usage"),
                                  "fallback_from": first if m != first else None,
                                  "fallback_reason": "; ".join(e["why"] for e in self.events[-3:]) if m != first else None}
                record_call(self.label, m, system, user, answer)
                return answer
        self.last_used = {"model": None, "fallback_reason": "no model in the route could answer"}
        record_call(self.label, None, system, user, None)
        return None

    def _estimate(self, spec, prompt_tokens, out_tokens) -> int:
        return prompt_tokens + (out_tokens if spec.get("reserve_max_tokens") else min(out_tokens, 1500))

    def _ask_one(self, m, spec, system, user, out_tokens, schema, prompt_tokens) -> dict | None:
        """Ask model m on its active credential pool; if that pool is unavailable or its key is refused, the same
        question goes to the next pool (the questions already answered are kept - nothing restarts). Quota limits
        never move a question to another pool."""
        self.answered_pool = None
        failed_from = None
        while True:
            pool = self.active_pool(m)
            if pool is None:
                self._skip(m, "every credential pool for it is unavailable or refused")
                return None
            outcome, value = self._ask_pool(m, pool, spec, system, user, out_tokens, schema, prompt_tokens)
            if outcome == "answer":
                self.answered_pool = {"project": pool["project"], "env": pool["env"], "failover_from": failed_from,
                                      "usage": getattr(pool["client"], "last_usage", None)}
                return value
            if outcome == "failover":
                self.pool_down[(m, pool["env"])] = value
                nxt = self.active_pool(m)
                if nxt is None:
                    self._skip(m, value)
                    return None
                failed_from = failed_from or pool["project"]
                self.events.append({"model": m, "why": f"credential pool {pool['project']}: {value}", "at": time.time(),
                                    "failover_to": nxt["project"]})
                kind = ("daily limit - this agent may use its next account (daily_limit_failover)"
                        if "daily limit" in value else "availability or a refused key - not a quota limit")
                note(self.label, "credential pool", f"{m} on {pool['project']}", "changed",
                     f"{value} ({kind})", f"the same question on {nxt['project']}")
                continue
            return None                                       # a quota limit, a refusal, a bad answer: as before

    def _ask_pool(self, m, pool, spec, system, user, out_tokens, schema, prompt_tokens) -> tuple[str, object]:
        """("answer", answer) | ("failover", why) when this pool is unavailable or its key refused | ("stop", None)."""
        local = spec["provider"] == "ollama"
        env = pool["env"] or None
        client = pool["client"]
        minute_tries = unavailable_tries = malformed_tries = truncated_tries = 0
        delay = 2.0
        while True:
            estimate = self._estimate(spec, prompt_tokens, out_tokens)
            if not local:
                state, value = self.ledger.wait_for(m, estimate, MAX_WAIT_SEC, self.agent, env)
                if state == "day":
                    if self.day_failover:
                        return "failover", "its daily limit is reached (ledger)"
                    self._skip(m, "its daily limit is reached (ledger)", down=False)
                    return "stop", None
                if state == "wait":
                    self._skip(m, f"no free minute slot within {MAX_WAIT_SEC:.0f} s", down=False)
                    return "stop", None
            self.calls_made += 1
            try:
                answer, tokens = client.call(system, user, out_tokens, schema)
                if not local:
                    self.ledger.record(m, tokens or estimate, self.label, env, getattr(client, "last_usage", None))
                return "answer", answer
            except Truncated as exc:
                if not local:
                    self.ledger.record(m, exc.tokens or estimate, self.label, env, getattr(client, "last_usage", None))      # it was spent all the same
                truncated_tries += 1
                bigger = min(out_tokens * 2, int(spec.get("max_output") or out_tokens))
                tpm = self.registry.limit(m, "tpm")
                if spec.get("reserve_max_tokens") and tpm:
                    bigger = min(bigger, tpm - prompt_tokens - 100)
                if truncated_tries > 1 or bigger <= out_tokens:
                    self._skip(m, f"its answer was cut off at {out_tokens} tokens", down=False)
                    return "stop", None
                note(self.label, "model", m, "sent_back", f"answer cut off at {out_tokens} tokens", f"again with {bigger}")
                out_tokens = bigger
            except MinuteLimit as exc:
                if not local:
                    self.ledger.record(m, 0, self.label, env)
                minute_tries += 1
                if minute_tries > MAX_MINUTE_RETRIES:
                    self._skip(m, "rate limited (per minute) again and again", down=False)
                    return "stop", None
                self.sleep(min(exc.retry_after or 20.0, MAX_WAIT_SEC))
            except DayLimit:
                self.ledger.mark_exhausted(m, agent=self.agent, pool=env)
                if self.day_failover:
                    return "failover", "the provider says its daily limit is reached"
                self._skip(m, "the provider says its daily limit is reached", down=False)
                return "stop", None
            except Unavailable as exc:
                unavailable_tries += 1
                if unavailable_tries >= MAX_UNAVAILABLE_RETRIES:
                    return "failover", f"unavailable ({str(exc)[:80]})"
                self.sleep(min(exc.retry_after or delay, 60))
                delay *= 2
            except BadKey as exc:
                return "failover", f"the API key was refused ({str(exc)[:80]})"
            except UnknownModel as exc:
                self._skip(m, f"the provider does not know this model id ({str(exc)[:80]})")
                return "stop", None
            except TooLong as exc:
                self._skip(m, f"the prompt is too long for it ({str(exc)[:80]})", down=False)
                return "stop", None
            except BadRequest as exc:
                self._skip(m, f"the request was refused ({str(exc)[:80]})", down=False)
                return "stop", None
            except Malformed:
                malformed_tries += 1
                if malformed_tries >= 2:
                    self._skip(m, "its answer was not JSON twice", down=False)
                    return "stop", None


# =============================================================================
# Which client an agent gets
# =============================================================================

_DEFAULT_LOCAL = {"critique": CRITIQUE_MODEL}


def routing_mode() -> str:
    if _flag("LLM_LOCAL_ONLY"):
        return "local"
    return os.environ.get("LLM_ROUTING", "local").strip().lower()


def make_llm(agent: str, model: str | None = None, enabled: bool = True, registry: ModelRegistry | None = None,
             clients: dict | None = None, ledger_: QuotaLedger | None = None, sleep=time.sleep):
    """The client an agent asks. LLM_ROUTING=local (default): OllamaJSON on `model` or the agent's usual model, as
    before. LLM_ROUTING=cloud: a Router over the agent's route in config/llm_models.json (an explicit `model` that is
    in the registry is put first). LLM_LOCAL_ONLY=1 always means local."""
    if routing_mode() != "cloud":
        return OllamaJSON(model=model or _DEFAULT_LOCAL.get(agent, OLLAMA_MODEL), enabled=enabled)
    reg = registry or ModelRegistry()
    models, dropped = reg.route(agent, local_only=_flag("LLM_LOCAL_ONLY"), zero_cost=_flag("LLM_ZERO_COST", "1"))
    if model and model in reg.models and model not in models:
        forbidden = reg.families(reg.data.get("critique_independent_of", [])) if agent == "critique" else set()
        local_ok = not _flag("LLM_LOCAL_ONLY") or reg.models[model].get("provider") == "ollama"
        free_ok = reg.models[model].get("free") or not _flag("LLM_ZERO_COST", "1")
        if reg.models[model]["family"] not in forbidden and local_ok and free_ok:
            models = [model] + models
        else:
            dropped.append(f"{model}: asked for, but not allowed here")
    if _flag("LLM_PIN_PREFERRED") and len(models) > 1:
        # benchmarks and controlled runs: only the preferred model. When its quota is used up the agent stops (its
        # answers so far are cached) and a later run resumes - never a quiet switch to a weaker model
        dropped += [f"{m}: LLM_PIN_PREFERRED - only the preferred model is used" for m in models[1:]]
        models = models[:1]
    for d in dropped:
        log.warning("%s route: %s", agent, d)
    if not enabled or not models:
        return OllamaJSON(model=model or _DEFAULT_LOCAL.get(agent, OLLAMA_MODEL), enabled=False)
    return Router(agent, models, reg, ledger_, clients, sleep, dropped=dropped)


def make_escalation(registry: ModelRegistry | None = None, clients: dict | None = None, ledger_: QuotaLedger | None = None,
                    sleep=time.sleep):
    """The escalation client (a stronger model for questions the agent's own model failed twice), or None: only in
    cloud mode, never in local-only mode, and bounded by escalation_max_calls."""
    if routing_mode() != "cloud" or not _flag("LLM_ESCALATE"):
        return None
    reg = registry or ModelRegistry()
    models, _ = reg.route("escalation", zero_cost=_flag("LLM_ZERO_COST", "1"))
    if not models:
        return None
    r = Router("timeline", models, reg, ledger_, clients, sleep, max_calls=reg.escalation_max)   # the Timeline's key
    r.label = "escalation"
    return r if r.available else None
