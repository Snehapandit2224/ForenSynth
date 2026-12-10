"""
ForenSynth - the LLM clients every agent uses, and the checks of what an LLM
says against its source.

  GroqJSON     the cloud model (Groq) - the field agents (FIR, text, audio)
  OllamaJSON   a local model (Ollama, qwen3.5:9b by default) - Case Brief, ER,
               and the reasoning agents after them
Both always ask for a JSON object and never raise: any failure (no key, no
server, rate limit, unparseable reply) returns None, and the caller does
without.

  verify_quote      is this quote really in the source? (exact after
                    whitespace/case normalisation, else a close fuzzy match)
  ungrounded_words  which words of an LLM's sentence the source never uses
An LLM may READ the evidence for us, never ADD to it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

from rapidfuzz import fuzz

try:
    from groq import Groq as _GroqClient  # type: ignore
    _GROQ_AVAILABLE = True
except ImportError:
    _GroqClient = None  # type: ignore
    _GROQ_AVAILABLE = False

import sys as _sys  # noqa: E402

if str(Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
import execution_profile as _profile  # noqa: E402


def fill_from_env_file(path) -> list:
    """After load_dotenv: a variable that exists but is EMPTY (e.g. set blank in Windows) takes the .env value.
    load_dotenv never overrides an existing variable, so a blank one silently hid the key. A non-empty value set
    in the shell still wins. Returns the names filled (never their values)."""
    try:
        from dotenv import dotenv_values
    except ImportError:
        return []
    filled = []
    for k, v in (dotenv_values(path) or {}).items():
        if v and k in os.environ and not os.environ[k].strip():
            os.environ[k] = v
            filled.append(k)
    return filled


_profile.snapshot()                     # what the shell set, before .env is read (the shell wins over the profile)
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parents[1] / ".env")
except ImportError:
    pass
fill_from_env_file(Path(__file__).parents[1] / ".env")
_profile.apply()                        # FORENSYNTH_PROFILE: baseline (default) | optimized - before any agent reads it

log = logging.getLogger("forensynth.llm_client")

GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
# The audio agent uses Groq's larger model: a spoken interview is harder to read
# (who "he" is, answers that only make sense with the question), and on a test
# interview the 20b model made the witness the doer of what "he" did and dated
# nothing, while the 120b model got the doers and times right.
AUDIO_GROQ_MODEL = os.environ.get("AUDIO_GROQ_MODEL", "openai/gpt-oss-120b")
# Groq gives each model its own daily allowance: when the FIR / text model's is
# used up, they carry on with this one (and the audio agent with GROQ_MODEL)
GROQ_FALLBACK_MODEL = os.environ.get("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")

# Fuzzy partial-match threshold for an evidence quote that isn't an exact
# substring. 90 tolerates small LLM edits (punctuation, a fixed typo) but
# rejects a paraphrase.
QUOTE_MATCH_THRESHOLD = 90

# Groq free-tier tokens-per-minute for gpt-oss-120b. Override with GROQ_TPM_LIMIT on a paid tier.
TPM_LIMIT = int(os.environ.get("GROQ_TPM_LIMIT", "8000"))


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    # models write typographic dashes ("two‑wheeler") the source doesn't
    text = re.sub("[‐-―−]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def verify_quote(quote: str | None, source: str) -> bool:
    """True if `quote` actually appears in `source` (see module docstring).
    A quote stitched from several passages with "..." passes only if every
    part does."""
    if not quote or not str(quote).strip():
        return False
    # quotation marks inside a quote come back in another style, or not at all
    s = re.sub("[\"'`]", "", _norm(source))
    parts = [p.strip(" .,;:") for p in re.split(r"\.{3,}|…", re.sub("[\"'`]", "", _norm(str(quote))))]
    parts = [p for p in parts if p]
    if not parts or all(len(p) < 3 for p in parts):
        return False
    return all(p in s or fuzz.partial_ratio(p, s) >= QUOTE_MATCH_THRESHOLD
               for p in parts if len(p) >= 3)


_STOPWORDS = {
    "the", "and", "with", "was", "were", "who", "that", "this", "from", "into", "onto", "about",
    "wearing", "carrying", "person", "man", "men", "woman", "unknown", "described", "approx",
    "approximately", "years", "year", "aged", "having", "their", "they", "his", "her", "one", "two",
    # role vocabulary the model legitimately uses to describe people
    "informant", "complainant", "victim", "witness", "suspect", "accused", "relative", "of",
}


def ungrounded_words(fragment: str | None, source: str) -> list[str]:
    """Content words in an LLM-written fragment (e.g. a person's
    description) that never appear in the source - the cheap check for
    invented detail ('tall', 'bearded') in text that isn't a verbatim quote."""
    src = set(re.findall(r"[a-z0-9]+", _norm(source)))
    words = re.findall(r"[a-z0-9]+", _norm(fragment or ""))

    def present(w: str) -> bool:
        if w in src or w.rstrip("s") in src or f"{w}s" in src:
            return True
        # spelling variants (neighbor/neighbour, grey/gray)
        return any(fuzz.ratio(w, x) >= 85 for x in src if x[:1] == w[:1] and abs(len(x) - len(w)) <= 2)

    return [w for w in words if len(w) > 2 and w not in _STOPWORDS and not present(w)]


def parse_json_object(text: str) -> dict | None:
    """Tolerant JSON-object parser - strips code fences and falls back to the
    outermost {...} span if the model wrapped its answer in prose."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"```\s*$", "", text, flags=re.MULTILINE).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _count_usage(model: str, tokens, system: str, user: str, agent: str) -> None:
    """Count one call in the shared quota ledger (llm_router), so that the field agents' use of a model is seen by
    the agents that share its quota. Never raises; LLM_QUOTA_LEDGER=off turns it off."""
    if os.environ.get("LLM_QUOTA_LEDGER", "").lower() == "off":
        return
    try:
        from llm_router import record_usage
        record_usage(model, int(tokens or (len(system) + len(user)) / 3.5), agent)
    except Exception as exc:                              # counting must never stop an agent
        log.debug("quota ledger: %s", exc)


MIN_GROQ_ANSWER = 512


def _redact(text: str) -> str:
    try:
        from llm_router import _redact as r
        return r(text)
    except Exception:
        return text


def _groq_key(agent: str | None) -> tuple[str, str]:
    """(key, variable name) for a field agent: its own (GROQ_FIR_API_KEY ...) or the shared GROQ_API_KEY."""
    try:
        from llm_router import key_for
        return key_for(agent or "", "groq")
    except Exception:
        return os.environ.get("GROQ_API_KEY", "").strip(), "GROQ_API_KEY"


def _ledger_tpm(model: str) -> int | None:
    """The provider's own per-minute token limit for this model, as the registry gives it (no safety margin): the
    ledger lets one request use a whole empty minute, and keeps the margin for the minute's running total."""
    if os.environ.get("LLM_QUOTA_LEDGER", "").lower() == "off":
        return None
    try:
        from llm_router import ledger
        return ledger().registry.models.get(model, {}).get("tpm") or None
    except Exception:
        return None


def _reserve(model: str, tokens: int, agent: str) -> tuple[str, float]:
    try:
        from llm_router import reserve
        return reserve(model, tokens, agent)
    except Exception:
        return "ok", 0.0


def _groq_temperature(model: str) -> float:
    try:
        from llm_router import ModelRegistry
        t = ModelRegistry().settings("", model).get("temperature")
        return 0.0 if t is None else float(t)
    except Exception:
        return 0.0


def _groq_first_effort(agent: str, model: str) -> str:
    """The reasoning effort of a question's first attempt: the agent's setting in the registry (agent_settings), else
    medium. Retries always reason less (low)."""
    try:
        from llm_router import ModelRegistry
        e = ModelRegistry().settings(agent or "", model).get("reasoning_effort")
        return str(e) if e in ("low", "medium", "high") else "medium"
    except Exception:
        return "medium"


class GroqJSON:
    """Budgeted Groq JSON-mode caller. `available` is False when there is no
    key / no groq package / --no-llm, and callers must handle that."""

    def __init__(self, model: str = GROQ_MODEL, enabled: bool = True,
                 max_calls: int = 20, min_interval_sec: float = 3.0, fallback_model: str | None = None,
                 agent: str | None = None):
        self.model = model
        # used when `model`'s daily token limit is reached (Groq's free tier
        # gives each model its own daily allowance)
        self.fallback_model = fallback_model if fallback_model and fallback_model != model else None
        self.max_calls = max_calls
        self.min_interval_sec = min_interval_sec
        self.calls_made = 0
        self._last_call = 0.0
        self._client = None
        if agent:
            self.label = agent
        key, self.key_env = _groq_key(agent)
        if enabled and _GROQ_AVAILABLE:
            if key:
                self._client = _GroqClient(api_key=key)
            else:
                log.warning("%s not set - LLM extraction disabled, using fallback.", self.key_env)

    @property
    def available(self) -> bool:
        return self._client is not None

    label = "unlabelled"             # which agent is asking: set by the agent, for the reasoning trail

    def ask(self, system: str, user: str, max_tokens: int = 4096, schema: dict | None = None) -> dict | None:
        # `schema` is accepted for the same ask() as the other clients; Groq's JSON mode is used either way
        was_available = self.available
        answer = self._ask(system, user, max_tokens)
        if was_available:                     # also when this question switched the client off (a daily limit)
            record_call(self.label, self.model, system, user, answer)
        return answer

    def _ask(self, system: str, user: str, max_tokens: int = 4096) -> dict | None:
        if not self.available:
            return None
        if self.calls_made >= self.max_calls:
            log.warning("LLM call budget (%d) exhausted - using fallback.", self.max_calls)
            return None
        # Groq counts prompt + max_tokens against the per-minute token limit
        # (8000 on the free tier), so a large max_tokens gets a request
        # rejected outright (HTTP 413) even when the real answer is short.
        prompt_est = int((len(system) + len(user)) / 3.2)
        # one request may use the provider's whole minute (the ledger sends it into an empty minute); the safety
        # margin is kept for the minute's running total, not for the size of one request
        tpm = min(TPM_LIMIT, _ledger_tpm(self.model) or TPM_LIMIT)
        first_effort = _groq_first_effort(self.label, self.model)
        if "json" not in (system + user).lower():
            # Groq refuses JSON mode (400) unless the messages say "json" somewhere
            system = system.rstrip() + "\nAnswer in JSON."
        max_tokens = min(max_tokens, tpm - prompt_est - 200)
        if max_tokens < MIN_GROQ_ANSWER:
            # no forced minimum: a request bigger than the minute's tokens is refused by Groq (413) all the same
            log.warning("The prompt (~%d tokens) leaves no room for an answer within %d tokens a minute.", prompt_est, tpm)
            note(self.label, "model", self.model, "refused", "the prompt leaves no room for an answer in the "
                 "per-minute token limit")
            return None
        for attempt in range(3):
            # the shared ledger: wait while this model's minute is full; stop when its day is used up
            state, _ = _reserve(self.model, prompt_est + max_tokens, self.label)
            if state == "day":
                if self.fallback_model:
                    note(self.label, "model", self.model, "changed", "its daily limit is reached (ledger)", self.fallback_model)
                    self.model, self.fallback_model = self.fallback_model, None
                    continue
                log.warning("Daily limit for %s reached (ledger) - no more LLM calls in this run.", self.model)
                note(self.label, "model", self.model, "refused", "its daily limit is reached (ledger): no more "
                     "model calls in this run - the rest is read by rules")
                self._client = None
                return None
            if state == "wait":
                log.warning("No free minute slot for %s - skipping this question.", self.model)
                return None
            wait = self.min_interval_sec - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self.calls_made += 1
            self._last_call = time.time()
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    response_format={"type": "json_object"},
                    temperature=_groq_temperature(self.model),
                    max_tokens=max_tokens,
                    # Retries think less: long reasoning is what eats the token
                    # budget and truncates the JSON in the first place.
                    reasoning_effort=first_effort if attempt == 0 else "low",
                )
                _count_usage(self.model, getattr(getattr(resp, "usage", None), "total_tokens", None),
                             system, user, self.label)
                if str(getattr(resp.choices[0], "finish_reason", "") or "") == "length":
                    # cut off: reasoning counts towards max_tokens; the retry reasons less (below)
                    log.warning("Answer cut off at %d tokens (attempt %d).", max_tokens, attempt + 1)
                    continue
                parsed = parse_json_object(resp.choices[0].message.content or "")
                if parsed is not None:
                    return parsed
                log.warning("LLM returned unparseable JSON (attempt %d).", attempt + 1)
            except Exception as exc:  # rate limit, network, invalid JSON-mode output...
                msg = str(exc)
                # Groq rejects JSON-mode output it can't validate but returns it
                # as failed_generation - often salvageable (e.g. trailing prose).
                body = getattr(exc, "body", None)
                failed = (body.get("error", body) if isinstance(body, dict) else {}).get("failed_generation")
                if failed:
                    parsed = parse_json_object(failed)
                    if parsed is not None:
                        log.info("Recovered JSON from failed_generation (attempt %d).", attempt + 1)
                        return parsed
                log.warning("LLM call failed (attempt %d): %s", attempt + 1, _redact(msg)[:200])
                note(self.label, "model", self.model, "failed", f"attempt {attempt + 1}: {_redact(msg)[:200]}")
                if "per day" in msg:
                    # waiting seconds cannot help
                    if self.fallback_model:
                        log.warning("Daily Groq limit reached for %s - continuing with %s.", self.model, self.fallback_model)
                        note(self.label, "model", self.model, "changed", "its daily token limit was reached", self.fallback_model)
                        self.model, self.fallback_model = self.fallback_model, None
                        continue
                    log.warning("Daily Groq limit reached - no more LLM calls in this run.")
                    note(self.label, "model", self.model, "refused", "Groq says its daily limit is reached: no more "
                         "model calls in this run - the rest is read by rules")
                    self._client = None
                    return None
                m = re.search(r"Limit (\d+), Requested (\d+)", msg)
                if m:   # request too large for the TPM window - shrink the answer budget
                    max_tokens = max_tokens - (int(m.group(2)) - int(m.group(1))) - 300
                    if max_tokens < MIN_GROQ_ANSWER:
                        return None
                time.sleep(15 if "rate" in msg.lower() else 2)
            if self.calls_made >= self.max_calls:
                break
        return None


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
# The Critique's model: a different family from the agents it checks, so that
# it does not share their blind spots. Falls back to OLLAMA_MODEL if not pulled.
CRITIQUE_MODEL = os.environ.get("CRITIQUE_MODEL", "llama3.1:8b")
# How long Ollama keeps a model in memory after a request. ER, Timeline and
# Roles run one after the other on the same model: it stays loaded between
# them, and is freed only when another model is needed (make_room) or at the
# end of a run (unload_all).
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")


# The GPU's safety: before every local model call, if the GPU is at or above
# GPU_MAX_TEMP (deg C), wait until it is down to GPU_RESUME_TEMP. A run gets
# slower, never hotter. No nvidia-smi (no NVIDIA GPU): no check.
GPU_MAX_TEMP = int(os.environ.get("GPU_MAX_TEMP", "83"))
GPU_RESUME_TEMP = int(os.environ.get("GPU_RESUME_TEMP", "72"))
GPU_MAX_WAIT_SEC = int(os.environ.get("GPU_MAX_WAIT_SEC", "900"))


def gpu_temperature() -> int | None:
    import shutil
    import subprocess
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return max(int(x) for x in out.split() if x.strip().isdigit())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wait_if_hot() -> None:
    """Pause while the GPU is too hot (see GPU_MAX_TEMP)."""
    t = gpu_temperature()
    if t is None or t < GPU_MAX_TEMP:
        return
    log.warning("GPU at %d C (limit %d C): pausing until it is down to %d C", t, GPU_MAX_TEMP, GPU_RESUME_TEMP)
    waited = 0
    while t is not None and t > GPU_RESUME_TEMP and waited < GPU_MAX_WAIT_SEC:
        time.sleep(15)
        waited += 15
        t = gpu_temperature()
    log.warning("GPU at %s C after %d s: going on", t, waited)


def _ollama(path: str, body: dict | None = None, timeout: float = 30) -> dict:
    req = urllib.request.Request(OLLAMA_URL + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def loaded_models() -> list[str]:
    """The models Ollama has in memory now."""
    try:
        return [m.get("name") or m.get("model") for m in _ollama("/api/ps", None, 5).get("models", [])]
    except (OSError, ValueError):
        return []


def unload_model(name: str) -> None:
    try:
        _ollama("/api/generate", {"model": name, "keep_alive": 0}, 30)
    except (OSError, ValueError) as exc:
        log.warning("Could not unload %s: %s", name, exc)


def unload_all() -> None:
    """Free the GPU: at the end of a run, and before the field agents (Whisper needs it)."""
    for name in loaded_models():
        unload_model(name)


class OllamaJSON:
    """The same ask() on a local Ollama model: no key, no daily limit, and the
    text stays on this machine. Failures return None, as with GroqJSON."""

    local = True                     # small context: agents keep prompts compact and ask one item at a time

    def __init__(self, model: str = OLLAMA_MODEL, enabled: bool = True, max_calls: int = 500):
        self.model, self.max_calls, self.calls_made = model, max_calls, 0
        self._up = enabled and self._has_model()

    def _post(self, path: str, body: dict | None, timeout: float) -> dict:
        req = urllib.request.Request(OLLAMA_URL + path, json.dumps(body).encode() if body is not None else None,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _has_model(self) -> bool:
        try:
            names = {m["name"] for m in self._post("/api/tags", None, 5).get("models", [])}
        except (OSError, ValueError) as exc:
            log.warning("Ollama is not running at %s (%s).", OLLAMA_URL, exc)
            return False
        if self.model not in names and f"{self.model}:latest" not in names:
            log.warning("Ollama has no model %s - run: ollama pull %s", self.model, self.model)
            return False
        return True

    @property
    def available(self) -> bool:
        return self._up

    def make_room(self) -> None:
        """Unload every OTHER model, so that only this one is in GPU memory.
        The same model already loaded stays: no reload between agents."""
        if self._up:
            for name in loaded_models():
                if name not in (self.model, f"{self.model}:latest"):
                    unload_model(name)

    def unload(self) -> None:
        """Free the GPU now instead of after the keep-alive time."""
        if self._up:
            try:
                self._post("/api/generate", {"model": self.model, "keep_alive": 0}, 30)
            except (OSError, ValueError) as exc:
                log.warning("Could not unload %s: %s", self.model, exc)

    label = "unlabelled"             # which agent is asking: set by the agent, for the reasoning trail

    def ask(self, system: str, user: str, max_tokens: int = 4096, schema: dict | None = None) -> dict | None:
        if self.available:
            wait_if_hot()                    # never load the GPU further while it is hot
        answer = self._ask(system, user, max_tokens, schema)
        if self.available:
            record_call(self.label, self.model, system, user, answer)
        return answer

    def _ask(self, system: str, user: str, max_tokens: int = 4096, schema: dict | None = None) -> dict | None:
        """`schema`: a JSON schema the answer is forced into."""
        if not self.available:
            return None
        # Ollama silently cuts a prompt that does not fit its context
        room = OLLAMA_NUM_CTX - int((len(system) + len(user)) / 3.0)
        if room < 700:
            log.warning("Prompt too long for num_ctx=%d - raise OLLAMA_NUM_CTX.", OLLAMA_NUM_CTX)
            return None
        for attempt in range(2):
            if self.calls_made >= self.max_calls:
                log.warning("LLM call budget (%d) exhausted.", self.max_calls)
                return None
            self.calls_made += 1
            try:
                r = self._post("/api/chat", {
                    "model": self.model, "stream": False, "think": False, "format": schema or "json",
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                    "options": {"num_ctx": OLLAMA_NUM_CTX, "temperature": 0.0 if attempt == 0 else 0.3, "seed": 1 + attempt,
                                "num_predict": min(max_tokens, room)},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, 600)
            except (OSError, ValueError) as exc:
                log.warning("Ollama call failed (attempt %d): %s", attempt + 1, str(exc)[:200])
                continue
            if r.get("done_reason") == "length":
                log.warning("Ollama answer was cut off (attempt %d).", attempt + 1)
                continue
            parsed = parse_json_object((r.get("message") or {}).get("content") or "")
            if parsed is not None:
                return parsed
            log.warning("Ollama returned unparseable JSON (attempt %d).", attempt + 1)
        return None


# =============================================================================
# For the reasoning agents (ER, Timeline ...): a cache, and checked reasons
# =============================================================================

CACHE_VERSION = 2              # bump when what an answer means changes, though the prompts do not


def CACHE_ON() -> bool:
    """LLM_CACHE=off: answers are neither read from nor written to the cache (benchmarks)."""
    return os.environ.get("LLM_CACHE", "on").strip().lower() not in ("off", "0", "false", "no")


def _schema_hash(schema) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()[:12] if schema else "-"


class CachedLLM:
    """Same question -> same answer, from disk: a rerun asks only what is new.

    An answer is kept under (cache version, the model that gave it, the agent, the answer schema, the prompts). The
    evidence is in the prompts, so an answer is reused exactly when everything it was given is unchanged - a rerun
    asks again only the questions whose inputs changed. An answer from a fallback model is kept under that model,
    never passed off as the first model's. Answers cached before version 2 (keyed by model and prompts) still count.

    ask_items() asks many small questions in batches and caches each answer on its own: a batch with one changed
    or failed item asks again for that item only."""

    def __init__(self, llm, cache_path: Path | None = None, max_calls: int = 200, agent: str | None = None):
        self.llm, self.cache_path, self.max_calls = llm, cache_path, max_calls
        self.agent = agent or getattr(llm, "label", "unlabelled")
        if llm is not None and agent:
            llm.label = agent
        self.calls = self.cached = 0
        self.cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path and cache_path.exists() else {}
        self.meta: dict = self.cache.setdefault("_meta", {})
        self.pools_used: dict = {}                                  # credential pool (project) -> answers it gave       # key -> the model that answered, and any fallback
        self.models_used: dict[str, int] = {}
        self.last_model: str | None = None

    @property
    def available(self) -> bool:
        return self.llm is not None and self.llm.available

    @property
    def model(self) -> str | None:
        return getattr(self.llm, "model", None)

    @property
    def context_tokens(self) -> int:
        return int(getattr(self.llm, "context_tokens", 0) or OLLAMA_NUM_CTX)

    def key(self, system: str, user: str, schema=None, model: str | None = None) -> str:
        """The answer's address: the model, the agent, the schema, the prompts and - for a cloud model - the settings
        that change an answer (temperature, thinking, reasoning effort, strict mode)."""
        m = model if model is not None else (self.model or "")
        parts = [CACHE_VERSION, m, self.agent, _schema_hash(schema), system, user]
        fp = getattr(self.llm, "settings_fingerprint", None)
        settings = fp(m) if callable(fp) else ""
        if settings:                                     # only then: a local model's old answers keep their keys
            parts.append(settings)
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:32]

    def _legacy_key(self, system: str, user: str) -> str:
        return hashlib.sha256(f"{self.model or ''}\n{system}\n{user}".encode()).hexdigest()[:32]

    def _save(self) -> None:
        if self.cache_path and CACHE_ON():
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False), encoding="utf-8")

    def _note_model(self, key: str) -> None:
        used = dict(getattr(self.llm, "last_used", None) or {})
        model = used.get("model") or self.model
        self.last_model = model
        self.models_used[str(model)] = self.models_used.get(str(model), 0) + 1
        self.meta[key] = {k: v for k, v in {"model": model, "agent": self.agent, "fallback_from": used.get("fallback_from"),
                                            "fallback_reason": used.get("fallback_reason"),
                                            # the quota boundary that answered (a project name, never a key)
                                            "credential_pool": used.get("credential_pool"),
                                            "pool_failover_from": used.get("pool_failover_from")}.items() if v}
        if used.get("credential_pool"):
            self.pools_used[used["credential_pool"]] = self.pools_used.get(used["credential_pool"], 0) + 1

    def lookup(self, system: str, user: str, schema=None) -> dict | None:
        if not CACHE_ON():
            return None
        for k in (self.key(system, user, schema), self._legacy_key(system, user)):
            if k in self.cache and k != "_meta":
                self.cached += 1
                self.last_model = (self.meta.get(k) or {}).get("model") or self.model
                record_call(self.agent, self.last_model, system, user, self.cache[k], cached=True)
                return self.cache[k]
        return None

    def ask(self, system: str, user: str, schema: dict, max_tokens: int = 2500) -> dict | None:
        hit = self.lookup(system, user, schema)
        if hit is not None:
            return hit
        if not self.available or self.calls >= self.max_calls:
            return None
        self.calls += 1
        answer = self.llm.ask(system, user, max_tokens=max_tokens, schema=schema)
        if not (getattr(self.llm, "records_calls", False) or hasattr(self.llm, "_ask")):   # a test's client
            record_call(self.agent, self.model, system, user, answer)
        if isinstance(answer, dict):
            used = (getattr(self.llm, "last_used", None) or {}).get("model") or self.model
            key = self.key(system, user, schema, used)
            self.cache[key] = answer
            self._note_model(key)
            self._save()
        return answer if isinstance(answer, dict) else None

    # ── batches of small questions ───────────────────────────────────────────
    def ask_items(self, system: str, header: str, items: dict, render, item_schema: dict, check_item,
                  batch_size: int = 4, max_tokens: int = 4000, step: str = "", retries: int = 1) -> dict:
        """Ask about `items` ({id: the item's own text}) `batch_size` at a time; each answer is checked and cached on
        its own.

        render(header, {id: text}) -> the user prompt for one batch; the answer must be {"items": [{"id": ..., ...}]}.
        check_item(id, answer) -> problems (empty = accepted; the caller applies an accepted answer there).
        An item answered twice in one batch, or not at all, is asked again (alone with the others left), `retries`
        times; an id that was not asked about is ignored and reported. Returns {id: problems} for the items left
        without an accepted answer."""
        schema = {"type": "object", "properties": {"items": {"type": "array", "items": item_schema}}, "required": ["items"]}
        if getattr(self.llm, "local", False) is True:
            batch_size = 1           # a small local model: one item per question, as the agents ask without batching
        failed: dict = {}
        pending = []
        for iid, text in items.items():
            k = self.key(system, header + "\n" + text, item_schema)
            hit = self.cache.get(k) if CACHE_ON() else None
            if hit is not None:
                self.cached += 1
                problems = check_item(iid, hit)
                if not problems:
                    continue
            pending.append(iid)
        for start in range(0, len(pending), max(1, batch_size)):
            chunk = pending[start:start + max(1, batch_size)]
            note_text = ""
            for attempt in range(1 + retries):
                if not chunk:
                    break
                if not self.available or self.calls >= self.max_calls:
                    failed.update({i: ["not asked: no model, or the call limit is reached"] for i in chunk})
                    chunk = []
                    break
                user = render(header, {i: items[i] for i in chunk}) + note_text
                self.calls += 1
                raw = self.llm.ask(system, user, max_tokens=max_tokens, schema=schema)
                if not (getattr(self.llm, "records_calls", False) or hasattr(self.llm, "_ask")):
                    record_call(self.agent, self.model, system, user, raw)
                if not isinstance(raw, dict):
                    failed.update({i: ["no answer from the model"] for i in chunk})
                    break
                got: dict = {}
                twice, stray = set(), []
                for a in raw.get("items") or []:
                    iid = str(a.get("id") or "").strip() if isinstance(a, dict) else ""
                    if iid not in chunk:
                        stray.append(iid or "?")
                    elif iid in got:
                        twice.add(iid)
                    else:
                        got[iid] = a
                problems_all = []
                left = []
                for iid in chunk:
                    if iid in twice:
                        left.append(iid)
                        problems_all.append(f"{iid}: answered more than once - give exactly one answer")
                        continue
                    if iid not in got:
                        left.append(iid)
                        problems_all.append(f"{iid}: no answer")
                        continue
                    problems = check_item(iid, got[iid])
                    if problems:
                        left.append(iid)
                        problems_all += [f"{iid}: {p}" for p in problems]
                        failed[iid] = problems
                        continue
                    failed.pop(iid, None)
                    used = (getattr(self.llm, "last_used", None) or {}).get("model") or self.model
                    k = self.key(system, header + "\n" + items[iid], item_schema, used)
                    self.cache[k] = got[iid]
                    self._note_model(k)
                if stray:
                    problems_all.append(f"answers for ids that were not asked about: {', '.join(stray[:5])}")
                    note(self.agent, step or "batch", ", ".join(stray[:5]), "refused", "an answer for an id not asked about")
                if left:
                    note(self.agent, step or "batch", ", ".join(left), "sent_back" if attempt < retries else "refused",
                         "; ".join(problems_all[:4]))
                    for iid in left:
                        failed.setdefault(iid, ["no valid answer"])
                note_text = ("\n\nYour last answer had these problems:\n- " + "\n- ".join(problems_all[:10])
                             + "\nAnswer again, only for: " + ", ".join(left)) if left else ""
                chunk = left
            self._save()
        return failed



_CITED = re.compile(r"[A-Za-z]*\d+[A-Za-z0-9_]*")
_ID_SHAPE = re.compile(r"([A-Za-z]+)(\d+)")


def _id_shapes(known: set) -> set:
    """The letter prefixes the case's observation ids use ("O" for O12): a token of that shape that is not a real
    id is a made-up citation."""
    out = set()
    for k in known:
        m = _ID_SHAPE.fullmatch(str(k))
        if m:
            out.add(m.group(1))
    return out


def check_reasons(reasons, allowed: set, known: set) -> tuple[list[str], list[str]]:
    """(kept reasons, problems). A reason must cite at least one observation
    id, and only ids in `allowed` (the observations the question was about);
    `known` is every id in the case, so that numbers like "09:05" are not
    taken for citations."""
    kept, problems = [], []
    shapes = _id_shapes(known)
    for r in reasons if isinstance(reasons, list) else []:
        tokens = _CITED.findall(str(r))
        cited = [t for t in tokens if t in known]
        made_up = [t for t in tokens if t not in known and _ID_SHAPE.fullmatch(t) and _ID_SHAPE.fullmatch(t).group(1) in shapes]
        if made_up:
            problems.append(f'"{str(r)[:60]}" cites {", ".join(dict.fromkeys(made_up))}, which is not in the case')
        elif not cited:
            problems.append(f'"{str(r)[:60]}" cites no observation')
        elif any(c not in allowed for c in cited):
            problems.append(f'"{str(r)[:60]}" cites an observation it was not asked about')
        else:
            kept.append(str(r)[:300])
    return kept, problems


# =============================================================================
# The reasoning trail: what every agent asked, was answered, and did with it
# =============================================================================
#
# Two records per agent, kept in this process:
#   calls  every LLM question and answer, in full (the audit copy)
#   steps  every decision: what was asked (one line), the answer, and what code
#          did with it - accepted, sent back, refused, changed (a vote or a
#          review), decided by code, dropped, kept
# Agents that run as their own process (FIR, text, audio, video) write theirs
# to a file beside their output (save_trail); the pipeline collects them. The
# report shows the steps that changed or tested something, counts the rest,
# and keeps every call in the log.

OUTCOMES = ("accepted", "sent_back", "refused", "changed", "decided_by_code", "dropped", "kept", "unresolved", "noted")
_TRAIL_LOCK = threading.Lock()
_STEPS: dict = {}
_CALLS: dict = {}


def record_call(agent: str, model, system: str, user: str, answer, cached: bool = False) -> None:
    with _TRAIL_LOCK:
        calls = _CALLS.setdefault(agent, [])
        calls.append({"n": len(calls) + 1, "model": model, "system": system, "user": user, "answer": answer,
                      "from_cache": cached, "ok": isinstance(answer, dict), "at": time.strftime("%Y-%m-%dT%H:%M:%S")})


def note(agent: str, step: str, item: str, outcome: str, why: str = "", answer=None, cites=None) -> None:
    """One decision. `item`: what it was about, in one line; `answer`: the
    LLM's answer as kept (short); `why`: the reason code gives for what it did."""
    if outcome not in OUTCOMES:
        outcome = "noted"
    with _TRAIL_LOCK:
        steps = _STEPS.setdefault(agent, [])
        calls = _CALLS.get(agent) or []
        steps.append({"n": len(steps) + 1, "agent": agent, "step": step, "item": str(item)[:300], "outcome": outcome,
                      "why": str(why or "")[:500], "answer": answer, "cites": list(cites or [])[:12],
                      "call": calls[-1]["n"] if calls and outcome in ("accepted", "sent_back", "refused", "changed", "unresolved")
                      else None})


def take_trail(agent: str) -> dict:
    """This agent's steps and calls, removed from the process's record."""
    with _TRAIL_LOCK:
        return {"agent": agent, "steps": _STEPS.pop(agent, []), "calls": _CALLS.pop(agent, [])}


def save_trail(agent: str, path) -> Path | None:
    """For an agent run as its own process: its trail, next to its output."""
    trail = take_trail(agent)
    if not trail["steps"] and not trail["calls"]:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trail, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return path
