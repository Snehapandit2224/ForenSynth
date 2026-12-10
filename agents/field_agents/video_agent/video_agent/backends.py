"""
Model backends for the agent loop. A conversation is a list of turns:

    {"role": "user" | "model", "parts": [{"text": str} | {"image": bytes} | {"video": path, "fps": float}]}

  gemini  Gemini API (free tier key from AI Studio); video, images and text in every turn
  mock    replays a scripted conversation from <clip>.mock.json; used by the offline tests
"""
import json
import os
import re
import time
from pathlib import Path


def parse_json(text):
    text = re.sub(r"```(?:json)?", "", text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"model did not return JSON: {text[:300]}")
        return json.loads(m.group(0))


def _router():
    """agents/llm_router.py (the shared quota ledger and the per-agent keys), or None if it cannot be imported."""
    try:
        import sys
        agents = str(Path(__file__).resolve().parents[3])
        if agents not in sys.path:
            sys.path.append(agents)
        import llm_router
        return llm_router
    except Exception:
        return None


def _count_usage(model, resp):
    """Count the call in ForenSynth's shared quota ledger. Never raises; LLM_QUOTA_LEDGER=off turns it off."""
    r = _router()
    if r is None:
        return
    usage = getattr(resp, "usage_metadata", None)
    r.record_usage(model, int(getattr(usage, "total_token_count", 0) or 0), "video")


class QuotaUsedUp(RuntimeError):
    """The video model's daily quota is used up: stop; waiting minutes will not help, and no other key is tried."""


class GeminiBackend:
    name = "gemini"
    INLINE_LIMIT = 18 * 1024 * 1024
    TIMEOUT_S = 180                  # per request
    OVERLOAD_RETRIES = 5             # 503 "high demand": waits 8, 16, 32, 64, 128 s
    MINUTE_RETRIES = 3               # 429 per minute: wait (retry-after, else 20 s), then again

    def __init__(self, model, fps, retries=6, **_):
        # ONE key: GEMINI_VIDEO_API_KEY (or the shared GEMINI_API_KEY). No rotation to other keys: the daily
        # limit is the limit.
        r = _router()
        if r is not None:
            self.key, self.key_env = r.key_for("video", "gemini")
        else:
            self.key_env = "GEMINI_VIDEO_API_KEY" if os.environ.get("GEMINI_VIDEO_API_KEY", "").strip() else "GEMINI_API_KEY"
            self.key = os.environ.get(self.key_env, "").strip()
        if not self.key:
            raise SystemExit("Set GEMINI_VIDEO_API_KEY (or GEMINI_API_KEY) in .env (free key: https://aistudio.google.com/apikey).")
        self.client = self._client()
        self.model, self.fps, self.retries = model, fps, retries
        self._uploaded = {}

    def _client(self):
        from google import genai
        from google.genai import types
        # without a timeout a dropped connection waits forever; a timed-out request is retried below
        return genai.Client(api_key=self.key, http_options=types.HttpOptions(timeout=self.TIMEOUT_S * 1000))

    def _video_part(self, path, fps):
        from google.genai import types
        meta = types.VideoMetadata(fps=fps)
        if Path(path).stat().st_size <= self.INLINE_LIMIT:
            return types.Part(inline_data=types.Blob(data=Path(path).read_bytes(), mime_type="video/mp4"),
                              video_metadata=meta)
        if path not in self._uploaded:
            f = self.client.files.upload(file=str(path))
            while f.state.name == "PROCESSING":
                time.sleep(2)
                f = self.client.files.get(name=f.name)
            if f.state.name == "FAILED":
                raise RuntimeError(f"Gemini could not process {path}")
            self._uploaded[path] = f
        f = self._uploaded[path]
        return types.Part(file_data=types.FileData(file_uri=f.uri, mime_type=f.mime_type), video_metadata=meta)

    def _contents(self, turns):
        from google.genai import types
        out = []
        for turn in turns:
            parts = []
            for p in turn["parts"]:
                if "text" in p:
                    parts.append(types.Part(text=p["text"]))
                elif "image" in p:
                    parts.append(types.Part(inline_data=types.Blob(data=p["image"], mime_type="image/jpeg")))
                elif "video" in p:
                    parts.append(self._video_part(p["video"], p.get("fps", self.fps)))
            out.append(types.Content(role=turn["role"], parts=parts))
        return out

    @staticmethod
    def _function_call(resp):
        """The model sometimes replies with a native function call instead of JSON text: same tool call."""
        for cand in resp.candidates or []:
            for part in (cand.content.parts if cand.content and cand.content.parts else []):
                fc = getattr(part, "function_call", None)
                if fc and fc.name:
                    return json.dumps({"thought": "", "tool": fc.name, "args": dict(fc.args or {})})
        return None

    def chat(self, system, turns):
        from google.genai import types
        # no temperature: deprecated and ignored on Gemini 3.5 and later
        config = types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json")
        contents = self._contents(turns)
        r = _router()
        delay, overloaded_tries, minute_tries, other_tries = 8, 0, 0, 0
        while True:
            if r is not None:                       # the shared ledger: wait for a free minute slot, stop at the day
                state, value = r.reserve(self.model, 20000, "video", max_wait=90)
                if state == "day":
                    raise QuotaUsedUp(f"the daily quota of {self.model} is used up (ledger); it resets at midnight "
                                      f"Pacific time")
                if state == "wait":
                    time.sleep(min(value, 60))
                    continue
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                _count_usage(self.model, resp)
                return resp.text or self._function_call(resp) or ""
            except Exception as e:
                msg = str(e)
                if r is not None:
                    msg = r._redact(msg)
                    err = r.classify(getattr(e, "code", None) if str(getattr(e, "code", "")).isdigit() else None, msg,
                                     r._retry_after(e))
                else:
                    err = None
                if (err is not None and isinstance(err, r.DayLimit)) or "PerDay" in msg or "per day" in msg.lower():
                    if r is not None:
                        r.ledger().mark_exhausted(self.model, agent="video")
                    raise QuotaUsedUp(f"the daily quota of {self.model} is used up (provider): {msg[:160]}") from None
                timed_out = "timed out" in msg.lower() or "timeout" in type(e).__name__.lower()
                # the provider's side is busy or slow: 503 overloaded, 504 deadline exceeded, 500/502 server errors
                overloaded = any(t in msg for t in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "500 INTERNAL",
                                                    "INTERNAL", "502")) or type(e).__name__ == "ServerError"
                minute = (err is not None and isinstance(err, r.MinuteLimit)) or "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if minute:
                    minute_tries += 1
                    if r is not None:
                        r.record_usage(self.model, 0, "video")          # a refused request still counts as one
                    if minute_tries > self.MINUTE_RETRIES:
                        raise
                    wait = (getattr(err, "retry_after", None) or 20)
                    print(f"    rate limited (per minute), retrying in {wait:.0f}s", flush=True)
                    time.sleep(wait)
                    continue
                if overloaded:
                    overloaded_tries += 1
                    if overloaded_tries > self.OVERLOAD_RETRIES:
                        raise
                elif timed_out:
                    other_tries += 1
                    if other_tries >= self.retries:
                        raise
                else:
                    raise
                why = "request timed out" if timed_out else                     "model too slow (deadline exceeded)" if ("504" in msg or "DEADLINE" in msg) else "model overloaded"
                print(f"    {why}, retrying in {delay}s", flush=True)
                time.sleep(delay)
                delay = min(delay * 2, 128)


class MockBackend:
    """<clip>.mock.json = {"script": [reply, reply, ...]} (one reply per model turn), or a bare final answer."""
    name = "mock"

    def __init__(self, *_, **__):
        pass

    def chat(self, system, turns):
        clip = next(p["video"] for p in turns[0]["parts"] if "video" in p)   # the clip under analysis
        mock = Path(clip).with_suffix(".mock.json")
        data = json.loads(mock.read_text(encoding="utf-8"))
        script = data["script"] if isinstance(data, dict) and "script" in data else [{"final": data}]
        k = sum(1 for t in turns if t["role"] == "model")
        return json.dumps(script[min(k, len(script) - 1)])


BACKENDS = {"gemini": GeminiBackend, "mock": MockBackend}
