"""Optional local LLM judge for borderline items (off by default; never needed).

Runs on a local Ollama model (no API key, no external call), ideally of a different family from the models the
pipeline used. It answers the review queue after a first deterministic pass; its decisions are stored with
reviewer "judge:<model>" and a human decision for the same item always takes precedence.
"""
from __future__ import annotations

import json
import urllib.request

from .reviews import today

QUESTIONS = {
    "event": ("Do these two descriptions refer to the same real-world event (same action, same people, same "
              "occurrence)? Answer full (same event), partial (same event but a detail such as a participant is "
              "wrong or missing) or none.", ("full", "partial", "none")),
    "support": ("Does the cited evidence genuinely support the conclusion (not just mention the same people)? "
                "Answer supports or does_not_support.", ("supports", "does_not_support")),
    "rubric": ("Does the system output satisfy the requirement? Answer pass or fail.", ("pass", "fail")),
}


class OllamaJudge:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434"):
        self.model, self.url = model, url.rstrip("/")

    def decide(self, item: dict):
        q = QUESTIONS.get(item["kind"])
        if not q:
            return None
        prompt = f"{q[0]}\n\n{json.dumps(item.get('context'), ensure_ascii=False)[:3000]}\n\nAnswer with one word."
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0, "seed": 0}}).encode()
        req = urllib.request.Request(f"{self.url}/api/generate", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            text = json.loads(r.read())["response"].strip().lower()
        return next((a for a in q[1] if a in text.split() or text.startswith(a)), None)

    def answer(self, queue: list[dict]) -> list[dict]:
        out = []
        for item in queue:
            d = self.decide(item)
            if d:
                out.append({**{k: v for k, v in item.items() if k != "context"}, "decision": d,
                            "reviewer": f"judge:{self.model}", "date": today()})
        return out
