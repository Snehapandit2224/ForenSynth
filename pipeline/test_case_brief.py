"""
The Case Brief agent (agents/case_brief_agent.py) with a scripted LLM: what
the code does with good and wrong answers. Synthetic FIR record - no model,
no GPU.

    python -m pytest pipeline/test_case_brief.py
"""
import logging
import sys
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import case_brief_agent as B  # noqa: E402


class Scripted:
    """Answers in order, per prompt; records what it was asked."""
    available, model = True, "scripted"

    def __init__(self, claims=(), types=()):
        self.answers = {B.CLAIMS_PROMPT: list(claims), B.SCHEMA_PROMPT: list(types)}
        self.asked = []

    def ask(self, system, user, max_tokens=0, schema=None):
        self.asked.append((system, user))
        queue = self.answers.get(system) or []
        return queue.pop(0) if queue else None


def _s(sid, content, actor="Asha", event_type="OTHER", how="saw", **kw):
    return {"statement_id": sid, "content": content, "quote": content, "actor": actor, "with": [], "others": [],
            "how_known": how, "told_by": None, "timestamp": "", "time_basis": "unknown", "claim_window": None,
            "location": None, "event_type": event_type, **kw}


def _record(statements, **claims):
    return {"case_id": "C", "fir_id": "C_FIR", "status": "llm",
            "people": [{"id": "P1", "name": "Asha", "informant": True}, {"id": "P2", "name": "Ravi Kumar"}],
            "statements": statements,
            "claims": {"incident_time": None, "incidents": [], "incident_location": None, "items": [], "accused": [], **claims}}


def _claim(ids, text, kind="what", question="Who, if anyone, took the bag?"):
    return {"statement_ids": ids, "claim": text, "type": kind, "question": question}


def test_a_sent_back_answer_does_not_crash_and_the_second_answer_is_used():
    rec = _record([_s("S1", "Ravi Kumar took the bag from the counter.", actor="Ravi Kumar", event_type="TAKE")])
    llm = Scripted(claims=[{"claims": [_claim(["S1"], "Ravi Kumar took the bag.", question="Does the CCTV show who took it?")],
                            "skipped": []},
                           {"claims": [_claim(["S1"], "Ravi Kumar took the bag.")], "skipped": []}])
    _, doc = B.build_case_brief(rec, llm)
    asked = [u for s, u in llm.asked if s == B.CLAIMS_PROMPT]
    assert len(asked) == 2 and "Your last answer had these problems" in asked[1]
    assert [c["claim"] for c in doc["claims"]] == ["Ravi Kumar took the bag."]


def test_a_claim_must_say_who():
    stmts = {"S1": {"text": "Ravi Kumar took the bag.", "quote": "Ravi Kumar took the bag.", "people": ["Ravi Kumar"]}}
    claim, problem = B.check_claim(_claim(["S1"], "The suspect took the bag."), stmts)
    assert claim is None and "say who" in problem and "Ravi Kumar" in problem
    claim, _ = B.check_claim(_claim(["S1"], "Ravi Kumar took the bag."), stmts)
    assert claim is not None


def test_a_when_question_asks_if_ever():
    stmts = {"S1": {"text": "Ravi Kumar came at nine.", "quote": "Ravi Kumar came at nine.", "people": ["Ravi Kumar"]}}
    _, problem = B.check_claim(_claim(["S1"], "Ravi Kumar came at nine.", "when", "When, if anyone, did Ravi Kumar come?"), stmts)
    assert "if ever" in problem
    claim, _ = B.check_claim(_claim(["S1"], "Ravi Kumar came at nine.", "when", "When, if ever, did Ravi Kumar come?"), stmts)
    assert claim is not None


def test_the_same_fact_twice_is_one_claim_but_more_detail_is_not_the_same():
    claims = [_claim(["S1"], "The inside camera was off."), _claim(["S2"], "The inside camera was off"),
              _claim(["S3"], "The inside camera was off when the chest was opened.")]
    out = B.merge_repeats(claims)
    assert [c["claim"] for c in out] == ["The inside camera was off.", "The inside camera was off when the chest was opened."]
    assert out[0]["statement_ids"] == ["S1", "S2"]


def test_a_case_event_type_only_for_statements_of_its_parent_act():
    stmts = {"S1": {"event_type": "REPORT"}, "S2": {"event_type": "FIND"}}
    raw = {"name": "RAISE_TICKET", "kind_of": "REPORT", "definition": "creates a record about a problem", "statement_ids": ["S1", "S2"]}
    found, _ = B.check_event_type(raw, stmts, set())
    assert found["statement_ids"] == ["S1"]
    found, problem = B.check_event_type({**raw, "statement_ids": ["S2"]}, stmts, set())
    assert found is None and "none of its statements is a REPORT act" in problem


def test_money_is_taken_and_data_is_copied_or_taken():
    rec = _record([], items=[{"item": "Cash Rs. 500", "kind": "money", "part": "taken", "evidence": "Cash Rs. 500"},
                             {"item": "the client list", "kind": "data", "part": "taken", "evidence": "the client list"}])
    texts = [s["text"] for s in B.collect_statements(rec)]
    assert "Cash Rs. 500 was taken." in texts and "the client list was copied or taken." in texts


def test_about_a_time_is_said_as_about_with_its_window_and_a_belief_is_inferred():
    when = {"start": "2026-11-20T09:15:00", "end": "2026-11-20T09:45:00", "best_estimate": "2026-11-20T09:30:00",
            "approximate": True, "how_known": "inferred", "evidence": "I believe it was taken at about 9:30 AM."}
    r1 = next(s for s in B.collect_statements(_record([], incident_time=when)) if s["id"] == "R1")
    assert r1["text"] == "The offence happened at about 2026-11-20T09:30:00."
    assert r1["claim_window"] == ["2026-11-20T09:15:00", "2026-11-20T09:45:00"] and r1["how_known"] == "inferred"
