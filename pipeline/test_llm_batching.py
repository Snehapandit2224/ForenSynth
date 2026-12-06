"""
Batching in the agents (off by default; switched on here per test): Timeline placement and claims, ER targets,
Roles, Critique verdicts and targeted later rounds. Each batched run is compared with the one-by-one run on the
same synthetic evidence and the same scripted answers: the same result, from fewer calls. Mocked, no model.

    python -m pytest pipeline/test_llm_batching.py
"""
import re
import sys
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import critique_llm_agent as C  # noqa: E402
import er_agent as E  # noqa: E402
import roles_agent as R  # noqa: E402
import timeline_llm_agent as T  # noqa: E402
import test_critique as TC  # noqa: E402
import test_er_agent as TE  # noqa: E402
import test_roles as TR  # noqa: E402
import test_timeline_llm as TT  # noqa: E402


def _items(user, start):
    """The item blocks of a batch prompt, split where each item starts."""
    user = user.split("\n\nYour last answer had these problems:")[0]
    return [b.strip() for b in re.split(start, user, flags=re.M)[1:]]


class Batched:
    """Wraps a one-question script: answers a batch prompt item by item, as the script would one by one."""
    def __init__(self, script, drop_first=None):
        self.s, self.batch_calls, self.drop_first = script, 0, drop_first
        self.available, self.model = True, "scripted"
        self.direct: list[str] = []                      # one-question prompts asked straight, not inside a batch

    def ask(self, system, user, max_tokens=0, schema=None):
        one = self.split(system, user)
        if one is None:
            self.direct.append(system)
            return self.s.ask(system, user, max_tokens, schema)
        self.batch_calls += 1
        items = []
        for iid, single_system, single_user in one:
            a = self.s.ask(single_system, single_user, max_tokens, None)
            if isinstance(a, dict):
                items.append({"id": iid, **a})
        if self.drop_first and self.batch_calls == 1 and len(items) > 1:
            items = items[1:]                                     # a model that skips an item: asked again alone
        return {"items": items}

    def split(self, system, user):
        if system == T.PLACE_BATCH_PROMPT:
            return [(re.match(r"ACCOUNT (O\d+):", b).group(1), T.PLACE_PROMPT,
                     re.sub(r"^ACCOUNT (O\d+):\n", "ACCOUNT:\n", b).replace("ITS EVENTS:", "EVENTS:"))
                    for b in _items(user, r"(?=^ACCOUNT O\d+:\n)")]
        if system == T.CLAIM_BATCH_PROMPT:
            return [(re.match(r"CLAIM (C\d+):", b).group(1), T.CLAIM_PROMPT, b.replace("ITS EVENTS:", "EVENTS:"))
                    for b in _items(user, r"(?=^CLAIM C\d+:)")]
        if system in (E.MATCH_BATCH_PROMPT, E.LINK_BATCH_PROMPT):
            single = E.MATCH_PROMPT if system == E.MATCH_BATCH_PROMPT else E.LINK_PROMPT
            return [(b.split("\n", 1)[0].split()[1], single, b.split("\n", 1)[1]) for b in _items(user, r"(?=^TARGET T-)")]
        if system == R.ROLE_BATCH_PROMPT:
            blocks = user.split("\n\nYour last answer had these problems:")[0].split("\n\n---\n\n")
            return [(b.split("\n", 1)[0].split()[1], R.ROLE_PROMPT, b.split("\n", 1)[1]) for b in blocks]
        if system.endswith(C._BATCH_TAIL):
            blocks = user.split("\n\nYour last answer had these problems:")[0].split("\n\n---\n\n")
            return [(b.split("\n", 1)[0].split()[1], system[:-len(C._BATCH_TAIL)], b.split("\n", 1)[1]) for b in blocks]
        return None


def _events(res):
    return sorted(sorted(e["obs_ids"]) for e in res["events"])


def _claims(res):
    return {c["claim_id"]: c["status"] for c in res["claims_tested"]}


# ── Timeline ─────────────────────────────────────────────────────────────────

def test_batched_placement_gives_the_same_events(monkeypatch):
    one = TT._run(TT.Script(place={"O5": "O1", "O7": "O1"}))
    monkeypatch.setattr(T, "PLACE_BATCH", 4)
    b = Batched(TT.Script(place={"O5": "O1", "O7": "O1"}))
    res = TT._run(b)
    assert _events(res) == _events(one) and b.batch_calls >= 1
    assert T.PLACE_PROMPT not in b.direct                         # no one-by-one placement question was asked


def test_a_batch_item_the_model_skipped_is_asked_again(monkeypatch):
    one = TT._run(TT.Script(place={"O5": "O1", "O7": "O1"}))
    monkeypatch.setattr(T, "PLACE_BATCH", 4)
    b = Batched(TT.Script(place={"O5": "O1", "O7": "O1"}), drop_first=True)
    assert _events(TT._run(b)) == _events(one) and b.batch_calls >= 2


def test_batched_claims_keep_their_verdicts_and_checks(monkeypatch):
    script = dict(place={"O5": "O1"}, claim={"C1": ("supported", ["O1"])})
    one = TT._run(TT.Script(**script))
    monkeypatch.setattr(T, "CLAIM_BATCH", 4)
    b = Batched(TT.Script(**script))
    res = TT._run(b)
    assert _claims(res) == _claims(one) == {"C1": "supported", "C2": "not_tested"}
    # citing only the FIR is still refused in a batch
    res = TT._run(Batched(TT.Script(place={"O5": "O1"}, claim={"C1": ("supported", ["O5"])})))
    assert _claims(res)["C1"] == "unresolved"


def test_a_contradiction_must_cite_evidence_against():
    check = T.Builder(TT.OBS, TT.ER, T.CachedLLM(None)).claim_check({}, {"O1", "O5"}, {"O1"})
    assert check({"status": "contradicted", "strength": "strong", "for": ["O1: shows it"], "against": []})
    assert not check({"status": "contradicted", "strength": "strong", "for": [], "against": ["O1: shows otherwise"]})
    assert check({"status": "supported", "strength": "strong", "for": [], "against": ["O1: x"]})


def test_the_case_index_is_left_out_for_a_small_local_model(monkeypatch):
    monkeypatch.setattr(T, "CLAIM_BATCH", 4)
    seen = []

    class Watch(Batched):
        def ask(self, system, user, max_tokens=0, schema=None):
            if system == T.CLAIM_BATCH_PROMPT:
                seen.append(user)
            return super().ask(system, user, max_tokens, schema)
    TT._run(Watch(TT.Script(claim={"C1": ("supported", ["O1"])})))
    assert seen and not any("INDEX OF THE CASE" in u for u in seen)          # scripted model: 8k context


# ── ER ───────────────────────────────────────────────────────────────────────

def test_batched_er_targets_give_the_same_people(monkeypatch):
    one = TE._run(TE.Script(TE.TABLE))
    monkeypatch.setattr(E, "ER_TARGET_BATCH", 3)
    b = Batched(TE.Script(TE.TABLE))
    res = TE._run(b)
    assert TE._groups(res) == TE._groups(one) and b.batch_calls >= 1


def test_er_hard_facts_hold_in_a_batch(monkeypatch):
    monkeypatch.setattr(E, "ER_TARGET_BATCH", 3)
    # the two figures of one camera clip at one moment can never be one person, whatever the model says
    res = TE._run(Batched(TE.Script({("unknown_person_A@E1", "unknown_person_B@E1"): ("same", "strong")})))
    assert not any({"unknown_person_A@E1", "unknown_person_B@E1"} <= set(g) for g in TE._groups(res))


# ── Roles ────────────────────────────────────────────────────────────────────

def test_batched_roles_are_the_same(monkeypatch):
    answers = {"ENT_001": ("suspect", "strong", ["O1", "O2"]), "ENT_002": ("suspect", "strong", ["O8"])}
    one = TR._run(TR.Script(answers))
    monkeypatch.setattr(R, "ROLE_BATCH", 3)
    b = Batched(TR.Script(answers))
    res = TR._run(b)
    pick = lambda r: {d["entity_id"]: (d["role"], d["role_strength"]) for d in r["people"]}
    assert pick(res) == pick(one) and b.batch_calls >= 1
    assert TR._person(res, "ENT_002")["role"] == "unknown"           # someone else's accounts: still refused


# ── Critique ─────────────────────────────────────────────────────────────────

def _verdicts(res):
    return sorted((f["about"], f["verdict"]) for f in res["findings"] if f.get("checked_by") == "llm")


def test_batched_critique_verdicts_are_the_same(monkeypatch):
    answers = {"cause": ("wrong", "strong"), "claim": ("doubtful", "moderate"), "role": ("doubtful", "weak")}
    one = TC._run(TC.Script(answers))
    monkeypatch.setattr(C, "CRITIQUE_BATCH", 4)
    b = Batched(TC.Script(answers))
    res = TC._run(b)
    assert _verdicts(res) == _verdicts(one) and res["score"] == one["score"] and b.batch_calls >= 1


def test_a_targeted_later_round_asks_only_what_changed_and_carries_the_rest(monkeypatch):
    monkeypatch.setattr(C, "CRITIQUE_TARGETED", True)
    answers = {"cause": ("wrong", "strong"), "role": ("doubtful", "weak")}
    first = TC._run(TC.Script(answers))
    assert first["item_fingerprints"]
    again = TC.Script(answers)
    second = TC._run(again, previous=[first])
    verdict_questions = [a for a, _ in again.users if a not in ("order", "story")]
    assert not verdict_questions                                     # nothing changed: nothing re-asked
    assert sorted(second["carried_over"]) == sorted(f["finding_id"] for f in first["findings"]
                                                    if f.get("checked_by") == "llm" and f["about"] != "structure")
    assert _verdicts(second) == _verdicts(first)
