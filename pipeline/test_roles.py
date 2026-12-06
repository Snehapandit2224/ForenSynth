"""
The Roles step (agents/roles_agent.py) with a scripted LLM: what the code does
with good, wrong and missing answers. Synthetic observations - no real case,
no model, no GPU.

    python -m pytest pipeline/test_roles.py
"""
import copy
import logging
import re
import sys
import tempfile
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "memory"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import roles_agent as R  # noqa: E402
import test_timeline_llm as TT  # noqa: E402
import timeline_llm_agent as T  # noqa: E402

INFORMANT = "Meena@C_FIR"
OBS = copy.deepcopy(TT.OBS)
for o in OBS:
    if o["obs_id"] == "O5":           # the FIR: "a man took the bag" from the informant; it calls him the accused
        o.update(reported_by=INFORMANT, mentioned_entities=[INFORMANT],
                 alleged_roles=[{"person": o["entity"], "role": "suspect", "by": INFORMANT}])
OBS.append(TT._o("O10", INFORMANT, "C_FIR", "text", "2026-11-20T10:00:00", fir_derived=True, source="fir",
                 fir_person_id="P1", reported_by=INFORMANT, event_type="REPORT", content="reported it to the police",
                 alleged_roles=[{"person": INFORMANT, "role": "victim", "by": INFORMANT}]))
ER = copy.deepcopy(TT.ER)
ER["canonical_entities"].append({"entity_id": "ENT_005", "primary_alias": INFORMANT, "aliases": [INFORMANT],
                                 "sources": ["O10"], "possibly_same_as": []})


def timeline():
    return T.run(OBS, ER, "C1", TT.Script(place={"O5": "O1"}), [])


class Script:
    """{entity_id: (role, strength, [cited obs ids])}; anything else: unknown."""
    available, model = True, "scripted"

    def __init__(self, answers=None):
        self.answers, self.users = answers or {}, []

    def ask(self, system, user, max_tokens=0, schema=None):
        self.users.append(user)
        ent = re.search(r"PERSON: .* \((ENT_\d+)", user).group(1)
        role, strength, cites = self.answers.get(ent, ("unknown", "moderate", []))
        return {"role": role, "strength": strength, "for": [f"{', '.join(cites)}: as shown"] if cites else [], "against": []}


def _run(llm, tl=None, **kw):
    return R.run(OBS, ER, tl or timeline(), "C1", llm, **kw)


def _person(res, ent):
    return next(d for d in res["people"] if d["entity_id"] == ent)


def test_the_firs_role_labels_are_never_shown():
    llm = Script()
    _run(llm)
    assert llm.users and not any(re.search(r"(?i)suspect|victim|alleged_roles", u) for u in llm.users)
    assert any("O5" in u and "the FIR: an allegation" in u for u in llm.users)     # its account is shown, marked


def test_a_role_with_reasons_from_the_persons_own_accounts():
    res = _run(Script({"ENT_001": ("suspect", "strong", ["O1", "O2"])}))
    d = _person(res, "ENT_001")
    assert d["role"] == "suspect" and d["roles"] == ["suspect"] and d["role_basis"] == "observed"
    assert d["role_source"] == "local LLM" and d["role_reasons"]


def test_reasons_citing_someone_elses_accounts_are_sent_back_then_unknown():
    llm = Script({"ENT_002": ("suspect", "strong", ["O8"])})            # O8 is ENT_001's
    d = _person(_run(llm), "ENT_002")
    assert d["role"] == "unknown" and sum("PERSON: unknown_person_B" in u for u in llm.users) == 2
    assert "problems" in [u for u in llm.users if "unknown_person_B" in u][1]


def test_a_weak_answer_is_unknown_with_the_guess_kept():
    d = _person(_run(Script({"ENT_001": ("suspect", "weak", ["O1"])})), "ENT_001")
    assert d["role"] == "unknown" and d["role_guess"] == "suspect"


def test_a_suspect_resting_only_on_the_fir_is_a_guess_only():
    d = _person(_run(Script({"ENT_003": ("suspect", "moderate", ["O5"])})), "ENT_003")
    assert d["role"] == "unknown" and d["role_guess"] == "suspect" and d["role_basis"] == "claim"


def test_the_informant_is_the_complainant_by_code_and_may_also_be_a_victim():
    d = _person(_run(Script()), "ENT_005")
    assert d["role"] == "complainant" and d["role_source"].startswith("code")
    d = _person(_run(Script({"ENT_005": ("victim", "moderate", ["O10", "O5"])})), "ENT_005")
    assert d["roles"] == ["victim", "complainant"]


def test_what_was_done_to_a_person_counts_as_theirs():
    llm = Script()
    _run(llm)
    meena = next(u for u in llm.users if f"PERSON: {INFORMANT}" in u)
    assert "it was done to them, or they were there" in meena and "O5" in meena


def test_accounts_and_devices_get_no_role():
    res = _run(Script())
    assert "ENT_004" not in {d["entity_id"] for d in res["people"]}
    er, _ = R.apply(res, ER, timeline())
    assert next(e for e in er["canonical_entities"] if e["entity_id"] == "ENT_004")["role"] == "none"


def test_doubt_about_who_someone_is_is_shown():
    llm = Script()
    _run(llm)
    assert any("Who this is, is in doubt" in u for u in llm.users if "unknown_person_2" in u.split("\n")[0])


def test_roles_go_into_er_and_the_events_without_changing_the_inputs():
    tl = timeline()
    before = copy.deepcopy(tl)
    res = _run(Script({"ENT_001": ("suspect", "strong", ["O1"])}), tl=tl)
    er, tl2 = R.apply(res, ER, tl)
    assert tl == before and ER["canonical_entities"][0]["entity_id"] == "ENT_001" and "role_basis" not in ER["canonical_entities"][0]
    assert next(e for e in er["canonical_entities"] if e["entity_id"] == "ENT_001")["role"] == "suspect"
    ev = next(e for e in tl2["events"] if "O1" in e["obs_ids"])
    assert ev["role"] == "suspect" and ev["people_roles"]["ENT_001"] == "suspect"


def test_without_an_llm_only_the_complainant_is_known():
    res = _run(None)
    assert res["mode"] == "fallback" and res["llm_calls_made"] == 0
    assert {d["entity_id"]: d["role"] for d in res["people"]} == {"ENT_001": "unknown", "ENT_002": "unknown",
                                                                  "ENT_003": "unknown", "ENT_005": "complainant"}


def test_a_rerun_asks_again_only_about_a_disputed_person():
    cache = Path(tempfile.mkdtemp()) / "r.json"
    tl = timeline()
    _run(Script({"ENT_001": ("suspect", "strong", ["O1"])}), tl=tl, cache_path=cache)
    again = Script({"ENT_001": ("suspect", "strong", ["O1"])})
    _run(again, tl=tl, cache_path=cache)
    assert again.users == []
    disputed = Script({"ENT_001": ("witness", "moderate", ["O2"])})
    res = _run(disputed, tl=tl, cache_path=cache, objections={"ENT_001": "O2 says he only watched"})
    assert len(disputed.users) == 1 and "REVIEWER OBJECTED" in disputed.users[0]
    assert _person(res, "ENT_001")["role"] == "witness"


def test_a_victim_who_never_acts_and_a_statement_writer_get_roles():
    import er_agent
    obs = [TT._o("O1", "unknown_person_A@E1", "E1", "video", "2026-11-20T09:02:00", mentioned_entities=["unknown_person_B@E1"],
                 content="unknown_person_A@E1 pulls a bag from unknown_person_B@E1", event_type="TAKE"),
           TT._o("O2", "unknown_man_1@d1", "d1", "text", "2026-11-20T09:02:00", reported_by="Asha", content="a man pulled a bag")]
    er = er_agent.resolve(obs, "C1", None)
    tl = T.run(obs, er, "C1", None, [])
    llm = Script()
    res = R.run(obs, er, tl, "C1", llm)
    victim = next(u for u in llm.users if "PERSON: unknown_person_B@E1" in u)
    writer = next(u for u in llm.users if "PERSON: Asha" in u)
    assert "it was done to them" in victim and "O1" in victim
    assert "reported it, saying they saw it" in writer and "O2" in writer
    assert {d["primary_alias"] for d in res["people"]} >= {"unknown_person_B@E1", "Asha"}
