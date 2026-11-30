"""Stated roles: extracted only when a source states them, kept with their source, never identity (I4)."""
from datetime import datetime

import pytest
import yaml

from forensynth import times
from forensynth.agents.text import run_text
from forensynth.critique import critique
from forensynth.er.resolver import resolve
from forensynth.models import Card, ExtractorInfo, Grounding, TimeRange
from forensynth.report import build_facts
from forensynth.schemas import load_library
from forensynth.timeline.build import build_timeline
from tests.helpers import make_ctx, sha

IST = times.tzinfo_for("Asia/Kolkata")
SCHEMA = load_library()["atm_tamper@1"]
T = datetime(2024, 1, 15, 10, 5, tzinfo=IST)

STATEMENT = """Statement of Ravi Kumar. My number is 98765 43210.
The accused, a man in a red jacket, ran out of the shop."""


def test_role_kept_only_when_the_source_states_it(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T",
                           "sources": [{"path": "s.txt", "kind": "statement"}]}, {"s.txt": STATEMENT})
    ctx = make_ctx(root, {f"text.describe|{sha(root, 's.txt')}": {"cards": [
        {"mention": "a man in a red jacket", "description": "A man ran out of the shop.",
         "quote": "The accused, a man in a red jacket, ran out of the shop.",
         "described_roles": {"a man in a red jacket": "The accused", "Ravi Kumar": "the victim"}}]}})
    card = run_text(ctx, ["S01"]).cards[0]
    assert card.described_roles == {"a man in a red jacket": "The accused"}   # "the victim" is never stated


def _card(cid, sid, mention, cues=None, roles=None, etype="exit"):
    return Card(card_id=cid, source_id=sid, mention=mention, description=f"{mention} {etype}", event_type=etype,
                identity_cues=cues or {}, described_roles=roles or {}, basis="reported",
                event_time=TimeRange(lo=T, hi=T, basis="explicit", recorder_id="human"),
                grounding=Grounding(quote="q"), extractor=ExtractorInfo(agent="test"))


@pytest.fixture
def ctx(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
        {"path": "a.txt", "kind": "first_report"}, {"path": "b.txt", "kind": "statement"},
        {"path": "c.txt", "kind": "statement"}]}, {"a.txt": "a", "b.txt": "b", "c.txt": "c"})
    return make_ctx(root)


def test_roles_carried_with_source_and_clash_is_a_finding_not_a_veto(ctx):
    cues = {"name": "Ravi Kumar", "phone": "98765 43210"}
    cards = [_card("a1", "S01", "Ravi Kumar", cues, {"Ravi Kumar": "the accused"}),
             _card("b1", "S02", "Ravi Kumar", cues, {"Ravi Kumar": "a witness"})]
    er = resolve(ctx, cards, {}, [])
    assert er.mention_entity["S01:Ravi Kumar"] == er.mention_entity["S02:Ravi Kumar"]   # roles never block a merge
    tl = build_timeline(ctx, cards, er, SCHEMA, [])
    eid = er.mention_entity["S01:Ravi Kumar"]
    assert [(r["role"], r["role_name"], r["source_id"]) for r in tl.described_roles[eid]] == \
        [("the accused", "accused", "S01"), ("a witness", "witness", "S02")]
    actor = next(p for e in tl.events for p in e.participants if p.part == "actor")
    assert actor.role_hint == "the accused" and actor.role_source == "a1"
    cr = critique(ctx, cards, er, tl, SCHEMA, [], {})
    clash = next(f for f in cr.findings if f.kind == "role_clash")
    assert "'the accused' in S01" in clash.detail and "'a witness' in S02" in clash.detail
    facts = build_facts(cards, er, tl, cr, [], {})
    text = " ".join(f.sentence for f in facts)
    assert "described as 'the accused' in S01; 'a witness' in S02 (stated by those sources, not concluded)" in text


def test_no_role_transfer_over_a_possible_link(ctx):
    cards = [_card("a1", "S01", "Ravi", {"name": "Ravi"}, {"Ravi": "the accused"}),
             _card("b1", "S02", "Ravi", {"name": "Ravi"})]                    # single name: ID1 only
    er = resolve(ctx, cards, {}, [])
    assert er.mention_entity["S01:Ravi"] != er.mention_entity["S02:Ravi"]
    tl = build_timeline(ctx, cards, er, SCHEMA, [])
    assert list(tl.described_roles) == [er.mention_entity["S01:Ravi"]]        # the role stays with its mention


def test_schema_rejects_unknown_role_conflict(tmp_path):
    from forensynth.schemas import SCHEMA_DIR
    bad = yaml.safe_load((SCHEMA_DIR / "atm_tamper@1.yaml").read_text(encoding="utf-8"))
    bad["role_conflicts"] = [["accused", "nobody"]]
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_library(tmp_path)


def test_role_lookup_uses_schema_aliases():
    assert SCHEMA.role_of("the suspect") == "accused"
    assert SCHEMA.role_of("an eyewitness") == "witness"
    assert SCHEMA.role_of("the man in the cap") is None
