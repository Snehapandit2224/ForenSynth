"""Two suspects in one clip, one acting and one keeping watch: being in view is not being a witness."""
from datetime import datetime

import pytest

from forensynth import times
from forensynth.critique import critique
from forensynth.er.resolver import resolve
from forensynth.models import Card, ExtractorInfo, Grounding, Participant, TimeRange
from forensynth.schemas import load_library
from forensynth.timeline.build import build_timeline
from tests.helpers import make_ctx
from tests.media_fixtures import make_video

IST = times.tzinfo_for("Asia/Kolkata")
SCHEMA = load_library()["atm_tamper@1"]
T = datetime(2024, 1, 15, 10, 5, tzinfo=IST)
CUES = {"name": "Ravi Kumar", "phone": "98765 43210"}


def card(cid, sid, mention, etype, basis="observed", rec="camA", act="asserted", present=(), cues=None, roles=None):
    return Card(card_id=cid, source_id=sid, mention=mention, description=f"{mention} {etype}", event_type=etype,
                basis=basis, speech_act=act, identity_cues=cues or {}, described_roles=roles or {},
                participants=[Participant(mention=p, part="present") for p in present],
                event_time=TimeRange(lo=T, hi=T, basis="clock_overlay", recorder_id=rec),
                grounding=Grounding(frames_s=[1.0]) if basis == "observed" else Grounding(quote="q"),
                extractor=ExtractorInfo(agent="test"))


@pytest.fixture
def ctx(bundle_factory):
    root = bundle_factory({"manifest_version": "1", "case_id": "T",
                           "recorders": [{"id": "camA", "kind": "dvr", "sync": "network"}],
                           "sources": [{"path": "a.mp4", "kind": "video", "recorder_id": "camA"},
                                       {"path": "b.txt", "kind": "statement"},
                                       {"path": "c.txt", "kind": "statement"}]}, {"b.txt": "b", "c.txt": "c"})
    make_video(root / "a.mp4", seconds=1, shade=30)
    return make_ctx(root)


def _lookout_clip():
    return [card("v1", "S01", "P1", "tamper_device", present=["P2"]),
            card("v2", "S01", "P2", "wait_nearby")]                    # P2 keeps watch: their own act


def test_lookout_is_in_view_not_a_witness(ctx):
    cards = _lookout_clip() + [card("s1", "S02", "the man", "other", basis="reported", rec="human",
                                    act="claim_about_witnesses")]          # "nobody saw anything"
    er = resolve(ctx, cards, {}, [])
    tl = build_timeline(ctx, cards, er, SCHEMA, [])
    p2 = er.mention_entity["S01:P2"]
    assert any(e.event_type == "wait_nearby" and any(p.entity_id == p2 and p.part == "actor" for p in e.participants)
               for e in tl.events)
    assert tl.described_roles == {}                                     # nobody stated a role: none invented
    claim = next(c for c in tl.claims if c.card_id == "s1")
    assert claim.status == "unresolved"                                 # not "contradicted"
    assert "no source says any of them was a witness" in claim.detail


def test_nobody_saw_contradicted_only_by_a_stated_witness(ctx):
    cards = [card("v1", "S01", "Ravi Kumar", "wait_nearby", cues=CUES),
             card("s2", "S02", "Ravi Kumar", "other", basis="reported", rec="human", cues=CUES,
                  roles={"Ravi Kumar": "an eyewitness"}),
             card("s3", "S03", "the man", "other", basis="reported", rec="human", act="claim_about_witnesses")]
    er = resolve(ctx, cards, {}, [])
    tl = build_timeline(ctx, cards, er, SCHEMA, [])
    claim = next(c for c in tl.claims if c.card_id == "s3")
    assert claim.status == "contradicted"
    assert "is described as 'an eyewitness' in S02" in claim.detail


def test_lookout_called_a_bystander_elsewhere_is_a_role_clash(ctx):
    cards = [card("v1", "S01", "Ravi Kumar", "wait_nearby", cues=CUES),
             card("s2", "S02", "Ravi Kumar", "other", basis="reported", rec="human", cues=CUES,
                  roles={"Ravi Kumar": "the lookout"}),
             card("s3", "S03", "Ravi Kumar", "other", basis="reported", rec="human", cues=CUES,
                  roles={"Ravi Kumar": "a bystander"})]
    er = resolve(ctx, cards, {}, [])
    assert len({er.mention_entity[f"{s}:Ravi Kumar"] for s in ("S01", "S02", "S03")}) == 1   # roles never block
    tl = build_timeline(ctx, cards, er, SCHEMA, [])
    cr = critique(ctx, cards, er, tl, SCHEMA, [], {})
    clash = next(f for f in cr.findings if f.kind == "role_clash")
    assert "'the lookout' in S02" in clash.detail and "'a bystander' in S03" in clash.detail


@pytest.mark.parametrize("phrase,role", [
    ("the lookout", "accused"), ("a look-out", "accused"), ("lookouts", "accused"), ("look-outs", "accused"),
    ("his accomplice", "accused"), ("accomplices", "accused"), ("the accused persons", "accused"),
    ("a passer-by", "witness"), ("a passerby", "witness"), ("passers-by", "witness"), ("two passersby", "witness"),
    ("eye-witnesses", "witness"), ("a bystander", "witness"),
    # never matched by spelling: a stem would wrongly match these
    ("the woman in blue", None), ("someone passing by", None), ("he witnessed it", None), ("a wit", None),
    ("a suspicious man", None)])
def test_role_aliases_including_hyphenated(phrase, role):
    assert SCHEMA.role_of(phrase) == role


def _label_ctx(bundle_factory, roles_reply):
    root = bundle_factory({"manifest_version": "1", "case_id": "T",
                           "sources": [{"path": "b.txt", "kind": "statement"}]}, {"b.txt": "b"})
    return make_ctx(root, {"label|atm_tamper@1": {"labels": {"s1": "wait_nearby"}, "roles": roles_reply}})


def test_rephrased_role_mapped_by_model_and_checked(bundle_factory):
    from forensynth.agents.label import run_label
    ctx = _label_ctx(bundle_factory, {"s1": {"the man": "witness", "the woman": "hero", "the boy": "none"}})
    c = card("s1", "S01", "the man", "other", basis="reported", rec="human",
             roles={"the man": "someone passing by", "the woman": "a good samaritan", "the boy": "a kid",
                    "Ravi": "the accused"})
    notes = run_label(ctx, [c], SCHEMA)
    assert c.mapped_roles == {"the man": "witness"}    # "hero" isn't a schema role; "none" stays unmapped;
    assert any("'hero'" in n and "not in schema" in n for n in notes)   # "the accused" never went to the model


def test_model_mapping_is_shown_as_the_models_reading(ctx):
    cards = [card("v1", "S01", "Ravi Kumar", "wait_nearby", cues=CUES),
             card("s2", "S02", "Ravi Kumar", "other", basis="reported", rec="human", cues=CUES,
                  roles={"Ravi Kumar": "the lookout"}),
             card("s3", "S03", "Ravi Kumar", "other", basis="reported", rec="human", cues=CUES,
                  roles={"Ravi Kumar": "someone just passing by"})]
    cards[2].mapped_roles = {"Ravi Kumar": "witness"}
    er = resolve(ctx, cards, {}, [])
    tl = build_timeline(ctx, cards, er, SCHEMA, [])
    roles = tl.described_roles[er.mention_entity["S01:Ravi Kumar"]]
    assert [(r["role_name"], r["mapped_by"]) for r in roles] == [("accused", "alias"), ("witness", "model")]
    clash = next(f for f in critique(ctx, cards, er, tl, SCHEMA, [], {}).findings if f.kind == "role_clash")
    assert "'someone just passing by' in S03 (read as witness by the model)" in clash.detail
