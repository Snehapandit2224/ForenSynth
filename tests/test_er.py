"""Entity resolution: proposals, the identity checker's rules, whole-group checks, ablation."""
import random
from datetime import datetime

import pytest

from forensynth import times
from forensynth.er.resolver import resolve
from forensynth.models import Card, Constraint, ExtractorInfo, Grounding, Participant, TimeRange
from tests.helpers import make_ctx
from tests.media_fixtures import make_video

IST = times.tzinfo_for("Asia/Kolkata")
T = datetime(2024, 1, 15, 10, 5, tzinfo=IST)


@pytest.fixture
def ctx_factory(bundle_factory):
    def make(script=None, **cfg):
        root = bundle_factory({"manifest_version": "1", "case_id": "T", "sources": [
            {"path": "a.txt", "kind": "statement"}, {"path": "b.txt", "kind": "statement"},
            {"path": "c.txt", "kind": "email"}, {"path": "v1.mp4", "kind": "video"},
            {"path": "v2.mp4", "kind": "video"}]}, {"a.txt": "a", "b.txt": "b", "c.txt": "c"})
        make_video(root / "v1.mp4", seconds=1, shade=40)
        make_video(root / "v2.mp4", seconds=1, shade=90)
        return make_ctx(root, script, **cfg)
    return make


def card(cid, sid, mention, cues=None, t=None, participants=()):
    et = TimeRange(lo=t, hi=t, basis="explicit", recorder_id="human") if t else None
    return Card(card_id=cid, source_id=sid, mention=mention, description="d", identity_cues=cues or {},
                participants=[Participant(mention=p, part="present") for p in participants], event_time=et,
                grounding=Grounding(quote="d"), extractor=ExtractorInfo(agent="test"))


def link(res, a, b):
    pair = tuple(sorted((a, b)))
    return next((lk for lk in res.links if tuple(sorted((lk.a, lk.b))) == pair), None)


def same(res, a, b):
    return res.mention_entity[a] == res.mention_entity[b]


def test_full_name_and_phone_is_id3(ctx_factory):
    cards = [card("a1", "S01", "Kamala Iyer", {"name": "Kamala Iyer", "phone": "98450 62137"}),
             card("b1", "S02", "the caller", {"name": "Kamla Iyer", "phone": "9845062137"})]
    res = resolve(ctx_factory(), cards, {}, [])
    assert same(res, "S01:Kamala Iyer", "S02:the caller")
    assert link(res, "S01:Kamala Iyer", "S02:the caller").level == "ID3"        # transliteration tolerated


def test_common_single_name_only_possible(ctx_factory):
    cards = [card("a1", "S01", "Rahul", {"name": "Rahul"}), card("b1", "S02", "Rahul", {"name": "Rahul"})]
    res = resolve(ctx_factory(), cards, {}, [])
    assert not same(res, "S01:Rahul", "S02:Rahul")
    assert link(res, "S01:Rahul", "S02:Rahul").status == "possible"


def test_copresence_is_not_identity(ctx_factory):
    cards = [card("a1", "S01", "a man", t=T), card("b1", "S02", "a boy", t=T)]
    res = resolve(ctx_factory(), cards, {}, [])
    assert not same(res, "S01:a man", "S02:a boy") and link(res, "S01:a man", "S02:a boy") is None


def test_two_people_in_one_clip_never_merge(ctx_factory):
    look = {"top": "grey hoodie", "headwear": "pink cap", "carried": "black backpack"}
    cards = [card("v1", "S04", "P1", look), card("v2", "S04", "P2", look)]
    res = resolve(ctx_factory(), cards, {}, [])
    assert not same(res, "S04:P1", "S04:P2")


def test_two_black_hoodies_do_not_merge(ctx_factory):
    common = {"top": "black hoodie", "bottom": "black trousers"}
    cards = [card("v1", "S04", "P1", common), card("w1", "S05", "P1", common),
             card("v3", "S04", "P2", common), card("w2", "S05", "P2", common)]
    res = resolve(ctx_factory(), cards, {}, [])
    assert not same(res, "S04:P1", "S05:P1")


def test_distinctive_appearance_merges_across_clips(ctx_factory):
    rare = {"top": "grey hoodie stripes", "headwear": "pink cap", "carried": "backpack"}
    other = {"top": "mustard kurta", "carried": "green bag"}
    cards = [card("v1", "S04", "P1", rare), card("w1", "S05", "P1", rare),
             card("v2", "S04", "P2", other), card("w2", "S05", "P2", other)]
    res = resolve(ctx_factory(), cards, {}, [])
    assert same(res, "S04:P1", "S05:P1") and link(res, "S04:P1", "S05:P1").level == "ID2"
    assert not same(res, "S04:P1", "S05:P2")


def test_short_voice_is_id1_long_voice_id2(ctx_factory):
    voices = {"S01:SPK": {"embedding": [1.0, 0.0], "speech_s": 4.2},
              "S02:SPK": {"embedding": [0.99, 0.05], "speech_s": 30.0},
              "S03:SPK": {"embedding": [0.98, 0.06], "speech_s": 25.0}}
    cards = [card("a", "S01", "SPK", {"voice": "S01:SPK"}), card("b", "S02", "SPK", {"voice": "S02:SPK"}),
             card("c", "S03", "SPK", {"voice": "S03:SPK"})]
    res = resolve(ctx_factory(), cards, voices, [])
    assert link(res, "S01:SPK", "S02:SPK").level == "ID1" and not same(res, "S01:SPK", "S02:SPK")
    assert link(res, "S02:SPK", "S03:SPK").level == "ID2" and same(res, "S02:SPK", "S03:SPK")


def test_weak_chain_does_not_merge(ctx_factory):
    cards = [card("a", "S01", "Ravi", {"name": "Ravi"}), card("b", "S02", "Ravi", {"name": "Ravi", "top": "red shirt", "carried": "blue bag"}),
             card("c", "S03", "someone", {"top": "red shirt", "carried": "blue bag"})]
    res = resolve(ctx_factory(), cards, {}, [])
    assert len({res.mention_entity[k] for k in ("S01:Ravi", "S02:Ravi", "S03:someone")}) == 3


def test_whole_group_check(ctx_factory):
    rare = {"top": "grey hoodie stripes", "headwear": "pink cap", "carried": "backpack"}
    cards = [card("v1", "S04", "P1", rare), card("v2", "S04", "P2", rare), card("a1", "S01", "the boy", rare),
             card("o1", "S02", "a woman", {"top": "mustard kurta", "carried": "green bag"}),
             card("o2", "S03", "a guard", {"top": "blue uniform", "headwear": "beret"})]
    res = resolve(ctx_factory(), cards, {}, [])
    groups = [res.mention_entity[k] for k in ("S04:P1", "S04:P2", "S01:the boy")]
    assert groups[0] != groups[1]                     # never both clip people in one group
    rejected = [lk for lk in res.links if lk.status == "rejected" and "cannot-link" in lk.reason]
    assert rejected


def test_llm_decline_and_cited_cues(ctx_factory):
    script = {"er.propose|S01:A Person|S02:B Person": {"decision": "different", "evidence": []},
              "er.propose|*": {"decision": "same", "evidence": [{"type": "appearance"}]}}
    cards = [card("a", "S01", "A Person", {"name": "Ravi Kumar"}), card("b", "S02", "B Person", {"name": "Ravi Kumar"}),
             card("c", "S03", "C Person", {"name": "Ravi Kumar"})]
    res = resolve(ctx_factory(script), cards, {}, [])
    assert link(res, "S01:A Person", "S02:B Person").status == "rejected"
    # the model cited only appearance; the shared name was not cited, so it does not count (R1)
    assert not same(res, "S01:A Person", "S03:C Person")


def test_ablation_accepts_proposals(ctx_factory):
    script = {"er.propose|*": {"decision": "same", "evidence": [{"type": "appearance"}]}}
    ctx = ctx_factory(script)
    ctx.cfg.ablation["identity_checker"] = False
    cards = [card("a", "S01", "Rahul", {"name": "Rahul"}), card("b", "S02", "Rahul", {"name": "Rahul"})]
    res = resolve(ctx, cards, {}, [])
    assert same(res, "S01:Rahul", "S02:Rahul")


def test_human_must_merge_clash_reopens(ctx_factory):
    cards = [card("v1", "S04", "P1"), card("v2", "S04", "P2")]
    human = Constraint(kind="must_merge", targets=["S04:P1", "S04:P2"], origin="human")
    res = resolve(ctx_factory(), cards, {}, [human])
    assert any(f.kind == "human_answer_clash" for f in res.findings)
    assert not same(res, "S04:P1", "S04:P2")


def test_fused_group_reported(ctx_factory):
    cards = [card("a", "S01", "Ravi Kumar", {"name": "Ravi Kumar", "phone": "9876543210"}),
             card("b", "S02", "Arjun Rao", {"name": "Arjun Rao", "phone": "9876543210"})]
    res = resolve(ctx_factory(), cards, {}, [])
    assert any(f.kind == "fused_group" for f in res.findings)


def test_accounts_and_labels_and_determinism(ctx_factory):
    cards = [card("c1", "S03", "walker88@example.com", participants=["the man"]),
             card("a1", "S01", "Kamala Iyer", {"name": "Kamala Iyer"}, t=T),
             card("b1", "S02", "Kamala Iyer", {"name": "Kamala Iyer"}, t=T)]
    ctx = ctx_factory()
    res = resolve(ctx, cards, {}, [])
    types = {e.type for e in res.entities}
    assert "account" in types and "person" in types
    assert any(e.label == "Person A" for e in res.entities)
    shuffled = cards[:]
    random.Random(3).shuffle(shuffled)
    res2 = resolve(ctx, shuffled, {}, [])
    assert [e.model_dump() for e in res.entities] == [e.model_dump() for e in res2.entities]
