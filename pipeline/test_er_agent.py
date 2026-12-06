"""
The LLM-based ER (agents/er_agent.py, agents/identity_graph.py) with a
scripted LLM: what the code does with good, wrong and missing answers.
Synthetic observations - no real case, no model, no GPU.

    python -m pytest pipeline/test_er_agent.py
    python pipeline/test_er_agent.py        # without pytest
"""
import json
import logging
import re
import sys
import tempfile
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents" / "text agent"), str(_root / "memory"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import er_agent as E  # noqa: E402
import identity_graph as G  # noqa: E402


def _o(oid, entity, ev, modality, ts="2026-11-20T09:02:00", **kw):
    return {"obs_id": oid, "entity": entity, "evidence_id": ev, "modality": modality, "timestamp": ts,
            "time_basis": "explicit", "content": f"{entity} does something", "event_type": "OTHER", **kw}


CAP = {"headwear": "black cap", "upper_clothing": "grey hoodie"}
OBS = [
    _o("O1", "unknown_person_A@E1", "E1", "video", appearance="black cap, grey hoodie", attributes=CAP, device_id="CAM_1",
       event_end="2026-11-20T09:02:30"),
    _o("O2", "unknown_person_B@E1", "E1", "video", appearance="red shirt", device_id="CAM_1", event_end="2026-11-20T09:02:30"),
    _o("O3", "unknown_person_A@E3", "E3", "video", ts="2026-11-20T09:05:00", appearance="black cap, grey hoodie",
       attributes=CAP, device_id="CAM_2"),
    _o("O4", "E2_SPEAKER_00", "E2", "audio", ts="2026-11-20T09:05:00", content="says he is inside", contact_ids=["98450 62137"]),
    _o("O5", "Ravi", "E4", "text", ts="2026-11-20T09:01:00", content="Ravi: at the gate now", contact_ids=["+91 98450 62137"],
       appearance="black cap, grey hoodie"),      # a description: something to compare with a camera
    _o("O6", "rk_ops", "E5", "text", ts="2026-11-20T09:10:00", entity_type="account", event_type="COPY",
       content="rk_ops copied plans.zip"),
    _o("O7", "unknown_person_2@C_FIR", "C_FIR", "text", ts="", fir_derived=True, appearance="black cap",
       alleged_roles=[{"person": "unknown_person_2@C_FIR", "role": "suspect", "by": "Asha"}]),
    _o("O8", "E6_Speaker_Unknown", "E6", "audio", extraction_status="undiarized"),
]
OBS_OF = {o["entity"]: o["obs_id"] for o in OBS} | {"Meena": "O9"}


def mid(r, label):
    return next(m.mention_id for m in r.mentions if m.label == label)


class Script:
    """Answers from a table of (label, label) -> (relation, strength); the
    reasons cite one observation of each side."""
    available, model = True, "scripted"

    def __init__(self, table=None, link=None, review=None, overview=None, pair=None, bad_first=False):
        self.table, self.link, self.review, self.overview, self.pair = table or {}, link or {}, review, overview, pair
        self.bad_first, self.calls = bad_first, []

    @staticmethod
    def labels(block):
        m = re.search(r"called ([^\n]+)", block)
        return set(m.group(1).split(", ")) if m else set()

    def decide(self, a, b, table):
        for (x, y), v in table.items():
            if (x in a and y in b) or (y in a and x in b):
                return v
        return ("different", "moderate")

    def cite(self, a, b):
        return [f"{', '.join(OBS_OF[x] for x in sorted(a | b))}: as the profiles say"]

    def ask(self, system, user, max_tokens=0, schema=None):
        self.calls.append(system[:30])
        if system in (E.MATCH_PROMPT, E.LINK_PROMPT):
            head, cands = user.split("\n\nCANDIDATES:\n")
            target = self.labels(head)
            answers = []
            for block in re.split(r"\n\n(?=C\d+:)", cands):
                k = block.split(":")[0]
                other = self.labels(block)
                rel, strength = self.decide(target, other, self.link if system == E.LINK_PROMPT else self.table)
                reasons = self.cite(target, other)
                if self.bad_first and len(self.calls) == 1:
                    reasons = ["O99: made up"]
                answers.append({"candidate": k, "relation": rel, "strength": strength, "for": reasons, "against": []})
            return {"answers": answers}
        if system == E.PAIR_PROMPT:
            x, y = user.split("\n\nY:\n")
            a, b = self.labels(x), self.labels(y)
            rel, strength = (self.pair or self.decide)(a, b, self.table) if self.pair else self.decide(a, b, self.table)
            return {"relation": rel, "strength": strength, "for": self.cite(a, b), "against": []}
        if system == E.REVIEW_PROMPT:
            return self.review(user) if self.review else {"remove": [], "why": "all fine"}
        if system == E.OVERVIEW_PROMPT:
            return self.overview(user) if self.overview else {"pairs": []}
        return None


TABLE = {("unknown_person_A@E1", "unknown_person_A@E3"): ("same", "strong"),
         ("unknown_person_A@E1", "E2_SPEAKER_00"): ("same", "moderate"),
         ("E2_SPEAKER_00", "Ravi"): ("same", "strong"),
         ("unknown_person_A@E1", "Ravi"): ("same", "moderate"),
         ("unknown_person_2@C_FIR", "unknown_person_A@E1"): ("same", "weak")}


def _run(llm, observations=OBS, **kw):
    return E.resolve(observations, "C1", llm, **kw)


def _groups(result):
    return sorted(sorted(e["aliases"]) for e in result["canonical_entities"])


# ── 1, 2: mentions and hard facts ────────────────────────────────────────────

def test_one_mention_per_label_per_file():
    ms = G.build_mentions(OBS)
    assert len(ms) == len(OBS)
    a = next(m for m in ms if m.label == "unknown_person_A@E1")
    assert a.attributes == CAP and a.times[0][:2] == ["2026-11-20T09:02:00", "2026-11-20T09:02:30"]
    assert next(m for m in ms if m.label == "unknown_person_2@C_FIR").fir_only
    assert next(m for m in ms if m.label == "Ravi").name == "Ravi" and a.name is None


def test_an_unidentifiable_sighting_is_not_a_description():
    m = G.build_mentions([_o("O1", "x", "E1", "video", identifiable=False, appearance="black cap", attributes=CAP)])[0]
    assert m.looks == [] and m.attributes == {}


def test_a_face_never_seen_is_said_in_the_profile():
    a = _o("O1", "p_A@E1", "E1", "video", appearance="grey jacket", attributes=CAP, face_seen=False)
    b = _o("O2", "p_A@E2", "E2", "video", appearance="grey jacket", attributes=CAP, face_seen=False)
    ms = G.build_mentions([a, b])
    assert all(m.face_seen is False for m in ms)
    assert "face: never seen on camera" in G.profile_text(ms)
    ms = G.build_mentions([a, {**b, "face_seen": True}])
    assert "never seen" not in G.profile_text(ms)                          # one camera saw it
    assert G.build_mentions([_o("O3", "Ravi", "E3", "text")])[0].face_seen is None   # no camera, nothing said


def test_hard_facts():
    r = E.Resolver(OBS, E.CachedLLM(None))
    pair = lambda x, y: G.pair_key(mid(r, x), mid(r, y))
    assert "one file" in r.different[pair("unknown_person_A@E1", "unknown_person_B@E1")]
    assert pair("rk_ops", "Ravi") in r.not_same and pair("rk_ops", "Ravi") not in r.different
    assert not any(mid(r, "E6_Speaker_Unknown") in p for p in list(r.different) + list(r.not_same))
    assert pair("unknown_person_A@E1", "unknown_person_A@E3") not in r.different        # missing evidence blocks nothing


def test_one_camera_two_clips_same_moment_is_two_people():
    obs = [_o("O1", "p_A@E1", "E1", "video", device_id="CAM_1"), _o("O2", "p_A@E9", "E9", "video", device_id="CAM_1")]
    ms = G.build_mentions(obs)
    assert "same moment" in G.hard_facts(ms)[0][G.pair_key("M1", "M2")]


def test_clues_are_measured_not_decided():
    ms = {m.label: m for m in G.build_mentions(OBS)}
    assert any("same phone" in c for c in G.clues(ms["E2_SPEAKER_00"], ms["Ravi"]))


# ── 7: the graph ─────────────────────────────────────────────────────────────

def test_weak_never_joins_and_strongest_wins_a_contradiction():
    ms = G.build_mentions([_o(f"O{i}", f"x{i}", f"E{i}", "text") for i in (1, 2, 3)])
    edges = {e["pair"]: e for e in [G.new_edge("M1", "M2", "same", "strong"), G.new_edge("M2", "M3", "same", "moderate"),
                                    G.new_edge("M1", "M3", "same", "weak")]}
    built = G.build_groups(ms, edges, {G.pair_key("M1", "M3"): "test"})
    assert built["groups"] == [["M1", "M2"], ["M3"]]
    assert built["contradictions"][0]["edge"] == G.pair_key("M2", "M3")
    assert G.pair_key("M1", "M3") in built["possibly_same"]


def test_votes_lower_the_weight():
    e = G.new_edge("M1", "M2", "same", "moderate", votes=["same", "same", "different"])
    assert G.weight(e) < G.MERGE_WEIGHT


def test_an_edge_that_flips_twice_is_left_unresolved():
    e = G.new_edge("M1", "M2", "same", "moderate")
    G.set_relation(e, "different", "moderate", "x")
    G.set_relation(e, "same", "moderate", "y")
    assert e["relation"] == "unresolved" and e["locked"]


def test_a_group_held_by_one_moderate_edge_is_fragile():
    ms = G.build_mentions([_o(f"O{i}", f"x{i}", f"E{i}", "text") for i in (1, 2, 3)])
    edges = {e["pair"]: e for e in [G.new_edge("M1", "M2", "same", "strong"), G.new_edge("M2", "M3", "same", "moderate")]}
    assert G.build_groups(ms, edges, {})["fragile"] == [["M1", "M2", "M3"]]


# ── 3-6, 8-10: the run ───────────────────────────────────────────────────────

def test_full_run_joins_people_across_files_and_modalities():
    res = _run(Script(TABLE))
    assert ["E2_SPEAKER_00", "Ravi", "unknown_person_A@E1", "unknown_person_A@E3"] in _groups(res)
    assert ["unknown_person_B@E1"] in _groups(res) and ["rk_ops"] in _groups(res)


def test_a_camera_figure_and_a_voice_with_nothing_else_are_not_joined():
    """A figure on camera (a description only) and a voice on the phone (a number only) share no kind of identity
    fact: a "same" between them rests on time alone, which is weak."""
    obs = [o for o in OBS if o["obs_id"] in ("O1", "O4")]
    res = _run(Script(TABLE), observations=obs)
    assert ["E2_SPEAKER_00", "unknown_person_A@E1"] not in _groups(res)
    assert res["mode"] == "full" and res["llm_calls_made"] > 0


def test_the_same_phone_number_joins_without_asking_and_a_review_cannot_undo_it():
    obs = [_o("O1", "Asha Rao", "E1", "text", contact_ids=["+91 90000 11111"]),
           _o("O2", "AR mobile", "E2", "text", contact_ids=["90000 11111"])]
    OBS_OF.update({"Asha Rao": "O1", "AR mobile": "O2"})
    remove_all = lambda user: {"remove": re.findall(r"^(E\d+):", user, re.M), "why": "names differ"}  # noqa: E731
    res = _run(Script({}, review=remove_all), observations=obs)
    assert ["AR mobile", "Asha Rao"] in _groups(res)


def test_nothing_to_compare_is_never_joined():
    """One side has only a name, the other only a description: a model's "same" is refused."""
    obs = [_o("O1", "Meena", "E1", "text"),
           _o("O2", "unknown_person_A@E9", "E9", "video", appearance="blue sari", attributes={"upper_clothing": "blue sari"})]
    OBS_OF.update({"Meena": "O1", "unknown_person_A@E9": "O2"})
    res = _run(Script({("Meena", "unknown_person_A@E9"): ("same", "strong")}), observations=obs)
    assert ["Meena", "unknown_person_A@E9"] not in _groups(res)
    # a role is not who she is: "technician" against a figure carrying a toolbox is still nothing to compare
    # (anyone can carry the toolbox) - the model's "same" is refused all the same
    obs[0]["described_as"] = "technician"
    res = _run(Script({("Meena", "unknown_person_A@E9"): ("same", "strong")}), observations=obs)
    assert ["Meena", "unknown_person_A@E9"] not in _groups(res)
    assert "described as: technician" in G.profile_text([m for m in G.build_mentions(obs) if m.label == "Meena"])


def test_an_answer_is_filed_between_the_mentions_it_cites():
    r = E.Resolver(OBS, E.CachedLLM(None))
    g, h = [mid(r, "unknown_person_B@E1"), mid(r, "Ravi")], [mid(r, "E2_SPEAKER_00")]
    assert r.pair_for(g, h, ["O5, O4: the same number"]) == (mid(r, "Ravi"), mid(r, "E2_SPEAKER_00"))


def test_a_statement_with_no_doer_is_nobody_for_er():
    obs = [_o("O1", "unknown_person_S4@F", "F", "text", fir_derived=True, actor_stated=False),
           _o("O2", "Ravi", "F", "text", fir_derived=True, actor_stated=True, mentioned_entities=["unknown_person_S9@F"]),
           _o("O3", "unknown_person_S9@F", "F", "text", fir_derived=True, actor_stated=False)]
    labels = {m.label for m in G.build_mentions(obs)}
    assert "unknown_person_S4@F" not in labels and "Ravi" in labels
    assert "unknown_person_S9@F" in labels          # something was done to it: it is somebody


def test_an_account_with_a_persons_own_number_is_linked_to_them_by_code():
    obs = [_o("O1", "Asha Rao", "E1", "text", contact_ids=["+91 90000 44444"]),
           _o("O2", "AR saved", "E2", "text", entity_type="account", contact_ids=["90000 44444"])]
    res = E.resolve(obs, "C1", None)                           # no model
    assert [l for l in res["links"] if l["thing"] == "AR saved" and l["relation"] == "used_by" and l["strength"] == "strong"]
    assert not any({"Asha Rao", "AR saved"} <= set(e["aliases"]) for e in res["canonical_entities"])


def test_a_weak_different_does_not_stop_a_join_but_a_moderate_one_does():
    ms = [G.Mention(mention_id=f"M{i}", label=l, file=f"E{i}", modality="video") for i, l in enumerate("xyz", 1)]
    def edge(a, b, rel, strength):
        return {"pair": G.pair_key(a, b), "a": a, "b": b, "relation": rel, "strength": strength, "for": [], "against": []}
    joins = [edge("M1", "M2", "same", "moderate"), edge("M2", "M3", "same", "moderate")]
    weak = {e["pair"]: e for e in joins + [edge("M1", "M3", "different", "weak")]}
    assert [["M1", "M2", "M3"]] == G.build_groups(ms, weak, {})["groups"]
    firm = {e["pair"]: e for e in joins + [edge("M1", "M3", "different", "moderate")]}
    out = G.build_groups(ms, firm, {})
    assert len(out["groups"]) == 2 and out["contradictions"]


def test_a_name_and_an_unnamed_label_in_one_document_may_be_one_person():
    obs = [_o("O1", "unknown_owner_1@extract", "E8", "text", contact_ids=["+91 90000 22222"]),
           _o("O2", "Asha Rao", "E8", "text"),
           _o("O3", "Ravi Kumar", "E8", "text"),
           _o("O4", "Asha Rao", "E9", "text", contact_ids=["90000 22222"])]
    ms = G.build_mentions(obs)
    by = {(m.label, m.file): m.mention_id for m in ms}
    different, _ = G.hard_facts(ms)
    assert G.pair_key(by[("unknown_owner_1@extract", "E8")], by[("Asha Rao", "E8")]) not in different
    assert G.pair_key(by[("Asha Rao", "E8")], by[("Ravi Kumar", "E8")]) in different     # two names: told apart
    res = E.resolve(obs, "C1", None)                       # no model: the phone number alone joins them
    assert any({"unknown_owner_1@extract", "Asha Rao"} <= set(e["aliases"]) for e in res["canonical_entities"])


def test_a_name_said_to_a_voice_is_a_clue_and_something_to_compare():
    obs = [_o("O1", "rec_SPEAKER_01", "E7", "audio", identity_embedding=[0.1] * 4),
           _o("O2", "Ravi Kumar", "E7", "audio", reported_by="rec_SPEAKER_00", recipients=["rec_SPEAKER_01"]),
           _o("O3", "rec_SPEAKER_00", "E7", "audio", identity_embedding=[0.2] * 4)]
    ms = {m.label: m for m in G.build_mentions(obs)}
    voice, name = ms["rec_SPEAKER_01"], ms["Ravi Kumar"]
    assert G.comparable(voice, name) == {"name"}
    assert any("said the name Ravi Kumar while speaking to rec_SPEAKER_01" in c for c in G.clues(name, voice))
    assert not G.comparable(ms["rec_SPEAKER_00"], name)     # the one who said it is not who it was said to
    assert "[said by rec_SPEAKER_00, to rec_SPEAKER_01]" in G.profile_text([name])


def test_a_bystanders_line_says_who_acts_in_it():
    obs = [_o("O1", "unknown_person_B@E3", "E3", "video", content="unknown_person_B@E3 leaves with a red case",
              mentioned_entities=["unknown_person_A@E3"])]
    m = next(m for m in G.build_mentions(obs) if m.label == "unknown_person_A@E3")
    assert "the one acting is unknown_person_B@E3" in G.profile_text([m])


def test_a_name_said_in_a_recording_is_not_told_apart_from_a_voice():
    voice = [0.1] * 4
    obs = [_o("O1", "rec_SPEAKER_01", "E7", "audio", identity_embedding=voice),
           _o("O2", "Ravi Kumar", "E7", "audio", reported_by="rec_SPEAKER_00"),
           _o("O3", "rec_SPEAKER_00", "E7", "audio", identity_embedding=[0.2] * 4)]
    ms = {m.label: m for m in G.build_mentions(obs)}
    different, _ = G.hard_facts(list(ms.values()))
    pair = lambda a, b: G.pair_key(ms[a].mention_id, ms[b].mention_id)  # noqa: E731
    assert pair("rec_SPEAKER_01", "Ravi Kumar") not in different        # may be the same: ER asks
    assert pair("rec_SPEAKER_01", "rec_SPEAKER_00") in different        # two voices: told apart


def test_weak_fir_match_stays_possible_not_merged():
    res = _run(Script(TABLE))
    fir = next(e for e in res["canonical_entities"] if "unknown_person_2@C_FIR" in e["aliases"])
    assert fir["aliases"] == ["unknown_person_2@C_FIR"] and fir["possibly_same_as"] and fir["fir_only"]
    assert any(q["relation"] == "same" and q["strength"] in ("weak", "moderate") for q in res["open_questions"])


def test_no_roles_but_the_allegations_pass_through():
    res = _run(Script(TABLE))
    assert all(e["role"] == "unknown" for e in res["canonical_entities"])
    fir = next(e for e in res["canonical_entities"] if "unknown_person_2@C_FIR" in e["aliases"])
    assert fir["alleged_roles"][0]["role"] == "suspect"


def test_an_answer_citing_nothing_real_is_sent_back():
    llm = Script(TABLE, bad_first=True)
    res = _run(llm)
    assert ["E2_SPEAKER_00", "Ravi", "unknown_person_A@E1", "unknown_person_A@E3"] in _groups(res)
    assert all("O99" not in r for e in res["identity_graph"]["edges"] for r in e["for"])


def test_a_reason_about_somebody_else_does_not_count():
    r = E.Resolver(OBS, E.CachedLLM(None))
    a, b = mid(r, "unknown_person_A@E1"), mid(r, "unknown_person_A@E3")
    kept, problems = r.reasons_ok(["O1, O3: same cap", "O5: Ravi is at the gate"], r.obs_of([a], [b]))
    assert kept == ["O1, O3: same cap"] and "not asked about" in problems[0]


def test_pairs_known_to_be_two_people_are_never_asked():
    llm = Script(TABLE)
    r = E.Resolver(OBS, E.CachedLLM(llm))
    r.match_round("within_modality", same_modality=True)
    a, b = mid(r, "unknown_person_A@E1"), mid(r, "unknown_person_B@E1")
    assert G.pair_key(a, b) not in r.edges and G.pair_key(a, b) not in r.asked


def test_an_account_is_linked_never_merged():
    res = _run(Script(TABLE, link={("rk_ops", "Ravi"): ("used_by", "moderate")}))
    assert ["rk_ops"] in _groups(res)
    link = res["links"][0]
    assert link["thing"] == "rk_ops" and link["relation"] == "used_by"
    assert link["person"] == next(e["entity_id"] for e in res["canonical_entities"] if "Ravi" in e["aliases"])


def test_a_contradiction_goes_to_review_which_removes_an_edge():
    table = {**TABLE, ("unknown_person_B@E1", "Ravi"): ("same", "strong")}
    seen = []

    def review(user):
        seen.append(user)
        return {"remove": [re.search(r"(E\d+): unknown_person_B@E1|(E\d+): Ravi = unknown_person_B@E1", user).group(1) or "E1"],
                "why": "O2 shows a red shirt"} if "unknown_person_B@E1" in user else {"remove": [], "why": "-"}
    res = _run(Script(table, review=review))
    assert seen and "CANNOT BE THE SAME" in seen[0]
    assert not any({"unknown_person_A@E1", "unknown_person_B@E1"} <= set(e["aliases"]) for e in res["canonical_entities"])


def test_disagreeing_votes_leave_it_unresolved():
    answers = iter([("different", "moderate"), ("unresolved", "weak")] * 20)
    table = {**TABLE, ("unknown_person_A@E1", "E2_SPEAKER_00"): ("same", "weak")}
    res = _run(Script(table, pair=lambda a, b, t: next(answers)))
    assert any(q["relation"] == "unresolved" for q in res["open_questions"])


def test_final_review_can_find_a_split_person():
    table = {k: v for k, v in TABLE.items() if "Ravi" not in k}

    def overview(user):
        key = lambda label: re.search(rf"^(G\d+): [^\n]*{re.escape(label)}", user, re.M).group(1)
        return {"pairs": [{"a": key("Ravi"), "b": key("E2_SPEAKER_00"), "why": "same phone"}]}
    llm = Script(table, overview=overview)
    llm.pair = lambda a, b, t: ("same", "strong") if "Ravi" in a | b else ("different", "moderate")
    res = _run(llm)
    assert any("Ravi" in e["aliases"] and len(e["aliases"]) > 1 for e in res["canonical_entities"])


def test_a_rerun_starts_from_the_graph_and_asks_only_the_disputed():
    cache = Path(tempfile.mkdtemp()) / "c.json"
    first = _run(Script(TABLE), cache_path=cache)
    llm = Script({**TABLE, ("unknown_person_A@E1", "E2_SPEAKER_00"): ("different", "strong"),
                  ("E2_SPEAKER_00", "unknown_person_A@E3"): ("different", "strong")})
    again = _run(llm, previous=first, targets=[["E2_SPEAKER_00", "unknown_person_A@E1"]], cache_path=cache)
    assert again["mode"] == "rerun"
    assert llm.calls and len(llm.calls) < first["llm_calls_made"] + 1
    assert again["evidence_hash"] == first["evidence_hash"]


def test_new_evidence_means_a_full_run():
    first = _run(Script(TABLE))
    more = OBS + [_o("O9", "Meena", "E7", "text")]
    assert _run(Script(TABLE), observations=more, previous=first)["mode"] == "full"


def test_answers_come_from_the_cache_the_second_time():
    cache = Path(tempfile.mkdtemp()) / "c.json"
    first = _run(Script(TABLE), cache_path=cache)
    llm = Script(TABLE)
    again = _run(llm, cache_path=cache)
    assert llm.calls == [] and again["llm_answers_from_cache"] > 0 and _groups(again) == _groups(first)


def test_without_an_llm_only_near_certain_clues_join():
    res = _run(None)
    assert res["mode"] == "fallback" and ["E2_SPEAKER_00", "Ravi"] in _groups(res)
    assert ["unknown_person_A@E1"] in _groups(res)            # looks alone are not enough without the LLM


def test_output_is_what_the_timeline_and_report_read():
    res = _run(Script(TABLE))
    for e in res["canonical_entities"]:
        assert {"entity_id", "primary_alias", "aliases", "sources", "confidence_score", "roles", "role_source",
                "modalities", "locations", "earliest_timestamp", "latest_timestamp"} <= set(e)
    every = {o for e in res["canonical_entities"] for o in e["sources"]}
    assert every == {o["obs_id"] for o in OBS}                  # every observation belongs to exactly one person
    assert sum(len(e["sources"]) for e in res["canonical_entities"]) == len(OBS)
    assert {c["cluster_id"] for c in res["clusters"]} == {e["entity_id"] for e in res["canonical_entities"]}
    json.dumps(res)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {type(exc).__name__} {exc}")
    sys.exit(1 if failed else 0)


# ── people who appear without acting ────────────────────────────────────────

def test_people_who_never_act_are_still_people():
    import identity_graph as IG
    obs = [{"obs_id": "O1", "entity": "unknown_person_A@E1", "evidence_id": "E1", "modality": "video", "content": "A pulls a bag from B",
            "timestamp": "2026-11-20T09:02:00", "mentioned_entities": ["unknown_person_B@E1"], "device_id": "CAM_1",
            "others_seen": {"unknown_person_B@E1": {"identifiable": True, "attributes": {"top": "green saree"}, "appearance": "green saree"}}},
           {"obs_id": "O2", "entity": "email_a1", "evidence_id": "E2", "modality": "text", "content": "sends the zip",
            "mentioned_entities": ["email_b2"], "reported_by": "email_a1"},
           {"obs_id": "O3", "entity": "Ravi", "evidence_id": "E3", "modality": "text", "content": "Ravi ran", "how_known": "was_told", "timestamp": "2026-11-20T09:00:00",
            "told_by": "Meena", "reported_by": "Asha"}]
    ms = {m.label: m for m in IG.build_mentions(obs)}
    assert {"unknown_person_B@E1", "email_b2", "Meena", "Asha"} <= set(ms)
    b = ms["unknown_person_B@E1"]
    assert b.obs_ids == [] and b.ref_ids == ["O1"] and b.attributes["top"] == "green saree" and b.times and b.identifiable
    assert "not acting" in IG.profile_text([b]) and "O1" in IG.profile_text([b])
    assert ms["Meena"].times == []                                          # telling is not being there
    assert ms["unknown_person_A@E1"].obs_ids == ["O1"] and ms["email_a1"].ref_ids == []   # the actor's own report is not a second role


def test_possibly_the_same_lists_only_people_who_could_still_be_joined():
    obs = [_o("O1", "Asha Rao", "E1", "text", appearance="red sari"),
           _o("O2", "unknown_person_A@E9", "E9", "video", appearance="red sari", attributes={"upper_clothing": "red sari"}),
           _o("O3", "rk_ops", "E5", "text", entity_type="account"),
           _o("O4", "unknown_person_3@E6", "E6", "text")]           # nothing to compare with a description and a name
    ms = {m.label: m for m in G.build_mentions(obs)}
    edges = {}
    for x, y in (("Asha Rao", "unknown_person_A@E9"), ("Asha Rao", "rk_ops"), ("Asha Rao", "unknown_person_3@E6")):
        a, b = ms[x].mention_id, ms[y].mention_id
        edges[G.pair_key(a, b)] = G.new_edge(a, b, "unresolved", "weak", [], [])
    res = G.to_result("C1", list(ms.values()), edges, G.build_groups(list(ms.values()), edges, {}), [], {})
    asha = next(e for e in res["canonical_entities"] if e["primary_alias"] == "Asha Rao")
    assert asha["possibly_same_as"] == [ms["unknown_person_A@E9"].mention_id]   # not the account, not "nothing to compare"
