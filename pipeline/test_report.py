"""
The report (agents/report_builder.py, agents/report_render.py), the
reasoning trail (llm_client) and the memory store's new tables. Built from
the other tests' synthetic case, run through Timeline, Roles, Critique and
Showrunner with scripted models - never a real one.

    python -m pytest pipeline/test_report.py
"""
import copy
import json
import logging
import re
import sys
import tempfile
from pathlib import Path

_root = Path(__file__).parent.parent
for _p in [str(_root / "agents"), str(_root / "agents" / "field_agents"), str(_root / "memory"), str(_root / "pipeline"), str(_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
logging.disable(logging.WARNING)

import event_graph as EG  # noqa: E402
import llm_client as L  # noqa: E402
import report_builder as RB  # noqa: E402
import report_render as RR  # noqa: E402
import showrunner_v2 as S  # noqa: E402
import test_critique as TC  # noqa: E402

TITLES = ["How to Read This Report", "The Full Picture in Plain English", "Who Was Involved — Entity Resolution",
          "What Happened — Timeline of Events", "The Evidence", "The FIR and Its Claims",
          "Evidence Gaps — What the System Found Missing", "System Decisions — How the AI Revised Its Analysis",
          "What Still Needs Human Review", "Final Verdict", "Case Narrative", "Appendix A — Reasoning Trail",
          "Appendix B — Observations"]


def inputs():
    """Two rounds: a cause disputed, the timeline kept its answer."""
    for agent in ("timeline", "roles", "critique", "showrunner", "report"):
        L.take_trail(agent)
    er, tl, roles = TC.results()
    crit1 = TC._run(TC.Script({"cause": ("wrong", "strong")}), er, tl, roles)
    d1 = S.decide(crit1, {"er": er, "tl": tl, "roles": roles})
    crit2 = TC._run(TC.Script({"cause": ("wrong", "strong")}), er, tl, roles, previous=[crit1])
    crit2["critique_version"] = "C2"
    d2 = S.decide(crit2, {"er": er, "tl": tl, "roles": roles}, d1)
    trails = [{**L.take_trail(a), "run_label": "x"} for a in ("timeline", "roles", "critique", "showrunner")]
    roles_runs = [{**roles, "round": 1, "er_version": 1, "tl_version": "V1"}, {**roles, "round": 2, "er_version": 1, "tl_version": "V1"}]
    return {"observations": TC.OBS, "er": er, "tl": tl, "roles": roles, "er_versions": [er], "tl_versions": [tl],
            "roles_runs": roles_runs, "critiques": [crit1, crit2], "decisions": [d1, d2], "claims": {"claims": TC.CLAIMS},
            "schema": None, "fir_record": {"fir_number": "12/2026", "informant": "Meena"}, "extractor_runs": [], "trails": trails}


class Prose:
    """A scripted model for the two pieces of prose."""
    available, model, label = True, "scripted", "report"

    def __init__(self, sentences):
        self.sentences, self.asked = sentences, 0

    def ask(self, system, user, max_tokens=0, schema=None):
        self.asked += 1
        evs = re.findall(r"^(E\d+) ", user, re.M)
        return {"sentences": [{"text": s.format(*evs), "events": [evs[0]]} for s in self.sentences]}


def model(llm=None, **kw):
    return RB.Report("C1", {**inputs(), **kw}, llm).build()


def section(m, sid):
    return next(s for s in m["sections"] if s["id"] == sid)


# ── the format ───────────────────────────────────────────────────────────────

def test_the_old_format_with_the_new_sections_in_order():
    assert [s["title"] for s in model()["sections"]] == TITLES


def test_every_citation_resolves_and_everything_appears():
    m = model()
    assert RB.check_model(m) == []
    text = json.dumps(m)
    assert all(f'"e-{e["event_id"]}"' in text for e in inputs()["tl"]["events"])
    assert all(f'"c-{c["claim_id"]}"' in text for c in inputs()["tl"]["claims_tested"])
    assert len([b for b in section(m, "open")["blocks"] if b["type"] == "item"]) == len(inputs()["decisions"][-1]["open_questions"])


def test_the_guide_reads_the_agents_own_numbers():
    before = json.dumps(section(model(), "guide"))
    old = EG.BASIS_CONFIDENCE["observed"]
    EG.BASIS_CONFIDENCE["observed"] = 0.61
    try:
        after = json.dumps(section(model(), "guide"))
    finally:
        EG.BASIS_CONFIDENCE["observed"] = old
    assert "0.61" in after and "0.61" not in before


def test_observed_reported_and_alleged_are_kept_apart():
    o = {o["obs_id"]: o for o in inputs()["observations"]}
    assert RB.source_phrase(o["O5"]) == "the FIR alleges"
    assert RB.source_phrase(o["O7"]).endswith("was told by Meena")
    assert RB.source_phrase(o["O1"]).startswith("camera CAM_1")


def test_no_internal_formats_reach_the_reader():
    m = model()
    text = json.dumps([section(m, s) for s in ("people", "timeline", "decisions")])
    assert not re.search(r"person:P[0-9a-f]{5}", text) and '\\"events\\": [' not in text
    assert "based on none" not in text


# ── the prose ────────────────────────────────────────────────────────────────

def test_checked_prose_is_used():
    m = model(Prose(["{0} was seen or recorded."]))
    assert section(m, "summary")["written_by"] == "llm"


def test_prose_that_accuses_or_invents_is_replaced_by_the_codes_own():
    llm = Prose(["The thief stole the bag in {0}."])
    m = model(llm)
    assert section(m, "summary")["written_by"] == "code" and llm.asked == 4          # twice for each piece
    m = model(Prose(["Zebras galloped wildly across Antarctica during {0}."]))
    assert section(m, "narrative")["written_by"] == "code"
    assert not RB.check_model(m)


def test_without_a_model_the_code_writes_both():
    m = model(None)
    assert section(m, "summary")["written_by"] == section(m, "narrative")["written_by"] == "code"
    assert all(b["cites"] for b in section(m, "narrative")["blocks"] if b["type"] == "p")


# ── the reasoning, in layers ─────────────────────────────────────────────────

def test_a_long_trail_shows_what_tested_or_changed_something_and_counts_the_rest():
    steps = [{"n": n, "step": "s", "item": "i", "outcome": "accepted" if n % 5 else "sent_back", "why": "w"} for n in range(1, 61)]
    m = model(trails=[{"agent": "er", "run_label": "er_v1", "steps": steps, "calls": [{"n": 1, "model": "m", "system": "S",
                                                                                         "user": "U", "answer": {}, "from_cache": False}]}])
    t = next(b for b in section(m, "trail")["blocks"] if b["type"] == "trail")
    assert len(t["steps"]) == 12 and t["hidden"] == 48 and t["calls"][0]["asked"] == "U"
    short = model(trails=[{"agent": "showrunner", "run_label": "C1", "steps": steps[:5], "calls": []}])
    assert len(next(b for b in section(short, "trail")["blocks"] if b["type"] == "trail")["steps"]) == 5


def test_every_round_is_shown_with_what_its_rerun_changed():
    m = model()
    blocks = section(m, "decisions")["blocks"]
    assert sum(1 for b in blocks if b["type"] == "h") == 2
    assert any(b["type"] == "table" and b["title"] == "Every finding across the rounds" for b in blocks)


def test_every_agent_records_its_reasoning():
    L.take_trail("critique")
    TC._run(TC.Script({"cause": ("wrong", "strong")}))
    t = L.take_trail("critique")
    assert t["calls"] and {s["outcome"] for s in t["steps"]} >= {"accepted", "decided_by_code"}
    L.note("x", "s", "i", "not an outcome")
    assert L.take_trail("x")["steps"][0]["outcome"] == "noted"


# ── the files ────────────────────────────────────────────────────────────────

def test_html_pdf_model_and_log_are_written():
    m = model()
    out = Path(tempfile.mkdtemp())
    paths = RR.write_all(m, out, "C1", inputs()["trails"])
    page = paths["html"].read_text(encoding="utf-8")
    assert "http://" not in page and "https://" not in page                        # nothing loaded from the internet
    assert 'id="o-O1"' in page and 'href="#o-O1"' in page and 'id="q"' in page
    assert all(t in page for t in TITLES)
    assert paths["pdf"] is None or paths["pdf"].stat().st_size > 1000
    assert paths["log"].read_text(encoding="utf-8").strip()
    assert json.loads(paths["model"].read_text(encoding="utf-8"))["case_id"] == "C1"


# ── the memory store ─────────────────────────────────────────────────────────

def test_roles_per_round_trails_and_reports_are_filed():
    from memory_store import ForenSynthMemory
    mem = ForenSynthMemory(str(Path(tempfile.mkdtemp()) / "m.db"))
    roles = copy.deepcopy(inputs()["roles"])
    mem.save_roles({**roles, "case_id": "C1"}, 1, 1, "V1")
    mem.save_roles({**roles, "case_id": "C1", "people": []}, 2, 1, "V1")
    assert [r["round"] for r in mem.load_roles("C1")] == [1, 2] and mem.load_roles("C1")[1]["people"] == []
    mem.save_trail("C1", {"agent": "er", "steps": [{"n": 1}], "calls": []}, "er_v1")
    mem.save_trail("C1", {"agent": "fir", "steps": [{"n": 1}], "calls": []}, "fir")
    mem.save_case_brief("C1", {"kind": "case_schema"}, {"claims": []})
    mem.save_extractor_run("C1", "text", "a.json", {"observations": [{}, {}]})
    mem.reset_case_results("C1")
    assert [t["agent"] for t in mem.load_trails("C1")] == ["fir"]          # the intake's survive a new analysis run
    assert mem.load_roles("C1") == [] and mem.load_case_brief("C1") and mem.load_extractor_runs("C1")[0]["obs_count"] == 2
    mem.save_report("C1", {"x": 1}, "a.html", "a.pdf", "a.jsonl")


def test_an_accusing_word_is_refused_even_when_the_rest_is_grounded():
    m = model(Prose(["{0}: the suspect was seen or recorded."]))      # "suspect" alone: grounded enough, but it accuses
    assert section(m, "summary")["written_by"] == "code"


def test_a_sentence_must_cite_an_event():
    class NoCite(Prose):
        def ask(self, system, user, max_tokens=0, schema=None):
            out = super().ask(system, user, max_tokens, schema)
            for s in out["sentences"]:
                s["events"] = []
            return out
    assert section(model(NoCite(["{0} was seen or recorded."])), "summary")["written_by"] == "code"


def test_a_citation_that_does_not_resolve_is_reported():
    m = model()
    section(m, "timeline")["blocks"].append(RB.p("x", ["O999"]))
    assert RB.check_model(m) == ["timeline: citation O999 does not resolve"]



def test_the_codes_own_narrative_may_quote_an_accusation_attributed():
    m = model(None)
    section(m, "narrative")["blocks"].append(RB.p("The FIR alleges: I suspect the files were sold.", ["O5"]))
    assert RB.check_model(m) == []                       # quoted evidence, attributed, written by code
    m = model(Prose(["{0} was seen or recorded."]))
    section(m, "summary")["blocks"].append(RB.p("He is the suspect.", ["O1"]))
    assert RB.check_model(m) == ["summary: 'suspect' in a written sentence"]


def test_a_source_without_a_device_is_named_by_its_document_never_none():
    assert RB.source_phrase({"modality": "text", "doc_type": "log", "source_doc": "badge_log"}) == "the log badge_log records"
    assert "None" not in RB.source_phrase({"modality": "video"}) and "None" not in RB.source_phrase({"modality": "audio"})
