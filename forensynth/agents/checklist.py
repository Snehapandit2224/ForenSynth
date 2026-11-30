"""Pass B checklist (§6.3): for video and audio only, answer each watch-list item present /
absent / can't tell, citing frames or a quote.

- present, and a pass-A card already shows it: that card becomes "A+B" (seen unprompted)
- present, and no pass-A card shows it: a new pass-B card, flagged prompted_only (§5.1)
- absent or can't tell: an absence card; absence counts only where coverage was OK (I6)
- an absent answer to a first-report detail is a finding about the first report
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from forensynth import media
from forensynth.agents.base import AgentContext, AgentOutput, card_id
from forensynth.llm import LLMOutputInvalid, LLMUnavailable, wrap
from forensynth.models import Absent, Card, ExtractorInfo, Finding, Grounding
from forensynth.prompts import prompt
from forensynth.textutil import tokens, verify_quote


class _Answer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    item: str
    answer: str
    frames_s: List[float] = Field(default_factory=list)
    quote: Optional[str] = None


class _Answers(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answers: List[_Answer] = Field(default_factory=list)


def _mentions_item(card: Card, item: str) -> bool:
    words = {w for w in tokens(item) if len(w) > 2}
    have = set(tokens(card.description + " " + " ".join(card.identity_cues.values())))
    return bool(words) and len(words & have) >= max(1, (len(words) + 1) // 2)


def run_checklist(ctx: AgentContext, cards: List[Card], transcripts,
                  only: Optional[Dict[str, List[str]]] = None) -> AgentOutput:
    """`only` (source id -> items) asks just those sources just those items: a re-look about one
    source never re-asks the others. New card numbers continue after the source's existing ones."""
    out = AgentOutput()
    brief = ctx.brief
    if brief is None or not ctx.cfg.on("pass_b"):
        return out
    pv, system = prompt("checklist")
    th = ctx.cfg.thresholds
    for sid, src in sorted(ctx.sources.items()):
        if src.kind not in ("video", "audio") or (only is not None and sid not in only):
            continue
        items = list(only[sid]) if only is not None else brief.watch_lists.get(src.kind, [])
        if not items:
            continue
        coverage_ok = src.coverage.recording and not src.coverage.recording_gaps and not src.coverage.not_examined
        images, text = [], ""
        try:
            if src.kind == "video":
                frames = media.sample_frames(ctx.bundle.root / src.path, th.video_sample_fps, th.video_max_frames,
                                             mode=ctx.cfg.frame_selection)
                images = [jpg for _, jpg in frames]
                user = "Watch-list:\n" + "\n".join(f"- {i}" for i in items) + f"\nFrames at {[t for t, _ in frames]}"
            else:
                segs = transcripts.get(sid)
                if not segs:
                    continue
                text = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['speaker']}: {s['text']}" for s in segs)
                user = "Watch-list:\n" + "\n".join(f"- {i}" for i in items) + "\n" + wrap(sid, text)
            client = ctx.active_video_llm() if src.kind == "video" else ctx.llm
            res = client.call("checklist", pv, system, user, kind="vision" if images else "text", images=images,
                               script_key=src.sha256, schema=_Answers)
        except (LLMUnavailable, LLMOutputInvalid) as e:
            out.notes.append(f"{sid}: checklist not run ({e})")
            continue
        pass_a = [c for c in cards if c.source_id == sid]
        n = sum(1 for c in cards if c.source_id == sid and c.pass_ == "B")
        for ans in _Answers.model_validate(res.data).answers:
            if ans.item not in items:
                continue
            a = ans.answer if ans.answer in ("present", "absent", "cant_tell") else "cant_tell"
            if src.kind == "audio" and ans.quote and not verify_quote(ans.quote, text):
                a = "cant_tell"
            if a == "present":
                hits = [c for c in pass_a if _mentions_item(c, ans.item)]
                if hits:
                    for c in hits:
                        c.pass_ = "A+B"
                    continue
            n += 1
            ground = Grounding(quote=ans.quote, frames_s=ans.frames_s) if (ans.quote or ans.frames_s) \
                else Grounding(quote=f"checklist: {ans.item}")
            flags = ["prompted_only"] if a == "present" else []
            out.cards.append(Card(
                card_id=card_id(sid, n, "B"), source_id=sid, pass_="B", mention=f"unknown#{sid}.B{n:03d}",
                description=f"watch-list item '{ans.item}': {a}", basis="observed" if src.kind == "video" else "reported",
                absent=Absent(item=ans.item, answer=a, coverage_ok=coverage_ok), grounding=ground, flags=flags,
                extractor=ExtractorInfo(agent="checklist", model_id=res.model_id, prompt_version=res.prompt_version,
                                        call_hash=res.call_hash)))
            if a == "absent" and coverage_ok and brief.first_report_ids:
                out.findings.append(Finding(
                    finding_id=f"fr-absent:{sid}:{n}", kind="first_report_detail_not_seen", severity="minor",
                    evidence_ids=[sid] + brief.first_report_ids,
                    detail=f"the first report's detail '{ans.item}' is absent from {sid}", raised_by="checklist"))
    return out
