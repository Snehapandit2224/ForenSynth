"""Turning the times a describing model reports into time ranges (T1 rules, §6.5.1)."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from forensynth import times
from forensynth.agents.base import HUMAN_CLOCK, LLMCard, point_range
from forensynth.config import Thresholds
from forensynth.models import TimeRange


def resolve_event_time(raw: LLMCard, *, report_time: Optional[TimeRange], machine_recorder: Optional[str],
                       th: Thresholds, tz: str, window) -> Optional[TimeRange]:
    """- machine logs: the device's own clock, near-exact
    - people's stated times: the human clock, explicit +-eps or a vague range
    - "just now" and similar: [report - horizon, report] on the report's clock
    - a time of day with no date: dated from the case window (midnight rule)"""
    basis = (raw.time_basis or "unknown").lower()
    if basis == "before_report" and report_time is not None:
        return TimeRange(lo=report_time.lo - timedelta(seconds=th.just_now_horizon_s), hi=report_time.hi,
                         basis="before_report", recorder_id=report_time.recorder_id, text=raw.time_text)
    lo = times.parse_datetime(raw.time_lo_iso or "", tz) if raw.time_lo_iso else None
    hi = times.parse_datetime(raw.time_hi_iso or "", tz) if raw.time_hi_iso else None
    if lo and hi and hi >= lo:
        return TimeRange(lo=lo, hi=hi, basis="vague", recorder_id=HUMAN_CLOCK, text=raw.time_text)
    dt = times.parse_datetime(raw.time_iso or "", tz) if raw.time_iso else None
    if dt is None and raw.time_text:
        hms = times.parse_clock(raw.time_text)
        if hms:
            cands = times.date_candidates(hms, window, times.tzinfo_for(tz))
            if len(cands) == 1:
                dt = cands[0]
            elif len(cands) > 1:
                return TimeRange(lo=min(cands), hi=max(cands), basis="vague", recorder_id=HUMAN_CLOCK,
                                 text=raw.time_text)
    if dt is None:
        return None
    dt = times.fix_meridiem(dt, raw.time_text)
    if machine_recorder:
        return point_range(dt, th.eps_overlay_s, "explicit", machine_recorder, raw.time_text)
    eps = th.eps_explicit_s if basis in ("explicit", "unknown", "relative") else th.eps_explicit_s * 4
    return point_range(dt, eps, "explicit" if basis != "relative" else "relative", HUMAN_CLOCK, raw.time_text)


def aware(dt: Optional[datetime], tz: str) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=times.tzinfo_for(tz))
