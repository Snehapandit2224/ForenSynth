"""The only timestamp parser in ForenSynth (audit: one parser for every component).

All datetimes inside the system are timezone-aware. A time without a zone gets the zone of its
recorder or of the case (default Asia/Kolkata). A time without a date gets candidate dates from
the case window (proposal §6.5.1).
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional, Tuple

DEFAULT_TZ = "Asia/Kolkata"

_FIXED_ZONES = {"Asia/Kolkata": timedelta(hours=5, minutes=30), "UTC": timedelta(0)}


def tzinfo_for(name: Optional[str]) -> timezone:
    """A fixed-offset tzinfo. Named zones are kept to fixed offsets (India has no DST)."""
    if not name:
        name = DEFAULT_TZ
    if name in _FIXED_ZONES:
        return timezone(_FIXED_ZONES[name], name)
    m = re.fullmatch(r"(?:UTC)?([+-])(\d{2}):?(\d{2})", name)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))
    raise ValueError(f"unknown timezone {name!r}: use an offset like +05:30 or Asia/Kolkata")


_ISO = re.compile(
    r"(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})[T ](?P<h>\d{1,2}):(?P<mi>\d{2})(?::(?P<s>\d{2})(?:\.\d+)?)?"
    r"\s*(?P<tz>Z|[+-]\d{2}:?\d{2})?$")
_DMY = re.compile(
    r"(?P<d>\d{1,2})[/.-](?P<mo>\d{1,2})[/.-](?P<y>\d{4})[ ,T]+(?P<h>\d{1,2})[:.](?P<mi>\d{2})"
    r"(?:[:.](?P<s>\d{2}))?\s*(?P<ampm>[AaPp][Mm])?$")
_TIME_ONLY = re.compile(r"(?P<h>\d{1,2})[:.](?P<mi>\d{2})(?:[:.](?P<s>\d{2}))?\s*(?P<ampm>[AaPp]\.?[Mm]\.?)?$")


def _zone(tz: Optional[str]) -> timezone:
    if tz is None:
        return None  # type: ignore[return-value]
    if tz == "Z":
        return timezone.utc
    return tzinfo_for(tz if ":" in tz else tz[:3] + ":" + tz[3:])


def parse_datetime(text: str, default_tz: Optional[str] = None) -> Optional[datetime]:
    """Parse ISO-8601 or day-first dates. Returns None if the text is not a full timestamp.

    Day-first (dd/mm/yyyy) is the Indian convention. Ambiguous dates are not guessed here:
    see `ambiguous_dates` (proposal §6.1).
    """
    if not text:
        return None
    s = str(text).strip()
    m = _ISO.match(s)
    if m:
        tz = _zone(m.group("tz")) or tzinfo_for(default_tz)
        return datetime(int(m.group("y")), int(m.group("mo")), int(m.group("d")), int(m.group("h")),
                        int(m.group("mi")), int(m.group("s") or 0), tzinfo=tz)
    m = _DMY.match(s)
    if m:
        h = _apply_meridiem(int(m.group("h")), m.group("ampm"))
        return datetime(int(m.group("y")), int(m.group("mo")), int(m.group("d")), h, int(m.group("mi")),
                        int(m.group("s") or 0), tzinfo=tzinfo_for(default_tz))
    return None


def ambiguous_dates(text: str) -> bool:
    """True when a dd/mm vs mm/dd reading is genuinely ambiguous (both parts <= 12 and differ)."""
    m = re.search(r"\b(\d{1,2})[/.-](\d{1,2})[/.-]\d{4}\b", text or "")
    if not m:
        return False
    a, b = int(m.group(1)), int(m.group(2))
    return a <= 12 and b <= 12 and a != b


def _apply_meridiem(hour: int, ampm: Optional[str]) -> int:
    if not ampm:
        return hour
    pm = ampm.lower().startswith("p")
    if pm and hour < 12:
        return hour + 12
    if not pm and hour == 12:
        return 0
    return hour


def fix_meridiem(dt: datetime, time_text: Optional[str]) -> datetime:
    """Correct a 12-hour slip: the text says 'pm' but the parsed hour is in the morning, or the
    reverse. Ported from v1 (audit §1, AM/PM lesson)."""
    if not time_text:
        return dt
    t = time_text.lower().replace(".", "")
    if re.search(r"\bpm\b|in the evening|at night|afternoon", t) and dt.hour < 12:
        return dt + timedelta(hours=12)
    if re.search(r"\bam\b|in the morning", t) and dt.hour >= 12:
        return dt - timedelta(hours=12)
    return dt


def parse_clock(text: str) -> Optional[Tuple[int, int, int]]:
    """'10:05:20', '10.05', '9:40 pm' -> (h, m, s) or None."""
    m = _TIME_ONLY.search(str(text or "").strip())
    if not m:
        return None
    return _apply_meridiem(int(m.group("h")), m.group("ampm")), int(m.group("mi")), int(m.group("s") or 0)


def date_candidates(hms: Tuple[int, int, int], window: Optional[Tuple[datetime, datetime]],
                    tz: timezone) -> List[datetime]:
    """A time with no date -> every date in the case window it could fall on (midnight rule)."""
    if window is None:
        return []
    lo, hi = window
    out = []
    day: date = lo.astimezone(tz).date()
    while day <= hi.astimezone(tz).date():
        cand = datetime(day.year, day.month, day.day, *hms, tzinfo=tz)
        if lo - timedelta(hours=1) <= cand <= hi + timedelta(hours=1):
            out.append(cand)
        day += timedelta(days=1)
    return out


def iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None
