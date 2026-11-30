"""The one evidence scale (proposal §5, I14). Every component reports these levels; numbers are
used internally only for ranking and metrics."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

from forensynth.models import Card, Source

EVENT_LEVELS = ("E1", "E2", "E3", "E4", "E5")
IDENTITY_LEVELS = ("ID0", "ID1", "ID2", "ID3")

EVENT_WORDS = {
    "E5": "observed by two or more independent sources",
    "E4": "observed by one source",
    "E3": "reported, and backed by an independent source",
    "E2": "reported by a single source, or inferred",
    "E1": "claimed only in the first report",
}
IDENTITY_WORDS = {
    "ID3": "same person (two independent strong cues)",
    "ID2": "same person (one strong cue)",
    "ID1": "possibly the same person",
    "ID0": "no identity evidence",
}
MERGE_MIN_IDENTITY = "ID2"


def rank(level: str) -> int:
    if level in EVENT_LEVELS:
        return EVENT_LEVELS.index(level)
    return IDENTITY_LEVELS.index(level)


def lower(level: str, steps: int = 1) -> str:
    seq = EVENT_LEVELS if level in EVENT_LEVELS else IDENTITY_LEVELS
    return seq[max(0, seq.index(level) - steps)]


def weakest(levels: Iterable[str]) -> str:
    levels = list(levels)
    return min(levels, key=rank) if levels else "ID0"


def independent_informants(cards: Sequence[Card], sources: Dict[str, Source]) -> List[str]:
    """Distinct informants among the cards' sources. A source that depends on another source in
    the same set adds nothing (§5.1): the FIR's copy of the CCTV description, a re-export."""
    src_ids = sorted({c.source_id for c in cards})
    in_set = set(src_ids)
    informants = set()
    for sid in src_ids:
        src = sources[sid]
        if any(d in in_set for d in src.depends_on):
            continue
        informants.add(src.informant_id)
    return sorted(informants)


def event_level(cards: Sequence[Card], sources: Dict[str, Source],
                fit_only: bool = False) -> Tuple[str, List[str], bool]:
    """(level, independent informants, prompted_only) for one event's cards (§5.1 rules):

    - the event's level is the highest level its cards satisfy;
    - independence counts informant_ids, collapsing depends_on;
    - machine logs observe machine events (their cards arrive with basis "observed");
    - prompted-only cards (pass B only) drop one level and never count towards E5;
    - a fit-only same-moment grouping lowers the result by one (§6.5.2).
    """
    asserted = [c for c in cards if c.speech_act not in ("question", "hypothetical", "denied")
                and not (c.absent and c.absent.answer != "present")]
    if not asserted:
        return "E1", [], False
    unprompted = [c for c in asserted if c.pass_ != "B"]
    prompted_only = not unprompted
    observed = [c for c in unprompted if c.basis == "observed"]
    observed_prompted = [c for c in asserted if c.basis == "observed" and c.pass_ == "B"]
    all_inf = independent_informants(asserted, sources)
    obs_inf = independent_informants(observed, sources)

    if len(obs_inf) >= 2:
        level = "E5"
    elif observed:
        level = "E4"
    elif observed_prompted:
        level = "E3"          # E4, dropped one level for being prompted only
    elif any(c.basis == "reported" for c in asserted):
        level = "E3" if len(all_inf) >= 2 else "E2"
    elif any(c.basis == "inferred" for c in asserted):
        level = "E2"
    else:
        level = "E1"          # claimed only (first report)
    if fit_only:
        level = lower(level)
    return level, all_inf, prompted_only


def statement(event_text: str, event_lvl: str, who: str, identity_lvl: str) -> str:
    """§5.4: show both scales; never state an identity above its link level."""
    if identity_lvl in ("ID2", "ID3"):
        subject = who
    elif identity_lvl == "ID1":
        subject = f"a person (possibly {who}, {identity_lvl})"
    else:
        subject = "an unidentified person"
    return f"{subject} {event_text} ({event_lvl}: {EVENT_WORDS[event_lvl]})"
