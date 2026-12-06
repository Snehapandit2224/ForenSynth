"""
ForenSynth - extraction rules shared by the field agents that read words (FIR, text, audio), and the code checks
that hold an observation to its own quote.

The rules are prompt text: one wording, so that the agents record discoveries, denials, hearsay and hedged words the
same way. The checks are code: they compare an observation's "content" with its "evidence" quote and catch the
three ways a paraphrase most often changes what the words say - a lost or added negation, hearsay turned into a
sighting, and a hedge ("may", "I think") turned into a fact. Domain-free: no case words in either.
"""
from __future__ import annotations

import re

# ── shared prompt rules ──────────────────────────────────────────────────────

DISCOVERY = (
    "Somebody finding that something is missing, changed, open or broken is a FIND by whoever found it, tagged "
    "result, with what they found in the content (\"The guard found the side door open.\"). Never invent the act "
    "that caused it, or who did it: that is for the evidence as a whole to show.")

NEGATION = (
    "Keep every \"not\", \"never\", \"no one\" and \"nothing\": a sentence saying something did NOT happen is "
    "recorded as not happening (tag denial when somebody denies their own act). \"No one saw\" is a claim about "
    "witnesses, not a denial.")

HEARSAY = (
    "Somebody telling what another person told them (\"she said he left\", \"I heard that\") is was_told, with the "
    "teller in told_by; never saw.")

MODALITY = (
    "Hedged words stay hedged: \"may have\", \"probably\", \"I think\", \"seemed\" go into the content as they are "
    "(\"The witness thinks the man left.\"), with how_known inferred when it is the speaker's own conclusion.")

VEHICLE = (
    "A vehicle that moves: its driver if the words name one; otherwise the vehicle itself (kind device). Others in "
    "it are in \"with\" only if the words say they were in it.")

QUOTED = (
    "Text quoted or forwarded from an earlier message (a reply's quoted part, \"---- Forwarded ----\") is still "
    "recorded, with \"quoted\": true: it is a copy of what someone else wrote, not a new account.")

EVENT_LABEL = (
    "\"event_type\" is a label to help sort; the content and the quote are what count. If no label fits well, OTHER.")


def rules_text(*names: str) -> str:
    """The named rules as a prompt section, one per line."""
    table = {"discovery": DISCOVERY, "negation": NEGATION, "hearsay": HEARSAY, "modality": MODALITY,
             "vehicle": VEHICLE, "quoted": QUOTED, "event_label": EVENT_LABEL}
    return "\n".join(f"- {table[n]}" for n in names)


# ── code checks ──────────────────────────────────────────────────────────────

_NEG = re.compile(r"(?i)\bno\b(?!\.|\s*\d|\s*:)|\b(?:not(?! only)|never|none|nobody|nothing|neither|nor|without|cannot|can't|won't|didn't|doesn't|"
                  r"don't|isn't|wasn't|weren't|aren't|hasn't|haven't|hadn't|couldn't|wouldn't|shouldn't|no one|"
                  r"failed to|refused|denied|denies|deny)\b|n't\b")
# second-hand: somebody else told the speaker. Not "I told him" (the speaker's own act) and not "he said stop" (the
# saying itself was heard first-hand)
_HEARSAY = re.compile(r"(?i)\b(?:told (?:me|us)(?: that)?\b(?! to\b)|i was told|we were told|was informed|were informed|"
                      r"heard (?:that|from)|according to|reportedly|apparently|rumou?r(?:ed|s)?|"
                      r"(?:he|she|they|someone|somebody|people) (?:said|says) (?:that|he|she|they)\b)")
# a hedge; "may" only lower-case and not in a date ("5 May"), "suspect" only as a verb after a subject
_HEDGE = re.compile(r"(?i)(?-i:\bmay\b)(?!\s*\d)|\b(?:might|could have|possibly|probably|perhaps|maybe|i think|i believe|"
                    r"i guess|i suppose|seemed|seems|looked like|appeared to|not sure|likely|i suspect|we suspect)\b")
_TELLING = re.compile(r"(?i)\b(?:told|tells|said|says|informed|reported|heard)\b")
_UNABLE = re.compile(r"(?i)\b(?:unable|unaware|absent|missing|lacked|stayed out|kept out|refused|failed|denied|denies)\b")


def _has(pattern: re.Pattern, text: str) -> bool:
    return bool(pattern.search(text or ""))


def semantic_problems(content: str, evidence: str, how_known: str = "", tags=(), time_relation: str = "") -> dict:
    """What the content says differently from its quote. Keys, each present only if it applies:
      negation  "lost" (the quote denies, the content does not) | "added" (the content denies, the quote does not)
      hearsay   the quote is second-hand but how_known is "saw"
      hedged    the quote hedges but the content states it as fact (and it is not marked inferred or planned)
    """
    out: dict = {}
    q_neg = _has(_NEG, evidence)
    c_neg = _has(_NEG, content) or _has(_UNABLE, content)      # "was unable to" says "could not" in other words
    if q_neg and not c_neg:          # a denial too must say "not": its content is read without its tags
        out["negation"] = "lost"
    elif c_neg and not q_neg and not _has(_UNABLE, content):
        out["negation"] = "added"
    # the content is about the telling itself ("Sam told the informant that ..."): reporting it is first-hand
    if how_known == "saw" and _has(_HEARSAY, evidence) and not _has(_TELLING, content):
        out["hearsay"] = True
    if _has(_HEDGE, evidence) and not _has(_HEDGE, content) and how_known != "inferred" and time_relation != "planned":
        out["hedged"] = True
    return out


def apply_semantic_checks(obs: dict, note=None, agent: str = "", where: str = "") -> dict:
    """Hold an observation to its quote, changing it in place. Code cannot tell a wrong paraphrase from a right one
    with other words ("not the phone" left out, "did not go in" as "stayed outside"), so nothing is dropped:
      negation  marked "semantic_flags": ["negation_lost" | "negation_added"], confidence capped at 0.3 - the
                content may say the opposite of its words; downstream agents and the Critique see the flag
      hearsay   recorded as seen -> how_known was_told
      hedged    a hedge stated as fact -> "hedged": true, confidence capped at 0.6
    """
    content, evidence = str(obs.get("content") or ""), str(obs.get("evidence") or "")
    found = semantic_problems(content, evidence, str(obs.get("how_known") or ""), obs.get("tags") or (),
                              str(obs.get("time_relation") or ""))
    if not found:
        return obs
    label = f"{where}{content[:90]}"

    def cap(limit):
        try:
            obs["confidence"] = min(float(obs.get("confidence") if obs.get("confidence") is not None else limit), limit)
        except (TypeError, ValueError):
            obs["confidence"] = limit
    if "negation" in found:
        flag = f"negation_{found['negation']}"
        obs["semantic_flags"] = sorted(set(obs.get("semantic_flags") or []) | {flag})
        cap(0.3)
        if note:
            note(agent, "observations", label, "kept",
                 f"the content {'leaves out' if found['negation'] == 'lost' else 'adds'} a negation its quote "
                 f"{'has' if found['negation'] == 'lost' else 'does not have'} (\"{evidence[:80]}\"): it may say the "
                 "opposite of its words", f"flagged {flag}, confidence at most 0.3")
    if found.get("hearsay"):
        obs["how_known"] = "was_told"
        if note:
            note(agent, "observations", label, "changed", "the quote is second-hand, so not seen", "how_known was_told")
    if found.get("hedged"):
        obs["hedged"] = True
        cap(0.6)
        if note:
            note(agent, "observations", label, "kept", "the quote hedges but the content states it as fact",
                 "marked hedged")
    return obs
