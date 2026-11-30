"""Versioned prompt templates. A version is part of the LLM cache key: change the text, bump the
version. No domain words here: domain knowledge arrives through the case schema (§6.2)."""

CARD_FIELDS = """Return JSON: {"cards": [ ... ]}. One card per distinct thing that happened or was said.
Each card has:
- "mention": the main person as named in THIS evidence ("the man in the grey hoodie", a name, a
  speaker label, an email address); use "unknown" if no person is identifiable
- "participants": [{"mention": ..., "part": actor|target|speaker|author|described|present}]
  ("present" = in view or mentioned, not doing this act; it says nothing about their role)
- "speech_act": asserted | denied | question | hypothetical | quoted | claim_about_witnesses
  ("nobody saw" / "no one was around" is claim_about_witnesses, not a denial)
- "quoted_by": who is being quoted, if the sentence repeats someone else's words
- "description": one neutral past-tense sentence
- "quote": the exact words from the evidence this card rests on (copy them exactly)
- "time_text": the words that state a time, if any
- "time_iso": a full ISO time if the evidence states one precisely
- "time_lo_iso" / "time_hi_iso": a range for vague times ("around five past ten")
- "time_basis": explicit | relative | vague | before_report (e.g. "just now") | unknown
- "count": number of people, if the sentence states one
- "identity_cues": {"name": ..., "phone": ..., "email": ..., "clothing": ..., "build": ...,
  "carried": ..., "vehicle": ...} only for cues stated in the evidence
- "described_roles": {"<mention>": "<role words exactly as written, e.g. 'the accused',
  'a witness', 'the complainant'>"} ONLY when the evidence itself states someone's role; never
  infer a role from what someone did
Do not guess. Do not add facts that are not in the evidence."""

PROMPTS = {
    "case_brief": ("cb-1", """You prepare an investigation brief from a first report (or from a skim of all
evidence when there is no first report). Choose the case schema from the library that fits, or
"none_fits". Fill in what the report says, quoting the exact sentence for every item. Then write
watch-lists: short, checkable items a video or audio examiner should look for (clothing, objects,
names, numbers). Then list the report's factual claims as claims to TEST, not facts.
Return JSON: {"schema_id": ..., "added_event_types": [{"name","definition","keywords"}] (at most 3,
only if the schema lacks an event the report describes),
"filled": [{"field": ..., "value": ..., "quote": ...}],
"time_window": {"lo_iso": ..., "hi_iso": ..., "quote": ...} or null,
"watch_lists": {"video": [...], "audio": [...]},
"claims_to_test": [{"claim": ..., "quote": ...}],
"draft_schema": null or a full schema object if none fits}"""),
    "text.describe": ("tx-3", "You extract observation cards from one text document (an email, message, "
                              "statement, log or report).\n" + CARD_FIELDS),
    "audio.describe": ("au-3", "You extract observation cards from one recording's transcript. Lines are "
                               "'[start-end] SPEAKER: words'. Give each card its \"segment\": [start, end] in "
                               "seconds. A speaker who says their own name or number: put it in that "
                               "speaker's identity_cues and also return \"speakers\": {label: {\"name\": ..., "
                               "\"phone\": ...}}. An interviewer's questions are not events.\n" + CARD_FIELDS),
    "video.describe": ("vd-3", """You examine one CCTV clip. You get overview frames first; each is labelled with
its time in seconds from the start of the clip. You may use tools before answering. Reply with
EITHER one tool call: {"tool": <name>, "args": {...}, "thought": "why"}
OR the final answer (below). Tools:
- overlay {"corner": "top-left|top-right|bottom-left|bottom-right", "times": [s, ...]}: enlarged
  corner crops, to read the on-screen date/time exactly
- crop {"t": s, "box": [x, y, w, h] as 0-1 fractions}: a region at the original resolution
- frames {"times": [s, ...]}: full frames (up to 4)
- rewatch {"start": s, "end": s, "fps": up to 8}: a short segment at a higher frame rate
- enhance {"t": s, "box": optional}: the original next to a contrast-enhanced copy, for dark
  footage; describe only what the original supports
- check_clock {"readings": [{"t": s, "text": ...}]}: checks the clock ticks with the video
- validate {"draft": <final answer>}: checks a draft before you finish
Read the on-screen clock at two or more times far apart when there is one. Name each person in
THIS clip P1, P2, ... (never assume they are anyone from another clip); every mention and
participant must be one of your people. The final answer is JSON:
{"overlay_readings": [{"t": seconds, "text": the on-screen date/time exactly as shown}],
 "people": [{"label": "P1", "appearance": {"top": ..., "bottom": ..., "headwear": ..., "face": ...,
             "carried": ..., "build": ..., "other": ...}}],
 "cards": [{"mention": "P1", "participants": [{"mention": "P2", "part": "present"}],
            "description": one neutral past-tense sentence, "start_s": ..., "end_s": ...,
            "count": number of people involved}],
 "max_people_visible": n}
Describe only what is visible. Do not guess identities, roles or intentions."""),
    "label": ("lb-2", """Assign each card one event type from the list, using the definitions. Use "other" if
none fits and "out_of_scope" if the card is unrelated to the incident.
If "Stated roles to map" are given, say which listed role each phrase means, using the role
descriptions, or "none" if it means none of them or is unclear. Map only the words given; never
infer a role from what the person did. Return JSON:
{"labels": {"<card_id>": "<event type>", ...},
 "roles": {"<card_id>": {"<mention>": "<role name or none>"}, ...}}"""),
    "checklist": ("ck-1", """For each watch-list item, say whether this evidence shows or mentions it: "present",
"absent", or "cant_tell" (when the evidence could not show it). Cite frame times or a quote.
Return JSON: {"answers": [{"item": ..., "answer": ..., "frames_s": [...], "quote": ...}]}"""),
    "er.propose": ("er-2", """Two mentions from different evidence items may refer to the same person. Using
only identity evidence (names, phone numbers, email addresses, voices, distinctive appearance), say
"same", "different" or "unsure", and list the evidence you rely on. Timing, being present at the
same moment and roles are NOT identity evidence. Return JSON:
{"decision": ..., "evidence": [{"type": name|account|voice|appearance|self_identification, "detail": ...}]}"""),
    "er.split": ("es-1", """These mentions were grouped as one person. If the evidence shows two or more
different people, propose a split citing the evidence. Return JSON:
{"split": true|false, "groups": [[mention, ...], ...], "evidence": "..."}"""),
    "moment.propose": ("mo-2", """Do these two cards describe the same happening in the world (the same act
at the same moment), seen or told by different sources? Return JSON:
{"same": true|false, "reason": "..."}"""),
    "critique.meaning": ("cr-1", """Read the timeline and the claims. List contradictions of MEANING that
simple rules would miss (a statement that conflicts with what footage shows, an account that
conflicts with another). Cite card ids for each. Return JSON:
{"findings": [{"detail": ..., "evidence_ids": [...], "severity": "major"|"minor"}]}"""),
    "plan": ("pl-1", """You decide the next step of an evidence review. Choose exactly one action from the
allowed list, with its target and, for relook, a specific question. You never see a score. Return
JSON: {"action": ..., "target": [...], "question": ..., "reason": ...}"""),
}


def prompt(task: str):
    return PROMPTS[task]
