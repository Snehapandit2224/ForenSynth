"""
ForenSynth - the identity graph: the code half of Entity Resolution.

The LLM (er_agent.py) decides one small question at a time - "is this person
one of these?". Everything else is here, and none of it is an LLM's call:

  1. mentions   one label in one file is one mention (unknown_person_A@E1,
                E2_SPEAKER_00, Ravi@E4), with a profile built from all of
                its observations
  2. hard facts who CANNOT be the same person, and which pairs are therefore
                never asked about (blocking). Missing information never
                blocks anything.
  7. the graph  the LLM's answers are edges; people are the groups they
                join, strongest edge first. A "same" edge that would put two
                people who cannot be the same into one group is not joined:
                it is a contradiction, for review.
 10. output     the groups as canonical_entities, in the shape the Timeline,
                Critique and report already read.

No roles are given here. The graph is saved with the result, so a rerun can
start from it.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime

# ── edges ────────────────────────────────────────────────────────────────────
RELATIONS = ("same", "different", "unresolved", "used_by", "not_used_by")
STRENGTHS = ("strong", "moderate", "weak")
STRENGTH_WEIGHT = {"strong": 0.9, "moderate": 0.7, "weak": 0.4}
# A "same" edge joins two groups at this weight or above: moderate or
# stronger, with the majority of its votes. A weak edge never joins, however
# many times it is said: it stays "possibly the same", for the Timeline and
# the Critique to see.
MERGE_WEIGHT = 0.6
# An edge at or under this weight that is the only thing holding a group
# together makes the group fragile: it is reviewed.
FRAGILE_WEIGHT = 0.75

# ── hard facts ───────────────────────────────────────────────────────────────
SAME_MOMENT_SEC = 2           # one camera, two labels, this close: two people on screen
VOICE_STRONG = (0.75, 8.0)    # voice-print similarity, and seconds of speech behind both prints
VOICE_WEAK = (0.60, 3.0)

PERSON = "person"
_UNNAMED = re.compile(r"(?i)^(?:unknown|unidentified|unnamed)|^speaker_|_speaker_|^person_\d+$|^email_[0-9a-f]{6}$")


@dataclass
class Mention:
    mention_id: str
    label: str                      # the entity label the extractor gave
    file: str                       # evidence_id, document, recording or camera it is from
    modality: str
    entity_type: str = PERSON
    obs_ids: list = field(default_factory=list)
    name: str | None = None         # a real name, if the label is one
    stated_names: list = field(default_factory=list)
    introduced_as: list = field(default_factory=list)   # [name, by whom]: another speaker named them
    contacts: list = field(default_factory=list)
    devices: list = field(default_factory=list)
    places: list = field(default_factory=list)
    capture: list = field(default_factory=list)
    times: list = field(default_factory=list)       # [[start_iso, end_iso, basis]]
    looks: list = field(default_factory=list)       # appearance lines, only from identifiable sightings
    attributes: dict = field(default_factory=dict)
    acts: list = field(default_factory=list)        # [[obs_id, event_type, content]]
    ref_ids: list = field(default_factory=list)     # observations it is IN without acting: done to, sent to, told it ...
    seen: list = field(default_factory=list)        # [[obs_id, how, content]] for those
    co: list = field(default_factory=list)          # labels acting together with it, same file
    voice: list | None = None
    voice_sec: float | None = None
    identifiable: bool = True
    undiarized: bool = False
    fir_only: bool = False          # everything known of it comes from the FIR
    alleged_roles: list = field(default_factory=list)   # never shown while matching


def _key(o: dict) -> str:
    """The file an observation is from. Labels are only meaningful inside it."""
    for k in ("evidence_id", "source_doc", "audio_file"):
        if o.get(k):
            return str(o[k]).split("#")[0]
    return f"{o.get('modality', '?')}:{o.get('source', '?')}"


def _epoch(text) -> float | None:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "")).timestamp() if text else None
    except ValueError:
        return None


def _contact(c) -> str:
    c = str(c or "").strip().lower()
    if "@" in c:
        return c
    digits = re.sub(r"\D", "", c)
    return digits[-10:] if len(digits) >= 10 else ""


def _name(label: str) -> str | None:
    bare = label.split("@")[0]
    return None if _UNNAMED.search(bare) or not re.search(r"[A-Za-z]", bare) else bare


# How a label can be in an observation without being its actor. The first two
# are at the event (their time and place count); the last two told of it.
PASSIVE = (("co_entities", "did it together with the actor", True),
           ("mentioned_entities", "it was done to them, sent to them, or they were there", True),
           ("told_by", "told somebody about it", False),
           ("reported_by", "reported it", False))


def _labels(value) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return [str(v).strip() for v in values if v and str(v).strip()]


def build_mentions(observations: list[dict]) -> list[Mention]:
    """One mention per (file, label): everyone who acts in a file, and everyone
    who is in it without acting - the one something was done to, an email's
    recipient, who passed a story on, who wrote a statement. Leaving those out
    would lose victims and the receiving end of a leak. Ids are stable for the
    same evidence."""
    groups: dict[tuple, list[dict]] = {}
    refs: dict[tuple, list[tuple]] = {}
    for o in observations:
        if o.get("entity"):
            groups.setdefault((_key(o), str(o["entity"])), []).append(o)
    for o in observations:
        for fld, how, at_event in PASSIVE:
            for label in _labels(o.get(fld)):
                if label != o.get("entity"):
                    refs.setdefault((_key(o), label), []).append((o, how, at_event))
    out = []
    for n, (file, label) in enumerate(sorted(set(groups) | set(refs)), 1):
        obs, passive = groups.get((file, label), []), refs.get((file, label), [])
        first = obs[0] if obs else passive[0][0]
        kinds = Counter(str(o.get("entity_type") or PERSON) for o in obs) or Counter([PERSON])
        m = Mention(mention_id=f"M{n}", label=label, file=file, modality=str(first.get("modality") or "?"),
                    entity_type=kinds.most_common(1)[0][0], obs_ids=[str(o["obs_id"]) for o in obs], name=_name(label))
        seen_on_camera = []
        for o, how, at_event in passive:
            oid = str(o["obs_id"])
            # a number the text gives as this person's own, though they did not act in it
            m.contacts += [c for c in (_contact(x) for x in (o.get("entity_contacts") or {}).get(label) or []) if c]
            if oid not in m.ref_ids:
                m.ref_ids.append(oid)
                m.seen.append([oid, how, str(o.get("content") or "")[:160]])
            if at_event:
                if o.get("timestamp") or o.get("claim_window"):
                    lo, hi = (o.get("claim_window") or [o["timestamp"], o.get("event_end") or o["timestamp"]])[:2]
                    m.times.append([lo, hi, o.get("time_basis") or "unknown"])
                m.places += [o["event_location"]] if o.get("event_location") else []
                m.devices += [o[k] for k in ("device_id", "camera_label") if o.get(k)]
                m.capture += [o["capture_location"]] if o.get("capture_location") else []
            look = (o.get("others_seen") or {}).get(label)
            if look:
                seen_on_camera.append(look)
                if look.get("identifiable", True) is not False:
                    for k, v in (look.get("attributes") or {}).items():
                        if v not in ("can't tell", "", None):
                            m.attributes.setdefault(k, v)
                    if look.get("appearance"):
                        m.looks.append(str(look["appearance"]))
        for o in obs:
            m.stated_names += [o["self_identified_as"]] if o.get("self_identified_as") else []
            m.introduced_as += [[o["introduced_as"], o.get("introduced_by") or ""]] if o.get("introduced_as") else []
            m.contacts += [c for c in (_contact(x) for x in [*(o.get("contact_ids") or []),
                                                              *((o.get("entity_contacts") or {}).get(label) or [])]) if c]
            m.devices += [o[k] for k in ("device_id", "camera_label") if o.get(k)]
            m.places += [o["event_location"]] if o.get("event_location") else []
            m.capture += [o["capture_location"]] if o.get("capture_location") else []
            if o.get("timestamp") or o.get("claim_window"):
                lo, hi = (o.get("claim_window") or [o["timestamp"], o.get("event_end") or o["timestamp"]])[:2]
                m.times.append([lo, hi, o.get("time_basis") or "unknown"])
            seen = o.get("identifiable", True) is not False
            if seen and o.get("appearance"):
                m.looks.append(str(o["appearance"]))
            if seen:
                for k, v in (o.get("attributes") or {}).items():
                    if v not in ("can't tell", "", None):
                        m.attributes.setdefault(k, v)
            m.acts.append([str(o["obs_id"]), o.get("event_type") or "", str(o.get("content") or "")[:160]])
            m.co += [c for c in o.get("co_entities") or [] if c != label]
            if o.get("identity_embedding") and m.voice is None:
                m.voice, m.voice_sec = list(o["identity_embedding"]), o.get("voice_print_speech_sec")
            m.alleged_roles += [r for r in o.get("alleged_roles") or [] if r not in m.alleged_roles]
        m.identifiable = (any(o.get("identifiable", True) is not False for o in obs) if obs else
                          any(s.get("identifiable", True) is not False for s in seen_on_camera) if seen_on_camera else
                          m.modality != "video")
        m.undiarized = bool(obs) and all(o.get("extraction_status") == "undiarized" for o in obs)
        m.fir_only = all(o.get("fir_derived") for o in obs + [p[0] for p in passive])
        for k in ("stated_names", "contacts", "devices", "places", "capture", "looks", "co"):
            setattr(m, k, list(dict.fromkeys(getattr(m, k))))
        m.introduced_as = [list(x) for x in dict.fromkeys(tuple(x) for x in m.introduced_as)]
        out.append(m)
    return out


def evidence_hash(observations: list[dict]) -> str:
    """Changes when the evidence does: a rerun on new evidence starts afresh."""
    keys = sorted(f"{o.get('obs_id')}|{o.get('entity')}|{o.get('content')}|{o.get('timestamp')}" for o in observations)
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]


# ── what the LLM is shown of a mention or a group ────────────────────────────

def _short_time(t: str) -> str:
    return t.replace("T", " ")[:16] if t else "?"


def profile_text(members: list[Mention], limit_acts: int = 4) -> str:
    """One mention or a group of them, in a few lines. Citations are obs ids."""
    files = sorted({m.file for m in members})
    kinds = sorted({m.modality for m in members})
    lines = [f"{'+'.join(kinds)}, {len(files)} file(s): {', '.join(files)}; called {', '.join(sorted({m.label for m in members}))}"]
    names = sorted({n for m in members for n in [m.name, *m.stated_names] if n})
    if names:
        lines.append(f"name: {', '.join(names)}")
    introduced = sorted({f"{n} (by {by})" for m in members for n, by in m.introduced_as})
    if introduced:
        lines.append(f"introduced by another speaker as: {', '.join(introduced)}")
    when = [f"{_short_time(lo)}" + (f"-{_short_time(hi)[11:]}" if hi and hi != lo else "") + f" ({basis})"
            for m in members for lo, hi, basis in m.times[:3]]
    if when:
        lines.append(f"when: {'; '.join(when[:4])}")
    where = sorted({p for m in members for p in m.places}) or sorted({f"seen by camera at {p}" for m in members
                                                                     if m.modality == "video" for p in m.capture})
    if where:
        lines.append(f"where: {'; '.join(where[:4])}")
    looks = sorted({l for m in members for l in m.looks})
    if looks:
        lines.append(f"looks: {'; '.join(looks[:3])}")
    elif all(not m.identifiable for m in members if m.modality == "video") and any(m.modality == "video" for m in members):
        lines.append("looks: not identifiable on camera")
    contacts = sorted({c for m in members for c in m.contacts})
    if contacts:
        lines.append(f"contacts: {', '.join(contacts)}")
    if any(m.voice for m in members):
        lines.append("voice print: yes")
    acts = [f"{oid} {kind}: {text}" for m in members for oid, kind, text in m.acts][:limit_acts]
    lines += [f"  {a}" for a in acts]
    seen = [f"{oid} (not acting - {how}): {text}" for m in members for oid, how, text in m.seen][:max(2, limit_acts - len(acts))]
    lines += [f"  {s}" for s in seen]
    if all(m.fir_only for m in members):
        lines.append("(only the FIR describes this: an allegation, not independent evidence)")
    return "\n".join(lines)


# ── hard facts and blocking ──────────────────────────────────────────────────

def _overlap(a: Mention, b: Mention, slack: float) -> bool:
    for alo, ahi, _ in a.times:
        for blo, bhi, _ in b.times:
            a0, a1, b0, b1 = _epoch(alo), _epoch(ahi or alo), _epoch(blo), _epoch(bhi or blo)
            if None not in (a0, a1, b0, b1) and a0 - slack <= b1 and b0 - slack <= a1:
                return True
    return False


def hard_facts(mentions: list[Mention]) -> tuple[dict, dict]:
    """(different, not_same): pair -> reason.
    different  - two people for certain: never joined, never asked
    not_same   - a person and an account or device: asked as a link instead
    Only what is certain. A missing time or description decides nothing."""
    different, not_same = {}, {}
    for i, a in enumerate(mentions):
        for b in mentions[i + 1:]:
            pair = pair_key(a.mention_id, b.mention_id)
            if a.undiarized or b.undiarized:
                continue                       # a shared label for a whole recording is nobody in particular
            if (a.entity_type == PERSON) != (b.entity_type == PERSON):
                not_same[pair] = "a person and an account, device or organisation"
            elif a.file == b.file:
                different[pair] = f"two labels in one file ({a.file}): its reader told them apart"
            elif a.label in b.co or b.label in a.co:
                different[pair] = "they act together"
            elif (a.modality == b.modality == "video" and set(a.devices) & set(b.devices)
                  and _overlap(a, b, SAME_MOMENT_SEC)):
                different[pair] = "on one camera at the same moment"
    return different, not_same


def pair_key(a: str, b: str) -> str:
    return "|".join(sorted((a, b), key=lambda x: (len(x), x)))


def clues(a: Mention, b: Mention) -> list[str]:
    """What code can measure about a pair, shown to the LLM. Never decides."""
    out = []
    shared = set(a.contacts) & set(b.contacts)
    if shared:
        out.append(f"same phone/email: {', '.join(sorted(shared))}")
    names_a = {n.lower() for n in [a.name, *a.stated_names] if n}
    names_b = {n.lower() for n in [b.name, *b.stated_names] if n}
    if names_a & names_b:
        out.append(f"same name: {', '.join(sorted(names_a & names_b))}")
    else:
        # speech-to-text splits and joins words ("CashLink" / "cash link",
        # "Ravikumar" / "Ravi Kumar"): shown to the model, never joined by code
        compact = lambda n: re.sub(r"[\s\-_.']", "", n)  # noqa: E731
        alike = sorted({f"{x} / {y}" for x in names_a for y in names_b if len(compact(x)) >= 4 and compact(x) == compact(y)})
        if alike:
            # (not "same name ...": er_agent's code rule joins on that prefix)
            out.append(f"one name written two ways: {', '.join(alike)} (moderate support)")
    # another speaker's word for who someone is: a moderate clue, never decided by code
    intro_a = {n.lower() for n, _ in a.introduced_as} | names_a
    intro_b = {n.lower() for n, _ in b.introduced_as} | names_b
    both = (intro_a & intro_b) - (names_a & names_b)
    if both and (a.introduced_as or b.introduced_as):
        out.append(f"introduced by another speaker under the same name: {', '.join(sorted(both))} (moderate support)")
    if a.voice and b.voice and len(a.voice) == len(b.voice):
        sim = sum(x * y for x, y in zip(a.voice, b.voice))
        secs = min(a.voice_sec or 0, b.voice_sec or 0)
        level = ("strong" if sim >= VOICE_STRONG[0] and secs >= VOICE_STRONG[1] else
                 "some" if sim >= VOICE_WEAK[0] and secs >= VOICE_WEAK[1] else "weak or none")
        out.append(f"voice prints: similarity {sim:.2f} from {secs:.0f}s of speech ({level} support)")
    if set(a.devices) & set(b.devices):
        out.append(f"same device: {', '.join(sorted(set(a.devices) & set(b.devices)))}")
    return out


# ── edges and the graph ──────────────────────────────────────────────────────

def new_edge(a: str, b: str, relation: str, strength: str = "moderate", support=None, against=None,
             source: str = "llm", step: str = "", votes=None) -> dict:
    return {"pair": pair_key(a, b), "a": a, "b": b, "relation": relation, "strength": strength,
            "for": list(support or []), "against": list(against or []), "votes": list(votes or []),
            "source": source, "step": step, "history": [], "locked": False}


def weight(edge: dict) -> float:
    """Strength, times the share of votes that agree."""
    base = STRENGTH_WEIGHT.get(edge["strength"], 0.4)
    votes = edge.get("votes") or []
    if not votes:
        return round(base, 3)
    agree = sum(1 for v in votes if v == edge["relation"]) / len(votes)
    return round(base * agree, 3)


def set_relation(edge: dict, relation: str, strength: str, step: str, support=None, against=None) -> bool:
    """Change an edge, keeping its history. An edge that has flipped twice
    becomes unresolved and is not asked again. True if it changed."""
    if (edge["relation"], edge["strength"]) == (relation, strength):
        return False
    edge["history"].append({"relation": edge["relation"], "strength": edge["strength"], "step": edge["step"]})
    said = [h["relation"] for h in edge["history"]] + [relation]
    flips = sum(1 for x, y in zip(said, said[1:]) if x != y)
    edge.update(relation=relation, strength=strength, step=step)
    if support is not None:
        edge["for"] = list(support)
    if against is not None:
        edge["against"] = list(against)
    if flips >= 2:
        edge.update(relation="unresolved", locked=True)
        edge["against"] = edge["against"] + ["the answer changed twice: left unresolved"]
    return True


class _Groups:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def members(self):
        out: dict[str, list] = {}
        for i in self.parent:
            out.setdefault(self.find(i), []).append(i)
        return out


def build_groups(mentions: list[Mention], edges: dict, different: dict) -> dict:
    """People from the edges. Strongest "same" first; one that would put two
    people who cannot be the same together is not joined (a contradiction)."""
    ids = [m.mention_id for m in mentions]
    groups = _Groups(ids)
    blocked = {pair for pair in different} | {e["pair"] for e in edges.values() if e["relation"] == "different"}
    joined, possible, contradictions = [], [], []
    same = sorted((e for e in edges.values() if e["relation"] == "same"), key=lambda e: (-weight(e), e["pair"]))
    for e in same:
        if e["a"] not in groups.parent or e["b"] not in groups.parent:
            continue
        if weight(e) < MERGE_WEIGHT or e["strength"] == "weak":
            possible.append(e["pair"])
            continue
        ra, rb = groups.find(e["a"]), groups.find(e["b"])
        if ra == rb:
            joined.append(e["pair"])
            continue
        members = groups.members()
        clash = [(x, y) for x in members[ra] for y in members[rb] if pair_key(x, y) in blocked]
        if clash:
            contradictions.append({"edge": e["pair"], "because": pair_key(*clash[0]),
                                   "reason": different.get(pair_key(*clash[0])) or "an edge says they are different"})
            continue
        groups.parent[ra] = rb
        joined.append(e["pair"])
    people = sorted(groups.members().values(), key=lambda ms: min(int(x[1:]) for x in ms))
    return {"groups": [sorted(g, key=lambda x: int(x[1:])) for g in people], "joined": joined,
            "possibly_same": possible, "contradictions": contradictions,
            "fragile": fragile_groups(people, [edges[p] for p in joined])}


def fragile_groups(groups: list, joined: list[dict]) -> list[list[str]]:
    """Groups that one not-strong edge alone holds together."""
    out = []
    for g in groups:
        if len(g) < 2:
            continue
        inside = [e for e in joined if e["a"] in g and e["b"] in g]
        for e in inside:
            if weight(e) > FRAGILE_WEIGHT:
                continue
            rest = _Groups(g)
            for f in inside:
                if f is not e:
                    rest.parent[rest.find(f["a"])] = rest.find(f["b"])
            if len(rest.members()) > 1:
                out.append(sorted(g, key=lambda x: int(x[1:])))
                break
    return out


# ── output ───────────────────────────────────────────────────────────────────

def _fmt_epoch(t):
    return datetime.fromtimestamp(t).strftime("%Y-%m-%dT%H:%M:%S") if t else ""


def to_result(case_id: str, mentions: list[Mention], edges: dict, built: dict, links: list[dict],
              meta: dict) -> dict:
    """The ER result: the graph, and canonical_entities in today's shape."""
    by_id = {m.mention_id: m for m in mentions}
    entities, clusters, conflicts = [], [], []
    open_edges = [e for e in edges.values() if e["relation"] == "unresolved"] + \
                 [edges[p] for p in built["possibly_same"] if p in edges]
    for n, group in enumerate(built["groups"], 1):
        ms = [by_id[i] for i in group]
        obs = [o for m in ms for o in m.obs_ids]
        inside = [edges[p] for p in built["joined"] if p in edges and edges[p]["a"] in group and edges[p]["b"] in group]
        conf = min([weight(e) for e in inside], default=0.9 if len(ms) == 1 else 0.6)
        epochs = [t for m in ms for lo, hi, _ in m.times for t in (_epoch(lo), _epoch(hi)) if t]
        names = [x for m in ms for x in [m.name, *m.stated_names] if x]
        eid = f"ENT_{n:03d}"
        touching = [e for e in open_edges if e["a"] in group or e["b"] in group]
        entities.append({
            "entity_id": eid,
            "primary_alias": Counter(names).most_common(1)[0][0] if names else ms[0].label,
            "aliases": sorted({m.label for m in ms}),
            "mention_ids": group,
            "entity_type": Counter(m.entity_type for m in ms).most_common(1)[0][0],
            "sources": obs,
            # where it appears without acting, and its label in each file
            "appears_in": [o for m in ms for o in m.ref_ids if o not in obs],
            "labels": [[m.file, m.label] for m in ms],
            "modalities": sorted({m.modality for m in ms}),
            "locations": sorted({p for m in ms for p in m.places}),
            "appearance": sorted({l for m in ms for l in m.looks}),
            "contacts": sorted({c for m in ms for c in m.contacts}),
            "confidence_score": round(conf, 3),
            # roles are given after the Timeline, from the acts in order
            "role": "unknown", "roles": ["unknown"], "role_source": "none", "role_conflict": False,
            "alleged_roles": [r for m in ms for r in m.alleged_roles],
            "fir_only": all(m.fir_only for m in ms),
            "possibly_same_as": sorted({x for e in touching for x in (e["a"], e["b"]) if x not in group}),
            "earliest_timestamp": _fmt_epoch(min(epochs)) if epochs else "",
            "latest_timestamp": _fmt_epoch(max(epochs)) if epochs else "",
            "time_span_seconds": int(max(epochs) - min(epochs)) if epochs else 0,
        })
        clusters.append({"cluster_id": eid, "obs_ids": obs, "mention_ids": group, "confidence": round(conf, 3)})
        for e in touching:
            other = e["b"] if e["a"] in group else e["a"]
            conflicts.append({"type": "identity_open", "cluster_id": eid,
                              "detail": f"{', '.join(sorted({m.label for m in ms}))} may also be {by_id[other].label} "
                                        f"({e['relation']}, {e['strength']})"})
    for c in built["contradictions"]:
        a, b = c["edge"].split("|")
        conflicts.append({"type": "identity_contradiction",
                          "cluster_id": next((x["entity_id"] for x in entities if a in x["mention_ids"]), ""),
                          "detail": f"{by_id[a].label} = {by_id[b].label} was said, but {c['reason']}"})
    n_open = len({e["pair"] for e in open_edges}) + len(built["contradictions"])
    classification = ("CLEAR" if n_open == 0 else "AMBIGUOUS" if n_open > max(2, len(entities) // 3) else "PARTIAL")
    return {
        "case_id": case_id,
        "status": "success",
        "agent": "er_agent",
        "entity_count": len(entities),
        "canonical_entities": entities,
        "clusters": clusters,
        "conflicts": conflicts,
        "conflicts_detected": len(conflicts),
        "links": links,
        "open_questions": [{"pair": e["pair"], "labels": [by_id[e["a"]].label, by_id[e["b"]].label], "relation": e["relation"],
                            "strength": e["strength"], "for": e["for"], "against": e["against"]} for e in open_edges],
        "output_classification": classification,
        "output_classification_reason": f"{len(entities)} people, {n_open} open identity question(s)",
        "identity_graph": {"mentions": [asdict(m) for m in mentions], "edges": list(edges.values()),
                           "groups": built["groups"], "contradictions": built["contradictions"],
                           "fragile": built["fragile"]},
        **meta,
    }
