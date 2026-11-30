"""The schema library (§6.2): hand-written, versioned YAML in schemas/. Domain knowledge lives
here and nowhere in code."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"
SPECIAL_TYPES = ("other", "out_of_scope")


class Role(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    description: str = ""
    aliases: List[str] = Field(default_factory=list)   # words sources use for this role


class EventType(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    definition: str
    keywords: List[str] = Field(default_factory=list)
    identity_cues: List[str] = Field(default_factory=list)
    serious: bool = False
    added: bool = False          # added by the Case Brief for this case, not in the library


class CaseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    description: str = ""
    roles: List[Role] = Field(default_factory=list)
    entity_types: List[str] = Field(default_factory=lambda: ["person"])
    event_types: List[EventType]
    expected_order: List[Tuple[str, str]] = Field(default_factory=list)
    typical_locations: List[str] = Field(default_factory=list)
    role_conflicts: List[Tuple[str, str]] = Field(default_factory=list)   # roles one person can't hold together
    # event types that one happening may be labelled as from different viewpoints ("left" vs "ran off");
    # same-moment candidates may pair them. Still checked by the model and the solver.
    compatible_types: List[Tuple[str, str]] = Field(default_factory=list)
    status: str = "library"      # library | generated | fixed_rule

    def type_names(self) -> List[str]:
        return [e.name for e in self.event_types] + list(SPECIAL_TYPES)

    def compatible(self, a: Optional[str], b: Optional[str]) -> bool:
        return a == b or (a, b) in self.compatible_types or (b, a) in self.compatible_types

    def type_group(self, name: Optional[str]) -> str:
        """A stable name for the set of types compatible with `name` (used to batch questions)."""
        linked = {name} | {y for x, y in self.compatible_types if x == name} | {x for x, y in self.compatible_types if y == name}
        return "/".join(sorted(t for t in linked if t))

    def get(self, name: str) -> Optional[EventType]:
        return next((e for e in self.event_types if e.name == name), None)

    def role_of(self, phrase: str) -> Optional[str]:
        """The schema role a stated phrase refers to ("the accused" -> accused), or None.

        Matching is exact against each alias's written forms: spaced, hyphenated or joined, singular
        or plural ("passer-by", "passers by", "passersby"). No stemming: a stem can match a word
        with another meaning, and a wrong role is worse than an unrecognised one."""
        tokens = _role_tokens(phrase)
        spaced = f" {' '.join(tokens)} "
        joined = {"".join(tokens[i:j]) for i in range(len(tokens)) for j in range(i + 1, min(len(tokens), i + 3) + 1)}
        for r in self.roles:
            for alias in [r.name] + r.aliases:
                for form in _alias_forms(alias):
                    if f" {' '.join(form)} " in spaced or "".join(form) in joined:
                        return r.name
        return None


def _role_tokens(s: str) -> List[str]:
    return re.sub(r"[^a-z ]", " ", (s or "").lower()).split()


def _plural(w: str) -> str:
    if re.search(r"[^aeiou]y$", w):
        return w[:-1] + "ies"
    if re.search(r"(s|x|z|ch|sh)$", w):
        return w + "es"
    return w + "s"


def _alias_forms(alias: str) -> List[Tuple[str, ...]]:
    """An alias in singular and plural: every word may take its plural ("passer by" -> "passers by",
    "passer bys"), so compound plurals like "passers-by" match whichever word carries the -s."""
    words = _role_tokens(alias)
    forms = {tuple(words)}
    for i, w in enumerate(words):
        forms.add(tuple(words[:i] + [_plural(w)] + words[i + 1:]))
    return sorted(forms)


def load_library(directory: Path = SCHEMA_DIR) -> Dict[str, CaseSchema]:
    lib = {}
    for p in sorted(directory.glob("*.yaml")):
        s = CaseSchema.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
        names = [e.name for e in s.event_types]
        if len(names) != len(set(names)):
            raise ValueError(f"{p.name}: duplicate event type names")
        for a, b in s.expected_order:
            if a not in names or b not in names:
                raise ValueError(f"{p.name}: expected_order uses unknown type {a!r} or {b!r}")
        for a, b in s.compatible_types:
            if a not in names or b not in names:
                raise ValueError(f"{p.name}: compatible_types uses unknown type {a!r} or {b!r}")
        role_names = {r.name for r in s.roles}
        for a, b in s.role_conflicts:
            if a not in role_names or b not in role_names:
                raise ValueError(f"{p.name}: role_conflicts uses unknown role {a!r} or {b!r}")
        lib[s.id] = s
    if not lib:
        raise FileNotFoundError(f"no schemas in {directory}")
    return lib
