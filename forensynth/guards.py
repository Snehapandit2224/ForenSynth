"""CI guard checks (§13.2). Run: python -m forensynth guards. Exit code 1 on any violation.

G1 case ids in code          G2 domain-only terms in code    G3 FIX: comments
G4 a constant defined twice  G5 entry point without a fixed hash seed
G6 pipeline code touching answer keys                        G10 case-specific literals
G7 (validated hand-offs), G8 (invariant + metamorphic tests) and G9 (a test with every fix) are
enforced by the test suite and code review, not by this scanner.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "forensynth"

_CASE_ID = re.compile(r"\bCASE_[A-Z]+_\d+\b|\bCase_?0\d\d\b")
_FIX = re.compile(r"#\s*FIX\b|\bFIX:")
_CAMERA = re.compile(r"\bCAM\s?\d{1,3}\b")
_PHONE = re.compile(r"(?<![\d.])(?:\d[ -]?){10}(?![\d.])")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
_KEY_ACCESS = re.compile(r"answer_?key|key\.json|keys_dir|\bevaluate_run\b|eval\.metrics")


def _domain_terms() -> List[str]:
    lines = (ROOT / "schemas" / "domain_terms.txt").read_text(encoding="utf-8").splitlines()
    return [t.strip().lower() for t in lines if t.strip() and not t.startswith("#")]


def _py_files(base: Path) -> List[Path]:
    return sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


def check(code_dir: Path = CODE_DIR) -> List[str]:
    out: List[str] = []
    terms = [(t, re.compile(r"(?<![a-z0-9_])" + re.escape(t) + r"(?![a-z0-9_])", re.I)) for t in _domain_terms()]
    constants: Dict[str, List[str]] = {}
    for path in _py_files(code_dir):
        rel = path.relative_to(code_dir.parent).as_posix()
        text = path.read_text(encoding="utf-8")
        for n, line in enumerate(text.splitlines(), start=1):
            where = f"{rel}:{n}"
            if _CASE_ID.search(line):
                out.append(f"G1 {where}: case id in code")
            if path.name != "guards.py":
                for t, pat in terms:
                    if pat.search(line):
                        out.append(f"G2 {where}: domain-only term '{t}' (move it to schemas/)")
                if _FIX.search(line):
                    out.append(f"G3 {where}: FIX comment (put it in the commit message and a test)")
                if _CAMERA.search(line) or _PHONE.search(line) or _EMAIL.search(line):
                    out.append(f"G10 {where}: case-specific literal (camera label, phone or email)")
                not_stage = "eval" in path.relative_to(code_dir).parts or path.name == "cli.py"
                if not not_stage and _KEY_ACCESS.search(line):
                    out.append(f"G6 {where}: pipeline code referring to answer keys")
        try:
            tree = ast.parse(text)
        except SyntaxError as e:
            out.append(f"syntax error in {rel}: {e}")
            continue
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            for t in targets:
                if isinstance(t, ast.Name) and re.fullmatch(r"[A-Z][A-Z0-9_]+", t.id):
                    constants.setdefault(t.id, []).append(rel)
    for name, where in sorted(constants.items()):
        if len(set(where)) > 1:
            out.append(f"G4 constant {name} defined in several modules: {sorted(set(where))}")
    cli = code_dir / "cli.py"
    if not cli.is_file() or "PYTHONHASHSEED" not in cli.read_text(encoding="utf-8"):
        out.append("G5 forensynth/cli.py must fix PYTHONHASHSEED")
    return out


def main() -> int:
    problems = check()
    for p in problems:
        print(p)
    print(f"{len(problems)} guard violation(s)")
    return 1 if problems else 0
