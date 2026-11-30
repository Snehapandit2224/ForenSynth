"""Guards G1-G10 on the real code and on planted violations; invariants not covered elsewhere."""
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from forensynth.guards import check

ROOT = Path(__file__).resolve().parents[1]


def test_codebase_passes_guards():
    assert check() == []


@pytest.mark.parametrize("line,code", [
    ("X = 'CASE_ATM_002'", "G1"),
    ("x = 'the card reader was opened'", "G2"),
    ("# FIX: found via one case", "G3"),
    ("CAM = 'CAM 01'", "G10"),
    ("PHONE = '98450 62137'", "G10"),
    ("MAIL = 'someone@example.com'", "G10"),
    ("path = 'keys/key.json'", "G6"),
])
def test_planted_violation_is_caught(tmp_path, line, code):
    pkg = tmp_path / "forensynth"
    pkg.mkdir()
    (pkg / "cli.py").write_text("PYTHONHASHSEED = '0'\n")
    (pkg / "stage.py").write_text(line + "\n")
    assert any(v.startswith(code) for v in check(pkg)), check(pkg)


def test_duplicate_constant_and_missing_hash_seed(tmp_path):
    pkg = tmp_path / "forensynth"
    pkg.mkdir()
    (pkg / "a.py").write_text("LIMIT = 1\n")
    (pkg / "b.py").write_text("LIMIT = 2\n")
    problems = check(pkg)
    assert any(p.startswith("G4") for p in problems) and any(p.startswith("G5") for p in problems)


def test_pipeline_never_imports_the_evaluation_harness():
    """I12: answer keys are read only by forensynth/eval."""
    for p in (ROOT / "forensynth").rglob("*.py"):
        if "eval" in p.parts or p.name in ("cli.py", "guards.py"):
            continue
        text = p.read_text(encoding="utf-8")
        assert "forensynth.eval" not in text, p


def test_cli_fixes_hash_seed(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONHASHSEED", None)
    out = subprocess.run([sys.executable, "-c",
                          "import os,sys; sys.argv=['forensynth','guards']; "
                          "from forensynth import cli; print('seed', os.environ.get('PYTHONHASHSEED')); cli.main()"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert "0 guard violation(s)" in out.stdout
