"""Shared test helpers. Fixtures test mechanics, never accuracy: no threshold is tuned on them."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Union

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_bundle(root: Path, manifest: dict, files: Dict[str, Union[str, bytes]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    (root / "case.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return root


@pytest.fixture
def bundle_factory(tmp_path):
    counter = {"n": 0}

    def make(manifest: dict, files: Dict[str, Union[str, bytes]]) -> Path:
        counter["n"] += 1
        return write_bundle(tmp_path / f"bundle{counter['n']}", manifest, files)
    return make
