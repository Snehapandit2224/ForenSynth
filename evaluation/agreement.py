"""Inter-annotator agreement between two independent review files: percent agreement and Cohen's kappa per kind,
over the items both annotators decided (matched by kind, prediction fingerprint and ground-truth item)."""
from __future__ import annotations

import json
from pathlib import Path

from .common import ratio


def agreement(path_a: str, path_b: str) -> dict:
    from sklearn.metrics import cohen_kappa_score
    load = lambda p: {(d["kind"], d["pred"], d.get("gt")): d["decision"]
                      for d in json.loads(Path(p).read_text(encoding="utf-8")) if d.get("decision")}
    a, b = load(path_a), load(path_b)
    common = sorted(set(a) & set(b))
    out = {"items_a": len(a), "items_b": len(b), "common": len(common), "by_kind": {}}
    for kind in sorted({k[0] for k in common}):
        keys = [k for k in common if k[0] == kind]
        xa, xb = [a[k] for k in keys], [b[k] for k in keys]
        kappa = None
        if len(set(xa) | set(xb)) > 1:
            kappa = round(float(cohen_kappa_score(xa, xb)), 4)
        out["by_kind"][kind] = {"n": len(keys), "percent_agreement": ratio(sum(x == y for x, y in zip(xa, xb)), len(keys)),
                                "cohen_kappa": kappa,
                                "disagreements": [{"item": list(k), "a": a[k], "b": b[k]} for k in keys if a[k] != b[k]]}
    return out
