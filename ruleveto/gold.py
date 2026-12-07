"""Gold predicates and annotator agreement.

Two annotators answered the predicate questions for the 150 gold test memes (protocols/annotation_guidelines.md) and
settled every disagreement together. The gold file, data/gold_predicates.jsonl, holds one JSON record per meme:

  {"sample_id": ..., "fields": {"TargetsWomen": "yes"|"no"|"unknown", ..., "StereotypeClaim:stance": "endorses"|...,
   "depicts:woman": "yes"|"no", ..., "readable": "yes"|"partly"|"no",
   "evidence_supports_misogyny": "yes"|"no"|"unclear"}}

StereotypeEndorsed, the premise of rule R1, is yes when StereotypeClaim is yes with the stance "endorses", no when it
is yes with the stance "rejects" (or when StereotypeClaim is no), and unknown otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .rules import NO, UNK, YES


def read_gold(path: Path) -> pd.DataFrame:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    g = pd.DataFrame([{"sample_id": r["sample_id"], **r["fields"]} for r in rows])
    stance = g.get("StereotypeClaim:stance", pd.Series("", index=g.index)).fillna("")
    g["StereotypeEndorsed"] = np.where(g.StereotypeClaim == YES,
                                       stance.map({"endorses": YES, "rejects": NO}).fillna(UNK), g.StereotypeClaim)
    return g


def records(path: Path) -> dict[str, dict]:
    """One annotator's records (the last record of a meme wins; skipped memes are left out)."""
    res = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            res[j["sample_id"]] = j
    return {k: v for k, v in res.items() if not v.get("skipped")}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa of two annotators' yes/no answers on the memes where both said yes or no."""
    from sklearn.metrics import cohen_kappa_score
    keep = [i for i, (x, y) in enumerate(zip(a, b)) if x in (YES, NO) and y in (YES, NO)]
    if len(keep) < 2:
        return float("nan")
    return float(cohen_kappa_score([a[i] for i in keep], [b[i] for i in keep]))
