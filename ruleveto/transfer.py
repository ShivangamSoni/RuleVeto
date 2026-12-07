"""RuleVeto fitted on one frame of answers and applied to another (a second VLM, or new memes)."""
from __future__ import annotations

import pandas as pd

from .evaluation import add_aurc_differences, classification, holm, paired
from .systems import RuleVeto, vlm_label

VLM, RV, NONE, FLAT = "VLM label", "RuleVeto", "Gate: confidence only", "Gate: flat LR"
MAIN_TESTS = [((RV, VLM), "macro-F1"), ((RV, NONE), "AUROC")]


def transfer(tr: pd.DataFrame, d: pd.DataFrame, rv: RuleVeto | None = None) -> dict:
    """RuleVeto and its two ablation gates fitted on `tr` (unless `rv` is given) and scored on `d`, with the paired
    comparisons and the two main tests, Holm-corrected: RuleVeto's macro-F1 gain over the label and its AUROC gain
    over the confidence-only gate."""
    rv = rv or RuleVeto(tr)
    E = rv.evidence(d)
    S = {VLM: vlm_label(d), NONE: rv.system(d, "none", E), FLAT: rv.system(d, "flat", E), RV: rv.system(d, "rulenet", E)}
    R = {"memes": int(len(d)), "positives": int(d.misogynous.sum()), "training memes": int(len(tr))}
    R["systems"] = classification(d, S, S[VLM]["label"])
    R["paired"] = paired(d, S, [(RV, VLM), (RV, NONE), (RV, FLAT), (NONE, VLM)])
    add_aurc_differences(R["paired"], R["systems"])
    tests = [{"test": f"{a} minus {b}, {m}", **R["paired"][f"{a} minus {b}"][m]} for (a, b), m in MAIN_TESTS]
    for t, h in zip(tests, holm([t["p"] for t in tests])):
        t["p (Holm)"] = h
    R["main tests (Holm)"] = tests
    return R
