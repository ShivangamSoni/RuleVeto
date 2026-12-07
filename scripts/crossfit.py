"""RQ2 robustness: 10-fold cross-fitting on the 9,000 training memes.

  python scripts/crossfit.py                      -> work/results/crossfit_train.json

The training memes are split into ten folds (stratified on the misogyny label, seed 42). In each fold, RuleVeto and
its two ablation gates (confidence only; flat LR on the same 18 answers) are fitted on the other nine folds and applied
to the held-out fold. The comparisons are then made on the 9,000 out-of-fold outputs with the paired bootstrap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, answers_path, memes, read_answers, results_path  # noqa: E402
from ruleveto.evaluation import ci, log_loss, macro_f1, pvalue, resamples  # noqa: E402
from ruleveto.systems import RuleVeto, implied_probability, vlm_label  # noqa: E402

NAMES = {"VLM label": None, "RuleVeto": "rulenet", "Gate: confidence only": "none", "Gate: flat LR": "flat"}
PAIRS = [("RuleVeto", "Gate: confidence only"), ("RuleVeto", "Gate: flat LR"), ("RuleVeto", "VLM label"),
         ("Gate: confidence only", "VLM label")]
MEASURES = ["macro-F1", "AUROC", "log-loss"]


def measures(y, lab, q) -> np.ndarray:
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.array([macro_f1(y, lab), roc_auc_score(y, q), log_loss(q, y)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    a = ap.parse_args()
    tr = read_answers(answers_path(a.work, "qwen_train"), memes(a.work, "train"))
    y, n = tr.misogynous.to_numpy(), len(tr)
    oof = {k: [np.empty(n, int), np.empty(n)] for k in NAMES}
    for f, (fit, held) in enumerate(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(tr, y)):
        rv = RuleVeto(tr.iloc[fit].reset_index(drop=True))
        te = tr.iloc[held].reset_index(drop=True)
        E = rv.evidence(te)
        for k, ev in NAMES.items():
            s = vlm_label(te) if ev is None else rv.system(te, ev, E)
            oof[k][0][held], oof[k][1][held] = s["label"], implied_probability(s)
        print(f"fold {f + 1}/10", flush=True)
    M = {k: measures(y, *oof[k]) for k in NAMES}
    B = {pr: [] for pr in PAIRS}
    for i in resamples(n):
        c = {k: measures(y[i], oof[k][0][i], oof[k][1][i]) for k in NAMES}
        for a_, b_ in PAIRS:
            B[(a_, b_)].append(c[a_] - c[b_])
    R = {"memes": n, "folds": 10, "systems (out of fold)": {k: dict(zip(MEASURES, map(float, M[k]))) for k in NAMES},
         "paired": {}}
    for (a_, b_), x in B.items():
        x = np.array(x)
        R["paired"][f"{a_} minus {b_}"] = {m: {"difference": float(M[a_][j] - M[b_][j]), "95%": ci(x[:, j]),
                                               "p": pvalue(x[:, j])} for j, m in enumerate(MEASURES)}
    out = results_path(a.work, "crossfit_train")
    out.write_text(json.dumps(R, indent=2), encoding="utf-8")
    for k, v in R["paired"].items():
        print(f"{k:45s} macro-F1 {v['macro-F1']['difference']:+.3f} [{v['macro-F1']['95%'][0]:+.3f}, "
              f"{v['macro-F1']['95%'][1]:+.3f}]")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
