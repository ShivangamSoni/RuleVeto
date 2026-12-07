"""Fitted RuleVeto as plain numbers: save it once, apply it to new memes without the training data.

The file holds RuleNet (input means and standard deviations, weights, intercepts, leak) and the two gates on
|logit p| and logit P^rt (standardisation, coefficients, intercept), one for positive and one for negative labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .rulenet import SUBTYPES, RuleNet, logit
from .systems import RuleVeto


def _gate_to_dict(pipe) -> dict:
    sc, lr = pipe[0], pipe[-1]
    return {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0])}


def save(rv: RuleVeto, path: Path, about: dict) -> None:
    x = {"about": about, "rulenet": rv.rn.to_dict(),
         "gate for positive labels": _gate_to_dict(rv.gates[("rulenet", "+")]),
         "gate for negative labels": _gate_to_dict(rv.gates[("rulenet", "-")])}
    Path(path).write_text(json.dumps(x, indent=1), encoding="utf-8")


class FittedRuleVeto:
    def __init__(self, path: Path):
        x = json.loads(Path(path).read_text(encoding="utf-8"))
        self.about = x["about"]
        self.rn = RuleNet.from_dict(x["rulenet"])
        self.gates = {"+": x["gate for positive labels"], "-": x["gate for negative labels"]}

    @staticmethod
    def _gate(g: dict, X: np.ndarray) -> np.ndarray:
        z = (X - np.array(g["mean"])) / np.array(g["scale"])
        return 1 / (1 + np.exp(-(z @ np.array(g["coef"]) + g["intercept"])))

    def apply(self, d: pd.DataFrame) -> pd.DataFrame:
        """For every meme of an answer frame: the VLM label, g (the probability that it is wrong), RuleVeto's label,
        the probability w that this label is wrong, P^rt, T, H_k and the rule a kept positive label cites."""
        p = d.p_misogynous.to_numpy()
        P, T, H = self.rn.predict(d)
        X = np.column_stack([np.abs(logit(p)), logit(P)])
        g = np.empty(len(d))
        for side, m in (("+", p >= .5), ("-", p < .5)):
            if m.any():
                g[m] = self._gate(self.gates[side], X[m])
        lab = (p >= .5).astype(int)
        lf, w = RuleVeto.final(lab, g)
        harm = np.array([SUBTYPES[j] for j in (T[:, None] * H).argmax(1)])
        return pd.DataFrame({"sample_id": d.sample_id, "p": p, "VLM label": lab, "g": g, "vetoed": (lab == 1) & (lf == 0),
                             "RuleVeto label": lf, "w": w, "P_rt": P, "T": T,
                             **{f"H_{s}": H[:, j] for j, s in enumerate(SUBTYPES)},
                             "cited rule": np.where(lf == 1, np.char.add("TargetsWomen and the ",
                                                                         np.char.add(harm, " harm")), "")})
