"""RuleVeto, RuleRevise and the other systems that keep or change the VLM label.

Every system is fitted on the training memes' answers and labels and then gives, for each meme of another frame,

    label   its final label (0 or 1)
    key     the probability that this final label is wrong, which orders memes for review and abstention
            (lower = kept first)
    pv      for the gates: the probability that the VLM's own label is wrong

A system is a dict {"label": ..., "key": ...}. For the VLM label itself the key is -|p - 0.5| and the dict also
holds p, the VLM's answer score, which is its probability of misogyny.

RuleVeto (Section 3.3)
  A gate, a logistic regression on |logit p| and logit P^rt, predicts which positive VLM labels are wrong; a positive
  label is vetoed when that probability g exceeds 0.5, and negative labels never change. A gate of the same form,
  fitted on the memes the VLM labels negative, gives the probability that a negative label is wrong. The ablations
  replace P^rt by other evidence: nothing (the confidence-only gate) or a flat logistic regression on the same 18
  answers (no rules).
RuleRevise
  Weights each rule in Q = 1 - (1 - b0) prod_r (1 - b_r a_r), a_r = min(TargetsWomen, harm_r), and flips the label
  either way where a logistic regression on |logit p|, the label's sign and the signed logit Q says it is wrong.
Platt-scaled VLM
  A logistic regression from logit p to the MAMI label, thresholded at 0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import answer_columns
from .rulenet import INPUTS, RuleNet, logit
from .rules import RULES

# rule harms in rule order; R1's premise StereotypeEndorsed is read from the StereotypeClaim question
RULE_HARMS = ["StereotypeClaim", "DerogatoryFraming", "ShamesWomen", "ObjectifiesWomen", "ThreatensViolence"]
assert len(RULE_HARMS) == len(RULES)
GATE_EVIDENCE = ["rulenet", "flat"]        # besides "none", the confidence-only gate


def logreg():
    """Standardised logistic regression used for every gate."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))


def vlm_label(d: pd.DataFrame) -> dict:
    p = d.p_misogynous.to_numpy()
    return {"label": (p >= .5).astype(int), "key": -np.abs(p - .5), "p": p}


def implied_probability(s: dict) -> np.ndarray:
    """P(misogynous) implied by a system's label and the probability that the label is wrong (p for the VLM)."""
    if "p" in s:
        return s["p"]
    return np.where(s["label"] == 1, 1 - s["key"], s["key"])


# ----------------------------------------------------------------------------- weighted rules (RuleRevise's Q)
def rule_activations(d: pd.DataFrame) -> np.ndarray:
    """a_r = min(TargetsWomen, harm_r): the truth degree of each rule body, one column per rule."""
    return np.minimum(d.p_TargetsWomen.to_numpy()[:, None], d[[f"p_{h}" for h in RULE_HARMS]].to_numpy())


def weighted_rules(A: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 1 - (1 - w[0]) * np.prod(1 - w[1:] * A, axis=1)


def fit_weighted_rules(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Maximum-likelihood leak b0 and rule weights b_r, each in [0, 1]."""
    def nll(w):
        p = np.clip(weighted_rules(A, w), 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    r = minimize(nll, np.full(A.shape[1] + 1, .5), bounds=[(0, 1)] * (A.shape[1] + 1), method="L-BFGS-B")
    if not r.success:
        raise RuntimeError(f"weighted-rule fit did not converge: {r.message}")
    return r.x


class RuleRevise:
    def __init__(self, tr: pd.DataFrame):
        y, p = tr.misogynous.to_numpy(), tr.p_misogynous.to_numpy()
        self.W = fit_weighted_rules(rule_activations(tr), y)
        wrong = ((p >= .5).astype(int) != y).astype(int)
        self.gate = logreg().fit(self.features(tr), wrong)

    def features(self, d: pd.DataFrame) -> np.ndarray:
        p = d.p_misogynous.to_numpy()
        s = np.where(p >= .5, 1.0, -1.0)
        return np.column_stack([np.abs(logit(p)), s, s * logit(weighted_rules(rule_activations(d), self.W))])

    def system(self, d: pd.DataFrame) -> dict:
        lab = (d.p_misogynous.to_numpy() >= .5).astype(int)
        sc = self.gate.predict_proba(self.features(d))[:, 1]          # P(VLM label wrong)
        flip = sc > .5
        return {"label": np.where(flip, 1 - lab, lab), "key": np.where(flip, 1 - sc, sc), "pv": sc}


# ----------------------------------------------------------------------------- RuleVeto and its gates
class RuleVeto:
    """RuleNet, the flat LR and the gates on each evidence, all fitted on one training frame."""

    def __init__(self, tr: pd.DataFrame, rulenet: RuleNet | None = None):
        y, p = tr.misogynous.to_numpy(), tr.p_misogynous.to_numpy()
        self.rn = rulenet or RuleNet(monotone=True).fit(tr)
        self.flat = logreg().fit(self._flat_x(tr), y)
        lab = (p >= .5).astype(int)
        wrong = (lab != y).astype(int)
        pos = lab == 1
        E = self.evidence(tr)
        self.gates = {}
        for k in ["none"] + GATE_EVIDENCE:
            e = None if k == "none" else E[k]
            for side, m in (("+", pos), ("-", ~pos)):
                self.gates[(k, side)] = logreg().fit(self.gate_x(p[m], None if e is None else e[m]), wrong[m])

    @staticmethod
    def _flat_x(d: pd.DataFrame) -> np.ndarray:
        return np.column_stack([logit(d[f"p_{c}"]) for c in INPUTS])

    def evidence(self, d: pd.DataFrame) -> dict:
        """P^rt of RuleNet and the flat LR's P(misogynous) on the same 18 answers."""
        return {"rulenet": self.rn.predict(d)[0], "flat": self.flat.predict_proba(self._flat_x(d))[:, 1]}

    @staticmethod
    def gate_x(p, e):
        return np.column_stack([np.abs(logit(p))] + ([] if e is None else [logit(e)]))

    def p_wrong(self, d: pd.DataFrame, k: str, E: dict) -> np.ndarray:
        """P(the VLM's label is wrong) from the gate of its side, with evidence k."""
        p = d.p_misogynous.to_numpy()
        e = None if k == "none" else E[k]
        out = np.empty(len(d))
        for side, m in (("+", p >= .5), ("-", p < .5)):
            if m.any():
                out[m] = self.gates[(k, side)].predict_proba(self.gate_x(p[m], None if e is None else e[m]))[:, 1]
        return out

    @staticmethod
    def final(lab: np.ndarray, pv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Veto positives whose P(wrong) > 0.5; the final label is wrong with probability w."""
        veto = (lab == 1) & (pv > .5)
        return np.where(veto, 0, lab), np.where(veto, 1 - pv, pv)

    def system(self, d: pd.DataFrame, k: str = "rulenet", E: dict | None = None) -> dict:
        """The gate with evidence k ("rulenet" = RuleVeto, "none", "flat") on frame d. E: evidence computed elsewhere
        (for example from another meme's answers); default: from d."""
        E = self.evidence(d) if E is None else E
        lab = (d.p_misogynous.to_numpy() >= .5).astype(int)
        pv = self.p_wrong(d, k, E)
        lf, w = self.final(lab, pv)
        return {"label": lf, "key": w, "pv": pv}

    def info(self) -> dict:
        coef = {f"{k} {s}": {"coefficients (standardised)": [float(x) for x in m[-1].coef_[0]],
                             "intercept": float(m[-1].intercept_[0])} for (k, s), m in self.gates.items()}
        return {"RuleNet": self.rn.describe(), "gates": coef}


# ----------------------------------------------------------------------------- simple baselines
class Platt:
    def __init__(self, tr: pd.DataFrame):
        self.m = LogisticRegression(C=1e6, max_iter=5000).fit(logit(tr.p_misogynous.to_numpy())[:, None],
                                                              tr.misogynous)

    def system(self, d: pd.DataFrame) -> dict:
        q = self.m.predict_proba(logit(d.p_misogynous.to_numpy())[:, None])[:, 1]
        return {"label": (q >= .5).astype(int), "key": np.minimum(q, 1 - q)}

    def info(self) -> dict:
        a, b = float(self.m.coef_[0][0]), float(self.m.intercept_[0])
        return {"slope": a, "intercept": b, "threshold on the VLM score": float(1 / (1 + np.exp(b / a)))}


def self_check_system(d: pd.DataFrame, p_correct: np.ndarray) -> dict:
    """Self-check: a positive label is vetoed when the VLM's Yes probability that it is correct is below 0.5."""
    lab = (d.p_misogynous.to_numpy() >= .5).astype(int)
    flip = (p_correct < .5) & (lab == 1)
    return {"label": np.where(flip, 0, lab), "key": np.where(flip, p_correct, 1 - p_correct)}


def probability_system(q: np.ndarray) -> dict:
    """A label from a probability of misogyny (for example the self-re-ask's answer), ranked by its confidence."""
    return {"label": (q >= .5).astype(int), "key": np.minimum(q, 1 - q)}


# ----------------------------------------------------------------------------- answer frames for the controls
def another_memes_answers(d: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Every meme gets the predicate answers of another meme (one fixed permutation); its own answers to the five
    label questions, including the subtype questions RuleNet reads, stay."""
    cols = answer_columns(d)
    s = d.copy()
    s[cols] = d[cols].to_numpy()[np.random.default_rng(seed).permutation(len(d))]
    return s


def with_predicate_answers(d: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """d with its predicate answers replaced by those of `other` (same memes), for example answers given without the
    picture; the answers to the five label questions stay."""
    cols = answer_columns(other)
    out = d.drop(columns=[c for c in cols if c in d.columns]).merge(other[["sample_id"] + cols], on="sample_id")
    if len(out) != len(d):
        raise SystemExit(f"the other answers cover {len(out)} of the {len(d)} memes")
    return out.set_index(d.index)


__all__ = ["RuleVeto", "RuleRevise", "Platt", "vlm_label", "implied_probability", "self_check_system",
           "probability_system", "another_memes_answers", "with_predicate_answers", "logreg"]
