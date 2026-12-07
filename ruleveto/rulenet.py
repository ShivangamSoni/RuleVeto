"""Rule-trained predicates (Section 3.3 of the paper).

Logistic models turn the VLM's answers into a target predicate T and one harm predicate H_k per MAMI subtype k:

    T(m)   = sigmoid(u_T . xi_T(m) + u_T0)          xi_T: logits of the answers T reads, standardised on training memes
    H_k(m) = sigmoid(u_k . xi_k(m) + u_k0)          xi_k: logits of the answers H_k reads

Read as independent events (ProbLog semantics), the rules  Subtype_k :- TargetsWomen, Harm_k  and
Misogynous :- Subtype_k (any k)  give

    P(subtype k)  = T H_k
    P^rt(m)       = 1 - (1 - leak) (1 - T (1 - prod_k (1 - H_k)))

with a learned leak, the probability of misogyny that no rule describes. All weights are fitted by maximum likelihood
of the MAMI misogyny and subtype labels of the training memes, with an L2 penalty, so the predicates learn through the
rules. With monotone=True every input weight is non-negative: a Yes answer can only raise its predicate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

SUBTYPES = ["shaming", "stereotype", "objectification", "violence"]
T_INPUTS = ["TargetsWomen", "TargetsWomen_aimed", "TargetsWomen_joke", "depicts_woman", "GeneralizesGender"]
H_INPUTS = {
    "shaming": ["ShamesWomen", "DerogatoryFraming", "shaming"],
    "stereotype": ["StereotypeClaim", "GeneralizesGender", "stereotype", "StereotypeClaim_endorse"],
    "objectification": ["ObjectifiesWomen", "objectification", "depicts_revealing_clothing_or_nudity",
                        "depicts_body_part_focus"],
    "violence": ["ThreatensViolence", "violence", "depicts_violence_cue"],
}
INPUTS = list(dict.fromkeys(T_INPUTS + [c for k in SUBTYPES for c in H_INPUTS[k]]))     # the 18 answers it reads


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class RuleNet:
    def __init__(self, monotone: bool = True, l2: float = 1e-3, sub_weight: float = 1.0, leak: bool = True,
                 t_in: list[str] | None = None, h_in: dict[str, list[str]] | None = None):
        self.monotone, self.l2, self.sub_weight, self.leak = monotone, l2, sub_weight, leak
        self.t_in = t_in or T_INPUTS
        self.h_in = h_in or H_INPUTS

    def _x(self, d: pd.DataFrame, cols) -> torch.Tensor:
        z = (np.column_stack([logit(d[f"p_{c}"]) for c in cols]) - self.mu[cols].to_numpy()) / self.sd[cols].to_numpy()
        return torch.tensor(z, dtype=torch.float64)

    def _w(self, a):
        return torch.nn.functional.softplus(a) if self.monotone else a

    def _forward(self, d, P):
        t = torch.sigmoid(self._x(d, self.t_in) @ self._w(P["aT"]) + P["bT"])
        H = torch.stack([torch.sigmoid(self._x(d, self.h_in[k]) @ self._w(P[f"a_{k}"]) + P[f"b_{k}"])
                         for k in SUBTYPES], 1)
        any_rule = t * (1 - torch.prod(1 - H, 1))
        if not self.leak:
            return any_rule, t, H
        leak = torch.sigmoid(P["leak"])
        return 1 - (1 - leak) * (1 - any_rule), t, H

    def fit(self, tr: pd.DataFrame) -> "RuleNet":
        cols = list(dict.fromkeys(self.t_in + [c for k in SUBTYPES for c in self.h_in[k]]))
        L = pd.DataFrame({c: logit(tr[f"p_{c}"]) for c in cols})
        self.mu, self.sd = L.mean(), L.std().replace(0, 1)
        y = torch.tensor(tr.misogynous.to_numpy(), dtype=torch.float64)
        S = torch.tensor(tr[SUBTYPES].to_numpy(), dtype=torch.float64)
        g = torch.Generator().manual_seed(42)
        P = {"aT": 0.1 * torch.randn(len(self.t_in), generator=g, dtype=torch.float64),
             "bT": torch.zeros(1, dtype=torch.float64), "leak": torch.tensor([-3.0], dtype=torch.float64)}
        for k in SUBTYPES:
            P[f"a_{k}"] = 0.1 * torch.randn(len(self.h_in[k]), generator=g, dtype=torch.float64)
            P[f"b_{k}"] = torch.zeros(1, dtype=torch.float64)
        for v in P.values():
            v.requires_grad_(True)
        opt = torch.optim.LBFGS(list(P.values()), lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                                line_search_fn="strong_wolfe")

        def bce(q, t):
            q = q.clamp(1e-7, 1 - 1e-7)
            return -(t * torch.log(q) + (1 - t) * torch.log(1 - q)).mean()

        def closure():
            opt.zero_grad()
            m, t, H = self._forward(tr, P)
            loss = bce(m, y)
            if self.sub_weight:
                loss = loss + self.sub_weight * sum(bce(t * H[:, j], S[:, j]) for j in range(4)) / 4
            loss = loss + self.l2 * sum((self._w(v) ** 2).sum() for n, v in P.items() if n.startswith("a"))
            loss.backward()
            return loss

        for _ in range(3):
            opt.step(closure)
        self.P = {k: v.detach() for k, v in P.items()}
        return self

    def predict(self, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """P^rt, T and the four H_k (one column per subtype) for every meme."""
        with torch.no_grad():
            m, t, H = self._forward(d, self.P)
        return m.numpy(), t.numpy(), H.numpy()

    def describe(self) -> dict:
        """Fitted input weights (on standardised logits) and the leak."""
        w = lambda a: self._w(a).tolist()  # noqa: E731
        out = {"leak": float(torch.sigmoid(self.P["leak"])) if self.leak else 0.0,
               "TargetsWomen": dict(zip(self.t_in, w(self.P["aT"]))), "TargetsWomen intercept": float(self.P["bT"])}
        for k in SUBTYPES:
            out[k] = dict(zip(self.h_in[k], w(self.P[f"a_{k}"])))
            out[f"{k} intercept"] = float(self.P[f"b_{k}"])
        return out

    # parameters as plain numbers, to apply a fitted model without refitting
    def to_dict(self) -> dict:
        return {"monotone": self.monotone, "leak_used": self.leak, "t_in": self.t_in, "h_in": self.h_in,
                "mu": self.mu.to_dict(), "sd": self.sd.to_dict(),
                "params": {k: v.tolist() for k, v in self.P.items()}}

    @classmethod
    def from_dict(cls, x: dict) -> "RuleNet":
        r = cls(monotone=x["monotone"], leak=x["leak_used"], t_in=x["t_in"], h_in=x["h_in"])
        r.mu, r.sd = pd.Series(x["mu"]), pd.Series(x["sd"])
        r.P = {k: torch.tensor(v, dtype=torch.float64) for k, v in x["params"].items()}
        return r
