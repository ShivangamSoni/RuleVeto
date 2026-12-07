"""Measures and the paired bootstrap.

All systems are scored on the same memes, so every comparison is paired: a resample of memes (with replacement)
scores both systems, and the 95% interval is the 2.5th to 97.5th percentile of the resampled differences over 2,000
resamples (seed 42). A p-value is twice the smaller share of resampled differences on either side of zero, at least
1/2,000; Holm's method corrects a family of p-values.

AURC, the area under the risk-coverage curve, is the mean error rate of the kept memes over all abstention levels when
memes are kept in order of their key (most trusted first). Ties in the key are broken at random: the point estimate is
the mean over 200 random tie-breaks (seed 7); inside a bootstrap resample, ties keep the resample's order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .systems import implied_probability

SEED = 42
N_BOOT = 2000
N_TIE = 200
MEASURES = ["macro-F1", "AURC", "AUROC", "log-loss"]


# ----------------------------------------------------------------------------- basic measures
def f1_bin(y: np.ndarray, yhat: np.ndarray) -> float:
    tp = np.sum((y == 1) & (yhat == 1))
    fp, fn = np.sum((y == 0) & (yhat == 1)), np.sum((y == 1) & (yhat == 0))
    return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0


def macro_f1(y: np.ndarray, yhat: np.ndarray) -> float:
    return (f1_bin(y, yhat) + f1_bin(1 - y, 1 - yhat)) / 2


def prf(gold_yes: np.ndarray, pred_yes: np.ndarray) -> dict:
    """Precision, recall and F1 of a yes/no prediction (NaN where undefined)."""
    tp = int((gold_yes & pred_yes).sum())
    p = tp / pred_yes.sum() if pred_yes.sum() else np.nan
    r = tp / gold_yes.sum() if gold_yes.sum() else np.nan
    f = 2 * tp / (gold_yes.sum() + pred_yes.sum()) if gold_yes.sum() + pred_yes.sum() else np.nan
    return {"precision": p, "recall": r, "f1": f}


def per_class(y: np.ndarray, yhat: np.ndarray) -> dict:
    out = {}
    for name, c in (("misogynous", 1), ("not misogynous", 0)):
        out[name] = {k: float(v) for k, v in prf(y == c, yhat == c).items()}
    return out


def log_loss(q: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def ece(q: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over `bins` equal-width bins."""
    e = np.clip(np.floor(q * bins).astype(int), 0, bins - 1)
    return float(sum((e == b).mean() * abs(y[e == b].mean() - q[e == b].mean()) for b in range(bins) if (e == b).any()))


def risk_at(order: np.ndarray, wrong: np.ndarray, coverage: float) -> float:
    """Error rate among the first `coverage` share of memes in `order`."""
    k = max(1, int(round(coverage * len(order))))
    return float(wrong[order[:k]].mean())


def aurc(order: np.ndarray, wrong: np.ndarray) -> float:
    k = np.arange(1, len(order) + 1)
    return float((np.cumsum(wrong[order]) / k).mean())


def order_by(key: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Memes in ascending key; ties in the order of `perm`."""
    return perm[np.argsort(key[perm], kind="stable")]


def ci(v, level: float = 95) -> list[float]:
    lo = (100 - level) / 2
    v = np.asarray(v, dtype=float)
    return [float(np.percentile(v, lo)), float(np.percentile(v, 100 - lo))]


def pvalue(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(min(1.0, max(2 * min((x <= 0).mean(), (x >= 0).mean()), 1 / len(x))))


def holm(p: list[float]) -> list[float]:
    m, o = len(p), np.argsort(p)
    adj, run = np.empty(m), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def resamples(n: int, seed: int = SEED, k: int = N_BOOT) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(k)]


# ----------------------------------------------------------------------------- systems
def classification(d: pd.DataFrame, systems: dict, base: np.ndarray) -> dict:
    """Macro-F1, per-class scores, FP, FN, labels changed (against `base`, the VLM label), AURC, and AUROC and
    log-loss of the implied probability of misogyny, for every system."""
    y = d.misogynous.to_numpy()
    n = len(d)
    rng = np.random.default_rng(7)
    perms = [rng.permutation(n) for _ in range(N_TIE)]
    R = {}
    for k, s in systems.items():
        w = (s["label"] != y).astype(float)
        q = np.clip(implied_probability(s), 1e-6, 1 - 1e-6)
        R[k] = {"macro-F1": macro_f1(y, s["label"]), "per class": per_class(y, s["label"]),
                "FP": int(((s["label"] == 1) & (y == 0)).sum()), "FN": int(((s["label"] == 0) & (y == 1)).sum()),
                "changed": int((s["label"] != base).sum()),
                "vetoed": int(((base == 1) & (s["label"] == 0)).sum()),
                "turned positive": int(((base == 0) & (s["label"] == 1)).sum()),
                "fixed": int(((s["label"] != base) & (s["label"] == y)).sum()),
                "broken": int(((s["label"] != base) & (base == y)).sum()),
                "accuracy": float((s["label"] == y).mean()),
                "AURC": float(np.mean([aurc(order_by(s["key"], q_), w) for q_ in perms])),
                "AUROC": float(roc_auc_score(y, q)), "log-loss": log_loss(q, y)}
    return R


def paired(d: pd.DataFrame, systems: dict, pairs: list[tuple[str, str]]) -> dict:
    """Paired bootstrap of a minus b for macro-F1, AURC, AUROC and log-loss, with 95% intervals and p-values."""
    y, n = d.misogynous.to_numpy(), len(d)
    Q = {k: np.clip(implied_probability(s), 1e-6, 1 - 1e-6) for k, s in systems.items()}
    W = {k: (s["label"] != y).astype(float) for k, s in systems.items()}

    def measures(k, i):
        s, yi, qi = systems[k], y[i], Q[k][i]
        return np.array([macro_f1(yi, s["label"][i]), aurc(order_by(s["key"][i], np.arange(n)), W[k][i]),
                         roc_auc_score(yi, qi), log_loss(qi, yi)])

    def point(k):
        return np.array([macro_f1(y, systems[k]["label"]), np.nan, roc_auc_score(y, Q[k]), log_loss(Q[k], y)])

    v = {pr: [] for pr in pairs}
    for i in resamples(n):
        cache = {}
        for a, b in pairs:
            for k in (a, b):
                if k not in cache:
                    cache[k] = measures(k, i)
            v[(a, b)].append(cache[a] - cache[b])
    out = {}
    for (a, b), x in v.items():
        x = np.array(x)
        pt = point(a) - point(b)
        out[f"{a} minus {b}"] = {m: {"difference": None if np.isnan(pt[j]) else float(pt[j]), "95%": ci(x[:, j]),
                                     "p": pvalue(x[:, j])} for j, m in enumerate(MEASURES)}
    return out


def add_aurc_differences(P: dict, C: dict) -> None:
    """Fill the AURC point differences of paired() from the tie-averaged AURCs of classification()."""
    for k, r in P.items():
        a, b = k.split(" minus ")
        r["AURC"]["difference"] = C[a]["AURC"] - C[b]["AURC"]


def calibration(d: pd.DataFrame, systems: dict, pairs: list[tuple[str, str]] = ()) -> dict:
    """ECE (ten equal-width bins), Brier score and log-loss of the implied probability of misogyny, with 95% intervals,
    and paired differences."""
    y, n = d.misogynous.to_numpy(), len(d)
    Q = {k: np.clip(implied_probability(s), 1e-6, 1 - 1e-6) for k, s in systems.items()}
    idx = resamples(n)

    def m3(q, yy):
        return np.array([ece(q, yy), np.mean((q - yy) ** 2), log_loss(q, yy)])
    names = ("ECE", "Brier", "log-loss")
    R = {"systems": {}, "paired": {}}
    for k in systems:
        b = np.array([m3(Q[k][i], y[i]) for i in idx])
        pt = m3(Q[k], y)
        R["systems"][k] = {nm: float(pt[j]) for j, nm in enumerate(names)}
        R["systems"][k].update({f"{nm} 95%": ci(b[:, j]) for j, nm in enumerate(names)})
    for a, b_ in pairs:
        x = np.array([m3(Q[a][i], y[i]) - m3(Q[b_][i], y[i]) for i in idx])
        pt = m3(Q[a], y) - m3(Q[b_], y)
        R["paired"][f"{a} minus {b_}"] = {nm: {"difference": float(pt[j]), "95%": ci(x[:, j])}
                                          for j, nm in enumerate(names)}
    return R


# ----------------------------------------------------------------------------- abstention by RuleCheck
def abstention_gain(d: pd.DataFrame, flag: np.ndarray) -> dict:
    """Keep the memes not flagged, and compare their error rate with keeping as many memes by the VLM's confidence:
    G = R_conf(n) - R_policy(n), with a bootstrap interval (resamples where every meme is flagged are skipped)."""
    y, p = d.misogynous.to_numpy(), d.p_misogynous.to_numpy()
    wrong = ((p >= .5).astype(int) != y).astype(float)
    kept = ~flag
    conf = risk_at(np.argsort(-np.abs(p - .5), kind="stable"), wrong, kept.mean())
    r = {"coverage": float(kept.mean()), "error kept": float(wrong[kept].mean()) if kept.any() else np.nan,
         "error, confidence at the same coverage": conf,
         "gain": conf - float(wrong[kept].mean()) if kept.any() else np.nan}
    if flag.any() and kept.any():
        rng = np.random.default_rng(SEED)
        g = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(wrong), len(wrong))
            w, f = wrong[i], flag[i]
            if f.all():
                continue
            o = np.argsort(-np.abs(p[i] - 0.5), kind="stable")
            g.append(w[o[:(~f).sum()]].mean() - w[~f].mean())
        r["gain 95%"] = ci(g)
    return r


def dependence(label_wrong: np.ndarray, decided: np.ndarray, rule_wrong: np.ndarray) -> dict:
    """On the memes the rules decide: how often the rule conclusion is wrong when the label is wrong and when it is
    right, the correlation phi of the two errors (with a bootstrap interval), and the share of label errors the rules
    contradict."""
    a, b = label_wrong[decided].astype(bool), rule_wrong[decided].astype(bool)

    def stats(a, b):
        pw = b[a].mean() if a.any() else np.nan
        pr = b[~a].mean() if (~a).any() else np.nan
        phi = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
        return pw, pr, phi

    pw, pr, phi = stats(a, b)
    rng = np.random.default_rng(SEED)
    bp = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(a), len(a))
        x = stats(a[i], b[i])
        if not np.isnan(x[2]):
            bp.append(x[2])
    return {"memes decided": int(decided.sum()), "share decided": float(decided.mean()),
            "label wrong": int(a.sum()), "rules wrong": int(b.sum()), "both wrong": int((a & b).sum()),
            "P(rules wrong | label wrong)": float(pw), "P(rules wrong | label right)": float(pr),
            "phi": float(phi), "phi 95%": ci(bp),
            "label errors the rules contradict": int((a & ~b).sum()),
            "share of label errors the rules contradict": float((a & ~b).sum() / a.sum()) if a.any() else np.nan}


# ----------------------------------------------------------------------------- predicates against the gold
GOLD_PREDICATES = {          # gold predicate -> (RuleNet output, VLM answer)
    "TargetsWomen": ("T", "TargetsWomen"), "ShamesWomen": ("shaming", "ShamesWomen"),
    "StereotypeEndorsed": ("stereotype", "StereotypeClaim"), "ObjectifiesWomen": ("objectification", "ObjectifiesWomen"),
    "ThreatensViolence": ("violence", "ThreatensViolence")}


def predicates_against_gold(G: pd.DataFrame, rulenet_values: dict, answers: pd.DataFrame) -> dict:
    """Pooled F1 of RuleNet's predicates (T and the products T H_k, at 0.5) and of the VLM's answers (at 0.5) against
    the gold predicates, on the memes whose gold value is yes or no, with a paired bootstrap of the difference.
    G and answers hold the same memes in the same order."""
    from .rules import NO, YES
    gys, a, b, mask = [], [], [], []
    for gp, (rk, vk) in GOLD_PREDICATES.items():
        gv = G[gp].to_numpy()
        kk = np.isin(gv, [YES, NO])
        gys.append(np.where(kk, gv == YES, False))
        a.append(rulenet_values[rk] >= .5)
        b.append(answers[f"p_{vk}"].to_numpy() >= .5)
        mask.append(kk)
    gy, ra, va, m = map(np.column_stack, (gys, a, b, mask))

    def f1(i=None, j=None):
        sel = (slice(None) if i is None else i, slice(None) if j is None else j)
        g_, r_, v_, m_ = gy[sel], ra[sel], va[sel], m[sel]
        return prf(g_[m_], r_[m_])["f1"], prf(g_[m_], v_[m_])["f1"]

    out = {"memes": int(len(G)), "pooled F1, RuleNet": f1()[0], "pooled F1, VLM answers": f1()[1],
           "pooled F1, always yes": float(2 * gy[m].mean() / (1 + gy[m].mean())), "per predicate": {}}
    rng = np.random.default_rng(SEED)
    B = {k: [] for k in ["pooled"] + list(GOLD_PREDICATES)}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(G), len(G))
        x = f1(i)
        if not np.isnan(x[0] - x[1]):
            B["pooled"].append(x[0] - x[1])
        for j, k in enumerate(GOLD_PREDICATES):
            x = f1(i, j)
            if not np.isnan(x[0] - x[1]):
                B[k].append(x[0] - x[1])
    r, v = f1()
    out["RuleNet minus VLM answers"] = {"difference": r - v, "95%": ci(B["pooled"])}
    for j, k in enumerate(GOLD_PREDICATES):
        r, v = f1(None, j)
        out["per predicate"][k] = {"gold yes": int(gy[m[:, j], j].sum()), "memes": int(m[:, j].sum()),
                                   "F1, RuleNet": r, "F1, VLM answers": v, "difference": r - v,
                                   "95%": ci(B[k])}
    return out
