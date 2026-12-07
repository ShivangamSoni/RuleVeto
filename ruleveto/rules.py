"""The five rules and RuleCheck, which applies them without learning in Kleene's three-valued logic.

    R1  Misogynous(m) :- TargetsWomen(m), StereotypeEndorsed(m).     [stereotype]
    R2  Misogynous(m) :- TargetsWomen(m), DerogatoryFraming(m).      [shaming]
    R3  Misogynous(m) :- TargetsWomen(m), ShamesWomen(m).            [shaming]
    R4  Misogynous(m) :- TargetsWomen(m), ObjectifiesWomen(m).       [objectification]
    R5  Misogynous(m) :- TargetsWomen(m), ThreatensViolence(m).      [violence]

MAMI gives every misogynous meme at least one subtype, and every subtype is about women, so the rules state necessary
conditions: a misogynous meme meets one of them. Observation predicates (what the picture shows) are never premises.

A fact is "yes", "no" or "unknown". A predicate is yes when its answer score is at least 0.7, no when it is at most
0.3 and unknown in between. A missing or uncertain premise makes a conclusion unknown, never false. StereotypeEndorsed
is read from the StereotypeClaim question, which asks whether the joke relies on the stereotype.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

YES, NO, UNK, NA = "yes", "no", "unknown", "not_applicable"
LO, HI = 0.3, 0.7

INTERPRETATION = ["TargetsWomen", "StereotypeEndorsed", "GeneralizesGender", "DerogatoryFraming", "ShamesWomen",
                  "ObjectifiesWomen", "ThreatensViolence", "CritiquesSexism"]
RULES = [
    {"id": "R1", "subtype": "stereotype", "body": ["TargetsWomen", "StereotypeEndorsed"]},
    {"id": "R2", "subtype": None, "body": ["TargetsWomen", "DerogatoryFraming"]},
    {"id": "R3", "subtype": "shaming", "body": ["TargetsWomen", "ShamesWomen"]},
    {"id": "R4", "subtype": "objectification", "body": ["TargetsWomen", "ObjectifiesWomen"]},
    {"id": "R5", "subtype": "violence", "body": ["TargetsWomen", "ThreatensViolence"]},
]
# The answers RuleCheck reads; a meme is checked only if the VLM answered each of them with Yes or No (mass >= 0.5).
CHECKED = ["TargetsWomen", "StereotypeClaim", "DerogatoryFraming", "ShamesWomen", "ObjectifiesWomen",
           "ThreatensViolence", "CritiquesSexism"]


# ----------------------------------------------------------------------------- three-valued logic
def and3(*v: str) -> str:
    return NO if NO in v else (UNK if UNK in v else YES)


def or3(*v: str) -> str:
    return YES if YES in v else (UNK if UNK in v else NO)


def discretize(p: float, lo: float = LO, hi: float = HI) -> str:
    return YES if p >= hi else (NO if p <= lo else UNK)


# ----------------------------------------------------------------------------- facts
def facts_from_answers(row) -> dict[str, str]:
    """A row of VLM answers (columns p_<predicate>) -> interpretation facts."""
    f = {k: discretize(row[f"p_{k}"]) for k in INTERPRETATION if k != "StereotypeEndorsed"}
    f["StereotypeEndorsed"] = discretize(row["p_StereotypeClaim"])
    return f


def facts_from_gold(row) -> dict[str, str]:
    """A row of gold predicates (gold.read_gold) -> interpretation facts. An unreadable meme has unknown facts."""
    f = {k: row[k] for k in INTERPRETATION}
    return {k: UNK for k in f} if row["readable"] == "no" else f


# ----------------------------------------------------------------------------- reasoning
@dataclass
class Conclusion:
    misogynous: str
    subtypes: dict[str, str]
    fired: list[str] = field(default_factory=list)                     # rules whose premises are all yes
    undetermined: dict[str, list[str]] = field(default_factory=dict)  # rule -> its unknown premises
    blocked: dict[str, list[str]] = field(default_factory=dict)       # rule -> its premises that are no


def reason(facts: dict[str, str]) -> Conclusion:
    vals, fired, und, blk, sub = [], [], {}, {}, {}
    for r in RULES:
        v = and3(*(facts.get(p, UNK) for p in r["body"]))
        vals.append(v)
        if r["subtype"]:
            sub.setdefault(r["subtype"], []).append(v)
        if v == YES:
            fired.append(r["id"])
        elif v == NO:
            blk[r["id"]] = [p for p in r["body"] if facts.get(p, UNK) == NO]
        else:
            und[r["id"]] = [p for p in r["body"] if facts.get(p, UNK) == UNK]
    return Conclusion(misogynous=or3(*vals), subtypes={s: or3(*v) for s, v in sub.items()},
                      fired=fired, undetermined=und, blocked=blk)


def check(label: int, concl: Conclusion, applicable: bool = True) -> dict:
    """RuleCheck's verdict on a label.

    supported       the rules reach the label's conclusion
    contradicted    the rules reach the opposite conclusion
    unknown         the rules cannot decide (some premise is unknown)
    not_applicable  the VLM did not answer the checked questions with Yes or No
    """
    if not applicable:
        return {"status": NA, "reason": "the answers could not be read"}
    sym = concl.misogynous
    if sym == UNK:
        return {"status": UNK, "reason": "; ".join(f"{r} needs {', '.join(p)}" for r, p in concl.undetermined.items())}
    if (sym == YES) == bool(label):
        why = f"rules {', '.join(concl.fired)} fired" if sym == YES else "no misogyny rule can fire"
        return {"status": "supported", "reason": why}
    if sym == YES:
        return {"status": "contradicted", "reason": f"rules {', '.join(concl.fired)} fired"}
    missing = sorted({p for ps in concl.blocked.values() for p in ps})
    return {"status": "contradicted", "reason": f"no misogyny rule can fire: {', '.join(missing)} = no"}


def rulecheck(d: pd.DataFrame, label: np.ndarray | None = None) -> pd.DataFrame:
    """Status and rule conclusion for every meme of an answer frame; `label` defaults to the VLM label."""
    lab = (d.p_misogynous.to_numpy() >= .5).astype(int) if label is None else label
    st, sym = [], []
    for i, (_, r) in enumerate(d.iterrows()):
        applicable = min(r[f"mass_{k}"] for k in CHECKED) >= 0.5
        c = reason(facts_from_answers(r))
        st.append(check(int(lab[i]), c, applicable)["status"])
        sym.append(c.misogynous)
    return pd.DataFrame({"status": st, "symbolic": sym}, index=d.index)


def statuses_from_facts(labels: np.ndarray, facts: list[dict]) -> pd.Series:
    """RuleCheck on given facts (for example gold predicates), without the answer-mass check."""
    return pd.Series([check(int(y), reason(f))["status"] for y, f in zip(labels, facts)])
