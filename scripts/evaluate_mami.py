"""Table 1 and the MAMI results of RQ1-RQ3: every system fitted on the 9,000 training memes and scored on the test
memes (or on the 900 validation memes).

  python scripts/evaluate_mami.py                 -> work/results/mami_test.json, work/results/mami_test_per_meme.csv
  python scripts/evaluate_mami.py --memes val900  -> work/results/mami_val900.json, ..._per_meme.csv

Reads work/answers/qwen_train.csv and qwen_<test|val>.csv. Optional inputs, used when present:
  work/answers/qwen_<memes>_textonly.csv     answers given without the picture (RuleVeto's text-only ablation)
  work/answers/qwen_<memes>_selfcheck.csv    the self-check (scripts/ask_again.py)
  work/answers/qwen_<memes>_selfreask.csv    the self-re-ask
  data/gold_predicates.jsonl                 the gold predicates of the 150 gold test memes

The per-meme file holds, for every meme, the VLM's score and label, RuleVeto's gate probability g (that the VLM's
label is wrong), final label, probability w that it is wrong, P^rt, T and H_k, the rule a kept positive label cites,
and the meme's place among the VLM's positive labels when they are sorted most doubtful first, by g and by confidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import (SUBTYPES, add_path_args, answers_path, memes, read_answers,  # noqa: E402
                           results_path)
from ruleveto.evaluation import (N_BOOT, SEED, add_aurc_differences, calibration, ci,  # noqa: E402
                                 classification, paired, predicates_against_gold)
from ruleveto.gold import read_gold  # noqa: E402
from ruleveto.rulenet import RuleNet  # noqa: E402
from ruleveto.rules import RULES, YES, facts_from_answers, reason, rulecheck  # noqa: E402
from ruleveto.systems import (Platt, RuleRevise, RuleVeto, another_memes_answers, probability_system,  # noqa: E402
                              self_check_system, vlm_label, with_predicate_answers)

VLM, PLATT, RR, RV = "VLM label", "Platt-scaled VLM", "RuleRevise", "RuleVeto"
G_NONE, G_FLAT = "Gate: confidence only", "Gate: flat LR"
SHUF, TEXT, LEAK0 = "RuleVeto, another meme's answers", "RuleVeto, answers without the picture", "RuleVeto, leak 0"
SC, SR = "Self-check", "Self-re-ask"
GOLD_OF = {"T": "TargetsWomen", "shaming": "ShamesWomen", "stereotype": "StereotypeEndorsed",
           "objectification": "ObjectifiesWomen", "violence": "ThreatensViolence"}


def recall_by_subtype(d: pd.DataFrame, S: dict, names: list[str]) -> dict:
    """Recall of every system on the misogynous memes of each MAMI subtype, and the subtypes of the true positives
    RuleVeto vetoes."""
    y, lab = d.misogynous.to_numpy(), S[VLM]["label"]
    R = {}
    for s in ["violence", "shaming", "stereotype", "objectification"]:
        m = d[s].to_numpy() == 1
        R[s] = {"memes": int(m.sum()), **{f"recall, {k}": float(S[k]["label"][m].mean()) for k in names}}
    vtp = (lab == 1) & (S[RV]["label"] == 0) & (y == 1)
    R["true positives RuleVeto vetoes"] = {"memes": int(vtp.sum()),
                                           **{f"with {s}": int((vtp & (d[s].to_numpy() == 1)).sum()) for s in SUBTYPES}}
    return R


def explanations(d: pd.DataFrame, G: pd.DataFrame, rc_status: pd.Series, rv_label: np.ndarray,
                 rn: RuleNet) -> dict:
    """How often the gold predicates confirm the rule a label cites, on the gold memes.

    RuleCheck: for each positive label it supports, the share of the fired rules' premises the annotators mark yes,
    and whether some fired rule is fully confirmed. RuleVeto: for each positive label it keeps, whether TargetsWomen
    and the harm with the largest T H_k (the cited rule) are confirmed. Bootstrap intervals over memes."""
    body = {r["id"]: r["body"] for r in RULES}
    lab = (d.p_misogynous.to_numpy() >= .5).astype(int)
    rc_prem, rc_rule = [], []
    for i, (_, r) in enumerate(d.iterrows()):
        if lab[i] == 1 and rc_status.iloc[i] == "supported":
            fired = reason(facts_from_answers(r)).fired
            prem = list(dict.fromkeys(q for f in fired for q in body[f]))
            g = G.iloc[i]
            rc_prem.append(np.mean([g[q] == YES for q in prem]))
            rc_rule.append(any(all(g[q] == YES for q in body[f]) for f in fired))
    _, T, H = rn.predict(d)
    TH = T[:, None] * H
    t_ok, h_ok, both = [], [], []
    for i in np.where(rv_label == 1)[0]:
        g = G.iloc[i]
        t_ok.append(g["TargetsWomen"] == YES)
        h_ok.append(g[GOLD_OF[SUBTYPES[int(TH[i].argmax())]]] == YES)
        both.append(t_ok[-1] and h_ok[-1])
    rng = np.random.default_rng(SEED)

    def share(x):
        x = np.asarray(x, dtype=float)
        if not len(x):
            return {"memes": 0}
        b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
        return {"memes": int(len(x)), "share": float(x.mean()), "95%": ci(b)}
    return {"RuleCheck, supported positive labels: share of cited premises confirmed": share(rc_prem),
            "RuleCheck, supported positive labels: some fired rule fully confirmed": share(rc_rule),
            "RuleVeto, kept positive labels: TargetsWomen confirmed": share(t_ok),
            "RuleVeto, kept positive labels: the cited harm confirmed": share(h_ok),
            "RuleVeto, kept positive labels: the cited rule confirmed (both premises)": share(both)}


def per_meme(d: pd.DataFrame, S: dict, rv: RuleVeto) -> pd.DataFrame:
    P, T, H = rv.rn.predict(d)
    p = d.p_misogynous.to_numpy()
    k = S[RV]["label"] == 1
    harm = np.array([SUBTYPES[j] for j in (T[:, None] * H).argmax(1)])
    cited = np.where(k, np.char.add("TargetsWomen and the ", np.char.add(harm, " harm")), "")
    out = pd.DataFrame({"sample_id": d.sample_id, "MAMI label": d.misogynous, "p": p,
                        "VLM label": S[VLM]["label"], "g": S[RV]["pv"], "RuleVeto label": S[RV]["label"],
                        "w": S[RV]["key"], "P_rt": P, "T": T, **{f"H_{s}": H[:, j] for j, s in enumerate(SUBTYPES)},
                        "cited rule": cited})
    pos = p >= .5
    g = S[RV]["pv"]
    # most doubtful first: 1 + the number of positive labels more doubtful (ties share a place)
    out["doubt rank by g"] = np.where(pos, [1 + int((g[pos] > x).sum()) for x in g], 0)
    out["doubt rank by confidence"] = np.where(pos, [1 + int((p[pos] < x).sum()) for x in p], 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("--memes", default="test", choices=["test", "val900"])
    a = ap.parse_args()
    src = "val" if a.memes == "val900" else a.memes
    tr = read_answers(answers_path(a.work, "qwen_train"), memes(a.work, "train"))
    d = read_answers(answers_path(a.work, f"qwen_{src}"), memes(a.work, a.memes))
    rv, rr, pl = RuleVeto(tr), RuleRevise(tr), Platt(tr)
    S = {VLM: vlm_label(d), PLATT: pl.system(d), RR: rr.system(d), RV: rv.system(d)}
    extra = {k: answers_path(a.work, f"qwen_{a.memes}_{k}") for k in ("textonly", "selfcheck", "selfreask")}
    if extra["selfcheck"].exists():
        q = read_answers(extra["selfcheck"], d[["sample_id"]])
        S[SC] = self_check_system(d, q.p_correct.to_numpy())
    if extra["selfreask"].exists():
        q = read_answers(extra["selfreask"], d[["sample_id"]])
        S[SR] = probability_system(q.p_misogynous.to_numpy())
    S[G_NONE], S[G_FLAT] = rv.system(d, "none"), rv.system(d, "flat")
    S[SHUF] = rv.system(d, "rulenet", rv.evidence(another_memes_answers(d)))
    if extra["textonly"].exists():
        dt = with_predicate_answers(d, read_answers(extra["textonly"], memes(a.work, a.memes)))
        S[TEXT] = rv.system(d, "rulenet", rv.evidence(dt))
    rv0 = RuleVeto(tr, RuleNet(monotone=True, leak=False).fit(tr))
    S[LEAK0] = rv0.system(d)

    R = {"memes": a.memes, "n": len(d), "training memes": len(tr),
         "fits": {"RuleVeto": rv.info(), "Platt": pl.info(), "RuleRevise weights (b0, b1..b5)": rr.W.tolist()},
         "leak 0 gives RuleVeto's labels": bool(np.array_equal(S[LEAK0]["label"], S[RV]["label"]))}
    R["systems"] = classification(d, S, S[VLM]["label"])
    pairs = [(k, VLM) for k in S if k != VLM]
    pairs += [(RV, PLATT), (RV, G_NONE), (RV, G_FLAT), (RV, RR), (RV, SHUF), (RV, LEAK0)]
    if SR in S:
        pairs += [(RV, SR), (G_FLAT, SR), (RR, SR)]
    if TEXT in S:
        pairs += [(RV, TEXT)]
    R["paired"] = paired(d, S, pairs)
    add_aurc_differences(R["paired"], R["systems"])
    cal = [k for k in S if k != SC]
    R["calibration"] = calibration(d, {k: S[k] for k in cal},
                                   [(RV, PLATT), (RR, PLATT), (G_NONE, PLATT), (PLATT, VLM), (RV, VLM)])
    R["recall by subtype"] = recall_by_subtype(d, S, [VLM, PLATT, RR, RV, G_NONE])

    gold_file = a.data / "gold_predicates.jsonl"
    if a.memes == "test" and gold_file.exists():
        G = read_gold(gold_file)
        keep = d.sample_id.isin(G.sample_id).to_numpy()
        dg = d[keep].reset_index(drop=True)
        G = G.set_index("sample_id").loc[dg.sample_id].reset_index()
        _, T, H = rv.rn.predict(dg)
        R["predicates against the gold"] = predicates_against_gold(
            G, {"T": T, **{s: T * H[:, j] for j, s in enumerate(SUBTYPES)}}, dg)
        rc = rulecheck(d).status[keep].reset_index(drop=True)
        R["cited rules against the gold"] = explanations(dg, G, rc, S[RV]["label"][keep], rv.rn)
    elif a.memes == "test":
        print(f"no {gold_file}: the comparisons with the gold predicates are left out")

    out = results_path(a.work, f"mami_{a.memes}")
    out.write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")
    per_meme(d, S, rv).to_csv(out.with_name(f"mami_{a.memes}_per_meme.csv"), index=False)
    for k, r in R["systems"].items():
        print(f"{k:42s} macro-F1 {r['macro-F1']:.3f}  changed {r['changed']:4d}  AURC {r['AURC']:.3f}  "
              f"AUROC {r['AUROC']:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
