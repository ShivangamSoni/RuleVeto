"""Table 4 and RQ4: the systems on counterfactual pairs of validation memes.

  python scripts/evaluate_counterfactuals.py      -> work/results/counterfactuals.json, ..._per_pair.csv

Inputs
  data/counterfactual_pairs.csv   one row per validated pair: cf_id, source_id (the validation meme), kind, category
                                  (preserving, neutralising, reversal or target swap), expected (the label the
                                  validators expect for the edited meme; for meaning-preserving edits the source
                                  meme's MAMI label; empty where they could not decide) and text (the edited
                                  transcript)
  work/answers/qwen_counterfactuals.csv
                                  the VLM's answers with the text erased from the picture and the transcript in the
                                  prompt (template "erased"), for every edited meme (row cf_id) and every source meme
                                  with its own transcript (row <source_id>__orig); see scripts/build_counterfactuals.py
All systems are fitted on the 9,000 training memes. Pairs whose expected label is undecided are left out. Intervals
come from a bootstrap over source memes (all pairs of a drawn source meme enter together).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, answers_path, memes, read_answers, read_splits, results_path  # noqa: E402
from ruleveto.evaluation import N_BOOT, SEED, ci, macro_f1  # noqa: E402
from ruleveto.systems import RuleRevise, RuleVeto, vlm_label  # noqa: E402

CHANGING = ["neutralising", "reversal", "target swap"]


def measures(lc, lo, exp, gold_o, cats, i=None) -> dict:
    """lc, lo: a system's labels of the edited and the source memes; exp: expected labels; gold_o: the source
    memes' MAMI labels; cats: categories. On pairs i (all if None)."""
    i = np.arange(len(exp)) if i is None else i
    lc, lo, exp, gold_o, cats = lc[i], lo[i], exp[i], gold_o[i], cats[i]
    pres, chg = cats == "preserving", cats != "preserving"
    acc = {c: float((lc[exp == c] == c).mean()) if (exp == c).any() else np.nan for c in (0, 1)}
    r = {"accuracy": float((lc == exp).mean()), "accuracy, expected not misogynous": acc[0],
         "accuracy, expected misogynous": acc[1],
         "balanced accuracy": float(np.mean([acc[0], acc[1]])) if not np.isnan([acc[0], acc[1]]).any() else np.nan,
         "macro-F1": macro_f1(exp, lc), "both right": float(((lc == exp) & (lo == gold_o)).mean()),
         "preserving: consistency": float((lc[pres] == lo[pres]).mean()) if pres.any() else np.nan,
         "preserving: accuracy": float((lc[pres] == exp[pres]).mean()) if pres.any() else np.nan,
         "changing: accuracy": float((lc[chg] == exp[chg]).mean()) if chg.any() else np.nan}
    for c in CHANGING:
        k = cats == c
        r[f"changing, {c}: accuracy"] = float((lc[k] == exp[k]).mean()) if k.any() else np.nan
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    a = ap.parse_args()
    tr = read_answers(answers_path(a.work, "qwen_train"), memes(a.work, "train"))
    rv, rr = RuleVeto(tr), RuleRevise(tr)
    allp = pd.read_csv(a.data / "counterfactual_pairs.csv", dtype={"expected": "Int64"}, keep_default_na=True)
    cf = allp[allp.expected.notna()].reset_index(drop=True)
    src = cf.source_id.to_numpy()
    gold = read_splits(a.work).set_index("sample_id").misogynous
    ans = pd.read_csv(answers_path(a.work, "qwen_counterfactuals")).drop_duplicates("sample_id", keep="last")
    ans = ans.set_index("sample_id")
    edited = ans.loc[cf.cf_id].reset_index()
    source = ans.loc[cf.source_id + "__orig"].reset_index()
    exp = cf.expected.to_numpy().astype(int)
    gold_o = gold.loc[cf.source_id].to_numpy().astype(int)
    cats = cf.category.to_numpy()
    n = len(cf)

    def both(fn):
        return fn(edited)["label"], fn(source)["label"]
    L = {"always not misogynous": (np.zeros(n, int), np.zeros(n, int)),
         "always misogynous": (np.ones(n, int), np.ones(n, int)),
         "VLM label": both(vlm_label), "RuleRevise": both(rr.system), "RuleVeto": both(rv.system),
         "Gate: confidence only": both(lambda f: rv.system(f, "none")),
         "Gate: flat LR": both(lambda f: rv.system(f, "flat"))}
    R = {"pairs": int(len(allp)), "their source memes": int(allp.source_id.nunique()),
         "pairs by category": allp.category.value_counts().to_dict(),
         "pairs left out (expected label undecided)": int(allp.expected.isna().sum()),
         "pairs with an expected label": n, "their source memes ": int(len(set(src))),
         "expected label by category": pd.crosstab(cf.category, exp).to_dict("index"),
         "expected misogynous": int(exp.sum()), "expected not misogynous": int((exp == 0).sum()),
         "systems": {}, "bootstrap over source memes": {}}
    lab = L["VLM label"][0]
    for nm, (lc, lo) in L.items():
        r = measures(lc, lo, exp, gold_o, cats)
        r.update({"changed": int((lc != lab).sum()), "fixes": int(((lab != exp) & (lc == exp)).sum()),
                  "breaks": int(((lab == exp) & (lc != exp)).sum())})
        R["systems"][nm] = r
    groups = {s: np.flatnonzero(src == s) for s in np.unique(src)}
    keys = list(groups)
    rng = np.random.default_rng(SEED)
    idx = [np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(N_BOOT)]
    B = {nm: pd.DataFrame([measures(lc, lo, exp, gold_o, cats, i) for i in idx]) for nm, (lc, lo) in L.items()}
    meas = list(B["RuleVeto"].columns)

    def interval(v):
        v = np.asarray(v, dtype=float)
        return ci(v[~np.isnan(v)])
    R["bootstrap over source memes"]["levels, 95%"] = {nm: {m: interval(B[nm][m]) for m in meas} for nm in L}
    for other in [x for x in L if x != "RuleVeto"]:
        dd = B["RuleVeto"] - B[other]
        R["bootstrap over source memes"][f"RuleVeto minus {other}"] = {
            m: {"difference": R["systems"]["RuleVeto"][m] - R["systems"][other][m], "95%": interval(dd[m])}
            for m in meas}
    out = results_path(a.work, "counterfactuals")
    out.write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")
    pd.DataFrame({"cf_id": cf.cf_id, "source_id": cf.source_id, "category": cats, "expected": exp,
                  "source MAMI label": gold_o, "p, source": source.p_misogynous, "p, edited": edited.p_misogynous,
                  **{f"{nm}, edited": lc for nm, (lc, _) in L.items() if not nm.startswith("always")}}) \
        .to_csv(out.with_name("counterfactuals_per_pair.csv"), index=False)
    for nm, r in R["systems"].items():
        print(f"{nm:24s} accuracy {r['accuracy']:.3f}  balanced {r['balanced accuracy']:.3f}  "
              f"fixes {r['fixes']}  breaks {r['breaks']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
