"""Table 3 and RQ3: RuleCheck checks the VLM label with predicates from three sources.

  python scripts/evidence.py                      -> work/results/evidence_test.json
  python scripts/evidence.py --memes val900       -> work/results/evidence_val900.json

Sources of the predicates: the VLM itself (Qwen3-VL), a second VLM (InternVL3.5, same questions) and, on the 150 gold
memes, the annotators. Nothing is fitted. For each source, on the memes the rules decide: how often the rule
conclusion is wrong where the label is wrong and where it is right, and the correlation phi of the two errors; and
the gain of strict abstention (keep a label only if the rules support it) over abstention by confidence.

Reads work/answers/qwen_<memes>.csv and internvl_<memes>.csv, and data/gold_predicates.jsonl for the gold memes.
Memes are taken in the order of their sample_id.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, answers_path, memes, read_answers, results_path  # noqa: E402
from ruleveto.evaluation import abstention_gain, dependence, macro_f1  # noqa: E402
from ruleveto.gold import read_gold  # noqa: E402
from ruleveto.rules import NO, YES, facts_from_answers, facts_from_gold, reason, rulecheck, statuses_from_facts  # noqa: E402


def with_label_of(other: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """`other`'s predicate answers with the misogyny answer (the label) of d."""
    c = other.copy()
    c["p_misogynous"], c["mass_misogynous"] = d.p_misogynous.to_numpy(), d.mass_misogynous.to_numpy()
    return c


def rules_wrong(st: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dec = st.symbolic.isin([YES, NO]).to_numpy()
    return dec, dec & ((st.symbolic == YES).astype(int).to_numpy() != y)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("--memes", default="test", choices=["test", "val900"])
    a = ap.parse_args()
    src = "val" if a.memes == "val900" else a.memes
    rows = memes(a.work, a.memes)
    dq = read_answers(answers_path(a.work, f"qwen_{src}"), rows)
    di = read_answers(answers_path(a.work, f"internvl_{src}"), rows)
    ids = sorted(dq.sample_id)
    dq = dq.set_index("sample_id").loc[ids].reset_index()
    di = di.set_index("sample_id").loc[ids].reset_index()
    dc = with_label_of(di, dq)                      # the VLM's label with InternVL's predicates
    y = dq.misogynous.to_numpy()
    label_wrong = (dq.p_misogynous.to_numpy() >= .5).astype(int) != y
    st_q, st_c = rulecheck(dq), rulecheck(dc)
    R = {"memes": a.memes, "n": len(dq), "VLM label errors": int(label_wrong.sum()),
         "RuleCheck on the decided memes": {
             "VLM label, VLM predicates": dependence(label_wrong, *rules_wrong(st_q, y)),
             "VLM label, InternVL predicates": dependence(label_wrong, *rules_wrong(st_c, y)),
             "InternVL label, InternVL predicates": dependence(
                 (di.p_misogynous.to_numpy() >= .5).astype(int) != y, *rules_wrong(rulecheck(di), y))},
         "strict abstention, all memes": {
             "VLM predicates": abstention_gain(dq, (st_q.status != "supported").to_numpy()),
             "InternVL predicates": abstention_gain(dq, (st_c.status != "supported").to_numpy())}}

    gold_file = a.data / "gold_predicates.jsonl"
    if a.memes == "test" and gold_file.exists():
        G = read_gold(gold_file)
        gi = dq.sample_id.isin(G.sample_id).to_numpy()
        d150, c150 = dq[gi].reset_index(drop=True), dc[gi].reset_index(drop=True)
        G = G.set_index("sample_id").loc[d150.sample_id].reset_index()
        lab = (d150.p_misogynous.to_numpy() >= .5).astype(int)
        facts = {"VLM predicates": [facts_from_answers(r) for _, r in d150.iterrows()],
                 "InternVL predicates": [facts_from_answers(r) for _, r in c150.iterrows()],
                 "gold predicates": [facts_from_gold(r) for _, r in G.iterrows()]}
        # strict abstention on the gold memes; the answer-mass check is left out so all three sources are alike
        R["strict abstention, gold memes"] = {k: abstention_gain(d150, (statuses_from_facts(lab, f) != "supported")
                                                                 .to_numpy()) for k, f in facts.items()}
        # the rules alone, on the gold memes they decide (VLM predicates with the answer-mass check)
        y150 = d150.misogynous.to_numpy()
        concl = {"VLM predicates": st_q.symbolic[gi].to_numpy(),
                 "gold predicates": np.array([reason(f).misogynous for f in facts["gold predicates"]])}
        R["rules alone, gold memes"] = {}
        for k, sym in concl.items():
            dec = np.isin(sym, [YES, NO])
            R["rules alone, gold memes"][k] = {"share decided": float(dec.mean()),
                                               "macro-F1 against the MAMI label": macro_f1(y150[dec],
                                                                                          (sym[dec] == YES).astype(int))}
    elif a.memes == "test":
        print(f"no {gold_file}: the gold rows are left out")

    out = results_path(a.work, f"evidence_{a.memes}")
    out.write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")
    for k, v in R["RuleCheck on the decided memes"].items():
        print(f"{k:38s} decided {v['memes decided']}  phi {v['phi']:.3f} [{v['phi 95%'][0]:.3f}, {v['phi 95%'][1]:.3f}]")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
