"""Tables 1, 3 and 4 of the paper in LaTeX, from the results the other scripts write.

  python scripts/make_tables.py        -> work/tables/main.tex, evidence.tex, counterfactuals.tex

Needs work/results/mami_test.json (evaluate_mami.py), evidence_test.json (evidence.py) and counterfactuals.json
(evaluate_counterfactuals.py). Table 2 shows three validation memes and their RuleVeto outputs; those come from
work/results/mami_val900_per_meme.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args  # noqa: E402


def f3(x) -> str:
    return "--" if x is None else f"{x:.3f}"


def sg(x: float) -> str:
    return f"{x:+.3f}".replace("-", "$-$")


def ci(v) -> str:
    return f"[{sg(v[0])}, {sg(v[1])}]"


def table(name: str, caption: str, label: str, spec: str, body: list[str]) -> list[str]:
    return ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\scriptsize",
            "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *body, "\\bottomrule",
            "\\end{tabular}", "\\end{table}"]


def main_table(R: dict) -> list[str]:
    S, P, C = R["systems"], R["paired"], R["calibration"]["systems"]
    groups = [("VLM label and systems that change it",
               [("VLM label (Qwen3-VL-4B)", "VLM label"), ("Platt-scaled VLM", "Platt-scaled VLM"),
                ("RuleRevise", "RuleRevise"), ("\\textbf{RuleVeto}", "RuleVeto")]),
              ("The VLM asked again, without rules",
               [("Self-check: is its label correct?", "Self-check"),
                ("Self-re-ask: shown its 16 answers first", "Self-re-ask")]),
              ("Ablation: RuleVeto's gate with other evidence in place of $P^{\\mathrm{rt}}_m$",
               [("Confidence only (no answers)", "Gate: confidence only"),
                ("Flat LR on the 18 answers (no rules)", "Gate: flat LR")])]
    delta = {"Platt-scaled VLM", "RuleRevise", "RuleVeto", "Self-check", "Self-re-ask", "Gate: confidence only"}
    rows = []
    for title, g in groups:
        for name, k in g:
            if k not in S:
                continue
            s = S[k]
            d = (f"{sg(s['macro-F1'] - S['VLM label']['macro-F1'])} {ci(P[f'{k} minus VLM label']['macro-F1']['95%'])}"
                 if k in delta else "--")
            rows.append((title, name, {"chg": s["changed"], "fp": s["FP"], "fn": s["FN"], "f1": s["macro-F1"], "dlt": d,
                                       "aurc": s["AURC"], "auroc": s["AUROC"], "ll": s["log-loss"],
                                       "ece": C[k]["ECE"] if k in C else None}))
    lower = {"aurc", "ll", "ece"}
    best = {}
    for c in ("f1", "aurc", "auroc", "ll", "ece"):
        vals = [round(r[c], 3) for _, _, r in rows if r[c] is not None]
        best[c] = min(vals) if c in lower else max(vals)
    body = ["System & Chg. & FP & FN & Macro-F1 & $\\Delta$ macro-F1 [95\\%] & AURC & AUROC & Log-loss & ECE \\\\"]
    title0 = None
    for title, name, r in rows:
        if title != title0:
            body += ["\\midrule", f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
            title0 = title
        cells = [str(r["chg"]), str(r["fp"]), str(r["fn"])]
        for c in ("f1", "dlt", "aurc", "auroc", "ll", "ece"):
            if c == "dlt":
                cells.append(r[c])
            else:
                s = f3(r[c])
                cells.append(f"\\textbf{{{s}}}" if r[c] is not None and round(r[c], 3) == best[c] else s)
        body.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
    n = R["n"]
    caption = ("RuleVeto improves on the VLM label, but a Platt-scaled VLM gets most of the gain and is better "
               "calibrated; asking the VLM again does not help. Scores on the 1{,}000 MAMI test memes. Chg.: labels "
               "changed. FP, FN: false positives and negatives among 500 misogynous and 500 other memes. "
               "$\\Delta$ macro-F1: macro-F1 minus the VLM label's, with its 95\\% bootstrap interval. AURC: lower is "
               "better. Self-check: AUROC and log-loss of the probability that the label is correct. Bold: best score "
               "per measure, and RuleVeto; --: not computed.") if n == 1000 else f"Scores on {n} memes."
    return table("main", caption, "tab:main", "@{}l c c c c c c c c c@{}", body)


def evidence_table(R: dict) -> list[str]:
    dep = R["RuleCheck on the decided memes"]
    gain = R.get("strict abstention, gold memes", {})
    alone = R.get("rules alone, gold memes", {})

    def g(k):
        return f"{sg(gain[k]['gain'])} {ci(gain[k]['gain 95%'])}" if k in gain else "--"
    rows = [("Qwen3-VL (self)", f"{dep['VLM label, VLM predicates']['share decided']:.3f}",
             f3(dep["VLM label, VLM predicates"]["phi"]), f3(dep["VLM label, VLM predicates"]["P(rules wrong | label right)"]),
             g("VLM predicates")),
            ("InternVL3.5", f"{dep['VLM label, InternVL predicates']['share decided']:.3f}",
             f3(dep["VLM label, InternVL predicates"]["phi"]),
             f3(dep["VLM label, InternVL predicates"]["P(rules wrong | label right)"]), g("InternVL predicates"))]
    if "gold predicates" in alone:
        rows.append(("Annotators", f"{alone['gold predicates']['share decided']:.3f}", "--", "--", g("gold predicates")))
    body = ["Predicates from & Dec. & $\\phi$ & Contr. & Gain [95\\%] \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows]
    caption = ("Fixed rules help only with accurate evidence that does not share the label's errors. RuleCheck checks "
               "the VLM label of the MAMI test memes with predicates from three sources. Dec.: share of memes the "
               "rules decide (annotators: of the 150 gold memes). $\\phi$: correlation of the label's errors with the "
               "rule conclusion's errors. Contr.: share of correct labels the rules contradict. $\\phi$ and Contr. use "
               "the decided memes. Gain: $G$ of strict abstention over confidence on the 150 gold memes, with its 95\\% "
               "bootstrap interval. --: not computed.")
    return table("evidence", caption, "tab:evidence", "@{}l c c c c@{}", body)


def cf_table(R: dict) -> list[str]:
    S, B = R["systems"], R["bootstrap over source memes"]["RuleVeto minus VLM label"]
    by = R["expected label by category"]
    n = {k: sum(v.values()) for k, v in by.items()}
    cols = ["accuracy", "balanced accuracy", "macro-F1", "FB", "preserving: consistency", "changing: accuracy",
            "changing, neutralising: accuracy", "changing, reversal: accuracy", "changing, target swap: accuracy"]
    body = [" & \\multicolumn{4}{c}{Edited memes} & & \\multicolumn{4}{c}{Meaning-changing: expected label} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(l){7-10}",
            "System & Acc. & Bal. & F1 & Fix/brk. & Cons. & All & Neutr. & Rev. & Swap \\\\", "\\midrule"]
    for name, k in [("VLM label", "VLM label"), ("RuleRevise", "RuleRevise"), ("\\textbf{RuleVeto}", "RuleVeto")]:
        r = S[k]
        cells = [("--" if k == "VLM label" else f"{r['fixes']}/{r['breaks']}") if c == "FB" else f3(r[c]) for c in cols]
        body.append(f"{name} & " + " & ".join(cells) + " \\\\")
    body += ["\\midrule",
             "RuleVeto $-$ VLM & " + " & ".join("--" if c == "FB" else sg(B[c]["difference"]) for c in cols) + " \\\\",
             " & " + " & ".join("" if c == "FB" else "{\\scriptsize\\shortstack{[" + sg(B[c]["95%"][0]) + ",\\\\"
                                + sg(B[c]["95%"][1]) + "]}}" for c in cols) + " \\\\"]
    rv = S["RuleVeto"]
    pres = n["preserving"]
    caption = (f"RuleVeto fixes {rv['fixes']} edited memes and breaks {rv['breaks']}, but barely moves balanced "
               f"accuracy. Answering no to every meme scores accuracy {f3(S['always not misogynous']['accuracy'])}. "
               f"The {R['pairs with an expected label']} validated counterfactual pairs from {R['their source memes ']} "
               "source memes. Edited memes: accuracy (Acc.), balanced accuracy (Bal.), macro-F1 (F1) and labels "
               "fixed/broken relative to the VLM label (Fix/brk.). Cons.: share of the "
               f"{pres} meaning-preserving pairs whose two memes get the same label. Meaning-changing "
               f"({R['pairs with an expected label'] - pres} pairs): accuracy on the edited meme, overall (All) and for "
               f"neutralising (Neutr., {n['neutralising']}), stereotype reversal (Rev., {n['reversal']}) and target "
               f"swap (Swap, {n['target swap']}) edits. Bold: RuleVeto. Last row: RuleVeto minus the VLM label, with "
               "95\\% intervals from a bootstrap over source memes.")
    return table("counterfactuals", caption, "tab:cf", "@{}l c c c c c c c c c@{}", body)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    a = ap.parse_args()
    res, out = a.work / "results", a.work / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, src, fn in [("main", "mami_test.json", main_table), ("evidence", "evidence_test.json", evidence_table),
                          ("counterfactuals", "counterfactuals.json", cf_table)]:
        p = res / src
        if not p.exists():
            print(f"no {p}: {name}.tex left out")
            continue
        (out / f"{name}.tex").write_text("\n".join(fn(json.loads(p.read_text(encoding="utf-8")))) + "\n",
                                         encoding="utf-8")
        print(f"wrote {out / f'{name}.tex'}")


if __name__ == "__main__":
    main()
