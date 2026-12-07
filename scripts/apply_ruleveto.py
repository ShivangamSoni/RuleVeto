"""Apply fitted RuleVeto to the VLM's answers for any memes; no labels or training data needed.

  python scripts/answer_questions.py --inputs my_memes.csv --name qwen_my_memes
  python scripts/apply_ruleveto.py work/answers/qwen_my_memes.csv          -> work/results/qwen_my_memes_ruleveto.csv

The output lists, per meme, the VLM label, the probability g that it is wrong, whether RuleVeto vetoes it, the final
label, the probability w that the final label is wrong (review the labels with the largest w first), RuleNet's P^rt,
T and H_k, and for a kept positive label the rule it cites. A vetoed label should go to a person, not be dropped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import KIT, add_path_args  # noqa: E402
from ruleveto.params import FittedRuleVeto  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--params", type=Path, default=KIT / "params" / "ruleveto_qwen3-vl-4b.json")
    a = ap.parse_args()
    d = pd.read_csv(a.answers).drop_duplicates("sample_id", keep="last").reset_index(drop=True)
    out = FittedRuleVeto(a.params).apply(d).sort_values("w", ascending=False)
    path = a.work / "results" / f"{a.answers.stem}_ruleveto.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"{len(out)} memes; {int(out['VLM label'].sum())} positive VLM labels, {int(out.vetoed.sum())} vetoed; "
          f"wrote {path}")


if __name__ == "__main__":
    main()
