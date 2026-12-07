"""Fit RuleVeto on the training memes' answers and save its parameters.

  python scripts/fit_ruleveto.py      -> params/ruleveto_qwen3-vl-4b.json (work/answers/qwen_train.csv)

The parameters shipped in params/ were fitted this way on the VLM's answers for the 9,000 MAMI training memes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import KIT, add_path_args, answers_path, memes, read_answers  # noqa: E402
from ruleveto.params import save  # noqa: E402
from ruleveto.systems import RuleVeto  # noqa: E402
from ruleveto.vlm import MODELS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("--model", default="qwen", choices=list(MODELS))
    ap.add_argument("--answers", default="qwen_train", help="answer file of the training memes (in work/answers)")
    ap.add_argument("--out", type=Path, default=KIT / "params" / "ruleveto_qwen3-vl-4b.json")
    a = ap.parse_args()
    tr = read_answers(answers_path(a.work, a.answers), memes(a.work, "train"))
    rv = RuleVeto(tr)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(rv, a.out, {"VLM": MODELS[a.model][0], "revision": MODELS[a.model][1],
                     "fitted on": f"the VLM's answers for {len(tr)} MAMI training memes",
                     "prompt template": "default", "questions": "ruleveto/prompts.py"})
    print(f"leak {rv.rn.describe()['leak']:.2e}; wrote {a.out}")


if __name__ == "__main__":
    main()
