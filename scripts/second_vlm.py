"""RQ1: RuleVeto with a second VLM, InternVL3.5-4B, as both labeller and source of evidence.

  python scripts/second_vlm.py                    -> work/results/second_vlm_test.json
  python scripts/second_vlm.py --memes val900

InternVL answered the same 27 questions for a stratified sample of 3,000 training memes (scripts/answer_questions.py
--model internvl --memes train --sample 3000) and for the evaluation memes. RuleVeto and its two ablation gates are
fitted on those 3,000 memes. For comparison, the same systems are fitted on the VLM's (Qwen3-VL's) answers for the
same 3,000 memes and applied to its own answers.

Two Holm-corrected tests decide whether RuleVeto helps: its macro-F1 gain over the label and its AUROC gain over the
confidence-only gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, answers_path, memes, read_answers, results_path  # noqa: E402
from ruleveto.transfer import transfer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("--memes", default="test", choices=["test", "val900"])
    a = ap.parse_args()
    src = "val" if a.memes == "val900" else a.memes
    train = memes(a.work, "train")
    tri = read_answers(answers_path(a.work, "internvl_train3000"), train, n=3000)
    di = read_answers(answers_path(a.work, f"internvl_{src}"), memes(a.work, a.memes))
    trq = read_answers(answers_path(a.work, "qwen_train"), train)
    trq = trq[trq.sample_id.isin(set(tri.sample_id))].reset_index(drop=True)
    dq = read_answers(answers_path(a.work, f"qwen_{src}"), memes(a.work, a.memes))
    R = {"memes": a.memes, "InternVL as labeller and evidence": transfer(tri, di),
         "Qwen3-VL, fitted on the same 3,000 training memes": transfer(trq, dq)}
    out = results_path(a.work, f"second_vlm_{a.memes}")
    out.write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")
    for k, r in R.items():
        if isinstance(r, dict):
            s = r["systems"]
            print(f"{k}: label {s['VLM label']['macro-F1']:.3f}, RuleVeto {s['RuleVeto']['macro-F1']:.3f}, "
                  f"Holm p {[round(x['p (Holm)'], 4) for x in r['main tests (Holm)']]}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
