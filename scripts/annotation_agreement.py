"""Agreement between the two annotators of the gold memes.

  python scripts/annotation_agreement.py RECORDS_A.jsonl RECORDS_B.jsonl     -> work/results/annotation_agreement.json

Each file holds one annotator's records (protocols/annotation_guidelines.md; one JSON object per meme with
"readable", "depicts", "predicates" {name: {"value": ...}}, "image_text_relation" and "evidence_supports_misogyny").
Per field, on the memes both annotated: the share of identical answers and Cohen's kappa on the memes where both
answered yes or no.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, results_path  # noqa: E402
from ruleveto.gold import cohen_kappa, records  # noqa: E402
from ruleveto.prompts import INTERPRETATION_QUESTIONS, OBSERVATION_QUESTIONS  # noqa: E402

PREDICATES = list(INTERPRETATION_QUESTIONS)
DEPICTS = [k[len("depicts_"):] for k in OBSERVATION_QUESTIONS]


def fields(rec: dict) -> dict[str, str]:
    f = {"readable": rec["readable"]}
    f.update({n: rec["predicates"][n]["value"] for n in PREDICATES})
    f["image_text_relation"] = rec["image_text_relation"]
    f["evidence_supports_misogyny"] = rec["evidence_supports_misogyny"]
    f.update({f"depicts:{k}": "yes" if k in rec["depicts"] else "no" for k in DEPICTS})
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    a = ap.parse_args()
    A, B = records(a.a), records(a.b)
    both = [s for s in A if s in B]
    FA, FB = {s: fields(A[s]) for s in both}, {s: fields(B[s]) for s in both}
    R = {"memes annotated by both": len(both), "fields": {}}
    for name in FA[both[0]]:
        va, vb = [FA[s][name] for s in both], [FB[s][name] for s in both]
        yn = [(x, y) for x, y in zip(va, vb) if x in ("yes", "no") and y in ("yes", "no")]
        r = {"agreement": sum(x == y for x, y in zip(va, vb)) / len(both)}
        if len({v for p in yn for v in p}) == 2:
            r["kappa (both yes or no)"] = cohen_kappa(va, vb)
            r["memes both yes or no"] = len(yn)
        R["fields"][name] = r
    out = results_path(a.work, "annotation_agreement")
    out.write_text(json.dumps(R, indent=2), encoding="utf-8")
    for k, r in R["fields"].items():
        kap = r.get("kappa (both yes or no)")
        print(f"{k:38s} agreement {r['agreement']:.2f}" + ("" if kap is None else f"  kappa {kap:.2f}"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
