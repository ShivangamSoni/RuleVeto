"""RQ1: RuleVeto on new memes, the English memes of the EXIST 2024 training set.

  python scripts/exist.py prepare      -> work/exist_inputs.csv, work/exist_labels.csv, work/exist_duplicates.csv
  python scripts/answer_questions.py --inputs work/exist_inputs.csv --max-megapixels 7 --name qwen_exist
  python scripts/exist.py evaluate     -> work/results/exist.json

prepare  keeps the English memes, drops byte-identical copies (the lowest id stays) and every meme whose perceptual
         hash lies within Hamming distance 6 of a MAMI training or validation image. The model's input file holds no
         labels; the organisers' hard labels go to a separate file.
evaluate applies RuleVeto and its gates, fitted on the 9,000 MAMI training memes, unchanged. Gold: the hard label of
         task 4 (sexism identification), YES = positive. Also without the memes whose hard label of task 5 is
         JUDGEMENTAL (memes that report or judge sexism rather than express it).

--exist-dir is the folder of the EXIST 2024 release that holds "EXIST 2024 Memes Dataset" and "evaluation".
Images above 7 megapixels did not fit an 8 GB GPU and were left out by size alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, answers_path, memes, read_answers, read_splits, results_path  # noqa: E402
from ruleveto.systems import RuleVeto  # noqa: E402
from ruleveto.transfer import transfer  # noqa: E402

MAX_HAMMING = 6


def phash(path: Path) -> np.ndarray:
    import imagehash
    from PIL import Image
    with Image.open(path) as im:
        h = imagehash.phash(im.convert("RGB"))
    return np.packbits(h.hash.flatten())


def prepare(a) -> None:
    memes_dir = a.exist_dir / "EXIST 2024 Memes Dataset" / "training"
    meta = json.loads((memes_dir / "EXIST2024_training.json").read_text(encoding="utf-8"))
    rows = []
    for k in sorted((k for k, v in meta.items() if v["lang"] == "en"), key=int):
        p = memes_dir / meta[k]["path_memes"]
        rel = p.relative_to(a.data).as_posix() if p.is_relative_to(a.data) else str(p)
        rows.append({"id": k, "sample_id": f"exist24_{k}", "image_path": rel, "text": meta[k]["text"],
                     "md5": hashlib.md5(p.read_bytes()).hexdigest(), "file": p})
    d = pd.DataFrame(rows)
    first = d.groupby("md5").id.transform(lambda s: min(s, key=int))
    d["dropped"] = np.where(d.id != first, "byte copy of exist24_" + first, "")
    s = read_splits(a.work)
    mami = s[s.split.isin(["train", "val"])].reset_index(drop=True)
    print(f"{len(d)} English memes; hashing them and {len(mami)} MAMI training and validation images", flush=True)
    he = np.stack([phash(p) for p in d.file])
    hm = np.stack([phash(a.data / p) for p in mami.image_path])
    near = []
    for i in range(len(he)):
        dist = np.unpackbits(np.bitwise_xor(hm, he[i]), axis=1).sum(1)
        j = int(dist.argmin())
        near.append((int(dist[j]), mami.sample_id[j]))
    d["nearest_mami_hamming"], d["nearest_mami"] = zip(*near)
    close = (d.nearest_mami_hamming <= MAX_HAMMING) & (d.dropped == "")
    d.loc[close, "dropped"] = "near copy of " + d.loc[close, "nearest_mami"]
    keep = d[d.dropped == ""]
    keep[["sample_id", "image_path", "text"]].to_csv(a.work / "exist_inputs.csv", index=False)
    gold = a.exist_dir / "evaluation" / "golds"

    def hard(task: int) -> dict:
        g = json.loads((gold / f"EXIST2024_training_task{task}_gold_hard.json").read_text(encoding="utf-8"))
        return {str(x["id"]): x["value"] for x in g}
    t4, t5 = hard(4), hard(5)
    pd.DataFrame({"sample_id": keep.sample_id, "task4_hard": [t4.get(k, "") for k in keep.id],
                  "task5_hard": [t5.get(k, "") for k in keep.id]}).to_csv(a.work / "exist_labels.csv", index=False)
    d.drop(columns=["text", "file"]).to_csv(a.work / "exist_duplicates.csv", index=False)
    print(f"byte copies dropped: {d.dropped.str.startswith('byte').sum()}; near copies of MAMI dropped: "
          f"{int(close.sum())}; kept {len(keep)}, {sum(k in t4 for k in keep.id)} with a hard task-4 label")


def evaluate(a) -> None:
    lab = pd.read_csv(a.work / "exist_labels.csv", dtype=str, keep_default_na=False)
    ans = pd.read_csv(answers_path(a.work, "qwen_exist")).drop_duplicates("sample_id", keep="last")
    hard = lab[lab.task4_hard.isin(["YES", "NO"])]
    d = hard.merge(ans, on="sample_id").reset_index(drop=True)
    d["misogynous"] = (d.task4_hard == "YES").astype(int)
    tr = read_answers(answers_path(a.work, "qwen_train"), memes(a.work, "train"))
    rv = RuleVeto(tr)
    R = {"memes with a hard task-4 label": int(len(hard)), "of them answered": int(len(d)),
         "seconds per meme (median)": float(d.seconds.median()) if "seconds" in d else None}
    subsets = {"all memes": np.ones(len(d), bool),
               "without JUDGEMENTAL memes": (d.task5_hard != "JUDGEMENTAL").to_numpy()}
    for name, m in subsets.items():
        R[name] = transfer(tr, d[m].reset_index(drop=True), rv)
        s = R[name]["systems"]
        print(f"{name}: {int(m.sum())} memes; label {s['VLM label']['macro-F1']:.3f}, RuleVeto "
              f"{s['RuleVeto']['macro-F1']:.3f}; Holm p {[round(t['p (Holm)'], 3) for t in R[name]['main tests (Holm)']]}")
    out = results_path(a.work, "exist")
    out.write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("step", choices=["prepare", "evaluate"])
    ap.add_argument("--exist-dir", type=Path, help="the EXIST 2024 release (default: data/EXIST2024)")
    a = ap.parse_args()
    a.exist_dir = a.exist_dir or a.data / "EXIST2024"
    prepare(a) if a.step == "prepare" else evaluate(a)


if __name__ == "__main__":
    main()
