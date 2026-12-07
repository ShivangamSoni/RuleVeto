"""Counterfactual pairs as edit patches against the MAMI transcripts, so the edited texts can be shared without the
MAMI text.

  python scripts/edit_patches.py apply PATCHES.csv     -> data/counterfactual_pairs.csv (needs work/splits.csv)
  python scripts/edit_patches.py make PATCHES.csv      data/counterfactual_pairs.csv -> PATCHES.csv

Texts are compared word by word (split on white space and joined by one space, as the VLM saw them). The base of a
patch is the source meme's transcript, or for the edits made by code (format, watermark, target swap) the code's own
edit of it (scripts/build_counterfactuals.py), which the validators kept or corrected. A patch lists the changes to
its base: [start, end, new] replaces words start to end-1 by the items of new, each either a word or a reference
[i, j] to words i to j-1 of the base. A reference may add one case code per word, [i, j, "cll"]: "=" unchanged,
"l" lower case, "u" upper case, "c" capitalised. A run of three or more words that also occurs in the base, apart
from letter case, is stored as a reference, so a patch does not repeat the transcript. source_md5 is the MD5 of the
source transcript; apply refuses a pair whose source transcript differs from the one the patch was made on.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_counterfactuals import code_edits  # noqa: E402
from ruleveto.data import add_path_args, memes  # noqa: E402

COLUMNS = ["cf_id", "source_id", "kind", "category", "expected"]
MIN_RUN = 3
CASES = {"=": lambda w: w, "l": str.lower, "u": str.upper, "c": str.capitalize}


def normalise(text: str) -> str:
    return " ".join(str(text).split())


def md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def case_code(base_word: str, word: str) -> str | None:
    """How `word` is written from `base_word` (a key of CASES), or None if it is another word."""
    return next((c for c, f in CASES.items() if f(base_word) == word), None)


def with_references(base: list[str], new: list[str]) -> list:
    """New words, with every run of at least MIN_RUN words that occurs in the base (apart from letter case) replaced
    by a reference to it."""
    out, k = [], 0
    while k < len(new):
        start, length = 0, 0
        for i in range(len(base)):
            n = 0
            while k + n < len(new) and i + n < len(base) and case_code(base[i + n], new[k + n]):
                n += 1
            if n > length:
                start, length = i, n
        if length >= MIN_RUN:
            codes = "".join(case_code(b, w) for b, w in zip(base[start:start + length], new[k:k + length]))
            out.append([start, start + length] if set(codes) == {"="} else [start, start + length, codes])
            k += length
        else:
            out.append(new[k])
            k += 1
    return out


def make_patch(base: str, edited: str) -> list:
    a, b = base.split(), edited.split()
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [[i1, i2, with_references(a, b[j1:j2])] for tag, i1, i2, j1, j2 in ops if tag != "equal"]


def apply_patch(base: str, patch: list) -> str:
    words, out, i = base.split(), [], 0
    for start, end, new in patch:
        out += words[i:start]
        for x in new:
            if isinstance(x, str):
                out.append(x)
            else:
                ref = words[x[0]:x[1]]
                out += [CASES[c](w) for c, w in zip(x[2] if len(x) > 2 else "=" * len(ref), ref)]
        i = end
    return " ".join(out + words[i:])


def base_text(source_id: str, source: str, kind: str, base: str) -> str:
    if base == "source":
        return source
    return {e["kind"]: normalise(e["text"]) for e in code_edits(source_id, source)}[kind]


def source_texts(work: Path) -> pd.Series:
    return memes(work, "val900").set_index("sample_id").text.map(normalise)


def make(a) -> None:
    pairs = pd.read_csv(a.data / "counterfactual_pairs.csv", keep_default_na=False)
    src = source_texts(a.work)
    rows = []
    for r in pairs.itertuples(index=False):
        s, e = src[r.source_id], normalise(r.text)
        base = "code" if r.kind in {x["kind"] for x in code_edits(r.source_id, s)} else "source"
        b = base_text(r.source_id, s, r.kind, base)
        patch = make_patch(b, e)
        assert apply_patch(b, patch) == e, r.cf_id
        rows.append({**{c: getattr(r, c) for c in COLUMNS}, "source_md5": md5(s), "base": base,
                     "patch": json.dumps(patch, ensure_ascii=False)})
    pd.DataFrame(rows).to_csv(a.patches, index=False, lineterminator="\n")
    print(f"{len(rows)} patches -> {a.patches}")


def apply(a) -> None:
    p = pd.read_csv(a.patches, keep_default_na=False)
    src = source_texts(a.work)
    bad = [r.cf_id for r in p.itertuples(index=False) if md5(src[r.source_id]) != r.source_md5]
    if bad:
        raise SystemExit(f"{len(bad)} source transcripts differ from the ones the patches were made on, e.g. {bad[:3]}")
    p["text"] = [apply_patch(base_text(r.source_id, src[r.source_id], r.kind, r.base), json.loads(r.patch))
                 for r in p.itertuples(index=False)]
    out = a.data / "counterfactual_pairs.csv"
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    p[COLUMNS + ["text"]].to_csv(out, index=False)
    print(f"{len(p)} pairs -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("step", choices=["make", "apply"])
    ap.add_argument("patches", type=Path)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    {"make": make, "apply": apply}[a.step](a)


if __name__ == "__main__":
    main()
