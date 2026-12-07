"""Build the split table work/splits.csv from the MAMI release.

  python scripts/make_splits.py

One of ten folds of the 10,000 MAMI training memes becomes the validation set; the other 9,000 are the training memes
every model is fitted on. The folds are stratified by the combination of labels (rare combinations pooled) and keep
copies of one meme in one fold: two memes are copies if their files are identical, if their pictures are within
perceptual-hash distance 6 and their transcripts at least 80% similar, or if their transcripts (at least 20
characters) are identical. 100 validation memes, sampled in proportion to their label combination, form the pilot on
which the questions and rules were written; validation results use the other 900. The 1,000 MAMI test memes are the
test set.

Columns: sample_id, split (train, val or test), pilot, dup_group, image_path, the five labels and text.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import io
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import LABELS, SEED, SUBTYPES, add_path_args, read_mami  # noqa: E402

VAL_FOLDS = 10
PILOT_SIZE = 100
NEAR_DUP_MAX = 6            # perceptual-hash Hamming distance (of 64 bits) counted as the same picture
TEXT_SIM_MIN = 0.8          # transcript similarity for the same picture to count as the same meme
TEXT_DUP_MIN_LEN = 20       # identical normalised transcripts at least this long are copies too
RARE_STRATUM = 30           # label combinations rarer than this are pooled when stratifying


def image_hashes(path: str) -> tuple[str, str]:
    """MD5 of the file and the perceptual hash of the picture."""
    import imagehash
    from PIL import Image
    with open(path, "rb") as f:
        b = f.read()
    with Image.open(io.BytesIO(b)) as im:
        im.load()
        return hashlib.md5(b).hexdigest(), str(imagehash.phash(im.convert("RGB")))


def near_pairs(phash_hex: list[str], max_dist: int) -> pd.DataFrame:
    """All index pairs i < j whose perceptual hashes differ in at most max_dist bits."""
    h = np.array([int(x, 16) for x in phash_hex], dtype=np.uint64)
    out = []
    for s in range(0, len(h), 500):
        d = np.bitwise_count(h[s:s + 500, None] ^ h[None, :])
        i, j = np.nonzero(d <= max_dist)
        keep = i + s < j
        out.append(np.stack([i[keep] + s, j[keep], d[i[keep], j[keep]]], axis=1))
    return pd.DataFrame(np.concatenate(out).astype(int), columns=["i", "j", "dist"])


def normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def text_sim(a: str, b: str) -> float:
    if len(a) < 5 and len(b) < 5:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def strata(df: pd.DataFrame, min_count: int) -> pd.Series:
    """'neg', or the subtype combination of a misogynous meme; combinations rarer than min_count pooled."""
    combo = df[SUBTYPES].astype(str).agg("".join, axis=1)
    s = pd.Series(np.where(df.misogynous == 1, "m" + combo, "neg"), index=df.index)
    counts = s.value_counts()
    return s.where(~s.isin(counts[counts < min_count].index), "m_rare")


def proportional_sample(df: pd.DataFrame, n: int, by: pd.Series, seed: int) -> pd.DataFrame:
    """Stratified sample of exactly n rows (largest-remainder allocation)."""
    counts = by.value_counts().sort_index()
    quota = counts / counts.sum() * n
    alloc = np.floor(quota).astype(int)
    for k in (quota - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[k] += 1
    rng = np.random.default_rng(seed)
    picks = []
    for k, m in alloc.items():
        picks.extend(rng.choice(by.index[by == k].to_numpy(), size=m, replace=False).tolist())
    return df.loc[sorted(picks)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    a = ap.parse_args()
    mami = read_mami(a.data)
    print(f"{len(mami)} MAMI memes; hashing the images ...", flush=True)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        hashes = list(ex.map(image_hashes, [str(a.data / p) for p in mami.image_path], chunksize=64))
    mami["md5"], mami["phash"] = zip(*hashes)

    # copies: identical files, or the same picture with a similar transcript, or the same long transcript
    pairs = near_pairs(mami.phash.tolist(), NEAR_DUP_MAX)
    md5, tnorm = mami.md5.to_numpy(), mami.text.map(normalize_text).tolist()
    same = [md5[i] == md5[j] or text_sim(tnorm[i], tnorm[j]) >= TEXT_SIM_MIN for i, j in zip(pairs.i, pairs.j)]
    uf = UnionFind(len(mami))
    for i, j in zip(pairs.i[same], pairs.j[same]):
        uf.union(int(i), int(j))
    groups = pd.Series(tnorm)[pd.Series(tnorm).str.len() >= TEXT_DUP_MIN_LEN]
    for _, g in groups.groupby(groups):
        idx = g.index.tolist()
        for k, i in enumerate(idx):
            for j in idx[k + 1:]:
                uf.union(i, j)
    mami["dup_group"] = [uf.find(k) for k in range(len(mami))]

    # validation fold and pilot
    from sklearn.model_selection import StratifiedGroupKFold
    pool = mami[mami.split_official == "train"]
    sgkf = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=SEED)
    _, va = next(sgkf.split(pool, strata(pool, RARE_STRATUM), groups=pool.dup_group))
    val_ids = set(pool.iloc[va].sample_id)
    mami["split"] = np.where(mami.split_official == "test", "test",
                             np.where(mami.sample_id.isin(val_ids), "val", "train"))
    tv = mami[mami.split != "test"]
    assert (tv.groupby("dup_group").split.nunique() <= 1).all(), "a copy group straddles train and val"
    val = mami[mami.split == "val"]
    pilot = proportional_sample(val, PILOT_SIZE, strata(val, 10), SEED)
    mami["pilot"] = mami.sample_id.isin(set(pilot.sample_id))

    out = mami[["sample_id", "split", "pilot", "dup_group", "image_path"] + LABELS + ["text"]]
    a.work.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.work / "splits.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(out.split.value_counts().to_string(), f"\npilot {int(out.pilot.sum())}", f"\nwrote {a.work / 'splits.csv'}")


if __name__ == "__main__":
    main()
