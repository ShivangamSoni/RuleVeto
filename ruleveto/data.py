"""Paths, the MAMI split table and the VLM's answer files.

Every script reads its inputs from two folders:

  data/   datasets you obtain from their owners (MAMI, EXIST 2024) and the annotation files
  work/   everything the scripts write: the split table, the VLM's answers, results

Both default to folders next to this package and can be moved with the environment variables RULEVETO_DATA and
RULEVETO_WORK or with the --data and --work options of each script.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

KIT = Path(__file__).resolve().parents[1]
LABELS = ["misogynous", "shaming", "stereotype", "objectification", "violence"]
SUBTYPES = LABELS[1:]
SEED = 42


def add_path_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("RULEVETO_DATA", KIT / "data")),
                    help="folder with the datasets (default: data/ next to the package)")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("RULEVETO_WORK", KIT / "work")),
                    help="folder for the split table, answers and results (default: work/)")


def answers_path(work: Path, name: str) -> Path:
    return work / "answers" / f"{name}.csv"


def results_path(work: Path, name: str) -> Path:
    p = work / "results" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- MAMI
def _read_tsv(path: Path, **kw) -> pd.DataFrame:
    # The MAMI ".csv" files are tab-separated UTF-8; transcripts contain quote characters that are not CSV quoting.
    return pd.read_csv(path, sep="\t", encoding="utf-8-sig", quoting=3, keep_default_na=False, dtype=str, **kw)


def read_mami(data: Path) -> pd.DataFrame:
    """The official MAMI training and test memes, in file order (training first).

    Expects data/MAMI/TRAINING/training.csv, data/MAMI/test/Test.csv and data/MAMI/test_labels.txt, with the images
    next to them. Columns: sample_id, split_official, file_name, image_path (relative to data/), labels, text.
    """
    mami = data / "MAMI"
    tr = _read_tsv(mami / "TRAINING" / "training.csv")
    tr["split_official"], tr["img_dir"] = "train", "TRAINING"
    te = _read_tsv(mami / "test" / "Test.csv")
    lab = _read_tsv(mami / "test_labels.txt", header=None, names=["file_name"] + LABELS)
    if len(te) != len(lab) or not (te.file_name.values == lab.file_name.values).all():
        raise ValueError("test_labels.txt is not in the same order as Test.csv")
    for c in LABELS:
        te[c] = lab[c].values
    te["split_official"], te["img_dir"] = "test", "test"
    df = pd.concat([tr, te], ignore_index=True).rename(columns={"Text Transcription": "text"})
    for c in LABELS:
        df[c] = df[c].astype(int)
    stem = df.file_name.str.replace(r"\.jpe?g$", "", regex=True)
    df["sample_id"] = "mami_" + df.split_official + "_" + stem
    df["image_path"] = "MAMI/" + df.img_dir + "/" + df.file_name
    return df[["sample_id", "split_official", "file_name", "image_path"] + LABELS + ["text"]]


def read_splits(work: Path) -> pd.DataFrame:
    """The split table written by scripts/make_splits.py (one row per MAMI meme, file order)."""
    path = work / "splits.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run scripts/make_splits.py first")
    return pd.read_csv(path, dtype={"text": str}, keep_default_na=False)


def memes(work: Path, part: str) -> pd.DataFrame:
    """One part of the split table.

    train     the 9,000 training memes every model is fitted on
    val       the 1,000 validation memes
    val900    validation memes outside the 100-meme pilot on which the questions and rules were written
    pilot     the 100 pilot memes
    test      the 1,000 MAMI test memes
    """
    s = read_splits(work)
    sel = {"train": s.split == "train", "val": s.split == "val", "val900": (s.split == "val") & ~s.pilot,
           "pilot": s.pilot, "test": s.split == "test"}[part]
    return s[sel].reset_index(drop=True)


# ----------------------------------------------------------------------------- the VLM's answers
def read_answers(path: Path, rows: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    """`rows` (memes with labels) joined with the answers in `path`, in the order of `rows`.

    An answer file has one row per meme: sample_id, p_<question> (the Yes probability) and mass_<question> (the
    probability of the first token being any form of Yes or No) for each question. Every meme of `rows` must be
    answered unless `n` gives the expected number of matches (a sample of the memes).
    """
    if not path.exists():
        raise SystemExit(f"{path} is missing: run scripts/answer_questions.py for it first")
    a = pd.read_csv(path).drop_duplicates("sample_id", keep="last")
    d = rows.merge(a, on="sample_id").reset_index(drop=True)
    want = len(rows) if n is None else n
    if len(d) != want:
        raise SystemExit(f"{path.name} answers {len(d)} of the {want} memes expected")
    return d


def answer_columns(d: pd.DataFrame, include_labels: bool = False) -> list[str]:
    """The p_ and mass_ columns of the answers; without the five label questions unless include_labels."""
    return [c for c in d.columns if c.startswith(("p_", "mass_"))
            and (include_labels or c.split("_", 1)[1] not in LABELS)]
