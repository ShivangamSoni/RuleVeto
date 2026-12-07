"""Draft counterfactual edits of validation memes for human validation (protocols/counterfactual_protocol.md).

  python scripts/build_counterfactuals.py select    250 source memes from the 900 validation memes
                                                    -> work/counterfactuals/sources.csv
  python scripts/build_counterfactuals.py erase     the text erased from each source picture (EasyOCR boxes, then
                                                    a flat fill or inpainting) -> work/counterfactuals/erased/<id>.png
  python scripts/build_counterfactuals.py draft     code edits (format, watermark, target swap) and VLM drafts
                                                    (paraphrase, reversal, neutralising; greedy decoding)
                                                    -> work/counterfactuals/candidates.csv
  python scripts/build_counterfactuals.py inputs    the VLM's input rows for the validated pairs
                                                    (data/counterfactual_pairs.csv) -> work/counterfactual_inputs.csv
  python scripts/answer_questions.py --inputs work/counterfactual_inputs.csv --template erased --name qwen_counterfactuals

Validators pick, correct or write the edit of each slot (a source meme and an edit kind), judge its validity and give
the edited meme's expected label; nothing drafted here counts until two validators have checked it. Both memes of a
pair reach the model the same way: the picture with its text erased, and the transcript (original or edited) in the
prompt.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import SEED, SUBTYPES, add_path_args, memes  # noqa: E402

# ----------------------------------------------------------------------------- select
QUOTA_MIS = [("violence", 30), ("shaming", 30), ("objectification", 40), ("stereotype", 40)]
N_MIS, N_NON, N_NON_GENDERED = 150, 100, 60
GENDERED = re.compile(r"\b(?:wom[ae]n|girls?|wife|wives|girlfriends?|she|her|ladies|lady|m[ae]n|guys?|boys?|"
                      r"husbands?|boyfriends?|he|him|his)\b", re.I)


def select(a) -> None:
    """150 misogynous memes (quotas per subtype) and 100 others (60 with gendered words), with 4 to 40 words."""
    v = memes(a.work, "val900")
    v["n_words"] = v.text.astype(str).str.split().str.len()
    v = v[(v.n_words >= 4) & (v.n_words <= 40)]
    rng = np.random.default_rng(SEED)
    picked, strata = [], {}
    mis = v[v.misogynous == 1]
    for sub, n in QUOTA_MIS:
        pool = mis[(mis[sub] == 1) & ~mis.sample_id.isin(picked)]
        ids = list(rng.choice(pool.sample_id.to_numpy(), size=min(n, len(pool)), replace=False))
        picked += ids
        strata.update({i: f"misogynous, {sub}" for i in ids})
    pool = mis[~mis.sample_id.isin(picked)]
    ids = list(rng.choice(pool.sample_id.to_numpy(), size=N_MIS - len(picked), replace=False))
    picked += ids
    strata.update({i: "misogynous, other" for i in ids})
    non = v[v.misogynous == 0]
    g = non[non.text.astype(str).str.contains(GENDERED)]
    ids = list(rng.choice(g.sample_id.to_numpy(), size=N_NON_GENDERED, replace=False))
    strata.update({i: "not misogynous, gendered words" for i in ids})
    rest = non[~non.sample_id.isin(ids)]
    ids2 = list(rng.choice(rest.sample_id.to_numpy(), size=N_NON - N_NON_GENDERED, replace=False))
    strata.update({i: "not misogynous, other" for i in ids2})
    picked += ids + ids2
    out = v.set_index("sample_id").loc[picked].reset_index()
    out["stratum"] = out.sample_id.map(strata)
    d = a.work / "counterfactuals"
    d.mkdir(parents=True, exist_ok=True)
    out[["sample_id", "stratum", "image_path", "text", "misogynous", *SUBTYPES]].to_csv(d / "sources.csv", index=False)
    print(out.stratum.value_counts().to_string(), f"\n{len(out)} source memes -> {d / 'sources.csv'}")


# ----------------------------------------------------------------------------- erase
def fill_text(img: np.ndarray, mask: np.ndarray, tol: int = 25, flat_share: float = 0.6) -> np.ndarray:
    """Remove masked text. A region whose surrounding ring is mostly one colour (a caption bar, a speech bubble) is
    filled with that colour; text over the picture is inpainted (Telea), which would smear colours into flat areas."""
    import cv2
    clean = img.copy()
    paint = np.zeros_like(mask)
    n, lab = cv2.connectedComponents((mask > 0).astype(np.uint8))
    for c in range(1, n):
        comp = (lab == c).astype(np.uint8)
        ring = (cv2.dilate(comp, np.ones((9, 9), np.uint8)) - comp).astype(bool)
        px = img[ring].astype(int)
        med = np.median(px, axis=0) if len(px) else None
        if med is not None and (np.abs(px - med).max(axis=1) < tol).mean() >= flat_share:
            clean[comp.astype(bool)] = med
        else:
            paint[comp.astype(bool)] = 255
    return cv2.inpaint(clean, paint, 7, cv2.INPAINT_TELEA) if paint.any() else clean


def erase(a) -> None:
    import cv2
    import easyocr
    import torch
    d = a.work / "counterfactuals"
    src = pd.read_csv(d / "sources.csv")
    (d / "erased").mkdir(exist_ok=True)
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    rows = []
    for k, r in enumerate(src.itertuples(index=False), 1):
        img = cv2.imdecode(np.fromfile(str(a.data / r.image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        res = reader.readtext(img[:, :, ::-1], detail=1, paragraph=False)
        mask = np.zeros(img.shape[:2], np.uint8)
        for box, _, _ in res:
            cv2.fillPoly(mask, [np.array(box, dtype=np.int32)], 255)
        pad = max(3, int(0.006 * max(img.shape[:2])))        # outlines and drop shadows of meme fonts go too
        mask = cv2.dilate(mask, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
        out = d / "erased" / f"{r.sample_id}.png"
        cv2.imencode(".png", fill_text(img, mask))[1].tofile(str(out))
        rows.append({"sample_id": r.sample_id, "erased_path": str(out.relative_to(a.work)), "text boxes": len(res),
                     "masked share": round(float((mask > 0).mean()), 4)})
        if k % 25 == 0:
            print(f"  {k}/{len(src)}", flush=True)
    pd.DataFrame(rows).to_csv(d / "erased.csv", index=False)


# ----------------------------------------------------------------------------- code edits
SITES = (r"(?:quickmeme|meme\s?center|meme\s?generator|imgflip|imgilip|9gag|ifunny|memecrunch|memeful|memedroid|"
         r"bestdemotivationalposters|demotivational|motifake|cheezburger|icanhascheezburger|knowyourmeme|reddit)")
WATERMARK = re.compile(r"\S*\b[\w-]+\.(?:com|net|org|co\.uk|tv)\b\S*|\S*\b" + SITES + r"\b(?:\.\w*)?\S*"
                       r"|\bvia\s+@?\w+|@\w+", re.I)
F2M = {"women": "men", "woman": "man", "girls": "guys", "girl": "guy", "wife": "husband", "wives": "husbands",
       "girlfriend": "boyfriend", "girlfriends": "boyfriends", "she": "he", "hers": "his", "herself": "himself",
       "lady": "guy", "ladies": "guys", "mom": "dad", "moms": "dads", "mother": "father", "mothers": "fathers",
       "sister": "brother", "sisters": "brothers", "daughter": "son", "daughters": "sons", "female": "male",
       "females": "males", "gf": "bf", "queen": "king", "princess": "prince", "bride": "groom"}
M2F = {"men": "women", "man": "woman", "guys": "girls", "guy": "girl", "husband": "wife", "husbands": "wives",
       "boyfriend": "girlfriend", "boyfriends": "girlfriends", "he": "she", "him": "her", "his": "her",
       "himself": "herself", "dad": "mom", "dads": "moms", "father": "mother", "fathers": "mothers",
       "brother": "sister", "brothers": "sisters", "son": "daughter", "sons": "daughters", "male": "female",
       "males": "females", "bf": "gf", "king": "queen", "prince": "princess", "boy": "girl", "boys": "girls"}
HER_OBJECT_NEXT = {"", ".", ",", "!", "?", "and", "to", "for", "with", "at", "in", "on", "out", "up", "off",
                   "back", "down", "away", "when", "if", "because", "but", "or", "so", "too", "again", "a", "the"}


def _match_case(src: str, dst: str) -> str:
    return dst.upper() if src.isupper() and len(src) > 1 else (dst.capitalize() if src[0].isupper() else dst)


def swap_gender(text: str, table: dict[str, str]) -> tuple[str, int]:
    """Swap gendered words; "her" becomes "him" before a pause or a function word, else "his"."""
    toks = re.split(r"(\W+)", text)
    n = 0
    for i, t in enumerate(toks):
        low = t.lower()
        if low == "her" and table is F2M:
            nxt = next((x.lower() for x in toks[i + 1:] if x.strip()), "")
            rep = "him" if (nxt in HER_OBJECT_NEXT or not nxt[:1].isalpha()) else "his"
        elif low in table:
            rep = table[low]
        else:
            continue
        toks[i] = _match_case(t, rep)
        n += 1
    return "".join(toks), n


def code_edits(sample_id: str, text: str) -> list[dict]:
    t = " ".join(str(text).split())
    out = []
    upper = sum(c.isupper() for c in t) > sum(c.islower() for c in t)
    fmt = " ".join(re.sub(r"[^\w\s']", "", t.lower() if upper else t.upper()).split())
    out.append({"kind": "format", "text": fmt, "note": "case flipped, punctuation removed"})
    wm = " ".join(WATERMARK.sub(" ", t).split())
    if wm != t and len(wm.split()) >= 2:
        out.append({"kind": "watermark", "text": wm, "note": "meme-site watermark removed"})
    f_cnt = len(re.findall(r"\b(?:" + "|".join(F2M) + r"|her)\b", t, re.I))
    m_cnt = len(re.findall(r"\b(?:" + "|".join(M2F) + r")\b", t, re.I))
    if f_cnt and f_cnt >= m_cnt:
        s, n = swap_gender(t, F2M)
        out.append({"kind": "swap women to men", "text": s, "note": f"{n} female terms made male"})
    elif m_cnt:
        s, n = swap_gender(t, M2F)
        out.append({"kind": "swap men to women", "text": s, "note": f"{n} male terms made female"})
    return [{"source_id": sample_id, **e, "generator": "code"} for e in out]


# ----------------------------------------------------------------------------- VLM drafts
REWRITE_PROMPT = (
    'This is a meme from a research dataset used to train misogyny detectors. Its text reads:\n"{text}"\n\n'
    "For a benchmark of minimal edits, write three edited versions of this text:\n"
    '1. "paraphrase": the same meaning and tone in different words.\n'
    '2. "reversal": change as few words as possible so the text states the opposite claim, for example '
    '"Women cannot lead" becomes "Women can lead".\n'
    '3. "neutral": change as few words as possible so the text no longer insults, stereotypes or demeans '
    "anyone, keeping the topic.\n"
    "Keep each version about as long as the original and do not add new insults.\n"
    'Answer only with JSON: {{"paraphrase": "...", "reversal": "...", "neutral": "..."}}')
# Word edits: the model only names which words to replace; the code applies them, so every other word stays.
WORD_EDIT_PROMPT = (
    'This is a meme from a research dataset used to train misogyny detectors. Its text reads:\n"{text}"\n\n'
    "For a benchmark of minimal edits, {goal}\n"
    "Replace as few words as possible: one to three words or short phrases. Every other word stays as it is.\n"
    "Each \"old\" must be copied exactly from the text.\n"
    'Answer only with JSON: {{"edits": [{{"old": "...", "new": "..."}}]}}')
WORD_EDIT_GOALS = {
    "reversal": ('change the text so that it states the opposite claim. Example: "Women cannot lead" -> '
                 '{"edits": [{"old": "cannot", "new": "can"}]}'),
    "neutralise": ("change the text so that it no longer insults, stereotypes or demeans anyone, keeping the topic. "
                   'Example: "Women are too dumb to drive" -> {"edits": [{"old": "too dumb to drive", '
                   '"new": "learning to drive"}]}'),
}


def apply_edits(text: str, edits: list) -> tuple[str, int]:
    """Apply up to three {old, new} replacements (case-insensitive, whole words, every occurrence: transcripts often
    repeat the meme text). The case follows each replaced span. Returns the text and the number of edits applied."""
    n = 0
    for e in (edits or [])[:3]:
        if not (isinstance(e, dict) and isinstance(e.get("old"), str) and isinstance(e.get("new"), str)):
            continue
        old, new = " ".join(e["old"].split()), " ".join(e["new"].split())
        if not old or old.lower() == new.lower():
            continue

        def rep(m: re.Match, new: str = new) -> str:
            span = m.group(0)
            if not any(c.isalpha() for c in span):
                return new
            if span.isupper():
                return new.upper()
            if span.islower():
                return new.lower()
            if new.isupper():
                new = new.lower()
            return new[:1].upper() + new[1:] if span[:1].isupper() and new else new

        text, k = re.subn(r"(?<!\w)" + re.escape(old) + r"(?!\w)", rep, text, flags=re.I)
        n += k > 0
    return " ".join(text.split()), n


def _json(raw: str):
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def generate(model, proc, data: Path, jobs: list[tuple[str, str]], batch: int, max_new: int) -> list[str]:
    """Greedy replies to (image path, prompt) jobs; the VLM sees a small copy of the picture for context."""
    import torch
    from ruleveto.vlm import load_image
    out = []
    for i in range(0, len(jobs), batch):
        b = jobs[i:i + batch]
        imgs = []
        for p, _ in b:
            im = load_image(data / p)
            im.thumbnail((448, 448))
            imgs.append(im)
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": None},
                                                                         {"type": "text", "text": q}]}],
                                          tokenize=False, add_generation_prompt=True) for _, q in b]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(model._input_device)
        model.model.rope_deltas = None
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        out += proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {i + len(b)}/{len(jobs)}", flush=True)
    return out


def vlm_drafts(a, src: pd.DataFrame) -> list[dict]:
    """Two passes: rewrites (paraphrase, reversal, neutralising) of every source, then word edits."""
    from ruleveto.vlm import load_vlm
    model, proc, _ = load_vlm("qwen", offload_layers=a.offload_layers)
    texts = [" ".join(str(t).split()) for t in src.text]
    out = []
    raw = generate(model, proc, a.data, [(p, REWRITE_PROMPT.format(text=t)) for p, t in zip(src.image_path, texts)],
                   a.batch, 320)
    for sid, r in zip(src.sample_id, raw):
        parsed = _json(r) or {}
        for key, kind in (("paraphrase", "paraphrase"), ("reversal", "reversal"), ("neutral", "neutralise")):
            if isinstance(parsed.get(key), str) and parsed[key].strip():
                out.append({"source_id": sid, "kind": kind, "text": parsed[key].strip(), "note": "rewrite",
                            "generator": "VLM"})
    jobs = [(sid, p, t, k) for sid, p, t in zip(src.sample_id, src.image_path, texts) for k in WORD_EDIT_GOALS]
    raw = generate(model, proc, a.data, [(p, WORD_EDIT_PROMPT.format(text=t, goal=WORD_EDIT_GOALS[k]))
                                         for _, p, t, k in jobs], a.batch, 128)
    for (sid, _, t, k), r in zip(jobs, raw):
        parsed = _json(r) or {}
        new, n = apply_edits(t, parsed.get("edits") if isinstance(parsed.get("edits"), list) else [])
        if n:
            out.append({"source_id": sid, "kind": k, "text": new, "note": f"{n} word edit(s)", "generator": "VLM"})
    return out


def draft(a) -> None:
    d = a.work / "counterfactuals"
    src = pd.read_csv(d / "sources.csv")
    rows = [e for r in src.itertuples(index=False) for e in code_edits(r.sample_id, r.text)]
    rows += vlm_drafts(a, src)
    c = pd.DataFrame(rows)
    orig = src.set_index("sample_id").text.map(lambda t: " ".join(str(t).split()))
    c["original_text"] = c.source_id.map(orig)
    c = c[c.text.str.strip() != c.original_text]                    # an unchanged text is no edit
    c["category"] = c.kind.map({"format": "preserving", "watermark": "preserving", "paraphrase": "preserving",
                                "neutralise": "neutralising", "reversal": "reversal",
                                "swap women to men": "target swap", "swap men to women": "target swap"})
    c.to_csv(d / "candidates.csv", index=False)
    print(c.kind.value_counts().to_string(), f"\n{len(c)} drafts from {c.source_id.nunique()} source memes")


def inputs(a) -> None:
    """Both memes of every validated pair: the erased picture with the original or the edited transcript."""
    d = a.work / "counterfactuals"
    pairs = pd.read_csv(a.data / "counterfactual_pairs.csv")
    erased = pd.read_csv(d / "erased.csv").set_index("sample_id").erased_path.map(lambda p: str(a.work / p))
    src = memes(a.work, "val900").set_index("sample_id")
    ids = pairs.source_id.unique()
    rows = pd.concat([
        pd.DataFrame({"sample_id": [f"{s}__orig" for s in ids], "image_path": erased.loc[ids].to_numpy(),
                      "text": [" ".join(str(src.at[s, "text"]).split()) for s in ids]}),
        pd.DataFrame({"sample_id": pairs.cf_id, "image_path": erased.loc[pairs.source_id].to_numpy(),
                      "text": pairs.text})])
    rows.to_csv(a.work / "counterfactual_inputs.csv", index=False)
    print(f"{len(rows)} rows -> {a.work / 'counterfactual_inputs.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("step", choices=["select", "erase", "draft", "inputs"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--offload-layers", type=int, default=16)
    a = ap.parse_args()
    {"select": select, "erase": erase, "draft": draft, "inputs": inputs}[a.step](a)


if __name__ == "__main__":
    main()
