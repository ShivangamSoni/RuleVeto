"""Ask a VLM the 27 Yes/No questions about every meme and save its answer scores.

  python scripts/answer_questions.py --memes train                       -> work/answers/qwen_train.csv
  python scripts/answer_questions.py --memes val
  python scripts/answer_questions.py --memes test
  python scripts/answer_questions.py --memes test --template textonly --questions predicates --name qwen_test_textonly
  python scripts/answer_questions.py --model internvl --memes train --sample 3000 --name internvl_train3000
  python scripts/answer_questions.py --model internvl --memes val
  python scripts/answer_questions.py --model internvl --memes test
  python scripts/answer_questions.py --inputs work/exist_inputs.csv --max-megapixels 7 --name qwen_exist
  python scripts/answer_questions.py --inputs work/counterfactual_inputs.csv --template erased --name qwen_counterfactuals

--memes takes a part of the split table (train, val, val900, pilot, test); --inputs takes a CSV with sample_id,
image_path (relative to --data, or absolute) and text. The model runs in bfloat16 without quantization on one GPU;
--offload-layers keeps the last decoder layers in CPU memory (12 for Qwen3-VL and 18 for InternVL3.5 fit an 8 GB GPU).
The output has, per meme, p_<question> (answer score) and mass_<question> (Yes/No mass) and the seconds it took.
An interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, answers_path, memes  # noqa: E402
from ruleveto.prompts import PREDICATE_QUESTIONS, QUESTIONS, TEMPLATES, build_prompts  # noqa: E402
from ruleveto.vlm import (MODELS, GenericYesNoScorer, YesNoScorer, blank_image, check_against_full,  # noqa: E402
                          load_image, load_vlm)

OFFLOAD = {"qwen": 12, "internvl": 18}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("--model", default="qwen", choices=list(MODELS))
    ap.add_argument("--memes", choices=["train", "val", "val900", "pilot", "test"])
    ap.add_argument("--inputs", type=Path, help="CSV with sample_id, image_path, text, instead of --memes")
    ap.add_argument("--sample", type=int, help="a sample of this many memes, stratified on the misogyny label (seed 42)")
    ap.add_argument("--template", default="default", choices=list(TEMPLATES))
    ap.add_argument("--questions", default="all", choices=["all", "predicates"],
                    help="predicates: only the 22 predicate questions (the label questions are not asked)")
    ap.add_argument("--offload-layers", type=int, default=None)
    ap.add_argument("--max-megapixels", type=float, default=None, help="leave out larger images")
    ap.add_argument("--memory-fraction", type=float, default=0.88,
                    help="cap on PyTorch's share of GPU memory, so that a step too large raises instead of spilling "
                         "into shared memory (InternVL)")
    ap.add_argument("--name", help="output name (default: <model>_<memes>)")
    ap.add_argument("--limit", type=int, help="only the first N memes (a quick check)")
    a = ap.parse_args()
    if bool(a.memes) == bool(a.inputs):
        sys.exit("give exactly one of --memes or --inputs")

    if a.inputs:
        data = pd.read_csv(a.inputs, dtype={"sample_id": str, "image_path": str, "text": str}, keep_default_na=False)
        source = a.inputs.stem
    else:
        data = memes(a.work, a.memes)
        source = a.memes
        if a.sample:
            from sklearn.model_selection import train_test_split
            data, _ = train_test_split(data, train_size=a.sample, stratify=data.misogynous, random_state=42)
            data = data.reset_index(drop=True)
            source += str(a.sample)
    if a.limit:
        data = data.head(a.limit)
    questions = QUESTIONS if a.questions == "all" else PREDICATE_QUESTIONS
    keys = list(questions)
    out = answers_path(a.work, a.name or f"{a.model}_{source}")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["sample_id"])
    todo = data[~data.sample_id.isin(set(done.sample_id))]

    def path(p: str) -> Path:
        return Path(p) if Path(p).is_absolute() else a.data / p
    skipped = []
    if a.max_megapixels:
        from PIL import Image

        def megapixels(p: str) -> float:
            with Image.open(path(p)) as im:          # reads the header only
                return im.size[0] * im.size[1] / 1e6
        big = todo.image_path.map(megapixels) > a.max_megapixels
        skipped = sorted(todo.sample_id[big])
        todo = todo[~big]
    print(f"{len(data)} memes, {len(done)} answered before, {len(skipped)} left out by size, {len(todo)} to run",
          flush=True)

    t0 = time.time()
    if a.model == "internvl":
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    offload = OFFLOAD[a.model] if a.offload_layers is None else a.offload_layers
    model, processor, rev = load_vlm(a.model, offload_layers=offload)
    if a.model == "qwen":
        scorer = YesNoScorer(model, processor)
    else:
        scorer = GenericYesNoScorer(model, processor, image_kwargs={"crop_to_patches": False})
    print(f"{MODELS[a.model][0]} loaded in {time.time() - t0:.0f} s", flush=True)

    def image_for(p: str):
        return blank_image() if a.template == "textonly" else load_image(path(p))

    check = None
    if a.model == "internvl" and len(data):
        checks = [check_against_full(scorer, image_for(r.image_path),
                                     list(build_prompts(r.text, questions, a.template).values()))
                  for r in data.head(3).itertuples(index=False)]
        check = {k: max(c[k] for c in checks) for k in checks[0]}
        print(f"cached prefix against full scoring on 3 memes: {check}", flush=True)
    config = {"model": MODELS[a.model][0], "revision": rev, "precision": "bfloat16", "offload_layers": offload,
              "template": TEMPLATES[a.template], "questions": questions, "memes": a.memes, "inputs": str(a.inputs),
              "sample": a.sample, "left out by size": skipped, "prefix check": check,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "hardware": torch.cuda.get_device_name(0), "python": platform.python_version()}
    out.with_suffix(".json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    default_batch, buf = scorer.max_batch, []
    for k, r in enumerate(todo.itertuples(index=False), 1):
        t = time.time()
        prompts = build_prompts(r.text, questions, a.template)
        p = mass = None
        for mb in (default_batch, 4, 2, 1):       # fewer questions per batch if the GPU runs out of memory
            try:
                scorer.max_batch = mb
                p, mass = scorer(image_for(r.image_path), [prompts[q] for q in keys])
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        scorer.max_batch = default_batch
        if p is None:
            print(f"  left out {r.sample_id}: out of GPU memory even one question at a time", flush=True)
        else:
            rec = {"sample_id": r.sample_id}
            rec.update({f"p_{q}": round(v, 7) for q, v in zip(keys, p)})
            rec.update({f"mass_{q}": round(v, 5) for q, v in zip(keys, mass)})
            rec["seconds"] = round(time.time() - t, 3)
            buf.append(rec)
        if buf and (len(buf) == 25 or k == len(todo)):
            pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False)
            buf = []
            print(f"  {k}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
