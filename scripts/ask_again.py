"""The two baselines that ask the VLM again, without rules.

  python scripts/ask_again.py self-check --memes test        -> work/answers/qwen_test_selfcheck.csv
  python scripts/ask_again.py self-reask --memes test        -> work/answers/qwen_test_selfreask.csv

self-check   The misogyny prompt, the VLM's own answer to it (Yes if its answer score is at least 0.5, else No) as the
             assistant turn, then "Look at the meme again. Is your answer correct? Answer with Yes or No." as a
             second user turn. p_correct is the Yes probability of the reply's first token.
self-reask   The misogyny prompt with the VLM's own answers to the 16 distinct questions behind RuleVeto's 18 answers
             listed before the question (two of the 18 share a wording, and each wording is listed once).
             p_misogynous is the Yes probability of the reply's first token.

Both read the VLM's own answers from work/answers/qwen_<memes>.csv (scripts/answer_questions.py). Before the first
meme, the misogyny prompt alone is scored on three memes and must reproduce the saved answers.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruleveto.data import add_path_args, answers_path, memes, read_answers  # noqa: E402
from ruleveto.prompts import QUESTIONS, SELF_CHECK_QUESTION, SELF_REASK_INTRO, build_prompts  # noqa: E402
from ruleveto.rulenet import INPUTS  # noqa: E402
from ruleveto.vlm import YesNoScorer, load_image, load_vlm  # noqa: E402

# Each wording once, with the answer of its first input in RuleNet's input order (16 lines).
SHOWN = sorted({QUESTIONS[c]: c for c in reversed(INPUTS)}.values(), key=INPUTS.index)


def user(text: str, image: bool) -> dict:
    return {"role": "user", "content": ([{"type": "image", "image": None}] if image else [])
            + [{"type": "text", "text": text}]}


def assistant(text: str) -> dict:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


@torch.inference_mode()
def score(sc: YesNoScorer, image, messages: list) -> tuple[float, float]:
    """Answer score and Yes/No mass of the reply to a conversation (one full forward pass)."""
    t = sc.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    x = sc.processor(text=[t], images=[image], return_tensors="pt").to(sc.dev)
    out = sc.model(**x, logits_to_keep=1)
    sc.model.model.rope_deltas = None
    p, m = sc.yes_no(out.logits[:, -1, :])
    return p[0], m[0]


def reask_prompt(text: str, answers: dict[str, float]) -> str:
    """The misogyny prompt with the VLM's own answers inserted before the question."""
    q = QUESTIONS["misogynous"]
    plain = build_prompts(text, {"misogynous": q})["misogynous"]
    block = "\n".join([SELF_REASK_INTRO] + [f"- {QUESTIONS[c]} Your answer: {'Yes' if answers[c] >= .5 else 'No'}"
                                            for c in SHOWN])
    return plain.replace(q, block + "\n\n" + q)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_path_args(ap)
    ap.add_argument("baseline", choices=["self-check", "self-reask"])
    ap.add_argument("--memes", default="test", choices=["val900", "test"])
    ap.add_argument("--offload-layers", type=int, default=12)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    d = read_answers(answers_path(a.work, f"qwen_{'val' if a.memes == 'val900' else a.memes}"), memes(a.work, a.memes))
    if a.limit:
        d = d.head(a.limit)
    tag = a.baseline.replace("-", "")
    out = answers_path(a.work, f"qwen_{a.memes}_{tag}")
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["sample_id"])
    todo = d[~d.sample_id.isin(set(done.sample_id))]
    print(f"{len(d)} memes, {len(done)} answered before, {len(todo)} to run", flush=True)

    t0 = time.time()
    model, processor, _ = load_vlm("qwen", offload_layers=a.offload_layers)
    sc = YesNoScorer(model, processor)
    for r in d.head(3).itertuples(index=False):
        p1, _ = score(sc, load_image(a.data / r.image_path), [user(build_prompts(r.text)["misogynous"], True)])
        if abs(p1 - r.p_misogynous) > 0.02:
            sys.exit(f"the misogyny prompt gives {p1:.4f} on {r.sample_id}, the saved answer {r.p_misogynous:.4f}")

    buf = []
    for k, (_, r) in enumerate(todo.iterrows(), 1):
        t = time.time()
        img = load_image(a.data / r.image_path)
        prompt = build_prompts(r.text)["misogynous"]
        rec = {"sample_id": r.sample_id}
        if a.baseline == "self-check":
            own = "Yes" if r.p_misogynous >= .5 else "No"
            p, m = score(sc, img, [user(prompt, True), assistant(own), user(SELF_CHECK_QUESTION, False)])
            rec.update({"own_answer": own, "p_correct": round(p, 6), "mass": round(m, 5)})
        else:
            p, m = score(sc, img, [user(reask_prompt(r.text, {c: r[f"p_{c}"] for c in INPUTS}), True)])
            rec.update({"p_misogynous": round(p, 6), "mass": round(m, 5)})
        rec["seconds"] = round(time.time() - t, 3)
        buf.append(rec)
        if len(buf) == 25 or k == len(todo):
            pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False)
            buf = []
            print(f"  {k}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
