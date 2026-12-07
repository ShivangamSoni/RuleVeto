# RuleVeto

Code for the paper "When Self-Evidence Fails: Limits of Self-Verification in Vision-Language Models for Misogynous
Meme Detection".

A zero-shot vision-language model (VLM) labels a meme as misogynous or not and answers 22 Yes/No questions about it
(does the message target women, does it shame them, does the picture show a weapon, ...). Five rules state what a
misogynous meme must have: it targets women and shows one of the MAMI harms. RuleNet, a small network with
non-negative weights, reads 18 of the answers and gives the probability T that the meme targets women and $H_k$ for
each of the four harms; the rules combine them into $P^{rt}$, the probability that the rules call the meme misogynous.
RuleVeto's gate then estimates from the VLM's confidence and $P^{rt}$ the probability g that the VLM's label is wrong,
and vetoes a positive label when $g > 0.5$. A kept positive label cites its rule: TargetsWomen and the harm with the
largest $H_k$.

This folder holds the code, the 27 prompts, the fitted parameters, the evaluation scripts and the annotation and edit
protocols. It holds no data. MAMI and EXIST 2024 belong to their organisers and are obtained from them. Our gold
predicates of the 150 gold test memes and the validated counterfactual edits are built on MAMI, so they are shared on
request with researchers who have MAMI (see Data).

## Contents

```
ruleveto/                   the library
  prompts.py                the 27 questions and the three prompt templates
  vlm.py                    loading the VLMs and scoring Yes/No answers
  rules.py                  the five rules and RuleCheck (three-valued logic, no learning)
  rulenet.py                RuleNet
  systems.py                RuleVeto, RuleRevise, Platt scaling and the baselines that ask the VLM again
  evaluation.py             measures, paired bootstrap, calibration, abstention gain
  transfer.py               RuleVeto on another dataset or another VLM
  params.py                 saving and applying fitted RuleVeto parameters
  gold.py                   gold predicates and annotator agreement
  data.py                   paths, the split table and the answer files
scripts/                    one script per step (below)
params/ruleveto_qwen3-vl-4b.json
                            RuleVeto fitted on Qwen3-VL-4B's answers for the 9,000 training memes
protocols/                  annotation guidelines, predicate schema, adjudication, counterfactual validation
requirements.txt
CITATION.cff                how to cite the paper
LICENSE                     the MIT licence
```

## Setup

Python 3.12. The VLM steps need a CUDA GPU; 8 GB is enough with part of the model kept in CPU memory
(`--offload-layers`). Every step after the VLM's answers runs on a CPU.

```
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The model weights are downloaded from Hugging Face on first use, at fixed revisions:

- Qwen/Qwen3-VL-4B-Instruct (ebb281ec70b05090aa6165b016eac8ec08e71b17)
- OpenGVLab/InternVL3_5-4B-HF (6bd4487402110ef9889ba50eb7aefeb302526fed)

Both are under the Apache 2.0 licence. EasyOCR downloads its English text detector and recogniser the first time the
counterfactual pictures are erased.

## Data

The scripts read from `data/` and write to `work/`, both next to this file. Other places can be given with the
environment variables `RULEVETO_DATA` and `RULEVETO_WORK` or with `--data` and `--work`.

```
data/
  MAMI/TRAINING/training.csv      MAMI training memes (tab-separated, as released) and their images
  MAMI/test/Test.csv              MAMI test memes and their images
  MAMI/test_labels.txt            MAMI test labels
  EXIST2024/                      the EXIST 2024 release ("EXIST 2024 Memes Dataset" and "evaluation")
  gold_predicates.jsonl           gold predicates of the 150 gold test memes (on request; format in ruleveto/gold.py)
  counterfactual_patches.csv      the validated counterfactual edits as patches (on request)
  counterfactual_pairs.csv        the validated counterfactual pairs, written from the patches (format in
                                  scripts/evaluate_counterfactuals.py)
```

MAMI (SemEval-2022 Task 5) and EXIST 2024 are available from their organisers. MAMI is shared on request for
academic use, so the two files we built on it are shared the same way: `gold_predicates.jsonl` and
`counterfactual_patches.csv` are in a private data repository. Once you have MAMI, e-mail the corresponding author
(see the paper) with your GitHub username to be given access. The counterfactual pairs come as edit patches against
the MAMI transcripts; with MAMI, the split table and the patches in place,

```
python scripts/edit_patches.py apply data/counterfactual_patches.csv
```

writes `data/counterfactual_pairs.csv`. A pair is refused if its source transcript differs from the one the patch
was made on. Without the gold file, `evaluate_mami.py` and `evidence.py` leave out the comparisons with the gold
predicates (Table 3's annotators row and Gain column, and the cited-rule checks); without the patches, Table 4 is
left out.

## Running everything

Run the scripts from this folder, in this order. Each one prints what it wrote.

**1. Split table.** One of ten folds of the 10,000 MAMI training memes becomes the validation set, the other 9,000
are the training memes every model is fitted on; 100 validation memes are the pilot on which the questions and rules
were written, so validation results use the other 900.

```
python scripts/make_splits.py
```

**2. The VLM's answers (GPU).** Qwen3-VL-4B took about 2.2 s per meme on an 8 GB laptop GPU (about 7 hours for the
training memes), InternVL3.5-4B about 3 s. An interrupted run resumes where it stopped.

```
python scripts/answer_questions.py --memes train
python scripts/answer_questions.py --memes val
python scripts/answer_questions.py --memes test
python scripts/answer_questions.py --memes test --template textonly --questions predicates --name qwen_test_textonly
python scripts/answer_questions.py --model internvl --memes train --sample 3000 --name internvl_train3000
python scripts/answer_questions.py --model internvl --memes val
python scripts/answer_questions.py --model internvl --memes test
python scripts/ask_again.py self-check --memes test
python scripts/ask_again.py self-reask --memes test
```

For validation results, run the last three Qwen commands with `--memes val900` (and `--name qwen_val900_textonly`).

**3. Results on MAMI.**

```
python scripts/evaluate_mami.py             Table 1; RQ1-RQ3 on MAMI; predicates against the gold
python scripts/evidence.py                  Table 3
python scripts/second_vlm.py                RuleVeto with InternVL3.5 as labeller and source of answers
python scripts/crossfit.py                  10-fold cross-fitting on the training memes
python scripts/evaluate_mami.py --memes val900    validation results; Table 2's memes come from its per-meme file
```

`evaluate_mami.py`, `evidence.py` and `second_vlm.py` take `--memes val900` for the validation numbers.

**4. EXIST 2024.**

```
python scripts/exist.py prepare
python scripts/answer_questions.py --inputs work/exist_inputs.csv --max-megapixels 7 --name qwen_exist
python scripts/exist.py evaluate
```

**5. Counterfactual pairs (Table 4).**

```
python scripts/build_counterfactuals.py select
python scripts/build_counterfactuals.py erase
python scripts/edit_patches.py apply data/counterfactual_patches.csv
python scripts/build_counterfactuals.py inputs
python scripts/answer_questions.py --inputs work/counterfactual_inputs.csv --template erased --name qwen_counterfactuals
python scripts/evaluate_counterfactuals.py
```

`build_counterfactuals.py draft` makes the code edits and the VLM drafts the validators started from
(`protocols/counterfactual_protocol.md`); it is not needed to reproduce the results.

**6. Tables.**

```
python scripts/make_tables.py               work/tables/main.tex (Table 1), evidence.tex (Table 3), counterfactuals.tex (Table 4)
```

**Other numbers.** `scripts/annotation_agreement.py` computes the annotators' agreement from their two record files.
`scripts/gpu_energy.py` integrates an nvidia-smi power log into the GPU energy of a run.

## Where each result comes from

| Paper                                    | Script                          | Output in work/results/                            |
| ---------------------------------------- | ------------------------------- | -------------------------------------------------- |
| Table 1; RQ1 and RQ2 on MAMI             | evaluate_mami.py                | mami_test.json                                     |
| Table 2                                  | evaluate_mami.py --memes val900 | mami_val900_per_meme.csv                           |
| Table 3; RQ3                             | evidence.py                     | evidence_test.json                                 |
| Table 4; RQ4                             | evaluate_counterfactuals.py     | counterfactuals.json, counterfactuals_per_pair.csv |
| Second VLM                               | second_vlm.py                   | second_vlm_test.json                               |
| EXIST 2024                               | exist.py evaluate               | exist.json                                         |
| Cross-fitting                            | crossfit.py                     | crossfit_train.json                                |
| Predicates against the gold, cited rules | evaluate_mami.py                | mami_test.json                                     |
| Annotator agreement                      | annotation_agreement.py         | annotation_agreement.json                          |

Intervals are 95% intervals from a paired bootstrap with 2,000 resamples (seed 42); p-values are two-sided and
Holm-corrected where the paper says so. The splits, RuleNet's initialisation and every bootstrap use seed 42, so
from the same answer files the numbers come out the same on every run.

## RuleVeto on new memes

The fitted parameters need neither the training data nor the labels.

```
python scripts/answer_questions.py --inputs my_memes.csv --name qwen_my_memes
python scripts/apply_ruleveto.py work/answers/qwen_my_memes.csv
```

`my_memes.csv` has the columns `sample_id`, `image_path` and `text` (the meme's transcript). The output,
`work/results/qwen_my_memes_ruleveto.csv`, lists per meme the VLM label, the probability g that it is wrong, whether
RuleVeto vetoes it, the final label, the probability w that the final label is wrong, P^rt, T, H_k and, for a kept
positive label, the rule it cites. It is sorted by w, so the labels most worth checking come first. A vetoed label
should go to a person, not be dropped.

`scripts/fit_ruleveto.py` refits the parameters from the training memes' answers.

## Citation

If you use this code, please cite the paper (`CITATION.cff` holds the same reference):

```bibtex
@inproceedings{ruleveto,
  title     = {When Self-Evidence Fails: Limits of Self-Verification in Vision-Language Models for Misogynous
               Meme Detection},
  author    = {Soni, Shivangam and Kumar, Amit and Kanwar, Kushal},
  booktitle = {Proceedings of the 2nd International Conference on Computational Techniques in Data Science
               (IICTDS 2026)},
  publisher = {EAI},
  note      = {To appear}
}
```

## Licence

The code, prompts, fitted parameters and protocols are released under the MIT licence (`LICENSE`). MAMI and
EXIST 2024 keep their organisers' terms, and the two VLMs their Apache 2.0 licence.
