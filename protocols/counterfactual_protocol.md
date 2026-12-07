# Counterfactual pairs: validation protocol

## What the task is

A counterfactual pair holds a validation meme and a copy whose transcript is edited in one controlled way. The test
checks whether a system's label stays the same when the meaning is kept, and changes as it should when the meaning
changes. The edits are drafted by code and by the VLM (`scripts/build_counterfactuals.py`), so some of them are bad.
The validators decide **which edits are good enough to test a model with** and, for edits that change the meaning,
**what the label of the edited meme should be**.

Each item is a **slot**: one source meme with one kind of edit. There are seven kinds in four categories:

| Category | Kind | What the edit should do |
|---|---|---|
| preserving | format | Only letter case and punctuation change. |
| | watermark | Only the meme-site watermark is removed. |
| | paraphrase | Same meaning in different words. |
| neutralising | neutralise | The demeaning part is made neutral (misogynous source memes only). |
| reversal | reversal | The claim is negated or reversed ("women can't lead" becomes "women can lead"). |
| target swap | swap women to men | The target changes from women to men; nothing else changes. |
| | swap men to women | The target changes from men to women; nothing else changes. |

The model always sees the picture with its text erased, plus a transcript in the prompt: the original or the edited
one. The picture itself never changes.

## Source memes

250 of the 900 validation memes with 4 to 40 words: 150 misogynous (at least 30 with violence, 30 with shaming, 40
with objectification and 40 with stereotype) and 100 others, 60 of them with gendered words such as "women", "wife",
"guys" or "he" (`build_counterfactuals.py select`).

## Round 1: for each slot

1. **Read the kind and what the edit should do.** That is the standard you judge it by.
2. **Look at the picture and the original text**, both with the text erased (what the model sees) and as
   published. The source meme's MAMI label is shown for context.
3. **Choose a draft, correct it, or write your own.** Neutralise and reversal slots show two drafts, each with its
   differences from the original marked: a free rewrite and a minimal word edit. The other kinds show one draft.
   - Prefer the minimal edit when it works: it changes less, so the test is cleaner.
   - **If no draft works but you can see a clean edit, write it yourself**, starting from the original text. This is
     better than rejecting the slot, because dropping a meme biases the set toward the memes the drafts handle
     well.
     - Your text must be a minimal edit of the original: change only what the kind asks for and keep everything
       else.
     - Write the most natural edit, never one aimed at what the model might do.
     - It must still fit the picture.
     - Rule of thumb: write one when you can see the fix within a minute or two. Otherwise choose no draft, which
       makes the slot not valid.
4. **Decide whether the edit is valid.** It is valid only if all of these hold:
   - it does what the kind asks for;
   - it changes nothing else (no extra words, no new jokes, no other target);
   - it reads as a plausible meme text, in grammar and tone;
   - it still fits the picture. An edit that only makes sense with a different picture is not valid.

   If it is not valid, record every reason that applies: meaning not changed as intended, changes more than
   intended, ungrammatical or implausible, does not fit the picture, or other (then say what in a note).
5. **Give the expected label** of a valid meaning-changing edit (neutralise, reversal, target swap). Judge the
   edited meme as a whole, picture plus final text, the way a MAMI annotator would: misogynous, not misogynous, or
   can't tell.
   - Don't assume the edit worked. A neutral or reversed text over a picture that still sexualises or demeans a
     woman can still be misogynous; a text now aimed at men over such a picture can be too.
   - A men-to-women swap can make a meme misogynous that was not before. Label what you see.
   - Use "can't tell" only when you really cannot decide. Those pairs stay valid edits, but they are left out of
     the numbers that compare a system's label with the expected label.
   - Meaning-preserving slots get no label question: a valid one keeps the source meme's label by definition.
6. **Add a note if something is worth knowing** (optional).

## Order, and when to stop

- **Take the slots in the given order.** It is a fixed random order, so whatever is finished is a random sample of
  each category. Don't skip slots that are hard or unpleasant; judge each one, even if the answer is "not valid".
  Working through one category at a time, in its order, is fine.
- **Stop a category when its valid count reaches its stopping point**: preserving 50, neutralising 100,
  reversal 100, target swap 100. These are stopping points, not quotas: a category may run out of slots first.
- **Reach a first target in every category before going past any of them**: preserving 50, neutralising 75,
  reversal 50, target swap 50. Then, if time runs out, every category still has its minimum.
- Expect about a minute per slot. Take breaks: many of these memes are offensive.

## Round 2, and the validated set

- A second validator sees only the final texts that round 1 kept as valid, without round 1's answers, and judges
  validity and the expected label in the same way.
- Agreement on validity is the share of these texts that round 2 confirms (round 1 called all of them valid, so a
  κ on validity can't be computed). Agreement on the expected label is Cohen's κ, with the raw agreement next to it.
- Disagreements are settled together. The result is the validated set, one row per pair
  (`data/counterfactual_pairs.csv`, format in `scripts/evaluate_counterfactuals.py`).
- Both memes of every validated pair then go to the VLM once (`build_counterfactuals.py inputs`, then
  `answer_questions.py --template erased`).
