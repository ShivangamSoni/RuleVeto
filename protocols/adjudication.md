# Adjudication of the gold memes

The two annotators settle together every value where their records differ. The result is the gold predicates.

## For each meme with a disagreement

1. **Look at the picture, the transcript and both annotators' notes.** As in annotation, no MAMI label and no model
   output is shown.
2. **Values both annotators chose are kept as they are**, unless the discussion shows that one is wrong (step 6).
3. **Choose the final value of each disagreement.** It can be one of the two values, or neither, for example
   `unknown`. Decide by the guidelines (`annotation_guidelines.md`), not by who annotated it.
4. **Write a one-line reason for every final value**, ideally naming the guide's section. For example:
   "5.4: the text calls her stupid, so contempt is explicit".
5. **Check that the final values fit together.** The overall judgement (`evidence_supports_misogyny`) should follow
   from the final predicates as in §7 of the guidelines. If it does not, fix the decision. If you are sure it is
   right as it is, keep it and say why in the reason; such a meme is marked as inconsistent in the gold.
6. **Correct an agreed value only when the discussion shows it is wrong**, and write why. For example, both said
   StereotypeClaim = yes, but the stereotype is about men and women alike: by §5.2 it is then no fixed idea about
   women, so StereotypeClaim becomes no. A field that belongs to a predicate that is no longer yes (here the
   category) is dropped; a predicate changed to yes needs its source (and scope, or stance and category).
   The agreement numbers still compare the two original records.
7. **When only one annotator said yes and the final value is yes**, the evidence fields (source, scope, stance,
   category) come from that annotator's answer, unless you decide otherwise and say why.

## The gold file

Once every disagreement is settled, the gold is written once: one record per meme with the final value of every
field, in the format `ruleveto/gold.py` reads (`data/gold_predicates.jsonl`). It is not changed afterwards.

About 4 to 6 hours in all for 150 memes. Take breaks: many of these memes are offensive.
