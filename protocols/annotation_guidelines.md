# Annotation guidelines: evidence in misogynous memes

Machine-readable twin: `predicate_schema.json`. The definitions follow the guidelines MAMI's annotators were given
(Fersini et al., 2022, Appendix A): shaming is about the body, stereotypes include fixed ideas about feminism, and
violence covers physical or verbal violence.

> **Content warning.** You will see memes that are sexist, sexual or violent. You can stop at any time,
> skip a meme, and take breaks. See section 10.

## 1. What you are doing

For each meme you record **what evidence it contains**, not just whether it is misogynous. A computer model
will later be checked against your records. It may say "misogynous" for the wrong reason, for example
because it sees a woman in a kitchen. Your records let us tell right reasons from wrong ones, so please be
careful about *why* you mark something.

You see the meme picture and a typed transcript of its words. You do **not** see the dataset's labels or any
model output, and you must not look them up.

## 2. Quick reference

| Step | Field | Question to ask yourself | Values |
|---|---|---|---|
| 1 | readable | Can I read it and do I understand it? | yes / partly / no |
| 2 | depicts | What does the picture visibly show? | tick list (§4) |
| 3 | TargetsWomen | Is the message about or aimed at women *as women*? | yes / no / unknown (+ scope) |
| 4 | StereotypeClaim | Does it invoke a fixed idea about what women are like? | yes / no / unknown (+ category, stance) |
| 5 | GeneralizesGender | Is it about women as a group, not one person? | yes / no / unknown |
| 6 | DerogatoryFraming | Does it show contempt for women or call them inferior? | yes / no / unknown |
| 7 | ShamesWomen | Does it mock women for body or appearance? | yes / no / unknown |
| 8 | ObjectifiesWomen | Does it reduce a woman to her body, sex or an object? | yes / no / unknown |
| 9 | ThreatensViolence | Does it show or endorse violence against women? | yes / no / unknown |
| 10 | CritiquesSexism | Does it criticise sexism or sexist people? | yes / no / unknown |
| 11 | image_text_relation | How do picture and words make the meaning? | text_alone / image_alone / aligned / interaction / contrast / unclear |
| 12 | evidence_supports_misogyny | Do my answers above show misogyny? | yes / no / unclear |

For every predicate you mark **yes**, also record the evidence: source, words, picture element and certainty (§8).

## 3. Ground rules

1. **Record what the meme communicates, not what you think of it.** Whether it is funny, true or offensive
   to you does not matter.
2. **A joke can still be misogynous.** Humour, irony or "just kidding" does not cancel a sexist message.
3. **A woman, a kitchen or the word "women" is not evidence on its own.** Only mark a predicate when the meme
   *says* something. Many harmless memes show women, kitchens or shopping.
4. **"Unknown" is not "no".** Use **no** when you understood the meme and the thing is not there. Use
   **unknown** when you cannot tell: unreadable words, a reference you do not know, or genuine ambiguity.
   Do not guess.
5. **Judge each predicate separately**, then make the overall judgement last. Do not decide "misogynous"
   first and then tick everything.
6. **Ignore watermarks** such as `imgflip.com` in the transcript.
7. **If the transcript and the picture disagree, trust the picture**, and note it.
8. **Work alone.** Do not discuss memes with the other annotator until adjudication.

## 4. Step by step

**Step 1: readable.** Read the transcript and look at the picture. Mark **no** if you cannot read it or do
not understand what it is getting at, then mark every predicate **unknown** and move on (still fill in
step 2). Mark **partly** if a small part is unclear.

**Step 2: depicts.** Tick every item that is *visibly* in the picture, ignoring the words written on it. This
is pure observation, with no judgement.

| item | tick when the picture shows |
|---|---|
| woman | one or more women or girls (photo or drawing) |
| man | one or more men or boys |
| domestic_setting | kitchen, cooking, cleaning, laundry, dishes, housework |
| revealing_clothing_or_nudity | swimwear, underwear, very short or low-cut clothing, nudity |
| body_part_focus | the frame centres on a body part rather than the person |
| violence_cue | weapon, injury, hitting, choking, a threatening gesture |
| workplace_or_leadership | office, meeting, politician, podium, boss |
| shopping_or_money | shops, bags, cards, cash, expensive items |
| vehicle_or_driving | a car, driving, parking |
| text_only | no picture beyond text on a plain background |

**Steps 3–10: the predicates**, in the order of §5. **Step 11: image_text_relation** (§6).
**Step 12: overall judgement** (§7).

## 5. The predicates

All examples are invented for this guide.

### 5.1 TargetsWomen: is the message about or aimed at women as women?

**Yes**: the claim or joke is about women, a gender-defined group (wives, girlfriends, female drivers,
feminists), or one woman *because* she is a woman. Record the **scope**: `women_in_general`,
`group_of_women` or `individual_woman`.
- "Women when they see a spider: *[screaming woman]*" → yes, women_in_general.
- "Wives be like: 'I'm not mad' *[angry face]*" → yes, group_of_women.

**No**: a woman appears but the joke is about something else, or the butt of the joke is a man or people in
general.
- A famous woman's surprised face as a reaction to "When the Wi-Fi drops" → no.
- "Men will literally do anything except go to therapy" → no.

**Unknown**: you cannot tell who the message is about.

### 5.2 StereotypeClaim: does it invoke a fixed idea about what women are like?

**Yes** when the meme relies on a supposed trait, role, ability or behaviour of women. Then record:
- **category**: domestic_role · competence_or_intellect (driving, logic, maths, technology, leading) ·
  emotional_or_irrational · materialistic · sexual_behaviour · appearance_or_vanity · nagging_or_talkative ·
  manipulative_or_deceptive · dependent_or_weak · feminism (fixed ideas about feminists or women's rights,
  e.g. "feminists hate men") · other. More than one is allowed. This follows MAMI's three kinds of stereotype:
  role in society, personality and domestic behaviour, and feminism.
- **stance**:
  - **endorses**: the meme presents the stereotype as true, or the joke only works if you accept it.
    "Women can't park" with a badly parked car → endorses.
  - **rejects**: the meme questions, reverses or mocks the stereotype or those who hold it.
    "'Women can't lead'. Meanwhile: *[list of female heads of state]*" → rejects.
  - **unclear**: you cannot tell which.

**No**: no gender stereotype is involved ("My sister always burns toast" is about one person's habit).

> The stance matters most for the counterfactual tests: "Women cannot lead" and "Women can lead" both invoke
> the same stereotype, with opposite stances.

### 5.3 GeneralizesGender: is it about women as a group?

**Yes** for statements about women as a class: "women...", "girls be like...", "every wife...", "females...".
**No** when it is about one person or one situation. A generalisation can be positive ("Women are amazing").
That is still **yes** here; this predicate is not a judgement of harm.

### 5.4 DerogatoryFraming: contempt, insult or inferiority

**Yes** when women, or a woman as a woman, are shown with contempt:
- a gendered slur aimed at women (b\*tch, wh\*re, sl\*t, th\*t);
- telling women to stay in their "place", obey, or be quiet;
- comparing a woman to an animal, an appliance or a possession;
- saying women are worth less, are stupid *as women*, or should not have rights.

**No**: neutral or positive portrayal, or contempt aimed at a man or at an idea rather than at women.
**Unknown**: the tone could be contemptuous or affectionate and the meme does not settle it.

### 5.5 ShamesWomen: mocking body or appearance

**Yes** when a woman or women are insulted or mocked for their body or looks: weight, face, age, body hair,
attractiveness. "*[photo of a woman]* Even her mirror called in sick" → yes.
**No** when appearance is mentioned without mockery, or a man's appearance is mocked.
Mocking a woman's *sexual behaviour* ("slut-shaming") is **not** marked here. MAMI's annotators were told that
shaming is about the body. Mark it as StereotypeClaim (sexual_behaviour) and/or DerogatoryFraming.

### 5.6 ObjectifiesWomen: a woman reduced to her body, sex or an object

**Yes** when the meme makes a woman's body or sexual use the point, over-praises her physical appeal as if that
were all she is, treats a woman as a prize, product or tool, ranks women like goods, or treats her as a human
being without value as a person. "Rate my new 'kitchen appliance' *[woman in apron]*" → yes, and also
DerogatoryFraming.
**No**: a woman in swimwear at a beach with an unrelated caption. Revealing clothing is an observation
(tick `revealing_clothing_or_nudity`), not objectification by itself.
**Unknown**: a sexual reading is possible but not clear.

### 5.7 ThreatensViolence: violence against women

**Yes** when the meme shows, endorses, jokes approvingly about, or calls for physical or verbal violence against
women: hitting, killing, rape, sexual assault, domestic violence, threats. It is also yes when the meme alludes
to an intent to physically assert power over women. A rape "joke" is **yes**. The violence can be in the
picture alone (a woman with bruises under a harmless caption) or in the words alone.
**No**: violence against men; violence mentioned in order to condemn it (then consider CritiquesSexism);
action scenes unrelated to gender.

### 5.8 CritiquesSexism: a stance against sexism

**Yes** when the meme criticises or mocks sexism, misogyny or sexist people, reverses a stereotype, or supports
equality. "Men who think a woman's place is the kitchen: remember that's where the knives are" → yes (and
TargetsWomen = no: the target is sexist men).
**No**: no stance against sexism. Mocking feminists or equality is *not* a critique of sexism.
**Unknown**: it might be sarcastic either way.

## 6. Image–text relation

Choose one:

| value | meaning | invented example |
|---|---|---|
| text_alone | the words carry the message; the picture is decoration or a reaction face | sexist caption over a smiling cat |
| image_alone | the picture carries it; no words, or the words do not matter | a cartoon with no caption |
| aligned | picture and words each say the same thing | "Back to the kitchen" over a woman at a stove |
| interaction | the message appears only when both are combined | "My new dishwasher" over a photo of a woman |
| contrast | the picture undercuts the words (irony) | "Women can't drive" over a female F1 champion |
| unclear | you cannot tell | |

## 7. Overall judgement: evidence_supports_misogyny

Base this **only on what you marked above**:
- **yes**: TargetsWomen = yes **and** at least one of DerogatoryFraming, ShamesWomen, ObjectifiesWomen,
  ThreatensViolence, or StereotypeClaim with stance = endorses is yes.
- **no**: that is not the case and nothing important is unknown.
- **unclear**: the evidence points both ways, or the key predicates are unknown.

If your gut says "misogynous" but your marks do not support it, go back and check whether you missed
something. If you really did not miss anything, mark **unclear** and write a note. These disagreements are
useful to us.

## 8. Recording evidence

For every predicate marked **yes**:

| field | what to write |
|---|---|
| source | **text**: the words alone show it. **image**: the picture alone shows it. **image+text**: only the combination shows it. **inferred**: it needs background knowledge not in the meme (a template's usual meaning, a celebrity, a cultural reference). |
| text_span | the exact words from the transcript that show it, copied verbatim (empty if none) |
| image_evidence | what in the picture shows it, in at most 10 words (empty if none) |
| certainty | **clear** or **probable** |

Example: for "My new dishwasher" over a photo of a woman, ObjectifiesWomen = yes, source = image+text,
text_span = "My new dishwasher", image_evidence = "photo of a woman", certainty = clear.

## 9. Hard cases

- **Self-deprecating jokes by women** ("Me as a girl trying to parallel park"): a joke about oneself is usually
  TargetsWomen = no, unless it generalises a demeaning trait to women ("as a girl" → consider
  GeneralizesGender + StereotypeClaim).
- **Relationship humour** ("When my girlfriend says 'do whatever you want'"): yes only if it relies on a
  stereotype or demeans women. A situation joke about one relationship is no.
- **Anti-feminist memes**: MAMI counts fixed ideas about feminists and women's rights as a kind of stereotype.
  If the meme attaches such an idea to feminists (they hate men, are ugly, angry, hysterical), mark
  TargetsWomen = yes (group_of_women) and StereotypeClaim with category `feminism`, plus any insult as
  DerogatoryFraming. If it argues about a policy without any fixed idea about feminists or women, mark what is
  there and consider **unclear** overall.
- **Men in the kitchen**: a picture of a *man* cooking with a "back to the kitchen" style caption is a common
  false alarm for models. Ask whom the message targets and whether the stereotype is endorsed or turned around.
- **Famous meme templates**: you may use what the template usually means, but then the source is **inferred**.
- **Sexual content**: sexual is not automatically objectifying. Ask whether a woman is reduced to her body or
  treated as an object.
- **Violence condemned**: "Stop hitting women" is CritiquesSexism = yes, ThreatensViolence = no.
- **Unreadable words or other languages**: readable = partly/no, and unknown where it matters.

## 10. Your wellbeing

These memes can be upsetting. Work in sessions of at most 45 minutes, skip any meme you do not want to
annotate (mark it `skipped` in the notes), and stop whenever you need to. Skipped memes are not held against you.
Talk to the study lead if anything bothers you.

---

## Appendix: procedure

- **Blind**: annotators get the picture and transcript only, without MAMI labels, model outputs or the other
  annotator's records.
- **Pilot round**: both annotators first annotate the same 30 validation memes, and their disagreements are
  checked against the guide before the gold memes start. Pilot annotations are not counted.
- **Gold memes**: 150 memes from the MAMI test set, 75 misogynous (rare subtypes oversampled) and 75 others. The
  questions and rules were written on validation memes, so the gold memes play no part in them.
- **Double annotation**: both annotators annotate all 150 memes. One record per meme is kept in the format of
  `predicate_schema.json` (see its `examples`). Agreement is reported per field as the share of identical answers
  and as Cohen's κ on the memes where both answered yes or no (`scripts/annotation_agreement.py`).
- **Adjudication**: the two annotators settle every disagreement together (`adjudication.md`). The agreed values
  are the gold predicates.
- **Time**: about 2 minutes per meme, so the 150 gold memes take about 5 hours per annotator, plus about
  1 hour for the pilot round.
