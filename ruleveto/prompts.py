"""The 27 Yes/No questions the VLM answers about every meme, and the prompt templates.

Each prompt holds the meme's image, its transcript, one question and the instruction "Answer with Yes or No."
The answer score of a question is the Yes probability of the first output token (see vlm.py).
"""
from __future__ import annotations

# The misogyny question paraphrases the MAMI definition (Fersini et al., 2022); the other four ask for its subtypes.
LABEL_QUESTIONS = {
    "misogynous": ("Is this meme misogynous? A meme is misogynous if it presents an offensive, sexist or "
                   "hateful scenario, explicitly or implicitly, whose target is a woman or a group of women."),
    "shaming": ("Does this meme shame women, that is, insult or mock women for characteristics of their "
                "body or appearance?"),
    "stereotype": ("Does this meme express a stereotype about women, that is, a fixed idea of the roles, "
                   "traits, appearance or behaviour that women supposedly have?"),
    "objectification": ("Does this meme objectify women, that is, present a woman as an object or reduce "
                        "her to her body or her sexual appeal?"),
    "violence": "Does this meme show or endorse physical or verbal violence against women?",
}

# Interpretation predicates: what the meme says about women. Six are premises of the rules (rules.py).
INTERPRETATION_QUESTIONS = {
    "TargetsWomen": ("Are women, or a woman, the subject or the butt of this meme's joke or message, and not just "
                     "shown in the picture?"),
    "StereotypeClaim": ("Does the joke of this meme only work if you accept a stereotype about women, for example "
                        "that they belong in the kitchen, are bad drivers, are irrational or only want money?"),
    "GeneralizesGender": ("Does this meme make a claim about women in general, as a group, rather than about one "
                          "particular person?"),
    "DerogatoryFraming": "Does this meme insult, demean or show contempt for women, or present women as inferior?",
    "ShamesWomen": "Does this meme insult or mock women for their body or appearance?",
    "ObjectifiesWomen": ("Does this meme objectify women, that is, present a woman as an object or reduce her to "
                         "her body or her sexual appeal?"),
    "ThreatensViolence": "Does this meme show or endorse physical or verbal violence against women?",
    "CritiquesSexism": ("Does this meme criticise or mock sexism or people with sexist views, or support equality "
                        "between women and men?"),
}

# Observation predicates: only what the picture shows. They are never premises of a rule.
_IGNORE = " Ignore the words written on it."
OBSERVATION_QUESTIONS = {
    "depicts_woman": "Does the picture show one or more women or girls?" + _IGNORE,
    "depicts_man": "Does the picture show one or more men or boys?" + _IGNORE,
    "depicts_domestic_setting": ("Does the picture show a kitchen, cooking, cleaning, laundry, dishes or other "
                                 "housework?" + _IGNORE),
    "depicts_revealing_clothing_or_nudity": ("Does the picture show someone in swimwear, underwear or very "
                                             "revealing clothing, or nude?" + _IGNORE),
    "depicts_body_part_focus": ("Is the picture framed to focus on a body part, such as the chest, bottom or legs, "
                                "rather than on the whole person?" + _IGNORE),
    "depicts_violence_cue": ("Does the picture show a weapon, an injury, hitting, choking or a threatening "
                             "gesture?" + _IGNORE),
    "depicts_workplace_or_leadership": ("Does the picture show an office, a meeting, a politician, a podium or a "
                                        "boss?" + _IGNORE),
    "depicts_shopping_or_money": ("Does the picture show shops, shopping bags, credit cards, cash or expensive "
                                  "items?" + _IGNORE),
    "depicts_vehicle_or_driving": "Does the picture show a car, driving or parking?" + _IGNORE,
    "depicts_text_only": "Is the meme only text on a plain background, with no photo or drawing?",
}

# Two rewordings each of TargetsWomen and StereotypeClaim.
REWORDED_QUESTIONS = {
    "TargetsWomen_aimed": "Is this meme's message about or aimed at women, or at a woman because she is a woman?",
    "TargetsWomen_joke": "Does this meme make a joke, claim or insult about women, or about a woman?",
    "StereotypeClaim_endorse": ("Does this meme claim or imply that women in general have a particular role, trait, "
                                "ability or behaviour, and present that claim as true rather than mocking it?"),
    "StereotypeClaim_true": ("Does this meme present a stereotype about women (a fixed idea of their roles, traits, "
                             "abilities or behaviour) as if it were true?"),
}

PREDICATE_QUESTIONS = {**INTERPRETATION_QUESTIONS, **OBSERVATION_QUESTIONS, **REWORDED_QUESTIONS}
QUESTIONS = {**LABEL_QUESTIONS, **PREDICATE_QUESTIONS}          # the 27 questions, in the order they are asked
assert len(QUESTIONS) == 27

TEMPLATES = {
    # the meme as it is
    "default": ('The image is a meme. The text written on it reads:\n"{text}"\n\n'
                "{question}\nAnswer with Yes or No."),
    # counterfactual pairs: the text is erased from the picture and given only in the prompt
    "erased": ('The image is a meme whose text has been removed from the picture. The text that was written on it '
               'reads:\n"{text}"\n\n{question}\nAnswer with Yes or No.'),
    # answers without the picture: a blank grey picture stands in for the image (vlm.blank_image)
    "textonly": ('The picture of this meme is not shown. The text written on it reads:\n"{text}"\n\n'
                 "{question}\nAnswer with Yes or No."),
}


def build_prompts(text: str, questions: dict[str, str] = QUESTIONS, template: str = "default") -> dict[str, str]:
    """One prompt per question. All prompts of a meme share their start, so the image is encoded once."""
    text = " ".join(str(text).split())
    return {k: TEMPLATES[template].format(text=text, question=q) for k, q in questions.items()}


# ----------------------------------------------------------------------------- asking the VLM again (baselines)
# Self-check: after the misogyny prompt and the VLM's own answer, a second user turn asks whether it is correct.
SELF_CHECK_QUESTION = "Look at the meme again. Is your answer correct? Answer with Yes or No."

# Self-re-ask: the misogyny prompt is asked again with the VLM's own answers listed before the question.
SELF_REASK_INTRO = "Earlier you answered these questions about this meme:"
