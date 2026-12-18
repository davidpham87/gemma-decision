"""Plain-data strictly positive-terms questionnaire bank for GoEmotions.

Addresses all 8 GoEmotions audit items:
- Covers all 7 negative emotions (anger, annoyance, disapproval, disgust,
  sadness, disappointment, fear) with Reddit-register speech acts.
- Explicit affirmative sibling & distractor terms (snark/amusement,
  profanity-as-hype, third-person reported anger, self-remorse, neutral,
  curiosity, admiration, gratitude, joy, approval, confusion, surprise).
- Orthogonal valence, arousal, and target-direction terms.
- Zero negation words (verified via `lint_positive_term`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts._mmsd2_positive_terms import lint_positive_term


def _term(name: str, group: str, prompt: str) -> dict[str, Any]:
    return {"name": name, "group": group, "prompt": prompt}


GOEMO_POSITIVE_TERMS_BANK: tuple[dict[str, Any], ...] = (
    # --- Anger (6 Reddit-register speech acts) ---
    _term("ang_direct_insult", "anger",
          "Reddit comment directly insulting another user as an idiot, moron, or pathetic loser."),
    _term("ang_profane_rage", "anger",
          "Furious Reddit outburst swearing angrily and telling someone to shut up or get lost."),
    _term("ang_moral_outrage", "anger",
          "Outraged condemnation calling a corrupt person, politician, or company pure evil garbage."),
    _term("ang_hostile_threat", "anger",
          "Aggressive hostile remark wishing harm, punishment, or revenge on a hated target."),
    _term("ang_caps_fury", "anger",
          "Heated shouting rant packed with angry demands, exclamation marks, and raw rage."),
    _term("ang_bitter_hatred", "anger",
          "Bitter expression of intense hatred, loathing, and fury toward someone's actions."),
    # --- Annoyance (5 Reddit-register speech acts) ---
    _term("ann_mild_gripe", "annoyance",
          "Everyday Reddit gripe complaining that a minor habit, repost, or glitch is irritating."),
    _term("ann_eye_roll_smh", "annoyance",
          "Exasperated eye-roll remark saying smh, seriously, or asking why people act annoying."),
    _term("ann_impatient_hassle", "annoyance",
          "Impatient complaint about waiting, spam, bad UX, or tedious daily hassle."),
    _term("ann_pet_peeve", "annoyance",
          "Pet peeve comment expressing mild frustration at an inconsiderate or clueless remark."),
    _term("ann_tired_repetition", "annoyance",
          "Weary complaint about seeing the same tired argument, clickbait, or joke repeatedly."),
    # --- Disapproval (5 Reddit-register speech acts) ---
    _term("disapp_calm_disagree", "disapproval",
          "Calm disagreement rejecting a claim, argument, or take as wrong or misguided."),
    _term("disapp_policy_critique", "disapproval",
          "Critical Reddit reply pointing out flaws, double standards, or bad policy reasoning."),
    _term("disapp_downvote_reject", "disapproval",
          "Dismissive comment calling an opinion terrible, foolish, or completely off base."),
    _term("disapp_moral_scold", "disapproval",
          "Disapproving scold telling a poster their behavior was selfish, rude, or unethical."),
    _term("disapp_skeptical_pushback", "disapproval",
          "Skeptical pushback challenging a misleading headline, excuse, or bad advice."),
    # --- Disgust (4 Reddit-register speech acts) ---
    _term("disg_physical_gross", "disgust",
          "Visceral revulsion calling food, a photo, or a mess gross, nasty, or nauseating."),
    _term("disg_moral_repulsion", "disgust",
          "Moral disgust calling creepy, predatory, or vile behavior sickening and repulsive."),
    _term("disg_cringe_pathetic", "disgust",
          "Repulsed comment labeling toxic or shameless conduct disgusting, trashy, or vile."),
    _term("disg_eww_yuck", "disgust",
          "Short informal Reddit reaction like ew, yuck, gross, or gagging at something foul."),
    # --- Sadness (4 Reddit-register speech acts) ---
    _term("sad_grief_loss", "sadness",
          "Heartbroken comment mourning a death, breakup, pet loss, or painful tragedy."),
    _term("sad_lonely_depressed", "sadness",
          "Vulnerable confession of feeling lonely, depressed, exhausted, or crying inside."),
    _term("sad_empathy_tragic", "sadness",
          "Sorrowful reaction calling a story heartbreaking, devastating, or deeply tragic."),
    _term("sad_nostalgic_ache", "sadness",
          "Melancholy remark missing the past, lost friends, or happier days gone by."),
    # --- Disappointment (4 Reddit-register speech acts) ---
    _term("disap_let_down", "disappointment",
          "Disappointed comment feeling let down when a show, game, or team failed expectations."),
    _term("disap_wasted_potential", "disappointment",
          "Discouraged remark sighing about wasted potential, ruined endings, or missed chances."),
    _term("disap_regret_shame", "disappointment",
          "Regretful sigh wishing things had turned out better after an underwhelming result."),
    _term("disap_unfortunate_bummer", "disappointment",
          "Bummed reaction saying that is a shame, unfortunate, or sad to see happen."),
    # --- Fear / Nervousness (4 Reddit-register speech acts) ---
    _term("fear_terror_panic", "fear",
          "Terrified comment expressing dread, panic, or horror at a scary or dangerous threat."),
    _term("fear_anxiety_worry", "fear",
          "Anxious Reddit post worrying about health, money, exams, or a stressful outcome."),
    _term("fear_creepy_spooky", "fear",
          "Spooked reaction calling a video, bug, or dark scene creepy, unsettling, or nightmare fuel."),
    _term("fear_nervous_dread", "fear",
          "Nervous comment feeling uneasy, tense, or stressed about what might happen next."),
    # --- Confusable Siblings & Anti-False-Positive Anchors (12 terms) ---
    _term("sib_profanity_hype", "sibling_pos",
          "Enthusiastic praise using profanity for excitement like hell yeah or holy shit awesome."),
    _term("sib_reddit_snark_lol", "sibling_humor",
          "Playful Reddit banter, teasing roast, or laughing lmao at an absurd joke or meme."),
    _term("sib_third_person_report", "sibling_neutral",
          "Third-person report describing how someone else got mad, argued, or fought in a story."),
    _term("sib_self_remorse", "sibling_remorse",
          "Apologetic or self-deprecating confession admitting a personal mistake or feeling guilty."),
    _term("sib_embarrassed_awkward", "sibling_remorse",
          "Awkward or embarrassed story cringing at one's own silly blunder or social slip."),
    _term("sib_curiosity_question", "sibling_neutral",
          "Curious Reddit question asking for context, a source link, explanation, or advice."),
    _term("sib_neutral_fact", "sibling_neutral",
          "Matter-of-fact objective statement sharing a neutral detail, statistic, or observation."),
    _term("sib_confusion_wtf", "sibling_ambig",
          "Confused comment trying to understand an unclear post, plot hole, or weird photo."),
    _term("sib_surprise_wow", "sibling_ambig",
          "Surprised exclamation reacting with shock, amazement, or disbelief to unexpected news."),
    _term("sib_realization_til", "sibling_ambig",
          "Sudden realization comment saying oh that makes sense or today I learned something new."),
    _term("sib_caring_support", "sibling_pos",
          "Warm supportive reply offering comfort, hugs, encouragement, or kind advice."),
    _term("sib_optimism_hope", "sibling_pos",
          "Hopeful comment expressing optimism, good luck wishes, and faith things will improve."),
    # --- Strong Positive Counter-Signals (6 terms) ---
    _term("pos_gratitude_thanks", "positive",
          "Grateful reply thanking someone warmly for helpful info, a link, or kind gesture."),
    _term("pos_admiration_praise", "positive",
          "Admiring compliment praising talent, artwork, effort, or an impressive achievement."),
    _term("pos_joy_celebration", "positive",
          "Joyful excited comment celebrating happy news, a win, or pure delight."),
    _term("pos_love_affection", "positive",
          "Affectionate remark expressing love, adoration, or wholesomeness toward someone or a pet."),
    _term("pos_approval_agree", "positive",
          "Agreeable comment endorsing a good point, saying exactly, spot on, or well said."),
    _term("pos_pride_relief", "positive",
          "Proud or relieved comment celebrating overcoming a challenge or reaching a milestone."),
    # --- Orthogonal Pragmatic Axes: Arousal & Target Direction (6 terms) ---
    _term("axis_high_arousal", "axis",
          "Intense high-energy emotional outburst with forceful phrasing, urgency, or exclamation."),
    _term("axis_calm_measured", "axis",
          "Calm, measured, polite, and even-tempered tone in a low-key conversational reply."),
    _term("axis_second_person_you", "axis",
          "Direct second-person remark aimed straight at the reader or poster using you or your."),
    _term("axis_first_person_me", "axis",
          "First-person personal reflection sharing my own feelings, story, or daily experience."),
    _term("axis_name_mention_banter", "axis",
          "Casual Reddit mention referencing a named person [NAME] in everyday discussion or commentary."),
    _term("axis_sarcastic_deadpan", "axis",
          "Dry deadpan Reddit sarcasm mocking a situation with exaggerated fake enthusiasm."),
)


def all_goemo_positive_entries() -> list[dict[str, Any]]:
    """Return all 56 strictly affirmative GoEmotions positive-term entries."""
    return list(GOEMO_POSITIVE_TERMS_BANK)


def validate_goemo_bank() -> None:
    """Raise ValueError if any GoEmotions prompt contains a negation term."""
    for entry in GOEMO_POSITIVE_TERMS_BANK:
        res = lint_positive_term(entry["prompt"])
        if not res["ok"]:
            raise ValueError(f"Negation in {entry['name']}: {res['violations']}")


def export_goemo_prompts(out_path: Path) -> list[str]:
    """Validate bank and write unique prompt strings JSON for embedding."""
    validate_goemo_bank()
    prompts = [e["prompt"] for e in GOEMO_POSITIVE_TERMS_BANK]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    return prompts
