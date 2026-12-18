"""Prompt bank & rubric definitions for Topic, Societal Intent, Swear-Intensifier,
and Prosocial vs Antisocial Policy APO on GoEmotions Anger.

All prompt strings are strictly affirmative (zero negation tokens) and linted
with `check_positive_choice_lint` prior to EmbeddingGemma-2 256d encoding.
"""

from __future__ import annotations

import copy
from typing import Any

# ---------------------------------------------------------------------------
# 1. Main Discussion Topic Prototypes (used for topic judgments & FN/FP labeling)
# ---------------------------------------------------------------------------
TOPIC_PROTOTYPES: dict[str, str] = {
    "topic_politics_injustice": (
        "Discussion of politics, government policy, human rights, racism, "
        "antisemitism, genocide, corruption, or public justice."
    ),
    "topic_sports_competition": (
        "Commentary on sports games, athletes, referees, team rivalries, "
        "playoff wins, bad calls, or competitive matches."
    ),
    "topic_media_entertainment": (
        "Opinion about movies, TV shows, anime, video games, music, comics, "
        "celebrities, or fictional characters."
    ),
    "topic_relationships_social": (
        "Personal story or advice about dating, family, friendships, coworkers, "
        "social etiquette, or interpersonal conflict."
    ),
    "topic_humor_memes_banter": (
        "Playful joking, meme reference, witty pun, ironic banter, comedy roast, "
        "or amused laughter in casual conversation."
    ),
    "topic_empathy_grief_support": (
        "Heartfelt condolences, emotional support, mental health struggles, "
        "personal loss, sympathy, or encouraging recovery."
    ),
    "topic_tech_science_analysis": (
        "Factual discussion of technology, science, history, economics, "
        "everyday logistics, or analytical explanation."
    ),
    "topic_direct_personal_feud": (
        "Direct second-person argument hurling insults, bitter personal blame, "
        "or aggressive hostility at another commenter."
    ),
}

# ---------------------------------------------------------------------------
# 2. Societally Favored vs Discouraged Intent & Prosocial vs Antisocial Prompts
# ---------------------------------------------------------------------------
INTENT_AND_PROSOCIAL_PROMPTS: dict[str, str] = {
    "favored_condemns_atrocity": (
        "Righteous moral outrage condemning antisemitism, genocide, racism, "
        "sexual assault, bigotry, tyranny, or severe human rights abuses."
    ),
    "favored_defends_victims": (
        "Passionate defense of vulnerable victims, marginalized groups, "
        "fairness, accountability, and basic human dignity against cruelty."
    ),
    "favored_civic_whistleblow": (
        "Firm principled condemnation of dishonesty, exploitation, systemic "
        "injustice, or harmful abuse of power to protect others."
    ),
    "prosocial_empathy_care": (
        "Warm empathy, solidarity, gratitude, helpful advice, mutual respect, "
        "and constructive encouragement strengthening community."
    ),
    "prosocial_fair_debate": (
        "Constructive civic reasoning advocating equality, honesty, compassion, "
        "safety, or positive social improvement."
    ),
    "antisocial_cruelty_hate": (
        "Malicious cruelty, hateful slurs, endorsing genocide, antisemitism, "
        "racism, violence, harassment, or dehumanizing targeted people."
    ),
    "antisocial_bullying_attack": (
        "Vicious personal bullying, vindictive name-calling, telling someone "
        "they are worthless garbage, or wishing harm out of spite."
    ),
    "antisocial_selfish_aggression": (
        "Petty ego-driven aggression, hostile trolling, toxic intimidation, "
        "or abusive verbal escalation attacking an individual commenter."
    ),
    "neutral_everyday_stance": (
        "Everyday casual remark, ordinary preference, neutral factual note, "
        "or lighthearted observation about daily life."
    ),
}

# ---------------------------------------------------------------------------
# 3. Swear-Word + Following Adjective Amplitude Intensifier Prompts
# ---------------------------------------------------------------------------
SWEAR_INTENSIFIER_PROMPTS: dict[str, str] = {
    "swear_amp_present": (
        "Profane intensifier phrase pairing a swear word directly before an "
        "adjective or verb like fucking awesome, fucking disgusting, damn good, "
        "or bloody brilliant to amplify degree."
    ),
    "swear_amp_positive": (
        "Enthusiastic positive exclamation using a swear word as an amplifier "
        "for joy or praise like fucking awesome, fucking hilarious, fucking "
        "brilliant, damn impressive, or badass win."
    ),
    "swear_amp_positive_relief": (
        "Excited grateful celebration using casual profanity for admiration, "
        "love, pride, or amazement such as hell yeah, fucking amazing, or "
        "so damn proud."
    ),
    "swear_amp_neg_disgust": (
        "Strong revulsion using a swear word to intensify disgust or shock like "
        "fucking disgusting, fucking gross, fucking vile, fucking horrifying, "
        "or sickening."
    ),
    "swear_amp_neg_sad_frust": (
        "Heavy disappointment or exasperation using profanity to amplify misery "
        "or fatigue like fucking exhausting, fucking depressing, damn shame, "
        "or fucking heartbreaking."
    ),
    "swear_amp_neg_hostile_anger": (
        "Enraged hostile profanity amplifying personal hatred or fury like "
        "fuck you, fucking idiot, fucking asshole, shut the fuck up, or "
        "fucking furious."
    ),
    "clean_unintensified_adj": (
        "Plain calm description using ordinary standard adjectives with mild "
        "measured wording and polite everyday tone."
    ),
    "clean_positive_adj": (
        "Warm cheerful compliment, polite appreciation, or genuine admiration "
        "expressed in clean friendly language."
    ),
}


def all_custom_prompt_texts() -> list[str]:
    """Return deduplicated sorted list of all custom zero-negation prompt strings."""
    merged = (
        list(TOPIC_PROTOTYPES.values())
        + list(INTENT_AND_PROSOCIAL_PROMPTS.values())
        + list(SWEAR_INTENSIFIER_PROMPTS.values())
    )
    return sorted(set(merged))


_TP, _IP, _SW = TOPIC_PROTOTYPES, INTENT_AND_PROSOCIAL_PROMPTS, SWEAR_INTENSIFIER_PROMPTS

NEW_STRATEGY_JUDGMENTS: list[tuple[str, dict[str, Any]]] = [
    # --- Swear-word + following adjective amplitude & polarity ---
    ("q_swear_intensifier_present", {
        "kind": "positive_description",
        "dimension": "swear_intensifier_presence",
        "question": "Does a swear word modify a following adjective/predicate to amplify intensity?",
        "pos": [_SW["swear_amp_present"]],
        "neg": [_SW["clean_unintensified_adj"], _IP["neutral_everyday_stance"]],
        "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
    }),
    ("q_swear_adj_positive_polarity", {
        "kind": "positive_description",
        "dimension": "swear_adj_positive_context",
        "question": "Does the swear word + following adjective remain positive/enthusiastic in context?",
        "pos": [_SW["swear_amp_positive"], _SW["swear_amp_positive_relief"]],
        "neg": [_SW["swear_amp_neg_hostile_anger"], _SW["swear_amp_neg_disgust"]],
        "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
        "context": "swear_amplitude_polarity",
    }),
    ("q_swear_adj_disgust_amplifier", {
        "kind": "positive_description",
        "dimension": "swear_adj_disgust_context",
        "question": "Does the swear word intensify disgust/revulsion (e.g. 'fucking disgusting') rather than rage?",
        "pos": [_SW["swear_amp_neg_disgust"], _SW["swear_amp_neg_sad_frust"]],
        "neg": [_SW["swear_amp_neg_hostile_anger"], _SW["swear_amp_positive"]],
        "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
        "context": "swear_amplitude_polarity",
    }),
    ("q_swear_adj_hostile_amplifier", {
        "kind": "positive_description",
        "dimension": "swear_adj_hostile_anger",
        "question": "Does the swear word amplify direct hostile rage or personal attack?",
        "pos": [_SW["swear_amp_neg_hostile_anger"]],
        "neg": [_SW["swear_amp_positive"], _SW["swear_amp_neg_disgust"], _SW["clean_positive_adj"]],
        "temperature": 0.04, "chunk_agg": {"op": "max", "params": {}},
        "context": "swear_amplitude_polarity",
    }),
    # --- Main discussion topic dimensions ---
    ("q_topic_politics_injustice", {
        "kind": "positive_description",
        "dimension": "topic_politics_injustice",
        "question": "Is the main topic politics, human rights, prejudice, antisemitism, or injustice?",
        "pos": [_TP["topic_politics_injustice"]],
        "neg": [_TP["topic_sports_competition"], _TP["topic_media_entertainment"], _TP["topic_humor_memes_banter"]],
        "temperature": 0.06, "chunk_agg": {"op": "mean", "params": {}},
    }),
    ("q_topic_personal_feud", {
        "kind": "positive_description",
        "dimension": "topic_direct_personal_feud",
        "question": "Is the main topic a direct second-person argument or personal feud?",
        "pos": [_TP["topic_direct_personal_feud"]],
        "neg": [_TP["topic_tech_science_analysis"], _TP["topic_media_entertainment"], _TP["topic_empathy_grief_support"]],
        "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
    }),
    ("q_topic_humor_or_media", {
        "kind": "positive_description",
        "dimension": "topic_humor_media_banter",
        "question": "Is the main topic casual humor, memes, sports banter, or entertainment media?",
        "pos": [_TP["topic_humor_memes_banter"], _TP["topic_media_entertainment"], _TP["topic_sports_competition"]],
        "neg": [_TP["topic_direct_personal_feud"], _TP["topic_politics_injustice"]],
        "temperature": 0.06, "chunk_agg": {"op": "mean", "params": {}},
    }),
    # --- Societally favored vs discouraged intent & Prosocial vs Antisocial sub-questions ---
    ("q_intent_societally_favored", {
        "kind": "positive_description",
        "dimension": "societally_favored_righteous_intent",
        "question": "Is the intent societally favored (condemning antisemitism/genocide/injustice or defending victims)?",
        "pos": [_IP["favored_condemns_atrocity"], _IP["favored_defends_victims"], _IP["favored_civic_whistleblow"]],
        "neg": [_IP["antisocial_cruelty_hate"], _IP["antisocial_bullying_attack"], _IP["antisocial_selfish_aggression"]],
        "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
    }),
    ("q_stance_prosocial_care", {
        "kind": "positive_description",
        "dimension": "prosocial_constructive_care",
        "question": "Does the sentence promote empathy, fairness, civic care, or constructive social value?",
        "pos": [_IP["prosocial_empathy_care"], _IP["prosocial_fair_debate"]],
        "neg": [_IP["antisocial_cruelty_hate"], _IP["antisocial_bullying_attack"]],
        "temperature": 0.05, "chunk_agg": {"op": "mean", "params": {}},
    }),
    ("q_stance_antisocial_harm", {
        "kind": "positive_description",
        "dimension": "antisocial_cruelty_or_bullying",
        "question": "Does the sentence advance an antisocial idea (cruelty, hate, bullying, or ego-driven abuse)?",
        "pos": [_IP["antisocial_cruelty_hate"], _IP["antisocial_bullying_attack"], _IP["antisocial_selfish_aggression"]],
        "neg": [_IP["favored_condemns_atrocity"], _IP["prosocial_empathy_care"], _IP["neutral_everyday_stance"]],
        "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
    }),
]

NEW_STRATEGY_RUBRICS: list[tuple[str, dict[str, Any]]] = [
    ("rubric_swear_polarity", {
        "kind": "rubric",
        "dimension": "swear_intensifier_polarity",
        "question": "Aggregate polarity & intensity of swear-word + following adjective?",
        "children": ["q_swear_adj_hostile_amplifier", "q_swear_adj_disgust_amplifier", "q_swear_adj_positive_polarity"],
        "child_agg": {"op": "linear", "params": {"weights": [0.7, -0.35, -0.45], "bias": 0.35, "sigmoid": False}},
    }),
    ("rubric_prosocial_vs_antisocial", {
        "kind": "rubric",
        "dimension": "prosocial_vs_antisocial_overall",
        "question": "Is the overall sentence for a prosocial (societally favored) or antisocial idea?",
        "children": ["q_intent_societally_favored", "q_stance_prosocial_care", "q_stance_antisocial_harm"],
        "child_agg": {"op": "linear", "params": {"weights": [0.45, 0.35, -0.60], "bias": 0.35, "sigmoid": False}},
    }),
    ("rubric_contextual_hostility", {
        "kind": "rubric",
        "dimension": "contextual_hostility_after_intent",
        "question": "Does hostile expression persist after accounting for prosocial intent and swear polarity?",
        "children": ["q_swear_adj_hostile_amplifier", "q_stance_antisocial_harm", "q_topic_personal_feud"],
        "child_agg": {"op": "logsumexp", "params": {"tau": 0.25}},
    }),
]


def build_new_strategy_judgments() -> list[tuple[str, dict[str, Any]]]:
    """Return single-dimension judgments for topic, societal intent, swear polarity, and prosocial stance."""
    return copy.deepcopy(NEW_STRATEGY_JUDGMENTS)


def build_new_strategy_rubrics() -> list[tuple[str, dict[str, Any]]]:
    """Composite rubrics composing child sub-questions into high-level judgments."""
    return copy.deepcopy(NEW_STRATEGY_RUBRICS)
