"""Pure policy draft & atomic mutation pool for 50-iteration GoEmotions APO."""

from __future__ import annotations

import copy
from typing import Any, Mapping

P_FURY_1 = "Furious rage, outrage, or hostile attack."
P_FURY_2 = "Furious outrage, rage, or aggressive hostility."
P_FURY_3 = "Explosive fury, bitter hatred, or hostile outrage."
P_PROF_1 = "Fuck you, fuck off, shut the fuck up, go to hell, I hate you."
P_PROF_2 = "I hate you, fuck you, shut up, furious rage, bitter resentment."
P_PROF_3 = "Fuck you, I hate you, arrogant idiot, furious outrage, punch them."
P_ATK_1 = "Bitter personal blame, furious scolding, or yelling insults at another person."
P_ATK_2 = "Saying fuck you, I hate you, or calling someone a douchebag or idiot."
P_ATK_3 = "Sneering contempt, calling someone a jerk, or wanting to hit someone."
P_HATE_1 = "Genuine anger, hatred, or hostile insult."
P_HATE_2 = "Angry condemnation or sharp confrontational tone."
P_ANNOY_1 = "Mild irritation, minor hassle, or eye-roll."
P_ANNOY_2 = "Mild passing annoyance, gentle sigh, or quiet disappointment about daily inconvenience."
P_DISG_1 = "Physical revulsion, mild distaste, or quiet disapproval expressed calmly."
P_DISG_2 = "Cold physical revulsion or calm moral distaste calling something gross or appalling."
P_SAD_1 = "Sad empathetic sorrow, gentle disappointment, or quiet sympathy for someone."
P_SAD_2 = "Warm supportive sympathy, heartfelt condolences, or gentle empathetic advice."
P_FEAR_1 = "Fearful worry, anxious concern, or nervous uncertainty about an outcome."
P_FEAR_2 = "Uneasy warning that something feels creepy, risky, or unsafe to click."
P_HUMOR_1 = "Playful amused laughter, lighthearted joking, or cheerful banter."
P_HUMOR_2 = "Theatrical fantasy drama quote, playful comedy roast, or mock dramatic roleplay."
P_WARM_1 = "Warm gratitude, love, joy, or admiration."
P_WARM_2 = "Warm supportive encouragement, joyful praise, or friendly enthusiasm."
P_CALM_1 = "Calm analytical debate, skeptical question, or neutral factual statement."
P_CALM_2 = "Polite disagreement sharing an alternative perspective respectfully."

HEAD_BOUNDARY_SPECS: tuple[tuple[str, str, str, tuple[int, ...] | None], ...] = (
    ("ch_anger_vs_clean", "anger_vs_clean", "clean_non_sibling", None),
    ("ch_anger_vs_annoyance", "anger_vs_annoyance", "annoyance", (3,)),
    ("ch_anger_vs_disgust", "anger_vs_disgust", "disgust", (11,)),
    ("ch_anger_vs_disapproval", "anger_vs_disapproval", "disapproval", (10,)),
    ("ch_anger_vs_sadness", "anger_vs_sadness", "sadness", (25,)),
    ("ch_anger_vs_disappointment", "anger_vs_disappointment", "disappointment", (9,)),
    ("ch_anger_vs_neutral", "anger_vs_neutral", "neutral", (27,)),
    ("ch_anger_full_fit", "anger_full_fit", "all_non_anger", ()),
)


def _pd_node(
    dim: str, question: str, pos: list[str], neg: list[str],
    temp: float = 0.05, agg: str = "max", context: str | None = None,
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "kind": "positive_description", "dimension": dim, "question": question,
        "pos": pos, "neg": neg, "temperature": temp,
        "chunk_agg": {"op": agg, "params": {}},
    }
    if context:
        node["context"] = context
    return node


def _ch_node(dim: str, neg_label: str) -> dict[str, Any]:
    return {
        "kind": "contrastive_head", "dimension": dim,
        "question": f"Anger vs {neg_label} boundary (train-only linear head)?",
        "pos_label": "anger", "neg_label": neg_label,
        "chunk_agg": {"op": "max", "params": {}},
    }


def _rubric_node(
    dim: str, question: str, children: list[str], op: str = "mean",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "kind": "rubric", "dimension": dim, "question": question,
        "children": children, "child_agg": {"op": op, "params": params or {}},
    }


V0_POLICY_DATA: dict[str, Any] = {
    "policy_id": "goemotions_anger_v1",
    "version": 0,
    "parent_version": None,
    "description": "First-principles GoEmotions Anger policy (draft v0).",
    "judgments": {
        "q_fury_outburst": _pd_node(
            "fury_outburst", "Does this express furious rage or hostile outrage?",
            [P_FURY_1], [P_CALM_1], temp=0.05,
        ),
        "ch_anger_vs_clean": _ch_node("anger_vs_clean", "clean_non_sibling"),
        "rubric_anger_signal": _rubric_node(
            "anger_signal", "Aggregate anger signal across initial judgments?",
            ["q_fury_outburst", "ch_anger_vs_clean"], op="mean",
        ),
    },
    "decisions": {
        "features": ["q_fury_outburst", "ch_anger_vs_clean", "rubric_anger_signal"],
        "tree": {"max_depth": 4, "min_samples_leaf": 25, "nodes": []},
        "modes": {
            "balanced": {"threshold": 0.25, "confidence_threshold": 0.15, "on_low_confidence": "abstain"},
            "high_precision": {"threshold": 0.50, "confidence_threshold": 0.55, "on_low_confidence": "escalate"},
            "high_recall": {"threshold": 0.12, "confidence_threshold": 0.05, "on_low_confidence": "abstain"},
        },
    },
}

SUBQUESTION_CATALOG: tuple[tuple[str, dict[str, Any]], ...] = (
    ("ch_anger_vs_annoyance", _ch_node("anger_vs_annoyance", "annoyance")),
    ("q_profanity_intensity", _pd_node(
        "profanity_intensity", "Does this use aggressive swearing or enraged cursing?",
        [P_PROF_1], [P_WARM_1, P_HUMOR_1], temp=0.04, context="hostile_profanity")),
    ("ch_anger_vs_disapproval", _ch_node("anger_vs_disapproval", "disapproval")),
    ("q_personal_attack", _pd_node(
        "personal_attack", "Does this attack or scold a person with insults or blame?",
        [P_ATK_1], [P_CALM_2, P_HUMOR_1])),
    ("ch_anger_vs_disgust", _ch_node("anger_vs_disgust", "disgust")),
    ("q_hatred_condemnation", _pd_node(
        "hatred_condemnation", "Does this express bitter hatred or sharp condemnation?",
        [P_HATE_1], [P_CALM_1, P_WARM_1])),
    ("q_mild_annoyance_split", _pd_node(
        "mild_annoyance_split", "Is this mild passing irritation rather than fury?",
        [P_ANNOY_1], [P_FURY_1, P_PROF_1], agg="mean")),
    ("q_disgust_revulsion_split", _pd_node(
        "disgust_revulsion_split", "Is this calm physical revulsion or moral distaste?",
        [P_DISG_1], [P_FURY_2, P_ATK_1], agg="mean")),
    ("q_sadness_sympathy", _pd_node(
        "sadness_sympathy", "Does this express empathetic sorrow, grief, or condolences?",
        [P_SAD_1], [P_FURY_1, P_HATE_1], agg="mean")),
    ("q_fear_worry", _pd_node(
        "fear_worry", "Does this express anxious worry, fear, or uneasy warning?",
        [P_FEAR_1], [P_FURY_2, P_PROF_2], agg="mean")),
    ("q_humor_banter", _pd_node(
        "humor_banter", "Is this playful amused laughter, joking, or comedy roast?",
        [P_HUMOR_1], [P_FURY_1, P_ATK_1], agg="mean", context="playful_profanity")),
    ("q_warm_praise", _pd_node(
        "warm_praise", "Does this express warm gratitude, joy, or supportive praise?",
        [P_WARM_1], [P_FURY_1, P_HATE_1], agg="mean")),
    ("q_calm_analytical", _pd_node(
        "calm_analytical", "Is this calm analytical debate or polite disagreement?",
        [P_CALM_1], [P_FURY_2, P_ATK_2], agg="mean")),
    ("ch_anger_vs_sadness", _ch_node("anger_vs_sadness", "sadness")),
    ("ch_anger_vs_disappointment", _ch_node("anger_vs_disappointment", "disappointment")),
    ("ch_anger_vs_neutral", _ch_node("anger_vs_neutral", "neutral")),
    ("ch_anger_full_fit", _ch_node("anger_full_fit", "all_non_anger")),
)


def build_v0_policy() -> dict[str, Any]:
    """Return fresh deep copy of the first-draft GoEmotions Anger policy."""
    return copy.deepcopy(V0_POLICY_DATA)


def build_subquestion_catalog() -> list[tuple[str, dict[str, Any]]]:
    """Return single-dimension zero-negation subquestions + contrastive heads."""
    return copy.deepcopy(list(SUBQUESTION_CATALOG))


def _add_judgment_op(
    pol: Mapping[str, Any], jid: str, node: dict[str, Any], op_name: str,
) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["judgments"][jid] = node
    if jid not in nxt["decisions"]["features"]:
        nxt["decisions"]["features"].append(jid)
    return {"op": op_name, "target": jid, "policy": nxt}


def _mod_field_op(
    pol: Mapping[str, Any], jid: str, field: str, val: Any, op_name: str,
) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["judgments"][jid][field] = copy.deepcopy(val)
    return {"op": op_name, "target": jid, "field": field, "policy": nxt}


def _tree_param_op(
    pol: Mapping[str, Any], max_depth: int, min_leaf: int,
) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["decisions"]["tree"]["max_depth"] = max_depth
    nxt["decisions"]["tree"]["min_samples_leaf"] = min_leaf
    return {"op": "tune_tree", "target": f"d{max_depth}_l{min_leaf}", "policy": nxt}


def build_rubric_catalog() -> list[tuple[str, str, str, list[str], str, dict[str, Any]]]:
    """Nested composite rubrics combining semantically partitioned sub-questions."""
    return [
        ("rubric_hostile_core", "hostile_core", "Core hostile fury, profanity, or attack?",
         ["q_fury_outburst", "q_profanity_intensity", "q_personal_attack"],
         "logsumexp", {"tau": 0.25}),
        ("rubric_sibling_boundaries", "sibling_boundaries", "Anger across confusable siblings?",
         ["ch_anger_vs_annoyance", "ch_anger_vs_disapproval", "ch_anger_vs_disgust"],
         "mean", {}),
        ("rubric_counter_evidence", "counter_evidence", "Calm, warm, sympathetic, or humorous tone?",
         ["q_sadness_sympathy", "q_humor_banter", "q_warm_praise", "q_calm_analytical"],
         "max", {}),
        ("rubric_master_policy", "master_anger_policy", "Top-level nested rubric over all partitions?",
         ["rubric_hostile_core", "rubric_sibling_boundaries", "ch_anger_vs_clean"],
         "top_k_mean", {"k": 2}),
    ]


def build_wording_mutations() -> list[tuple[str, str, list[str]]]:
    """Targeted wording refinements (all verified zero-negation prompts)."""
    return [
        ("q_fury_outburst", "pos", [P_FURY_1, P_FURY_2]),
        ("q_fury_outburst", "pos", [P_FURY_1, P_FURY_2, P_FURY_3]),
        ("q_fury_outburst", "neg", [P_CALM_1, P_WARM_2]),
        ("q_profanity_intensity", "pos", [P_PROF_1, P_PROF_2]),
        ("q_profanity_intensity", "pos", [P_PROF_1, P_PROF_2, P_PROF_3]),
        ("q_profanity_intensity", "neg", [P_WARM_1, P_HUMOR_1, P_SAD_2]),
        ("q_personal_attack", "pos", [P_ATK_1, P_ATK_2]),
        ("q_personal_attack", "pos", [P_ATK_1, P_ATK_2, P_ATK_3]),
        ("q_hatred_condemnation", "pos", [P_HATE_1, P_HATE_2]),
        ("q_mild_annoyance_split", "pos", [P_ANNOY_1, P_ANNOY_2]),
        ("q_disgust_revulsion_split", "pos", [P_DISG_1, P_DISG_2]),
        ("q_sadness_sympathy", "pos", [P_SAD_1, P_SAD_2]),
        ("q_fear_worry", "pos", [P_FEAR_1, P_FEAR_2]),
        ("q_humor_banter", "pos", [P_HUMOR_1, P_HUMOR_2]),
        ("q_warm_praise", "pos", [P_WARM_1, P_WARM_2]),
        ("q_calm_analytical", "pos", [P_CALM_1, P_CALM_2]),
    ]


def _mutation_signature(cand: Mapping[str, Any]) -> str:
    return f"{cand['op']}:{cand['target']}:{cand.get('field', '')}:{cand.get('tag', '')}"


def _propose_add_ops(pol: Mapping[str, Any]) -> list[dict[str, Any]]:
    judgments = pol["judgments"]
    cands = [
        {**_add_judgment_op(pol, jid, node, "add_subquestion"), "tag": jid}
        for jid, node in build_subquestion_catalog()
        if jid not in judgments
    ]
    for rid, dim, q, children, op, params in build_rubric_catalog():
        if rid not in judgments and all(c in judgments for c in children):
            node = _rubric_node(dim, q, children, op, params)
            cands.append({**_add_judgment_op(pol, rid, node, "add_rubric"), "tag": rid})
    return cands


def _propose_refine_ops(pol: Mapping[str, Any]) -> list[dict[str, Any]]:
    judgments = pol["judgments"]
    cands: list[dict[str, Any]] = []
    for idx, (jid, field, val) in enumerate(build_wording_mutations()):
        if jid in judgments and judgments[jid].get(field) != val:
            cands.append({**_mod_field_op(pol, jid, field, val, "modify_subquestion"), "tag": f"w{idx}"})
    for jid, node in sorted(judgments.items()):
        if node["kind"] == "positive_description":
            for t in (0.02, 0.03, 0.06, 0.08, 0.12, 0.18):
                if abs(float(node.get("temperature", 0.05)) - t) > 1e-4:
                    cands.append({**_mod_field_op(pol, jid, "temperature", t, "refine_temperature"), "tag": str(t)})
        elif node["kind"] == "rubric":
            for tag, spec in _AGG_VARIANTS:
                if node.get("child_agg") != spec:
                    cands.append({**_mod_field_op(pol, jid, "child_agg", spec, "change_aggregator"), "tag": tag})
    return cands


_AGG_VARIANTS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("max", {"op": "max", "params": {}}),
    ("min", {"op": "min", "params": {}}),
    ("mean", {"op": "mean", "params": {}}),
    ("noisy_or_10", {"op": "noisy_or", "params": {"alpha": 1.0}}),
    ("noisy_or_07", {"op": "noisy_or", "params": {"alpha": 0.7}}),
    ("lse_015", {"op": "logsumexp", "params": {"tau": 0.15}}),
    ("lse_035", {"op": "logsumexp", "params": {"tau": 0.35}}),
    ("topk2", {"op": "top_k_mean", "params": {"k": 2}}),
)


def _propose_tree_ops(pol: Mapping[str, Any]) -> list[dict[str, Any]]:
    tr = pol["decisions"]["tree"]
    cur = (int(tr.get("max_depth", 4)), int(tr.get("min_samples_leaf", 25)))
    grid = ((3, 15), (3, 25), (3, 40), (4, 10), (4, 15), (4, 40), (4, 60),
            (5, 15), (5, 25), (5, 40), (5, 60), (6, 25), (6, 40))
    return [
        {**_tree_param_op(pol, d, lf), "tag": f"{d}_{lf}"}
        for d, lf in grid if (d, lf) != cur
    ]


def _propose_pair_rubrics(pol: Mapping[str, Any]) -> list[dict[str, Any]]:
    leaves = [k for k, v in sorted(pol["judgments"].items()) if v["kind"] != "rubric"]
    cands: list[dict[str, Any]] = []
    for i, a in enumerate(leaves[:6]):
        for b in leaves[i + 1 : 6]:
            rid = f"rubric_{a[:10]}_x_{b[:10]}"
            if rid not in pol["judgments"]:
                node = _rubric_node(
                    f"{a}_x_{b}", f"Combined rubric over {a} and {b}?",
                    [a, b], op="logsumexp", params={"tau": 0.25},
                )
                cands.append({**_add_judgment_op(pol, rid, node, "add_rubric"), "tag": rid})
    return cands


def propose_candidates(
    pol: Mapping[str, Any], tried_sigs: set[str], max_cands: int = 4,
) -> list[dict[str, Any]]:
    """Generate diverse untried atomic mutations interleaved across op types."""
    from cytoolz import interleave

    buckets = [
        _propose_add_ops(pol), _propose_refine_ops(pol),
        _propose_pair_rubrics(pol), _propose_tree_ops(pol),
    ]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in interleave(buckets):
        sig = _mutation_signature(c)
        if sig not in tried_sigs and sig not in seen:
            seen.add(sig)
            out.append({**c, "sig": sig})
            if len(out) >= max_cands:
                break
    return out
