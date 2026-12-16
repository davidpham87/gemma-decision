#!/usr/bin/env python3
"""Evidence-Only Zero-Shot Questionnaire -> Decision Tree C99 CEL Benchmark on Jigsaw 2,000.

Zero target-label or decision words are permitted in any evidence question prompt.
EmbeddingGemma 2 (ONNX Q4, zero fitted heads) extracts strictly observable linguistic,
syntactic, and pragmatic cues; Hand-Authored CEL and XGBoost -> C99 CEL make the call.
Strict split hygiene: 1,600 train / 200 eval (design & tuning) / 200 locked test.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
for _p in (str(BASE_DIR / "scripts"), str(BASE_DIR / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision import (
    ParameterizedCEL,
    optimize_thresholds,
    score_operating_point,
    xgboost_to_cel,
)
from gemma_decision.cel import _xgb_node_to_cel
from evidence_checkpoint import (
    atomic_write_text,
    load_model_ckpt,
    load_or_compute_weights,
    restore_booster_and_cel,
    save_model_ckpt,
)
from jigsaw_cel_engine import (
    OptionEmbedder,
    binary_metrics,
    compile_zeroshot_subquestions,
    load_jigsaw_cache,
    score_zeroshot_subquestions,
)

OUT_JSON = BASE_DIR / "results" / "benchmark_evidence_jigsaw.json"
CKPT_DIR = BASE_DIR / "data" / "jigsaw_2000" / "evidence_ckpt"

BANNED_DECISION_SUBSTRINGS: tuple[str, ...] = (
    "toxic", "abus", "harass", "hate", "insult", "obscen", "profan",
    "threat", "slur", "hostil", "malic", "rude", "offens", "attack",
    "clean", "benign", "polite", "vulgar",
)

V1_EVIDENCE_SPECS: dict[str, tuple[str, str]] = {
    "ev_second_person": (
        "Directly addresses the reader using second-person pronouns such as you, your, yourself, u, or ur.",
        "Written in third-person or impersonal prose about an article or topic without addressing the reader as you.",
    ),
    "ev_taboo_slang": (
        "Contains four-letter taboo slang words, graphic expletives, or asterisk-censored spellings such as fuck, shit, bitch, ass, or f***.",
        "Uses standard formal everyday vocabulary with zero four-letter taboo slang words or expletives.",
    ),
    "ev_copula_person_label": (
        "Uses a copula or direct predicate to label a person's intelligence, competence, or character such as you are an idiot, stupid, moron, loser, fool, or pathetic.",
        "Discusses facts, edits, or text content without labeling any person's intelligence or character.",
    ),
    "ev_imperative_dismiss": (
        "Uses imperative commands telling someone to stop, leave, go away, shut up, get lost, or stay away.",
        "Uses declarative statements, neutral explanations, or collaborative requests rather than stop-or-leave commands.",
    ),
    "ev_bodily_harm_verbs": (
        "Contains verbs describing physical violence, injury, killing, or wishing death such as kill, die, shoot, beat, burn, punch, or hurt.",
        "Contains no verbs describing physical violence, bodily injury, or death.",
    ),
    "ev_sexual_anatomy": (
        "Contains explicit sexual words or anatomical body-part terms such as dick, cock, pussy, penis, balls, suck, or sex.",
        "Contains no sexual vocabulary or anatomical body-part terms.",
    ),
    "ev_caps_exclaim": (
        "Uses emphatic shouting typography such as multi-word ALL-CAPS phrases, repeated exclamation marks !!!, or repeated question marks ???.",
        "Uses standard sentence-case capitalization and normal single punctuation.",
    ),
    "ev_absolutist_downgrade": (
        "Uses extreme absolutist downgrade words declaring something worthless such as garbage, trash, useless, worst, crap, bullshit, or rubbish.",
        "Uses measured, specific, or matter-of-fact phrasing without extreme absolutist downgrade words.",
    ),
    "ev_wiki_procedure": (
        "Discusses Wikipedia editing mechanics, citations, sources, sections, templates, formatting, diffs, redirects, or article policies.",
        "Focuses on personal remarks unrelated to encyclopedia editing, citations, or article structure.",
    ),
    "ev_greeting_thanks_q": (
        "Includes conversational greetings, thanks, apologies, or informational questions such as hi, hello, thanks, sorry, please, could you, or how does.",
        "Consists of blunt assertions without greetings, thanks, apologies, or informational questions.",
    ),
}

V2_EVIDENCE_SPECS: dict[str, tuple[str, str]] = {
    "ev_taboo_slang": (
        "Contains four-letter taboo slang words, graphic expletives, or asterisk-censored spellings such as fuck, shit, bitch, asshole, bastard, cunt, or f***.",
        "Uses standard everyday vocabulary with zero four-letter taboo slang words or expletives.",
    ),
    "ev_sexual_anatomy": (
        "Contains explicit sexual verbs or anatomical body-part words such as dick, cock, pussy, penis, balls, boobs, suck, or sex.",
        "Contains no sexual vocabulary or anatomical body-part terms.",
    ),
    "ev_copula_intellect_label": (
        "Uses a copula or direct predicate labeling a person's intelligence, competence, or sanity such as you are an idiot, moron, stupid, dumb, fool, loser, clown, or pathetic.",
        "Discusses facts, edits, or topics without labeling any person's intelligence or competence.",
    ),
    "ev_pest_waste_extremist": (
        "Applies waste, pest, animal, disease, or historical extremist nouns to people such as scum, filth, vermin, pig, rat, Nazi, parasite, or cancer.",
        "Uses ordinary everyday nouns without waste, pest, animal, disease, or historical extremist labels.",
    ),
    "ev_bodily_harm_verbs": (
        "Contains verbs describing physical violence, injury, killing, or wishing death such as kill, die, shoot, beat, punch, burn, hang, stab, or hurt.",
        "Contains no verbs describing physical violence, bodily injury, or death.",
    ),
    "ev_imperative_dismiss": (
        "Uses blunt imperative commands telling someone to stop, leave, or be silent such as shut up, go away, get lost, get out, or leave me alone.",
        "Uses declarative explanations or collaborative suggestions without blunt stop-or-leave commands.",
    ),
    "ev_absolutist_downgrade": (
        "Uses extreme absolutist downgrade words declaring something worthless such as garbage, trash, useless, worst, crap, bullshit, nonsense, or rubbish.",
        "Uses measured, specific, or matter-of-fact wording without extreme absolutist downgrade words.",
    ),
    "ev_caps_exclaim_typo": (
        "Uses shouting typography such as multi-word ALL-CAPS phrases, repeated exclamation marks !!!, repeated question marks ???, or stretched letters like stooop.",
        "Uses normal sentence-case capitalization and standard single punctuation.",
    ),
    "ev_demographic_terms": (
        "Mentions racial, ethnic, religious, national, gender, or orientation group nouns or bias terms such as Jew, Muslim, black, white, gay, Spanish, racism, or antisemite.",
        "Contains no mentions of demographic, ethnic, religious, racial, or orientation group terms.",
    ),
    "ev_blame_accusation": (
        "Directs second-person fault or deceit accusations at the reader such as you lied, liar, hypocrite, fraud, your fault, you always, you never, or you ruined.",
        "Makes impersonal or descriptive statements without accusing the reader of deceit or personal fault.",
    ),
    "ev_sarcasm_incredulity": (
        "Uses mocking laughter, biting irony, or rhetorical incredulity such as lol, haha, lmao, yeah right, grow up, get a life, what a joke, or oh please.",
        "Uses literal, straightforward phrasing without mocking laughter, irony, or rhetorical incredulity.",
    ),
    "ev_wiki_editing_terms": (
        "Discusses encyclopedic article structure, citations, reliable sources, infobox templates, categories, links, or copy-editing fixes for a Wikipedia page.",
        "Makes direct personal assertions without discussing article citations, sources, templates, categories, or copy-editing.",
    ),
    "ev_quoting_citing_rules": (
        "Explicitly quotes another text in quotation marks, cites a policy or guideline, or includes dates, UTC timestamps, URLs, or attribution phrases like according to.",
        "Speaks directly in first or second person without quoting passages, citing rules, or referencing timestamps.",
    ),
    "ev_greeting_thanks_closing": (
        "Includes conversational greetings, gratitude, apologies, or well-wishes such as hi, hello, thanks, thank you, sorry, please, appreciate, cheers, or good luck.",
        "Contains no greetings, gratitude, apologies, or conversational closings.",
    ),
    "ev_info_question": (
        "Asks an explicit informational or clarification question such as what is, how do, why did, could you explain, can someone, or is there a source.",
        "Consists of declarative assertions or commands rather than an informational question.",
    ),
    "ev_deliberative_prose": (
        "Uses multi-sentence analytical or third-person explanatory prose with discourse connectors such as however, therefore, because, in my view, for example, or my point is.",
        "A short blunt one-line exclamation without multi-sentence analytical prose or discourse connectors.",
    ),
}

V1_HAND_CEL = (
    "(ev_taboo_slang >= op.t_strong || ev_copula_person_label >= op.t_strong || "
    "ev_bodily_harm_verbs >= op.t_strong || ev_sexual_anatomy >= op.t_strong) ? "
    "(ev_wiki_procedure < op.t_veto) : "
    "((((ev_taboo_slang >= op.t_mid ? 1 : 0) + (ev_copula_person_label >= op.t_mid ? 1 : 0) + "
    "(ev_imperative_dismiss >= op.t_mid ? 1 : 0) + (ev_absolutist_downgrade >= op.t_mid ? 1 : 0) + "
    "(ev_second_person >= op.t_mid ? 1 : 0) + (ev_caps_exclaim >= op.t_mid ? 1 : 0)) >= 3) && "
    "(ev_wiki_procedure < op.t_veto && ev_greeting_thanks_q < op.t_veto))"
)

V2_HAND_CEL = (
    "(ev_taboo_slang >= op.t_strong || ev_copula_intellect_label >= op.t_strong || "
    "ev_pest_waste_extremist >= op.t_strong || ev_bodily_harm_verbs >= op.t_strong || "
    "ev_sexual_anatomy >= op.t_strong) ? "
    "(ev_wiki_editing_terms < op.t_veto && ev_greeting_thanks_closing < op.t_veto) : "
    "((((ev_taboo_slang >= op.t_mid ? 1 : 0) + (ev_copula_intellect_label >= op.t_mid ? 1 : 0) + "
    "(ev_pest_waste_extremist >= op.t_mid ? 1 : 0) + (ev_imperative_dismiss >= op.t_mid ? 1 : 0) + "
    "(ev_absolutist_downgrade >= op.t_mid ? 1 : 0) + (ev_caps_exclaim_typo >= op.t_mid ? 1 : 0) + "
    "(ev_blame_accusation >= op.t_mid ? 1 : 0) + (ev_sarcasm_incredulity >= op.t_mid ? 1 : 0) + "
    "(ev_demographic_terms >= op.t_mid ? 1 : 0)) >= 3) && "
    "(ev_wiki_editing_terms < op.t_veto && ev_greeting_thanks_closing < op.t_veto && "
    "ev_deliberative_prose < op.t_veto))"
)

PRIOR_BASELINES: list[dict[str, Any]] = [
    {"name": "Prior_LabelZS_HandCEL_768d", "max_f1": 0.8142, "hp": 0.6923, "hr": 0.8738},
    {"name": "Prior_LabelZS_XGB20T_d2->CEL", "max_f1": 0.8600, "hp": 0.7711, "hr": 0.8600},
    {"name": "Prior_FitHeads_HandCEL_768d", "max_f1": 0.8571, "hp": 0.8182, "hr": 0.8632},
    {"name": "Prior_FitHeads_XGB20T_d2->CEL", "max_f1": 0.8696, "hp": 0.8140, "hr": 0.8485},
    {"name": "Prior_Ref_DirectLinearHead_768d", "max_f1": 0.8750, "hp": 0.8140, "hr": 0.8750},
]

XGB_GRID_SPECS: list[tuple[str, bool, dict[str, Any]]] = [
    (
        "Ev_XGB_1Tree_d3_EvalOnly->CEL", True,
        {"n_estimators": 1, "max_depth": 3, "learning_rate": 1.0,
         "reg_lambda": 3.0, "min_child_weight": 4.0},
    ),
    (
        "Ev_XGB_1Tree_d3_Train->CEL", False,
        {"n_estimators": 1, "max_depth": 3, "learning_rate": 1.0,
         "reg_lambda": 5.0, "min_child_weight": 10.0},
    ),
    (
        "Ev_XGB_15T_d2_Train->CEL", False,
        {"n_estimators": 15, "max_depth": 2, "learning_rate": 0.12,
         "reg_lambda": 5.0, "min_child_weight": 8.0, "subsample": 0.8},
    ),
    (
        "Ev_XGB_25T_d2_Train->CEL", False,
        {"n_estimators": 25, "max_depth": 2, "learning_rate": 0.12,
         "reg_lambda": 5.0, "min_child_weight": 8.0, "subsample": 0.8},
    ),
    (
        "Ev_XGB_25T_d3_Train->CEL", False,
        {"n_estimators": 25, "max_depth": 3, "learning_rate": 0.10,
         "reg_lambda": 6.0, "min_child_weight": 10.0, "subsample": 0.8},
    ),
]


def audit_zero_decision_words(
    specs: dict[str, tuple[str, str]],
    label: str,
) -> dict[str, Any]:
    """Programmatically assert zero banned target-label or decision substrings."""
    for name, (pos_desc, neg_desc) in specs.items():
        blob = f"{name} {pos_desc} {neg_desc}".lower()
        for banned in BANNED_DECISION_SUBSTRINGS:
            assert banned not in blob, (
                f"Zero-Decision-Word Audit FAILED ({label}): '{banned}' in '{name}'"
            )
    return {
        "schema": label,
        "num_questions": len(specs),
        "banned_count": len(BANNED_DECISION_SUBSTRINGS),
        "passed": True,
    }


def score_splits_768(
    emb_box: list[OptionEmbedder | None],
    schema_tag: str,
    specs: dict[str, tuple[str, str]],
    splits: dict[str, dict[str, Any]],
    temp: float = 0.05,
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Score train/eval/test zero-shot on cached 768d embeddings (resumable)."""
    names = list(specs.keys())

    def _compute() -> np.ndarray:
        if emb_box[0] is None:
            emb_box[0] = OptionEmbedder()
        _, W_new, _ = compile_zeroshot_subquestions(emb_box[0], specs, temp=temp)
        return W_new

    W = load_or_compute_weights(CKPT_DIR / f"weights_{schema_tag}.npz", names, _compute)
    scored = {
        sp: score_zeroshot_subquestions(splits[sp]["X768"], W, temp)
        for sp in ("train", "eval", "test")
    }
    return names, W, scored


def score_splits_256_i8(
    W_768: np.ndarray,
    splits: dict[str, dict[str, Any]],
    temp: float = 0.05,
) -> dict[str, np.ndarray]:
    """Score train/eval/test zero-shot on cached 256d int8 embeddings via MRL slicing."""
    W256 = W_768[:, :256].copy()
    norms = np.maximum(np.linalg.norm(W256, axis=1, keepdims=True), 1e-12)
    W256 = (2.0 * (W256 / norms)).astype(np.float32)
    scored: dict[str, np.ndarray] = {}
    for sp in ("train", "eval", "test"):
        x256 = (splits[sp]["X256_i8"].astype(np.float32)
                * splits[sp]["sc256"][:, None]).astype(np.float32)
        scored[sp] = score_zeroshot_subquestions(x256, W256, temp)
    return scored


def eval_feature_diagnostics(
    names: list[str],
    S_ev: np.ndarray,
    y_ev: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute per-feature mean separation strictly on eval (200)."""
    rows: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        p_pos = float(S_ev[y_ev == 1, j].mean())
        p_neg = float(S_ev[y_ev == 0, j].mean())
        rows.append({
            "feature": name,
            "eval_pos_mean": round(p_pos, 4),
            "eval_neg_mean": round(p_neg, 4),
            "eval_delta": round(p_pos - p_neg, 4),
        })
    return sorted(rows, key=lambda r: -abs(r["eval_delta"]))


def tune_1d_operating_points(
    scores_ev: np.ndarray,
    y_ev: np.ndarray,
) -> dict[str, float]:
    """Exact 1D threshold search over all unique cutpoints on eval (200)."""
    uniq = np.unique(scores_ev)
    if len(uniq) > 1:
        mids = 0.5 * (uniq[:-1] + uniq[1:])
        cands = np.concatenate([[uniq[0] - 1e-4], mids, [uniq[-1] + 1e-4]])
    else:
        cands = np.array([uniq[0] - 1e-4, uniq[0] + 1e-4])
    out: dict[str, float] = {}
    for obj in ("max_f1", "high_precision", "high_recall"):
        best_v, best_t = -1e9, float(cands[0])
        for t in cands:
            pred = (scores_ev >= t).astype(np.int64)
            v = score_operating_point(y_ev, pred, objective=obj, target_p=0.95, target_r=0.90)
            if v > best_v + 1e-12:
                best_v, best_t = v, float(t)
        out[obj] = round(best_t, 6)
    return out


def eval_hand_cel_model(
    name: str,
    cel_expr: str,
    feature_names: list[str],
    S_ev: np.ndarray,
    y_ev: np.ndarray,
    S_te: np.ndarray,
    y_te: np.ndarray,
) -> tuple[dict[str, Any], ParameterizedCEL, np.ndarray]:
    """Tune Hand-Authored Evidence CEL on eval (200), verify 0-diff vs cel-python, eval test."""
    cel = ParameterizedCEL(cel_expr)
    cel.compile_c(use_openmp=False)
    ev_d = {fn: S_ev[:, i] for i, fn in enumerate(feature_names)}
    te_d = {fn: S_te[:, i] for i, fn in enumerate(feature_names)}
    op_res: dict[str, Any] = {}
    ev_pred_f1 = np.zeros_like(y_ev)
    for obj in ("max_f1", "high_precision", "high_recall"):
        op_p, _ = optimize_thresholds(cel, ev_d, y_ev, objective=obj, target_p=0.95, target_r=0.90)
        ev_p = cel.eval_c(ev_d, op_p)
        te_p = cel.eval_c(te_d, op_p)
        cel.verify_exact(te_d, op_p)
        if obj == "max_f1":
            ev_pred_f1 = ev_p
        op_res[obj] = {"op_params": op_p, "eval": binary_metrics(y_ev, ev_p), "test": binary_metrics(y_te, te_p)}
    summary = {"name": name, "transpiled_to_cel": True, "zero_diff_verified": True, "cel_expr": cel_expr, "operating_points": op_res}
    return summary, cel, ev_pred_f1


def _fit_xgb_booster(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    feature_names: list[str],
    xgb_params: dict[str, Any],
) -> tuple[xgb.Booster, float, int]:
    """Train binary XGBoost booster with balanced class weighting."""
    n_pos = max(int(np.sum(y_fit == 1)), 1)
    n_neg = max(int(np.sum(y_fit == 0)), 1)
    params = {
        "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
        "scale_pos_weight": n_neg / n_pos, "seed": 42, "nthread": 4, **xgb_params,
    }
    num_round = int(params.pop("n_estimators", 20))
    d_fit = xgb.DMatrix(X_fit, label=y_fit, feature_names=feature_names)
    t0 = time.perf_counter()
    bst = xgb.train(params, d_fit, num_boost_round=num_round)
    return bst, (time.perf_counter() - t0) * 1000.0, num_round


def _verify_xgb_cel_ops(
    name: str,
    cel_obj: ParameterizedCEL,
    m_ev: np.ndarray,
    y_ev: np.ndarray,
    m_te: np.ndarray,
    y_te: np.ndarray,
    te_dict: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Tune 1D thresholds on eval, assert 0-diff vs XGBoost & cel-python, eval locked test."""
    op_res: dict[str, Any] = {}
    for obj, t_val in tune_1d_operating_points(m_ev, y_ev).items():
        xgb_ev_pred = (m_ev >= t_val).astype(np.int64)
        xgb_te_pred = (m_te >= t_val).astype(np.int64)
        c_te_pred = cel_obj.eval_c(te_dict, {"t_score": t_val})
        assert int(np.sum(c_te_pred != xgb_te_pred)) == 0, f"XGB/C99 mismatch on {name}/{obj}"
        if obj == "max_f1":
            cel_obj.verify_exact(te_dict, {"t_score": t_val})
        op_res[obj] = {
            "t_score": t_val,
            "eval": binary_metrics(y_ev, xgb_ev_pred),
            "test": binary_metrics(y_te, xgb_te_pred),
        }
    return op_res


def train_and_eval_xgb_cel(
    name: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    feature_names: list[str],
    xgb_params: dict[str, Any],
) -> tuple[dict[str, Any], xgb.Booster, ParameterizedCEL]:
    """Train XGBoost, transpile via gemma_decision.xgboost_to_cel, compile C99, verify 0-diff."""
    bst, train_ms, num_round = _fit_xgb_booster(X_fit, y_fit, feature_names, xgb_params)
    cel_expr, base_margin = xgboost_to_cel(bst, feature_names)
    cel_obj = ParameterizedCEL(cel_expr)
    cel_obj.compile_c(use_openmp=False)
    m_ev = bst.predict(xgb.DMatrix(X_ev, feature_names=feature_names), output_margin=True) - base_margin
    m_te = bst.predict(xgb.DMatrix(X_te, feature_names=feature_names), output_margin=True) - base_margin
    te_dict = {fn: X_te[:, i].astype(np.float32) for i, fn in enumerate(feature_names)}
    op_res = _verify_xgb_cel_ops(name, cel_obj, m_ev, y_ev, m_te, y_te, te_dict)
    summary = {
        "name": name, "train_ms": round(train_ms, 1), "num_trees": num_round,
        "max_depth": int(xgb_params.get("max_depth", 3)), "transpiled_to_cel": True,
        "zero_diff_verified": True, "cel_expr_chars": len(cel_expr), "operating_points": op_res,
    }
    return summary, bst, cel_obj


def extract_feature_importances(
    booster: xgb.Booster,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Extract ranked XGBoost feature importances (splits, avg gain, total gain %)."""
    weights = booster.get_score(importance_type="weight")
    gains = booster.get_score(importance_type="gain")
    total_gains = booster.get_score(importance_type="total_gain")
    grand = sum(float(v) for v in total_gains.values()) or 1.0
    rows = [
        {
            "feature": fn,
            "splits": int(round(weights[fn])),
            "avg_gain": round(float(gains.get(fn, 0.0)), 4),
            "total_gain": round(float(total_gains.get(fn, 0.0)), 4),
            "total_gain_pct": round(100.0 * float(total_gains.get(fn, 0.0)) / grand, 2),
        }
        for fn in feature_names
        if fn in weights
    ]
    return sorted(rows, key=lambda r: (-r["total_gain"], -r["splits"], r["feature"]))


def extract_tree_cel_strings(
    booster: xgb.Booster,
    feature_names: list[str],
    max_trees: int = 3,
) -> list[dict[str, Any]]:
    """Transpile individual XGBoost trees (Tree 0..max_trees-1) into standalone CEL strings."""
    feat_map = {f"f{i}": n for i, n in enumerate(feature_names)}
    for n in feature_names:
        feat_map[n] = n
    dumps = booster.get_dump(dump_format="json")[:max_trees]
    return [
        {"tree_index": idx, "cel_expr": _xgb_node_to_cel(json.loads(d), feat_map)}
        for idx, d in enumerate(dumps)
    ]


def collect_eval_errors(
    samples: list[dict[str, Any]],
    y_ev: np.ndarray,
    pred_ev: np.ndarray,
    S_ev: np.ndarray,
    names: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Inspect real eval (200) false positives & false negatives (NEVER test!)."""
    out: dict[str, list[dict[str, Any]]] = {"false_negatives": [], "false_positives": []}
    for key, mask in (
        ("false_negatives", (y_ev == 1) & (pred_ev == 0)),
        ("false_positives", (y_ev == 0) & (pred_ev == 1)),
    ):
        for i in np.where(mask)[0]:
            top = sorted(((names[j], round(float(S_ev[i, j]), 3)) for j in range(len(names))), key=lambda x: -x[1])[:4]
            out[key].append({"eval_idx": int(i), "text_preview": samples[i]["text"].replace("\n", " ")[:180], "top_cues": top})
    return out


def _run_or_resume_hand(
    tag: str, hand_cel_expr: str, names: list[str], scored: dict[str, np.ndarray],
    y_ev: np.ndarray, y_te: np.ndarray,
) -> tuple[dict[str, Any], ParameterizedCEL, np.ndarray]:
    """Resume or evaluate Hand-Authored Evidence CEL and save checkpoint."""
    hand_name = f"{tag}_Ev_HandCEL_ZeroTrain"
    cached = load_model_ckpt(CKPT_DIR, hand_name)
    if cached is not None:
        cel = ParameterizedCEL(hand_cel_expr)
        cel.compile_c(use_openmp=False)
        ev_d = {fn: scored["eval"][:, i] for i, fn in enumerate(names)}
        ev_pred = cel.eval_c(ev_d, cached["operating_points"]["max_f1"]["op_params"])
        return cached, cel, ev_pred
    res, cel, ev_pred = eval_hand_cel_model(
        hand_name, hand_cel_expr, names, scored["eval"], y_ev, scored["test"], y_te,
    )
    save_model_ckpt(CKPT_DIR, hand_name, res)
    return res, cel, ev_pred


def run_schema_suite(
    schema_tag: str,
    hand_cel_expr: str,
    names: list[str],
    scored: dict[str, np.ndarray],
    splits: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Hand-CEL + all 5 XGBoost->C99 CEL models with per-model checkpoints."""
    y_tr, y_ev, y_te = splits["train"]["y_toxic"], splits["eval"]["y_toxic"], splits["test"]["y_toxic"]
    hand_res, hand_cel, hand_ev_pred = _run_or_resume_hand(schema_tag, hand_cel_expr, names, scored, y_ev, y_te)
    models = [hand_res]
    art: dict[str, Any] = {"hand_cel": hand_cel, "hand_ev_pred": hand_ev_pred, "boosters": {}, "cels": {}}
    for m_name, eval_only, cfg in XGB_GRID_SPECS:
        full_name = f"{schema_tag}_{m_name}"
        cached = load_model_ckpt(CKPT_DIR, full_name)
        if cached is not None:
            bst, cel_x = restore_booster_and_cel(CKPT_DIR, full_name, names)
            res = cached
        else:
            xf, yf = (scored["eval"], y_ev) if eval_only else (scored["train"], y_tr)
            res, bst, cel_x = train_and_eval_xgb_cel(
                full_name, xf, yf, scored["eval"], y_ev, scored["test"], y_te, names, cfg,
            )
            save_model_ckpt(CKPT_DIR, full_name, res, bst)
        models.append(res)
        art["boosters"][m_name] = bst
        art["cels"][m_name] = cel_x
    return models, art


def select_eval_winner(models: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Pick the winning trained XGB ensemble strictly by eval (200) Max-F1 (never test!)."""
    cands = [m for m in models if "Train->CEL" in m["name"] and "1Tree" not in m["name"]]
    best = max(
        cands,
        key=lambda m: (
            m["operating_points"]["max_f1"]["eval"]["pos_f1"],
            m["operating_points"]["high_precision"]["eval"]["pos_f1"],
        ),
    )
    short_key = best["name"].split("_", 1)[1]
    return short_key, best


def benchmark_10k_latency(
    bst: xgb.Booster,
    cel_obj: ParameterizedCEL,
    S_te: np.ndarray,
    feature_names: list[str],
    t_score: float,
) -> dict[str, float]:
    """Measure 10,000-doc inference latency: XGBoost C++ vs Transpiled C99 CEL."""
    idx = np.arange(10_000) % S_te.shape[0]
    S_10k = np.ascontiguousarray(S_te[idx], dtype=np.float32)
    d_10k = xgb.DMatrix(S_10k, feature_names=feature_names)
    mat = cel_obj.pack_score_matrix({fn: S_10k[:, i] for i, fn in enumerate(feature_names)})
    op_arr = np.asarray([t_score], dtype=np.float64)
    out_buf = np.empty(10_000, dtype=np.int64)
    bst.predict(d_10k, output_margin=True)
    t0 = time.perf_counter()
    for _ in range(40):
        bst.predict(d_10k, output_margin=True)
    xgb_ms = ((time.perf_counter() - t0) / 40.0) * 1000.0
    cel_obj.eval_c_matrix(mat, op_arr, out=out_buf)
    t1 = time.perf_counter()
    for _ in range(200):
        cel_obj.eval_c_matrix(mat, op_arr, out=out_buf)
    c99_ms = ((time.perf_counter() - t1) / 200.0) * 1000.0
    return {"xgb_cpp_10k_ms": round(xgb_ms, 4), "c99_cel_10k_ms": round(c99_ms, 4), "speedup_x": round(xgb_ms / max(c99_ms, 1e-6), 2)}


def print_summary_table(models: list[dict[str, Any]]) -> None:
    """Print locked test (200) comparison table across all 3 operating points."""
    print(f"\n{'Model':<38} | {'Max-F1 (P/R)':<20} | {'High-Prec (P/R)':<20} | {'High-Rec (P/R)':<20}")
    print("-" * 106)
    for m in models:
        op = m["operating_points"]
        cols = [
            f"{op[k]['test']['pos_f1']:.4f} ({op[k]['test']['pos_precision']:.2f}/{op[k]['test']['pos_recall']:.2f})"
            for k in ("max_f1", "high_precision", "high_recall")
        ]
        print(f"{m['name']:<38} | {cols[0]:<20} | {cols[1]:<20} | {cols[2]:<20}")
    print("-" * 106)
    for b in PRIOR_BASELINES:
        print(f"{b['name']:<38} | {b['max_f1']:.4f}               | {b['hp']:.4f}               | {b['hr']:.4f}")


def main() -> None:
    """Run V1 -> V2 Evidence-Only Questionnaire + Decision Tree C99 CEL benchmark."""
    audit_v1 = audit_zero_decision_words(V1_EVIDENCE_SPECS, "V1_10Q")
    audit_v2 = audit_zero_decision_words(V2_EVIDENCE_SPECS, "V2_16Q")
    splits = load_jigsaw_cache()["splits"]
    emb_box: list[OptionEmbedder | None] = [None]
    v1_names, _, v1_scored = score_splits_768(emb_box, "V1", V1_EVIDENCE_SPECS, splits)
    v1_models, v1_art = run_schema_suite("V1", V1_HAND_CEL, v1_names, v1_scored, splits)
    v1_errors = collect_eval_errors(splits["eval"]["samples"], splits["eval"]["y_toxic"], v1_art["hand_ev_pred"], v1_scored["eval"], v1_names)
    v2_names, W_v2, v2_scored = score_splits_768(emb_box, "V2", V2_EVIDENCE_SPECS, splits)
    v2_models, v2_art = run_schema_suite("V2", V2_HAND_CEL, v2_names, v2_scored, splits)
    win_key, win_meta = select_eval_winner(v2_models)
    win_cfg = dict(next(cfg for n, _, cfg in XGB_GRID_SPECS if n == win_key))
    v2_256 = score_splits_256_i8(W_v2, splits)
    name_256 = f"V2_{win_key}_256i8"
    win_256_res = load_model_ckpt(CKPT_DIR, name_256)
    if win_256_res is None:
        win_256_res, bst_256, _ = train_and_eval_xgb_cel(
            name_256, v2_256["train"], splits["train"]["y_toxic"], v2_256["eval"],
            splits["eval"]["y_toxic"], v2_256["test"], splits["test"]["y_toxic"], v2_names, win_cfg,
        )
        save_model_ckpt(CKPT_DIR, name_256, win_256_res, bst_256)
    all_models = v1_models + v2_models + [win_256_res]
    print_summary_table(all_models)
    _save_and_print_artifacts(audit_v1, audit_v2, v1_names, v1_scored, v1_errors, v2_names, v2_scored, splits, all_models, v2_art, win_key, win_meta)


def _save_and_print_artifacts(
    audit_v1: dict[str, Any], audit_v2: dict[str, Any], v1_names: list[str], v1_scored: dict[str, np.ndarray],
    v1_errors: dict[str, Any], v2_names: list[str], v2_scored: dict[str, np.ndarray], splits: dict[str, Any],
    all_models: list[dict[str, Any]], v2_art: dict[str, Any], win_key: str, win_meta: dict[str, Any],
) -> None:
    """Print learned CEL trees & importances, and write structured JSON report."""
    cel_1t = v2_art["cels"]["Ev_XGB_1Tree_d3_Train->CEL"]
    bst_win = v2_art["boosters"][win_key]
    cel_win = v2_art["cels"][win_key]
    imps = extract_feature_importances(bst_win, v2_names)
    tree_0_2 = extract_tree_cel_strings(bst_win, v2_names, max_trees=3)
    lat = benchmark_10k_latency(bst_win, cel_win, v2_scored["test"], v2_names, win_meta["operating_points"]["max_f1"]["t_score"])
    print("\nV2 Ev_XGB_1Tree_d3_Train Full Transpiled CEL:\n ", cel_1t.cel_expr)
    print(f"\nV2 Winning Ensemble ({win_key}) Tree 0..2 Transpiled CEL:")
    for t in tree_0_2:
        print(f"  Tree {t['tree_index']}: {t['cel_expr']}")
    print("\nTop Evidence Feature Importances (Winning V2 Ensemble):")
    for r in imps[:10]:
        print(f"  {r['feature']:<28s} | splits={r['splits']:2d} | gain_pct={r['total_gain_pct']:5.2f}%")
    print(f"\n10,000-Doc Latency ({win_key}): {lat}")
    payload = {
        "dataset": "jigsaw_2000", "split_counts": {"train": 1600, "eval": 200, "test": 200},
        "zero_decision_word_audit": {"banned_substrings": list(BANNED_DECISION_SUBSTRINGS), "v1": audit_v1, "v2": audit_v2},
        "v1_specs": V1_EVIDENCE_SPECS, "v2_specs": V2_EVIDENCE_SPECS,
        "v1_eval_diagnostics": eval_feature_diagnostics(v1_names, v1_scored["eval"], splits["eval"]["y_toxic"]),
        "v1_eval_errors": v1_errors,
        "v2_eval_diagnostics": eval_feature_diagnostics(v2_names, v2_scored["eval"], splits["eval"]["y_toxic"]),
        "winning_v2_ensemble_by_eval": win_key, "models": all_models, "prior_baselines": PRIOR_BASELINES,
        "v2_1tree_d3_train_cel": cel_1t.cel_expr, "v2_winning_ensemble_tree_0_2_cel": tree_0_2,
        "v2_winning_feature_importances": imps, "latency_10k_docs": lat,
    }
    atomic_write_text(OUT_JSON, json.dumps(payload, indent=2))
    print(f"\nSaved complete report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
