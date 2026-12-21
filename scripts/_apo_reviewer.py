"""Reviewer-facing validation, exact stack replay, and explanations for APO."""

from __future__ import annotations

import copy
import re
from typing import Any, Mapping, Sequence

import numpy as np

from gemma_decision.policy import (
    aggregate_matrix,
    apply_policy_diff,
    evaluate_policy_soa,
    validate_policy,
)

STACK_FORMAT_VERSION = 1
_OPAQUE_LABEL = re.compile(r"^(?:fp|fn)_cl\d+$", re.IGNORECASE)
_OPAQUE_QUESTION = re.compile(r"^(?:iter\s+\d+|rubric\s+\S+)\??$", re.IGNORECASE)


def clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def reviewer_question(pos: str, neg: str) -> str:
    return f'Which description better matches the comment: "{clean_text(pos)}" or "{clean_text(neg)}"?'


def learned_head_question(error_kind: str, cluster_id: int) -> str:
    if error_kind == "fp":
        return "Does the comment match the learned toxic pattern that distinguishes toxic comments from clean comments near the false-positive error cluster?"
    return "Does the comment match the learned missed-toxic pattern that distinguishes toxic comments near the false-negative error cluster from clean comments?"


def _contains_node_id(question: str, nid: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(nid)}(?![A-Za-z0-9_])"
    return re.search(pattern, question, flags=re.IGNORECASE) is not None


def _question_errors(nid: str, node: Mapping[str, Any]) -> list[str]:
    question = clean_text(node.get("question"))
    errors = []
    if len(question) < 20:
        errors.append(f"{nid}: question must be explicit and at least 20 characters")
    if not question.endswith("?"):
        errors.append(f"{nid}: question must end with '?'")
    if _contains_node_id(question, nid):
        errors.append(f"{nid}: question must not contain its node ID")
    if ".?" in question or _OPAQUE_QUESTION.match(question):
        errors.append(f"{nid}: question is truncated or opaque")
    if len(clean_text(node.get("semantic_label"))) < 8:
        errors.append(f"{nid}: semantic_label must be explicit and human understandable")
    return errors


def validate_reviewer_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    for nid, node in (policy.get("judgments") or {}).items():
        errors.extend(_question_errors(nid, node))
        kind = node.get("kind")
        question = clean_text(node.get("question")).casefold()
        if kind == "positive_description":
            for choice in list(node.get("pos", [])) + list(node.get("neg", [])):
                if not clean_text(choice) or clean_text(choice).casefold() not in question:
                    errors.append(f"{nid}: question must contain complete, non-empty positive and negative descriptions")
                    break
        elif kind == "contrastive_head":
            labels = [node.get("pos_label"), node.get("neg_label"), node.get("semantic_label")]
            if any(len(clean_text(label)) < 3 for label in labels):
                errors.append(f"{nid}: learned head needs explicit positive, negative, and semantic labels")
            if any(_OPAQUE_LABEL.match(clean_text(label)) for label in labels):
                errors.append(f"{nid}: learned head labels must not be opaque cluster codes")
            if nid.startswith("ch_cl_"):
                evidence = node.get("training_evidence") or {}
                if not evidence.get("row_indices") or not evidence.get("error_kind"):
                    errors.append(f"{nid}: learned head needs semantic training evidence and row references")
    return {"ok": not errors, "errors": errors}


def serialize_tree(tree: Any, deltas: Sequence[float]) -> dict[str, Any]:
    raw = tree.tree_
    return {
        "children_left": raw.children_left.tolist(),
        "children_right": raw.children_right.tolist(),
        "feature": raw.feature.tolist(),
        "threshold": raw.threshold.tolist(),
        "deltas": np.asarray(deltas, dtype=np.float32).tolist(),
    }


def serialize_heads(heads: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {
        nid: {
            "w": np.asarray(head["w"], dtype=np.float32).tolist(),
            "b": float(head.get("b", 0.0)),
            "modality": str(head.get("modality", "txt")),
        }
        for nid, head in heads.items()
    }


def serialize_prompts(prompts: Mapping[str, Any]) -> dict[str, Any]:
    return {key: np.asarray(value, dtype=np.float32).tolist() for key, value in prompts.items()}


def make_initial_stack(policy: Mapping[str, Any], classifier: Any, feature_ids: Sequence[str], references: Sequence[float]) -> dict[str, Any]:
    return {
        "format_version": STACK_FORMAT_VERSION,
        "initial_policy": copy.deepcopy(dict(policy)),
        "base": {
            "feature_ids": list(feature_ids),
            "coefficients": np.asarray(classifier.coef_[0], dtype=np.float32).tolist(),
            "intercept": float(classifier.intercept_[0]),
            "reference_values": np.asarray(references, dtype=np.float32).tolist(),
        },
    }


def make_stack_payload(state: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict[str, Any] | None:
    stack = state.get("decision_stack")
    if not stack:
        return None
    return {
        **copy.deepcopy(stack),
        "steps": copy.deepcopy(state["steps"]),
        "final_policy": copy.deepcopy(state["pol"]),
        "threshold": float(state["tau"]),
        "heads": serialize_heads(ctx["heads"]),
        "prompts": serialize_prompts(ctx["prompts"]),
    }


def validate_decision_stack(stack: Mapping[str, Any] | None) -> list[str]:
    if not stack:
        return ["complete fitted decision stack is missing"]
    errors = []
    if int(stack.get("format_version", 0)) != STACK_FORMAT_VERSION:
        errors.append("unsupported decision-stack format")
    base = stack.get("base") or {}
    required_base = {"feature_ids", "coefficients", "intercept", "reference_values"}
    if not required_base.issubset(base):
        errors.append("base logistic model is incomplete")
    if not stack.get("initial_policy") or not stack.get("final_policy"):
        errors.append("initial or final policy is missing")
    if not stack.get("heads") or not stack.get("prompts"):
        errors.append("head weights or prompt embeddings are missing")
    for index, step in enumerate(stack.get("steps", [])):
        required = {"feature_ids", "store_keys", "bin_edges", "reference_values", "tree", "policy_diff", "eta", "tau"}
        if not required.issubset(step):
            errors.append(f"step {index}: required fitted fields are missing")
            continue
        n_features = len(step["feature_ids"])
        if not (len(step["store_keys"]) == len(step["bin_edges"]) == len(step["reference_values"]) == n_features):
            errors.append(f"step {index}: feature metadata lengths differ")
        tree = step["tree"]
        sizes = {len(tree.get(k, [])) for k in ("children_left", "children_right", "feature", "threshold", "deltas")}
        if len(sizes) != 1:
            errors.append(f"step {index}: tree array lengths differ")
    return errors


def _evaluate_columns(policy: Mapping[str, Any], ctx: Mapping[str, Any], overrides: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    evaluated = copy.deepcopy(dict(policy))
    evaluated["judgments"].update(copy.deepcopy(dict(overrides)))
    valid = validate_policy(evaluated)
    if not valid["ok"]:
        raise ValueError(f"Invalid replay policy: {valid['errors']}")
    by_mod: dict[str, dict[str, Any]] = {}
    for nid, node in evaluated["judgments"].items():
        if node["kind"] != "rubric":
            by_mod.setdefault(str(node.get("modality", ctx["default_mod"])), {})[nid] = node
    columns: dict[str, np.ndarray] = {}
    for modality, judgments in by_mod.items():
        result = evaluate_policy_soa(
            {"policy_id": evaluated["policy_id"], "judgments": judgments, "decisions": {}},
            ctx["modalities"][modality], ctx["prompts"], ctx["heads"], ctx["memo"], f"{ctx['dataset']}_{modality}",
        )
        columns.update(result["columns"])
    for nid in valid["order"]:
        node = evaluated["judgments"][nid]
        if node["kind"] == "rubric":
            columns[nid] = aggregate_matrix(np.column_stack([columns[c] for c in node["children"]]), node.get("child_agg"))
    return columns, evaluated


def _subset_context(ctx: Mapping[str, Any], indices: np.ndarray, stack: Mapping[str, Any], memo: dict[str, np.ndarray]) -> dict[str, Any]:
    prompts = stack.get("prompts") or ctx["prompts"]
    heads = stack.get("heads") or ctx["heads"]
    return {
        **ctx,
        "X": ctx["X"][indices],
        "y": ctx["y"][indices],
        "sp": ctx["sp"][indices],
        "modalities": {key: value[indices] for key, value in ctx["modalities"].items()},
        "prompts": {key: np.asarray(value, dtype=np.float32) for key, value in prompts.items()},
        "heads": {
            key: {**head, "w": np.asarray(head["w"], dtype=np.float32)}
            for key, head in heads.items()
        },
        "memo": memo,
    }

def _row_matrix(columns: Mapping[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    return np.column_stack([columns[key] for key in keys]).astype(np.float32)


def prepare_replay(stack: Mapping[str, Any], ctx: Mapping[str, Any], indices: Sequence[int]) -> dict[str, Any]:
    index_array = np.asarray(indices, dtype=np.int64)
    local = _subset_context(ctx, index_array, stack, {})
    policy = copy.deepcopy(stack["initial_policy"])
    columns, evaluated = _evaluate_columns(policy, local, {})
    base = stack["base"]
    base_ids = list(base["feature_ids"])
    prepared = {
        "indices": index_array,
        "base": {
            **base,
            "raw": _row_matrix(columns, base_ids),
            "coefficients": np.asarray(base["coefficients"], dtype=np.float64),
            "reference_values": np.asarray(base["reference_values"], dtype=np.float64),
        },
        "steps": [],
        "historical_nodes": copy.deepcopy(evaluated["judgments"]),
        "feature_questions": {
            nid: clean_text(evaluated["judgments"][nid].get("question"))
            for nid in base_ids
        },
    }
    for step in stack.get("steps", []):
        policy = apply_policy_diff(policy, step["policy_diff"])
        columns, evaluated = _evaluate_columns(policy, local, step.get("column_overrides", {}))
        keys = list(step["store_keys"])
        raw = _row_matrix(columns, keys)
        prepared["steps"].append({
            **step,
            "policy": evaluated,
            "raw": raw,
            "edges": np.asarray(step["bin_edges"], dtype=np.float32),
            "references": np.asarray(step["reference_values"], dtype=np.float64),
        })
        prepared["historical_nodes"].update(copy.deepcopy(evaluated["judgments"]))
        for feature_id, key in zip(step["feature_ids"], keys):
            prepared["feature_questions"][feature_id] = clean_text(evaluated["judgments"][key].get("question"))
    prepared["final_policy"] = policy
    return prepared


def _leaf_ids(tree: Mapping[str, Any], features: np.ndarray) -> np.ndarray:
    left = np.asarray(tree["children_left"], dtype=np.int64)
    right = np.asarray(tree["children_right"], dtype=np.int64)
    split_feature = np.asarray(tree["feature"], dtype=np.int64)
    threshold = np.asarray(tree["threshold"], dtype=np.float64)
    nodes = np.zeros(len(features), dtype=np.int64)
    for _ in range(len(left)):
        rows = np.flatnonzero(left[nodes] >= 0)
        if not len(rows):
            return nodes
        current = nodes[rows]
        go_left = features[rows, split_feature[current]] <= threshold[current]
        nodes[rows] = np.where(go_left, left[current], right[current])
    raise ValueError("cycle detected in serialized tree")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _path_for_row(step: Mapping[str, Any], row: int, features: np.ndarray) -> list[dict[str, Any]]:
    tree = step["tree"]
    node = 0
    path = []
    while int(tree["children_left"][node]) >= 0:
        feature_index = int(tree["feature"][node])
        feature_id = step["feature_ids"][feature_index]
        key = step["store_keys"][feature_index]
        node_spec = step["policy"]["judgments"][key]
        threshold = float(tree["threshold"][node])
        go_left = float(features[row, feature_index]) <= threshold
        path.append({
            "node": node,
            "feature_id": feature_id,
            "store_key": key,
            "question": clean_text(node_spec.get("question")),
            "semantic_label": clean_text(node_spec.get("semantic_label")),
            "observed_value": float(step["raw"][row, feature_index]),
            "reference_value": float(step["references"][feature_index]),
            "bin_value": float(features[row, feature_index]),
            "threshold": threshold,
            "direction": "left" if go_left else "right",
        })
        node = int(tree["children_left"][node] if go_left else tree["children_right"][node])
    return path


def replay_prepared(prepared: Mapping[str, Any], ablate_feature: str | None = None, collect: bool = False) -> dict[str, Any]:
    base = prepared["base"]
    values = base["raw"].astype(np.float64).copy()
    if ablate_feature:
        for index, feature_id in enumerate(base["feature_ids"]):
            if feature_id == ablate_feature:
                values[:, index] = base["reference_values"][index]
    logits = float(base["intercept"]) + values @ base["coefficients"]
    records = [{"base": None, "steps": []} for _ in range(len(values))]
    if collect:
        for row in range(len(values)):
            contributions = []
            for index, feature_id in enumerate(base["feature_ids"]):
                coefficient = float(base["coefficients"][index])
                contributions.append({
                    "feature_id": feature_id,
                    "question": prepared["feature_questions"].get(feature_id, ""),
                    "value": float(values[row, index]),
                    "reference_value": float(base["reference_values"][index]),
                    "coefficient": coefficient,
                    "logit_contribution": coefficient * float(values[row, index]),
                    "centered_logit_contribution": coefficient * float(values[row, index] - base["reference_values"][index]),
                })
            records[row]["base"] = {
                "logit": float(logits[row]),
                "probability": float(_sigmoid(logits[row])),
                "judgment_contributions": contributions,
            }
    for step in prepared["steps"]:
        raw = step["raw"]
        if ablate_feature:
            raw = raw.copy()
            for index, feature_id in enumerate(step["feature_ids"]):
                if feature_id == ablate_feature:
                    raw[:, index] = step["references"][index]
        binned = np.column_stack([
            np.searchsorted(step["edges"][index], raw[:, index])
            for index in range(raw.shape[1])
        ]).astype(np.float32)
        leaves = _leaf_ids(step["tree"], binned)
        deltas = np.asarray(step["tree"]["deltas"], dtype=np.float64)[leaves]
        before = logits.copy()
        logits = logits + float(step["eta"]) * deltas
        if collect:
            for row in range(len(values)):
                records[row]["steps"].append({
                    "iteration": int(step.get("iteration", 0)),
                    "eta": float(step["eta"]),
                    "leaf": int(leaves[row]),
                    "leaf_delta": float(deltas[row]),
                    "logit_contribution": float(step["eta"]) * float(deltas[row]),
                    "logit_before": float(before[row]),
                    "logit_after": float(logits[row]),
                    "probability_before": float(_sigmoid(before[row])),
                    "probability_after": float(_sigmoid(logits[row])),
                    "path": _path_for_row(step, row, binned),
                })
    return {"logits": logits, "probabilities": _sigmoid(logits), "records": records}


def select_review_indices(y: np.ndarray, splits: np.ndarray, probabilities: np.ndarray, threshold: float, per_category: int) -> tuple[list[int], dict[str, list[int]], list[str]]:
    predicted = probabilities >= threshold
    test = splits == 2
    masks = {
        "false_positive": test & (y == 0) & predicted,
        "false_negative": test & (y == 1) & ~predicted,
        "true_positive": test & (y == 1) & predicted,
        "true_negative": test & (y == 0) & ~predicted,
    }
    selected: dict[str, list[int]] = {}
    missing = []
    for name, mask in masks.items():
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            missing.append(name)
            selected[name] = []
            continue
        order = candidates[np.argsort(-np.abs(probabilities[candidates] - threshold))]
        selected[name] = [int(i) for i in order[:per_category]]
    indices = sorted({i for values in selected.values() for i in values})
    return indices, selected, missing


def _ablation_records(prepared: Mapping[str, Any], original_logits: np.ndarray, original_probabilities: np.ndarray, threshold: float) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = [[] for _ in original_logits]
    for feature_id in sorted(prepared["feature_questions"]):
        result = replay_prepared(prepared, ablate_feature=feature_id)
        for row in range(len(original_logits)):
            rows[row].append({
                "feature_id": feature_id,
                "question": prepared["feature_questions"][feature_id],
                "method": "replace with train-median value at every occurrence; fitted stack held fixed",
                "ablated_logit": float(result["logits"][row]),
                "delta_logit": float(result["logits"][row] - original_logits[row]),
                "ablated_probability": float(result["probabilities"][row]),
                "delta_probability": float(result["probabilities"][row] - original_probabilities[row]),
                "prediction_flip": bool((result["probabilities"][row] >= threshold) != (original_probabilities[row] >= threshold)),
            })
    return rows


def _supporting_evidence(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    base = sorted(record["base"]["judgment_contributions"], key=lambda row: -abs(row["centered_logit_contribution"]))[:3]
    evidence = [{
        "source": "base_judgment",
        "feature_id": row["feature_id"],
        "text": row["question"],
        "centered_logit_contribution": row["centered_logit_contribution"],
    } for row in base]
    steps = sorted(record["steps"], key=lambda row: -abs(row["logit_contribution"]))[:3]
    for step in steps:
        questions = list(dict.fromkeys(item["question"] for item in step["path"] if item["question"]))
        evidence.append({
            "source": "residual_decision_path",
            "iteration": step["iteration"],
            "text": " | ".join(questions),
            "logit_contribution": step["logit_contribution"],
        })
    return evidence


def build_reviewer_bundle(stack: Mapping[str, Any] | None, ctx: Mapping[str, Any], final_probabilities: np.ndarray, per_category: int = 1) -> dict[str, Any]:
    if per_category < 1:
        raise ValueError("per_category must be at least 1")
    errors = validate_decision_stack(stack)
    if stack:
        errors.extend(validate_reviewer_policy(stack["final_policy"])["errors"])
    bundle: dict[str, Any] = {
        "format_version": STACK_FORMAT_VERSION,
        "reviewer_ready": False,
        "errors": errors,
        "explanations": [],
        "attribution_semantics": "Base contributions and residual-step contributions are additive in logit space. Judgment ablations are fixed-model train-median counterfactuals, not Shapley values or causal effects.",
    }
    if not stack or errors:
        bundle["errors"] = errors
        return bundle
    threshold = float(stack["threshold"])
    indices, selected, missing = select_review_indices(ctx["y"], ctx["sp"], final_probabilities, threshold, per_category)
    bundle["unavailable_categories"] = missing
    if not indices:
        errors.append("no locked-test examples are available for reviewer export")
        bundle["errors"] = errors
        return bundle
    prepared = prepare_replay(stack, ctx, indices)
    historical_review = validate_reviewer_policy({"judgments": prepared["historical_nodes"]})
    errors.extend(historical_review["errors"])
    replayed = replay_prepared(prepared, collect=True)
    saved = np.asarray(final_probabilities[indices], dtype=np.float64)
    replay_error = float(np.max(np.abs(replayed["probabilities"] - saved)))
    if replay_error > 5e-5:
        errors.append(f"stack replay differs from saved probabilities by {replay_error:.8g}")
    ablations = _ablation_records(prepared, replayed["logits"], replayed["probabilities"], threshold)
    texts = ctx.get("texts")
    for row, index in enumerate(indices):
        text = clean_text(texts[index]) if texts is not None else ""
        evidence = _supporting_evidence(replayed["records"][row])
        if not text:
            errors.append(f"row {index}: original comment text is missing")
        if not evidence:
            errors.append(f"row {index}: supporting criterion text is missing")
        bundle["explanations"].append({
            "row_index": int(index),
            "split": "test" if int(ctx["sp"][index]) == 2 else "validation" if int(ctx["sp"][index]) == 1 else "train",
            "label": int(ctx["y"][index]),
            "comment_text": text or None,
            "selection_categories": [name for name, values in selected.items() if int(index) in values],
            "threshold": threshold,
            "saved_probability": float(saved[row]),
            "replayed_probability": float(replayed["probabilities"][row]),
            "prediction": int(replayed["probabilities"][row] >= threshold),
            "decision_path": replayed["records"][row],
            "judgment_ablations": ablations[row],
            "supporting_text_evidence": evidence,
            "text_evidence_complete": bool(text and evidence),
        })
    for nid, node in prepared["historical_nodes"].items():
        if nid.startswith("ch_cl_"):
            evidence_texts = (node.get("training_evidence") or {}).get("texts", [])
            if not any(clean_text(text) for text in evidence_texts):
                errors.append(f"{nid}: learned head lacks supporting training text")
    bundle["errors"] = list(dict.fromkeys(errors))
    bundle["reviewer_ready"] = not bundle["errors"]
    bundle["replay_max_absolute_probability_error"] = replay_error
    bundle["n_decision_steps"] = len(stack.get("steps", []))
    bundle["n_comments"] = len(bundle["explanations"])
    return bundle
