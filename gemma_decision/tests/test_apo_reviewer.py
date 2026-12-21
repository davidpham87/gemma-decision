"""Regression tests for reviewer-ready APO questions, stacks, and explanations."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(ROOT / "gemma_decision")):
    if path not in sys.path:
        sys.path.insert(0, path)

from scripts import apo_multidataset_1k as apo_mod
from scripts._all6_apo_helpers import _read_text_sidecar, _validate_review_texts
from scripts._apo_reviewer import (
    build_reviewer_bundle,
    validate_decision_stack,
    validate_reviewer_policy,
)
from scripts.apo_multidataset_1k import (
    _cluster_heads_for,
    _column_overrides,
    _learned_head_node,
    _prompt_node,
    load_canonical_dataset,
    run_dataset_1k,
)

DATA_ROOT = ROOT / "data/full_256d_int8"


def _policy_with(node_id: str, node: dict) -> dict:
    return {"policy_id": "review_test", "judgments": {node_id: node}, "decisions": {"modes": {}}}


def test_prompt_question_is_complete_explicit_and_id_free() -> None:
    node = _prompt_node("q_i250_o04", "Explicit profanity, curses, or vulgar abuse.", "Clean academic prose.", "txt")
    assert validate_reviewer_policy(_policy_with("q_i250_o04", node))["ok"]
    assert "q_i250_o04" not in node["question"]
    assert node["pos"][0] in node["question"] and node["neg"][0] in node["question"]
    assert ".?" not in node["question"] and node["semantic_label"]
    short_id = _prompt_node("q", "Explicit profanity.", "Clean prose.", "txt")
    assert validate_reviewer_policy(_policy_with("q", short_id))["ok"]


def test_reviewer_validation_rejects_opaque_questions_and_head_labels() -> None:
    node = _prompt_node("q_bad", "Explicit profanity.", "Clean prose.", "txt")
    node["question"] = "q_bad: Explicit. ?"
    result = validate_reviewer_policy(_policy_with("q_bad", node))
    assert not result["ok"] and any("node ID" in error for error in result["errors"])
    head = {
        "kind": "contrastive_head", "question": "Iter 250 fn cl1?",
        "pos_label": "toxic", "neg_label": "fn_cl1", "semantic_label": "cluster",
    }
    result = validate_reviewer_policy(_policy_with("ch_cl_i250_fn1", head))
    assert not result["ok"] and len(result["errors"]) >= 3


def test_learned_head_has_semantic_labels_and_aligned_text_evidence() -> None:
    ctx = {
        "sp": np.asarray([0, 0, 0, 1, 2]),
        "texts": ["first comment", "second comment", "third comment", "val", "test"],
        "default_mod": "txt",
    }
    rows = np.asarray([0, 1, 2])
    embeddings = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float32)
    node = _learned_head_node("ch_cl_i250_fn1", "fn", 1, rows, np.asarray([1.0, 0.0]), embeddings, ctx)
    assert validate_reviewer_policy(_policy_with("ch_cl_i250_fn1", node))["ok"]
    assert "ch_cl_i250_fn1" not in node["question"]
    assert node["neg_label"] != "fn_cl1"
    assert node["training_evidence"]["row_indices"] == [0, 1, 2]
    assert node["training_evidence"]["texts"] == ["first comment", "second comment", "third comment"]


def test_cluster_generator_emits_reviewer_ready_semantic_evidence() -> None:
    rng = np.random.default_rng(42)
    embeddings = np.vstack([
        np.asarray([1.0, 0.0]) + rng.normal(0, 0.01, size=(20, 2)),
        np.asarray([-1.0, 0.0]) + rng.normal(0, 0.01, size=(40, 2)),
    ]).astype(np.float32)
    labels = np.asarray([1] * 20 + [0] * 40)
    ctx = {
        "sp": np.zeros(60, dtype=np.int8),
        "texts": [f"cluster comment {index}" for index in range(60)],
        "default_mod": "txt",
    }
    generated = _cluster_heads_for(250, "fn", np.arange(20), embeddings, labels, np.empty((0, 2)), ctx)
    assert generated
    hid, head, node = generated[0]
    assert head["w"].shape == (2,)
    assert validate_reviewer_policy(_policy_with(hid, node))["ok"]
    assert node["training_evidence"]["texts"]
    assert hid not in node["question"]


def test_modified_column_definition_is_preserved() -> None:
    node = _prompt_node("q_temp", "Explicit profanity.", "Clean prose.", "txt")
    policy = _policy_with("q_temp", node)
    catalog = {"temp:q_temp:0.03": {"kind": "tune_temp", "target": "q_temp", "value": 0.03, "col_key": "q_temp__t0.03"}}
    overrides = _column_overrides(policy, catalog, ["q_temp"], ["q_temp__t0.03"])
    assert overrides["q_temp__t0.03"]["temperature"] == 0.03
    assert overrides["q_temp__t0.03"]["question"] == node["question"]


def test_text_sidecar_rejects_misalignment(tmp_path: Path) -> None:
    path = tmp_path / "texts.jsonl"
    path.write_text('{"row_idx": 0, "text": "zero"}\n{"row_idx": 2, "text": "one"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="row_idx mismatch"):
        _read_text_sidecar(tmp_path)
    bundle = {"txt": np.zeros((2, 4), dtype=np.float32), "labels": np.asarray([0, 1])}
    with pytest.raises(ValueError, match="do not align"):
        _validate_review_texts(bundle, ["zero", "one"], {"labels": np.asarray([1, 0])})
    assert validate_decision_stack(None)


def _make_text_data_root(tmp_path: Path) -> Path:
    source = DATA_ROOT / "banking77"
    target = tmp_path / "data/banking77"
    target.mkdir(parents=True)
    for name in ("embeddings_256d_int8.npz", "prompt_embs_256d_int8.npz", "metadata.json"):
        (target / name).symlink_to((source / name).resolve())
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    with (target / "texts.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(metadata["n_rows"]):
            handle.write(json.dumps({"row_idx": index, "text": f"Reviewer evidence comment {index}"}) + "\n")
    return tmp_path / "data"


def _assert_ready_bundle(report: dict, directory: Path) -> None:
    assert report["reviewer_ready"] and not report["reviewer_errors"]
    stack = json.loads((directory / "decision_stack.json").read_text(encoding="utf-8"))
    bundle = json.loads((directory / "reviewer_bundle.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["decision_stack"] == stack
    assert stack["base"]["coefficients"] and stack["steps"]
    assert bundle["reviewer_ready"] and bundle["replay_max_absolute_probability_error"] < 5e-5
    assert bundle["n_comments"] == 4 and bundle["n_decision_steps"] == len(stack["steps"])
    assert validate_reviewer_policy(stack["final_policy"])["ok"]
    for explanation in bundle["explanations"]:
        assert explanation["comment_text"].startswith("Reviewer evidence comment")
        assert len(explanation["decision_path"]["steps"]) == len(stack["steps"])
        assert explanation["judgment_ablations"] and explanation["supporting_text_evidence"]
        assert explanation["text_evidence_complete"]


def test_strict_reviewer_bundle_and_resume_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = _make_text_data_root(tmp_path)
    full_dir = tmp_path / "full/banking77"
    full = run_dataset_1k("banking77", tmp_path / "full", data_root, target_iters=4, checkpoint_every=1, resume=False, pop_size=4, seed=2026)
    _assert_ready_bundle(full, full_dir)
    resumed_root = tmp_path / "resumed"
    real_append = apo_mod.append_jsonl_record

    def interrupt_at_two(path: Path, record: dict, fsync: bool = False) -> None:
        real_append(path, record, fsync=fsync)
        if int(record["iteration"]) == 2:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(apo_mod, "append_jsonl_record", interrupt_at_two)
    interrupted = run_dataset_1k("banking77", resumed_root, data_root, target_iters=4, checkpoint_every=1, resume=False, pop_size=4, seed=2026)
    assert interrupted["status"] == "interrupted"
    monkeypatch.setattr(apo_mod, "append_jsonl_record", real_append)
    resumed = run_dataset_1k("banking77", resumed_root, data_root, target_iters=4, checkpoint_every=1, resume=True, pop_size=4, seed=2026)
    _assert_ready_bundle(resumed, resumed_root / "banking77")
    assert json.loads((full_dir / "decision_stack.json").read_text()) == json.loads((resumed_root / "banking77/decision_stack.json").read_text())
    assert full["final_residual_metrics"] == resumed["final_residual_metrics"]
    skipped = run_dataset_1k("banking77", tmp_path / "full", data_root, target_iters=4, checkpoint_every=1, resume=True, pop_size=4, seed=2026)
    assert skipped["skipped"]
    ctx = load_canonical_dataset("banking77", DATA_ROOT)
    stack = json.loads((full_dir / "decision_stack.json").read_text())
    with np.load(full_dir / "state_arrays.npz", allow_pickle=False) as arrays:
        probabilities = arrays["p_cur"]
    incomplete = build_reviewer_bundle(stack, ctx, probabilities)
    assert not incomplete["reviewer_ready"]
    assert any("original comment text is missing" in error for error in incomplete["errors"])
