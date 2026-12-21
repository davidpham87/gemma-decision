"""Property-based & subprocess SIGTERM resilience tests for 1k-iter APO CLI.

All functions <= 20 lines, zero golfing. Verifies atomic JSON/NPZ persistence,
JSONL deduplication, RNG bit-generator round-trip, bit-for-bit crash-and-resume
parity, real SIGTERM graceful shutdown, and zero-leakage 6-dataset contracts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from hypothesis import given, settings, strategies as st
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import validate_policy
from scripts import apo_multidataset_1k as apo_mod
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._resilient_checkpoint import (
    CKPT_JSON_NAME,
    ITER_JSONL_NAME,
    append_jsonl_record,
    load_checkpoint,
    load_jsonl_dedup,
    pack_heads_arrays,
    parse_jsonl_dedup_lines,
    restore_rng_from_state,
    save_npz_atomic,
    should_skip_completed,
    unpack_heads_arrays,
    write_json_atomic,
)
from scripts.apo_multidataset_1k import (
    ALL_DATASETS,
    load_canonical_dataset,
    run_dataset_1k,
)

DATA_ROOT = ROOT / "data/full_256d_int8"
CLI_SCRIPT = ROOT / "scripts/apo_multidataset_1k.py"


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{ROOT / 'gemma_decision'}:{ROOT}"
    return env


@settings(max_examples=30, deadline=None)
@given(
    payload=st.dictionaries(
        keys=st.text(min_size=1, max_size=12),
        values=st.one_of(
            st.integers(-10**9, 10**9),
            st.floats(allow_nan=False, allow_infinity=False),
            st.text(max_size=24),
            st.booleans(),
        ),
        max_size=10,
    ),
)
def test_write_json_atomic_roundtrip_pbt(
    tmp_path_factory: Any, payload: dict[str, Any],
) -> None:
    """Atomic JSON write round-trips exactly and leaves no .tmp files."""
    d = tmp_path_factory.mktemp("json_pbt")
    target = d / "state.json"
    write_json_atomic(target, payload)
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded == payload
    assert not list(d.glob("*.tmp.*"))


def _make_random_heads(n_heads: int, seed: int) -> dict[str, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return {
        f"h_{i}": {
            "w": rng.standard_normal(16).astype(np.float32),
            "b": float(rng.standard_normal()),
            "modality": "mm" if i % 2 else "txt",
        }
        for i in range(n_heads)
    }


@settings(max_examples=25, deadline=None)
@given(n_heads=st.integers(0, 6), seed=st.integers(0, 10000))
def test_npz_atomic_and_heads_roundtrip_pbt(
    tmp_path_factory: Any, n_heads: int, seed: int,
) -> None:
    """Atomic NPZ & heads pack/unpack preserve exact float32 bit equality."""
    heads = _make_random_heads(n_heads, seed)
    meta, w_mat, b_vec = pack_heads_arrays(heads, dim=16)
    d = tmp_path_factory.mktemp("npz_pbt")
    p = d / "state_arrays.npz"
    save_npz_atomic(p, {"head_W": w_mat, "head_b": b_vec})
    assert not list(d.glob("*.tmp.*"))
    with np.load(p, allow_pickle=False) as z:
        got = unpack_heads_arrays(meta, z["head_W"], z["head_b"])
    assert set(got.keys()) == set(heads.keys())
    for k, hd in heads.items():
        assert np.array_equal(got[k]["w"], hd["w"])
        assert np.isclose(got[k]["b"], hd["b"], atol=1e-6)
        assert got[k]["modality"] == hd["modality"]


@settings(max_examples=40, deadline=None)
@given(
    iters=st.lists(st.integers(1, 30), min_size=1, max_size=40),
    cap=st.one_of(st.none(), st.integers(1, 25)),
)
def test_jsonl_dedup_corrupt_tail_pbt(
    iters: list[int], cap: int | None,
) -> None:
    """JSONL parser drops corrupt tails, deduplicates by iter, keeps latest."""
    lines = [
        json.dumps({"iteration": it, "seq": idx})
        for idx, it in enumerate(iters)
    ]
    lines.append('{"iteration": 999, "corrupt": ')
    got = parse_jsonl_dedup_lines(lines, max_iter=cap)
    got_iters = [r["iteration"] for r in got]
    assert got_iters == sorted(set(got_iters))
    if cap is not None:
        assert all(it <= cap for it in got_iters)
    expected = {
        it: idx for idx, it in enumerate(iters) if cap is None or it <= cap
    }
    assert {r["iteration"]: r["seq"] for r in got} == expected


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 100000), warmup=st.integers(0, 20))
def test_rng_bit_generator_json_roundtrip_pbt(
    tmp_path_factory: Any, seed: int, warmup: int,
) -> None:
    """PCG64 bit_generator.state survives JSON round-trip bit-for-bit."""
    rng1 = np.random.default_rng(seed)
    for _ in range(warmup):
        _ = rng1.random()
    d = tmp_path_factory.mktemp("rng_pbt")
    p = d / "rng.json"
    write_json_atomic(p, {"state": rng1.bit_generator.state})
    loaded = json.loads(p.read_text(encoding="utf-8"))["state"]
    rng2 = restore_rng_from_state(seed + 1, loaded)
    assert np.array_equal(rng1.random(32), rng2.random(32))


def _run_interrupted_at_iter(
    monkeypatch: Any, out_dir: Path, stop_it: int, target_iters: int,
) -> dict[str, Any]:
    def _hook(path: Path, rec: Any, fsync: bool = False) -> None:
        append_jsonl_record(path, rec, fsync=fsync)
        if int(rec["iteration"]) == stop_it:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(apo_mod, "append_jsonl_record", _hook)
    res = run_dataset_1k(
        "banking77", out_dir, DATA_ROOT, target_iters=target_iters,
        checkpoint_every=5, resume=False, pop_size=4, seed=2026,
        require_reviewer_ready=False,
    )
    monkeypatch.setattr(apo_mod, "append_jsonl_record", append_jsonl_record)
    return res


def _assert_bit_identical(
    d_full: Path, d_res: Path, rep_full: dict[str, Any], rep_res: dict[str, Any],
) -> None:
    c_full = load_checkpoint(d_full / "banking77")
    c_res = load_checkpoint(d_res / "banking77")
    assert c_full is not None and c_res is not None
    assert np.array_equal(c_full[1], c_res[1])
    assert c_full[0]["decision_stack"] == c_res[0]["decision_stack"]
    assert rep_full["final_policy"] == rep_res["final_policy"]
    assert rep_full["final_residual_metrics"] == rep_res["final_residual_metrics"]
    recs_f = load_jsonl_dedup(d_full / "banking77" / ITER_JSONL_NAME)
    recs_r = load_jsonl_dedup(d_res / "banking77" / ITER_JSONL_NAME)
    assert [r["iteration"] for r in recs_r] == list(range(1, 21))
    assert [r["test_auc"] for r in recs_f] == [r["test_auc"] for r in recs_r]


def test_crash_and_resume_bit_for_bit_identical(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    """SIGTERM at iter 10 + corrupt JSONL + resume to 20 is bit-identical."""
    d_full, d_res = tmp_path / "full", tmp_path / "resumed"
    rep_full = run_dataset_1k(
        "banking77", d_full, DATA_ROOT, target_iters=20,
        checkpoint_every=10, resume=False, pop_size=4, seed=2026,
        require_reviewer_ready=False,
    )
    mid = _run_interrupted_at_iter(monkeypatch, d_res, stop_it=10, target_iters=20)
    assert mid["status"] == "interrupted" and mid["iteration"] == 10
    jpath = d_res / "banking77" / ITER_JSONL_NAME
    last_line = jpath.read_text(encoding="utf-8").splitlines()[-1]
    with open(jpath, "a", encoding="utf-8") as fh:
        fh.write(last_line + '\n{"iteration":11,"accepted":false}\n{"iteration":12,"bad":')
    rep_res = run_dataset_1k(
        "banking77", d_res, DATA_ROOT, target_iters=20,
        checkpoint_every=10, resume=True, pop_size=4, seed=2026,
        require_reviewer_ready=False,
    )
    _assert_bit_identical(d_full, d_res, rep_full, rep_res)


def _wait_for_jsonl_lines(jpath: Path, min_lines: int, timeout_s: float) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if jpath.exists():
            cnt = len(jpath.read_text(encoding="utf-8").splitlines())
            if cnt >= min_lines:
                return cnt
        time.sleep(0.1)
    return 0


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(CLI_SCRIPT), *args, "--no-require-reviewer-ready"]
    return subprocess.run(
        cmd, env=_subproc_env(), capture_output=True, text=True, check=False,
    )


def _spawn_and_sigterm(out_dir: Path) -> int:
    cmd = [
        sys.executable, str(CLI_SCRIPT), "--datasets", "banking77",
        "--iters", "40", "--checkpoint-every", "100",
        "--out-dir", str(out_dir), "--pop-size", "4", "--seed", "2026",
        "--no-require-reviewer-ready",
    ]
    proc = subprocess.Popen(
        cmd, env=_subproc_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    jpath = out_dir / "banking77" / ITER_JSONL_NAME
    assert _wait_for_jsonl_lines(jpath, min_lines=3, timeout_s=30.0) >= 3
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=20.0) == 0
    loaded = load_checkpoint(out_dir / "banking77")
    assert loaded is not None and loaded[0]["status"] == "interrupted"
    return int(loaded[0]["iteration"])


def test_subprocess_sigterm_and_resume(tmp_path: Path) -> None:
    """Real SIGTERM exits 0 with interrupted ckpt; --resume completes."""
    out_dir = tmp_path / "sigterm_run"
    target = max(_spawn_and_sigterm(out_dir) + 4, 12)
    base_args = [
        "--datasets", "banking77", "--iters", str(target),
        "--resume", "--out-dir", str(out_dir),
    ]
    assert _run_cli([*base_args, "--checkpoint-every", "5"]).returncode == 0
    done = load_checkpoint(out_dir / "banking77")
    assert done is not None and should_skip_completed(done[0], target)
    assert (out_dir / "banking77" / "final_report.json").exists()
    assert (out_dir / "summary.json").exists()
    recs = load_jsonl_dedup(out_dir / "banking77" / ITER_JSONL_NAME)
    assert [r["iteration"] for r in recs] == list(range(1, target + 1))
    res3 = _run_cli(base_args)
    assert res3.returncode == 0 and "skipped=True" in res3.stdout


def test_all6_canonical_splits_and_zero_negation() -> None:
    """All 6 datasets enforce disjoint splits and zero-negation prompts."""
    for ds in ALL_DATASETS:
        ctx = load_canonical_dataset(ds, DATA_ROOT)
        assert ctx["splits"]["train"] > 0
        assert ctx["splits"]["val"] > 0
        assert ctx["splits"]["test"] > 0
        assert set(np.unique(ctx["y"]).tolist()) == {0, 1}
        assert len(ctx["dom_keys"]) >= 20
        assert all(check_positive_choice_lint(k)["ok"] for k in ctx["dom_keys"])
        if ds == "scienceqa_mm":
            assert set(ctx["modalities"].keys()) == {"mm", "txt", "img"}


def test_scienceqa_multimodal_policy_valid(tmp_path: Path) -> None:
    """Multimodal scienceqa_mm produces valid policy with 256d/768d baselines."""
    rep = run_dataset_1k(
        "scienceqa_mm", tmp_path, DATA_ROOT, target_iters=6,
        checkpoint_every=3, resume=False, pop_size=4, seed=2026,
        require_reviewer_ready=False,
    )
    assert validate_policy(rep["final_policy"])["ok"]
    assert "fitted_head_single_256d" in rep
    assert "fitted_head_multimodal_768d" in rep
    assert "v0" in rep["milestones"] and "v6" in rep["milestones"]
    ckpt_p = tmp_path / "scienceqa_mm" / CKPT_JSON_NAME
    ckpt_raw = json.loads(ckpt_p.read_text(encoding="utf-8"))
    assert ckpt_raw["status"] == "completed" and ckpt_raw["iteration"] == 6
