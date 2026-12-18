"""Hypothesis PBT & end-to-end smoke tests for MMSD2.0 VT distance engine."""

from __future__ import annotations

from pathlib import Path
import json
import sys

from hypothesis import given, settings, strategies as st
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from analyze_mmsd2_vt_distances import (
    VT_BUDGETS,
    dequantize_unit,
    l2_normalize,
    matched_unmatched_margin,
    pairwise_distances,
    pearson_and_spearman,
    run_analysis,
    summarize_distribution,
    unbiased_cohen_d,
)
from plot_mmsd2_vt_distances import generate_all_plots


def _unit_vecs(n: int, dim: int, seed: int) -> np.ndarray:
    """Generate deterministic unit vectors in R^dim."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, dim)).astype(np.float32)
    raw[np.linalg.norm(raw, axis=1) < 1e-6] = 1.0
    return l2_normalize(raw)


@given(
    n=st.integers(min_value=4, max_value=64),
    dim=st.integers(min_value=8, max_value=256),
    seed=st.integers(min_value=0, max_value=5000),
)
@settings(max_examples=30, deadline=None)
def test_cosine_l2_identity_bounds_symmetry_zero_diag(
    n: int, dim: int, seed: int
) -> None:
    """Verify d_cos in [0,2], d_l2^2==2*d_cos, symmetry, and zero diagonal."""
    va = _unit_vecs(n, dim, seed)
    vb = _unit_vecs(n, dim, seed + 1)
    d_cos_ab, d_l2_ab, err_ab = pairwise_distances(va, vb)
    d_cos_ba, d_l2_ba, _ = pairwise_distances(vb, va)
    d_cos_aa, d_l2_aa, _ = pairwise_distances(va, va)
    assert np.all((d_cos_ab >= -1e-7) & (d_cos_ab <= 2.0 + 1e-7))
    assert err_ab < 1e-4
    assert np.allclose(d_cos_ab, d_cos_ba, atol=1e-6)
    assert np.allclose(d_l2_ab, d_l2_ba, atol=1e-6)
    assert np.allclose(d_cos_aa, 0.0, atol=1e-6)
    assert np.allclose(d_l2_aa, 0.0, atol=1e-5)


@given(
    n=st.integers(min_value=4, max_value=48),
    dim=st.integers(min_value=8, max_value=128),
    seed=st.integers(min_value=0, max_value=5000),
)
@settings(max_examples=25, deadline=None)
def test_l2_triangle_inequality_pbt(n: int, dim: int, seed: int) -> None:
    """Verify triangle inequality d_l2(a,c) <= d_l2(a,b) + d_l2(b,c)."""
    va = _unit_vecs(n, dim, seed)
    vb = _unit_vecs(n, dim, seed + 10)
    vc = _unit_vecs(n, dim, seed + 20)
    _, d_ab, _ = pairwise_distances(va, vb)
    _, d_bc, _ = pairwise_distances(vb, vc)
    _, d_ac, _ = pairwise_distances(va, vc)
    assert np.all(d_ac <= d_ab + d_bc + 1e-5)


@given(
    n=st.integers(min_value=10, max_value=200),
    seed=st.integers(min_value=0, max_value=5000),
)
@settings(max_examples=30, deadline=None)
def test_quantile_monotonicity_and_histogram_sum(n: int, seed: int) -> None:
    """Verify min<=p05<=p25<=p50<=p75<=p95<=p99<=max and hist sum == n."""
    rng = np.random.default_rng(seed)
    vals = rng.uniform(0.0, 2.0, size=n)
    s = summarize_distribution(vals)
    keys = ("min", "p05", "p25", "p50", "p75", "p95", "p99", "max")
    qs = [s[k] for k in keys]
    assert all(a <= b + 1e-12 for a, b in zip(qs[:-1], qs[1:]))
    assert sum(s["hist_counts"]) == n
    assert len(s["hist_edges"]) == len(s["hist_counts"]) + 1


@given(
    n=st.integers(min_value=6, max_value=40),
    seed=st.integers(min_value=0, max_value=5000),
)
@settings(max_examples=20, deadline=None)
def test_dequantize_unit_and_stats_invariants(n: int, seed: int) -> None:
    """Verify dequantize unit norms, cohen_d antisymmetry, and margin perm."""
    rng = np.random.default_rng(seed)
    arr_i8 = rng.integers(-127, 128, size=(n, 256), dtype=np.int8)
    arr_i8[:, 0] = np.where(arr_i8[:, 0] == 0, 1, arr_i8[:, 0])
    scales = rng.uniform(0.01, 0.5, size=n).astype(np.float32)
    unit = dequantize_unit(arr_i8, scales)
    assert np.allclose(np.linalg.norm(unit, axis=1), 1.0, atol=1e-5)
    x0, x1 = rng.normal(size=n), rng.normal(loc=0.5, size=n)
    assert abs(unbiased_cohen_d(x0, x1) + unbiased_cohen_d(x1, x0)) < 1e-10
    perm = rng.permutation(n)
    m1 = matched_unmatched_margin(unit, unit)
    m2 = matched_unmatched_margin(unit[perm], unit[perm])
    assert abs(m1["margin"] - m2["margin"]) < 1e-10


def _write_synthetic_dataset(data_dir: Path, n: int = 40) -> None:
    """Write synthetic 5-budget NPZ files and metadata JSON."""
    rng = np.random.default_rng(42)
    data_dir.mkdir(parents=True, exist_ok=True)
    txt_i8 = rng.integers(-100, 101, size=(n, 256), dtype=np.int8)
    sc = np.full(n, 0.01, dtype=np.float32)
    labels = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=np.int64)
    for vt in VT_BUDGETS:
        np.savez(
            data_dir / f"embeddings_vt{vt}_256d_int8.npz",
            img_i8=rng.integers(-100, 101, size=(n, 256), dtype=np.int8),
            img_scale=sc, txt_i8=txt_i8, txt_scale=sc,
            mm_i8=rng.integers(-100, 101, size=(n, 256), dtype=np.int8),
            mm_scale=sc, labels=labels, test_indices=np.arange(n),
            global_indices=22226 + np.arange(n),
            img_widths=rng.integers(200, 1200, size=n), img_heights=rng.integers(200, 1200, size=n),
            seq_lens=np.full(n, 32, dtype=np.int64),
        )
    timings = {str(vt): {"elapsed_sec": float(vt) * 0.2} for vt in VT_BUDGETS}
    (data_dir / "metadata_vt_2k.json").write_text(json.dumps({"timings": timings}))


def test_end_to_end_synthetic_analysis_and_plots(tmp_path: Path) -> None:
    """Verify full pipeline from synthetic NPZs to JSON and 240-DPI PNGs."""
    data_dir = tmp_path / "data"
    out_json = tmp_path / "results" / "mmsd2_vt_2k_distances.json"
    docs_dir = tmp_path / "docs" / "figures"
    plots_dir = data_dir / "plots"
    _write_synthetic_dataset(data_dir, n=40)
    res = run_analysis(data_dir, out_json)
    assert res["n_rows"] == 40
    assert out_json.exists()
    corrs = pearson_and_spearman(np.arange(10.0), np.arange(10.0))
    assert abs(corrs["spearman_rho"] - 1.0) < 1e-10
    outs = generate_all_plots(out_json, docs_dir, plots_dir)
    assert len(outs) == 4
    for p in outs:
        assert p.exists() and p.stat().st_size > 10_000


def test_runtime_runs_schema_mixed_n_images() -> None:
    """Verify Subteam 1 'runs' schema handles mixed n_images (e.g. 24635 vs 2000)."""
    from analyze_mmsd2_vt_distances import summarize_runtime

    meta = {
        "runs": {
            "70": {"elapsed_sec": 1244.55, "n_images": 24635},
            "140": {"elapsed_sec": 172.0, "n_images": 2000},
        }
    }
    rt = summarize_runtime(meta, n_rows=2000, budgets=(70, 140))["per_vt"]
    assert abs(rt["70"]["throughput_img_per_sec"] - (24635 / 1244.55)) < 1e-6
    assert abs(rt["70"]["full_1x_t4_min"] - (1244.55 / 60.0)) < 1e-6
    assert abs(rt["140"]["throughput_img_per_sec"] - (2000 / 172.0)) < 1e-6
    assert abs(rt["140"]["full_1x_t4_min"] - (172.0 * 24635 / 2000 / 60.0)) < 1e-6
