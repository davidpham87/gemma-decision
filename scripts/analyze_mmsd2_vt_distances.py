#!/usr/bin/env python3
"""Pure NumPy distance distribution & cross-modal drift engine for MMSD2.0."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from cytoolz import valmap
import numpy as np

VT_BUDGETS = (70, 140, 280, 560, 1120)
HIST_BINS = 40
FULL_DATASET_ROWS = 24635
ROOT = Path(__file__).resolve().parent.parent


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D array to unit length in float32."""
    f = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(f, axis=-1, keepdims=True)
    return f / np.maximum(norms, 1e-12)


def dequantize_unit(arr_i8: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize int8 embeddings and L2-renormalize to unit vectors."""
    scaled = arr_i8.astype(np.float32) * scale.astype(np.float32)[:, None]
    return l2_normalize(scaled)


def load_vt_npz(data_dir: Path, vt: int) -> dict[str, np.ndarray]:
    """Load and dequantize one visual-token budget NPZ file."""
    path = data_dir / f"embeddings_vt{vt}_256d_int8.npz"
    with np.load(path) as z:
        img_sc, mm_sc = z["img_scale"], z["mm_scale"]
        valid = np.isfinite(img_sc) & np.isfinite(mm_sc)
        valid &= np.abs(z["img_i8"]).sum(axis=1) > 0
        return {
            "img": dequantize_unit(z["img_i8"], img_sc),
            "txt": dequantize_unit(z["txt_i8"], z["txt_scale"]),
            "mm": dequantize_unit(z["mm_i8"], mm_sc),
            "valid_mask": valid,
            "labels": z["labels"].astype(np.int64),
            "test_indices": z["test_indices"].astype(np.int64),
            "global_indices": z["global_indices"].astype(np.int64),
            "img_widths": z["img_widths"].astype(np.int64),
            "img_heights": z["img_heights"].astype(np.int64),
            "seq_lens": z["seq_lens"].astype(np.int64),
        }


def load_all_vt_data(
    data_dir: Path, budgets: tuple[int, ...] = VT_BUDGETS
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, Any]]:
    """Load all visual-token NPZ files and metadata JSON."""
    data = {vt: load_vt_npz(data_dir, vt) for vt in budgets}
    meta_path = data_dir / "metadata_vt_2k.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return data, meta


def finite_row_mask(*arrs: np.ndarray) -> np.ndarray:
    """Return boolean mask of rows that are finite and unit-length across arrays."""
    mask = np.ones(arrs[0].shape[0], dtype=bool)
    for arr in arrs:
        mask &= np.isfinite(arr).all(axis=1)
        mask &= np.linalg.norm(arr, axis=1) > 0.5
    return mask


def pairwise_distances(
    va: np.ndarray, vb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute cosine distance, L2 distance, and unit-sphere identity error."""
    mask = finite_row_mask(va, vb)
    va64 = va[mask].astype(np.float64)
    vb64 = vb[mask].astype(np.float64)
    dots = np.clip(np.sum(va64 * vb64, axis=1), -1.0, 1.0)
    d_cos = 1.0 - dots
    d_l2 = np.linalg.norm(va64 - vb64, axis=1)
    max_err = float(np.max(np.abs((d_l2 ** 2) - (2.0 * d_cos))))
    return d_cos, d_l2, max_err


def summarize_distribution(
    values: np.ndarray, bins: int = HIST_BINS
) -> dict[str, Any]:
    """Compute summary quantiles and histogram for a 1D array."""
    v = np.asarray(values, dtype=np.float64)
    pct_names = ("p05", "p25", "p50", "p75", "p95", "p99")
    pcts = np.percentile(v, [5, 25, 50, 75, 95, 99])
    counts, edges = np.histogram(v, bins=bins)
    out: dict[str, Any] = {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "hist_counts": [int(c) for c in counts],
        "hist_edges": [float(e) for e in edges],
    }
    for name, val in zip(pct_names, pcts):
        out[name] = float(val)
    return out


def summarize_pair(va: np.ndarray, vb: np.ndarray) -> dict[str, Any]:
    """Summarize cosine and L2 distance distributions between two matrices."""
    d_cos, d_l2, max_err = pairwise_distances(va, vb)
    return {
        "d_cos": summarize_distribution(d_cos),
        "d_l2": summarize_distribution(d_l2),
        "max_l2_sq_minus_2cos": max_err,
    }


def _build_pair_matrix(
    pairs: dict[str, dict[str, Any]],
    budgets: tuple[int, ...],
    metric: str,
) -> list[list[float]]:
    """Build NxN matrix of median distances from computed pair summaries."""
    return [
        [pairs[f"{a}_vs_{b}"][metric]["p50"] for b in budgets]
        for a in budgets
    ]


def _mm_vs_baseline(
    data: dict[int, dict[str, np.ndarray]], budgets: tuple[int, ...]
) -> dict[str, Any]:
    """Compute multimodal fused embedding drift relative to min budget."""
    b0 = budgets[0]
    return {
        f"mm_{b0}_vs_{b}": summarize_pair(data[b0]["mm"], data[b]["mm"])
        for b in budgets[1:]
    }


def _all_img_pairs(
    data: dict[int, dict[str, np.ndarray]], budgets: tuple[int, ...]
) -> dict[str, Any]:
    """Compute all pairwise image embedding distance summaries."""
    return {
        f"{a}_vs_{b}": summarize_pair(data[a]["img"], data[b]["img"])
        for a in budgets
        for b in budgets
    }


def compute_cross_budget_pairs(
    data: dict[int, dict[str, np.ndarray]],
    budgets: tuple[int, ...] = VT_BUDGETS,
) -> dict[str, Any]:
    """Compute pairwise, baseline, convergence, adjacent, and MM drifts."""
    all_p = _all_img_pairs(data, budgets)
    b0, bmax = budgets[0], budgets[-1]
    adj = list(zip(budgets[:-1], budgets[1:]))
    return {
        "all_pairs": all_p,
        "baseline_vs_70": {f"{b0}_vs_{b}": all_p[f"{b0}_vs_{b}"] for b in budgets[1:]},
        "convergence_to_1120": {
            f"{b}_vs_{bmax}": all_p[f"{b}_vs_{bmax}"] for b in budgets[:-1]
        },
        "adjacent_steps": {f"{a}_to_{b}": all_p[f"{a}_vs_{b}"] for a, b in adj},
        "multimodal_vs_70": _mm_vs_baseline(data, budgets),
        "matrix_median_d_cos": _build_pair_matrix(all_p, budgets, "d_cos"),
        "matrix_median_d_l2": _build_pair_matrix(all_p, budgets, "d_l2"),
    }


def unbiased_cohen_d(x0: np.ndarray, x1: np.ndarray) -> float:
    """Compute unbiased Cohen's d (x1 minus x0 over pooled sample std)."""
    n0, n1 = x0.size, x1.size
    if n0 < 2 or n1 < 2:
        return 0.0
    v0 = float(np.var(x0, ddof=1))
    v1 = float(np.var(x1, ddof=1))
    pooled = math.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2))
    if pooled <= 1e-12:
        return 0.0
    return float((np.mean(x1) - np.mean(x0)) / pooled)


def rankdata_avg(arr: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (handling ties) in pure NumPy."""
    a = np.asarray(arr, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(a.size, dtype=np.float64)
    idx = 0
    while idx < a.size:
        end = idx + 1
        while end < a.size and sorted_a[end] == sorted_a[idx]:
            end += 1
        ranks[order[idx:end]] = 0.5 * (idx + 1 + end)
        idx = end
    return ranks


def mann_whitney_u_z(x0: np.ndarray, x1: np.ndarray) -> dict[str, float]:
    """Pure NumPy Mann-Whitney U test (normal approximation, two-sided)."""
    n0, n1 = x0.size, x1.size
    if n0 == 0 or n1 == 0:
        return {"u_stat": 0.0, "z_stat": 0.0, "p_value": 1.0}
    ranks = rankdata_avg(np.concatenate([x0, x1]))
    u1 = float(np.sum(ranks[n0:]) - n1 * (n1 + 1) / 2.0)
    mu = n0 * n1 / 2.0
    sigma = math.sqrt(n0 * n1 * (n0 + n1 + 1) / 12.0)
    z = (u1 - mu) / sigma if sigma > 1e-12 else 0.0
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {"u_stat": u1, "z_stat": float(z), "p_value": float(p_val)}


def matched_unmatched_margin(
    txt: np.ndarray, img: np.ndarray
) -> dict[str, float]:
    """Compute matched diagonal vs off-diagonal unmatched cosine margin."""
    sim = txt.astype(np.float64) @ img.astype(np.float64).T
    n = sim.shape[0]
    matched = float(np.mean(np.diag(sim)))
    off_sum = float(np.sum(sim) - np.trace(sim))
    unmatched = off_sum / max(n * (n - 1), 1)
    return {
        "matched_cos_mean": matched,
        "unmatched_cos_mean": unmatched,
        "margin": matched - unmatched,
    }


def analyze_cross_modal_vt(
    txt: np.ndarray, img: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    """Analyze text-to-image cosine distance, class split, and modality gap."""
    mask = finite_row_mask(txt, img)
    t_f, i_f, y_f = txt[mask], img[mask], labels[mask]
    d_cos, _, _ = pairwise_distances(t_f, i_f)
    y0, y1 = d_cos[y_f == 0], d_cos[y_f == 1]
    gap = float(np.linalg.norm(t_f.mean(axis=0) - i_f.mean(axis=0)))
    return {
        "n_valid": int(mask.sum()), "n_nan_overflow": int((~mask).sum()),
        "overall": summarize_distribution(d_cos),
        "y0_non_sarcastic": summarize_distribution(y0),
        "y1_sarcastic": summarize_distribution(y1),
        "delta_mean_y1_minus_y0": float(np.mean(y1) - np.mean(y0)),
        "cohen_d": unbiased_cohen_d(y0, y1),
        "mann_whitney": mann_whitney_u_z(y0, y1),
        "modality_gap_l2": gap,
        "cosine_margin": matched_unmatched_margin(t_f, i_f),
    }


def pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute Pearson r and Spearman rho in pure NumPy."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    if xf.size < 2 or np.std(xf) <= 1e-12 or np.std(yf) <= 1e-12:
        return {"pearson_r": 0.0, "spearman_rho": 0.0}
    pr = float(np.corrcoef(xf, yf)[0, 1])
    sr = float(np.corrcoef(rankdata_avg(xf), rankdata_avg(yf))[0, 1])
    return {"pearson_r": pr, "spearman_rho": sr}


def _bin_resolution_quantiles(
    area: np.ndarray, d_drift: np.ndarray, n_bins: int = 5
) -> list[dict[str, float]]:
    """Compute megapixel quantile bins vs drift quantiles for plotting."""
    mp = area / 1e6
    edges = np.unique(np.percentile(mp, np.linspace(0, 100, n_bins + 1)))
    rows = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (mp >= lo) & (mp <= hi if i == len(edges) - 2 else mp < hi)
        if np.any(mask):
            p25, p50, p75 = np.percentile(d_drift[mask], [25, 50, 75])
            rows.append({
                "mp_median": float(np.median(mp[mask])), "mp_min": float(lo),
                "mp_max": float(hi), "n": int(np.sum(mask)),
                "p25": float(p25), "p50": float(p50), "p75": float(p75),
            })
    return rows


def _resolution_buckets(
    area: np.ndarray, d_drift: np.ndarray
) -> dict[str, Any]:
    """Summarize drift across small, medium, and large pixel-area buckets."""
    masks = {
        "small_lt_250k": area < 250_000,
        "medium_250k_600k": (area >= 250_000) & (area <= 600_000),
        "large_gt_600k": area > 600_000,
    }
    return {
        k: summarize_distribution(d_drift[m]) if np.any(m) else {"n": 0}
        for k, m in masks.items()
    }


def analyze_resolution_sensitivity(
    data: dict[int, dict[str, np.ndarray]],
    budgets: tuple[int, ...] = VT_BUDGETS,
) -> dict[str, Any]:
    """Correlate image pixel area with vt_min -> vt_max embedding drift."""
    ref, hi = data[budgets[0]], data[budgets[-1]]
    mask = finite_row_mask(ref["img"], hi["img"])
    w = ref["img_widths"][mask].astype(np.float64)
    h = ref["img_heights"][mask].astype(np.float64)
    area = w * h
    d_drift, _, _ = pairwise_distances(ref["img"][mask], hi["img"][mask])
    corrs = pearson_and_spearman(np.log2(np.maximum(area, 1.0)), d_drift)
    return {
        "n_valid": int(mask.sum()),
        "correlations": corrs,
        "buckets": _resolution_buckets(area, d_drift),
        "megapixel_bins": _bin_resolution_quantiles(area, d_drift),
    }


def _extract_timing_entry(
    meta: dict[str, Any], vt: int, default_n: int
) -> tuple[float | None, int]:
    """Extract (elapsed_sec, n_images) from flexible metadata schemas."""
    key = str(vt)
    for container_key in ("runs", "timings", "per_vt", "budgets"):
        block = meta.get(container_key, {})
        if isinstance(block, dict) and key in block:
            val = block[key]
            if isinstance(val, dict):
                entry_n = int(val.get("n_images", val.get("n_rows", default_n)))
                for tk in ("elapsed_sec", "elapsed_s", "seconds", "wall_sec"):
                    if tk in val:
                        return float(val[tk]), entry_n
            elif isinstance(val, (int, float)):
                return float(val), default_n
    return None, default_n


def _runtime_row(
    sec: float | None, entry_n: int, n_rows: int
) -> dict[str, Any]:
    """Build one runtime & full-dataset completion-time row."""
    if sec is None or sec <= 0.0 or entry_n <= 0:
        return {"measured_2k_sec": None}
    sec_full = sec * (FULL_DATASET_ROWS / entry_n)
    return {
        "measured_sec": float(sec),
        "measured_n_images": int(entry_n),
        "measured_2k_sec": float(sec * (n_rows / entry_n)),
        "throughput_img_per_sec": float(entry_n / sec),
        "full_1x_t4_min": float(sec_full / 60.0),
        "full_4x_t4_min": float(sec_full / 240.0),
        "full_a100_5x_min": float(sec_full / 300.0),
        "full_a100_8x_min": float(sec_full / 480.0),
    }


def summarize_runtime(
    meta: dict[str, Any],
    n_rows: int,
    budgets: tuple[int, ...] = VT_BUDGETS,
) -> dict[str, Any]:
    """Build measured runtime & predicted full 24,635-row completion table."""
    per_vt = {
        str(vt): _runtime_row(*_extract_timing_entry(meta, vt, n_rows), n_rows)
        for vt in budgets
    }
    return {
        "n_rows": n_rows,
        "full_rows": FULL_DATASET_ROWS,
        "per_vt": per_vt,
        "raw_metadata": meta,
    }


def run_analysis(
    data_dir: Path, out_json: Path | None = None
) -> dict[str, Any]:
    """Run full VT distance, cross-modal, resolution, and runtime analysis."""
    data, meta = load_all_vt_data(data_dir)
    n_rows = int(data[VT_BUDGETS[0]]["img"].shape[0])
    cm = valmap(lambda d: analyze_cross_modal_vt(d["txt"], d["img"], d["labels"]), data)
    result = {
        "budgets": list(VT_BUDGETS),
        "n_rows": n_rows,
        "cross_budget": compute_cross_budget_pairs(data),
        "cross_modal": {str(k): v for k, v in cm.items()},
        "resolution_sensitivity": analyze_resolution_sensitivity(data),
        "runtime": summarize_runtime(meta, n_rows),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for distance distribution analysis."""
    p = argparse.ArgumentParser(description="Analyze MMSD2.0 VT distances.")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "mmsd2_vt_2k")
    out_def = ROOT / "results" / "mmsd2_vt_2k_distances.json"
    p.add_argument("--out-json", type=Path, default=out_def)
    return p.parse_args()


def main() -> None:
    """CLI entry point."""
    args = _parse_args()
    res = run_analysis(args.data_dir, args.out_json)
    print(f"Wrote {args.out_json} (n_rows={res['n_rows']})")


if __name__ == "__main__":
    main()
