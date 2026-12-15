#!/usr/bin/env python3
"""Benchmark AssetCache (ID / Bytes SHA-256 / Path stat-cache) in multimodal APO.

Runs REAL EmbeddingGemma 2 Text+Vision 440M (`mediapipe`) to measure:
  1. Uncached schema compilation (12 training PNGs + text options + head fitting).
  2. Cold AssetCache population + disk save/load footprint (`include_bytes=False`).
  3. 10-iteration APO schema-compile sweeps referencing examples by ID, Path, Bytes.
  4. Cross-reference deduplication (Path -> Bytes -> ID -> copied Path: 0 re-embeds).
  5. Micro-benchmark of ID vs. Path-stat vs. Bytes-SHA256 resolution overhead.
  6. Bit-exact weight parity + held-out image classification accuracy.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gemma_decision import (
    AssetCache,
    BinaryExamplesQuestion,
    ChoiceExamplesQuestion,
    CompiledSchema,
    ContrastQuestion,
    GemmaEmbedder,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
OUT_JSON = BASE_DIR / "results" / "benchmark_apo_asset_cache.json"

_CARD_SPECS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], list[tuple[str, list[str]]]]] = {
    "billing": (
        (248, 250, 255), (30, 80, 165),
        [
            ("INVOICE #8841 - DUPLICATE CHARGE", ["Pro Plan $199.00 x2", "VISA 4242 OVERBILLED", "REFUND REQUESTED"]),
            ("RECEIPT #9102 - CARD DECLINED", ["Monthly Billing $49.00", "Duplicate Debit Alert", "Dispute #401"]),
            ("STATEMENT #7720 - TAX ERROR", ["Enterprise Seat $500", "Wrong VAT Applied", "Credit Memo Needed"]),
            ("BILLING NOTICE #5519 - REFUND", ["Canceled Plan Charged", "Mastercard 1188", "Reverse $299 Charge"]),
            ("INVOICE #9910 - DOUBLE BILLED", ["Annual Renewal $899", "Charged Twice Today", "Billing Dispute"]),
            ("PAYMENT RECEIPT #6604 - FEE", ["Unexpected Late Fee", "Auto-Pay Error $75", "Request Reimbursement"]),
        ],
    ),
    "technical": (
        (22, 26, 34), (195, 42, 42),
        [
            ("HTTP 502 BAD GATEWAY", ["ERR_UPSTREAM_TIMEOUT", "api/v2/auth/login", "NullPointerException"]),
            ("HTTP 500 INTERNAL ERROR", ["Worker Crash SIGSEGV", "Database Pool Exhausted", "Retry Failed"]),
            ("APP CRASH REPORT - IOS", ["EXC_BAD_ACCESS 0x00", "Sign-In Freeze Crash", "Stacktrace Attached"]),
            ("TLS HANDSHAKE FAILURE", ["ERR_CERT_EXPIRED", "API Gateway Refused", "503 Service Down"]),
            ("HTTP 504 GATEWAY TIMEOUT", ["Backend Unreachable", "Auth Token 502 Error", "Outage Detected"]),
            ("RUNTIME EXCEPTION 500", ["Unhandled Promise Crash", "Dashboard Freeze Bug", "Server Stack Error"]),
        ],
    ),
    "shipping": (
        (253, 248, 238), (185, 108, 20),
        [
            ("COURIER TRACKING - DELAYED", ["Tracking 1Z999AA101", "DAMAGED BOX ON HOLD", "Memphis Hub 5d Late"]),
            ("DELIVERY EXCEPTION NOTICE", ["Parcel Crushed Transit", "Missing Front Door", "Carrier Claim Open"]),
            ("WAREHOUSE HOLD - PARCEL", ["Label Damaged Barcode", "Stuck In Transit 7d", "Courier Reroute"]),
            ("SHIPPING ALERT - LOST BOX", ["Marked Delivered None", "Missing Package Item", "Freight Investigation"]),
            ("TRACKING #8821 - DAMAGED", ["Broken Seal On Box", "Courier Return Depot", "Delayed Shipment"]),
            ("PARCEL EXCEPTION - HOLD", ["Address Undeliverable", "Package At Warehouse", "Delivery Rescheduled"]),
        ],
    ),
}


def _load_fonts() -> tuple[Any, Any]:
    try:
        return (
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24),
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19),
        )
    except Exception:
        d = ImageFont.load_default()
        return d, d


def _render_card_png(
    path: Path, bg: tuple[int, int, int], accent: tuple[int, int, int],
    header: str, lines: list[str],
) -> bytes:
    img = Image.new("RGB", (512, 320), color=bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 512, 60], fill=accent)
    f_lg, f_md = _load_fonts()
    draw.text((18, 16), header, fill=(255, 255, 255), font=f_lg)
    fg = (232, 236, 242) if sum(bg) < 300 else (24, 28, 38)
    for i, line in enumerate(lines):
        draw.text((22, 84 + i * 44), line, fill=fg, font=f_md)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    path.write_bytes(data)
    return data


def _build_dataset(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train, test = [], []
    for cls_name, (bg, accent, cards) in _CARD_SPECS.items():
        for idx, (hdr, lines) in enumerate(cards):
            aid = f"{cls_name}_{idx:02d}"
            p = root / f"{aid}.png"
            data = _render_card_png(p, bg, accent, hdr, lines)
            rec = {"id": aid, "label": cls_name, "desc": hdr, "path": p, "bytes": data}
            (train if idx < 4 else test).append(rec)
    return train, test


def _make_schema(
    train: list[dict[str, Any]], mode: str, iteration: int,
) -> dict[str, Any]:
    by_cls: dict[str, list[Any]] = {"billing": [], "technical": [], "shipping": []}
    for r in train:
        val = r["id"] if mode == "id" else (r["path"] if mode == "path" else r["bytes"])
        by_cls[r["label"]].append(val)
    reg = (0.002, 0.005, 0.01, 0.02, 0.05)[iteration % 5]
    pos_b = by_cls["billing"]
    neg_b = by_cls["technical"] + by_cls["shipping"]
    return {
        "dept_choice": ChoiceExamplesQuestion(by_cls, reg=reg),
        "is_billing": BinaryExamplesQuestion(pos_b, neg_b, reg_grid=(reg,)),
        "img_contrast": ContrastQuestion(positive=pos_b[0], negative=neg_b[0]),
        "txt_contrast": ContrastQuestion(
            positive="Invoice overbilling, duplicate charge, or credit card refund.",
            negative="Server crash 502 error or delayed courier shipping package.",
        ),
    }


def _time_apo_loop(
    train: list[dict[str, Any]], mode: str, cache: AssetCache,
    embedder: GemmaEmbedder | None, n_iters: int = 10,
) -> dict[str, Any]:
    times, hits, misses, fit_ms, iter0 = [], 0, 0, 0.0, None
    for it in range(n_iters):
        t0 = time.perf_counter()
        sc, st = CompiledSchema.compile_with_stats(_make_schema(train, mode, it), embedder, cache=cache)
        times.append((time.perf_counter() - t0) * 1000.0)
        iter0 = sc if it == 0 else iter0
        hits += st["example_hits"] + st["option_hits"]
        misses += st["example_misses"] + st["option_misses"]
        fit_ms += st["fit_ms"]
    return {
        "mode": mode, "iterations": n_iters, "total_ms": round(sum(times), 3),
        "mean_iter_ms": round(float(np.mean(times)), 3),
        "median_iter_ms": round(float(np.median(times)), 3),
        "mean_fit_ms": round(fit_ms / n_iters, 3),
        "total_hits": hits, "total_misses": misses, "schema": iter0,
    }


def _make_1080p_jpeg(root: Path, cache: AssetCache) -> bytes:
    big_p = root / "big_1080p.jpg"
    arr = np.random.default_rng(7).integers(0, 255, (1080, 1920, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    big_bytes = buf.getvalue()
    big_p.write_bytes(big_bytes)
    cache.register(id="big_1080p", path=big_p)
    return big_bytes


def _microbench_resolution(
    cache: AssetCache, sample: dict[str, Any], root: Path, n_runs: int = 1000
) -> dict[str, float]:
    big_bytes = _make_1080p_jpeg(root, cache)
    cases = [
        ("id_lookup_us", sample["id"]), ("path_stat_hit_us", sample["path"]),
        ("bytes_png_sha256_us", sample["bytes"]),
        ("bytes_1080p_jpeg_sha256_us", big_bytes),
    ]
    out = {
        "png_kb": round(len(sample["bytes"]) / 1024, 1),
        "jpeg_1080p_kb": round(len(big_bytes) / 1024, 1),
    }
    for name, ref in cases:
        t0 = time.perf_counter()
        for _ in range(n_runs):
            cache.resolve_example(ref)
        out[name] = round(((time.perf_counter() - t0) / n_runs) * 1e6, 2)
    return out


def _eval_heldout_accuracy(
    schema: CompiledSchema, test: list[dict[str, Any]],
    cache: AssetCache, emb: GemmaEmbedder,
) -> dict[str, Any]:
    refs = [r["path"] for r in test]
    t0 = time.perf_counter()
    schema.evaluate(refs, cache=cache, embedder=emb)
    cold_eval_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    res2, st2 = schema.evaluate(refs, cache=cache, embedder=None)
    warm_eval_ms = (time.perf_counter() - t0) * 1000.0
    y_true = [r["label"] for r in test]
    acc_choice = sum(p == t for p, t in zip(res2.selected["dept_choice"], y_true)) / len(y_true)
    acc_bin = sum(bool(p) == (t == "billing") for p, t in zip(res2.selected["is_billing"], y_true)) / len(y_true)
    return {
        "choice_acc": round(acc_choice, 4), "binary_acc": round(acc_bin, 4),
        "cold_eval_ms": round(cold_eval_ms, 1), "warm_eval_ms": round(warm_eval_ms, 3),
        "warm_hits": st2["cls"]["hits"],
    }


def _check_parity_and_cross_dedup(
    s_uncached: CompiledSchema, loops: dict[str, dict[str, Any]],
    train: list[dict[str, Any]], cache: AssetCache, root: Path,
) -> dict[str, Any]:
    copy_path = root / "copied_billing_00.png"
    copy_path.write_bytes(train[0]["bytes"])
    _, st_copy = cache.get_or_embed_examples(
        None, [train[0]["id"], train[0]["bytes"], train[0]["path"], copy_path]
    )
    diffs = {
        m: float(np.max(np.abs(s_uncached.W_cls - loops[m]["schema"].W_cls)))
        for m in ("id", "path", "bytes")
    }
    return {
        "max_weight_diff_vs_uncached": diffs,
        "cross_ref_hits_4of4": st_copy["hits"] == 4 and st_copy["misses"] == 0,
    }


def _run_disk_reload_bench(
    cache: AssetCache, train: list[dict[str, Any]], root: Path
) -> dict[str, Any]:
    store_path = root / "apo_cache"
    cache.save(store_path, include_bytes=False)
    t0 = time.perf_counter()
    reloaded = AssetCache.load(store_path)
    reload_ms = (time.perf_counter() - t0) * 1000.0
    rel_loop = _time_apo_loop(train, "id", reloaded, embedder=None, n_iters=10)
    disk_kb = round(sum(p.stat().st_size for p in root.glob("apo_cache*")) / 1024, 2)
    clean_rel = {k: v for k, v in rel_loop.items() if k != "schema"}
    return {**clean_rel, "reload_ms": round(reload_ms, 3), "cache_disk_kb": disk_kb}


def _compute_speedups(
    uncached_ms: float, cold_ms: float, loops: dict[str, dict[str, Any]]
) -> dict[str, float]:
    est_10 = uncached_ms * 10.0
    id_mean = loops["id"]["mean_iter_ms"]
    return {
        "cold_iter1_dedup_x": round(uncached_ms / cold_ms, 2),
        "warm_10iter_id_x": round(est_10 / loops["id"]["total_ms"], 1),
        "warm_10iter_path_x": round(est_10 / loops["path"]["total_ms"], 1),
        "warm_10iter_bytes_x": round(est_10 / loops["bytes"]["total_ms"], 1),
        "total_10iter_cold_plus_9warm_id_x": round(
            est_10 / (cold_ms + id_mean * 9.0), 1
        ),
    }


def _format_report(
    unc: tuple[float, dict[str, Any]], cold: tuple[float, dict[str, Any]],
    loops: dict[str, dict[str, Any]], extras: dict[str, Any],
) -> dict[str, Any]:
    (unc_ms, st_u), (cold_ms, st_c) = unc, cold
    clean = {m: {k: v for k, v in d.items() if k != "schema"} for m, d in loops.items()}
    return {
        "model": MODEL_440M.name,
        "schema_summary": "12 train PNGs (3 classes) + ChoiceExamples + BinaryExamples + Image/Text Contrast",
        "uncached_1iter": {
            "total_ms": round(unc_ms, 1), "embed_ms": round(st_u["embed_ms"], 1),
            "fit_ms": round(st_u["fit_ms"], 3), "example_embeds": st_u["example_misses"],
            "projected_10iter_ms": round(unc_ms * 10.0, 1),
        },
        "cached_cold_1iter": {
            "total_ms": round(cold_ms, 1), "unique_example_embeds": st_c["unique_example_misses"],
            "example_hits_within_iter1": st_c["example_hits"],
        },
        "cached_warm_10iter_loops": clean, "speedups": _compute_speedups(unc_ms, cold_ms, clean), **extras,
    }


def _run_benchmark_core(root: Path, emb: GemmaEmbedder) -> dict[str, Any]:
    train, test = _build_dataset(root)
    t0 = time.perf_counter()
    s_unc, st_unc = CompiledSchema.compile_with_stats(_make_schema(train, "path", 0), embedder=emb)
    unc_ms = (time.perf_counter() - t0) * 1000.0
    cache = AssetCache(store_256_int8=True, model_id=emb.model_id)
    for r in train:
        cache.register(id=r["id"], description=None, path=r["path"])
    t0 = time.perf_counter()
    _, st_cold = CompiledSchema.compile_with_stats(_make_schema(train, "id", 0), embedder=emb, cache=cache)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    loops = {m: _time_apo_loop(train, m, cache, emb, n_iters=10) for m in ("id", "path", "bytes")}
    extras = {
        "disk_reloaded_zero_mediapipe_10iter": _run_disk_reload_bench(cache, train, root),
        "parity_and_dedup": _check_parity_and_cross_dedup(s_unc, loops, train, cache, root),
        "resolution_microbench": _microbench_resolution(cache, train[0], root),
        "heldout_test_6imgs": _eval_heldout_accuracy(loops["id"]["schema"], test, cache, emb),
    }
    return _format_report((unc_ms, st_unc), (cold_ms, st_cold), loops, extras)


def main() -> None:
    if not MODEL_440M.exists():
        raise FileNotFoundError(f"Missing 440M model at {MODEL_440M}")
    with tempfile.TemporaryDirectory() as tmp:
        with GemmaEmbedder(MODEL_440M, l2_normalize=True) as emb:
            report = _run_benchmark_core(Path(tmp), emb)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
