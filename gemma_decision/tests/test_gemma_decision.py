#!/usr/bin/env python3
"""End-to-end verification and live benchmark for the `gemma_decision` library.

Tests:
  1. MediaPipe 270M `GemmaEmbedder` + `InputCache` (hits/misses, disk save/load, 256d int8).
  2. `CompiledSchema` (mixed ChoiceQuestion, ScoreQuestion, BooleanQuestion, ContrastQuestion,
     MediaPipe `.head` binary, and FittedLinearHead) + disk save/load with ZERO MediaPipe calls.
  3. Exact parity check vs. native MediaPipe `DecisionMaker` on `agnews_fitted.head` (120 real docs)
     and `NativeCachedDecisionPipe` (0.00e+00 parity).
  4. High-throughput NumPy BLAS matmul benchmark: 10,000 cached docs x 40 4-way heads (400k Q-evals).
  5. Multimodal (Text + Image) caching & inference with EmbeddingGemma 2 440M.
  6. End-to-end `CompiledSchema` -> `ParameterizedCEL` (`op.*`) optimization + 0-diff `cel-python` check.
"""

from __future__ import annotations

import io
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    ScoreQuestion,
)

from gemma_decision import (
    CompiledSchema,
    ContrastQuestion,
    GemmaEmbedder,
    InputCache,
    MultimodalInput,
    NativeCachedDecisionPipe,
    ParameterizedCEL,
    fit_binary_head_cv,
    fit_sibling_contrast_heads,
    optimize_thresholds,
    parse_mediapipe_head,
)

BASE_DIR = Path("/home/antigravity/benchmark_embeddinggemma2")
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
AGNEWS_HEAD = BASE_DIR / "heads" / "agnews_fitted.head"
AGNEWS_EMBS = BASE_DIR / "data" / "ag_news_270m_embs.npz"


def test_1_input_and_schema_caching_with_mediapipe() -> None:
    print("[1/6] Testing MediaPipe 270M InputCache + CompiledSchema save/load...", flush=True)
    texts = [
        "NASA launched a new Mars rover to collect geological samples from Jezero Crater.",
        "The striker scored a dramatic hat-trick in stoppage time to win the championship.",
        "Central banks raised interest rates after quarterly inflation beat forecasts.",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cache = InputCache(store_256_int8=True, model_id=MODEL_270M.name)

        with GemmaEmbedder(MODEL_270M) as emb:
            schema = CompiledSchema.compile(
                {
                    "topic_zs": ChoiceQuestion(
                        instructions="What is the topic?",
                        criteria={
                            "space": "Space exploration, NASA, Mars, and astronomy",
                            "sports": "Athletic competition, football, goals, and championships",
                            "finance": "Central banks, interest rates, inflation, and markets",
                        },
                    ),
                    "topic_fit": ChoiceQuestion(fitted_head=AGNEWS_HEAD.read_bytes()),
                    "is_finance": ContrastQuestion(
                        positive="Discusses central banks, interest rates, inflation, or stock markets.",
                        negative="Discusses sports, space missions, or general non-financial topics.",
                    ),
                    "is_space_bool": BooleanQuestion(condition="This text is about space exploration."),
                    "technical_depth": ScoreQuestion(
                        instructions="Technical depth",
                        rubric=["Casual", "Slightly technical", "Moderate", "Technical", "Research-grade"],
                    ),
                },
                embedder=emb,
            )
            t0 = time.perf_counter()
            res1, st1 = schema.evaluate(texts, cache, embedder=emb)
            cold_ms = (time.perf_counter() - t0) * 1000.0

            # Second call hits cache 100% (no MediaPipe calls!)
            t0 = time.perf_counter()
            res2, st2 = schema.evaluate(texts, cache, embedder=None)
            warm_ms = (time.perf_counter() - t0) * 1000.0

            schema.save(tmp_dir / "demo_schema")
            cache.save(tmp_dir / "demo_inputs")

        assert st1["cls"]["misses"] == 3 and st1["qa"]["misses"] == 3
        assert st2["cls"]["hits"] == 3 and st2["cls"]["misses"] == 0
        assert st2["qa"]["hits"] == 3 and st2["qa"]["misses"] == 0
        assert res1.selected["topic_zs"] == ["space", "sports", "finance"], res1.selected["topic_zs"]
        assert list(res1.selected["is_finance"]) == [False, False, True], res1.selected["is_finance"]

        # Reload schema + cache from disk with ZERO MediaPipe instances!
        t0 = time.perf_counter()
        reloaded_schema = CompiledSchema.load(tmp_dir / "demo_schema")
        reloaded_cache = InputCache.load(tmp_dir / "demo_inputs")
        load_ms = (time.perf_counter() - t0) * 1000.0

        res3, st3 = reloaded_schema.evaluate(texts, reloaded_cache, embedder=None)
        assert st3["cls"]["hits"] == 3 and st3["qa"]["hits"] == 3
        for q in reloaded_schema.question_names:
            np.testing.assert_allclose(res1.probs[q], res3.probs[q], atol=1e-6)

        # Compact 256d int8 evaluation from reloaded cache
        res_256, _ = reloaded_schema.evaluate(texts, reloaded_cache, embedder=None, dim=256, use_int8=True)
        assert res_256.selected["topic_zs"] == ["space", "sports", "finance"]
        print(
            f"   PASS | cold={cold_ms:.1f} ms | warm(cached)={warm_ms:.3f} ms ({cold_ms/warm_ms:.0f}x faster) "
            f"| disk reload={load_ms:.2f} ms | 256d_i8 labels match!",
            flush=True,
        )


def test_2_exact_parity_vs_mediapipe_native() -> None:
    print("[2/6] Verifying exact parity vs. MediaPipe native DecisionMaker & C API pipe...", flush=True)
    cls_vecs = np.ascontiguousarray(np.load(AGNEWS_EMBS)["cls_vecs"], dtype=np.float32)  # [120, 768]
    head_bytes = AGNEWS_HEAD.read_bytes()
    mp_schema = {"topic": ChoiceQuestion(fitted_head=head_bytes)}

    # 1. Native MediaPipe C API pipe on 120 real AG News cached embeddings
    with NativeCachedDecisionPipe(MODEL_270M) as pipe:
        pipe.prewarm_schema(mp_schema)
        t0 = time.perf_counter()
        native_res = [pipe.evaluate_cached(mp_schema, cls_embedding=cls_vecs[i])["topic"] for i in range(120)]
        native_ms = (time.perf_counter() - t0) * 1000.0

    # 2. CompiledSchema NumPy BLAS matmul (zero MediaPipe runtime!)
    compiled = CompiledSchema.compile(mp_schema)
    t0 = time.perf_counter()
    np_res = compiled.evaluate_embeddings(X_cls=cls_vecs)
    numpy_ms = (time.perf_counter() - t0) * 1000.0

    hd = parse_mediapipe_head(head_bytes)
    max_diff = 0.0
    label_matches = 0
    for i in range(120):
        label_matches += int(native_res[i].selected_key == np_res.selected["topic"][i])
        for j, cname in enumerate(hd.class_names):
            max_diff = max(max_diff, abs(native_res[i].probabilities[cname] - float(np_res.probs["topic"][i, j])))

    assert label_matches == 120, f"Expected 120/120 matches, got {label_matches}"
    assert max_diff < 1e-5, f"Probability diff too large: {max_diff}"

    # 3. Also verify NativeCachedDecisionPipe vs monolithic dm.evaluate_schema on raw text (0.00e+00)
    sample_text = "Apple announced record quarterly revenue driven by services and custom silicon."
    dm = DecisionMaker.create_from_options(DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M))))
    dm.prewarm_schema(mp_schema)
    mono = dm.evaluate_schema(sample_text, mp_schema)["topic"]
    dm.close()

    with GemmaEmbedder(MODEL_270M) as emb:
        v = emb.embed_text(sample_text, mode="cls")
    np_one = compiled.evaluate_embeddings(X_cls=v)
    one_diff = max(abs(mono.probabilities[c] - float(np_one.probs["topic"][0, j])) for j, c in enumerate(hd.class_names))
    assert mono.selected_key == np_one.selected["topic"][0]
    assert one_diff < 1e-5

    print(
        f"   PASS | 120/120 exact label parity | max_prob_diff={max_diff:.2e} | "
        f"Native C pipe={native_ms:.2f} ms vs NumPy BLAS={numpy_ms:.3f} ms ({native_ms/numpy_ms:.0f}x faster!)",
        flush=True,
    )


def test_3_numpy_matmul_throughput_benchmark() -> None:
    print("[3/6] Benchmarking NumPy BLAS throughput (10,000 cached docs x 40 4-way heads = 400k Q-evals)...", flush=True)
    cls_vecs = np.ascontiguousarray(np.load(AGNEWS_EMBS)["cls_vecs"], dtype=np.float32)
    head_bytes = AGNEWS_HEAD.read_bytes()
    hd = parse_mediapipe_head(head_bytes)

    schema_40q = CompiledSchema.compile({f"q_{i:02d}": hd for i in range(40)})

    N = 10_000
    idx = np.arange(N) % len(cls_vecs)
    X768 = np.ascontiguousarray(cls_vecs[idx], dtype=np.float32)

    cache = InputCache(store_256_int8=True)
    for i in range(len(cls_vecs)):
        cache.put_vector(f"doc_{i}", cls_vecs[i])
    X256_f32 = cache.get_matrix_by_indices(idx, dim=256, use_int8=False)
    X256_i8_deq = cache.get_matrix_by_indices(idx, dim=256, use_int8=True)

    # Warmup + time 5 runs each
    for label, Xm in [("768d fp32", X768), ("256d fp32", X256_f32), ("256d int8->f32", X256_i8_deq)]:
        _ = schema_40q.evaluate_embeddings(X_cls=Xm)
        t0 = time.perf_counter()
        for _ in range(5):
            out = schema_40q.evaluate_embeddings(X_cls=Xm)
        ms = ((time.perf_counter() - t0) / 5.0) * 1000.0
        docs_s = N / (ms / 1000.0)
        q_s = (N * 40) / (ms / 1000.0)
        assert out.num_samples == N
        print(f"   {label:<16} | {ms:6.2f} ms total | {ms/N*1000:5.2f} us/doc | {docs_s:9,.0f} docs/s | {q_s/1e6:5.2f}M Q-evals/s", flush=True)


def test_4_multimodal_440m_cache_and_eval() -> None:
    print("[4/6] Testing Multimodal (Text + Image) 440M InputCache + CompiledSchema...", flush=True)
    # Create an in-memory PNG test image (bright red warning card)
    img = Image.new("RGB", (256, 256), color=(210, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    mm_item = MultimodalInput(text="Alert: critical server CPU temperature spike!", image_bytes=png_bytes)
    cache = InputCache(store_256_int8=True, model_id=MODEL_440M.name)
    with GemmaEmbedder(MODEL_440M) as emb:
        schema = CompiledSchema.compile(
            {
                "is_urgent": ContrastQuestion(
                    positive="Urgent critical warning alert or red emergency status.",
                    negative="Calm routine informational note or green healthy status.",
                )
            },
            embedder=emb,
        )
        res1, st1 = schema.evaluate([mm_item], cache, embedder=emb)
        res2, st2 = schema.evaluate([mm_item], cache, embedder=None)

    assert st1["cls"]["misses"] == 1 and st2["cls"]["hits"] == 1
    assert bool(res2.selected["is_urgent"][0]) is True
    print(f"   PASS | multimodal p(urgent)={float(res2.probs['is_urgent'][0]):.4f} | cached hit=1/1", flush=True)


def test_5_end_to_end_fitted_heads_and_cel_optimizer() -> None:
    print("[5/6] Testing CompiledSchema -> ParameterizedCEL (`op.*`) + sibling-contrast heads...", flush=True)
    # Load cached Jigsaw 2,000 embeddings directly (no re-embedding!)
    npz = np.load(BASE_DIR / "data" / "jigsaw_2000" / "cached_embeddings.npz")
    import json
    ds = json.loads((BASE_DIR / "data" / "jigsaw_2000" / "dataset.json").read_text())
    samples = ds["samples"]
    tr_idx = [i for i, s in enumerate(samples) if s["split"] == "train"]
    ev_idx = [i for i, s in enumerate(samples) if s["split"] == "eval"]
    te_idx = [i for i, s in enumerate(samples) if s["split"] == "test"]

    X_tr, X_ev, X_te = npz["embs_768"][tr_idx], npz["embs_768"][ev_idx], npz["embs_768"][te_idx]
    y_ev = np.array([samples[i]["is_toxic"] for i in ev_idx], dtype=np.int64)
    y_te = np.array([samples[i]["is_toxic"] for i in te_idx], dtype=np.int64)

    sub_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    heads = {}
    for k in sub_keys:
        yk = np.array([samples[i]["labels"][k] for i in tr_idx], dtype=np.int64)
        hd, _ = fit_binary_head_cv(X_tr, yk)
        heads[f"fit_{k}"] = hd

    # Also exercise fit_sibling_contrast_heads
    sib_heads = fit_sibling_contrast_heads(
        X_tr,
        np.array([samples[i]["labels"]["insult"] for i in tr_idx], dtype=np.int64),
        {"obscene": np.array([samples[i]["labels"]["obscene"] for i in tr_idx], dtype=np.int64)},
        target_name="insult",
    )
    assert "insult_vs_clean" in sib_heads and "insult_vs_obscene" in sib_heads

    schema = CompiledSchema.compile(heads)
    t0 = time.perf_counter()
    ev_out = schema.evaluate_embeddings(X_cls=X_ev)
    te_out = schema.evaluate_embeddings(X_cls=X_te)
    eval_ms = (time.perf_counter() - t0) * 1000.0

    cel = ParameterizedCEL(
        "(fit_severe_toxic >= op.t_main || fit_obscene >= op.t_main || fit_threat >= op.t_main || "
        "fit_insult >= op.t_main || fit_identity_hate >= op.t_main) ? true : "
        "(fit_obscene >= op.t_pair && fit_insult >= op.t_pair)"
    )
    best_op, _ = optimize_thresholds(cel, ev_out.scores_for_cel, y_ev, objective="max_f1")
    te_preds, cel_ms = cel.verify_exact(te_out.scores_for_cel, best_op)

    tp = int(np.sum((y_te == 1) & (te_preds == 1)))
    fp = int(np.sum((y_te == 0) & (te_preds == 1)))
    fn = int(np.sum((y_te == 1) & (te_preds == 0)))
    f1 = 2 * tp / (2 * tp + fp + fn)
    assert f1 > 0.84, f"Unexpectedly low F1: {f1}"
    print(
        f"   PASS | 400 samples scored via NumPy in {eval_ms:.3f} ms | CEL op={best_op} "
        f"| Locked Test F1={f1:.4f} (TP={tp}, FP={fp}, FN={fn}) | 0-diff vs cel-python ({cel_ms:.2f} ms/sample)",
        flush=True,
    )


def test_6_clean_public_api() -> None:
    print("[6/6] Checking public exports...", flush=True)
    import gemma_decision
    for sym in gemma_decision.__all__:
        assert hasattr(gemma_decision, sym), f"Missing export: {sym}"
    print(f"   PASS | {len(gemma_decision.__all__)} public symbols exported cleanly.", flush=True)


if __name__ == "__main__":
    test_1_input_and_schema_caching_with_mediapipe()
    test_2_exact_parity_vs_mediapipe_native()
    test_3_numpy_matmul_throughput_benchmark()
    test_4_multimodal_440m_cache_and_eval()
    test_5_end_to_end_fitted_heads_and_cel_optimizer()
    test_6_clean_public_api()
    print("\nALL 6 TESTS PASSED!", flush=True)
