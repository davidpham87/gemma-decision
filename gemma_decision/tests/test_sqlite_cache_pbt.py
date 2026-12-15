"""Hypothesis PBT, contract, and multi-model tests for SqliteAssetCache."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import threading
from typing import Sequence

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from gemma_decision import (
    BinaryExamplesQuestion,
    ChoiceExamplesQuestion,
    CompiledSchema,
    ContrastQuestion,
    DatasetBatch,
    ExampleRef,
    GemmaEmbedder,
    MultimodalInput,
    SqliteAssetCache,
    clear_managed_cache_pool,
    normalize_l2,
)


class _CountingFakeEmbedder:
    """Deterministic 768d embedder tracking every forward pass per item/option."""

    def __init__(self, model_id: str = "model-440m:vt70") -> None:
        self.model_id = model_id
        self.item_calls = 0
        self.option_calls = 0

    def _vec(self, payload: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        return normalize_l2(rng.standard_normal(768).astype(np.float32))

    def embed_item(self, item: str | MultimodalInput, mode: str = "cls") -> np.ndarray:
        self.item_calls += 1
        if isinstance(item, str):
            raw = f"{self.model_id}|{mode}|t:{item}".encode("utf-8")
        else:
            raw = f"{self.model_id}|{mode}|t:{item.text or ''}|b:".encode("utf-8") + (
                item.image_bytes or b""
            )
        return self._vec(raw)

    def embed_batch(self, items: Sequence[str | MultimodalInput], mode: str = "cls") -> np.ndarray:
        return np.stack([self.embed_item(it, mode=mode) for it in items], axis=0)

    def embed_option(self, text: str, title: str = "none") -> np.ndarray:
        self.option_calls += 1
        return self._vec(f"{self.model_id}|opt|{title}|{text}".encode("utf-8"))


_img_st = st.binary(min_size=16, max_size=256)
_txt_st = st.text(min_size=2, max_size=40).filter(lambda s: not s.startswith("img"))


@settings(max_examples=20, deadline=None)
@given(txt1=_txt_st, txt2=_txt_st, b1=_img_st, b2=_img_st)
def test_pbt_sqlite_unified_text_image_multimodal_persistence(
    txt1: str, txt2: str, b1: bytes, b2: bytes
) -> None:
    """Text, image (ID/path/bytes/copy), and multimodal pairs persist in SQLite."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db, p1, p2 = root / "c.sqlite", root / "a.png", root / "copy_a.png"
        p1.write_bytes(b1)
        p2.write_bytes(b1)
        emb, mm = _CountingFakeEmbedder(), MultimodalInput(text=txt2, image_bytes=b2)
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as c1:
            c1.register(id="img_a", path=p1)
            X1, st1 = c1.get_or_embed_examples(emb, [txt1, "img_a", mm])
            assert st1["unique_misses"] == 3
        with SqliteAssetCache(db, embedding_dim=768, embedding_dtype="float32") as c2:
            X2, st2 = c2.get_or_embed_examples(None, [txt1, b1, p1, p2, mm])
            assert st2["l2_hits"] == 5 and st2["misses"] == 0
            np.testing.assert_allclose(X1[[0, 1, 1, 1, 2]], X2, atol=0.0)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10000))
def test_pbt_direct_ndarray_embedding_passthrough(seed: int) -> None:
    """Direct np.ndarray & ExampleRef.from_embedding bypass embedder bit-for-bit."""
    rng = np.random.default_rng(seed)
    vecs = [normalize_l2(rng.standard_normal(768).astype(np.float32)) for _ in range(6)]
    with SqliteAssetCache(":memory:", model_id="m-direct", embedding_dim=768, embedding_dtype="float32") as cache:
        ids = [cache.register(id=f"a_{i}", description=f"d_{i}", embedding=vecs[i]).id for i in range(6)]
        s_c = CompiledSchema.compile({
            "bin": BinaryExamplesQuestion(ids[:3], ids[3:], reg_grid=(0.01,)),
            "ch": ChoiceExamplesQuestion({"x": ids[:3], "y": ids[3:]}, reg=0.01),
            "ctr": ContrastQuestion(positive=ids[0], negative=ids[4]),
        }, embedder=None, cache=cache)
        s_d, st = CompiledSchema.compile_with_stats({
            "bin": BinaryExamplesQuestion(vecs[:3], [ExampleRef.from_embedding(v) for v in vecs[3:]], reg_grid=(0.01,)),
            "ch": ChoiceExamplesQuestion({"x": vecs[:2] + [ids[2]], "y": vecs[3:]}, reg=0.01),
            "ctr": ContrastQuestion(positive=vecs[0], negative=ids[4]),
        }, embedder=None, cache=cache)
        assert st["direct_embeddings"] == 12
        np.testing.assert_allclose(s_c.W_cls, s_d.W_cls, atol=0.0)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=5000), use_int8=st.booleans())
def test_pbt_dataset_batch_shuffle_slab_and_zero_copy_slice(
    seed: int, use_int8: bool
) -> None:
    """DatasetBatch slab round-trips identically, aligns labels, and slices zero-copy."""
    dim = 256 if use_int8 else 768
    with tempfile.TemporaryDirectory() as tmp:
        db, emb = Path(tmp) / "slab.sqlite", _CountingFakeEmbedder()
        items, labels = [f"doc_{i}" for i in range(12)], np.arange(12, dtype=np.int64)
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as c1:
            b1 = c1.materialize_batch(emb, items, labels=labels, dim=dim, use_int8=use_int8, shuffle_seed=seed, slab_name="s0")
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as c2:
            b2 = c2.materialize_batch(None, items, labels=labels, dim=dim, use_int8=use_int8, shuffle_seed=seed, slab_name="s0")
        assert b1.ids == b2.ids and b1.X_cls is not None and b2.X_cls is not None
        np.testing.assert_allclose(b1.X_cls, b2.X_cls, atol=0.0)
        np.testing.assert_array_equal(b1.labels, b2.labels)
        assert [c2.get(aid).description for aid in b1.ids] == [f"doc_{int(x)}" for x in b1.labels]
        assert np.shares_memory(b2.slice(2, 7).X_cls, b2.X_cls)
        with pytest.raises(KeyError), SqliteAssetCache(db, model_id=emb.model_id) as c3:
            c3.materialize_batch(None, items[:-1] + ["uncached_doc"], dim=dim, use_int8=use_int8, shuffle_seed=seed, slab_name="s0")


def test_multimodel_coexistence_and_wal_restart() -> None:
    """Different model_ids share one SQLite DB without collision across restarts."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "shared.sqlite"
        e270 = _CountingFakeEmbedder("model-270m")
        e440 = _CountingFakeEmbedder("model-440m:vt70")
        with SqliteAssetCache(db, model_id=e270.model_id) as c270:
            X_270, _ = c270.get_or_embed_examples(e270, ["alpha", "beta"])
        with SqliteAssetCache(db, model_id=e440.model_id) as c440:
            X_440, st_440 = c440.get_or_embed_examples(e440, ["alpha", "beta"])
        assert st_440["misses"] == 2 and not np.allclose(X_270, X_440)
        with SqliteAssetCache(db, model_id="model-270m") as r270:
            X_270_re, st = r270.get_or_embed_examples(None, ["alpha", "beta"])
            assert st["l2_hits"] == 2
            np.testing.assert_allclose(X_270, X_270_re, atol=0.0)


def test_managed_auto_and_path_cache_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """CompiledSchema.compile(..., cache='auto'|Path) persists and hits across pools."""
    clear_managed_cache_pool()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "managed.sqlite"
        monkeypatch.setenv("GEMMA_DECISION_CACHE_DB", str(db))
        emb = _CountingFakeEmbedder("m-auto")
        q = {
            "bin": BinaryExamplesQuestion(["pos one", "pos two"], ["neg one", "neg two"], reg_grid=(0.01,)),
            "ctr": ContrastQuestion("urgent", "routine"),
        }
        s1, st1 = CompiledSchema.compile_with_stats(q, embedder=emb, cache="auto")
        assert db.exists() and st1["example_misses"] == 4 and st1["option_misses"] == 2
        clear_managed_cache_pool()
        s2, st2 = CompiledSchema.compile_with_stats(q, embedder=None, cache=db)
        assert st2["example_hits"] == 4 and st2["option_hits"] == 2
        np.testing.assert_allclose(s1.W_cls, s2.W_cls, atol=0.0)
        res, eval_st = s2.evaluate(["pos one", "neg two"], cache="auto")
        assert eval_st["cls"]["hits"] == 2 and res.num_samples == 2
        clear_managed_cache_pool()


def test_export_input_cache_prune_and_zero_mediapipe_import() -> None:
    """export_input_cache, prune_lru, and zero-MediaPipe import all hold."""
    assert "mediapipe" not in sys.modules
    emb = _CountingFakeEmbedder("m-ops")
    with SqliteAssetCache(":memory:", model_id=emb.model_id) as cache:
        cache.get_or_embed_examples(emb, ["a", "b", "c", "d"])
        ic = cache.export_input_cache()
        assert len(ic) == 4 and cache.prune_lru(2) == 2
        assert cache.stats()["embeddings"] == 2


@settings(max_examples=20, deadline=None)
@given(n=st.integers(min_value=1, max_value=24), batch_size=st.integers(min_value=1, max_value=9))
def test_pbt_dataset_batch_iter_minibatches_zero_copy(n: int, batch_size: int) -> None:
    """DatasetBatch.iter_minibatches returns zero-copy views covering all elements."""
    rng = np.random.default_rng(n * 31 + batch_size)
    x_cls = rng.standard_normal((n, 16)).astype(np.float32)
    x_qa = rng.standard_normal((n, 16)).astype(np.float32)
    batch = DatasetBatch(tuple(f"id_{i}" for i in range(n)), x_cls, x_qa, np.arange(n))
    mbs = batch.iter_minibatches(batch_size)
    assert sum(len(mb) for mb in mbs) == n and all(1 <= len(mb) <= batch_size for mb in mbs)
    assert tuple(aid for mb in mbs for aid in mb.ids) == batch.ids
    assert all(np.shares_memory(mb.X_cls, batch.X_cls) for mb in mbs)
    assert all(np.shares_memory(mb.X_qa, batch.X_qa) for mb in mbs)
    assert all(np.shares_memory(mb.labels, batch.labels) for mb in mbs)
    np.testing.assert_allclose(np.concatenate([mb.X_cls for mb in mbs], axis=0), batch.X_cls, atol=0.0)
    with pytest.raises(ValueError):
        batch.iter_minibatches(0)


def test_get_rows_from_db_only_bypasses_l1() -> None:
    """SqliteAssetCache.get_rows_from_db_only fetches directly from SQLite without populating L1."""
    with tempfile.TemporaryDirectory() as tmp:
        db, emb = Path(tmp) / "rows.sqlite", _CountingFakeEmbedder("m-rows")
        items = ["row_a", "row_b", "row_c"]
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as c1:
            x_f32, _ = c1.get_or_embed_examples(emb, items, dim=768, use_int8=False)
            x_i8, _ = c1.get_or_embed_examples(emb, items, dim=256, use_int8=True)
            keys = [c1.resolve_example(it)[0].content_key("cls") for it in items]
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as c2:
            assert len(c2._vec_l1) == 0
            got_f32 = c2.get_rows_from_db_only([keys[2], keys[0]], dim=768, use_int8=False)
            got_i8 = c2.get_rows_from_db_only([keys[1], keys[2]], dim=256, use_int8=True)
            assert len(c2._vec_l1) == 0
            np.testing.assert_allclose(got_f32, x_f32[[2, 0]], atol=0.0)
            np.testing.assert_allclose(got_i8, x_i8[[1, 2]], atol=0.0)
            with pytest.raises(KeyError):
                c2.get_rows_from_db_only(["nonexistent-key"])


def test_gemma_embedder_model_id_formatting_without_mediapipe() -> None:
    """GemmaEmbedder.model_id appends :vt<N> only when vision_tokens_per_image is set."""
    emb_vt = object.__new__(GemmaEmbedder)
    emb_vt.model_path = Path("/models/embeddinggemma-440m.litertlm")
    emb_vt.vision_tokens_per_image = 70
    emb_none = object.__new__(GemmaEmbedder)
    emb_none.model_path = Path("/models/embeddinggemma-270m.litertlm")
    emb_none.vision_tokens_per_image = None
    assert emb_vt.model_id == "embeddinggemma-440m.litertlm:vt70"
    assert emb_none.model_id == "embeddinggemma-270m.litertlm"
    assert "mediapipe" not in sys.modules


def test_slab_invalidation_when_asset_content_changes() -> None:
    """Re-registering an existing asset ID with new content invalidates slab_name."""
    emb = _CountingFakeEmbedder("m-slab-inv")
    with SqliteAssetCache(":memory:", model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as cache:
        cache.register(id="hero", description="v1")
        b1 = cache.materialize_batch(emb, ["hero"], slab_name="s0")
        cache.register(id="hero", description="v2")
        b2 = cache.materialize_batch(emb, ["hero"], slab_name="s0")
        assert b1.X_cls is not None and b2.X_cls is not None
        assert not np.allclose(b1.X_cls, b2.X_cls)
        np.testing.assert_allclose(b2.X_cls[0], emb.embed_item(MultimodalInput(text="v2"), mode="cls"), atol=0.0)


def test_id_only_centroid_registration_and_mrl_dim_zeroshot() -> None:
    """ID-only centroid vectors do not collide, and ContrastQuestion supports dim < 768."""
    rng = np.random.default_rng(42)
    v0 = normalize_l2(rng.standard_normal(768).astype(np.float32))
    v1 = normalize_l2(rng.standard_normal(768).astype(np.float32))
    emb = _CountingFakeEmbedder("m-mrl-zs")
    with SqliteAssetCache(":memory:", model_id=emb.model_id) as cache:
        cache.register(id="proto_0", embedding=v0)
        cache.register(id="proto_1", embedding=v1)
        got, _ = cache.get_or_embed_examples(None, ["proto_0", "proto_1"], dim=256)
        assert not np.allclose(got[0], got[1])
        s = CompiledSchema.compile(
            {"q": ContrastQuestion(positive=v0, negative="not chart")},
            embedder=emb, cache=cache, dim=256,
        )
        assert s.dim == 256 and s.W_cls.shape == (1, 256)


_COMPACT_CFGS = [
    (768, "float32"), (768, "float16"), (512, "int8"),
    (256, "float16"), (256, "int8"), (128, "int8"),
]


@settings(max_examples=12, deadline=None)
@given(cfg=st.sampled_from(_COMPACT_CFGS))
def test_pbt_embedding_dim_dtype_storage_reload_and_bounds(cfg: tuple[int, str]) -> None:
    """Compact (dim, dtype) configs persist exact blob sizes, reload, and reject dim > stored_dim."""
    edim, edtype = cfg
    with tempfile.TemporaryDirectory() as tmp:
        db, emb = Path(tmp) / "compact.sqlite", _CountingFakeEmbedder("m-compact")
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=edim, embedding_dtype=edtype) as c1:  # type: ignore[arg-type]
            x1, _ = c1.get_or_embed_examples(emb, ["alpha", "beta"])
            row = c1._conn.execute("SELECT length(vec_768), length(vec_blob) FROM embeddings LIMIT 1").fetchone()
            exp_bytes = edim * (4 if edtype == "float32" else (2 if edtype == "float16" else 1))
            assert (row == (3072, None)) if (edim, edtype) == (768, "float32") else (row == (0, exp_bytes))
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=edim, embedding_dtype=edtype) as c2:  # type: ignore[arg-type]
            x2, st2 = c2.get_or_embed_examples(None, ["alpha", "beta"])
            assert st2["l2_hits"] == 2 and x2.shape == (2, edim)
            np.testing.assert_allclose(x1, x2, atol=0.0)
            if edim < 768:
                with pytest.raises(ValueError):
                    c2.get_or_embed_examples(None, ["alpha"], dim=edim + 64)


def test_compact_cache_slabs_and_schema_autodefaults() -> None:
    """Slabs round-trip float16/512d-int8, and CompiledSchema auto-defaults to cache.embedding_dim."""
    with tempfile.TemporaryDirectory() as tmp:
        db, emb = Path(tmp) / "auto.sqlite", _CountingFakeEmbedder("m-auto-dim")
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=512, embedding_dtype="int8") as c512:
            b_i8 = c512.materialize_batch(emb, ["p1", "p2", "n1", "n2"], slab_name="s512")
            b_f16 = c512.materialize_batch(None, ["p1", "p2", "n1", "n2"], dtype="float16", slab_name="sf16")
            assert b_i8.X_cls is not None and b_i8.X_cls.shape == (4, 512)
            assert b_f16.X_cls is not None and b_f16.X_cls.shape == (4, 512)
            schema = CompiledSchema.compile(
                {"bin": BinaryExamplesQuestion(["p1", "p2"], ["n1", "n2"], reg_grid=(0.01,)),
                 "ctr": ContrastQuestion("yes", "no")},
                embedder=emb, cache=c512,
            )
            assert schema.dim == 512 and schema.W_cls.shape == (2, 512)
            res, _ = schema.evaluate(["p1", "n2"], cache=c512)
            assert res.num_samples == 2


def test_default_256d_int8_cache_and_schema_autocompile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default SqliteAssetCache() is 256d int8 (<=260B), exports compact InputCache, and compiles 768d ndarrays."""
    clear_managed_cache_pool()
    with tempfile.TemporaryDirectory() as tmp:
        db, emb = Path(tmp) / "def256.sqlite", _CountingFakeEmbedder("m-def256")
        monkeypatch.setenv("GEMMA_DECISION_CACHE_DB", str(db))
        v768 = normalize_l2(np.random.default_rng(7).standard_normal(768).astype(np.float32))
        with SqliteAssetCache(db, model_id=emb.model_id) as c:
            assert c.embedding_dim == 256 and c.embedding_dtype == "int8"
            c.get_or_embed_examples(emb, ["a1", "a2"])
            assert c._conn.execute("SELECT length(vec_768), length(vec_blob) FROM embeddings LIMIT 1").fetchone() == (0, 256)
            ic = c.export_input_cache()
            assert not ic.has_768 and ic.get_matrix_by_indices([0, 1], dim=256, use_int8=True).shape == (2, 256)
        q = {"bin": BinaryExamplesQuestion(["a1"], ["a2"], reg_grid=(0.01,)),
             "ch": ChoiceExamplesQuestion({"x": ["a1"], "y": [v768]}, reg=0.01),
             "ctr": ContrastQuestion(positive=v768, negative="routine")}
        s = CompiledSchema.compile(q, embedder=emb, cache="auto")
        assert s.dim == 256 and s.W_cls.shape == (4, 256)
        clear_managed_cache_pool()


def test_managed_cache_forwards_dim_and_evaluate_preserves_schema_dim() -> None:
    """Managed cache honors compile dim=512, and schema_768.evaluate preserves 768d."""
    clear_managed_cache_pool()
    with tempfile.TemporaryDirectory() as tmp:
        db, emb = Path(tmp) / "managed_dim.sqlite", _CountingFakeEmbedder("m-managed-dim")
        q = {"bin": BinaryExamplesQuestion(["p1", "p2"], ["n1", "n2"], reg_grid=(0.01,)),
             "ctr": ContrastQuestion("yes", "no")}
        s512 = CompiledSchema.compile(q, embedder=emb, cache=db, dim=512)
        assert s512.dim == 512 and s512.W_cls.shape == (2, 512)
        s768 = CompiledSchema.compile(q, embedder=emb, cache=db, dim=768, dtype="float32")
        assert s768.dim == 768 and s768.W_cls.shape == (2, 768)
        res, _ = s768.evaluate(["p1", "n2"], cache=db, embedder=emb)
        assert res.num_samples == 2 and s768._sliced_cache == {}
        clear_managed_cache_pool()


def test_mixed_spec_db_upgrades_and_never_downgrades() -> None:
    """256d-int8 DB upgrades to 768d-fp32 cleanly; 256d-int8 never downgrades 768d-fp32."""
    with tempfile.TemporaryDirectory() as tmp:
        db, emb = Path(tmp) / "mixed.sqlite", _CountingFakeEmbedder("m-mixed")
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=256, embedding_dtype="int8") as c256:
            c256.get_or_embed_examples(emb, ["k1"])
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as c768:
            x768, st = c768.get_or_embed_examples(emb, ["k1"])
            assert x768.shape == (1, 768) and st["misses"] == 1
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=256, embedding_dtype="int8") as c256_b:
            c256_b.get_or_embed_examples(emb, ["k1"])
        with SqliteAssetCache(db, model_id=emb.model_id, embedding_dim=768, embedding_dtype="float32") as c768_b:
            got, st_b = c768_b.get_or_embed_examples(None, ["k1"])
            assert st_b["l2_hits"] == 1
            np.testing.assert_allclose(got, x768, atol=0.0)


def test_uncached_compile_honors_dim_and_dtype() -> None:
    """cache=None with dim=256 adapts both BinaryExamplesQuestion and ContrastQuestion."""
    emb = _CountingFakeEmbedder("m-uncached-dim")
    v768 = normalize_l2(np.random.default_rng(11).standard_normal(768).astype(np.float32))
    q = {"bin": BinaryExamplesQuestion(["p1", v768], ["n1", "n2"], reg_grid=(0.01,)),
         "ctr": ContrastQuestion("yes", "no")}
    s = CompiledSchema.compile(q, embedder=emb, cache=None, dim=256, dtype="int8")
    assert s.dim == 256 and s.W_cls.shape == (2, 256)


class _FailingMidBatchEmbedder(_CountingFakeEmbedder):
    def embed_item(self, item: MultimodalInput, mode: str = "cls") -> np.ndarray:
        if item.text == "boom":
            raise RuntimeError("mid-batch failure")
        return super().embed_item(item, mode=mode)


def _run_prune_race(c: SqliteAssetCache) -> list[Exception]:
    errs: list[Exception] = []
    def _reader() -> None:
        try:
            for _ in range(30):
                c.get_or_embed_examples(None, [f"item_{i}" for i in range(4)])
        except Exception as exc:
            errs.append(exc)
    t1 = threading.Thread(target=_reader)
    t2 = threading.Thread(target=lambda: [c.prune_lru(4) for _ in range(30)])
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    return errs


def test_concurrency_prune_race_and_atomic_commit_misses() -> None:
    """Concurrent get_or_embed vs prune_lru never raises KeyError; mid-batch fail leaves 0 ghosts."""
    emb = _FailingMidBatchEmbedder("m-race")
    with SqliteAssetCache(":memory:", model_id=emb.model_id, embedding_dim=256, embedding_dtype="int8") as c:
        c.get_or_embed_examples(emb, [f"item_{i}" for i in range(8)])
        assert not _run_prune_race(c)
        with pytest.raises(RuntimeError, match="mid-batch failure"):
            c.get_or_embed_examples(emb, ["ok_new", "boom"])
        assert c.stats()["l1_entries"] == 0 and c.stats()["embeddings"] == 4


def test_reregister_cleans_sig_to_id_and_matches_reopened_sqlite() -> None:
    """Re-registering id='hero' v1->v2 cleans _sig_to_id and matches reopened DB."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "rereg.sqlite"
        img = Path(tmp) / "a.png"
        img.write_bytes(b"fake-png-bytes")
        with SqliteAssetCache(db, model_id="m-rereg") as c1:
            c1.register(id="hero", description="v1", path=img)
            c1.register(id="hero", description="v2")
            assert ("v1", c1._by_id["hero"].bytes_sha256) not in c1._sig_to_id
            a_res, _ = c1.resolve_example("v1")
            assert a_res.id != "hero" and c1.get("hero").description == "v2"
            live_hero = c1.get("hero")
        with SqliteAssetCache(db, model_id="m-rereg") as c2:
            assert c2.get("hero") == live_hero


def _stress_writer_loop(
    c: SqliteAssetCache, emb: _CountingFakeEmbedder, errs: list[Exception],
) -> None:
    try:
        for i in range(60):
            items = [f"k_{i}_{j}" for j in range(20)] + [f"k_{i}_0", f"k_{i}_1"]
            mat, st = c.get_or_embed_examples(emb, items)
            assert mat.shape == (len(items), 256)
            assert st["hits"] + st["misses"] == len(items)
            opt, _ = c.get_or_embed_option(emb, f"opt_{i % 7}", title="t")
            assert opt.shape == (256,)
    except Exception as exc:
        errs.append(exc)


def test_concurrency_prune_vs_embed_and_option_500_iters() -> None:
    """Thread 1 embeds examples+options while Thread 2 loops prune_lru(5)/(0) >=500x."""
    emb = _CountingFakeEmbedder("m-stress-31")
    errs: list[Exception] = []
    with SqliteAssetCache(":memory:", model_id=emb.model_id, embedding_dim=256, embedding_dtype="int8") as c:
        t1 = threading.Thread(target=_stress_writer_loop, args=(c, emb, errs))
        t2 = threading.Thread(target=lambda: [c.prune_lru(5 if i % 2 else 0) for i in range(520)])
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errs
