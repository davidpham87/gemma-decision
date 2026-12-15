"""Hypothesis PBT, contract, and multi-model tests for SqliteAssetCache."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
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
        with SqliteAssetCache(db, model_id=emb.model_id) as c1:
            c1.register(id="img_a", path=p1)
            X1, st1 = c1.get_or_embed_examples(emb, [txt1, "img_a", mm])
            assert st1["unique_misses"] == 3
        with SqliteAssetCache(db) as c2:
            X2, st2 = c2.get_or_embed_examples(None, [txt1, b1, p1, p2, mm])
            assert st2["l2_hits"] == 5 and st2["misses"] == 0
            np.testing.assert_allclose(X1[[0, 1, 1, 1, 2]], X2, atol=0.0)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10000))
def test_pbt_direct_ndarray_embedding_passthrough(seed: int) -> None:
    """Direct np.ndarray & ExampleRef.from_embedding bypass embedder bit-for-bit."""
    rng = np.random.default_rng(seed)
    vecs = [normalize_l2(rng.standard_normal(768).astype(np.float32)) for _ in range(6)]
    with SqliteAssetCache(":memory:", model_id="m-direct") as cache:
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
        with SqliteAssetCache(db, model_id=emb.model_id) as c1:
            b1 = c1.materialize_batch(emb, items, labels=labels, dim=dim, use_int8=use_int8, shuffle_seed=seed, slab_name="s0")
        with SqliteAssetCache(db, model_id=emb.model_id) as c2:
            b2 = c2.materialize_batch(None, items, labels=labels, dim=dim, use_int8=use_int8, shuffle_seed=seed, slab_name="s0")
        assert b1.ids == b2.ids and b1.X_cls is not None and b2.X_cls is not None
        np.testing.assert_allclose(b1.X_cls, b2.X_cls, atol=0.0)
        np.testing.assert_array_equal(b1.labels, b2.labels)
        assert [f"doc_{int(x)}" for x in b1.labels] == list(b1.ids)
        assert np.shares_memory(b2.slice(2, 7).X_cls, b2.X_cls)
        with pytest.raises(KeyError), SqliteAssetCache(db, model_id=emb.model_id) as c3:
            c3.materialize_batch(None, items[:-1], dim=dim, use_int8=use_int8, shuffle_seed=seed, slab_name="s0")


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
