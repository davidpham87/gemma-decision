"""Property-based (Hypothesis), unit, and contract tests for AssetCache + APO schema compile."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
from typing import Sequence

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from gemma_decision import (
    AssetCache,
    BinaryExamplesQuestion,
    ChoiceExamplesQuestion,
    CompiledSchema,
    ContrastQuestion,
    ExampleRef,
    InputCache,
    MediaAsset,
    MultimodalInput,
    hash_bytes,
    normalize_l2,
)


class _DeterministicFakeEmbedder:
    """Fast deterministic 768d embedder counting every forward pass."""

    def __init__(self, model_id: str = "fake-440m") -> None:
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
            raw = f"{mode}|t:{item}".encode("utf-8")
        else:
            raw = f"{mode}|t:{item.text or ''}|b:".encode("utf-8") + (item.image_bytes or b"")
        return self._vec(raw)

    def embed_batch(self, items: Sequence[str | MultimodalInput], mode: str = "cls") -> np.ndarray:
        return np.stack([self.embed_item(it, mode=mode) for it in items], axis=0)

    def embed_option(self, text: str, title: str = "none") -> np.ndarray:
        self.option_calls += 1
        return self._vec(f"opt|{title}|{text}".encode("utf-8"))


_img_bytes_st = st.binary(min_size=16, max_size=512)
_desc_st = st.one_of(st.none(), st.text(min_size=1, max_size=40))


@settings(max_examples=30, deadline=None)
@given(b1=_img_bytes_st, b2=_img_bytes_st, desc=_desc_st)
def test_pbt_id_bytes_path_dedup_invariant(
    b1: bytes, b2: bytes, desc: str | None
) -> None:
    """ID, raw bytes, original path, and copied path share 1 cached vector."""
    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / "a.png", Path(tmp) / "copy_a.png"
        p1.write_bytes(b1)
        p2.write_bytes(b1)
        emb, cache = _DeterministicFakeEmbedder(), AssetCache(model_id="fake-440m")
        asset = cache.register(id="img_a", description=desc, path=p1)
        X_id, st1 = cache.get_or_embed_examples(emb, [ExampleRef.by_id("img_a")])
        X_b, st2 = cache.get_or_embed_examples(emb, [b1])
        X_p1, st3 = cache.get_or_embed_examples(emb, [p1])
        X_p2, st4 = cache.get_or_embed_examples(emb, [p2])
        assert asset.bytes_sha256 == hash_bytes(b1) and emb.item_calls == 1
        assert st1["unique_misses"] == 1 and st2["hits"] == st3["hits"] == st4["hits"] == 1
        for X_other in (X_b, X_p1, X_p2):
            np.testing.assert_allclose(X_id, X_other, atol=0.0)


@settings(max_examples=25, deadline=None)
@given(b1=_img_bytes_st, b2=_img_bytes_st)
def test_pbt_path_modification_invalidates_stat_cache(
    b1: bytes, b2: bytes
) -> None:
    """Overwriting a file with different bytes forces re-hash and fresh embed."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "mutable.png"
        p.write_bytes(b1)
        emb = _DeterministicFakeEmbedder()
        cache = AssetCache()
        X1, _ = cache.get_or_embed_examples(emb, [p])
        p.write_bytes(b2 + b"\xff")
        X2, st2 = cache.get_or_embed_examples(emb, [p])
        assert st2["misses"] == 1 and emb.item_calls == 2
        assert not np.allclose(X1, X2)


def _register_payloads(
    cache: AssetCache, root: Path, payloads: list[bytes]
) -> list[str]:
    ids = []
    for i, data in enumerate(payloads):
        p = root / f"im_{i}.png"
        p.write_bytes(data)
        ids.append(cache.register(id=f"id_{i}", description=f"cap_{i}", path=p).id)
    return ids


@settings(max_examples=25, deadline=None)
@given(payloads=st.lists(_img_bytes_st, min_size=2, max_size=6, unique=True))
def test_pbt_disk_roundtrip_and_zero_embedder_reload(
    payloads: list[bytes],
) -> None:
    """Saved AssetCache reloads metadata + vectors and serves embedder=None."""
    with tempfile.TemporaryDirectory() as tmp:
        root, emb, cache = Path(tmp), _DeterministicFakeEmbedder(), AssetCache()
        ids = _register_payloads(cache, root, payloads)
        X_orig, _ = cache.get_or_embed_examples(emb, ids)
        cache.save(root / "assets_store", include_bytes=False)
        reloaded = AssetCache.load(root / "assets_store")
        X_rel, st = reloaded.get_or_embed_examples(None, ids)
        assert len(reloaded) == len(payloads) and st["hits"] == len(payloads)
        np.testing.assert_allclose(X_orig, X_rel, atol=0.0)


def _make_sample_images(root: Path) -> tuple[list[Path], list[bytes]]:
    paths, blobs = [], []
    for i in range(6):
        data = f"fake-png-image-payload-{i:03d}".encode("utf-8") * 4
        p = root / f"sample_{i}.png"
        p.write_bytes(data)
        paths.append(p)
        blobs.append(data)
    return paths, blobs


def test_schema_compile_exact_parity_across_id_bytes_path_and_uncached() -> None:
    """CompiledSchema weights match bit-for-bit across uncached, ID, bytes, path."""
    with tempfile.TemporaryDirectory() as tmp:
        paths, blobs = _make_sample_images(Path(tmp))
        e_raw, e_c, cache = _DeterministicFakeEmbedder(), _DeterministicFakeEmbedder(), AssetCache()
        ids = [cache.register(id=f"img_{i}", path=p).id for i, p in enumerate(paths)]
        s_raw = CompiledSchema.compile({"q": BinaryExamplesQuestion(paths[:3], paths[3:])}, embedder=e_raw)
        s_id, st_i = CompiledSchema.compile_with_stats(
            {"q": BinaryExamplesQuestion(ids[:3], ids[3:])}, embedder=e_c, cache=cache
        )
        s_b, st_b = CompiledSchema.compile_with_stats(
            {"q": BinaryExamplesQuestion(blobs[:3], blobs[3:])}, embedder=None, cache=cache
        )
        s_p, st_p = CompiledSchema.compile_with_stats(
            {"q": BinaryExamplesQuestion(paths[:3], paths[3:])}, embedder=None, cache=cache
        )
        assert st_i["unique_example_misses"] == 6 and e_c.item_calls == 6
        assert st_b["example_hits"] == 6 and st_p["example_hits"] == 6
        for sc in (s_id, s_b, s_p):
            np.testing.assert_allclose(s_raw.W_cls, sc.W_cls, atol=1e-6)


def test_choice_examples_and_contrast_image_caching_in_apo() -> None:
    """APO re-compilation reuses cached options, image prototypes, and examples."""
    with tempfile.TemporaryDirectory() as tmp:
        paths, blobs = _make_sample_images(Path(tmp))
        emb = _DeterministicFakeEmbedder()
        cache = AssetCache()
        ids = [cache.register(id=f"ex_{i}", path=p).id for i, p in enumerate(paths)]
        schema_v1 = {
            "route": ChoiceExamplesQuestion({"a": ids[:2], "b": blobs[2:4], "c": paths[4:6]}),
            "img_gate": ContrastQuestion(positive=ids[0], negative=paths[5]),
            "txt_gate": ContrastQuestion(positive="urgent billing", negative="routine note"),
        }
        s1, st1 = CompiledSchema.compile_with_stats(schema_v1, embedder=emb, cache=cache)
        assert st1["unique_example_misses"] == 6 and st1["option_misses"] == 2
        schema_v2 = {**schema_v1, "txt_gate": ContrastQuestion("urgent billing", "calm note")}
        s2, st2 = CompiledSchema.compile_with_stats(schema_v2, embedder=emb, cache=cache)
        assert st2["example_hits"] == 8 and st2["example_misses"] == 0
        assert st2["option_hits"] == 1 and st2["option_misses"] == 1
        res, eval_st = s2.evaluate([ids[0], blobs[3], paths[5]], cache=cache)
        assert eval_st["cls"]["hits"] == 3 and res.num_samples == 3


def test_legacy_input_cache_consumer_contract_preserved() -> None:
    """Legacy InputCache + CompiledSchema.compile without cache works unchanged."""
    emb = _DeterministicFakeEmbedder()
    ic = InputCache(store_256_int8=True, model_id=emb.model_id)
    schema = CompiledSchema.compile(
        {"is_pos": ContrastQuestion("great product", "terrible bug")},
        embedder=emb,
    )
    res1, st1 = schema.evaluate(["great product", "terrible bug"], ic, embedder=emb)
    res2, st2 = schema.evaluate(["great product", "terrible bug"], ic, embedder=None)
    assert st1["cls"]["misses"] == 2 and st2["cls"]["hits"] == 2
    np.testing.assert_allclose(res1.probs["is_pos"], res2.probs["is_pos"], atol=0.0)


def test_error_contracts_unknown_id_and_mismatched_bytes() -> None:
    """Strict error contracts for unknown IDs, missing embedder, and mismatch."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.png"
        p.write_bytes(b"0123456789abcdef")
        cache = AssetCache()
        with pytest.raises(KeyError):
            cache.get("nonexistent_id")
        with pytest.raises(KeyError):
            cache.get_or_embed_examples(None, [ExampleRef.by_id("nonexistent_id")])
        with pytest.raises(ValueError):
            cache.register(id="bad", image_bytes=b"different", path=p)
        cache.register(id="only_meta", description="hello")
        with pytest.raises(KeyError):
            cache.get_or_embed_examples(None, ["only_meta"])
        assert isinstance(cache.get("only_meta"), MediaAsset)
