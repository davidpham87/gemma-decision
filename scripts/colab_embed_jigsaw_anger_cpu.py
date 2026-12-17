"""Colab CPU helper for Jigsaw & GoEmotions val texts and EG2 prompt embeds.

Runs on free Colab CPU (`apo-cpu-2`) via `colab exec --timeout 0 -f`.
Modes controlled by `COLAB_MODE`:
  - `init_jigsaw`: Export ONLY the 15,958 `val` texts+labels from Jigsaw.
  - `init_goemotions`: Export ONLY the 5,426 `validation` texts+anger labels.
  - `warm`: Warm-cache `google/embeddinggemma-2` in fp32 on CPU.
  - `embed`: Embed `/content/round_prompts.json` -> `/content/round_embs.npz`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "google/embeddinggemma-2"
JIGSAW_ID = "thesofakillers/jigsaw-toxic-comment-classification-challenge"
GOEMO_ID = "google-research-datasets/go_emotions"
JIGSAW_COLS = (
    "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate",
)
ANGER_IDX = 2
MRL_DIM = 256
SOFT_TOKENS = 70
JIGSAW_IDX_IN = Path("/content/jigsaw_val_idx.json")
JIGSAW_VAL_OUT = Path("/content/jigsaw_val_texts.json")
GOEMO_VAL_OUT = Path("/content/goemotions_val_texts.json")
PROMPTS_IN = Path("/content/round_prompts.json")
EMBS_OUT = Path("/content/round_embs.npz")


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize 2D float32 array row-wise."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return (vecs / np.maximum(norms, 1e-12)).astype(np.float32)


def quantize_256d_int8(
    vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 256d MRL, L2-normalize, and quantize to int8 + float32 scale."""
    normed = l2_normalize(vecs[:, :MRL_DIM].astype(np.float32))
    scale = np.maximum(np.max(np.abs(normed), axis=-1) / 127.0, 1e-12)
    q = np.clip(np.round(normed / scale[:, None]), -127, 127)
    return q.astype(np.int8), scale.astype(np.float32), normed


def mean_pool(hidden: Any, mask: Any) -> np.ndarray:
    """Mean-pool transformer hidden states with attention mask."""
    m = mask.unsqueeze(-1).type_as(hidden)
    pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
    return pooled.float().cpu().numpy()


def load_eg2_cpu() -> tuple[Any, Any]:
    """Load or reuse cached google/embeddinggemma-2 in fp32 on CPU."""
    cached = globals().get("_EG2_CACHE")
    if cached is not None:
        return cached
    import torch
    from transformers import AutoModel, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    if hasattr(proc.image_processor, "max_soft_tokens"):
        proc.image_processor.max_soft_tokens = SOFT_TOKENS
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32)
    model = model.to("cpu")
    model.eval()
    globals()["_EG2_CACHE"] = (proc, model)
    return proc, model


def _encode_txt_batch(proc: Any, model: Any, batch: list[str]) -> np.ndarray:
    """Encode one batch of text strings into float32 pooled embeddings."""
    inp = proc(
        text=batch,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    out = model(**inp)
    return mean_pool(out.last_hidden_state, inp["attention_mask"])


def encode_texts_cpu(
    proc: Any, model: Any, texts: list[str], batch_size: int = 32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode list of texts into 256d int8, scales, and float32 normed."""
    import torch

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            chunks.append(_encode_txt_batch(proc, model, batch))
    return quantize_256d_int8(np.vstack(chunks))


def export_jigsaw_val() -> None:
    """Load ONLY Jigsaw val_idx rows and verify 100% label match."""
    from datasets import load_dataset

    spec = json.loads(JIGSAW_IDX_IN.read_text())
    val_idx = spec["val_idx"]
    exp_labels = spec["val_labels"]
    sp = load_dataset(JIGSAW_ID, split="train").select(val_idx)
    texts = [str(t) for t in sp["comment_text"]]
    cols = [np.asarray(sp[c], dtype=np.int64) for c in JIGSAW_COLS]
    labels = np.column_stack(cols).max(axis=1).tolist()
    if labels != exp_labels:
        raise AssertionError("Jigsaw val labels mismatch!")
    payload = {"texts": texts, "labels": labels, "n_rows": len(texts)}
    JIGSAW_VAL_OUT.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"[init_jigsaw] Saved {len(texts)} val rows", flush=True)


def export_goemotions_val() -> None:
    """Load ONLY GoEmotions official validation split + anger labels."""
    from datasets import load_dataset

    sp = load_dataset(GOEMO_ID, "simplified", split="validation")
    texts = [str(t) for t in sp["text"]]
    labels = [1 if ANGER_IDX in ys else 0 for ys in sp["labels"]]
    payload = {"texts": texts, "labels": labels, "n_rows": len(texts)}
    GOEMO_VAL_OUT.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"[init_goemotions] Saved {len(texts)} val rows", flush=True)


def run_warm() -> None:
    """Warm-load EmbeddingGemma-2 fp32 on CPU and run 1-text sanity check."""
    proc, model = load_eg2_cpu()
    _, _, vec = encode_texts_cpu(proc, model, ["angry hostile outburst"])
    norm = float(np.linalg.norm(vec[0]))
    has_nan = bool(np.isnan(vec).any())
    print(
        f"[warm] Model warm: shape={vec.shape} norm={norm:.4f} nan={has_nan}",
        flush=True,
    )


def run_embed() -> None:
    """Embed prompt strings from PROMPTS_IN and save EMBS_OUT."""
    raw = json.loads(PROMPTS_IN.read_text())
    prompts = raw["prompts"] if isinstance(raw, dict) else raw
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"Expected non-empty prompt list in {PROMPTS_IN}")
    proc, model = load_eg2_cpu()
    i8, sc, f32 = encode_texts_cpu(proc, model, [str(p) for p in prompts])
    np.savez_compressed(
        EMBS_OUT,
        keys=np.asarray(prompts),
        embs_i8=i8,
        scales=sc,
        embs_f32=f32,
    )
    print(f"[embed] Saved {len(prompts)} prompts to {EMBS_OUT}", flush=True)


def main() -> None:
    """Dispatch Colab CPU job based on COLAB_MODE env var."""
    mode = os.environ.get("COLAB_MODE", "warm").strip().lower()
    handlers = {
        "init_jigsaw": export_jigsaw_val,
        "init_goemotions": export_goemotions_val,
        "warm": run_warm,
        "embed": run_embed,
    }
    if mode not in handlers:
        raise ValueError(f"Unknown COLAB_MODE={mode!r}")
    handlers[mode]()


if __name__ == "__main__":
    main()
