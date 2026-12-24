"""Embed all unique APO 3-dataset prompts with google/embeddinggemma-2.

Produces `data/embed_vt140/apo_3ds_prompts_256d_int8.npz` using 256d MRL
L2-normalized int8 quantization matching `colab_embed_prompts_cpu.py`.

Execution modes:
  - Local CLI (default): extracts unique prompts from `_apo_3ds_prompts.py`,
    runs embedding on Colab CPU, downloads `.npz`, stops runtime, verifies.
  - Colab worker (`COLAB_MODE=warm|embed`): runs on Colab CPU runtime.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "google/embeddinggemma-2"
MRL_DIM = 256
SOFT_TOKENS = 140
REMOTE_PROMPTS = Path("/content/apo_3ds_prompts.json")
REMOTE_NPZ = Path("/content/apo_3ds_prompts_256d_int8.npz")
_SELF_FILE = globals().get("__file__")
REPO_ROOT = (
    Path(_SELF_FILE).resolve().parents[1] if _SELF_FILE else Path.cwd()
)
DEFAULT_OUT = (
    REPO_ROOT / "data" / "embed_vt140" / "apo_3ds_prompts_256d_int8.npz"
)
SANITY_NPZ = (
    REPO_ROOT
    / "data"
    / "embed_vt140"
    / "thruvislies_covid19"
    / "embeddings_vt140_256d_int8.npz"
)


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise."""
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


def dequantize_l2(arr_i8: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize [N, D] int8 vectors with per-row scales and L2-normalize."""
    x = arr_i8.astype(np.float32) * scales.astype(np.float32)[:, None]
    return l2_normalize(x)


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
    """Encode texts into 256d int8, scales, and float32 normed arrays."""
    import torch

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            chunks.append(_encode_txt_batch(proc, model, batch))
    return quantize_256d_int8(np.vstack(chunks))


def run_colab_warm() -> None:
    """Warm-load EmbeddingGemma-2 fp32 on CPU and print sanity norm."""
    proc, model = load_eg2_cpu()
    _, _, vec = encode_texts_cpu(proc, model, ["truncated y-axis chart"])
    norm = float(np.linalg.norm(vec[0]))
    has_nan = bool(np.isnan(vec).any())
    print(
        f"[warm] shape={vec.shape} norm={norm:.4f} nan={has_nan}", flush=True
    )


def run_colab_embed() -> None:
    """Embed prompt strings from REMOTE_PROMPTS into REMOTE_NPZ."""
    raw = json.loads(REMOTE_PROMPTS.read_text(encoding="utf-8"))
    prompts = raw["prompts"] if isinstance(raw, dict) else raw
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"Expected non-empty prompt list in {REMOTE_PROMPTS}")
    clean = [str(p) for p in prompts]
    proc, model = load_eg2_cpu()
    i8, sc, f32 = encode_texts_cpu(proc, model, clean)
    arr = np.asarray(clean)
    np.savez_compressed(
        REMOTE_NPZ,
        keys=arr,
        prompts=arr,
        embs_i8=i8,
        scales=sc,
        embs_f32=f32,
    )
    print(f"[embed] Saved {len(clean)} prompts -> {REMOTE_NPZ}", flush=True)


def _extract_from_obj(obj: Any, acc: set[str]) -> None:
    """Recursively collect prompt strings from pos/neg fields or lists."""
    if isinstance(obj, str) and obj.strip():
        acc.add(obj)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _extract_from_obj(item, acc)
    elif isinstance(obj, dict):
        for k in ("pos", "neg", "prompts"):
            if k in obj:
                _extract_from_obj(obj[k], acc)
        if not any(k in obj for k in ("pos", "neg", "prompts")):
            for v in obj.values():
                _extract_from_obj(v, acc)


def _load_prompts_module() -> Any:
    """Import scripts/_apo_3ds_prompts.py cleanly."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("_apo_3ds_prompts")


def collect_unique_prompts() -> list[str]:
    """Collect sorted unique prompt strings from _apo_3ds_prompts.py."""
    mod = _load_prompts_module()
    if hasattr(mod, "all_unique_prompts"):
        return sorted({str(p) for p in mod.all_unique_prompts() if str(p)})
    acc: set[str] = set()
    for name in ("PROMPT_BANKS", "PROMPT_POOLS", "DOMAIN_PROMPTS"):
        if hasattr(mod, name):
            _extract_from_obj(getattr(mod, name), acc)
    if not acc:
        raise RuntimeError("No prompt bank found in _apo_3ds_prompts.py")
    return sorted(acc)


def _sanity_cosines(
    vecs: np.ndarray, sanity_path: Path = SANITY_NPZ
) -> dict[str, dict[str, float]]:
    """Compute cosine similarity summary against cached dataset embeddings."""
    if not sanity_path.exists():
        return {}
    raw = np.load(sanity_path, allow_pickle=False)
    stats: dict[str, dict[str, float]] = {}
    for mod in ("img", "txt", "mm"):
        emb = dequantize_l2(raw[f"{mod}_i8"], raw[f"{mod}_scale"])
        cos = vecs @ emb.T
        stats[mod] = {
            "min": round(float(np.min(cos)), 4),
            "mean": round(float(np.mean(cos)), 4),
            "std": round(float(np.std(cos)), 4),
            "max": round(float(np.max(cos)), 4),
        }
    return stats


def _assert_npz_arrays(
    raw: Any, expected_prompts: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assert prompt keys, shapes, and dtypes match expected contract."""
    key_col = "prompts" if "prompts" in raw.files else "keys"
    got = [str(p) for p in raw[key_col]]
    assert got == expected_prompts, "Prompt key mismatch in npz"
    i8, sc, f32 = raw["embs_i8"], raw["scales"], raw["embs_f32"]
    n = len(expected_prompts)
    assert i8.shape == (n, MRL_DIM) and i8.dtype == np.int8
    assert sc.shape == (n,) and sc.dtype == np.float32
    assert f32.shape == (n, MRL_DIM) and f32.dtype == np.float32
    return i8, sc, f32


def verify_npz(
    npz_path: Path, expected_prompts: list[str]
) -> dict[str, Any]:
    """Verify npz schema, shapes, unit norms, and cosine alignment."""
    raw = np.load(npz_path, allow_pickle=False)
    i8, sc, f32 = _assert_npz_arrays(raw, expected_prompts)
    deq = dequantize_l2(i8, sc)
    norms = np.linalg.norm(deq, axis=1)
    assert not np.isnan(deq).any(), "NaN found in dequantized embeddings"
    assert float(norms.min()) > 0.999 and float(norms.max()) < 1.001
    max_q_err = float(np.max(np.abs(deq - f32)))
    n_rng = [round(float(norms.min()), 5), round(float(norms.max()), 5)]
    return {
        "npz_path": str(npz_path),
        "n_prompts": len(expected_prompts),
        "shape": list(i8.shape),
        "max_quant_err": round(max_q_err, 5),
        "norm_range": n_rng,
        "thruvislies_cos": _sanity_cosines(deq),
    }


def _run_cmd(cmd: list[str]) -> None:
    """Run a subprocess command and raise on non-zero exit."""
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd[0]}")


def _write_prompts_tmp(prompts: list[str]) -> Path:
    """Write prompts JSON to a temporary file and return its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tf:
        json.dump({"prompts": prompts}, tf, ensure_ascii=False)
        return Path(tf.name)


def _exec_colab_embed(session: str, hf_token: str) -> None:
    """Execute Colab CPU embedding worker on the given session."""
    script = str(Path(__file__).resolve())
    _run_cmd([
        "colab", "exec", "-s", session, "--timeout", "0",
        "--env", f"HF_TOKEN={hf_token}",
        "--env", "COLAB_MODE=embed", "-f", script,
    ])


def _upload_and_exec(
    session: str, prompts: list[str], out_path: Path
) -> None:
    """Upload prompts JSON, run Colab CPU embedding, download .npz."""
    hf_token = os.environ.get("HF_TOKEN_RAW", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN_RAW is not set in environment")
    tmp_path = _write_prompts_tmp(prompts)
    try:
        up = ["colab", "upload", "-s", session, str(tmp_path), str(REMOTE_PROMPTS)]
        _run_cmd(up)
        _exec_colab_embed(session, hf_token)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dl = ["colab", "download", "-s", session, str(REMOTE_NPZ), str(out_path)]
        _run_cmd(dl)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_local_pipeline(
    session: str, out_path: Path, keep_session: bool
) -> dict[str, Any]:
    """Run end-to-end prompt embedding on Colab CPU and verify output."""
    prompts = collect_unique_prompts()
    print(f"[local] Collected {len(prompts)} unique prompts", flush=True)
    try:
        _upload_and_exec(session, prompts, out_path)
    finally:
        if not keep_session:
            subprocess.run(["colab", "stop", "-s", session], check=False)
    report = verify_npz(out_path, prompts)
    print(json.dumps(report, indent=2), flush=True)
    return report


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for local execution."""
    p = argparse.ArgumentParser(description="Embed APO 3ds prompts via Colab")
    p.add_argument("--session", default="apo-3ds-cpu")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--keep-session", action="store_true")
    return p.parse_args()


def main() -> None:
    """Dispatch Colab worker mode or local orchestrator CLI."""
    colab_mode = os.environ.get("COLAB_MODE", "").strip().lower()
    if colab_mode == "warm":
        run_colab_warm()
        return
    if colab_mode == "embed":
        run_colab_embed()
        return
    args = _parse_args()
    if args.verify_only:
        prompts = collect_unique_prompts()
        print(json.dumps(verify_npz(args.out, prompts), indent=2))
        return
    run_local_pipeline(args.session, args.out, args.keep_session)


if __name__ == "__main__":
    main()
