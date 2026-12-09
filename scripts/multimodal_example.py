#!/usr/bin/env python3
"""Multimodal (Text + Image) MediaPipe Decision Maker example with EmbeddingGemma 2 Text+Vision 440M.

Demonstrates:
1. Direct native multimodal `MpDecisionContext(text=..., image_bytes=...)` via `MpDecisionMakerEvaluateContextSchema`
2. 2-stage split multimodal pipe:
     Stage 1: `UniversalEmbedder.embed_content([TextPart(...), ImagePart(image_bytes=...)])` (cacheable)
     Stage 2: `MpDecisionMakerEvaluateContextSchema(embedding=...)` (<1 ms!)
3. Cross-modal Fitted Heads: train `.head` on text examples with 440M, evaluate text+image & image-only inputs!
"""

from __future__ import annotations

import ctypes
import io
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    BooleanResult,
    ChoiceQuestion,
    ChoiceResult,
    DecisionMaker,
    DecisionMakerOptions,
    InputPrompt,
    ScoreQuestion,
    ScoreResult,
)
from mediapipe.tasks.python.decision import decision_maker as dm_mod
from mediapipe.tasks.python.retrieval import (
    ImagePart,
    TextPart,
    UniversalEmbedder,
    UniversalEmbedderOptions,
)

from split_decision_pipe import _MpDecisionContextC, _bind_eval_context_schema, _eval_native_with_embedding

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
IMG_DIR = BASE_DIR / "data" / "images"
HEADS_DIR = BASE_DIR / "heads_440m"


def _make_card_png(path: Path, bg: tuple[int, int, int], accent: tuple[int, int, int], header: str, lines: list[str]) -> bytes:
    img = Image.new("RGB", (512, 320), color=bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 512, 64], fill=accent)
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = ImageFont.load_default()

    draw.text((20, 18), header, fill=(255, 255, 255), font=font_lg)
    y = 88
    text_color = (230, 235, 240) if sum(bg) < 300 else (25, 30, 40)
    for line in lines:
        draw.text((24, y), line, fill=text_color, font=font_md)
        y += 38

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def evaluate_multimodal_direct(
    dm: DecisionMaker,
    text: str | None,
    image_bytes: bytes | None,
    questions: Mapping[str, Any],
) -> dict[str, Any]:
    """Call native MpDecisionMakerEvaluateContextSchema with raw text + PNG image_bytes."""
    text_b = text.encode("utf-8") if text else None
    img_arr = (ctypes.c_ubyte * len(image_bytes)).from_buffer_copy(image_bytes) if image_bytes else None
    ctx_c = _MpDecisionContextC(
        text=text_b,
        image_bytes=img_arr,
        image_bytes_length=len(image_bytes) if image_bytes else 0,
        audio_samples=None,
        audio_samples_length=0,
        embedding=None,
        embedding_length=0,
    )
    fn = _bind_eval_context_schema(dm)
    q_arr, names, keepalive = dm_mod._build_schema_questions_c(questions)
    n = len(names)
    res_arr = (dm_mod._MpSchemaQuestionResultC * n)()
    err_msg = ctypes.c_char_p()

    status = fn(dm._handle, ctypes.byref(ctx_c), q_arr, n, res_arr, ctypes.byref(err_msg))
    del keepalive
    if status != 0:
        msg = err_msg.value.decode("utf-8") if err_msg.value else f"status={status}"
        raise RuntimeError(f"MpDecisionMakerEvaluateContextSchema failed: {msg}")

    try:
        out: dict[str, Any] = {}
        for i, name in enumerate(names):
            qt = res_arr[i].question_type
            if qt == dm_mod._MP_QUESTION_TYPE_BOOLEAN:
                b = res_arr[i].boolean_result
                out[name] = BooleanResult(b.value, b.probability_true, b.confidence)
            elif qt == dm_mod._MP_QUESTION_TYPE_CHOICE:
                c = res_arr[i].choice_result
                probs = {c.keys[j].decode("utf-8"): c.probabilities[j] for j in range(c.count)}
                sel = c.selected_key.decode("utf-8") if c.selected_key else ""
                out[name] = ChoiceResult(sel, probs, c.confidence, dm_mod._compute_prediction_set(probs))
            elif qt == dm_mod._MP_QUESTION_TYPE_SCORE:
                s = res_arr[i].score_result
                probs = [s.probabilities[j] for j in range(s.count)]
                sel = s.selected_key.decode("utf-8") if s.selected_key else ""
                out[name] = ScoreResult(s.expected_score, probs, s.confidence, sel)
        return out
    finally:
        dm._lib.MpDecisionMakerCloseSchemaResult(res_arr, n)


def main() -> None:
    # 1. Create 3 synthetic support attachments (PNG)
    img_invoice = _make_card_png(
        IMG_DIR / "invoice_receipt.png",
        bg=(250, 250, 252),
        accent=(30, 80, 160),
        header="INVOICE #INV-8842 — DUPLICATE CHARGE",
        lines=[
            "Item 1: Pro Subscription .......... $199.00",
            "Item 2: Pro Subscription (DUP) .... $199.00",
            "Payment Method: VISA ending 4242",
            "TOTAL CHARGED: $398.00 (OVERBILLED)",
            "Status: REFUND REQUESTED",
        ],
    )
    img_error = _make_card_png(
        IMG_DIR / "error_502_screen.png",
        bg=(24, 26, 32),
        accent=(190, 40, 40),
        header="HTTP 502 BAD GATEWAY — SERVER CRASH",
        lines=[
            "Error Code: ERR_UPSTREAM_TIMEOUT_502",
            "Service: api.example.com/v2/auth/login",
            "Exception: NullPointerException in worker",
            "Status: Connection refused by backend",
            "Action: Contact technical engineering team",
        ],
    )
    img_shipping = _make_card_png(
        IMG_DIR / "shipping_label.png",
        bg=(252, 248, 240),
        accent=(180, 105, 20),
        header="COURIER TRACKING — DELIVERY EXCEPTION",
        lines=[
            "Tracking #: 1Z999AA10123456784",
            "Parcel Status: DAMAGED BOX — HOLD",
            "Warehouse: Memphis Hub (Delayed 5 days)",
            "Carrier Note: Package crushed in transit",
            "Recipient: Missing delivery at front door",
        ],
    )

    samples = [
        ("Invoice + short user text", "Please check this attached screenshot, something looks wrong.", img_invoice),
        ("Server crash + short user text", "Here is what shows up every time I open the app.", img_error),
        ("Damaged parcel + short user text", "Look at what the tracking page says now.", img_shipping),
    ]

    # 2. Zero-shot schema (Choice + Score) + Fitted Head schema on 440M
    zeroshot_schema = {
        "category": ChoiceQuestion(
            instructions="Classify the customer support issue shown in the text and attached image.",
            criteria={
                "billing": "Billing dispute, duplicate invoice charge, credit card refund, or payment issue",
                "technical": "Software crash, HTTP 502 server error, API timeout, or login bug",
                "shipping": "Delayed parcel, damaged box, courier tracking exception, or missing delivery",
            },
        ),
        "urgency": ScoreQuestion(
            instructions="Score customer urgency from 0 (low) to 2 (critical).",
            rubric=[
                "Low urgency general question with no service or money impact",
                "Moderate urgency shipping delay or minor inconvenience",
                "High urgency financial overcharge, billing error, or full outage crash",
            ],
        ),
    }

    dm_opts = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
        max_num_tokens=2048,
    )
    dm = DecisionMaker.create_from_options(dm_opts)
    t0 = time.perf_counter()
    dm.prewarm_schema(zeroshot_schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0
    print(f"440M Text+Vision prewarm_schema (zero-shot): {prewarm_ms:.1f} ms", flush=True)

    # Fit a Choice fitted head from TEXT examples on 440M, then evaluate MULTIMODAL inputs!
    fitted_train = ChoiceQuestion(
        input_prompt=InputPrompt.CLASSIFICATION,
        examples={
            "billing": [
                "Duplicate charge on my invoice, I was overbilled $199 and need a refund.",
                "Credit card charged twice for the same subscription invoice.",
                "Billing receipt shows wrong total charged on my VISA card.",
            ],
            "technical": [
                "HTTP 502 Bad Gateway server crash and upstream timeout on login API.",
                "Application crashes with NullPointerException and backend connection refused.",
                "Technical bug causing server error 502 whenever opening the app.",
            ],
            "shipping": [
                "Courier tracking delivery exception: damaged box held at warehouse.",
                "Parcel crushed in transit and delayed five days with missing delivery.",
                "Shipping label shows carrier hold and package never arrived at front door.",
            ],
        },
    )
    HEADS_DIR.mkdir(parents=True, exist_ok=True)
    head_bytes = dm.export_fitted_head(fitted_train)
    (HEADS_DIR / "dept_440m.head").write_bytes(head_bytes)
    fitted_schema = {"department_fitted": ChoiceQuestion(fitted_head=head_bytes)}
    dm.prewarm_schema(fitted_schema)
    print(f"Exported 440M fitted head: {len(head_bytes):,} bytes\n", flush=True)

    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_440M)), l2_normalize=True)
    )

    print("=" * 76, flush=True)
    print("MULTIMODAL (TEXT + IMAGE) BENCHMARK & PARITY CHECK — EmbeddingGemma 2 440M", flush=True)
    print("=" * 76, flush=True)

    for label, text, img_bytes in samples:
        # A) Direct native multimodal MpDecisionContext(text=..., image_bytes=...)
        t0 = time.perf_counter()
        direct_zs = evaluate_multimodal_direct(dm, text, img_bytes, zeroshot_schema)
        direct_zs_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        direct_fit = evaluate_multimodal_direct(dm, text, img_bytes, fitted_schema)
        direct_fit_ms = (time.perf_counter() - t0) * 1000.0

        # B) 2-stage split multimodal pipe via UniversalEmbedder.embed_content
        t0 = time.perf_counter()
        qa_vec = np.asarray(
            ue.embed_content([
                TextPart(f"task: question answering | query: {text}"),
                ImagePart(image_bytes=img_bytes),
            ]).embeddings[0].embedding,
            dtype=np.float32,
        )
        emb_qa_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        cls_vec = np.asarray(
            ue.embed_content([
                TextPart(f"task: classification | query: {text}"),
                ImagePart(image_bytes=img_bytes),
            ]).embeddings[0].embedding,
            dtype=np.float32,
        )
        emb_cls_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Score ALL schemas from cached multimodal vectors (<1 ms!)
        t0 = time.perf_counter()
        pipe_choice = _eval_native_with_embedding(dm, qa_vec, {"category": zeroshot_schema["category"]})
        pipe_score = _eval_native_with_embedding(dm, cls_vec, {"urgency": zeroshot_schema["urgency"]})
        pipe_fit = _eval_native_with_embedding(dm, cls_vec, fitted_schema)
        stage2_ms = (time.perf_counter() - t0) * 1000.0

        # Also test IMAGE-ONLY embedding piped into the text-trained fitted head!
        t0 = time.perf_counter()
        img_only_vec = np.asarray(ue.embed_image(img_bytes).embeddings[0].embedding, dtype=np.float32)
        emb_img_only_ms = (time.perf_counter() - t0) * 1000.0
        img_only_fit = _eval_native_with_embedding(dm, img_only_vec, fitted_schema)

        c_diff = max(
            abs(direct_zs["category"].probabilities[k] - pipe_choice["category"].probabilities[k])
            for k in direct_zs["category"].probabilities
        )
        s_diff = abs(direct_zs["urgency"].expected_score - pipe_score["urgency"].expected_score)
        f_diff = max(
            abs(direct_fit["department_fitted"].probabilities[k] - pipe_fit["department_fitted"].probabilities[k])
            for k in direct_fit["department_fitted"].probabilities
        )

        print(f"[{label}]", flush=True)
        print(f"  Zero-shot Choice  : {direct_zs['category'].selected_key:9s} (p={direct_zs['category'].probabilities[direct_zs['category'].selected_key]:.3f}) | pipe_diff={c_diff:.2e}", flush=True)
        print(f"  Zero-shot Score   : lvl={direct_zs['urgency'].selected_key} (exp={direct_zs['urgency'].expected_score:.3f}) | pipe_diff={s_diff:.2e}", flush=True)
        print(f"  Fitted Head (T+I) : {direct_fit['department_fitted'].selected_key:9s} (p={direct_fit['department_fitted'].probabilities[direct_fit['department_fitted'].selected_key]:.3f}) | pipe_diff={f_diff:.2e}", flush=True)
        print(f"  Fitted Head (Img) : {img_only_fit['department_fitted'].selected_key:9s} (p={img_only_fit['department_fitted'].probabilities[img_only_fit['department_fitted'].selected_key]:.3f}) [image-only -> text-trained head!]", flush=True)
        print(f"  Timing: direct_zs={direct_zs_ms:.0f} ms | direct_fit={direct_fit_ms:.0f} ms | embed(T+I)={emb_qa_ms:.0f}/{emb_cls_ms:.0f} ms | embed(Img)={emb_img_only_ms:.0f} ms | Stage2(all 3)={stage2_ms:.3f} ms\n", flush=True)

    ue.close()
    dm.close()


if __name__ == "__main__":
    main()
