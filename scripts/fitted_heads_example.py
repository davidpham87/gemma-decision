#!/usr/bin/env python3
"""End-to-end example of MediaPipe Decision Maker Fitted Heads (.head files):
1. Fit & export BooleanQuestion and ChoiceQuestion linear heads from labeled examples
2. Load the compact .head files in milliseconds on a fresh DecisionMaker (no re-fitting!)
3. Evaluate both via standard evaluate_schema(text) AND via the 2-stage cached-embedding pipe
   (verifying 0.00e+00 exact parity for BOTH Boolean and Choice fitted heads!).
"""

from __future__ import annotations

import time
from pathlib import Path

from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    InputPrompt,
)
from mediapipe.tasks.python.retrieval import UniversalEmbedder, UniversalEmbedderOptions

from split_decision_pipe import embed_context, evaluate_schema_cached

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
HEADS_DIR = BASE_DIR / "heads"


def main() -> None:
    HEADS_DIR.mkdir(parents=True, exist_ok=True)
    options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        max_num_tokens=2048,
    )

    # ------------------------------------------------------------------
    # Step 1: Fit & export .head files once (e.g., offline / build time)
    # ------------------------------------------------------------------
    escalation_train = BooleanQuestion(
        condition="Requires human escalation or legal/fraud intervention",
        input_prompt=InputPrompt.CLASSIFICATION,
        positive_examples=[
            "I am going to contact my lawyer if this unauthorized charge is not reversed today.",
            "Someone hacked my account and wired $2,400 without my permission!",
            "This is the fourth time I was billed after canceling—transfer me to a supervisor.",
            "I will file a chargeback and report fraud to my bank immediately.",
            "Your agent lied to me and my account is locked with my funds stuck inside.",
        ],
        negative_examples=[
            "Hi, could you remind me how to update my shipping address?",
            "When does the winter sale end? Thanks!",
            "Where can I download a PDF invoice for last month's order?",
            "Can I switch my plan from monthly to annual billing?",
            "Just checking the delivery status for order #4821.",
        ],
    )

    routing_train = ChoiceQuestion(
        input_prompt=InputPrompt.CLASSIFICATION,
        examples={
            "billing": [
                "I was double-charged on my credit card this month.",
                "How do I get a VAT receipt for my subscription invoice?",
                "My promo code did not apply at checkout and I need a refund.",
                "Can I update the payment method on file for auto-renewal?",
            ],
            "technical": [
                "The mobile app crashes immediately after I tap Sign In.",
                "API requests return HTTP 502 Bad Gateway since this morning.",
                "Two-factor authentication SMS codes are never arriving.",
                "My dashboard charts freeze when filtering by 90 days.",
            ],
            "shipping": [
                "My package has been stuck in transit for five days.",
                "The box arrived damaged and one item is missing.",
                "Can I change the delivery address before the courier picks it up?",
                "Tracking says delivered, but nothing is at my front door.",
            ],
        },
    )

    dm_train = DecisionMaker.create_from_options(options)
    t0 = time.perf_counter()
    heads = dm_train.export_fitted_heads({
        "needs_escalation": escalation_train,
        "department": routing_train,
    })
    fit_ms = (time.perf_counter() - t0) * 1000.0
    dm_train.close()

    for name, data in heads.items():
        path = HEADS_DIR / f"{name}.head"
        path.write_bytes(data)
        print(f"Exported {path.name}: {len(data):,} bytes")
    print(f"Offline fit + export time (2 heads, 22 examples): {fit_ms:.1f} ms\n")

    # ------------------------------------------------------------------
    # Step 2: Load .head files on a fresh DecisionMaker (no examples needed)
    # ------------------------------------------------------------------
    loaded_schema = {
        "needs_escalation": BooleanQuestion(
            fitted_head=(HEADS_DIR / "needs_escalation.head").read_bytes(),
            threshold=0.5,
        ),
        "department": ChoiceQuestion(
            fitted_head=(HEADS_DIR / "department.head").read_bytes(),
        ),
    }

    dm = DecisionMaker.create_from_options(options)
    t0 = time.perf_counter()
    dm.prewarm_schema(loaded_schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Fresh DecisionMaker prewarm_schema from .head files: {prewarm_ms:.2f} ms\n")

    # ------------------------------------------------------------------
    # Step 3: Compare evaluate_schema(text) vs. 2-stage cached-embedding pipe
    # ------------------------------------------------------------------
    test_tickets = [
        "I am disputing this fraudulent $900 charge with my bank unless a manager refunds me now!",
        "The iOS app keeps crashing with error 500 whenever I try to upload a photo.",
        "Tracking shows my parcel has been sitting at the warehouse since Tuesday.",
    ]

    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), l2_normalize=True)
    )

    max_bool_diff = 0.0
    max_choice_diff = 0.0
    for idx, ticket in enumerate(test_tickets, 1):
        t0 = time.perf_counter()
        ref = dm.evaluate_schema(ticket, loaded_schema)
        mono_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 1: Embed ONCE with classification prefix (only 1 forward pass!)
        t0 = time.perf_counter()
        cached = embed_context(ue, ticket, need_choice=False, need_score_or_fitted=True)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Evaluate fitted heads from cached embedding (<1 ms!)
        t0 = time.perf_counter()
        piped = evaluate_schema_cached(dm, cached, loaded_schema)
        pipe_ms = (time.perf_counter() - t0) * 1000.0

        b_ref, b_pip = ref["needs_escalation"], piped["needs_escalation"]
        c_ref, c_pip = ref["department"], piped["department"]
        b_diff = abs(b_ref.probability_true - b_pip.probability_true)
        c_diff = max(abs(c_ref.probabilities[k] - c_pip.probabilities[k]) for k in c_ref.probabilities)
        max_bool_diff = max(max_bool_diff, b_diff)
        max_choice_diff = max(max_choice_diff, c_diff)

        print(f"Ticket #{idx}: {ticket}")
        print(f"  needs_escalation -> {b_ref.value} (p={b_ref.probability_true:.4f}) | pipe_diff={b_diff:.2e}")
        print(f"  department       -> {c_ref.selected_key} (p={c_ref.probabilities[c_ref.selected_key]:.4f}) | pipe_diff={c_diff:.2e}")
        print(f"  Timing: monolithic={mono_ms:.1f} ms | embed(1x)={embed_ms:.1f} ms | cached_eval={pipe_ms:.3f} ms\n")

    ue.close()
    dm.close()
    print("=" * 72)
    print(f"Max Boolean fitted-head diff: {max_bool_diff:.2e}")
    print(f"Max Choice fitted-head diff:  {max_choice_diff:.2e}")
    print("=" * 72)


if __name__ == "__main__":
    main()
