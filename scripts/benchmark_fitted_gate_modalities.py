#!/usr/bin/env python3
"""Verify Fitted-Head Gate (`has_age.head`) on the exact same 1,500-tok noisy text chunks
and 440M images to compare Zero-Shot Choice Gate vs. Fitted-Head Boolean Gate per modality."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tiktoken
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    InputPrompt,
)
from mediapipe.tasks.python.retrieval import (
    ImagePart,
    TextPart,
    UniversalEmbedder,
    UniversalEmbedderOptions,
)

from benchmark_chunk_gate_modalities import (
    AGE_CRITERIA,
    AGE_IMAGES,
    CLASSES,
    NEEDLES,
    NO_AGE_IMAGES,
    chunk_text,
    inject_middle,
    load_clean_distractors,
)
from split_decision_pipe import _eval_native_with_embedding

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
OUT_JSON = BASE_DIR / "results" / "benchmark_fitted_gate_modalities.json"

POS_AGE_TRAIN = [
    "Emma is a 7-year-old child in second grade at elementary school.",
    "Patient is a 9-year-old kid brought in for a pediatric visit.",
    "Chloe is a 15-year-old high school teenager studying biology.",
    "Noah, age 17, is a high school senior applying to college.",
    "Alex is a 24-year-old young adult starting his first job after college.",
    "Priya, age 28, is a young professional working as a software engineer.",
    "David is a 45-year-old middle-aged director with twenty years of experience.",
    "Elena, age 52, is an established mid-career architect.",
    "Margaret is a 72-year-old retired senior citizen living on her pension.",
    "Robert, age 79, is an elderly retiree in a senior community.",
    "MEMBER ID CARD — Age: 11 years old | Elementary School Child",
    "STUDENT ID CARD — Age: 16 years old | High School Teenager",
    "EMPLOYEE BADGE — Age: 25 years old | Young Adult Engineer",
    "MEDICAL INTAKE — Age: 49 years old | Middle-Aged Adult",
    "SENIOR PASS — Age: 70 years old | Retired Senior Citizen",
]

NEG_NO_AGE_TRAIN = [
    "The treaty was signed in 1848 following negotiations between European delegations.",
    "Igneous rocks crystallize from molten magma deep within the Earth's crust.",
    "In 1994, the council established new municipal zoning ordinances across three districts.",
    "Photosynthesis converts carbon dioxide and water into glucose using solar energy.",
    "The cathedral facade was rebuilt in the twelfth century using limestone blocks.",
    "HTTP 502 Bad Gateway indicates an invalid response from an upstream application server.",
    "Courier tracking exception: parcel delayed at Memphis sorting facility due to weather.",
    "Quarterly operating revenue rose 12 percent year over year on strong cloud demand.",
    "The river flows northeast for 340 kilometers before emptying into the coastal bay.",
    "Compilers translate high-level source code into optimized machine instructions.",
    "During the nineteenth century, railway networks expanded rapidly across the region.",
    "Invoice #4421 shows a duplicate subscription charge of $199 on Visa ending 4242.",
    "The symphony premiered in Vienna in 1824 and consists of four orchestral movements.",
    "Network packets traverse multiple routers using BGP border gateway routing tables.",
    "The constitutional amendment required ratification by three-fourths of member states.",
]


def main() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    dist_1500_a = load_clean_distractors(enc, 1500, offset=0)
    dist_1500_b = load_clean_distractors(enc, 1500, offset=20)
    dist_1000 = load_clean_distractors(enc, 1000, offset=5)

    gate_train = BooleanQuestion(
        condition="States a specific person's age or life stage",
        input_prompt=InputPrompt.CLASSIFICATION,
        positive_examples=POS_AGE_TRAIN,
        negative_examples=NEG_NO_AGE_TRAIN,
    )
    age_choice_schema = {"age_class": ChoiceQuestion(instructions="Classify the person's age group.", criteria=AGE_CRITERIA)}

    out: dict = {}

    # --- 1. TEXT-ONLY (270M): Fitted Gate on ~200t chunks -> Choice ONLY on winning chunk ---
    print("=== TEXT-ONLY (270M): Fitted Gate (cls) -> Choice (qa) on winning chunk ===", flush=True)
    dm270 = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), max_num_tokens=2048)
    )
    t0 = time.perf_counter()
    gate_head_270 = dm270.export_fitted_head(gate_train)
    fit270_ms = (time.perf_counter() - t0) * 1000.0
    gate_schema_270 = {"gate": BooleanQuestion(fitted_head=gate_head_270, threshold=0.5)}
    dm270.prewarm_schema(gate_schema_270)
    dm270.prewarm_schema(age_choice_schema)

    ue270 = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), l2_normalize=True)
    )

    def run_text_fitted_gate(ue, dm, g_schema, c_schema, doc: str, chunk_tok: int = 200):
        chunks = chunk_text(enc, doc, chunk_tokens=chunk_tok)
        t0 = time.perf_counter()
        best_p, best_idx = -1.0, -1
        for i, ch in enumerate(chunks):
            cvec = np.asarray(ue.embed_text(f"task: classification | query: {ch}").embeddings[0].embedding, dtype=np.float32)
            gp = _eval_native_with_embedding(dm, cvec, g_schema)["gate"].probability_true
            if gp > best_p:
                best_p, best_idx = gp, i
        gate_ms = (time.perf_counter() - t0) * 1000.0
        if best_p < 0.5:
            return {"chunks": len(chunks), "best_idx": best_idx, "gate_p": round(best_p, 4), "pred": None, "total_ms": round(gate_ms, 1)}
        # Run QA choice ONLY on the single winning chunk! (+1 chunk embed)
        t1 = time.perf_counter()
        qvec = np.asarray(ue.embed_text(f"task: question answering | query: {chunks[best_idx]}").embeddings[0].embedding, dtype=np.float32)
        pred = _eval_native_with_embedding(dm, qvec, c_schema)["age_class"].selected_key
        cls_ms = (time.perf_counter() - t1) * 1000.0
        return {"chunks": len(chunks), "best_idx": best_idx, "gate_p": round(best_p, 4), "pred": pred, "total_ms": round(gate_ms + cls_ms, 1)}

    t_pos = []
    for cls in CLASSES:
        r = run_text_fitted_gate(ue270, dm270, gate_schema_270, age_choice_schema, inject_middle(enc, dist_1500_a, NEEDLES[cls]))
        r["true"], r["ok"] = cls, r["pred"] == cls
        t_pos.append(r)
        print(f"  [Pos {cls:11s}] gate_p={r['gate_p']:.3f} (chunk {r['best_idx']}/{r['chunks']}) -> pred={str(r['pred']):11s} (ok={r['ok']}) | {r['total_ms']:.0f}ms", flush=True)

    t_neg = []
    for i, nd in enumerate([dist_1500_a, dist_1500_b], 1):
        r = run_text_fitted_gate(ue270, dm270, gate_schema_270, age_choice_schema, nd)
        r["abstained"] = r["pred"] is None
        t_neg.append(r)
        print(f"  [Neg #{i}         ] gate_p={r['gate_p']:.3f} (chunk {r['best_idx']}/{r['chunks']}) -> abstained={r['abstained']} | {r['total_ms']:.0f}ms", flush=True)

    ue270.close()
    dm270.close()
    out["text_270m_fitted_gate"] = {
        "fit_ms": round(fit270_ms, 1),
        "pos_acc": f"{sum(x['ok'] for x in t_pos)}/{len(t_pos)}",
        "neg_abstain": f"{sum(x['abstained'] for x in t_neg)}/{len(t_neg)}",
        "mean_pos_ms": round(sum(x["total_ms"] for x in t_pos) / len(t_pos), 1),
        "mean_neg_ms": round(sum(x["total_ms"] for x in t_neg) / len(t_neg), 1),
        "positives": t_pos,
        "negatives": t_neg,
    }

    # --- 2. IMAGE + MULTIMODAL (440M, vt=70): Fitted Gate across Image & 1,000-tok Text ---
    print("\n=== IMAGE & MULTIMODAL (440M, vt=70): Fitted Gate ===", flush=True)
    dm440 = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_440M)), max_num_tokens=2048)
    )
    gate_head_440 = dm440.export_fitted_head(gate_train)
    gate_schema_440 = {"gate": BooleanQuestion(fitted_head=gate_head_440, threshold=0.5)}
    dm440.prewarm_schema(gate_schema_440)
    dm440.prewarm_schema(age_choice_schema)

    ue440 = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
            l2_normalize=True,
            vision_tokens_per_image=70,
        )
    )

    img_scores = {}
    for key, pth in [(c, AGE_IMAGES[c]) for c in CLASSES] + [(f"neg_{i}", p) for i, p in enumerate(NO_AGE_IMAGES, 1)]:
        ib = pth.read_bytes()
        t0 = time.perf_counter()
        cvec = np.asarray(
            ue440.embed_content([TextPart("task: classification | query: "), ImagePart(image_bytes=ib)]).embeddings[0].embedding,
            dtype=np.float32,
        )
        gp = _eval_native_with_embedding(dm440, cvec, gate_schema_440)["gate"].probability_true
        ms = (time.perf_counter() - t0) * 1000.0
        img_scores[key] = (gp, ms, ib)
        print(f"  [Img {key:11s}] gate_p={gp:.3f} (pass={gp >= 0.5}) | {ms:.0f}ms", flush=True)

    # Check 1,000-tok distractor text gate with 440M fitted gate
    noisy_1000_r = run_text_fitted_gate(ue440, dm440, gate_schema_440, age_choice_schema, dist_1000, chunk_tok=200)
    print(f"  [Noisy 1000t txt] gate_p={noisy_1000_r['gate_p']:.3f} -> abstained={noisy_1000_r['pred'] is None} | {noisy_1000_r['total_ms']:.0f}ms", flush=True)

    # Check 3B: Irrelevant Image + Age in 1,000-tok text (child, middle_aged, senior)
    mm3b = []
    neg_igp = img_scores["neg_1"][0]
    for cls in ("child", "middle_aged", "senior"):
        tr = run_text_fitted_gate(ue440, dm440, gate_schema_440, age_choice_schema, inject_middle(enc, dist_1000, NEEDLES[cls]), chunk_tok=200)
        winner = "text_chunk" if tr["gate_p"] >= neg_igp and tr["gate_p"] >= 0.5 else ("image" if neg_igp >= 0.5 else "abstain")
        pred = tr["pred"] if winner == "text_chunk" else None
        mm3b.append({"true": cls, "img_gp": round(neg_igp, 4), "txt_gp": tr["gate_p"], "winner": winner, "pred": pred, "ok": pred == cls})
        print(f"  [3B NoisyImg + 1000t ({cls:11s})] img_gp={neg_igp:.3f} txt_gp={tr['gate_p']:.3f} -> winner={winner:10s} pred={str(pred):11s} (ok={pred==cls})", flush=True)

    ue440.close()
    dm440.close()

    out["multimodal_440m_fitted_gate"] = {
        "img_pos_gate_pass": f"{sum(img_scores[c][0] >= 0.5 for c in CLASSES)}/5",
        "img_neg_gate_abstain": f"{sum(img_scores[f'neg_{i}'][0] < 0.5 for i in (1, 2))}/2",
        "noisy_1000t_abstain": noisy_1000_r["pred"] is None,
        "noisy_1000t_gate_p": noisy_1000_r["gate_p"],
        "scenario_3b_age_in_text_acc": f"{sum(x['ok'] for x in mm3b)}/{len(mm3b)}",
        "scenario_3b_cases": mm3b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
