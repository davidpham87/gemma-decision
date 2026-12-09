# `gemma_decision`

Fast cached **EmbeddingGemma 2 + MediaPipe** inference library with disk-cached input embeddings, disk-cached compiled schemas, single-matmul OpenBLAS NumPy scoring, and parameterized CEL (`op.*`) decision trees.

## Install

```bash
pip install -e /home/antigravity/benchmark_embeddinggemma2/gemma_decision --no-build-isolation --no-deps
```

## Quickstart

```python
from mediapipe.tasks.python.decision import ChoiceQuestion, ScoreQuestion
from gemma_decision import (
    CompiledSchema, ContrastQuestion, GemmaEmbedder, InputCache, ParameterizedCEL,
)

MODEL = "/home/antigravity/benchmark_embeddinggemma2/models/embeddinggemma-2-text-270m.litertlm"

# 1. Embed inputs once & persist cache (stores 768d fp32 + 11.8x smaller 256d int8)
cache = InputCache(store_256_int8=True)
with GemmaEmbedder(MODEL) as emb:
    schema = CompiledSchema.compile(
        {
            "topic": ChoiceQuestion(
                instructions="Topic?",
                criteria={"space": "Space and astronomy", "sports": "Sports and games"},
            ),
            "profanity": ContrastQuestion(
                positive="Contains vulgar swear words or profanity.",
                negative="Polite clean text with no profanity.",
            ),
            "severity": ScoreQuestion(
                instructions="Severity",
                rubric=["Benign", "Mild", "Moderate", "Severe", "Extreme"],
            ),
        },
        embedder=emb,
    )
    schema.save("my_schema")
    res, stats = schema.evaluate(["NASA launched a Mars rover."], cache, embedder=emb)
    cache.save("my_inputs")

# 2. Reload from disk & infer with ZERO MediaPipe calls (pure NumPy BLAS matmul!)
schema2 = CompiledSchema.load("my_schema")
cache2 = InputCache.load("my_inputs")
res2, stats2 = schema2.evaluate(["NASA launched a Mars rover."], cache2, dim=256, use_int8=True)
# stats2 -> {"cls": {"hits": 1, "misses": 0}, "qa": {"hits": 1, "misses": 0}}
```
