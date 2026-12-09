/*
 * batch_decision.c
 *
 * Compact C library for fixed-schema batched DecisionMaker scoring:
 *   1. Option 1 (`mp_loop_eval_batch`): C-side batch loop calling MediaPipe's native
 *      `MpDecisionMakerEvaluateContextSchema` (removes Python ctypes loop overhead).
 *   2. Option 2 (`fixed_schema_eval_f32` / `fixed_schema_eval_i8`): Native C fixed-schema
 *      batched matmul + softmax + argmax supporting arbitrary Matryoshka dim D (e.g. 256, 768)
 *      and direct int8 dequant-on-the-fly without allocating an fp32 batch copy.
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>

typedef struct {
  const char* text;
  const unsigned char* image_bytes;
  int image_bytes_length;
  const float* audio_samples;
  int audio_samples_length;
  const float* embedding;
  int embedding_length;
} MpDecisionContextC;

typedef int (*MpEvalCtxSchemaFn)(
    void* maker,
    const MpDecisionContextC* ctx,
    const void* questions,
    int num_questions,
    void* results,
    char** error_msg);

typedef void (*MpCloseSchemaResultFn)(void* results, int num_questions);

/* Option 1: C-side loop calling MediaPipe's native single-item C API directly.
 * Eliminates Python per-item ctypes FFI overhead, but still pays C++ per-call overhead. */
int mp_c_loop_eval_batch_choice(
    MpEvalCtxSchemaFn eval_fn,
    MpCloseSchemaResultFn close_fn,
    void* maker_handle,
    const void* questions_c,
    int num_questions,
    void* result_scratch,
    const float* embeddings_nx768,
    int n_docs) {
  char* err = NULL;
  for (int i = 0; i < n_docs; ++i) {
    MpDecisionContextC ctx = {0};
    ctx.embedding = embeddings_nx768 + (size_t)i * 768;
    ctx.embedding_length = 768;
    int st = eval_fn(maker_handle, &ctx, questions_c, num_questions, result_scratch, &err);
    if (st != 0) return st;
    close_fn(result_scratch, num_questions);
  }
  return 0;
}

/* Option 2A: Fixed-schema batched fp32 scorer (supports arbitrary MRL dim D).
 * X: [N, D] row-major
 * W: [Q * K, D] row-major (fixed precompiled schema weights)
 * b: [Q * K] biases
 * inv_temp: 1.0f / temperature (1.0f for linear fitted heads)
 * out_labels: [N, Q] winning class index per (doc, question)
 * out_max_probs: [N, Q] winning softmax probability (optional, may be NULL)
 */
void fixed_schema_eval_f32(
    const float* __restrict__ X,
    int N,
    int D,
    const float* __restrict__ W,
    const float* __restrict__ b,
    int Q,
    int K,
    float inv_temp,
    int32_t* __restrict__ out_labels,
    float* __restrict__ out_max_probs) {
  const int M = Q * K;
  #pragma omp parallel for schedule(static) if (N >= 256)
  for (int i = 0; i < N; ++i) {
    const float* xi = X + (size_t)i * D;
    for (int q = 0; q < Q; ++q) {
      const int row_base = q * K;
      float logits[64];  /* supports up to K=64 choices per question */
      float max_logit = -1e30f;
      int best_k = 0;
      for (int k = 0; k < K; ++k) {
        const float* wk = W + (size_t)(row_base + k) * D;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) {
          acc += xi[d] * wk[d];
        }
        float lg = (acc + b[row_base + k]) * inv_temp;
        logits[k] = lg;
        if (lg > max_logit) {
          max_logit = lg;
          best_k = k;
        }
      }
      out_labels[(size_t)i * Q + q] = best_k;
      if (out_max_probs != NULL) {
        float sum_exp = 0.0f;
        for (int k = 0; k < K; ++k) {
          sum_exp += expf(logits[k] - max_logit);
        }
        out_max_probs[(size_t)i * Q + q] = 1.0f / sum_exp;
      }
    }
  }
}

/* Option 2B: Fixed-schema batched int8 scorer — dequantizes on the fly (0 extra RAM!)
 * X_i8: [N, D] int8 row-major
 * scales: [N] per-vector fp32 scale
 * W: [Q * K, D] fp32 row-major
 */
void fixed_schema_eval_i8(
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ scales,
    int N,
    int D,
    const float* __restrict__ W,
    const float* __restrict__ b,
    int Q,
    int K,
    float inv_temp,
    int32_t* __restrict__ out_labels,
    float* __restrict__ out_max_probs) {
  #pragma omp parallel for schedule(static) if (N >= 256)
  for (int i = 0; i < N; ++i) {
    const int8_t* xi = X_i8 + (size_t)i * D;
    const float sc = scales[i];
    for (int q = 0; q < Q; ++q) {
      const int row_base = q * K;
      float logits[64];
      float max_logit = -1e30f;
      int best_k = 0;
      for (int k = 0; k < K; ++k) {
        const float* wk = W + (size_t)(row_base + k) * D;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) {
          acc += (float)xi[d] * wk[d];
        }
        float lg = (acc * sc + b[row_base + k]) * inv_temp;
        logits[k] = lg;
        if (lg > max_logit) {
          max_logit = lg;
          best_k = k;
        }
      }
      out_labels[(size_t)i * Q + q] = best_k;
      if (out_max_probs != NULL) {
        float sum_exp = 0.0f;
        for (int k = 0; k < K; ++k) {
          sum_exp += expf(logits[k] - max_logit);
        }
        out_max_probs[(size_t)i * Q + q] = 1.0f / sum_exp;
      }
    }
  }
}
