/*
 * batch_aos_vs_soa.c
 *
 * C99 / OpenMP kernels comparing AoS (observation-major) vs SoA (question-major)
 * batched schema evaluation over precomputed [N, D] fp32 embeddings:
 *   - AoS: for i in 0..N: for q in 0..Q: -> [N, Q] row-major (observation x schema)
 *   - SoA: for q in 0..Q: for i in 0..N: -> [Q, N] contiguous per-question arrays
 *
 * Supports K == 1 (binary_sigmoid) and K >= 2 (softmax + argmax).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float clamp_logit(float x) {
  if (x < -30.0f) return -30.0f;
  if (x > 30.0f) return 30.0f;
  return x;
}

static inline void score_one_obs_q(
    const float* __restrict__ xi,
    int D,
    const float* __restrict__ Wq,
    const float* __restrict__ bq,
    int K,
    float inv_temp,
    int32_t* __restrict__ out_label,
    float* __restrict__ out_prob) {
  if (K == 1) {
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) {
      acc += xi[d] * Wq[d];
    }
    float lg = clamp_logit((acc + bq[0]) * inv_temp);
    float p = 1.0f / (1.0f + expf(-lg));
    *out_label = (p >= 0.5f) ? 1 : 0;
    if (out_prob != NULL) *out_prob = p;
    return;
  }
  float logits[64];
  float max_lg = -1e30f;
  int best_k = 0;
  for (int k = 0; k < K; ++k) {
    const float* wk = Wq + (size_t)k * D;
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) {
      acc += xi[d] * wk[d];
    }
    float lg = (acc + bq[k]) * inv_temp;
    logits[k] = lg;
    if (lg > max_lg) {
      max_lg = lg;
      best_k = k;
    }
  }
  *out_label = best_k;
  if (out_prob != NULL) {
    float sum_exp = 0.0f;
    for (int k = 0; k < K; ++k) {
      sum_exp += expf(logits[k] - max_lg);
    }
    *out_prob = 1.0f / sum_exp;
  }
}

void aos_eval_f32_1t(
    const float* __restrict__ X,
    int N,
    int D,
    const float* __restrict__ W,
    const float* __restrict__ b,
    int Q,
    int K,
    float inv_temp,
    int32_t* __restrict__ out_labels,
    float* __restrict__ out_probs) {
  for (int i = 0; i < N; ++i) {
    const float* xi = X + (size_t)i * D;
    for (int q = 0; q < Q; ++q) {
      const int row_base = q * K;
      float* p_out = (out_probs != NULL) ? (out_probs + (size_t)i * Q + q) : NULL;
      score_one_obs_q(
          xi, D, W + (size_t)row_base * D, b + row_base,
          K, inv_temp, out_labels + (size_t)i * Q + q, p_out);
    }
  }
}

void aos_eval_f32_omp(
    const float* __restrict__ X,
    int N,
    int D,
    const float* __restrict__ W,
    const float* __restrict__ b,
    int Q,
    int K,
    float inv_temp,
    int32_t* __restrict__ out_labels,
    float* __restrict__ out_probs) {
  #pragma omp parallel for schedule(static) if (N >= 64)
  for (int i = 0; i < N; ++i) {
    const float* xi = X + (size_t)i * D;
    for (int q = 0; q < Q; ++q) {
      const int row_base = q * K;
      float* p_out = (out_probs != NULL) ? (out_probs + (size_t)i * Q + q) : NULL;
      score_one_obs_q(
          xi, D, W + (size_t)row_base * D, b + row_base,
          K, inv_temp, out_labels + (size_t)i * Q + q, p_out);
    }
  }
}

void soa_eval_f32_1t(
    const float* __restrict__ X,
    int N,
    int D,
    const float* __restrict__ W,
    const float* __restrict__ b,
    int Q,
    int K,
    float inv_temp,
    int32_t* __restrict__ out_labels,
    float* __restrict__ out_probs) {
  for (int q = 0; q < Q; ++q) {
    const int row_base = q * K;
    const float* Wq = W + (size_t)row_base * D;
    const float* bq = b + row_base;
    int32_t* lbl_q = out_labels + (size_t)q * N;
    float* prb_q = (out_probs != NULL) ? (out_probs + (size_t)q * N) : NULL;
    for (int i = 0; i < N; ++i) {
      const float* xi = X + (size_t)i * D;
      float* p_out = (prb_q != NULL) ? (prb_q + i) : NULL;
      score_one_obs_q(xi, D, Wq, bq, K, inv_temp, lbl_q + i, p_out);
    }
  }
}

void soa_eval_f32_omp(
    const float* __restrict__ X,
    int N,
    int D,
    const float* __restrict__ W,
    const float* __restrict__ b,
    int Q,
    int K,
    float inv_temp,
    int32_t* __restrict__ out_labels,
    float* __restrict__ out_probs) {
  if (Q >= 4) {
    #pragma omp parallel for schedule(static)
    for (int q = 0; q < Q; ++q) {
      const int row_base = q * K;
      const float* Wq = W + (size_t)row_base * D;
      const float* bq = b + row_base;
      int32_t* lbl_q = out_labels + (size_t)q * N;
      float* prb_q = (out_probs != NULL) ? (out_probs + (size_t)q * N) : NULL;
      for (int i = 0; i < N; ++i) {
        const float* xi = X + (size_t)i * D;
        float* p_out = (prb_q != NULL) ? (prb_q + i) : NULL;
        score_one_obs_q(xi, D, Wq, bq, K, inv_temp, lbl_q + i, p_out);
      }
    }
    return;
  }
  for (int q = 0; q < Q; ++q) {
    const int row_base = q * K;
    const float* Wq = W + (size_t)row_base * D;
    const float* bq = b + row_base;
    int32_t* lbl_q = out_labels + (size_t)q * N;
    float* prb_q = (out_probs != NULL) ? (out_probs + (size_t)q * N) : NULL;
    #pragma omp parallel for schedule(static) if (N >= 64)
    for (int i = 0; i < N; ++i) {
      const float* xi = X + (size_t)i * D;
      float* p_out = (prb_q != NULL) ? (prb_q + i) : NULL;
      score_one_obs_q(xi, D, Wq, bq, K, inv_temp, lbl_q + i, p_out);
    }
  }
}
