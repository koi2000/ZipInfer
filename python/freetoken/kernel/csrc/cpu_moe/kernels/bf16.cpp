#include "../format.h"

namespace freetoken::cpu_moe {
namespace {

// ------------------------------- dot products -------------------------------
// dot(weight[bf16], act[bf16], n) -> fp32. The selected impl is a function
// pointer chosen at runtime; the per-row call overhead is negligible vs n.

using dot_fn = float (*)(const bf16_t*, const bf16_t*, int);

float dot_scalar(const bf16_t* w, const bf16_t* x, int n) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    if ((i & 31) == 0) __builtin_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, 0, 3);
    a0 += bf16_to_f32(w[i + 0]) * bf16_to_f32(x[i + 0]);
    a1 += bf16_to_f32(w[i + 1]) * bf16_to_f32(x[i + 1]);
    a2 += bf16_to_f32(w[i + 2]) * bf16_to_f32(x[i + 2]);
    a3 += bf16_to_f32(w[i + 3]) * bf16_to_f32(x[i + 3]);
  }
  float acc = (a0 + a1) + (a2 + a3);
  for (; i < n; ++i) acc += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return acc;
}

void dot_multi_bf16_scalar(const bf16_t* w, const bf16_t* const* x_ptrs, int m, int n,
                           float* outs, int out_stride) {
  constexpr int kTile = 512;
  float w_tile[kTile];
  float acc[kMaxMultiTokens][4] = {};
  for (int i0 = 0; i0 < n; i0 += kTile) {
    const int len = std::min(kTile, n - i0);
    for (int j = 0; j < len; ++j) w_tile[j] = bf16_to_f32(w[i0 + j]);
    for (int t = 0; t < m; ++t) {
      const bf16_t* xt = x_ptrs[t] + i0;
      float a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      int j = 0;
      for (; j + 4 <= len; j += 4) {
        a0 += w_tile[j + 0] * bf16_to_f32(xt[j + 0]);
        a1 += w_tile[j + 1] * bf16_to_f32(xt[j + 1]);
        a2 += w_tile[j + 2] * bf16_to_f32(xt[j + 2]);
        a3 += w_tile[j + 3] * bf16_to_f32(xt[j + 3]);
      }
      for (; j < len; ++j) a0 += w_tile[j] * bf16_to_f32(xt[j]);
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
    }
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] = (acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]);
  }
}

#if CPU_MOE_X86
// --------- Baseline x86-64 SSE2 (128-bit, zero AVX/SSSE3/SSE4) ----------
// _mm_unpacklo/hi_epi16(zero, v) widens and shifts <<16 in ONE SSE2 instruction.
CPU_MOE_TARGET("sse2")
float dot_sse2(const bf16_t* w, const bf16_t* x, int n) {
  const __m128i zero = _mm_setzero_si128();
  __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
  __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
    const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8));
    const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 8));
    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, w0)),
                                   _mm_castsi128_ps(_mm_unpacklo_epi16(zero, x0))));
    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, w0)),
                                   _mm_castsi128_ps(_mm_unpackhi_epi16(zero, x0))));
    a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, w1)),
                                   _mm_castsi128_ps(_mm_unpacklo_epi16(zero, x1))));
    a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, w1)),
                                   _mm_castsi128_ps(_mm_unpackhi_epi16(zero, x1))));
  }
  for (; i + 8 <= n; i += 8) {
    const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, w0)),
                                   _mm_castsi128_ps(_mm_unpacklo_epi16(zero, x0))));
    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, w0)),
                                   _mm_castsi128_ps(_mm_unpackhi_epi16(zero, x0))));
  }
  float s = hsum128(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
  for (; i < n; ++i) s += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return s;
}

CPU_MOE_TARGET("sse2")
void dot2_bf16_sse2(const bf16_t* w, const bf16_t* xa, const bf16_t* xb, int n,
                    float& out0, float& out1) {
  const __m128i zero = _mm_setzero_si128();
  __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
  __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps(), b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    const __m128i wr0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m128 wf0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, wr0));
    const __m128 wf1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, wr0));
    const __m128i xa0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xa + i));
    const __m128i xb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i));
    a0 = _mm_add_ps(a0, _mm_mul_ps(wf0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xa0))));
    a1 = _mm_add_ps(a1, _mm_mul_ps(wf1, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xa0))));
    b0 = _mm_add_ps(b0, _mm_mul_ps(wf0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xb0))));
    b1 = _mm_add_ps(b1, _mm_mul_ps(wf1, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xb0))));

    const __m128i wr1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8));
    const __m128 wf2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, wr1));
    const __m128 wf3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, wr1));
    const __m128i xa1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xa + i + 8));
    const __m128i xb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8));
    a2 = _mm_add_ps(a2, _mm_mul_ps(wf2, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xa1))));
    a3 = _mm_add_ps(a3, _mm_mul_ps(wf3, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xa1))));
    b2 = _mm_add_ps(b2, _mm_mul_ps(wf2, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xb1))));
    b3 = _mm_add_ps(b3, _mm_mul_ps(wf3, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xb1))));
  }
  for (; i + 8 <= n; i += 8) {
    const __m128i wr0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m128 wf0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, wr0));
    const __m128 wf1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, wr0));
    const __m128i xa0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xa + i));
    const __m128i xb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i));
    a0 = _mm_add_ps(a0, _mm_mul_ps(wf0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xa0))));
    a1 = _mm_add_ps(a1, _mm_mul_ps(wf1, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xa0))));
    b0 = _mm_add_ps(b0, _mm_mul_ps(wf0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xb0))));
    b1 = _mm_add_ps(b1, _mm_mul_ps(wf1, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xb0))));
  }
  float s0 = hsum128(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
  float s1 = hsum128(_mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3)));
  for (; i < n; ++i) {
    const float wf = bf16_to_f32(w[i]);
    s0 += wf * bf16_to_f32(xa[i]);
    s1 += wf * bf16_to_f32(xb[i]);
  }
  out0 = s0;
  out1 = s1;
}

CPU_MOE_TARGET("sse2")
void dot_multi_bf16_sse2(const bf16_t* w, const bf16_t* const* x_ptrs, int m, int n,
                         float* outs, int out_stride) {
  const __m128i zero = _mm_setzero_si128();
  constexpr int kTile = 512;  // 2 KB in L1d
  alignas(16) float w_tile[kTile];
  __m128 acc[kMaxMultiTokens][4];
  float tail_acc[kMaxMultiTokens] = {};
  for (int t = 0; t < m; ++t) {
    acc[t][0] = _mm_setzero_ps(); acc[t][1] = _mm_setzero_ps();
    acc[t][2] = _mm_setzero_ps(); acc[t][3] = _mm_setzero_ps();
  }
  int i0 = 0;
  for (; i0 + 16 <= n; i0 += kTile) {
    const int len = std::min(kTile, (n - i0) & ~15);
    for (int j = 0; j < len; j += 16) {
      _mm_prefetch(reinterpret_cast<const char*>(w + i0 + j) + PF_AHEAD, _MM_HINT_NTA);
      const __m128i wr0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i0 + j));
      const __m128i wr1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i0 + j + 8));
      _mm_store_ps(w_tile + j +  0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, wr0)));
      _mm_store_ps(w_tile + j +  4, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, wr0)));
      _mm_store_ps(w_tile + j +  8, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, wr1)));
      _mm_store_ps(w_tile + j + 12, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, wr1)));
    }
    int t = 0;
    for (; t + 2 <= m; t += 2) {
      const bf16_t* x0 = x_ptrs[t] + i0;
      const bf16_t* x1 = x_ptrs[t + 1] + i0;
      __m128 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      __m128 b0 = acc[t + 1][0], b1 = acc[t + 1][1], b2 = acc[t + 1][2], b3 = acc[t + 1][3];
      for (int j = 0; j < len; j += 16) {
        const __m128 w0 = _mm_load_ps(w_tile + j +  0);
        const __m128 w1 = _mm_load_ps(w_tile + j +  4);
        const __m128i xr0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j));
        const __m128i xr0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + j));
        a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xr0a))));
        a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xr0a))));
        b0 = _mm_add_ps(b0, _mm_mul_ps(w0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xr0b))));
        b1 = _mm_add_ps(b1, _mm_mul_ps(w1, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xr0b))));

        const __m128 w2 = _mm_load_ps(w_tile + j +  8);
        const __m128 w3 = _mm_load_ps(w_tile + j + 12);
        const __m128i xr1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j + 8));
        const __m128i xr1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + j + 8));
        a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xr1a))));
        a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xr1a))));
        b2 = _mm_add_ps(b2, _mm_mul_ps(w2, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xr1b))));
        b3 = _mm_add_ps(b3, _mm_mul_ps(w3, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xr1b))));
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
      acc[t + 1][0] = b0; acc[t + 1][1] = b1; acc[t + 1][2] = b2; acc[t + 1][3] = b3;
    }
    for (; t < m; ++t) {
      const bf16_t* x0 = x_ptrs[t] + i0;
      __m128 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      for (int j = 0; j < len; j += 16) {
        const __m128i xr0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j));
        const __m128i xr1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j + 8));
        a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_load_ps(w_tile + j +  0), _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xr0))));
        a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_load_ps(w_tile + j +  4), _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xr0))));
        a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_load_ps(w_tile + j +  8), _mm_castsi128_ps(_mm_unpacklo_epi16(zero, xr1))));
        a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_load_ps(w_tile + j + 12), _mm_castsi128_ps(_mm_unpackhi_epi16(zero, xr1))));
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
    }
    if (len < kTile) {
      i0 += len;
      break;
    }
  }
  for (; i0 < n; ++i0) {
    const float wf = bf16_to_f32(w[i0]);
    for (int t = 0; t < m; ++t) tail_acc[t] += wf * bf16_to_f32(x_ptrs[t][i0]);
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] =
        hsum128(_mm_add_ps(_mm_add_ps(acc[t][0], acc[t][1]), _mm_add_ps(acc[t][2], acc[t][3]))) + tail_acc[t];
  }
}
CPU_MOE_TARGET("avx512f")
float dot_avx512f(const bf16_t* w, const bf16_t* x, int n) {
  // 4 independent accumulators -> more in-flight loads (memory-level parallelism),
  // which is what lifts a bandwidth-bound GEMV toward peak.
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  int i = 0;
  for (; i + 64 <= n; i += 64) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    for (int j = 0; j < 64; j += 16) {
      __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + j));
      __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + j));
      __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wi), 16));
      __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xi), 16));
      __m512& acc = (j == 0) ? a0 : (j == 16) ? a1 : (j == 32) ? a2 : a3;
      acc = _mm512_fmadd_ps(wf, xf, acc);
    }
  }
  for (; i + 16 <= n; i += 16) {
    __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wi), 16));
    __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xi), 16));
    a0 = _mm512_fmadd_ps(wf, xf, a0);
  }
  float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
  for (; i < n; ++i) s += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return s;
}

#ifdef CPU_MOE_HAS_AVX512BF16
CPU_MOE_TARGET("avx512bf16,avx512f")
static inline __m512bh load_bh(const bf16_t* p) {
  __m512i raw = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
  __m512bh out;
  std::memcpy(&out, &raw, sizeof(out));
  return out;
}

CPU_MOE_TARGET("avx512bf16,avx512f")
float dot_avx512bf16(const bf16_t* w, const bf16_t* x, int n) {
  // 4 accumulators (128 bf16/iter) for memory-level parallelism + a prefetch nudge.
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  int i = 0;
  for (; i + 128 <= n; i += 128) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    a0 = _mm512_dpbf16_ps(a0, load_bh(w + i), load_bh(x + i));
    a1 = _mm512_dpbf16_ps(a1, load_bh(w + i + 32), load_bh(x + i + 32));
    a2 = _mm512_dpbf16_ps(a2, load_bh(w + i + 64), load_bh(x + i + 64));
    a3 = _mm512_dpbf16_ps(a3, load_bh(w + i + 96), load_bh(x + i + 96));
  }
  for (; i + 32 <= n; i += 32) {
    a0 = _mm512_dpbf16_ps(a0, load_bh(w + i), load_bh(x + i));
  }
  float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
  for (; i < n; ++i) s += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return s;
}
#endif  // avx512bf16 available

// --------- AVX2 + FMA (256-bit fallback for CPUs without AVX-512) ----------
// Covers Intel 12-14th gen / Arrow Lake (AVX-512 fused off) and AMD Zen<4. The
// bf16->fp32 widen is a zero-extend + <<16; with 4 independent accumulators the
// GEMV is memory-bandwidth bound, same as the AVX-512 path (just half the width).
CPU_MOE_TARGET("avx2,fma")
float dot_avx2(const bf16_t* w, const bf16_t* x, int n) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    for (int j = 0; j < 32; j += 8) {
      __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + j));
      __m128i xi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + j));
      __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wi), 16));
      __m256 xf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(xi), 16));
      __m256& acc = (j == 0) ? a0 : (j == 8) ? a1 : (j == 16) ? a2 : a3;
      acc = _mm256_fmadd_ps(wf, xf, acc);
    }
  }
  for (; i + 8 <= n; i += 8) {
    __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    __m128i xi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
    __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wi), 16));
    __m256 xf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(xi), 16));
    a0 = _mm256_fmadd_ps(wf, xf, a0);
  }
  float s = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  for (; i < n; ++i) s += bf16_to_f32(w[i]) * bf16_to_f32(x[i]);
  return s;
}

CPU_MOE_TARGET("avx2,fma")
void dot2_bf16_avx2(const bf16_t* w, const bf16_t* xa, const bf16_t* xb, int n,
                    float& out0, float& out1) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm_prefetch(reinterpret_cast<const char*>(w + i) + PF_AHEAD, _MM_HINT_T0);
    for (int j = 0; j < 32; j += 8) {
      const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(
          _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + j))), 16));
      const __m256 xfa = _mm256_castsi256_ps(_mm256_slli_epi32(
          _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xa + i + j))), 16));
      const __m256 xfb = _mm256_castsi256_ps(_mm256_slli_epi32(
          _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + j))), 16));
      if (j == 0)       { a0 = _mm256_fmadd_ps(wf, xfa, a0); b0 = _mm256_fmadd_ps(wf, xfb, b0); }
      else if (j == 8)  { a1 = _mm256_fmadd_ps(wf, xfa, a1); b1 = _mm256_fmadd_ps(wf, xfb, b1); }
      else if (j == 16) { a2 = _mm256_fmadd_ps(wf, xfa, a2); b2 = _mm256_fmadd_ps(wf, xfb, b2); }
      else              { a3 = _mm256_fmadd_ps(wf, xfa, a3); b3 = _mm256_fmadd_ps(wf, xfb, b3); }
    }
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i))), 16));
    const __m256 xfa = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xa + i))), 16));
    const __m256 xfb = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i))), 16));
    a0 = _mm256_fmadd_ps(wf, xfa, a0);
    b0 = _mm256_fmadd_ps(wf, xfb, b0);
  }
  float s0 = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  float s1 = hsum256(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
  for (; i < n; ++i) {
    const float wf = bf16_to_f32(w[i]);
    s0 += wf * bf16_to_f32(xa[i]);
    s1 += wf * bf16_to_f32(xb[i]);
  }
  out0 = s0;
  out1 = s1;
}

CPU_MOE_TARGET("avx2,fma")
void dot_multi_bf16_avx2(const bf16_t* w, const bf16_t* const* x_ptrs, int m, int n,
                         float* outs, int out_stride) {
  constexpr int kTile = 512;
  alignas(32) float w_tile[kTile];
  __m256 acc[kMaxMultiTokens][4];
  float tail_acc[kMaxMultiTokens] = {};
  for (int t = 0; t < m; ++t) {
    acc[t][0] = _mm256_setzero_ps(); acc[t][1] = _mm256_setzero_ps();
    acc[t][2] = _mm256_setzero_ps(); acc[t][3] = _mm256_setzero_ps();
  }
  int i0 = 0;
  for (; i0 + 32 <= n; i0 += kTile) {
    const int len = std::min(kTile, (n - i0) & ~31);
    for (int j = 0; j < len; j += 32) {
      _mm_prefetch(reinterpret_cast<const char*>(w + i0 + j) + PF_AHEAD, _MM_HINT_NTA);
      for (int u = 0; u < 32; u += 8) {
        const __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i0 + j + u));
        _mm256_store_ps(w_tile + j + u,
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wi), 16)));
      }
    }
    int t = 0;
    for (; t + 2 <= m; t += 2) {
      const bf16_t* x0 = x_ptrs[t] + i0;
      const bf16_t* x1 = x_ptrs[t + 1] + i0;
      __m256 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      __m256 b0 = acc[t + 1][0], b1 = acc[t + 1][1], b2 = acc[t + 1][2], b3 = acc[t + 1][3];
      for (int j = 0; j < len; j += 32) {
        const __m256 w0 = _mm256_load_ps(w_tile + j +  0);
        const __m256 w1 = _mm256_load_ps(w_tile + j +  8);
        const __m256 w2 = _mm256_load_ps(w_tile + j + 16);
        const __m256 w3 = _mm256_load_ps(w_tile + j + 24);
        a0 = _mm256_fmadd_ps(w0, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j +  0))), 16)), a0);
        b0 = _mm256_fmadd_ps(w0, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + j +  0))), 16)), b0);
        a1 = _mm256_fmadd_ps(w1, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j +  8))), 16)), a1);
        b1 = _mm256_fmadd_ps(w1, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + j +  8))), 16)), b1);
        a2 = _mm256_fmadd_ps(w2, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j + 16))), 16)), a2);
        b2 = _mm256_fmadd_ps(w2, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + j + 16))), 16)), b2);
        a3 = _mm256_fmadd_ps(w3, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j + 24))), 16)), a3);
        b3 = _mm256_fmadd_ps(w3, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + j + 24))), 16)), b3);
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
      acc[t + 1][0] = b0; acc[t + 1][1] = b1; acc[t + 1][2] = b2; acc[t + 1][3] = b3;
    }
    for (; t < m; ++t) {
      const bf16_t* x0 = x_ptrs[t] + i0;
      __m256 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      for (int j = 0; j < len; j += 32) {
        a0 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + j +  0), _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j +  0))), 16)), a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + j +  8), _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j +  8))), 16)), a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + j + 16), _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j + 16))), 16)), a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + j + 24), _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + j + 24))), 16)), a3);
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
    }
    if (len < kTile) {
      i0 += len;
      break;
    }
  }
  for (; i0 < n; ++i0) {
    const float wf = bf16_to_f32(w[i0]);
    for (int t = 0; t < m; ++t) tail_acc[t] += wf * bf16_to_f32(x_ptrs[t][i0]);
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] =
        hsum256(_mm256_add_ps(_mm256_add_ps(acc[t][0], acc[t][1]), _mm256_add_ps(acc[t][2], acc[t][3]))) + tail_acc[t];
  }
}
#endif  // CPU_MOE_X86

dot_fn select_dot(IsaTier t) {
#if CPU_MOE_X86
#ifdef CPU_MOE_HAS_AVX512BF16
  if (t >= ISA_AVX512BF16) return dot_avx512bf16;
#endif
  if (t >= ISA_AVX512) return dot_avx512f;
  if (t >= ISA_AVX2) return dot_avx2;
  if (t >= ISA_SSE2) return dot_sse2;
#endif
  (void)t;
  return dot_scalar;
}

class Bf16Format final : public MoeFormat {
 public:
  Bf16Format(const MoeParams& p, const FormatArgs& a)
      : MoeFormat(p), isa_(pick_isa()), dot_(select_dot(isa_)), gate_up_(a.bank("gate_up")), down_(a.bank("down")) {}

  std::string isa_name() const override { return tier_name(isa_); }

  void gate_up(int layer, int e, int /*tok*/, int i0, int i1, const bf16_t* x, float w_in,
               bf16_t* g) const override {
    const bf16_t* w = static_cast<const bf16_t*>(tbl_at(gate_up_, layer)) + (size_t)e * (2 * p.I) * p.H;
    gated_rows(p, i0, i1, w_in, g, [&](int row) { return dot_(w + (size_t)row * p.H, x, p.H); });
  }

  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const bf16_t* w = static_cast<const bf16_t*>(tbl_at(down_, layer));
    for (int h = h0; h < h1; ++h)
      for (int j = 0; j < n; ++j)
        out[j * kRowBlock + h - h0] = dot_(w + ((size_t)routes[j].e * p.H + h) * p.I, routes[j].g, p.I);
  }

  void gate_up_multi(int layer, int e, const MultiTokRoute* items, int m, int i0, int i1) const override {
    if (m == 1) {
      gate_up(layer, e, items[0].tok, i0, i1, items[0].x, items[0].w_in, items[0].g_out);
      return;
    }
    const bf16_t* w = static_cast<const bf16_t*>(tbl_at(gate_up_, layer)) + (size_t)e * (2 * p.I) * p.H;
    const bool clamped = p.act == ACT_SWIGLUOAI || p.act == ACT_SWIGLU_CLAMP;
    const float up_bias = p.act == ACT_SWIGLUOAI ? 1.0f : 0.0f;
    const float lim = p.swiglu_limit, alpha = p.swiglu_alpha;
    const bf16_t* x_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) x_p[k] = items[k].x;
    for (int i = i0; i < i1; ++i) {
      const bf16_t* wg = w + (size_t)i * p.H;
      const bf16_t* wu = w + (size_t)(p.I + i) * p.H;
      float gates[kMaxMultiTokens], ups[kMaxMultiTokens];
      eval_multi_row(wg, x_p, m, p.H, gates, 1);
      eval_multi_row(wu, x_p, m, p.H, ups, 1);
      for (int j = 0; j < m; ++j) {
        float gate = gates[j] * items[j].w_in;
        float up   = ups[j]   * items[j].w_in;
        if (clamped) {
          if (gate > lim) gate = lim;
          if (up > lim) up = lim;
          else if (up < -lim) up = -lim;
          const float glu = gate / (1.0f + std::exp(-gate * alpha));
          items[j].g_out[i] = f32_to_bf16(glu * (up + up_bias));
        } else {
          items[j].g_out[i] = f32_to_bf16(act_apply(p.act, gate) * up);
        }
      }
    }
  }

  void down_expert_multi(int layer, int e, const MultiTokRoute* items, int m, int h0, int h1, float* out) const override {
    const bf16_t* w = static_cast<const bf16_t*>(tbl_at(down_, layer)) + (size_t)e * p.H * p.I;
    const bf16_t* x_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) x_p[k] = items[k].x;
    for (int h = h0; h < h1; ++h) {
      const bf16_t* wh = w + (size_t)h * p.I;
      eval_multi_row(wh, x_p, m, p.I, out + (h - h0), kRowBlock);
    }
  }

 private:
  void eval_multi_row(const bf16_t* w, const bf16_t* const* x_p, int m, int n,
                      float* outs, int out_stride) const {
    if (m == 1) {
      outs[0] = dot_(w, x_p[0], n);
      return;
    }
#if CPU_MOE_X86
    if (dot_ == dot_avx2) {
      if (m == 2) {
        dot2_bf16_avx2(w, x_p[0], x_p[1], n, outs[0], outs[out_stride]);
      } else {
        dot_multi_bf16_avx2(w, x_p, m, n, outs, out_stride);
      }
      return;
    }
    if (dot_ == dot_sse2) {
      if (m == 2) {
        dot2_bf16_sse2(w, x_p[0], x_p[1], n, outs[0], outs[out_stride]);
      } else {
        dot_multi_bf16_sse2(w, x_p, m, n, outs, out_stride);
      }
      return;
    }
#endif
    if (dot_ == dot_scalar) {
      dot_multi_bf16_scalar(w, x_p, m, n, outs, out_stride);
      return;
    }
    for (int j = 0; j < m; ++j) outs[j * out_stride] = dot_(w, x_p[j], n);
  }

  IsaTier isa_;
  dot_fn dot_;
  // bf16 rows: gate_up [E, 2I, H], down [E, H, I].
  const uint64_t* gate_up_;
  const uint64_t* down_;
};

}  // namespace

std::unique_ptr<MoeFormat> make_bf16_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<Bf16Format>(p, a);
}

}  // namespace freetoken::cpu_moe
