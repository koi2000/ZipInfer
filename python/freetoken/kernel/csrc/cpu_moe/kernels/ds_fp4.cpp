#include <vector>

#include "../format.h"

namespace freetoken::cpu_moe {
namespace {

// ----------------------- DeepSeek-V4 ds_fp4 (W4A8) ---------------------------
// Row-major e2m1 (2/byte, low nibble first) + e8m0 per-32 block scale, no global
// (w = E2M1[code] * 2^(e8m0-127)); activations are FP8-e4m3 round-tripped (per-128
// block, ue8m0 scale) before each GEMM. Matches kernel/triton/dsv4 (fused_moe +
// fp8_linear): silu(clamp(gate,max=lim)) * clamp(up,-lim,lim), router weight on the
// down output.

// Activations are pre-deinterleaved to fp32 (xe[m]=x[2m], xo[m]=x[2m+1]) once per
// token/route and reused across all output rows. This drops the hot dot to one
// vpmovzxbd + two vpermps per 32 weights (1.5 shuffle ops / 16 vs 4 for a bf16,
// dup-permute, per-element gather), so the row-major fp4 GEMV stops being port-5
// bound and approaches the bf16 memory-bandwidth ceiling.

using dsdot_fn = float (*)(const uint8_t*, const uint8_t*, const float*, const float*, int,
                           const float*, const float*);

float dot_dsfp4_scalar(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  float acc0 = 0.0f, acc1 = 0.0f;
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) __builtin_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, 0, 3);
    const float sc = e8m0[scale[b]];
    const uint8_t* pk = packed + (size_t)b * 16;  // 16 bytes = 32 codes
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < 16; j += 2) {
      const uint8_t b0 = pk[j], b1 = pk[j + 1];
      s0 += e2m1[b0 & 0xF] * xeb[j];
      s1 += e2m1[b0 >> 4]  * xob[j];
      s2 += e2m1[b1 & 0xF] * xeb[j + 1];
      s3 += e2m1[b1 >> 4]  * xob[j + 1];
    }
    const float prod = sc * ((s0 + s1) + (s2 + s3));
    if (b & 1) acc1 += prod;
    else acc0 += prod;
  }
  return acc0 + acc1;
}

void dot_multi_dsfp4_scalar(const uint8_t* packed, const uint8_t* scale,
                            const float* const* xe_ptrs, const float* const* xo_ptrs,
                            int m, int K, const float* e2m1, const float* e8m0,
                            float* outs, int out_stride) {
  float acc[kMaxMultiTokens] = {};
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) __builtin_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, 0, 0);
    const float sc = e8m0[scale[b]];
    const uint8_t* pk = packed + (size_t)b * 16;
    float vlo[16], vhi[16];
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = pk[j];
      vlo[j] = e2m1[byte & 0xF];
      vhi[j] = e2m1[byte >> 4];
    }
    const size_t off = (size_t)b * 16;
    for (int t = 0; t < m; ++t) {
      const float* xeb = xe_ptrs[t] + off;
      const float* xob = xo_ptrs[t] + off;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      for (int j = 0; j < 16; j += 2) {
        s0 += vlo[j]     * xeb[j];
        s1 += vhi[j]     * xob[j];
        s2 += vlo[j + 1] * xeb[j + 1];
        s3 += vhi[j + 1] * xob[j + 1];
      }
      acc[t] += sc * ((s0 + s1) + (s2 + s3));
    }
  }
  for (int t = 0; t < m; ++t) outs[t * out_stride] = acc[t];
}

#if CPU_MOE_X86
// One 32-block: 16 bytes -> 16 low + 16 high nibble values via two vpermps, times
// the pre-split even/odd fp32 activations, folded by the per-32 e8m0 scale.
CPU_MOE_TARGET("avx512f")
inline __m512 dsfp4_blk(const uint8_t* pk, const float* xeb, const float* xob, __m512 lut,
                        __m512i loma, float sc) {
  __m512i wi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pk)));
  __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
  __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
  __m512 prod = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(xeb), _mm512_mul_ps(vhi, _mm512_loadu_ps(xob)));
  return _mm512_mul_ps(prod, _mm512_set1_ps(sc));
}

CPU_MOE_TARGET("avx512f")
float dot_dsfp4_avx512(const uint8_t* packed, const uint8_t* scale, const float* xe,
                       const float* xo, int K, const float* e2m1, const float* e8m0) {
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  const int nb = K / 32;  // 16 packed bytes + one e8m0 scale per block
  int b = 0;
  for (; b + 2 <= nb; b += 2) {  // two independent accumulators hide FMA latency
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
    acc1 = _mm512_add_ps(acc1, dsfp4_blk(packed + (size_t)(b + 1) * 16, xe + (size_t)(b + 1) * 16,
                                         xo + (size_t)(b + 1) * 16, lut, loma, e8m0[scale[b + 1]]));
  }
  for (; b < nb; ++b)
    acc0 = _mm512_add_ps(acc0, dsfp4_blk(packed + (size_t)b * 16, xe + (size_t)b * 16,
                                         xo + (size_t)b * 16, lut, loma, e8m0[scale[b]]));
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// AVX2: a 32-K block is 16 bytes -> two 8-lane halves (8 even + 8 odd each).
CPU_MOE_TARGET("avx2,fma")
inline __m256 dsfp4_half_avx2(const uint8_t* pk, const float* xeb, const float* xob, __m256 mag8) {
  __m256i wi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk)));
  __m256 vlo = e2m1_decode8(_mm256_and_si256(wi, _mm256_set1_epi32(0xF)), mag8);
  __m256 vhi = e2m1_decode8(_mm256_srli_epi32(wi, 4), mag8);
  return _mm256_fmadd_ps(vlo, _mm256_loadu_ps(xeb), _mm256_mul_ps(vhi, _mm256_loadu_ps(xob)));
}

CPU_MOE_TARGET("avx2,fma")
float dot_dsfp4_avx2(const uint8_t* packed, const uint8_t* scale, const float* xe,
                     const float* xo, int K, const float* e2m1, const float* e8m0) {
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    const uint8_t* pk = packed + (size_t)b * 16;
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    const __m256 sc = _mm256_set1_ps(e8m0[scale[b]]);
    acc0 = _mm256_fmadd_ps(dsfp4_half_avx2(pk, xeb, xob, mag8), sc, acc0);
    acc1 = _mm256_fmadd_ps(dsfp4_half_avx2(pk + 8, xeb + 8, xob + 8, mag8), sc, acc1);
  }
  return hsum256(_mm256_add_ps(acc0, acc1));
}

// Simultaneous gate + up row dot for M=1: loads xe/xo once and keeps 4 independent FMA chains (0 ULP diff!).
CPU_MOE_TARGET("avx2,fma")
void dot_pair_dsfp4_avx2(const uint8_t* pk_g, const uint8_t* sc_g,
                         const uint8_t* pk_u, const uint8_t* sc_u,
                         const float* xe, const float* xo, int K,
                         const float* e2m1, const float* e8m0,
                         float& out_g, float& out_u) {
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
  __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) {
      _mm_prefetch(reinterpret_cast<const char*>(pk_g + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pk_u + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    }
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    const __m256 sg = _mm256_set1_ps(e8m0[sc_g[b]]);
    const __m256 su = _mm256_set1_ps(e8m0[sc_u[b]]);
    g0 = _mm256_fmadd_ps(dsfp4_half_avx2(pk_g + (size_t)b * 16,     xeb,     xob,     mag8), sg, g0);
    g1 = _mm256_fmadd_ps(dsfp4_half_avx2(pk_g + (size_t)b * 16 + 8, xeb + 8, xob + 8, mag8), sg, g1);
    u0 = _mm256_fmadd_ps(dsfp4_half_avx2(pk_u + (size_t)b * 16,     xeb,     xob,     mag8), su, u0);
    u1 = _mm256_fmadd_ps(dsfp4_half_avx2(pk_u + (size_t)b * 16 + 8, xeb + 8, xob + 8, mag8), su, u1);
  }
  out_g = hsum256(_mm256_add_ps(g0, g1));
  out_u = hsum256(_mm256_add_ps(u0, u1));
}

// Multi-token (m >= 2) single-unpack AVX2 ds_fp4 dot: decodes each 16B FP4 block ONCE into registers
// and accumulates across all m tokens with exact (acc0 + acc1) reduction (0 ULP diff!).
CPU_MOE_TARGET("avx2,fma")
void dot_multi_dsfp4_avx2(const uint8_t* packed, const uint8_t* scale,
                          const float* const* xe_ptrs, const float* const* xo_ptrs,
                          int m, int K, const float* e2m1, const float* e8m0,
                          float* outs, int out_stride) {
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  __m256 acc0[kMaxMultiTokens], acc1[kMaxMultiTokens];
  for (int t = 0; t < m; ++t) {
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    const uint8_t* pk = packed + (size_t)b * 16;
    const __m256 sc = _mm256_set1_ps(e8m0[scale[b]]);
    const __m256i wi0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk)));
    const __m256 vlo0 = e2m1_decode8(_mm256_and_si256(wi0, _mm256_set1_epi32(0xF)), mag8);
    const __m256 vhi0 = e2m1_decode8(_mm256_srli_epi32(wi0, 4), mag8);
    const __m256i wi1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk + 8)));
    const __m256 vlo1 = e2m1_decode8(_mm256_and_si256(wi1, _mm256_set1_epi32(0xF)), mag8);
    const __m256 vhi1 = e2m1_decode8(_mm256_srli_epi32(wi1, 4), mag8);
    const size_t off = (size_t)b * 16;
    for (int t = 0; t < m; ++t) {
      const float* xeb = xe_ptrs[t] + off;
      const float* xob = xo_ptrs[t] + off;
      const __m256 p0 = _mm256_fmadd_ps(vlo0, _mm256_loadu_ps(xeb),     _mm256_mul_ps(vhi0, _mm256_loadu_ps(xob)));
      const __m256 p1 = _mm256_fmadd_ps(vlo1, _mm256_loadu_ps(xeb + 8), _mm256_mul_ps(vhi1, _mm256_loadu_ps(xob + 8)));
      acc0[t] = _mm256_fmadd_ps(p0, sc, acc0[t]);
      acc1[t] = _mm256_fmadd_ps(p1, sc, acc1[t]);
    }
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] = hsum256(_mm256_add_ps(acc0[t], acc1[t]));
  }
}

// ---------------- Pure SSE2 ds_fp4 kernels (16-bit BF16 E2M1 decode, zero SSSE3/SSE4/AVX) ----------------
CPU_MOE_TARGET("sse2")
static inline __m128 dsfp4_half_sse2(const uint8_t* pk, const float* xeb, const float* xob,
                                     __m128i zero, __m128i m16_f) {
  const __m128i raw16 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk)), zero);
  const __m128i blo = e2m1_decode8_bf16_sse2(_mm_and_si128(raw16, m16_f));
  const __m128i bhi = e2m1_decode8_bf16_sse2(_mm_srli_epi16(raw16, 4));
  const __m128 p0 = _mm_add_ps(
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo)), _mm_loadu_ps(xeb)),
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi)), _mm_loadu_ps(xob)));
  const __m128 p1 = _mm_add_ps(
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo)), _mm_loadu_ps(xeb + 4)),
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi)), _mm_loadu_ps(xob + 4)));
  return _mm_add_ps(p0, p1);
}

CPU_MOE_TARGET("sse2")
float dot_dsfp4_sse2(const uint8_t* packed, const uint8_t* scale, const float* xe,
                     const float* xo, int K, const float* /*e2m1*/, const float* e8m0) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m16_f = _mm_set1_epi16(0x000F);
  __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    const uint8_t* pk = packed + (size_t)b * 16;
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    const __m128 sc = _mm_set1_ps(e8m0[scale[b]]);
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(dsfp4_half_sse2(pk,     xeb,     xob,     zero, m16_f), sc));
    acc1 = _mm_add_ps(acc1, _mm_mul_ps(dsfp4_half_sse2(pk + 8, xeb + 8, xob + 8, zero, m16_f), sc));
  }
  return hsum128(_mm_add_ps(acc0, acc1));
}

CPU_MOE_TARGET("sse2")
void dot_pair_dsfp4_sse2(const uint8_t* pk_g, const uint8_t* sc_g,
                         const uint8_t* pk_u, const uint8_t* sc_u,
                         const float* xe, const float* xo, int K,
                         const float* /*e2m1*/, const float* e8m0,
                         float& out_g, float& out_u) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m16_f = _mm_set1_epi16(0x000F);
  __m128 g0 = _mm_setzero_ps(), g1 = _mm_setzero_ps();
  __m128 u0 = _mm_setzero_ps(), u1 = _mm_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) {
      _mm_prefetch(reinterpret_cast<const char*>(pk_g + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pk_u + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    }
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    const __m128 sg = _mm_set1_ps(e8m0[sc_g[b]]);
    const __m128 su = _mm_set1_ps(e8m0[sc_u[b]]);
    g0 = _mm_add_ps(g0, _mm_mul_ps(dsfp4_half_sse2(pk_g + (size_t)b * 16,     xeb,     xob,     zero, m16_f), sg));
    g1 = _mm_add_ps(g1, _mm_mul_ps(dsfp4_half_sse2(pk_g + (size_t)b * 16 + 8, xeb + 8, xob + 8, zero, m16_f), sg));
    u0 = _mm_add_ps(u0, _mm_mul_ps(dsfp4_half_sse2(pk_u + (size_t)b * 16,     xeb,     xob,     zero, m16_f), su));
    u1 = _mm_add_ps(u1, _mm_mul_ps(dsfp4_half_sse2(pk_u + (size_t)b * 16 + 8, xeb + 8, xob + 8, zero, m16_f), su));
  }
  out_g = hsum128(_mm_add_ps(g0, g1));
  out_u = hsum128(_mm_add_ps(u0, u1));
}

CPU_MOE_TARGET("sse2")
void dot_multi_dsfp4_sse2(const uint8_t* packed, const uint8_t* scale,
                          const float* const* xe_ptrs, const float* const* xo_ptrs,
                          int m, int K, const float* /*e2m1*/, const float* e8m0,
                          float* outs, int out_stride) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m16_f = _mm_set1_epi16(0x000F);
  __m128 acc0[kMaxMultiTokens], acc1[kMaxMultiTokens];
  for (int t = 0; t < m; ++t) { acc0[t] = _mm_setzero_ps(); acc1[t] = _mm_setzero_ps(); }
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + (size_t)b * 16));
    const __m128i r0 = _mm_unpacklo_epi8(raw16, zero);
    const __m128i r1 = _mm_unpackhi_epi8(raw16, zero);
    const __m128i blo0 = e2m1_decode8_bf16_sse2(_mm_and_si128(r0, m16_f));
    const __m128i bhi0 = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r0, 4));
    const __m128i blo1 = e2m1_decode8_bf16_sse2(_mm_and_si128(r1, m16_f));
    const __m128i bhi1 = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r1, 4));
    const __m128 vlo0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo0));
    const __m128 vlo1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo0));
    const __m128 vhi0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi0));
    const __m128 vhi1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi0));
    const __m128 vlo2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo1));
    const __m128 vlo3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo1));
    const __m128 vhi2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi1));
    const __m128 vhi3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi1));
    const __m128 sc = _mm_set1_ps(e8m0[scale[b]]);
    const size_t off = (size_t)b * 16;
    for (int t = 0; t < m; ++t) {
      const float* xeb = xe_ptrs[t] + off;
      const float* xob = xo_ptrs[t] + off;
      const __m128 p0 = _mm_add_ps(
          _mm_add_ps(_mm_mul_ps(vlo0, _mm_loadu_ps(xeb +  0)), _mm_mul_ps(vhi0, _mm_loadu_ps(xob +  0))),
          _mm_add_ps(_mm_mul_ps(vlo1, _mm_loadu_ps(xeb +  4)), _mm_mul_ps(vhi1, _mm_loadu_ps(xob +  4))));
      const __m128 p1 = _mm_add_ps(
          _mm_add_ps(_mm_mul_ps(vlo2, _mm_loadu_ps(xeb +  8)), _mm_mul_ps(vhi2, _mm_loadu_ps(xob +  8))),
          _mm_add_ps(_mm_mul_ps(vlo3, _mm_loadu_ps(xeb + 12)), _mm_mul_ps(vhi3, _mm_loadu_ps(xob + 12))));
      acc0[t] = _mm_add_ps(acc0[t], _mm_mul_ps(p0, sc));
      acc1[t] = _mm_add_ps(acc1[t], _mm_mul_ps(p1, sc));
    }
  }
  for (int t = 0; t < m; ++t) outs[t * out_stride] = hsum128(_mm_add_ps(acc0[t], acc1[t]));
}

// ---------------- SSSE3 + SSE4.1 + SSE4.2 ds_fp4 kernels (direct BF16 pshufb, zero cvtdq2ps / zero AVX) ----------------
// Exact BF16 low/high bytes for all 16 E2M1 codes (0..15): 0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives.
alignas(16) const uint8_t kDsE2M1BfLo[16] = {
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
};
alignas(16) const uint8_t kDsE2M1BfHi[16] = {
    0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
    0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0,
};

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline float hsum128_ds_sse42(__m128 v) {
  v = _mm_add_ps(v, _mm_movehl_ps(v, v));
  v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55));
  return _mm_cvtss_f32(v);
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline void dsfp4_blk_sse42(const uint8_t* pk, const float* xeb, const float* xob,
                                   __m128i lut_lo, __m128i lut_hi, __m128i m4, __m128i zero, __m128 sc,
                                   __m128& acc0, __m128& acc1) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pk));
  const __m128i lo_nib = _mm_and_si128(raw, m4);
  const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
  const __m128i lo_bflo = _mm_shuffle_epi8(lut_lo, lo_nib);
  const __m128i lo_bfhi = _mm_shuffle_epi8(lut_hi, lo_nib);
  const __m128i hi_bflo = _mm_shuffle_epi8(lut_lo, hi_nib);
  const __m128i hi_bfhi = _mm_shuffle_epi8(lut_hi, hi_nib);
  const __m128i lo_bf0 = _mm_unpacklo_epi8(lo_bflo, lo_bfhi);
  const __m128i lo_bf1 = _mm_unpackhi_epi8(lo_bflo, lo_bfhi);
  const __m128i hi_bf0 = _mm_unpacklo_epi8(hi_bflo, hi_bfhi);
  const __m128i hi_bf1 = _mm_unpackhi_epi8(hi_bflo, hi_bfhi);
  const __m128 p0 = _mm_add_ps(
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, lo_bf0)), _mm_loadu_ps(xeb + 0)),
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, hi_bf0)), _mm_loadu_ps(xob + 0)));
  const __m128 p1 = _mm_add_ps(
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, lo_bf0)), _mm_loadu_ps(xeb + 4)),
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, hi_bf0)), _mm_loadu_ps(xob + 4)));
  const __m128 p2 = _mm_add_ps(
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, lo_bf1)), _mm_loadu_ps(xeb + 8)),
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, hi_bf1)), _mm_loadu_ps(xob + 8)));
  const __m128 p3 = _mm_add_ps(
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, lo_bf1)), _mm_loadu_ps(xeb + 12)),
      _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, hi_bf1)), _mm_loadu_ps(xob + 12)));
  acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_add_ps(p0, p1), sc));
  acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_add_ps(p2, p3), sc));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
float dot_dsfp4_sse42(const uint8_t* packed, const uint8_t* scale, const float* xe,
                      const float* xo, int K, const float* /*e2m1*/, const float* e8m0) {
  const __m128i lut_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kDsE2M1BfLo));
  const __m128i lut_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kDsE2M1BfHi));
  const __m128i m4 = _mm_set1_epi8(0x0F);
  const __m128i zero = _mm_setzero_si128();
  __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    dsfp4_blk_sse42(packed + (size_t)b * 16, xe + (size_t)b * 16, xo + (size_t)b * 16,
                    lut_lo, lut_hi, m4, zero, _mm_set1_ps(e8m0[scale[b]]), acc0, acc1);
  }
  return hsum128_ds_sse42(_mm_add_ps(acc0, acc1));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void dot_pair_dsfp4_sse42(const uint8_t* pk_g, const uint8_t* sc_g,
                          const uint8_t* pk_u, const uint8_t* sc_u,
                          const float* xe, const float* xo, int K,
                          const float* /*e2m1*/, const float* e8m0,
                          float& out_g, float& out_u) {
  const __m128i lut_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kDsE2M1BfLo));
  const __m128i lut_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kDsE2M1BfHi));
  const __m128i m4 = _mm_set1_epi8(0x0F);
  const __m128i zero = _mm_setzero_si128();
  __m128 g0 = _mm_setzero_ps(), g1 = _mm_setzero_ps();
  __m128 u0 = _mm_setzero_ps(), u1 = _mm_setzero_ps();
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) {
      _mm_prefetch(reinterpret_cast<const char*>(pk_g + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(pk_u + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    }
    const float* xeb = xe + (size_t)b * 16;
    const float* xob = xo + (size_t)b * 16;
    dsfp4_blk_sse42(pk_g + (size_t)b * 16, xeb, xob, lut_lo, lut_hi, m4, zero, _mm_set1_ps(e8m0[sc_g[b]]), g0, g1);
    dsfp4_blk_sse42(pk_u + (size_t)b * 16, xeb, xob, lut_lo, lut_hi, m4, zero, _mm_set1_ps(e8m0[sc_u[b]]), u0, u1);
  }
  out_g = hsum128_ds_sse42(_mm_add_ps(g0, g1));
  out_u = hsum128_ds_sse42(_mm_add_ps(u0, u1));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void dot_multi_dsfp4_sse42(const uint8_t* packed, const uint8_t* scale,
                           const float* const* xe_ptrs, const float* const* xo_ptrs,
                           int m, int K, const float* /*e2m1*/, const float* e8m0,
                           float* outs, int out_stride) {
  const __m128i lut_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kDsE2M1BfLo));
  const __m128i lut_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kDsE2M1BfHi));
  const __m128i m4 = _mm_set1_epi8(0x0F);
  const __m128i zero = _mm_setzero_si128();
  __m128 acc0[kMaxMultiTokens], acc1[kMaxMultiTokens];
  for (int t = 0; t < m; ++t) { acc0[t] = _mm_setzero_ps(); acc1[t] = _mm_setzero_ps(); }
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(packed + (size_t)b * 16) + PF_AHEAD, _MM_HINT_T0);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + (size_t)b * 16));
    const __m128i lo_nib = _mm_and_si128(raw, m4);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
    const __m128i lo_bflo = _mm_shuffle_epi8(lut_lo, lo_nib);
    const __m128i lo_bfhi = _mm_shuffle_epi8(lut_hi, lo_nib);
    const __m128i hi_bflo = _mm_shuffle_epi8(lut_lo, hi_nib);
    const __m128i hi_bfhi = _mm_shuffle_epi8(lut_hi, hi_nib);
    const __m128i lo_bf0 = _mm_unpacklo_epi8(lo_bflo, lo_bfhi);
    const __m128i hi_bf0 = _mm_unpacklo_epi8(hi_bflo, hi_bfhi);
    const __m128 sc = _mm_set1_ps(e8m0[scale[b]]);
    const size_t off = (size_t)b * 16;
    // Process first 16 weights (4 live XMM weight regs -> zero register spills!)
    {
      const __m128 vlo0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, lo_bf0));
      const __m128 vlo1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, lo_bf0));
      const __m128 vhi0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, hi_bf0));
      const __m128 vhi1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, hi_bf0));
      for (int t = 0; t < m; ++t) {
        const float* xeb = xe_ptrs[t] + off;
        const float* xob = xo_ptrs[t] + off;
        const __m128 p0 = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(vlo0, _mm_loadu_ps(xeb + 0)), _mm_mul_ps(vhi0, _mm_loadu_ps(xob + 0))),
            _mm_add_ps(_mm_mul_ps(vlo1, _mm_loadu_ps(xeb + 4)), _mm_mul_ps(vhi1, _mm_loadu_ps(xob + 4))));
        acc0[t] = _mm_add_ps(acc0[t], _mm_mul_ps(p0, sc));
      }
    }
    // Process second 16 weights (4 live XMM weight regs -> zero register spills!)
    {
      const __m128i lo_bf1 = _mm_unpackhi_epi8(lo_bflo, lo_bfhi);
      const __m128i hi_bf1 = _mm_unpackhi_epi8(hi_bflo, hi_bfhi);
      const __m128 vlo2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, lo_bf1));
      const __m128 vlo3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, lo_bf1));
      const __m128 vhi2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, hi_bf1));
      const __m128 vhi3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, hi_bf1));
      for (int t = 0; t < m; ++t) {
        const float* xeb = xe_ptrs[t] + off + 8;
        const float* xob = xo_ptrs[t] + off + 8;
        const __m128 p1 = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(vlo2, _mm_loadu_ps(xeb + 0)), _mm_mul_ps(vhi2, _mm_loadu_ps(xob + 0))),
            _mm_add_ps(_mm_mul_ps(vlo3, _mm_loadu_ps(xeb + 4)), _mm_mul_ps(vhi3, _mm_loadu_ps(xob + 4))));
        acc1[t] = _mm_add_ps(acc1[t], _mm_mul_ps(p1, sc));
      }
    }
  }
  for (int t = 0; t < m; ++t) outs[t * out_stride] = hsum128_ds_sse42(_mm_add_ps(acc0[t], acc1[t]));
}
#endif

dsdot_fn select_dsdot(IsaTier t) {
#if CPU_MOE_X86
  if (t >= ISA_AVX512) return dot_dsfp4_avx512;
  if (t >= ISA_AVX2) return dot_dsfp4_avx2;
  if (t >= ISA_SSE42) return dot_dsfp4_sse42;
  if (t >= ISA_SSE2) return dot_dsfp4_sse2;
#endif
  (void)t;
  return dot_dsfp4_scalar;
}

// Round a clamped |x|<=448 to nearest float8-e4m3 (RNE), back to fp32.
// Fast IEEE-754 integer bit-rounding (0-ULP verified identical to frexp+ldexp+nearbyint across 137M floats!).
inline float e4m3_round(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  const uint32_t sign_u = u & 0x80000000u;
  const uint32_t abs_u  = u & 0x7FFFFFFFu;
  if (abs_u == 0u) return 0.0f;
  if (abs_u >= 0x43E00000u) {
    uint32_t out = sign_u | 0x43E00000u;
    float res; std::memcpy(&res, &out, 4); return res;
  }
  if (abs_u >= 0x3C800000u) {
    const uint32_t bias = 0x7FFFFu + ((abs_u >> 20) & 1u);
    uint32_t rnd = (abs_u + bias) & ~0xFFFFFu;
    if (rnd > 0x43E00000u) rnd = 0x43E00000u;
    uint32_t out = sign_u | rnd;
    float res; std::memcpy(&res, &out, 4); return res;
  }
#if CPU_MOE_X86
  float a; std::memcpy(&a, &abs_u, 4);
  const int32_t qi = _mm_cvtss_si32(_mm_set_ss(a * 512.0f));
  float r = static_cast<float>(qi) * (1.0f / 512.0f);
#else
  float a; std::memcpy(&a, &abs_u, 4);
  float r = std::nearbyint(a * 512.0f) * (1.0f / 512.0f);
#endif
  uint32_t ru; std::memcpy(&ru, &r, 4);
  ru = (ru & 0x7FFFFFFFu) | sign_u;
  std::memcpy(&r, &ru, 4);
  return r;
}

// IEEE ceil(log2(v)) for v>0 (matches dsv4 _log2_ceil / fast_round_scale).
inline int ceil_log2_pos(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  const int exp = (int)((bits >> 23) & 0xFF);
  const int man = (int)(bits & 0x7FFFFF);
  return exp - 127 + (man != 0 ? 1 : 0);
}

// DeepSeek-V4 / V4.1 activation FP8 round-trip (bf16 in/out): per `block` (the checkpoint's
// fp8 block: 128 on V4, 32 on V4.1), s = 2^ceil(log2(max(|x|,1e-4)/448));
// y = round_e4m3(clamp(x/s,+-448)) * s.
void fp8_roundtrip_bf16(const bf16_t* src, bf16_t* dst, int K, int block) {
  for (int b0 = 0; b0 < K; b0 += block) {
    const int b1 = std::min(K, b0 + block);
    float amax = 1e-4f;
    for (int i = b0; i < b1; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(src[i])));
    const float s = std::ldexp(1.0f, ceil_log2_pos(amax * (1.0f / 448.0f)));
    const float inv_s = 1.0f / s;
    for (int i = b0; i < b1; ++i) {
      float q = bf16_to_f32(src[i]) * inv_s;
      q = std::min(448.0f, std::max(-448.0f, q));
      dst[i] = f32_to_bf16(e4m3_round(q) * s);
    }
  }
}

class DsFp4Format final : public MoeFormat {
 public:
  DsFp4Format(const MoeParams& p, const FormatArgs& a)
      : MoeFormat(p), isa_(pick_isa()), dot_(select_dsdot(isa_)) {
    gate_up_ = a.bank("gate_up");
    gu_scale_ = a.bank("gate_up_scale");
    down_ = a.bank("down");
    dn_scale_ = a.bank("down_scale");
    act_block_ = static_cast<int>(a.option("act_block"));
    input_prequant_ = a.option("input_prequant", 0) != 0;
    const size_t tokens = p.max_tokens, routes = (size_t)p.max_tokens * p.top_k;
    xq_.resize(tokens * p.H);
    xe_.resize(tokens * (p.H / 2));
    xo_.resize(tokens * (p.H / 2));
    ge_.resize(routes * (p.I / 2));
    go_.resize(routes * (p.I / 2));
    for (int i = 0; i < 16; ++i) e2m1_lut_[i] = kE2M1[i];
    for (int i = 0; i < 256; ++i) e8m0_lut_[i] = std::ldexp(1.0f, std::min(i, 254) - 127);
  }

  std::string isa_name() const override { return tier_name(isa_); }


  // DSV4 FP8-round-trips the input before the gate_up GEMV, unless the GPU already did.
  void prep_input(int tok, const bf16_t* x) override {
    const bf16_t* src = x;
    if (!input_prequant_) {
      bf16_t* xq = xq_.data() + (size_t)tok * p.H;
      fp8_roundtrip_bf16(x, xq, p.H, act_block_);
      src = xq;
    }
    deinterleave_bf16_f32(src, xe_.data() + (size_t)tok * (p.H / 2), xo_.data() + (size_t)tok * (p.H / 2), p.H, isa_);
  }

  bool preps_inter() const override { return true; }

  void prep_inter(int64_t r, bf16_t* g) override {
    fp8_roundtrip_bf16(g, g, p.I, act_block_);
    deinterleave_bf16_f32(g, ge_.data() + (size_t)r * (p.I / 2), go_.data() + (size_t)r * (p.I / 2), p.I, isa_);
  }

  void gate_up(int layer, int e, int tok, int i0, int i1, const bf16_t* /*x*/, float /*w_in*/,
               bf16_t* g) const override {
    const int H = p.H, I = p.I;
    const uint8_t* gu_packed_l = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const uint8_t* gu_scale_l = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer));
    const int N2 = 2 * I, Hh = H / 2, Hs = H / 32;
    const float* xe = xe_.data() + (size_t)tok * (H / 2);
    const float* xo = xo_.data() + (size_t)tok * (H / 2);
    const uint8_t* gp = gu_packed_l + (size_t)e * N2 * Hh;
    const uint8_t* gs = gu_scale_l + (size_t)e * N2 * Hs;
    const float lim = p.swiglu_limit;
    for (int i = i0; i < i1; ++i) {
      float g_raw, u_raw;
      eval_pair_row(gp + (size_t)i * Hh, gs + (size_t)i * Hs,
                    gp + (size_t)(I + i) * Hh, gs + (size_t)(I + i) * Hs,
                    xe, xo, H, g_raw, u_raw);
      // gate_up is stored bf16 by the reference GEMV before swiglu; round to match.
      float gate = bf16_to_f32(f32_to_bf16(g_raw));
      float up = bf16_to_f32(f32_to_bf16(u_raw));
      if (lim > 0.0f) {
        if (gate > lim) gate = lim;
        if (up > lim) up = lim;
        else if (up < -lim) up = -lim;
      }
      const float glu = gate / (1.0f + std::exp(-gate));  // silu(gate)
      g[i] = f32_to_bf16(glu * up);
    }
  }

  void gate_up_multi(int layer, int e, const MultiTokRoute* items, int m, int i0, int i1) const override {
    if (m == 1) {
      gate_up(layer, e, items[0].tok, i0, i1, items[0].x, items[0].w_in, items[0].g_out);
      return;
    }
    const int H = p.H, I = p.I, N2 = 2 * I, Hh = H / 2, Hs = H / 32;
    const uint8_t* gp = static_cast<const uint8_t*>(tbl_at(gate_up_, layer)) + (size_t)e * N2 * Hh;
    const uint8_t* gs = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer)) + (size_t)e * N2 * Hs;
    const float lim = p.swiglu_limit;
    const float* xe_p[kMaxMultiTokens];
    const float* xo_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) {
      xe_p[k] = xe_.data() + (size_t)items[k].tok * Hh;
      xo_p[k] = xo_.data() + (size_t)items[k].tok * Hh;
    }
    for (int i = i0; i < i1; ++i) {
      float gates[kMaxMultiTokens], ups[kMaxMultiTokens];
      eval_multi_row(gp + (size_t)i * Hh, gs + (size_t)i * Hs, xe_p, xo_p, m, H, gates, 1);
      eval_multi_row(gp + (size_t)(I + i) * Hh, gs + (size_t)(I + i) * Hs, xe_p, xo_p, m, H, ups, 1);
      for (int k = 0; k < m; ++k) {
        float gate = bf16_to_f32(f32_to_bf16(gates[k]));
        float up   = bf16_to_f32(f32_to_bf16(ups[k]));
        if (lim > 0.0f) {
          if (gate > lim) gate = lim;
          if (up > lim) up = lim;
          else if (up < -lim) up = -lim;
        }
        const float glu = gate / (1.0f + std::exp(-gate));
        items[k].g_out[i] = f32_to_bf16(glu * up);
      }
    }
  }

  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const int H = p.H, I = p.I, Ih = I / 2, Is = I / 32;
    const uint8_t* dn_packed_l = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const uint8_t* dn_scale_l = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer));
    for (int h = h0; h < h1; ++h) {
      for (int j = 0; j < n; ++j) {
        const size_t e = (size_t)routes[j].e, r = (size_t)routes[j].r;
        const uint8_t* dp = dn_packed_l + e * (size_t)H * Ih + (size_t)h * Ih;
        const uint8_t* ds = dn_scale_l + e * (size_t)H * Is + (size_t)h * Is;
        out[j * kRowBlock + h - h0] = dot_(dp, ds, ge_.data() + r * Ih, go_.data() + r * Ih, I, e2m1_lut_, e8m0_lut_);
      }
    }
  }

  void down_expert_multi(int layer, int e, const MultiTokRoute* items, int m, int h0, int h1, float* out) const override {
    const int H = p.H, I = p.I, Ih = I / 2, Is = I / 32;
    const uint8_t* dp_base = static_cast<const uint8_t*>(tbl_at(down_, layer)) + (size_t)e * H * Ih;
    const uint8_t* ds_base = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer)) + (size_t)e * H * Is;
    const float* ge_p[kMaxMultiTokens];
    const float* go_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) {
      ge_p[k] = ge_.data() + (size_t)items[k].r * Ih;
      go_p[k] = go_.data() + (size_t)items[k].r * Ih;
    }
    for (int h = h0; h < h1; ++h) {
      const uint8_t* dp = dp_base + (size_t)h * Ih;
      const uint8_t* ds = ds_base + (size_t)h * Is;
      if (m >= 2) {
        eval_multi_row(dp, ds, ge_p, go_p, m, I, out + (h - h0), kRowBlock);
      } else {
        out[h - h0] = dot_(dp, ds, ge_p[0], go_p[0], I, e2m1_lut_, e8m0_lut_);
      }
    }
  }

  // The reference rounds each route's weighted down output to bf16 before the fp32 sum over routes.
  bool rounds_routes() const override { return true; }

 private:
  void eval_pair_row(const uint8_t* pk_g, const uint8_t* sc_g,
                     const uint8_t* pk_u, const uint8_t* sc_u,
                     const float* xe, const float* xo, int K,
                     float& out_g, float& out_u) const {
#if CPU_MOE_X86
    if (dot_ == dot_dsfp4_avx2) {
      dot_pair_dsfp4_avx2(pk_g, sc_g, pk_u, sc_u, xe, xo, K, e2m1_lut_, e8m0_lut_, out_g, out_u);
      return;
    }
    if (dot_ == dot_dsfp4_sse42) {
      dot_pair_dsfp4_sse42(pk_g, sc_g, pk_u, sc_u, xe, xo, K, e2m1_lut_, e8m0_lut_, out_g, out_u);
      return;
    }
    if (dot_ == dot_dsfp4_sse2) {
      dot_pair_dsfp4_sse2(pk_g, sc_g, pk_u, sc_u, xe, xo, K, e2m1_lut_, e8m0_lut_, out_g, out_u);
      return;
    }
#endif
    out_g = dot_(pk_g, sc_g, xe, xo, K, e2m1_lut_, e8m0_lut_);
    out_u = dot_(pk_u, sc_u, xe, xo, K, e2m1_lut_, e8m0_lut_);
  }

  void eval_multi_row(const uint8_t* pk, const uint8_t* sc,
                      const float* const* xe_p, const float* const* xo_p,
                      int m, int K, float* outs, int out_stride) const {
#if CPU_MOE_X86
    if (dot_ == dot_dsfp4_avx2) {
      dot_multi_dsfp4_avx2(pk, sc, xe_p, xo_p, m, K, e2m1_lut_, e8m0_lut_, outs, out_stride);
      return;
    }
    if (dot_ == dot_dsfp4_sse42) {
      dot_multi_dsfp4_sse42(pk, sc, xe_p, xo_p, m, K, e2m1_lut_, e8m0_lut_, outs, out_stride);
      return;
    }
    if (dot_ == dot_dsfp4_sse2) {
      dot_multi_dsfp4_sse2(pk, sc, xe_p, xo_p, m, K, e2m1_lut_, e8m0_lut_, outs, out_stride);
      return;
    }
#endif
    if (dot_ == dot_dsfp4_scalar) {
      dot_multi_dsfp4_scalar(pk, sc, xe_p, xo_p, m, K, e2m1_lut_, e8m0_lut_, outs, out_stride);
      return;
    }
    for (int k = 0; k < m; ++k) outs[k * out_stride] = dot_(pk, sc, xe_p[k], xo_p[k], K, e2m1_lut_, e8m0_lut_);
  }

  IsaTier isa_;
  dsdot_fn dot_;
  // e2m1 rows [E,2I,H/2] with e8m0 scales per 32 along K [E,2I,H/32]; down likewise with K = I.
  const uint64_t* gate_up_ = nullptr;
  const uint64_t* gu_scale_ = nullptr;
  const uint64_t* down_ = nullptr;
  const uint64_t* dn_scale_ = nullptr;
  // Activation FP8 round-trip block, the checkpoint's fp8 block.
  int act_block_ = 128;
  // The caller already FP8-round-tripped the input activations on the GPU
  // (same reference grid), so prep_input must not repeat it on the host-callback
  // thread. That scalar per-element pass is single-threaded ON THE DECODE CRITICAL
  // PATH (~0.3ms/layer at H=4096, every worker and the GPU waiting on it); moving
  // it to a captured GPU elementwise kernel removes it while keeping the official
  // W4A8 numerics bit-exact (see cpu_executor.py).
  bool input_prequant_ = false;
  float e2m1_lut_[16];
  float e8m0_lut_[256];
  AlignedVector<bf16_t> xq_;
  AlignedVector<float> xe_, xo_, ge_, go_;
};

}  // namespace

std::unique_ptr<MoeFormat> make_ds_fp4_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<DsFp4Format>(p, a);
}

}  // namespace freetoken::cpu_moe
