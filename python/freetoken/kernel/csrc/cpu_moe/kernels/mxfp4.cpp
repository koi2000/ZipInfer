#include "../format.h"

namespace freetoken::cpu_moe {
namespace {

// ------------------------- mxfp4 (gpt-oss) GEMV -----------------------------
// Transposed split-K layout: blk[Kpairs, N2] (N innermost), scl[Kpairs/16, N2]
// e8m0 per 32-K. Computes out[c] = sum_kb (E2M1[lo]*x[2kb] + E2M1[hi]*x[2kb+1])
// * 2^(e8m0-127) for a contiguous column tile (blk/scl already offset to col 0 of
// the tile). Vectorized over N (16 columns / __m512), K stays the outer (cache-
// sequential) loop. Used by both gate_up (K=H) and down (K=I).
alignas(16) const int8_t kMxE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

using mxgemv_fn = void (*)(float*, const uint8_t*, const uint8_t*, const bf16_t*, int, int,
                           int, const float*, const float*);

void mxfp4_gemv_scalar(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                       int Kpairs, int N2, int ncol, const float* e2m1, const float* e8m0) {
  for (int c = 0; c < ncol; ++c) out[c] = 0.0f;
  constexpr int kColTile = 64;
  float blk_acc[kColTile];
  for (int c0 = 0; c0 < ncol; c0 += kColTile) {
    const int nc = std::min(kColTile, ncol - c0);
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      for (int c = 0; c < nc; ++c) blk_acc[c] = 0.0f;
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        if (kb + 8 < Kpairs)
          __builtin_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), 0, 3);
        const uint8_t* w = blk + (size_t)kb * N2 + c0;
        const float xl = bf16_to_f32(x[2 * kb]);
        const float xh = bf16_to_f32(x[2 * kb + 1]);
        for (int c = 0; c < nc; ++c) {
          const uint8_t byte = w[c];
          blk_acc[c] += e2m1[byte & 0xF] * xl + e2m1[byte >> 4] * xh;
        }
      }
      const uint8_t* s = scl + (size_t)(kblk >> 4) * N2 + c0;
      for (int c = 0; c < nc; ++c) out[c0 + c] += blk_acc[c] * e8m0[s[c]];
    }
  }
}

void mxfp4_gemv_multi_scalar(float* outs, int out_stride, const uint8_t* blk, const uint8_t* scl,
                             const bf16_t* const* x_ptrs, int m, int Kpairs, int N2, int ncol,
                             const float* e2m1, const float* e8m0) {
  for (int t = 0; t < m; ++t)
    for (int c = 0; c < ncol; ++c) outs[t * out_stride + c] = 0.0f;
  constexpr int kColTile = 64;
  float blk_acc[kMaxMultiTokens][kColTile];
  float vlo[kColTile], vhi[kColTile];
  for (int c0 = 0; c0 < ncol; c0 += kColTile) {
    const int nc = std::min(kColTile, ncol - c0);
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      for (int t = 0; t < m; ++t)
        for (int c = 0; c < nc; ++c) blk_acc[t][c] = 0.0f;
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        if (kb + 8 < Kpairs)
          __builtin_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), 0, 3);
        const uint8_t* w = blk + (size_t)kb * N2 + c0;
        for (int c = 0; c < nc; ++c) {
          const uint8_t byte = w[c];
          vlo[c] = e2m1[byte & 0xF];
          vhi[c] = e2m1[byte >> 4];
        }
        for (int t = 0; t < m; ++t) {
          const float xl = bf16_to_f32(x_ptrs[t][2 * kb]);
          const float xh = bf16_to_f32(x_ptrs[t][2 * kb + 1]);
          float* dst = blk_acc[t];
          for (int c = 0; c < nc; ++c) dst[c] += vlo[c] * xl + vhi[c] * xh;
        }
      }
      const uint8_t* s = scl + (size_t)(kblk >> 4) * N2 + c0;
      for (int c = 0; c < nc; ++c) {
        const float sc = e8m0[s[c]];
        for (int t = 0; t < m; ++t) outs[t * out_stride + c0 + c] += blk_acc[t][c] * sc;
      }
    }
  }
}

#if CPU_MOE_X86
// ---------------- Pure SSE2 MXFP4 GEMV (16-bit BF16 E2M1 decode, zero SSSE3/SSE4/AVX) ----------------
CPU_MOE_TARGET("sse2")
void mxfp4_gemv_sse2(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                     int Kpairs, int N2, int ncol, const float* e2m1, const float* /*e8m0*/) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m16_f = _mm_set1_epi16(0x000F);
  int c0 = 0;
  for (; c0 + 16 <= ncol; c0 += 16) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps();
      __m128 b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        if (kb + 8 < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), _MM_HINT_T0);
        const __m128 xl = _mm_set1_ps(bf16_to_f32(x[2 * kb]));
        const __m128 xh = _mm_set1_ps(bf16_to_f32(x[2 * kb + 1]));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wbase));
        const __m128i r0 = _mm_unpacklo_epi8(raw, zero);
        const __m128i r1 = _mm_unpackhi_epi8(raw, zero);
        const __m128i blo0 = e2m1_decode8_bf16_sse2(_mm_and_si128(r0, m16_f));
        const __m128i bhi0 = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r0, 4));
        const __m128i blo1 = e2m1_decode8_bf16_sse2(_mm_and_si128(r1, m16_f));
        const __m128i bhi1 = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r1, 4));
        b0 = _mm_add_ps(b0, _mm_add_ps(_mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo0)), xl),
                                       _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi0)), xh)));
        b1 = _mm_add_ps(b1, _mm_add_ps(_mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo0)), xl),
                                       _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi0)), xh)));
        b2 = _mm_add_ps(b2, _mm_add_ps(_mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo1)), xl),
                                       _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi1)), xh)));
        b3 = _mm_add_ps(b3, _mm_add_ps(_mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo1)), xl),
                                       _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi1)), xh)));
      }
      const __m128i s16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
          scl + (size_t)(kblk >> 4) * N2 + c0));
      const __m128i s_lo = _mm_unpacklo_epi8(s16, zero);
      const __m128i s_hi = _mm_unpackhi_epi8(s16, zero);
      acc0 = _mm_add_ps(acc0, _mm_mul_ps(b0, _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(s_lo, zero), 23))));
      acc1 = _mm_add_ps(acc1, _mm_mul_ps(b1, _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(s_lo, zero), 23))));
      acc2 = _mm_add_ps(acc2, _mm_mul_ps(b2, _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(s_hi, zero), 23))));
      acc3 = _mm_add_ps(acc3, _mm_mul_ps(b3, _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(s_hi, zero), 23))));
    }
    _mm_storeu_ps(out + c0 +  0, acc0);
    _mm_storeu_ps(out + c0 +  4, acc1);
    _mm_storeu_ps(out + c0 +  8, acc2);
    _mm_storeu_ps(out + c0 + 12, acc3);
  }
  for (; c0 + 8 <= ncol; c0 += 8) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const __m128i r0 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + (size_t)kb * N2 + c0)), zero);
        const __m128i blo = e2m1_decode8_bf16_sse2(_mm_and_si128(r0, m16_f));
        const __m128i bhi = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r0, 4));
        const __m128 xl = _mm_set1_ps(bf16_to_f32(x[2 * kb]));
        const __m128 xh = _mm_set1_ps(bf16_to_f32(x[2 * kb + 1]));
        b0 = _mm_add_ps(b0, _mm_add_ps(_mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo)), xl),
                                       _mm_mul_ps(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi)), xh)));
        b1 = _mm_add_ps(b1, _mm_add_ps(_mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo)), xl),
                                       _mm_mul_ps(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi)), xh)));
      }
      const __m128i s8 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(
          scl + (size_t)(kblk >> 4) * N2 + c0)), zero);
      acc0 = _mm_add_ps(acc0, _mm_mul_ps(b0, _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(s8, zero), 23))));
      acc1 = _mm_add_ps(acc1, _mm_mul_ps(b1, _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(s8, zero), 23))));
    }
    _mm_storeu_ps(out + c0 + 0, acc0);
    _mm_storeu_ps(out + c0 + 4, acc1);
  }
  for (int c = c0; c < ncol; ++c) {
    float o = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      const uint32_t bits = static_cast<uint32_t>(scl[(size_t)(kb >> 4) * N2 + c]) << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      o += (e2m1[byte & 0xF] * bf16_to_f32(x[2 * kb]) +
            e2m1[byte >> 4] * bf16_to_f32(x[2 * kb + 1])) * sc;
    }
    out[c] = o;
  }
}

CPU_MOE_TARGET("sse2")
void mxfp4_gemv_multi_sse2(float* outs, int out_stride, const uint8_t* blk, const uint8_t* scl,
                           const bf16_t* const* x_ptrs, int m, int Kpairs, int N2, int ncol,
                           const float* e2m1, const float* /*e8m0*/) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m16_f = _mm_set1_epi16(0x000F);
  int c0 = 0;
  for (; c0 + 16 <= ncol; c0 += 16) {
    __m128 acc[kMaxMultiTokens][4];
    for (int t = 0; t < m; ++t)
      for (int ci = 0; ci < 4; ++ci) acc[t][ci] = _mm_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 blk_acc[kMaxMultiTokens][4];
      for (int t = 0; t < m; ++t)
        for (int ci = 0; ci < 4; ++ci) blk_acc[t][ci] = _mm_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        if (kb + 8 < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), _MM_HINT_T0);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wbase));
        const __m128i r0 = _mm_unpacklo_epi8(raw, zero);
        const __m128i r1 = _mm_unpackhi_epi8(raw, zero);
        const __m128i blo0 = e2m1_decode8_bf16_sse2(_mm_and_si128(r0, m16_f));
        const __m128i bhi0 = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r0, 4));
        const __m128i blo1 = e2m1_decode8_bf16_sse2(_mm_and_si128(r1, m16_f));
        const __m128i bhi1 = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r1, 4));
        const __m128 vl0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo0));
        const __m128 vl1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo0));
        const __m128 vl2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo1));
        const __m128 vl3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo1));
        const __m128 vh0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi0));
        const __m128 vh1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi0));
        const __m128 vh2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi1));
        const __m128 vh3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi1));
        for (int t = 0; t < m; ++t) {
          const __m128 xl = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb]));
          const __m128 xh = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb + 1]));
          blk_acc[t][0] = _mm_add_ps(blk_acc[t][0], _mm_add_ps(_mm_mul_ps(vl0, xl), _mm_mul_ps(vh0, xh)));
          blk_acc[t][1] = _mm_add_ps(blk_acc[t][1], _mm_add_ps(_mm_mul_ps(vl1, xl), _mm_mul_ps(vh1, xh)));
          blk_acc[t][2] = _mm_add_ps(blk_acc[t][2], _mm_add_ps(_mm_mul_ps(vl2, xl), _mm_mul_ps(vh2, xh)));
          blk_acc[t][3] = _mm_add_ps(blk_acc[t][3], _mm_add_ps(_mm_mul_ps(vl3, xl), _mm_mul_ps(vh3, xh)));
        }
      }
      const __m128i s16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
          scl + (size_t)(kblk >> 4) * N2 + c0));
      const __m128i s_lo = _mm_unpacklo_epi8(s16, zero);
      const __m128i s_hi = _mm_unpackhi_epi8(s16, zero);
      const __m128 sc0 = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(s_lo, zero), 23));
      const __m128 sc1 = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(s_lo, zero), 23));
      const __m128 sc2 = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(s_hi, zero), 23));
      const __m128 sc3 = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(s_hi, zero), 23));
      for (int t = 0; t < m; ++t) {
        acc[t][0] = _mm_add_ps(acc[t][0], _mm_mul_ps(blk_acc[t][0], sc0));
        acc[t][1] = _mm_add_ps(acc[t][1], _mm_mul_ps(blk_acc[t][1], sc1));
        acc[t][2] = _mm_add_ps(acc[t][2], _mm_mul_ps(blk_acc[t][2], sc2));
        acc[t][3] = _mm_add_ps(acc[t][3], _mm_mul_ps(blk_acc[t][3], sc3));
      }
    }
    for (int t = 0; t < m; ++t) {
      _mm_storeu_ps(outs + t * out_stride + c0 +  0, acc[t][0]);
      _mm_storeu_ps(outs + t * out_stride + c0 +  4, acc[t][1]);
      _mm_storeu_ps(outs + t * out_stride + c0 +  8, acc[t][2]);
      _mm_storeu_ps(outs + t * out_stride + c0 + 12, acc[t][3]);
    }
  }
  for (; c0 + 8 <= ncol; c0 += 8) {
    __m128 acc[kMaxMultiTokens][2];
    for (int t = 0; t < m; ++t) { acc[t][0] = _mm_setzero_ps(); acc[t][1] = _mm_setzero_ps(); }
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 blk_acc[kMaxMultiTokens][2];
      for (int t = 0; t < m; ++t) { blk_acc[t][0] = _mm_setzero_ps(); blk_acc[t][1] = _mm_setzero_ps(); }
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const __m128i r0 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + (size_t)kb * N2 + c0)), zero);
        const __m128i blo = e2m1_decode8_bf16_sse2(_mm_and_si128(r0, m16_f));
        const __m128i bhi = e2m1_decode8_bf16_sse2(_mm_srli_epi16(r0, 4));
        const __m128 vl0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, blo));
        const __m128 vl1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, blo));
        const __m128 vh0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bhi));
        const __m128 vh1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bhi));
        for (int t = 0; t < m; ++t) {
          const __m128 xl = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb]));
          const __m128 xh = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb + 1]));
          blk_acc[t][0] = _mm_add_ps(blk_acc[t][0], _mm_add_ps(_mm_mul_ps(vl0, xl), _mm_mul_ps(vh0, xh)));
          blk_acc[t][1] = _mm_add_ps(blk_acc[t][1], _mm_add_ps(_mm_mul_ps(vl1, xl), _mm_mul_ps(vh1, xh)));
        }
      }
      const __m128i s8 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(
          scl + (size_t)(kblk >> 4) * N2 + c0)), zero);
      const __m128 sc0 = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(s8, zero), 23));
      const __m128 sc1 = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(s8, zero), 23));
      for (int t = 0; t < m; ++t) {
        acc[t][0] = _mm_add_ps(acc[t][0], _mm_mul_ps(blk_acc[t][0], sc0));
        acc[t][1] = _mm_add_ps(acc[t][1], _mm_mul_ps(blk_acc[t][1], sc1));
      }
    }
    for (int t = 0; t < m; ++t) {
      _mm_storeu_ps(outs + t * out_stride + c0 + 0, acc[t][0]);
      _mm_storeu_ps(outs + t * out_stride + c0 + 4, acc[t][1]);
    }
  }
  for (int c = c0; c < ncol; ++c) {
    for (int t = 0; t < m; ++t) outs[t * out_stride + c] = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      const uint32_t bits = static_cast<uint32_t>(scl[(size_t)(kb >> 4) * N2 + c]) << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      const float wl = e2m1[byte & 0xF] * sc, wh = e2m1[byte >> 4] * sc;
      for (int t = 0; t < m; ++t)
        outs[t * out_stride + c] += wl * bf16_to_f32(x_ptrs[t][2 * kb]) + wh * bf16_to_f32(x_ptrs[t][2 * kb + 1]);
    }
  }
}

// ---------------- SSSE3 + SSE4.1 + SSE4.2 MXFP4 GEMV (zero AVX) ----------------
CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void mxfp4_gemv_sse42(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                      int Kpairs, int N2, int ncol, const float* e2m1, const float* /*e8m0*/) {
  const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kMxE2M1x2));
  const __m128i m4 = _mm_set1_epi8(0x0F);
  const __m128 half = _mm_set1_ps(0.5f);
  int c0 = 0;
  for (; c0 + 16 <= ncol; c0 += 16) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps();
      __m128 b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        if (kb + 8 < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), _MM_HINT_T0);
        const __m128 xl = _mm_set1_ps(bf16_to_f32(x[2 * kb]));
        const __m128 xh = _mm_set1_ps(bf16_to_f32(x[2 * kb + 1]));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wbase));
        const __m128i lo16 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m4));
        const __m128i hi16 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
        b0 = _mm_add_ps(b0, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(lo16)), xl),
                                       _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(hi16)), xh)));
        b1 = _mm_add_ps(b1, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(lo16, 4))), xl),
                                       _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(hi16, 4))), xh)));
        b2 = _mm_add_ps(b2, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), xl),
                                       _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), xh)));
        b3 = _mm_add_ps(b3, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(lo16, 12))), xl),
                                       _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(hi16, 12))), xh)));
      }
      const __m128i s16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
          scl + (size_t)(kblk >> 4) * N2 + c0));
      acc0 = _mm_add_ps(acc0, _mm_mul_ps(b0, _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(s16), 23))));
      acc1 = _mm_add_ps(acc1, _mm_mul_ps(b1, _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(s16, 4)), 23))));
      acc2 = _mm_add_ps(acc2, _mm_mul_ps(b2, _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(s16, 8)), 23))));
      acc3 = _mm_add_ps(acc3, _mm_mul_ps(b3, _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(s16, 12)), 23))));
    }
    _mm_storeu_ps(out + c0 +  0, _mm_mul_ps(acc0, half));
    _mm_storeu_ps(out + c0 +  4, _mm_mul_ps(acc1, half));
    _mm_storeu_ps(out + c0 +  8, _mm_mul_ps(acc2, half));
    _mm_storeu_ps(out + c0 + 12, _mm_mul_ps(acc3, half));
  }
  for (; c0 + 4 <= ncol; c0 += 4) {
    __m128 acc = _mm_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 b0 = _mm_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        uint32_t w4;
        std::memcpy(&w4, blk + (size_t)kb * N2 + c0, 4);
        const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(w4));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m4));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
        const __m128 xl = _mm_set1_ps(bf16_to_f32(x[2 * kb]));
        const __m128 xh = _mm_set1_ps(bf16_to_f32(x[2 * kb + 1]));
        b0 = _mm_add_ps(b0, _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(lo)), xl),
                                       _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(hi)), xh)));
      }
      uint32_t s4;
      std::memcpy(&s4, scl + (size_t)(kblk >> 4) * N2 + c0, 4);
      const __m128 sc = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(s4))), 23));
      acc = _mm_add_ps(acc, _mm_mul_ps(b0, sc));
    }
    _mm_storeu_ps(out + c0, _mm_mul_ps(acc, half));
  }
  for (int c = c0; c < ncol; ++c) {
    float o = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      const uint32_t bits = static_cast<uint32_t>(scl[(size_t)(kb >> 4) * N2 + c]) << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      o += (e2m1[byte & 0xF] * bf16_to_f32(x[2 * kb]) +
            e2m1[byte >> 4] * bf16_to_f32(x[2 * kb + 1])) * sc;
    }
    out[c] = o;
  }
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void mxfp4_gemv_multi_sse42(float* outs, int out_stride, const uint8_t* blk, const uint8_t* scl,
                            const bf16_t* const* x_ptrs, int m, int Kpairs, int N2, int ncol,
                            const float* e2m1, const float* /*e8m0*/) {
  const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kMxE2M1x2));
  const __m128i m4 = _mm_set1_epi8(0x0F);
  const __m128 half = _mm_set1_ps(0.5f);
  int c0 = 0;
  for (; c0 + 16 <= ncol; c0 += 16) {
    __m128 acc[kMaxMultiTokens][4];
    for (int t = 0; t < m; ++t)
      for (int ci = 0; ci < 4; ++ci) acc[t][ci] = _mm_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 blk_acc[kMaxMultiTokens][4];
      for (int t = 0; t < m; ++t)
        for (int ci = 0; ci < 4; ++ci) blk_acc[t][ci] = _mm_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        if (kb + 8 < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), _MM_HINT_T0);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wbase));
        const __m128i lo16 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m4));
        const __m128i hi16 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
        const __m128 vl0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(lo16));
        const __m128 vl1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(lo16, 4)));
        const __m128 vl2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(lo16, 8)));
        const __m128 vl3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(lo16, 12)));
        const __m128 vh0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(hi16));
        const __m128 vh1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(hi16, 4)));
        const __m128 vh2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(hi16, 8)));
        const __m128 vh3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(hi16, 12)));
        for (int t = 0; t < m; ++t) {
          const __m128 xl = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb]));
          const __m128 xh = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb + 1]));
          blk_acc[t][0] = _mm_add_ps(blk_acc[t][0], _mm_add_ps(_mm_mul_ps(vl0, xl), _mm_mul_ps(vh0, xh)));
          blk_acc[t][1] = _mm_add_ps(blk_acc[t][1], _mm_add_ps(_mm_mul_ps(vl1, xl), _mm_mul_ps(vh1, xh)));
          blk_acc[t][2] = _mm_add_ps(blk_acc[t][2], _mm_add_ps(_mm_mul_ps(vl2, xl), _mm_mul_ps(vh2, xh)));
          blk_acc[t][3] = _mm_add_ps(blk_acc[t][3], _mm_add_ps(_mm_mul_ps(vl3, xl), _mm_mul_ps(vh3, xh)));
        }
      }
      const __m128i s16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
          scl + (size_t)(kblk >> 4) * N2 + c0));
      const __m128 sc0 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(s16), 23));
      const __m128 sc1 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(s16, 4)), 23));
      const __m128 sc2 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(s16, 8)), 23));
      const __m128 sc3 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(s16, 12)), 23));
      for (int t = 0; t < m; ++t) {
        acc[t][0] = _mm_add_ps(acc[t][0], _mm_mul_ps(blk_acc[t][0], sc0));
        acc[t][1] = _mm_add_ps(acc[t][1], _mm_mul_ps(blk_acc[t][1], sc1));
        acc[t][2] = _mm_add_ps(acc[t][2], _mm_mul_ps(blk_acc[t][2], sc2));
        acc[t][3] = _mm_add_ps(acc[t][3], _mm_mul_ps(blk_acc[t][3], sc3));
      }
    }
    for (int t = 0; t < m; ++t) {
      _mm_storeu_ps(outs + t * out_stride + c0 +  0, _mm_mul_ps(acc[t][0], half));
      _mm_storeu_ps(outs + t * out_stride + c0 +  4, _mm_mul_ps(acc[t][1], half));
      _mm_storeu_ps(outs + t * out_stride + c0 +  8, _mm_mul_ps(acc[t][2], half));
      _mm_storeu_ps(outs + t * out_stride + c0 + 12, _mm_mul_ps(acc[t][3], half));
    }
  }
  for (; c0 + 8 <= ncol; c0 += 8) {
    __m128 acc[kMaxMultiTokens][2];
    for (int t = 0; t < m; ++t) { acc[t][0] = _mm_setzero_ps(); acc[t][1] = _mm_setzero_ps(); }
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 blk_acc[kMaxMultiTokens][2];
      for (int t = 0; t < m; ++t) { blk_acc[t][0] = _mm_setzero_ps(); blk_acc[t][1] = _mm_setzero_ps(); }
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        if (kb + 8 < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), _MM_HINT_T0);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wbase));
        const __m128i lo8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m4));
        const __m128i hi8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
        const __m128 vl0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(lo8));
        const __m128 vl1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(lo8, 4)));
        const __m128 vh0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(hi8));
        const __m128 vh1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(hi8, 4)));
        for (int t = 0; t < m; ++t) {
          const __m128 xl = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb]));
          const __m128 xh = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb + 1]));
          blk_acc[t][0] = _mm_add_ps(blk_acc[t][0], _mm_add_ps(_mm_mul_ps(vl0, xl), _mm_mul_ps(vh0, xh)));
          blk_acc[t][1] = _mm_add_ps(blk_acc[t][1], _mm_add_ps(_mm_mul_ps(vl1, xl), _mm_mul_ps(vh1, xh)));
        }
      }
      const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
          scl + (size_t)(kblk >> 4) * N2 + c0));
      const __m128 sc0 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(s8), 23));
      const __m128 sc1 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(s8, 4)), 23));
      for (int t = 0; t < m; ++t) {
        acc[t][0] = _mm_add_ps(acc[t][0], _mm_mul_ps(blk_acc[t][0], sc0));
        acc[t][1] = _mm_add_ps(acc[t][1], _mm_mul_ps(blk_acc[t][1], sc1));
      }
    }
    for (int t = 0; t < m; ++t) {
      _mm_storeu_ps(outs + t * out_stride + c0 + 0, _mm_mul_ps(acc[t][0], half));
      _mm_storeu_ps(outs + t * out_stride + c0 + 4, _mm_mul_ps(acc[t][1], half));
    }
  }
  for (; c0 + 4 <= ncol; c0 += 4) {
    __m128 acc[kMaxMultiTokens];
    for (int t = 0; t < m; ++t) acc[t] = _mm_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m128 blk_acc[kMaxMultiTokens];
      for (int t = 0; t < m; ++t) blk_acc[t] = _mm_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        uint32_t w4;
        std::memcpy(&w4, blk + (size_t)kb * N2 + c0, 4);
        const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(w4));
        const __m128 vl = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(raw, m4))));
        const __m128 vh = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m4))));
        for (int t = 0; t < m; ++t) {
          const __m128 xl = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb]));
          const __m128 xh = _mm_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb + 1]));
          blk_acc[t] = _mm_add_ps(blk_acc[t], _mm_add_ps(_mm_mul_ps(vl, xl), _mm_mul_ps(vh, xh)));
        }
      }
      uint32_t s4;
      std::memcpy(&s4, scl + (size_t)(kblk >> 4) * N2 + c0, 4);
      const __m128 sc = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(s4))), 23));
      for (int t = 0; t < m; ++t) acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(blk_acc[t], sc));
    }
    for (int t = 0; t < m; ++t) _mm_storeu_ps(outs + t * out_stride + c0, _mm_mul_ps(acc[t], half));
  }
  for (int c = c0; c < ncol; ++c) {
    for (int t = 0; t < m; ++t) outs[t * out_stride + c] = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      const uint32_t bits = static_cast<uint32_t>(scl[(size_t)(kb >> 4) * N2 + c]) << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      const float wl = e2m1[byte & 0xF] * sc, wh = e2m1[byte >> 4] * sc;
      for (int t = 0; t < m; ++t)
        outs[t * out_stride + c] += wl * bf16_to_f32(x_ptrs[t][2 * kb]) + wh * bf16_to_f32(x_ptrs[t][2 * kb + 1]);
    }
  }
}
CPU_MOE_TARGET("avx512f")
void mxfp4_gemv_avx512(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                       int Kpairs, int N2, int ncol, const float* e2m1, const float* e8m0) {
  (void)e8m0;  // e8m0[c]=2^(c-127) computed via bit construction (no gather)
  const __m512 lut = _mm512_loadu_ps(e2m1);
  const __m512i loma = _mm512_set1_epi32(0xF);
  // K-outer / N-inner: each kb cache line is read once and all live column chunks
  // (up to 4 -> 64 cols) accumulate from registers, so DRAM/L2 stream the tile once.
  int c0 = 0;
  for (; c0 + 16 <= ncol; c0 += 64) {
    const int nchunk = std::min(4, (ncol - c0) / 16);
    __m512 acc[4];
    for (int ci = 0; ci < nchunk; ++ci) acc[ci] = _mm512_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {  // 16 K-pairs = 32 K = one scale row
      __m512 sc[4];
      for (int ci = 0; ci < nchunk; ++ci) {
        __m128i sraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
            scl + (size_t)(kblk >> 4) * N2 + c0 + ci * 16));
        sc[ci] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(sraw), 23));
      }
      __m512 blk_acc[4];
      for (int ci = 0; ci < nchunk; ++ci) blk_acc[ci] = _mm512_setzero_ps();
      for (int kk = 0; kk < 16; ++kk) {
        const int kb = kblk + kk;
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        // The transposed layout strides K by N2 bytes; prefetch ahead so the strided
        // reads are not exposed to DRAM latency (the HW streamer misses big strides).
        constexpr int PFD = 8;
        if (kb + PFD < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + PFD) * N2 + c0),
                       _MM_HINT_T0);
        const __m512 xl = _mm512_set1_ps(bf16_to_f32(x[2 * kb]));
        const __m512 xh = _mm512_set1_ps(bf16_to_f32(x[2 * kb + 1]));
        for (int ci = 0; ci < nchunk; ++ci) {
          __m512i wi = _mm512_cvtepu8_epi32(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(wbase + ci * 16)));
          __m512 vlo = _mm512_permutexvar_ps(_mm512_and_si512(wi, loma), lut);
          __m512 vhi = _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(wi, 4), loma), lut);
          blk_acc[ci] = _mm512_fmadd_ps(vlo, xl, blk_acc[ci]);
          blk_acc[ci] = _mm512_fmadd_ps(vhi, xh, blk_acc[ci]);
        }
      }
      for (int ci = 0; ci < nchunk; ++ci) acc[ci] = _mm512_fmadd_ps(blk_acc[ci], sc[ci], acc[ci]);
    }
    for (int ci = 0; ci < nchunk; ++ci) _mm512_storeu_ps(out + c0 + ci * 16, acc[ci]);
  }
  for (int c = c0; c < ncol; ++c) {  // tail columns (< 16)
    float o = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      uint32_t bits = (uint32_t)scl[(size_t)(kb >> 4) * N2 + c] << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      o += (e2m1[byte & 0xF] * bf16_to_f32(x[2 * kb]) +
            e2m1[byte >> 4] * bf16_to_f32(x[2 * kb + 1])) * sc;
    }
    out[c] = o;
  }
}

CPU_MOE_TARGET("avx2,fma")
void mxfp4_gemv_avx2(float* out, const uint8_t* blk, const uint8_t* scl, const bf16_t* x,
                     int Kpairs, int N2, int ncol, const float* e2m1, const float* e8m0) {
  (void)e8m0;  // e8m0[s]=2^(s-127) built via s<<23 (no gather)
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  int c0 = 0;
  for (; c0 + 8 <= ncol; c0 += 32) {  // up to 4 chunks of 8 = 32 cols
    const int nchunk = std::min(4, (ncol - c0) / 8);
    __m256 acc[4];
    for (int ci = 0; ci < nchunk; ++ci) acc[ci] = _mm256_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {  // 16 K-pairs = one scale row
      __m256 sc[4];
      for (int ci = 0; ci < nchunk; ++ci) {
        __m128i sraw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
            scl + (size_t)(kblk >> 4) * N2 + c0 + ci * 8));
        sc[ci] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sraw), 23));
      }
      __m256 blk_acc[4];
      for (int ci = 0; ci < nchunk; ++ci) blk_acc[ci] = _mm256_setzero_ps();
      for (int kk = 0; kk < 16; ++kk) {
        const int kb = kblk + kk;
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        constexpr int PFD = 8;
        if (kb + PFD < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + PFD) * N2 + c0),
                       _MM_HINT_T0);
        const __m256 xl = _mm256_set1_ps(bf16_to_f32(x[2 * kb]));
        const __m256 xh = _mm256_set1_ps(bf16_to_f32(x[2 * kb + 1]));
        for (int ci = 0; ci < nchunk; ++ci) {
          __m256i wi = _mm256_cvtepu8_epi32(
              _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wbase + ci * 8)));
          __m256 vlo = e2m1_decode8(_mm256_and_si256(wi, _mm256_set1_epi32(0xF)), mag8);
          __m256 vhi = e2m1_decode8(_mm256_srli_epi32(wi, 4), mag8);
          blk_acc[ci] = _mm256_fmadd_ps(vlo, xl, blk_acc[ci]);
          blk_acc[ci] = _mm256_fmadd_ps(vhi, xh, blk_acc[ci]);
        }
      }
      for (int ci = 0; ci < nchunk; ++ci) acc[ci] = _mm256_fmadd_ps(blk_acc[ci], sc[ci], acc[ci]);
    }
    for (int ci = 0; ci < nchunk; ++ci) _mm256_storeu_ps(out + c0 + ci * 8, acc[ci]);
  }
  for (int c = c0; c < ncol; ++c) {  // tail columns (< 8); none when ncol%8==0
    float o = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      uint32_t bits = (uint32_t)scl[(size_t)(kb >> 4) * N2 + c] << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      o += (e2m1[byte & 0xF] * bf16_to_f32(x[2 * kb]) +
            e2m1[byte >> 4] * bf16_to_f32(x[2 * kb + 1])) * sc;
    }
    out[c] = o;
  }
}

CPU_MOE_TARGET("avx2,fma")
void mxfp4_gemv_multi_avx2(float* outs, int out_stride, const uint8_t* blk, const uint8_t* scl,
                           const bf16_t* const* x_ptrs, int m, int Kpairs, int N2, int ncol,
                           const float* e2m1, const float* /*e8m0*/) {
  const __m256 mag8 = _mm256_loadu_ps(e2m1);
  int c0 = 0;
  while (c0 + 8 <= ncol) {
    const int nchunk = std::min(4, (ncol - c0) / 8);
    __m256 acc[kMaxMultiTokens][4];
    for (int t = 0; t < m; ++t)
      for (int ci = 0; ci < nchunk; ++ci) acc[t][ci] = _mm256_setzero_ps();
    for (int kblk = 0; kblk < Kpairs; kblk += 16) {
      __m256 blk_acc[kMaxMultiTokens][4];
      for (int t = 0; t < m; ++t)
        for (int ci = 0; ci < nchunk; ++ci) blk_acc[t][ci] = _mm256_setzero_ps();
      const int k_end = std::min(Kpairs, kblk + 16);
      for (int kb = kblk; kb < k_end; ++kb) {
        const uint8_t* wbase = blk + (size_t)kb * N2 + c0;
        if (kb + 8 < Kpairs)
          _mm_prefetch(reinterpret_cast<const char*>(blk + (size_t)(kb + 8) * N2 + c0), _MM_HINT_T0);
        __m256 vlo[4], vhi[4];
        for (int ci = 0; ci < nchunk; ++ci) {
          const __m256i wi = _mm256_cvtepu8_epi32(
              _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wbase + ci * 8)));
          vlo[ci] = e2m1_decode8(_mm256_and_si256(wi, _mm256_set1_epi32(0xF)), mag8);
          vhi[ci] = e2m1_decode8(_mm256_srli_epi32(wi, 4), mag8);
        }
        for (int t = 0; t < m; ++t) {
          const __m256 xl = _mm256_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb]));
          const __m256 xh = _mm256_set1_ps(bf16_to_f32(x_ptrs[t][2 * kb + 1]));
          for (int ci = 0; ci < nchunk; ++ci) {
            blk_acc[t][ci] = _mm256_fmadd_ps(vlo[ci], xl, blk_acc[t][ci]);
            blk_acc[t][ci] = _mm256_fmadd_ps(vhi[ci], xh, blk_acc[t][ci]);
          }
        }
      }
      for (int ci = 0; ci < nchunk; ++ci) {
        const __m128i sraw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
            scl + (size_t)(kblk >> 4) * N2 + c0 + ci * 8));
        const __m256 sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sraw), 23));
        for (int t = 0; t < m; ++t) acc[t][ci] = _mm256_fmadd_ps(blk_acc[t][ci], sc, acc[t][ci]);
      }
    }
    for (int t = 0; t < m; ++t)
      for (int ci = 0; ci < nchunk; ++ci) _mm256_storeu_ps(outs + t * out_stride + c0 + ci * 8, acc[t][ci]);
    c0 += nchunk * 8;
  }
  for (int c = c0; c < ncol; ++c) {
    for (int t = 0; t < m; ++t) outs[t * out_stride + c] = 0.0f;
    for (int kb = 0; kb < Kpairs; ++kb) {
      const uint8_t byte = blk[(size_t)kb * N2 + c];
      const uint32_t bits = static_cast<uint32_t>(scl[(size_t)(kb >> 4) * N2 + c]) << 23;
      float sc;
      std::memcpy(&sc, &bits, 4);
      const float wl = e2m1[byte & 0xF] * sc, wh = e2m1[byte >> 4] * sc;
      for (int t = 0; t < m; ++t)
        outs[t * out_stride + c] += wl * bf16_to_f32(x_ptrs[t][2 * kb]) + wh * bf16_to_f32(x_ptrs[t][2 * kb + 1]);
    }
  }
}
#endif

mxgemv_fn select_mxgemv(IsaTier t) {
#if CPU_MOE_X86
  if (t >= ISA_AVX512) return mxfp4_gemv_avx512;
  if (t >= ISA_AVX2) return mxfp4_gemv_avx2;
  if (t >= ISA_SSE42) return mxfp4_gemv_sse42;
  if (t >= ISA_SSE2) return mxfp4_gemv_sse2;
#endif
  (void)t;
  return mxfp4_gemv_scalar;
}

// ----------------------------- mxfp4 (gpt-oss) -----------------------------
// Transposed split-K layout (N innermost), so the GEMV streams K and accumulates
// a contiguous block of N output columns -> cache-line-efficient, no repack, no
// extra host memory. Pass 1 fuses gate_up + clamped-swiglu(+bias); pass 2 adds the
// down bias, and the executor applies the router weight and sums the routes.
//
// Dequant: w = E2M1[code] * 2^(e8m0_scale - 127); two codes per byte (low nibble
// first), one e8m0 scale per 32 contiguous K. Matches kernel/triton/mxfp4_moe.py.
class Mxfp4Format final : public MoeFormat {
 public:
  Mxfp4Format(const MoeParams& p, const FormatArgs& a)
      : MoeFormat(p), isa_(pick_isa()), gemv_(select_mxgemv(isa_)) {
    gate_up_ = a.bank("gate_up");
    gu_scale_ = a.bank("gate_up_scale");
    gu_bias_ = a.bank("gate_up_bias");
    down_ = a.bank("down");
    dn_scale_ = a.bank("down_scale");
    dn_bias_ = a.bank("down_bias");
    for (int i = 0; i < 16; ++i) e2m1_lut_[i] = kE2M1[i];
    // e8m0 (mxfp4 block scale) = 2^(s-127); the GPU GEMV clamps s to [0,254].
    for (int i = 0; i < 256; ++i) e8m0_lut_[i] = std::ldexp(1.0f, std::min(i, 254) - 127);
  }

  std::string isa_name() const override { return tier_name(isa_); }

  void gate_up(int layer, int e, int /*tok*/, int i0, int i1, const bf16_t* x, float /*w_in*/,
               bf16_t* g) const override {
    const int H = p.H, I = p.I;
    const uint8_t* gu_packed_l = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const uint8_t* gu_scale_l = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer));
    const bf16_t* gu_bias_l = static_cast<const bf16_t*>(tbl_at(gu_bias_, layer));
    const int N2 = 2 * I;            // gate_up output width (gate/up interleaved)
    const int Hh = H / 2;            // packed-K rows
    const int nunit = i1 - i0;       // intermediate units owned by this tile
    const int col0 = 2 * i0;         // first gate_up column
    const int ncol = 2 * nunit;      // gate_up columns owned by this tile
    const uint8_t* blk_e = gu_packed_l + (size_t)e * Hh * N2;
    const uint8_t* scl_e = gu_scale_l + (size_t)e * (size_t)(H / 32) * N2;
    float gu[2 * kRowBlock];
    gemv_(gu, blk_e + col0, scl_e + col0, x, Hh, N2, ncol, e2m1_lut_, e8m0_lut_);
    const bf16_t* bias_e = gu_bias_l + (size_t)e * N2 + col0;
    const float lim = p.swiglu_limit, alpha = p.swiglu_alpha;
    for (int j = 0; j < nunit; ++j) {
      float gate = gu[2 * j] + bf16_to_f32(bias_e[2 * j]);
      float up = gu[2 * j + 1] + bf16_to_f32(bias_e[2 * j + 1]);
      if (gate > lim) gate = lim;
      if (up > lim) up = lim;
      else if (up < -lim) up = -lim;
      const float glu = gate / (1.0f + std::exp(-gate * alpha));  // gate * sigmoid(alpha*gate)
      g[i0 + j] = f32_to_bf16(glu * (up + 1.0f));
    }
  }

  void gate_up_multi(int layer, int e, const MultiTokRoute* items, int m, int i0, int i1) const override {
    if (m == 1) {
      gate_up(layer, e, items[0].tok, i0, i1, items[0].x, items[0].w_in, items[0].g_out);
      return;
    }
    const int H = p.H, I = p.I, N2 = 2 * I, Hh = H / 2;
    const int nunit = i1 - i0, col0 = 2 * i0, ncol = 2 * nunit;
    const uint8_t* blk_e = static_cast<const uint8_t*>(tbl_at(gate_up_, layer)) + (size_t)e * Hh * N2;
    const uint8_t* scl_e = static_cast<const uint8_t*>(tbl_at(gu_scale_, layer)) + (size_t)e * (size_t)(H / 32) * N2;
    const bf16_t* bias_e = static_cast<const bf16_t*>(tbl_at(gu_bias_, layer)) + (size_t)e * N2 + col0;
    const bf16_t* x_p[kMaxMultiTokens];
    for (int t = 0; t < m; ++t) x_p[t] = items[t].x;
    constexpr int kGuStride = 2 * kRowBlock;
    float gu[kMaxMultiTokens * kGuStride];
    eval_multi_gemv(gu, kGuStride, blk_e + col0, scl_e + col0, x_p, m, Hh, N2, ncol);
    const float lim = p.swiglu_limit, alpha = p.swiglu_alpha;
    for (int t = 0; t < m; ++t) {
      const float* gt = gu + t * kGuStride;
      bf16_t* g_out = items[t].g_out;
      for (int j = 0; j < nunit; ++j) {
        float gate = gt[2 * j] + bf16_to_f32(bias_e[2 * j]);
        float up = gt[2 * j + 1] + bf16_to_f32(bias_e[2 * j + 1]);
        if (gate > lim) gate = lim;
        if (up > lim) up = lim;
        else if (up < -lim) up = -lim;
        const float glu = gate / (1.0f + std::exp(-gate * alpha));
        g_out[i0 + j] = f32_to_bf16(glu * (up + 1.0f));
      }
    }
  }

  // The transposed layout already streams a whole column block per call, so the routes go one after another.
  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const int H = p.H, I = p.I;
    const int Ih = I / 2;            // packed-K rows
    const int nh = h1 - h0;
    const uint8_t* dn_packed_l = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const uint8_t* dn_scale_l = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer));
    const bf16_t* dn_bias_l = static_cast<const bf16_t*>(tbl_at(dn_bias_, layer));
    for (int j = 0; j < n; ++j) {
      const size_t e = (size_t)routes[j].e;
      const uint8_t* blk_e = dn_packed_l + e * Ih * H;
      const uint8_t* scl_e = dn_scale_l + e * (size_t)(I / 32) * H;
      float* part = out + j * kRowBlock;
      gemv_(part, blk_e + h0, scl_e + h0, routes[j].g, Ih, H, nh, e2m1_lut_, e8m0_lut_);
      const bf16_t* bias_e = dn_bias_l + e * H + h0;
      for (int c = 0; c < nh; ++c) part[c] += bf16_to_f32(bias_e[c]);
    }
  }

  void down_expert_multi(int layer, int e, const MultiTokRoute* items, int m, int h0, int h1, float* out) const override {
    const int H = p.H, I = p.I, Ih = I / 2, nh = h1 - h0;
    const uint8_t* blk_e = static_cast<const uint8_t*>(tbl_at(down_, layer)) + (size_t)e * Ih * H;
    const uint8_t* scl_e = static_cast<const uint8_t*>(tbl_at(dn_scale_, layer)) + (size_t)e * (size_t)(I / 32) * H;
    const bf16_t* bias_e = static_cast<const bf16_t*>(tbl_at(dn_bias_, layer)) + (size_t)e * H + h0;
    if (m == 1) {
      gemv_(out, blk_e + h0, scl_e + h0, items[0].x, Ih, H, nh, e2m1_lut_, e8m0_lut_);
      for (int c = 0; c < nh; ++c) out[c] += bf16_to_f32(bias_e[c]);
      return;
    }
    const bf16_t* x_p[kMaxMultiTokens];
    for (int t = 0; t < m; ++t) x_p[t] = items[t].x;
    eval_multi_gemv(out, kRowBlock, blk_e + h0, scl_e + h0, x_p, m, Ih, H, nh);
    for (int t = 0; t < m; ++t) {
      float* part = out + t * kRowBlock;
      for (int c = 0; c < nh; ++c) part[c] += bf16_to_f32(bias_e[c]);
    }
  }

 private:
  void eval_multi_gemv(float* outs, int out_stride, const uint8_t* blk, const uint8_t* scl,
                       const bf16_t* const* x_p, int m, int Kpairs, int N2, int ncol) const {
#if CPU_MOE_X86
    if (gemv_ == mxfp4_gemv_avx2) {
      mxfp4_gemv_multi_avx2(outs, out_stride, blk, scl, x_p, m, Kpairs, N2, ncol, e2m1_lut_, e8m0_lut_);
      return;
    }
    if (gemv_ == mxfp4_gemv_sse42) {
      mxfp4_gemv_multi_sse42(outs, out_stride, blk, scl, x_p, m, Kpairs, N2, ncol, e2m1_lut_, e8m0_lut_);
      return;
    }
    if (gemv_ == mxfp4_gemv_sse2) {
      mxfp4_gemv_multi_sse2(outs, out_stride, blk, scl, x_p, m, Kpairs, N2, ncol, e2m1_lut_, e8m0_lut_);
      return;
    }
#endif
    if (gemv_ == mxfp4_gemv_scalar) {
      mxfp4_gemv_multi_scalar(outs, out_stride, blk, scl, x_p, m, Kpairs, N2, ncol, e2m1_lut_, e8m0_lut_);
      return;
    }
    for (int t = 0; t < m; ++t) gemv_(outs + t * out_stride, blk, scl, x_p[t], Kpairs, N2, ncol, e2m1_lut_, e8m0_lut_);
  }

  IsaTier isa_;
  mxgemv_fn gemv_;
  // gpt-oss split-K layout, N innermost: blocks [E,H/2,2I], e8m0 scales [E,H/32,2I], bf16 bias [E,2I]; down likewise with K = I, N = H.
  const uint64_t* gate_up_ = nullptr;
  const uint64_t* gu_scale_ = nullptr;
  const uint64_t* gu_bias_ = nullptr;
  const uint64_t* down_ = nullptr;
  const uint64_t* dn_scale_ = nullptr;
  const uint64_t* dn_bias_ = nullptr;
  float e2m1_lut_[16];
  float e8m0_lut_[256];
};

}  // namespace

std::unique_ptr<MoeFormat> make_mxfp4_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<Mxfp4Format>(p, a);
}

}  // namespace freetoken::cpu_moe
