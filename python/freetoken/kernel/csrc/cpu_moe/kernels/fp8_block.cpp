#include <string>
#include <vector>

#include "../format.h"

namespace freetoken::cpu_moe {
namespace {

// ------------------------ block-FP8 (W8A16) dequant ------------------------
// fp8-e4m3 weights row-major [rows, K] plus one bf16 scale per 128x128 block. The scale tensor is named weight_scale_inv but multiplies, as in kernel/triton/fp8_blockscale_moe.py.
// Whole 128-blocks read the activations as fp32 even/odd halves (xe[m] = x[2m], xo[m] = x[2m+1]); a ragged tail reads the bf16 row x.
// 0x7F/0xFF (NaN in torch float8_e4m3fn) decode to +-480 in every kernel, as e4m3_decode does.
using fp8_block_dot_fn = float (*)(const uint8_t*, const float*, const float*, const bf16_t*,
                                   const bf16_t*, int, const float*);

constexpr int FP8_BLK = 128;  // K elements covered by one weight scale

inline float fp8_block_tail(const uint8_t* w, const bf16_t* x, int k0, int K, const float* e4m3) {
  float blk = 0.0f;
  for (int k = k0; k < K; ++k) blk += e4m3[w[k]] * bf16_to_f32(x[k]);
  return blk;
}

float dot_fp8_block_scalar(const uint8_t* w, const float* xe, const float* xo, const bf16_t* x,
                           const bf16_t* s, int K, const float* e4m3) {
  float acc = 0.0f;
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    // 8 independent sums: a single running sum is bound by the add latency
    float a[8] = {};
    const uint8_t* wb = w + k0;
    const float* pe = xe + k0 / 2;
    const float* po = xo + k0 / 2;
    for (int j = 0; j < FP8_BLK / 2; j += 4)
      for (int l = 0; l < 4; ++l) {
        a[2 * l] += e4m3[wb[2 * (j + l)]] * pe[j + l];
        a[2 * l + 1] += e4m3[wb[2 * (j + l) + 1]] * po[j + l];
      }
    acc += (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))) *
           bf16_to_f32(s[b]);
  }
  if (k0 < K) acc += fp8_block_tail(w, x, k0, K, e4m3) * bf16_to_f32(s[b]);
  return acc;
}

#if CPU_MOE_X86
// -------------------- Pure SSE2 16-wide 8-bit FP8-E4M3 -> BF16 -> FP32 --------------------
// Every FP8-E4M3 value (normals + all subnormals + +-480) is bit-exact in BF16!
// In 8-bit lanes (16 weights at once!):
//   Normal (e>=1): bf_hi = ((abs_b >> 4) + 60) | sgn_b, bf_lo = (raw << 4) & 0xF0.
//   Subnormal (e==0): abs_b>>4 == 0 so norm_hi is ALREADY 0x3C (2^-6)! Setting bit 7 in bf_lo
//   gives +-2^-6*(1 + man/8); subtracting corr (+-2^-6 when is_sub else 0) yields exact +-2^-6*(man/8).
// Uses contiguous fp32 activations (passed via `xe` pointer!) so ZERO deinterleave shuffles!
CPU_MOE_TARGET("sse2")
static inline void fp8_decode16_sse2(const uint8_t* ptr,
                                     __m128i zero, __m128i m7f, __m128i m80,
                                     __m128i mf0, __m128i m07, __m128i k8, __m128i k60, __m128i k3c,
                                     __m128& w0, __m128& w1, __m128& w2, __m128& w3) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
  const __m128i abs_b = _mm_and_si128(raw, m7f);
  const __m128i sgn_b = _mm_and_si128(raw, m80);
  const __m128i is_sub = _mm_cmplt_epi8(abs_b, k8);
  const __m128i norm_lo = _mm_and_si128(_mm_slli_epi16(raw, 4), mf0);
  const __m128i bf_hi = _mm_or_si128(_mm_add_epi8(_mm_and_si128(_mm_srli_epi16(abs_b, 4), m07), k60), sgn_b);
  // Real LLM FP8-E4M3 weights are 99.7% subnormal-free per 16-byte block: fast-path skips 12 SIMD ops
  // (including 4x FP sub_ps) while preserving 100% bit-exact subnormal decode when any lane has exp==0.
  if (__builtin_expect(_mm_movemask_epi8(is_sub) == 0, 1)) {
    const __m128i bf0 = _mm_unpacklo_epi8(norm_lo, bf_hi);
    const __m128i bf1 = _mm_unpackhi_epi8(norm_lo, bf_hi);
    w0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf0));
    w1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf0));
    w2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf1));
    w3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf1));
    return;
  }
  const __m128i bf_lo = _mm_or_si128(norm_lo, _mm_and_si128(is_sub, m80));
  const __m128i bf0 = _mm_unpacklo_epi8(bf_lo, bf_hi);
  const __m128i bf1 = _mm_unpackhi_epi8(bf_lo, bf_hi);
  w0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf0));
  w1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf0));
  w2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf1));
  w3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf1));
  const __m128i c_lo = _mm_and_si128(is_sub, m80);
  const __m128i c_hi = _mm_and_si128(is_sub, _mm_or_si128(k3c, sgn_b));
  const __m128i cb0 = _mm_unpacklo_epi8(c_lo, c_hi);
  const __m128i cb1 = _mm_unpackhi_epi8(c_lo, c_hi);
  w0 = _mm_sub_ps(w0, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, cb0)));
  w1 = _mm_sub_ps(w1, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, cb0)));
  w2 = _mm_sub_ps(w2, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, cb1)));
  w3 = _mm_sub_ps(w3, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, cb1)));
}

CPU_MOE_TARGET("sse2")
float dot_fp8_block_sse2(const uint8_t* w, const float* xf, const float* /*unused*/, const bf16_t* x,
                         const bf16_t* s, int K, const float* e4m3) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
  const __m128i m07 = _mm_set1_epi8(0x07);
  const __m128i k8  = _mm_set1_epi8(8);
  const __m128i k60 = _mm_set1_epi8(60);
  const __m128i k3c = _mm_set1_epi8(0x3C);
  __m128 total = _mm_setzero_ps();
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_T0);
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
    for (int j = 0; j < FP8_BLK; j += 16) {
      __m128 w0, w1, w2, w3;
      fp8_decode16_sse2(w + k0 + j, zero, m7f, m80, mf0, m07, k8, k60, k3c, w0, w1, w2, w3);
      const float* px = xf + k0 + j;
      a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(px +  0)));
      a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(px +  4)));
      a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(px +  8)));
      a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(px + 12)));
    }
    const __m128 blk = _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3));
    total = _mm_add_ps(total, _mm_mul_ps(blk, _mm_set1_ps(bf16_to_f32(s[b]))));
  }
  float acc = hsum128(total);
  if (k0 < K) acc += fp8_block_tail(w, x, k0, K, e4m3) * bf16_to_f32(s[b]);
  return acc;
}

CPU_MOE_TARGET("sse2")
void dot2_fp8_block_sse2(const uint8_t* w,
                         const float* xf0, const bf16_t* x0,
                         const float* xf1, const bf16_t* x1,
                         const bf16_t* s, int K, const float* e4m3, float& out0, float& out1) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
  const __m128i m07 = _mm_set1_epi8(0x07);
  const __m128i k8  = _mm_set1_epi8(8);
  const __m128i k60 = _mm_set1_epi8(60);
  const __m128i k3c = _mm_set1_epi8(0x3C);
  __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_T0);
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
    __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps(), b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
    for (int j = 0; j < FP8_BLK; j += 16) {
      __m128 w0, w1, w2, w3;
      fp8_decode16_sse2(w + k0 + j, zero, m7f, m80, mf0, m07, k8, k60, k3c, w0, w1, w2, w3);
      const float* p0 = xf0 + k0 + j;
      const float* p1 = xf1 + k0 + j;
      a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(p0 +  0)));
      b0 = _mm_add_ps(b0, _mm_mul_ps(w0, _mm_loadu_ps(p1 +  0)));
      a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(p0 +  4)));
      b1 = _mm_add_ps(b1, _mm_mul_ps(w1, _mm_loadu_ps(p1 +  4)));
      a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(p0 +  8)));
      b2 = _mm_add_ps(b2, _mm_mul_ps(w2, _mm_loadu_ps(p1 +  8)));
      a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(p0 + 12)));
      b3 = _mm_add_ps(b3, _mm_mul_ps(w3, _mm_loadu_ps(p1 + 12)));
    }
    const __m128 sc_v = _mm_set1_ps(bf16_to_f32(s[b]));
    tot0 = _mm_add_ps(tot0, _mm_mul_ps(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)), sc_v));
    tot1 = _mm_add_ps(tot1, _mm_mul_ps(_mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3)), sc_v));
  }
  float r0 = hsum128(tot0), r1 = hsum128(tot1);
  if (k0 < K) {
    const float sc_t = bf16_to_f32(s[b]);
    r0 += fp8_block_tail(w, x0, k0, K, e4m3) * sc_t;
    r1 += fp8_block_tail(w, x1, k0, K, e4m3) * sc_t;
  }
  out0 = r0;
  out1 = r1;
}

CPU_MOE_TARGET("sse2")
void dot_multi_fp8_block_sse2(const uint8_t* w,
                              const float* const* xf_ptrs,
                              const bf16_t* const* x_ptrs,
                              int m, const bf16_t* s, int K, const float* e4m3,
                              float* outs, int out_stride) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
  const __m128i m07 = _mm_set1_epi8(0x07);
  const __m128i k8  = _mm_set1_epi8(8);
  const __m128i k60 = _mm_set1_epi8(60);
  const __m128i k3c = _mm_set1_epi8(0x3C);
  __m128 tots[kMaxMultiTokens];
  for (int j = 0; j < m; ++j) tots[j] = _mm_setzero_ps();
  alignas(16) float w_blk[FP8_BLK];
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_NTA);
    for (int j = 0; j < FP8_BLK; j += 16) {
      __m128 w0, w1, w2, w3;
      fp8_decode16_sse2(w + k0 + j, zero, m7f, m80, mf0, m07, k8, k60, k3c, w0, w1, w2, w3);
      _mm_store_ps(w_blk + j +  0, w0);
      _mm_store_ps(w_blk + j +  4, w1);
      _mm_store_ps(w_blk + j +  8, w2);
      _mm_store_ps(w_blk + j + 12, w3);
    }
    const __m128 sc_v = _mm_set1_ps(bf16_to_f32(s[b]));
    int t = 0;
    for (; t + 3 <= m; t += 3) {
      const float *p0 = xf_ptrs[t] + k0, *p1 = xf_ptrs[t + 1] + k0, *p2 = xf_ptrs[t + 2] + k0;
      __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
      __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps(), b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
      __m128 c0 = _mm_setzero_ps(), c1 = _mm_setzero_ps(), c2 = _mm_setzero_ps(), c3 = _mm_setzero_ps();
      for (int j = 0; j < FP8_BLK; j += 16) {
        const __m128 w0 = _mm_load_ps(w_blk + j +  0);
        a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(p0 + j +  0)));
        b0 = _mm_add_ps(b0, _mm_mul_ps(w0, _mm_loadu_ps(p1 + j +  0)));
        c0 = _mm_add_ps(c0, _mm_mul_ps(w0, _mm_loadu_ps(p2 + j +  0)));
        const __m128 w1 = _mm_load_ps(w_blk + j +  4);
        a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(p0 + j +  4)));
        b1 = _mm_add_ps(b1, _mm_mul_ps(w1, _mm_loadu_ps(p1 + j +  4)));
        c1 = _mm_add_ps(c1, _mm_mul_ps(w1, _mm_loadu_ps(p2 + j +  4)));
        const __m128 w2 = _mm_load_ps(w_blk + j +  8);
        a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(p0 + j +  8)));
        b2 = _mm_add_ps(b2, _mm_mul_ps(w2, _mm_loadu_ps(p1 + j +  8)));
        c2 = _mm_add_ps(c2, _mm_mul_ps(w2, _mm_loadu_ps(p2 + j +  8)));
        const __m128 w3 = _mm_load_ps(w_blk + j + 12);
        a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(p0 + j + 12)));
        b3 = _mm_add_ps(b3, _mm_mul_ps(w3, _mm_loadu_ps(p1 + j + 12)));
        c3 = _mm_add_ps(c3, _mm_mul_ps(w3, _mm_loadu_ps(p2 + j + 12)));
      }
      tots[t]     = _mm_add_ps(tots[t],     _mm_mul_ps(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)), sc_v));
      tots[t + 1] = _mm_add_ps(tots[t + 1], _mm_mul_ps(_mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3)), sc_v));
      tots[t + 2] = _mm_add_ps(tots[t + 2], _mm_mul_ps(_mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3)), sc_v));
    }
    for (; t < m; ++t) {
      const float* p0 = xf_ptrs[t] + k0;
      __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
      for (int j = 0; j < FP8_BLK; j += 16) {
        a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_load_ps(w_blk + j +  0), _mm_loadu_ps(p0 + j +  0)));
        a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_load_ps(w_blk + j +  4), _mm_loadu_ps(p0 + j +  4)));
        a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_load_ps(w_blk + j +  8), _mm_loadu_ps(p0 + j +  8)));
        a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_load_ps(w_blk + j + 12), _mm_loadu_ps(p0 + j + 12)));
      }
      tots[t] = _mm_add_ps(tots[t], _mm_mul_ps(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)), sc_v));
    }
  }
  const float sc_tail = (k0 < K) ? bf16_to_f32(s[b]) : 0.0f;
  for (int t = 0; t < m; ++t) {
    float r = hsum128(tots[t]);
    if (k0 < K) r += fp8_block_tail(w, x_ptrs[t], k0, K, e4m3) * sc_tail;
    outs[t * out_stride] = r;
  }
}

// ---------------- SSSE3 + SSE4.1 + SSE4.2 16-wide 8-bit FP8-E4M3 -> BF16 (ZERO sub_ps!) ----------------
CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline float hsum128_fp8_sse42(__m128 v) {
  v = _mm_add_ps(v, _mm_movehl_ps(v, v));
  v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55));
  return _mm_cvtss_f32(v);
}

// Exact BF16 low/high bytes for FP8-E4M3 subnormals abs_b in 0..7 (upper 8 entries unused).
alignas(16) const uint8_t kFp8SubBfLo[16] = {0x00, 0x00, 0x80, 0xC0, 0x00, 0x20, 0x40, 0x60, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(16) const uint8_t kFp8SubBfHi[16] = {0x00, 0x3B, 0x3B, 0x3B, 0x3C, 0x3C, 0x3C, 0x3C, 0, 0, 0, 0, 0, 0, 0, 0};

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline void fp8_decode16_sse42(const uint8_t* ptr,
                                      __m128i zero, __m128i m7f, __m128i m80,
                                      __m128i mf0, __m128i m07, __m128i k8, __m128i k60,
                                      __m128i sub_lo_lut, __m128i sub_hi_lut,
                                      __m128& w0, __m128& w1, __m128& w2, __m128& w3) {
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
  const __m128i abs_b = _mm_and_si128(raw, m7f);
  const __m128i sgn_b = _mm_and_si128(raw, m80);
  const __m128i is_sub = _mm_cmplt_epi8(abs_b, k8);
  __m128i bf_lo = _mm_and_si128(_mm_slli_epi16(raw, 4), mf0);
  __m128i norm_hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(abs_b, 4), m07), k60);
  if (__builtin_expect(_mm_movemask_epi8(is_sub) != 0, 0)) {
    bf_lo = _mm_blendv_epi8(bf_lo, _mm_shuffle_epi8(sub_lo_lut, abs_b), is_sub);
    norm_hi = _mm_blendv_epi8(norm_hi, _mm_shuffle_epi8(sub_hi_lut, abs_b), is_sub);
  }
  const __m128i bf_hi = _mm_or_si128(norm_hi, sgn_b);
  const __m128i bf0 = _mm_unpacklo_epi8(bf_lo, bf_hi);
  const __m128i bf1 = _mm_unpackhi_epi8(bf_lo, bf_hi);
  w0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf0));
  w1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf0));
  w2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf1));
  w3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf1));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
float dot_fp8_block_sse42(const uint8_t* w, const float* xf, const float* /*unused*/, const bf16_t* x,
                          const bf16_t* s, int K, const float* e4m3) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
  const __m128i m07 = _mm_set1_epi8(0x07);
  const __m128i k8  = _mm_set1_epi8(8);
  const __m128i k60 = _mm_set1_epi8(60);
  const __m128i sub_lo_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kFp8SubBfLo));
  const __m128i sub_hi_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kFp8SubBfHi));
  __m128 total = _mm_setzero_ps();
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_T0);
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
    for (int j = 0; j < FP8_BLK; j += 16) {
      __m128 w0, w1, w2, w3;
      fp8_decode16_sse42(w + k0 + j, zero, m7f, m80, mf0, m07, k8, k60, sub_lo_lut, sub_hi_lut, w0, w1, w2, w3);
      const float* px = xf + k0 + j;
      a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(px +  0)));
      a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(px +  4)));
      a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(px +  8)));
      a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(px + 12)));
    }
    const __m128 blk = _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3));
    total = _mm_add_ps(total, _mm_mul_ps(blk, _mm_set1_ps(bf16_to_f32(s[b]))));
  }
  float acc = hsum128_fp8_sse42(total);
  if (k0 < K) acc += fp8_block_tail(w, x, k0, K, e4m3) * bf16_to_f32(s[b]);
  return acc;
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void dot2_fp8_block_sse42(const uint8_t* w,
                          const float* xf0, const bf16_t* x0,
                          const float* xf1, const bf16_t* x1,
                          const bf16_t* s, int K, const float* e4m3, float& out0, float& out1) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
  const __m128i m07 = _mm_set1_epi8(0x07);
  const __m128i k8  = _mm_set1_epi8(8);
  const __m128i k60 = _mm_set1_epi8(60);
  const __m128i sub_lo_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kFp8SubBfLo));
  const __m128i sub_hi_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kFp8SubBfHi));
  __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_T0);
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
    __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps(), b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
    for (int j = 0; j < FP8_BLK; j += 16) {
      __m128 w0, w1, w2, w3;
      fp8_decode16_sse42(w + k0 + j, zero, m7f, m80, mf0, m07, k8, k60, sub_lo_lut, sub_hi_lut, w0, w1, w2, w3);
      const float* p0 = xf0 + k0 + j;
      const float* p1 = xf1 + k0 + j;
      a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(p0 +  0)));
      b0 = _mm_add_ps(b0, _mm_mul_ps(w0, _mm_loadu_ps(p1 +  0)));
      a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(p0 +  4)));
      b1 = _mm_add_ps(b1, _mm_mul_ps(w1, _mm_loadu_ps(p1 +  4)));
      a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(p0 +  8)));
      b2 = _mm_add_ps(b2, _mm_mul_ps(w2, _mm_loadu_ps(p1 +  8)));
      a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(p0 + 12)));
      b3 = _mm_add_ps(b3, _mm_mul_ps(w3, _mm_loadu_ps(p1 + 12)));
    }
    const __m128 sc_v = _mm_set1_ps(bf16_to_f32(s[b]));
    tot0 = _mm_add_ps(tot0, _mm_mul_ps(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)), sc_v));
    tot1 = _mm_add_ps(tot1, _mm_mul_ps(_mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3)), sc_v));
  }
  float r0 = hsum128_fp8_sse42(tot0), r1 = hsum128_fp8_sse42(tot1);
  if (k0 < K) {
    const float sc_t = bf16_to_f32(s[b]);
    r0 += fp8_block_tail(w, x0, k0, K, e4m3) * sc_t;
    r1 += fp8_block_tail(w, x1, k0, K, e4m3) * sc_t;
  }
  out0 = r0;
  out1 = r1;
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void dot_multi_fp8_block_sse42(const uint8_t* w,
                               const float* const* xf_ptrs,
                               const bf16_t* const* x_ptrs,
                               int m, const bf16_t* s, int K, const float* e4m3,
                               float* outs, int out_stride) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
  const __m128i m07 = _mm_set1_epi8(0x07);
  const __m128i k8  = _mm_set1_epi8(8);
  const __m128i k60 = _mm_set1_epi8(60);
  const __m128i sub_lo_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kFp8SubBfLo));
  const __m128i sub_hi_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kFp8SubBfHi));
  __m128 tots[kMaxMultiTokens];
  for (int j = 0; j < m; ++j) tots[j] = _mm_setzero_ps();
  alignas(16) float w_blk[FP8_BLK];
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_NTA);
    for (int j = 0; j < FP8_BLK; j += 16) {
      __m128 w0, w1, w2, w3;
      fp8_decode16_sse42(w + k0 + j, zero, m7f, m80, mf0, m07, k8, k60, sub_lo_lut, sub_hi_lut, w0, w1, w2, w3);
      _mm_store_ps(w_blk + j +  0, w0);
      _mm_store_ps(w_blk + j +  4, w1);
      _mm_store_ps(w_blk + j +  8, w2);
      _mm_store_ps(w_blk + j + 12, w3);
    }
    const __m128 sc_v = _mm_set1_ps(bf16_to_f32(s[b]));
    int t = 0;
    for (; t + 3 <= m; t += 3) {
      const float *p0 = xf_ptrs[t] + k0, *p1 = xf_ptrs[t + 1] + k0, *p2 = xf_ptrs[t + 2] + k0;
      __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
      __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps(), b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
      __m128 c0 = _mm_setzero_ps(), c1 = _mm_setzero_ps(), c2 = _mm_setzero_ps(), c3 = _mm_setzero_ps();
      for (int j = 0; j < FP8_BLK; j += 16) {
        const __m128 w0 = _mm_load_ps(w_blk + j +  0);
        a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(p0 + j +  0)));
        b0 = _mm_add_ps(b0, _mm_mul_ps(w0, _mm_loadu_ps(p1 + j +  0)));
        c0 = _mm_add_ps(c0, _mm_mul_ps(w0, _mm_loadu_ps(p2 + j +  0)));
        const __m128 w1 = _mm_load_ps(w_blk + j +  4);
        a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(p0 + j +  4)));
        b1 = _mm_add_ps(b1, _mm_mul_ps(w1, _mm_loadu_ps(p1 + j +  4)));
        c1 = _mm_add_ps(c1, _mm_mul_ps(w1, _mm_loadu_ps(p2 + j +  4)));
        const __m128 w2 = _mm_load_ps(w_blk + j +  8);
        a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(p0 + j +  8)));
        b2 = _mm_add_ps(b2, _mm_mul_ps(w2, _mm_loadu_ps(p1 + j +  8)));
        c2 = _mm_add_ps(c2, _mm_mul_ps(w2, _mm_loadu_ps(p2 + j +  8)));
        const __m128 w3 = _mm_load_ps(w_blk + j + 12);
        a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(p0 + j + 12)));
        b3 = _mm_add_ps(b3, _mm_mul_ps(w3, _mm_loadu_ps(p1 + j + 12)));
        c3 = _mm_add_ps(c3, _mm_mul_ps(w3, _mm_loadu_ps(p2 + j + 12)));
      }
      tots[t]     = _mm_add_ps(tots[t],     _mm_mul_ps(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)), sc_v));
      tots[t + 1] = _mm_add_ps(tots[t + 1], _mm_mul_ps(_mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3)), sc_v));
      tots[t + 2] = _mm_add_ps(tots[t + 2], _mm_mul_ps(_mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3)), sc_v));
    }
    for (; t < m; ++t) {
      const float* p0 = xf_ptrs[t] + k0;
      __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
      for (int j = 0; j < FP8_BLK; j += 16) {
        a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_load_ps(w_blk + j +  0), _mm_loadu_ps(p0 + j +  0)));
        a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_load_ps(w_blk + j +  4), _mm_loadu_ps(p0 + j +  4)));
        a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_load_ps(w_blk + j +  8), _mm_loadu_ps(p0 + j +  8)));
        a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_load_ps(w_blk + j + 12), _mm_loadu_ps(p0 + j + 12)));
      }
      tots[t] = _mm_add_ps(tots[t], _mm_mul_ps(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)), sc_v));
    }
  }
  const float sc_tail = (k0 < K) ? bf16_to_f32(s[b]) : 0.0f;
  for (int t = 0; t < m; ++t) {
    float r = hsum128_fp8_sse42(tots[t]);
    if (k0 < K) r += fp8_block_tail(w, x_ptrs[t], k0, K, e4m3) * sc_tail;
    outs[t * out_stride] = r;
  }
}
// A byte b read as fp16 bits (b & 0x80) << 8 | (b & 0x7F) << 7 is its e4m3 value times 2^-8, subnormals included, so the block scale carries the 256.
// In a 16-bit lane holding bytes (2m, 2m+1), srai 1 then & 0xBF80 builds that for byte 2m+1; a left shift by 8 first does byte 2m. Every AVX2 CPU has F16C.
CPU_MOE_TARGET("avx2,fma,f16c")
float dot_fp8_block_avx2(const uint8_t* w, const float* xe, const float* xo, const bf16_t* x,
                         const bf16_t* s, int K, const float* e4m3) {
  const __m256i keep = _mm256_set1_epi16((short)0xBF80);
  __m256 total = _mm256_setzero_ps();
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_T0);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int j = 0; j < FP8_BLK; j += 32) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k0 + j));
      const __m256i odd = _mm256_and_si256(_mm256_srai_epi16(v, 1), keep);
      const __m256i even = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v, 8), 1), keep);
      const float* pe = xe + (k0 + j) / 2;
      const float* po = xo + (k0 + j) / 2;
      a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(even)), _mm256_loadu_ps(pe), a0);
      a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(even, 1)), _mm256_loadu_ps(pe + 8), a1);
      a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(odd)), _mm256_loadu_ps(po), a2);
      a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(odd, 1)), _mm256_loadu_ps(po + 8), a3);
    }
    const __m256 blk = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    total = _mm256_fmadd_ps(blk, _mm256_set1_ps(bf16_to_f32(s[b]) * 256.0f), total);
  }
  float acc = hsum256(total);
  if (k0 < K) acc += fp8_block_tail(w, x, k0, K, e4m3) * bf16_to_f32(s[b]);
  return acc;
}

// Dual-token register-reused AVX2 FP8 block dot: decodes each 32B FP8 weight chunk ONCE into registers
// and accumulates into 2 tokens simultaneously with the EXACT same 4-way FMA tree per token (0 ULP diff!).
CPU_MOE_TARGET("avx2,fma,f16c")
void dot2_fp8_block_avx2(const uint8_t* w,
                         const float* xe0, const float* xo0, const bf16_t* x0,
                         const float* xe1, const float* xo1, const bf16_t* x1,
                         const bf16_t* s, int K, const float* e4m3, float& out0, float& out1) {
  const __m256i keep = _mm256_set1_epi16((short)0xBF80);
  __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_T0);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    for (int j = 0; j < FP8_BLK; j += 32) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k0 + j));
      const __m256i odd = _mm256_and_si256(_mm256_srai_epi16(v, 1), keep);
      const __m256i even = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v, 8), 1), keep);
      const __m256 we0 = _mm256_cvtph_ps(_mm256_castsi256_si128(even));
      const __m256 we1 = _mm256_cvtph_ps(_mm256_extracti128_si256(even, 1));
      const __m256 wo0 = _mm256_cvtph_ps(_mm256_castsi256_si128(odd));
      const __m256 wo1 = _mm256_cvtph_ps(_mm256_extracti128_si256(odd, 1));
      const int off = (k0 + j) / 2;
      a0 = _mm256_fmadd_ps(we0, _mm256_loadu_ps(xe0 + off), a0);
      a1 = _mm256_fmadd_ps(we1, _mm256_loadu_ps(xe0 + off + 8), a1);
      a2 = _mm256_fmadd_ps(wo0, _mm256_loadu_ps(xo0 + off), a2);
      a3 = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xo0 + off + 8), a3);
      b0 = _mm256_fmadd_ps(we0, _mm256_loadu_ps(xe1 + off), b0);
      b1 = _mm256_fmadd_ps(we1, _mm256_loadu_ps(xe1 + off + 8), b1);
      b2 = _mm256_fmadd_ps(wo0, _mm256_loadu_ps(xo1 + off), b2);
      b3 = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xo1 + off + 8), b3);
    }
    const __m256 sc_v = _mm256_set1_ps(bf16_to_f32(s[b]) * 256.0f);
    tot0 = _mm256_fmadd_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), sc_v, tot0);
    tot1 = _mm256_fmadd_ps(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)), sc_v, tot1);
  }
  float r0 = hsum256(tot0), r1 = hsum256(tot1);
  if (k0 < K) {
    const float sc_t = bf16_to_f32(s[b]);
    r0 += fp8_block_tail(w, x0, k0, K, e4m3) * sc_t;
    r1 += fp8_block_tail(w, x1, k0, K, e4m3) * sc_t;
  }
  out0 = r0;
  out1 = r1;
}

// Multi-token (m >= 3) single-unpack AVX2 FP8 block dot: decodes each 128-byte FP8 block ONCE into
// 512B L1d stack scratch and accumulates 3/2/1-token register groups (<= 13 YMMs, 0 spills, 0 ULP diff!).
CPU_MOE_TARGET("avx2,fma,f16c")
void dot_multi_fp8_block_avx2(const uint8_t* w,
                              const float* const* xe_ptrs,
                              const float* const* xo_ptrs,
                              const bf16_t* const* x_ptrs,
                              int m, const bf16_t* s, int K, const float* e4m3,
                              float* outs, int out_stride) {
  const __m256i keep = _mm256_set1_epi16((short)0xBF80);
  __m256 tots[kMaxMultiTokens];
  for (int j = 0; j < m; ++j) tots[j] = _mm256_setzero_ps();
  alignas(32) float we_blk[64];
  alignas(32) float wo_blk[64];
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_NTA);
    for (int j = 0; j < FP8_BLK; j += 32) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k0 + j));
      const __m256i odd = _mm256_and_si256(_mm256_srai_epi16(v, 1), keep);
      const __m256i even = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v, 8), 1), keep);
      const int woff = j / 2;
      _mm256_store_ps(we_blk + woff, _mm256_cvtph_ps(_mm256_castsi256_si128(even)));
      _mm256_store_ps(we_blk + woff + 8, _mm256_cvtph_ps(_mm256_extracti128_si256(even, 1)));
      _mm256_store_ps(wo_blk + woff, _mm256_cvtph_ps(_mm256_castsi256_si128(odd)));
      _mm256_store_ps(wo_blk + woff + 8, _mm256_cvtph_ps(_mm256_extracti128_si256(odd, 1)));
    }
    const __m256 sc_v = _mm256_set1_ps(bf16_to_f32(s[b]) * 256.0f);
    const int base_off = k0 / 2;
    int t = 0;
    for (; t + 3 <= m; t += 3) {
      const float *xe0 = xe_ptrs[t] + base_off, *xo0 = xo_ptrs[t] + base_off;
      const float *xe1 = xe_ptrs[t + 1] + base_off, *xo1 = xo_ptrs[t + 1] + base_off;
      const float *xe2 = xe_ptrs[t + 2] + base_off, *xo2 = xo_ptrs[t + 2] + base_off;
      __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
      __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
      for (int woff = 0; woff < 64; woff += 16) {
        const __m256 we0 = _mm256_load_ps(we_blk + woff);
        a0 = _mm256_fmadd_ps(we0, _mm256_loadu_ps(xe0 + woff), a0);
        b0 = _mm256_fmadd_ps(we0, _mm256_loadu_ps(xe1 + woff), b0);
        c0 = _mm256_fmadd_ps(we0, _mm256_loadu_ps(xe2 + woff), c0);
        const __m256 we1 = _mm256_load_ps(we_blk + woff + 8);
        a1 = _mm256_fmadd_ps(we1, _mm256_loadu_ps(xe0 + woff + 8), a1);
        b1 = _mm256_fmadd_ps(we1, _mm256_loadu_ps(xe1 + woff + 8), b1);
        c1 = _mm256_fmadd_ps(we1, _mm256_loadu_ps(xe2 + woff + 8), c1);
        const __m256 wo0 = _mm256_load_ps(wo_blk + woff);
        a2 = _mm256_fmadd_ps(wo0, _mm256_loadu_ps(xo0 + woff), a2);
        b2 = _mm256_fmadd_ps(wo0, _mm256_loadu_ps(xo1 + woff), b2);
        c2 = _mm256_fmadd_ps(wo0, _mm256_loadu_ps(xo2 + woff), c2);
        const __m256 wo1 = _mm256_load_ps(wo_blk + woff + 8);
        a3 = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xo0 + woff + 8), a3);
        b3 = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xo1 + woff + 8), b3);
        c3 = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xo2 + woff + 8), c3);
      }
      tots[t]     = _mm256_fmadd_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), sc_v, tots[t]);
      tots[t + 1] = _mm256_fmadd_ps(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)), sc_v, tots[t + 1]);
      tots[t + 2] = _mm256_fmadd_ps(_mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)), sc_v, tots[t + 2]);
    }
    for (; t < m; ++t) {
      const float *xe0 = xe_ptrs[t] + base_off, *xo0 = xo_ptrs[t] + base_off;
      __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
      for (int woff = 0; woff < 64; woff += 16) {
        a0 = _mm256_fmadd_ps(_mm256_load_ps(we_blk + woff),     _mm256_loadu_ps(xe0 + woff),     a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(we_blk + woff + 8), _mm256_loadu_ps(xe0 + woff + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(wo_blk + woff),     _mm256_loadu_ps(xo0 + woff),     a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(wo_blk + woff + 8), _mm256_loadu_ps(xo0 + woff + 8), a3);
      }
      tots[t] = _mm256_fmadd_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), sc_v, tots[t]);
    }
  }
  const float sc_tail = (k0 < K) ? bf16_to_f32(s[b]) : 0.0f;
  for (int t = 0; t < m; ++t) {
    float r = hsum256(tots[t]);
    if (k0 < K) r += fp8_block_tail(w, x_ptrs[t], k0, K, e4m3) * sc_tail;
    outs[t * out_stride] = r;
  }
}

CPU_MOE_TARGET("avx512f,avx2,fma,f16c")
float dot_fp8_block_avx512f(const uint8_t* w, const float* xe, const float* xo, const bf16_t* x,
                            const bf16_t* s, int K, const float* e4m3) {
  const __m256i keep = _mm256_set1_epi16((short)0xBF80);
  __m512 total = _mm512_setzero_ps();
  int b = 0, k0 = 0;
  for (; k0 + FP8_BLK <= K; k0 += FP8_BLK, ++b) {
    _mm_prefetch(reinterpret_cast<const char*>(w + k0) + PF_AHEAD, _MM_HINT_T0);
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    for (int j = 0; j < FP8_BLK; j += 64) {
      const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k0 + j));
      const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k0 + j + 32));
      const __m256i o0 = _mm256_and_si256(_mm256_srai_epi16(v0, 1), keep);
      const __m256i e0 = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v0, 8), 1), keep);
      const __m256i o1 = _mm256_and_si256(_mm256_srai_epi16(v1, 1), keep);
      const __m256i e1 = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v1, 8), 1), keep);
      const float* pe = xe + (k0 + j) / 2;
      const float* po = xo + (k0 + j) / 2;
      a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(e0), _mm512_loadu_ps(pe), a0);
      a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(o0), _mm512_loadu_ps(po), a1);
      a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(e1), _mm512_loadu_ps(pe + 16), a2);
      a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(o1), _mm512_loadu_ps(po + 16), a3);
    }
    const __m512 blk = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
    total = _mm512_fmadd_ps(blk, _mm512_set1_ps(bf16_to_f32(s[b]) * 256.0f), total);
  }
  float acc = _mm512_reduce_add_ps(total);
  if (k0 < K) acc += fp8_block_tail(w, x, k0, K, e4m3) * bf16_to_f32(s[b]);
  return acc;
}
#endif  // CPU_MOE_X86

fp8_block_dot_fn select_fp8_block_dot(IsaTier t) {
#if CPU_MOE_X86
  // the avx512bf16 tier keeps the fp32 kernel: on Sapphire Rapids it is faster than widening to bf16 for dpbf16
  if (t >= ISA_AVX512) return dot_fp8_block_avx512f;
  if (t >= ISA_AVX2) return dot_fp8_block_avx2;
  if (t >= ISA_SSE42) return dot_fp8_block_sse42;
  if (t >= ISA_SSE2) return dot_fp8_block_sse2;
#endif
  (void)t;
  return dot_fp8_block_scalar;
}

class Fp8BlockFormat final : public MoeFormat {
 public:
  Fp8BlockFormat(const MoeParams& p, const FormatArgs& a)
      : MoeFormat(p), isa_(pick_isa()), dot_(select_fp8_block_dot(isa_)) {
    gate_up_ = a.bank("gate_up");
    gu_scale_ = a.bank("gate_up_scale");
    down_ = a.bank("down");
    dn_scale_ = a.bank("down_scale");
    gu_scale_stride_ = a.option("gu_scale_stride");
    dn_scale_stride_ = a.option("dn_scale_stride");
    const size_t tokens = p.max_tokens, routes = (size_t)p.max_tokens * p.top_k;
    use_contig_act_ = (isa_ == ISA_SSE2 || isa_ == ISA_SSE42);
    if (use_contig_act_) {
      xe_.resize(tokens * p.H);
      ge_.resize(routes * p.I);
    } else {
      xe_.resize(tokens * (p.H / 2));
      xo_.resize(tokens * (p.H / 2));
      ge_.resize(routes * (p.I / 2));
      go_.resize(routes * (p.I / 2));
    }
    for (int i = 0; i < 256; ++i) e4m3_lut_[i] = e4m3_decode((uint8_t)i);
  }

  std::string isa_name() const override { return tier_name(isa_); }


  void prep_input(int tok, const bf16_t* x) override {
    if (use_contig_act_) {
      widen_bf16_row_f32(x, xe_.data() + (size_t)tok * p.H, p.H, isa_);
      return;
    }
    deinterleave_bf16_f32(x, xe_.data() + (size_t)tok * (p.H / 2), xo_.data() + (size_t)tok * (p.H / 2), p.H, isa_);
  }

  bool preps_inter() const override { return true; }

  void prep_inter(int64_t r, bf16_t* g) override {
    if (use_contig_act_) {
      widen_bf16_row_f32(g, ge_.data() + (size_t)r * p.I, p.I, isa_);
      return;
    }
    deinterleave_bf16_f32(g, ge_.data() + (size_t)r * (p.I / 2), go_.data() + (size_t)r * (p.I / 2), p.I, isa_);
  }

  // The halves cover whole 128-blocks; the bf16 row covers a ragged tail.
  void gate_up(int layer, int e, int tok, int i0, int i1, const bf16_t* x, float w_in,
               bf16_t* g) const override {
    const int H = p.H, I = p.I;
    const uint8_t* packed = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const bf16_t* scale = static_cast<const bf16_t*>(tbl_at(gu_scale_, layer));
    const float* xe = use_contig_act_ ? (xe_.data() + (size_t)tok * H) : (xe_.data() + (size_t)tok * (H / 2));
    const float* xo = use_contig_act_ ? nullptr : (xo_.data() + (size_t)tok * (H / 2));
    gated_rows(p, i0, i1, w_in, g, [&](int row) {
      const uint8_t* w = packed + ((size_t)e * (2 * I) + row) * (size_t)H;
      const bf16_t* sc = scale + ((size_t)e * ((2 * I + FP8_BLK - 1) / FP8_BLK) + row / FP8_BLK) *
                                     (size_t)gu_scale_stride_;
      return dot_(w, xe, xo, x, sc, H, e4m3_lut_);
    });
  }

  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const int H = p.H, I = p.I;
    const uint8_t* packed = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const bf16_t* scale = static_cast<const bf16_t*>(tbl_at(dn_scale_, layer));
    for (int h = h0; h < h1; ++h) {
      for (int j = 0; j < n; ++j) {
        const size_t e = (size_t)routes[j].e, r = (size_t)routes[j].r;
        const uint8_t* w = packed + (e * H + h) * (size_t)I;
        const bf16_t* sc = scale + (e * ((H + FP8_BLK - 1) / FP8_BLK) + h / FP8_BLK) *
                                       (size_t)dn_scale_stride_;
        const float* ge = use_contig_act_ ? (ge_.data() + r * I) : (ge_.data() + r * (I / 2));
        const float* go = use_contig_act_ ? nullptr : (go_.data() + r * (I / 2));
        out[j * kRowBlock + h - h0] = dot_(w, ge, go, routes[j].g, sc, I, e4m3_lut_);
      }
    }
  }

  void gate_up_multi(int layer, int e, const MultiTokRoute* items, int m, int i0, int i1) const override {
    if (m == 1) {
      gate_up(layer, e, items[0].tok, i0, i1, items[0].x, items[0].w_in, items[0].g_out);
      return;
    }
    const int H = p.H, I = p.I;
    const uint8_t* packed = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const bf16_t* scale = static_cast<const bf16_t*>(tbl_at(gu_scale_, layer));
    const bool clamped = p.act == ACT_SWIGLUOAI || p.act == ACT_SWIGLU_CLAMP;
    const float up_bias = p.act == ACT_SWIGLUOAI ? 1.0f : 0.0f;
    const float lim = p.swiglu_limit, alpha = p.swiglu_alpha;
    const float* xe_p[kMaxMultiTokens];
    const float* xo_p[kMaxMultiTokens];
    const bf16_t* x_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) {
      if (use_contig_act_) {
        xe_p[k] = xe_.data() + (size_t)items[k].tok * H;
        xo_p[k] = nullptr;
      } else {
        const size_t tk = (size_t)items[k].tok * (H / 2);
        xe_p[k] = xe_.data() + tk;
        xo_p[k] = xo_.data() + tk;
      }
      x_p[k]  = items[k].x;
    }
    for (int i = i0; i < i1; ++i) {
      const uint8_t* w_g = packed + ((size_t)e * (2 * I) + i) * (size_t)H;
      const bf16_t* sc_g = scale + ((size_t)e * ((2 * I + FP8_BLK - 1) / FP8_BLK) + i / FP8_BLK) * (size_t)gu_scale_stride_;
      const uint8_t* w_u = packed + ((size_t)e * (2 * I) + (I + i)) * (size_t)H;
      const bf16_t* sc_u = scale + ((size_t)e * ((2 * I + FP8_BLK - 1) / FP8_BLK) + (I + i) / FP8_BLK) * (size_t)gu_scale_stride_;

      float gates[kMaxMultiTokens], ups[kMaxMultiTokens];
      eval_multi_row(w_g, xe_p, xo_p, x_p, m, sc_g, H, gates, 1);
      eval_multi_row(w_u, xe_p, xo_p, x_p, m, sc_u, H, ups, 1);
      for (int k = 0; k < m; ++k) {
        float gate = gates[k] * items[k].w_in;
        float up   = ups[k]   * items[k].w_in;
        if (clamped) {
          if (gate > lim) gate = lim;
          if (up > lim) up = lim;
          else if (up < -lim) up = -lim;
          const float glu = gate / (1.0f + std::exp(-gate * alpha));
          items[k].g_out[i] = f32_to_bf16(glu * (up + up_bias));
        } else {
          items[k].g_out[i] = f32_to_bf16(act_apply(p.act, gate) * up);
        }
      }
    }
  }

  void down_expert_multi(int layer, int e, const MultiTokRoute* items, int m, int h0, int h1, float* out) const override {
    const int H = p.H, I = p.I;
    const uint8_t* packed = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const bf16_t* scale = static_cast<const bf16_t*>(tbl_at(dn_scale_, layer));
    const float* ge_p[kMaxMultiTokens];
    const float* go_p[kMaxMultiTokens];
    const bf16_t* x_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) {
      if (use_contig_act_) {
        ge_p[k] = ge_.data() + (size_t)items[k].r * I;
        go_p[k] = nullptr;
      } else {
        const size_t rk = (size_t)items[k].r * (I / 2);
        ge_p[k] = ge_.data() + rk;
        go_p[k] = go_.data() + rk;
      }
      x_p[k]  = items[k].x;
    }
    for (int h = h0; h < h1; ++h) {
      const uint8_t* w = packed + ((size_t)e * H + h) * (size_t)I;
      const bf16_t* sc = scale + ((size_t)e * ((H + FP8_BLK - 1) / FP8_BLK) + h / FP8_BLK) * (size_t)dn_scale_stride_;
      eval_multi_row(w, ge_p, go_p, x_p, m, sc, I, out + (h - h0), kRowBlock);
    }
  }

 private:
  void eval_multi_row(const uint8_t* w, const float* const* xe_p, const float* const* xo_p,
                      const bf16_t* const* x_p, int m, const bf16_t* sc, int K,
                      float* outs, int out_stride) const {
    if (m == 1) {
      outs[0] = dot_(w, xe_p[0], xo_p[0], x_p[0], sc, K, e4m3_lut_);
      return;
    }
#if CPU_MOE_X86
    if (dot_ == dot_fp8_block_avx2) {
      if (m == 2) {
        dot2_fp8_block_avx2(w, xe_p[0], xo_p[0], x_p[0], xe_p[1], xo_p[1], x_p[1],
                            sc, K, e4m3_lut_, outs[0], outs[out_stride]);
      } else {
        dot_multi_fp8_block_avx2(w, xe_p, xo_p, x_p, m, sc, K, e4m3_lut_, outs, out_stride);
      }
      return;
    }
    if (dot_ == dot_fp8_block_sse42) {
      if (m == 2) {
        dot2_fp8_block_sse42(w, xe_p[0], x_p[0], xe_p[1], x_p[1],
                             sc, K, e4m3_lut_, outs[0], outs[out_stride]);
      } else {
        dot_multi_fp8_block_sse42(w, xe_p, x_p, m, sc, K, e4m3_lut_, outs, out_stride);
      }
      return;
    }
    if (dot_ == dot_fp8_block_sse2) {
      if (m == 2) {
        dot2_fp8_block_sse2(w, xe_p[0], x_p[0], xe_p[1], x_p[1],
                            sc, K, e4m3_lut_, outs[0], outs[out_stride]);
      } else {
        dot_multi_fp8_block_sse2(w, xe_p, x_p, m, sc, K, e4m3_lut_, outs, out_stride);
      }
      return;
    }
#endif
    for (int j = 0; j < m; ++j) outs[j * out_stride] = dot_(w, xe_p[j], xo_p[j], x_p[j], sc, K, e4m3_lut_);
  }

  IsaTier isa_;
  bool use_contig_act_ = false;
  fp8_block_dot_fn dot_;
  // e4m3 rows [E,2I,H] and [E,H,I] with one bf16 scale per 128x128 block.
  const uint64_t* gate_up_ = nullptr;
  const uint64_t* gu_scale_ = nullptr;
  const uint64_t* down_ = nullptr;
  const uint64_t* dn_scale_ = nullptr;
  // Row strides of the scale tensors, including any padding of the host bank layout.
  int64_t gu_scale_stride_ = 0, dn_scale_stride_ = 0;
  float e4m3_lut_[256];
  AlignedVector<float> xe_, xo_, ge_, go_;
};

}  // namespace

std::unique_ptr<MoeFormat> make_fp8_block_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<Fp8BlockFormat>(p, a);
}

}  // namespace freetoken::cpu_moe
