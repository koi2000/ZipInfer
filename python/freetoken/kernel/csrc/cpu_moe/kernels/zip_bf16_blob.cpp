// P2-A3: Unified Lossless ZipFloat 2-Blob BF16 CPU AVX2 MoE Format.
//
// Reads the EXACT same 161.2 GiB pinned 2-blob ZipFloat host banks as GPU
// OffloadMoeCache (`gate_up`: 4.469 MiB/expert, `down`: 2.250 MiB/expert,
// 1.395x lossless, 0 bit mismatches!), eliminating double host weights and
// disk-mmap page faults while increasing effective CPU RAM bandwidth by ~1.40x!

#include "../format.h"

#include <cstring>

namespace freetoken::cpu_moe {
namespace {

constexpr int64_t kGuOffP8  = 0LL;
constexpr int64_t kGuOffEc  = 3276800LL;               // 1280 * 2560
constexpr int64_t kGuOffLut = 3276800LL + 1228800LL;   // + 1280 * 960 = 4,505,600
constexpr int64_t kGuOffEo  = 4505600LL + 10240LL;     // + 1280 * 8   = 4,515,840
constexpr int64_t kGuOffEsc = 4515840LL + 5136LL;      // + 1284 * 4   = 4,520,976

constexpr int64_t kDnOffP8  = 0LL;
constexpr int64_t kDnOffEc  = 1638400LL;               // 2560 * 640
constexpr int64_t kDnOffLut = 1638400LL + 614400LL;    // + 2560 * 240 = 2,252,800
constexpr int64_t kDnOffEo  = 2252800LL + 20480LL;     // + 2560 * 8   = 2,273,280
constexpr int64_t kDnOffEsc = 2273280LL + 10256LL;     // + 2564 * 4   = 2,283,536

using zf_dot_fn = float (*)(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                            const uint8_t* esc, const float* xf, int K);

// Expands an 8-bit bit-plane byte into 8 bytes of {0, 1} packed in a uint64_t (2 KB in .rodata / L1d).
struct BitExpandTable {
  alignas(64) uint64_t t[256];
  constexpr BitExpandTable() : t{} {
    for (int m = 0; m < 256; ++m) {
      uint64_t v = 0;
      for (int j = 0; j < 8; ++j) {
        if ((m >> j) & 1) v |= (1ULL << (j * 8));
      }
      t[m] = v;
    }
  }
};
constexpr BitExpandTable kBitExpandTbl{};

inline float zf_u8_to_f32(uint32_t sm, uint32_t ex) {
  const uint32_t u32 = ((sm & 0x80u) << 24) | (ex << 23) | ((sm & 0x7Fu) << 16);
  float f;
  std::memcpy(&f, &u32, sizeof(f));
  return f;
}

float dot_zf_scalar(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                    const uint8_t* esc, const float* xf, int K) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  int eidx = 0;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int b = 0; b < plane; ++b) {
    if ((b & 7) == 0) __builtin_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, 0, 3);
    const uint8_t m0 = ec0[b], m1 = ec1[b], m2 = ec2[b];
    const uint64_t c8 = kBitExpandTbl.t[m0] | (kBitExpandTbl.t[m1] << 1) | (kBitExpandTbl.t[m2] << 2);
    const uint8_t em = static_cast<uint8_t>(m0 & m1 & m2);
    const uint8_t* pb = p8 + (b << 3);
    const float* xb = xf + (b << 3);
    if (__builtin_expect(em == 0u, 1)) {
      a0 += zf_u8_to_f32(pb[0], lut[(c8 >>  0) & 7u]) * xb[0];
      a1 += zf_u8_to_f32(pb[1], lut[(c8 >>  8) & 7u]) * xb[1];
      a2 += zf_u8_to_f32(pb[2], lut[(c8 >> 16) & 7u]) * xb[2];
      a3 += zf_u8_to_f32(pb[3], lut[(c8 >> 24) & 7u]) * xb[3];
      a0 += zf_u8_to_f32(pb[4], lut[(c8 >> 32) & 7u]) * xb[4];
      a1 += zf_u8_to_f32(pb[5], lut[(c8 >> 40) & 7u]) * xb[5];
      a2 += zf_u8_to_f32(pb[6], lut[(c8 >> 48) & 7u]) * xb[6];
      a3 += zf_u8_to_f32(pb[7], lut[(c8 >> 56) & 7u]) * xb[7];
    } else {
      for (int j = 0; j < 8; ++j) {
        const uint32_t c = static_cast<uint32_t>((c8 >> (j << 3)) & 7u);
        const uint32_t ex = (c == 7u) ? static_cast<uint32_t>(esc[eidx++]) : static_cast<uint32_t>(lut[c]);
        const float prod = zf_u8_to_f32(pb[j], ex) * xb[j];
        if ((j & 3) == 0) a0 += prod;
        else if ((j & 3) == 1) a1 += prod;
        else if ((j & 3) == 2) a2 += prod;
        else a3 += prod;
      }
    }
  }
  return (a0 + a1) + (a2 + a3);
}

void dot_multi_zf_scalar(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                         const uint8_t* esc, const float* const* xf_ptrs, int m, int K,
                         float* outs, int out_stride) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  constexpr int kTileElems = 512;
  constexpr int kTilePlanes = kTileElems >> 3;
  float w_tile[kTileElems];
  float acc[kMaxMultiTokens][4] = {};
  int eidx = 0;
  for (int b0 = 0; b0 < plane; b0 += kTilePlanes) {
    const int b_end = std::min(plane, b0 + kTilePlanes);
    const int n_elem = (b_end - b0) << 3;
    for (int b = b0; b < b_end; ++b) {
      if ((b & 7) == 0) __builtin_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, 0, 0);
      const uint8_t m0 = ec0[b], m1 = ec1[b], m2 = ec2[b];
      const uint64_t c8 = kBitExpandTbl.t[m0] | (kBitExpandTbl.t[m1] << 1) | (kBitExpandTbl.t[m2] << 2);
      const uint8_t em = static_cast<uint8_t>(m0 & m1 & m2);
      const uint8_t* pb = p8 + (b << 3);
      float* wt = w_tile + ((b - b0) << 3);
      if (__builtin_expect(em == 0u, 1)) {
        for (int j = 0; j < 8; ++j) wt[j] = zf_u8_to_f32(pb[j], lut[(c8 >> (j << 3)) & 7u]);
      } else {
        for (int j = 0; j < 8; ++j) {
          const uint32_t c = static_cast<uint32_t>((c8 >> (j << 3)) & 7u);
          const uint32_t ex = (c == 7u) ? static_cast<uint32_t>(esc[eidx++]) : static_cast<uint32_t>(lut[c]);
          wt[j] = zf_u8_to_f32(pb[j], ex);
        }
      }
    }
    const int k_base = b0 << 3;
    for (int t = 0; t < m; ++t) {
      const float* xt = xf_ptrs[t] + k_base;
      float a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      for (int k = 0; k < n_elem; k += 4) {
        a0 += w_tile[k + 0] * xt[k + 0];
        a1 += w_tile[k + 1] * xt[k + 1];
        a2 += w_tile[k + 2] * xt[k + 2];
        a3 += w_tile[k + 3] * xt[k + 3];
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
    }
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] = (acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]);
  }
}

#if CPU_MOE_X86
// -------------------- Pure SSE2 ZipFloat kernels (zero SSSE3/SSE4/AVX) --------------------
CPU_MOE_TARGET("sse2")
static inline __m128i zf_patch_esc_gpr_sse2(__m128i exp8, uint32_t em, const uint8_t* esc, int& eidx) {
  uint64_t v = static_cast<uint64_t>(_mm_cvtsi128_si64(exp8));
  while (em) {
    const int sh = __builtin_ctz(em) << 3;
    v = (v & ~(0xFFULL << sh)) | (static_cast<uint64_t>(esc[eidx++]) << sh);
    em &= (em - 1u);
  }
  return _mm_cvtsi64_si128(static_cast<long long>(v));
}

// Reconstructs ALL 16 BF16->FP32 weights at once from 16 p8 bytes and 16 exponent bytes in 8-bit lanes:
//   bf_hi = (p8 & 0x80) | ((exp >> 1) & 0x7F)
//   bf_lo = (p8 & 0x7F) | ((exp & 0x01) << 7)
CPU_MOE_TARGET("sse2")
static inline void zf_bf16_16_to_f32_sse2(
    const uint8_t* p8_ptr, __m128i exp16,
    __m128i zero, __m128i m80, __m128i m7f, __m128i m01,
    __m128& w0, __m128& w1, __m128& w2, __m128& w3
) {
  const __m128i p16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p8_ptr));
  const __m128i bf_hi = _mm_or_si128(_mm_and_si128(p16, m80),
                                     _mm_and_si128(_mm_srli_epi16(exp16, 1), m7f));
  const __m128i bf_lo = _mm_or_si128(_mm_and_si128(p16, m7f),
                                     _mm_slli_epi16(_mm_and_si128(exp16, m01), 7));
  const __m128i bf0 = _mm_unpacklo_epi8(bf_lo, bf_hi);
  const __m128i bf1 = _mm_unpackhi_epi8(bf_lo, bf_hi);
  w0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf0));
  w1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf0));
  w2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf1));
  w3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf1));
}

CPU_MOE_TARGET("sse2")
static inline __m128i zf_unpack16_exp_sse2(
    const uint8_t* ec0, const uint8_t* ec1, const uint8_t* ec2, int b,
    const __m128i lut_v[7], const uint8_t* esc, int& eidx
) {
  const uint8_t m0a = ec0[b],     m1a = ec1[b],     m2a = ec2[b];
  const uint8_t m0b = ec0[b + 1], m1b = ec1[b + 1], m2b = ec2[b + 1];
  const uint64_t c_lo = kBitExpandTbl.t[m0a] | (kBitExpandTbl.t[m1a] << 1) | (kBitExpandTbl.t[m2a] << 2);
  const uint64_t c_hi = kBitExpandTbl.t[m0b] | (kBitExpandTbl.t[m1b] << 1) | (kBitExpandTbl.t[m2b] << 2);
  const __m128i codes16 = _mm_unpacklo_epi64(_mm_cvtsi64_si128(static_cast<long long>(c_lo)),
                                             _mm_cvtsi64_si128(static_cast<long long>(c_hi)));
  __m128i exp16 = _mm_and_si128(_mm_cmpeq_epi8(codes16, _mm_setzero_si128()), lut_v[0]);
  exp16 = _mm_or_si128(exp16, _mm_and_si128(_mm_cmpeq_epi8(codes16, _mm_set1_epi8(1)), lut_v[1]));
  exp16 = _mm_or_si128(exp16, _mm_and_si128(_mm_cmpeq_epi8(codes16, _mm_set1_epi8(2)), lut_v[2]));
  exp16 = _mm_or_si128(exp16, _mm_and_si128(_mm_cmpeq_epi8(codes16, _mm_set1_epi8(3)), lut_v[3]));
  exp16 = _mm_or_si128(exp16, _mm_and_si128(_mm_cmpeq_epi8(codes16, _mm_set1_epi8(4)), lut_v[4]));
  exp16 = _mm_or_si128(exp16, _mm_and_si128(_mm_cmpeq_epi8(codes16, _mm_set1_epi8(5)), lut_v[5]));
  exp16 = _mm_or_si128(exp16, _mm_and_si128(_mm_cmpeq_epi8(codes16, _mm_set1_epi8(6)), lut_v[6]));
  const uint8_t em_a = static_cast<uint8_t>(m0a & m1a & m2a);
  const uint8_t em_b = static_cast<uint8_t>(m0b & m1b & m2b);
  if (__builtin_expect((em_a | em_b) != 0u, 0)) {
    __m128i e_0 = exp16;
    __m128i e_1 = _mm_srli_si128(exp16, 8);
    if (em_a) e_0 = zf_patch_esc_gpr_sse2(e_0, em_a, esc, eidx);
    if (em_b) e_1 = zf_patch_esc_gpr_sse2(e_1, em_b, esc, eidx);
    exp16 = _mm_unpacklo_epi64(e_0, e_1);
  }
  return exp16;
}

CPU_MOE_TARGET("sse2")
float dot_zf_sse2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                  const uint8_t* esc, const float* x, int K) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  alignas(16) __m128i lut_v[7];
  for (int k = 0; k < 7; ++k) lut_v[k] = _mm_set1_epi8(static_cast<char>(lut[k]));
  const __m128i zero = _mm_setzero_si128();
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m01 = _mm_set1_epi8(0x01);
  __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
  __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
  int eidx = 0;
  for (int b = 0; b + 2 <= plane; b += 2) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    const __m128i exp16 = zf_unpack16_exp_sse2(ec0, ec1, ec2, b, lut_v, esc, eidx);
    const float* xb = x + (b << 3);
    __m128 w0, w1, w2, w3;
    zf_bf16_16_to_f32_sse2(p8 + (b << 3), exp16, zero, m80, m7f, m01, w0, w1, w2, w3);
    a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(xb +  0)));
    a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(xb +  4)));
    a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(xb +  8)));
    a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(xb + 12)));
  }
  return hsum128(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
}

CPU_MOE_TARGET("sse2")
void dot2_zf_sse2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                  const uint8_t* esc, const float* xa, const float* xb_in, int K,
                  float& out0, float& out1) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  alignas(16) __m128i lut_v[7];
  for (int k = 0; k < 7; ++k) lut_v[k] = _mm_set1_epi8(static_cast<char>(lut[k]));
  const __m128i zero = _mm_setzero_si128();
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m01 = _mm_set1_epi8(0x01);
  __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
  __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps(), b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
  int eidx = 0;
  for (int b = 0; b + 2 <= plane; b += 2) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    const __m128i exp16 = zf_unpack16_exp_sse2(ec0, ec1, ec2, b, lut_v, esc, eidx);
    const float* pa = xa + (b << 3);
    const float* pq = xb_in + (b << 3);
    __m128 w0, w1, w2, w3;
    zf_bf16_16_to_f32_sse2(p8 + (b << 3), exp16, zero, m80, m7f, m01, w0, w1, w2, w3);
    a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(pa +  0)));
    b0 = _mm_add_ps(b0, _mm_mul_ps(w0, _mm_loadu_ps(pq +  0)));
    a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(pa +  4)));
    b1 = _mm_add_ps(b1, _mm_mul_ps(w1, _mm_loadu_ps(pq +  4)));
    a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(pa +  8)));
    b2 = _mm_add_ps(b2, _mm_mul_ps(w2, _mm_loadu_ps(pq +  8)));
    a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(pa + 12)));
    b3 = _mm_add_ps(b3, _mm_mul_ps(w3, _mm_loadu_ps(pq + 12)));
  }
  out0 = hsum128(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
  out1 = hsum128(_mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3)));
}

CPU_MOE_TARGET("sse2")
void dot_multi_zf_sse2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                       const uint8_t* esc, const float* const* xf_ptrs, int m, int K,
                       float* outs, int out_stride) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  alignas(16) __m128i lut_v[7];
  for (int k = 0; k < 7; ++k) lut_v[k] = _mm_set1_epi8(static_cast<char>(lut[k]));
  const __m128i zero = _mm_setzero_si128();
  const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i m7f = _mm_set1_epi8(0x7F);
  const __m128i m01 = _mm_set1_epi8(0x01);
  constexpr int kTileElems = 512;
  constexpr int kTilePlanes = kTileElems >> 3;
  alignas(16) float w_tile[kTileElems];
  __m128 acc[kMaxMultiTokens][4];
  for (int t = 0; t < m; ++t) {
    acc[t][0] = _mm_setzero_ps(); acc[t][1] = _mm_setzero_ps();
    acc[t][2] = _mm_setzero_ps(); acc[t][3] = _mm_setzero_ps();
  }
  int eidx = 0;
  for (int b0 = 0; b0 < plane; b0 += kTilePlanes) {
    const int b_end = std::min(plane, b0 + kTilePlanes);
    const int n_elem = (b_end - b0) << 3;
    for (int b = b0; b < b_end; b += 2) {
      if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_NTA);
      const __m128i exp16 = zf_unpack16_exp_sse2(ec0, ec1, ec2, b, lut_v, esc, eidx);
      float* wt = w_tile + ((b - b0) << 3);
      __m128 w0, w1, w2, w3;
      zf_bf16_16_to_f32_sse2(p8 + (b << 3), exp16, zero, m80, m7f, m01, w0, w1, w2, w3);
      _mm_store_ps(wt +  0, w0);
      _mm_store_ps(wt +  4, w1);
      _mm_store_ps(wt +  8, w2);
      _mm_store_ps(wt + 12, w3);
    }
    const int k_base = b0 << 3;
    int t = 0;
    for (; t + 3 <= m; t += 3) {
      const float* x0 = xf_ptrs[t] + k_base;
      const float* x1 = xf_ptrs[t + 1] + k_base;
      const float* x2 = xf_ptrs[t + 2] + k_base;
      __m128 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      __m128 b_0 = acc[t + 1][0], b_1 = acc[t + 1][1], b_2 = acc[t + 1][2], b_3 = acc[t + 1][3];
      __m128 c_0 = acc[t + 2][0], c_1 = acc[t + 2][1], c_2 = acc[t + 2][2], c_3 = acc[t + 2][3];
      for (int k = 0; k < n_elem; k += 16) {
        const __m128 w0 = _mm_load_ps(w_tile + k +  0);
        a0  = _mm_add_ps(a0,  _mm_mul_ps(w0, _mm_loadu_ps(x0 + k +  0)));
        b_0 = _mm_add_ps(b_0, _mm_mul_ps(w0, _mm_loadu_ps(x1 + k +  0)));
        c_0 = _mm_add_ps(c_0, _mm_mul_ps(w0, _mm_loadu_ps(x2 + k +  0)));
        const __m128 w1 = _mm_load_ps(w_tile + k +  4);
        a1  = _mm_add_ps(a1,  _mm_mul_ps(w1, _mm_loadu_ps(x0 + k +  4)));
        b_1 = _mm_add_ps(b_1, _mm_mul_ps(w1, _mm_loadu_ps(x1 + k +  4)));
        c_1 = _mm_add_ps(c_1, _mm_mul_ps(w1, _mm_loadu_ps(x2 + k +  4)));
        const __m128 w2 = _mm_load_ps(w_tile + k +  8);
        a2  = _mm_add_ps(a2,  _mm_mul_ps(w2, _mm_loadu_ps(x0 + k +  8)));
        b_2 = _mm_add_ps(b_2, _mm_mul_ps(w2, _mm_loadu_ps(x1 + k +  8)));
        c_2 = _mm_add_ps(c_2, _mm_mul_ps(w2, _mm_loadu_ps(x2 + k +  8)));
        const __m128 w3 = _mm_load_ps(w_tile + k + 12);
        a3  = _mm_add_ps(a3,  _mm_mul_ps(w3, _mm_loadu_ps(x0 + k + 12)));
        b_3 = _mm_add_ps(b_3, _mm_mul_ps(w3, _mm_loadu_ps(x1 + k + 12)));
        c_3 = _mm_add_ps(c_3, _mm_mul_ps(w3, _mm_loadu_ps(x2 + k + 12)));
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
      acc[t + 1][0] = b_0; acc[t + 1][1] = b_1; acc[t + 1][2] = b_2; acc[t + 1][3] = b_3;
      acc[t + 2][0] = c_0; acc[t + 2][1] = c_1; acc[t + 2][2] = c_2; acc[t + 2][3] = c_3;
    }
    for (; t < m; ++t) {
      const float* x0 = xf_ptrs[t] + k_base;
      __m128 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      for (int k = 0; k < n_elem; k += 16) {
        a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_load_ps(w_tile + k +  0), _mm_loadu_ps(x0 + k +  0)));
        a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_load_ps(w_tile + k +  4), _mm_loadu_ps(x0 + k +  4)));
        a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_load_ps(w_tile + k +  8), _mm_loadu_ps(x0 + k +  8)));
        a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_load_ps(w_tile + k + 12), _mm_loadu_ps(x0 + k + 12)));
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
    }
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] = hsum128(_mm_add_ps(_mm_add_ps(acc[t][0], acc[t][1]),
                                              _mm_add_ps(acc[t][2], acc[t][3])));
  }
}

// ---------------- SSSE3 + SSE4.1 + SSE4.2 ZipFloat kernels (zero AVX) ----------------
// Combines kBitExpandTbl (runs on integer/load ports!) + single pshufb LUT lookup +
// 16-wide 8-bit bf_lo/bf_hi assembly (~18 vector ops per 16 weights vs 39 previously!).
CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline float hsum128_sse42(__m128 v) {
  v = _mm_add_ps(v, _mm_movehl_ps(v, v));
  v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55));
  return _mm_cvtss_f32(v);
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline __m128i zf_patch_esc_gpr_sse42(__m128i exp8, uint32_t em, const uint8_t* esc, int& eidx) {
  uint64_t v = static_cast<uint64_t>(_mm_cvtsi128_si64(exp8));
  while (em) {
    const int sh = __builtin_ctz(em) << 3;
    v = (v & ~(0xFFULL << sh)) | (static_cast<uint64_t>(esc[eidx++]) << sh);
    em &= (em - 1u);
  }
  return _mm_cvtsi64_si128(static_cast<long long>(v));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline __m128i zf_unpack16_exp_sse42(
    const uint8_t* ec0, const uint8_t* ec1, const uint8_t* ec2, int b,
    __m128i lut128, const uint8_t* esc, int& eidx
) {
  const uint8_t m0a = ec0[b],     m1a = ec1[b],     m2a = ec2[b];
  const uint8_t m0b = ec0[b + 1], m1b = ec1[b + 1], m2b = ec2[b + 1];
  const uint64_t c_lo = kBitExpandTbl.t[m0a] | (kBitExpandTbl.t[m1a] << 1) | (kBitExpandTbl.t[m2a] << 2);
  const uint64_t c_hi = kBitExpandTbl.t[m0b] | (kBitExpandTbl.t[m1b] << 1) | (kBitExpandTbl.t[m2b] << 2);
  const __m128i codes16 = _mm_unpacklo_epi64(_mm_cvtsi64_si128(static_cast<long long>(c_lo)),
                                             _mm_cvtsi64_si128(static_cast<long long>(c_hi)));
  __m128i exp16 = _mm_shuffle_epi8(lut128, codes16);
  const uint8_t em_a = static_cast<uint8_t>(m0a & m1a & m2a);
  const uint8_t em_b = static_cast<uint8_t>(m0b & m1b & m2b);
  if (__builtin_expect((em_a | em_b) != 0u, 0)) {
    __m128i e_0 = exp16;
    __m128i e_1 = _mm_srli_si128(exp16, 8);
    if (em_a) e_0 = zf_patch_esc_gpr_sse42(e_0, em_a, esc, eidx);
    if (em_b) e_1 = zf_patch_esc_gpr_sse42(e_1, em_b, esc, eidx);
    exp16 = _mm_unpacklo_epi64(e_0, e_1);
  }
  return exp16;
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
static inline void zf_bf16_16_to_f32_sse42(
    const uint8_t* p8_ptr, __m128i exp16,
    __m128i zero, __m128i m80, __m128i m7f, __m128i m01,
    __m128& w0, __m128& w1, __m128& w2, __m128& w3
) {
  const __m128i p16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p8_ptr));
  const __m128i bf_hi = _mm_or_si128(_mm_and_si128(p16, m80),
                                     _mm_and_si128(_mm_srli_epi16(exp16, 1), m7f));
  const __m128i bf_lo = _mm_or_si128(_mm_and_si128(p16, m7f),
                                     _mm_slli_epi16(_mm_and_si128(exp16, m01), 7));
  const __m128i bf0 = _mm_unpacklo_epi8(bf_lo, bf_hi);
  const __m128i bf1 = _mm_unpackhi_epi8(bf_lo, bf_hi);
  w0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf0));
  w1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf0));
  w2 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bf1));
  w3 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bf1));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
float dot_zf_sse42(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                   const uint8_t* esc, const float* x, int K) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  const __m128i lut128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut));
  const __m128i zero = _mm_setzero_si128();
  const __m128i m80  = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i m7f  = _mm_set1_epi8(0x7F);
  const __m128i m01  = _mm_set1_epi8(0x01);
  __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
  __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
  int eidx = 0;
  for (int b = 0; b + 2 <= plane; b += 2) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    const __m128i exp16 = zf_unpack16_exp_sse42(ec0, ec1, ec2, b, lut128, esc, eidx);
    const float* xb = x + (b << 3);
    __m128 w0, w1, w2, w3;
    zf_bf16_16_to_f32_sse42(p8 + (b << 3), exp16, zero, m80, m7f, m01, w0, w1, w2, w3);
    a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(xb +  0)));
    a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(xb +  4)));
    a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(xb +  8)));
    a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(xb + 12)));
  }
  return hsum128_sse42(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
}

// Simultaneous gate + up row dot for B=1 SSE4.2: loads activation x ONCE for both rows!
CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void dot_pair_zf_sse42(const uint8_t* p8_g, const uint8_t* ec_g, const uint8_t* lut_g, const uint8_t* esc_g,
                       const uint8_t* p8_u, const uint8_t* ec_u, const uint8_t* lut_u, const uint8_t* esc_u,
                       const float* x, int K, float& out_g, float& out_u) {
  const int plane = K >> 3;
  const uint8_t* ecg0 = ec_g, *ecg1 = ec_g + plane, *ecg2 = ec_g + 2 * plane;
  const uint8_t* ecu0 = ec_u, *ecu1 = ec_u + plane, *ecu2 = ec_u + 2 * plane;
  const __m128i lutg = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut_g));
  const __m128i lutu = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut_u));
  const __m128i zero = _mm_setzero_si128();
  const __m128i m80  = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i m7f  = _mm_set1_epi8(0x7F);
  const __m128i m01  = _mm_set1_epi8(0x01);
  __m128 g0 = _mm_setzero_ps(), g1 = _mm_setzero_ps(), g2 = _mm_setzero_ps(), g3 = _mm_setzero_ps();
  __m128 u0 = _mm_setzero_ps(), u1 = _mm_setzero_ps(), u2 = _mm_setzero_ps(), u3 = _mm_setzero_ps();
  int eg = 0, eu = 0;
  for (int b = 0; b + 2 <= plane; b += 2) {
    if ((b & 3) == 0) {
      _mm_prefetch(reinterpret_cast<const char*>(p8_g + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(p8_u + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    }
    const float* xb = x + (b << 3);
    const __m128 xv0 = _mm_loadu_ps(xb +  0);
    const __m128 xv1 = _mm_loadu_ps(xb +  4);
    const __m128 xv2 = _mm_loadu_ps(xb +  8);
    const __m128 xv3 = _mm_loadu_ps(xb + 12);
    __m128 w0, w1, w2, w3;
    zf_bf16_16_to_f32_sse42(p8_g + (b << 3), zf_unpack16_exp_sse42(ecg0, ecg1, ecg2, b, lutg, esc_g, eg),
                            zero, m80, m7f, m01, w0, w1, w2, w3);
    g0 = _mm_add_ps(g0, _mm_mul_ps(w0, xv0));
    g1 = _mm_add_ps(g1, _mm_mul_ps(w1, xv1));
    g2 = _mm_add_ps(g2, _mm_mul_ps(w2, xv2));
    g3 = _mm_add_ps(g3, _mm_mul_ps(w3, xv3));
    zf_bf16_16_to_f32_sse42(p8_u + (b << 3), zf_unpack16_exp_sse42(ecu0, ecu1, ecu2, b, lutu, esc_u, eu),
                            zero, m80, m7f, m01, w0, w1, w2, w3);
    u0 = _mm_add_ps(u0, _mm_mul_ps(w0, xv0));
    u1 = _mm_add_ps(u1, _mm_mul_ps(w1, xv1));
    u2 = _mm_add_ps(u2, _mm_mul_ps(w2, xv2));
    u3 = _mm_add_ps(u3, _mm_mul_ps(w3, xv3));
  }
  out_g = hsum128_sse42(_mm_add_ps(_mm_add_ps(g0, g1), _mm_add_ps(g2, g3)));
  out_u = hsum128_sse42(_mm_add_ps(_mm_add_ps(u0, u1), _mm_add_ps(u2, u3)));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void dot2_zf_sse42(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                   const uint8_t* esc, const float* xa, const float* xb_in, int K,
                   float& out0, float& out1) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  const __m128i lut128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut));
  const __m128i zero = _mm_setzero_si128();
  const __m128i m80  = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i m7f  = _mm_set1_epi8(0x7F);
  const __m128i m01  = _mm_set1_epi8(0x01);
  __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
  __m128 b0 = _mm_setzero_ps(), b1 = _mm_setzero_ps(), b2 = _mm_setzero_ps(), b3 = _mm_setzero_ps();
  int eidx = 0;
  for (int b = 0; b + 2 <= plane; b += 2) {
    if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    const __m128i exp16 = zf_unpack16_exp_sse42(ec0, ec1, ec2, b, lut128, esc, eidx);
    const float* pa = xa + (b << 3);
    const float* pq = xb_in + (b << 3);
    __m128 w0, w1, w2, w3;
    zf_bf16_16_to_f32_sse42(p8 + (b << 3), exp16, zero, m80, m7f, m01, w0, w1, w2, w3);
    a0 = _mm_add_ps(a0, _mm_mul_ps(w0, _mm_loadu_ps(pa +  0)));
    b0 = _mm_add_ps(b0, _mm_mul_ps(w0, _mm_loadu_ps(pq +  0)));
    a1 = _mm_add_ps(a1, _mm_mul_ps(w1, _mm_loadu_ps(pa +  4)));
    b1 = _mm_add_ps(b1, _mm_mul_ps(w1, _mm_loadu_ps(pq +  4)));
    a2 = _mm_add_ps(a2, _mm_mul_ps(w2, _mm_loadu_ps(pa +  8)));
    b2 = _mm_add_ps(b2, _mm_mul_ps(w2, _mm_loadu_ps(pq +  8)));
    a3 = _mm_add_ps(a3, _mm_mul_ps(w3, _mm_loadu_ps(pa + 12)));
    b3 = _mm_add_ps(b3, _mm_mul_ps(w3, _mm_loadu_ps(pq + 12)));
  }
  out0 = hsum128_sse42(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
  out1 = hsum128_sse42(_mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3)));
}

CPU_MOE_TARGET("ssse3,sse4.1,sse4.2")
void dot_multi_zf_sse42(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                        const uint8_t* esc, const float* const* xf_ptrs, int m, int K,
                        float* outs, int out_stride) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  const __m128i lut128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut));
  const __m128i zero = _mm_setzero_si128();
  const __m128i m80  = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i m7f  = _mm_set1_epi8(0x7F);
  const __m128i m01  = _mm_set1_epi8(0x01);
  constexpr int kTileElems = 512;
  constexpr int kTilePlanes = kTileElems >> 3;
  alignas(16) float w_tile[kTileElems];
  __m128 acc[kMaxMultiTokens][4];
  for (int t = 0; t < m; ++t) {
    acc[t][0] = _mm_setzero_ps(); acc[t][1] = _mm_setzero_ps();
    acc[t][2] = _mm_setzero_ps(); acc[t][3] = _mm_setzero_ps();
  }
  int eidx = 0;
  for (int b0 = 0; b0 < plane; b0 += kTilePlanes) {
    const int b_end = std::min(plane, b0 + kTilePlanes);
    const int n_elem = (b_end - b0) << 3;
    for (int b = b0; b < b_end; b += 2) {
      if ((b & 3) == 0) _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_NTA);
      const __m128i exp16 = zf_unpack16_exp_sse42(ec0, ec1, ec2, b, lut128, esc, eidx);
      float* wt = w_tile + ((b - b0) << 3);
      __m128 w0, w1, w2, w3;
      zf_bf16_16_to_f32_sse42(p8 + (b << 3), exp16, zero, m80, m7f, m01, w0, w1, w2, w3);
      _mm_store_ps(wt +  0, w0);
      _mm_store_ps(wt +  4, w1);
      _mm_store_ps(wt +  8, w2);
      _mm_store_ps(wt + 12, w3);
    }
    const int k_base = b0 << 3;
    int t = 0;
    for (; t + 3 <= m; t += 3) {
      const float* x0 = xf_ptrs[t] + k_base;
      const float* x1 = xf_ptrs[t + 1] + k_base;
      const float* x2 = xf_ptrs[t + 2] + k_base;
      __m128 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      __m128 b_0 = acc[t + 1][0], b_1 = acc[t + 1][1], b_2 = acc[t + 1][2], b_3 = acc[t + 1][3];
      __m128 c_0 = acc[t + 2][0], c_1 = acc[t + 2][1], c_2 = acc[t + 2][2], c_3 = acc[t + 2][3];
      for (int k = 0; k < n_elem; k += 16) {
        const __m128 w0 = _mm_load_ps(w_tile + k +  0);
        a0  = _mm_add_ps(a0,  _mm_mul_ps(w0, _mm_loadu_ps(x0 + k +  0)));
        b_0 = _mm_add_ps(b_0, _mm_mul_ps(w0, _mm_loadu_ps(x1 + k +  0)));
        c_0 = _mm_add_ps(c_0, _mm_mul_ps(w0, _mm_loadu_ps(x2 + k +  0)));
        const __m128 w1 = _mm_load_ps(w_tile + k +  4);
        a1  = _mm_add_ps(a1,  _mm_mul_ps(w1, _mm_loadu_ps(x0 + k +  4)));
        b_1 = _mm_add_ps(b_1, _mm_mul_ps(w1, _mm_loadu_ps(x1 + k +  4)));
        c_1 = _mm_add_ps(c_1, _mm_mul_ps(w1, _mm_loadu_ps(x2 + k +  4)));
        const __m128 w2 = _mm_load_ps(w_tile + k +  8);
        a2  = _mm_add_ps(a2,  _mm_mul_ps(w2, _mm_loadu_ps(x0 + k +  8)));
        b_2 = _mm_add_ps(b_2, _mm_mul_ps(w2, _mm_loadu_ps(x1 + k +  8)));
        c_2 = _mm_add_ps(c_2, _mm_mul_ps(w2, _mm_loadu_ps(x2 + k +  8)));
        const __m128 w3 = _mm_load_ps(w_tile + k + 12);
        a3  = _mm_add_ps(a3,  _mm_mul_ps(w3, _mm_loadu_ps(x0 + k + 12)));
        b_3 = _mm_add_ps(b_3, _mm_mul_ps(w3, _mm_loadu_ps(x1 + k + 12)));
        c_3 = _mm_add_ps(c_3, _mm_mul_ps(w3, _mm_loadu_ps(x2 + k + 12)));
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
      acc[t + 1][0] = b_0; acc[t + 1][1] = b_1; acc[t + 1][2] = b_2; acc[t + 1][3] = b_3;
      acc[t + 2][0] = c_0; acc[t + 2][1] = c_1; acc[t + 2][2] = c_2; acc[t + 2][3] = c_3;
    }
    for (; t < m; ++t) {
      const float* x0 = xf_ptrs[t] + k_base;
      __m128 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      for (int k = 0; k < n_elem; k += 16) {
        a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_load_ps(w_tile + k +  0), _mm_loadu_ps(x0 + k +  0)));
        a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_load_ps(w_tile + k +  4), _mm_loadu_ps(x0 + k +  4)));
        a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_load_ps(w_tile + k +  8), _mm_loadu_ps(x0 + k +  8)));
        a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_load_ps(w_tile + k + 12), _mm_loadu_ps(x0 + k + 12)));
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
    }
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] = hsum128_sse42(_mm_add_ps(_mm_add_ps(acc[t][0], acc[t][1]),
                                                    _mm_add_ps(acc[t][2], acc[t][3])));
  }
}

// AVX2 + FMA register-resident inline ZipFloat decompressor + dot product (32 elems/iter, 4 accumulators).
// Uses zero-spill 5-constant 8-bit SIMD lane BF16 reconstruction + tight single-loop ctz escape patch
// (eliminates 4x nested branch mispredicts on real ~3% escape-rate weights -> +60% 1T, +36% 32T cold DRAM!).
CPU_MOE_TARGET("avx2,fma")
static inline __m256i zf_unpack32_exp_avx2(
    const uint8_t* ec0, const uint8_t* ec1, const uint8_t* ec2, int b,
    __m256i lut256, __m256i byte_sel, __m256i bit_mask, __m256i zero,
    const uint8_t* esc, int& eidx
) {
  uint32_t u0, u1, u2;
  std::memcpy(&u0, ec0 + b, 4);
  std::memcpy(&u1, ec1 + b, 4);
  std::memcpy(&u2, ec2 + b, 4);
  const __m256i c0 = _mm256_cmpeq_epi8(
      _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u0)), byte_sel), bit_mask), bit_mask);
  const __m256i c1 = _mm256_cmpeq_epi8(
      _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u1)), byte_sel), bit_mask), bit_mask);
  const __m256i c2 = _mm256_cmpeq_epi8(
      _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u2)), byte_sel), bit_mask), bit_mask);
  // c0,c1,c2 are 0xFF (-1) or 0x00 (0): codes = 4*(-c2) + 2*(-c1) + (-c0) with zero extra YMM constants!
  __m256i codes = _mm256_sub_epi8(zero, c2);
  codes = _mm256_sub_epi8(_mm256_add_epi8(codes, codes), c1);
  codes = _mm256_sub_epi8(_mm256_add_epi8(codes, codes), c0);
  __m256i exp32 = _mm256_shuffle_epi8(lut256, codes);
  uint32_t em32 = u0 & u1 & u2;
  if (em32) {
    alignas(32) uint8_t eb[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(eb), exp32);
    do {
      eb[__builtin_ctz(em32)] = esc[eidx++];
      em32 &= (em32 - 1u);
    } while (em32);
    exp32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(eb));
  }
  return exp32;
}

CPU_MOE_TARGET("avx2,fma")
static inline void zf_bf16_32_to_f32_inlane(
    const uint8_t* pb, __m256i exp32, __m256i zero, __m256i m7f,
    __m256& w0, __m256& w1, __m256& w2, __m256& w3
) {
  // In-lane layout: w0=[0..3|16..19], w1=[4..7|20..23], w2=[8..11|24..27], w3=[12..15|28..31].
  // Uses andnot(m7f, ...) for 0x80 mask -> zero extra m80/m01 YMM registers!
  const __m256i p32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
  const __m256i bf_hi = _mm256_or_si256(_mm256_andnot_si256(m7f, p32),
                                        _mm256_and_si256(_mm256_srli_epi16(exp32, 1), m7f));
  const __m256i bf_lo = _mm256_or_si256(_mm256_and_si256(p32, m7f),
                                        _mm256_andnot_si256(m7f, _mm256_slli_epi16(exp32, 7)));
  const __m256i bf0 = _mm256_unpacklo_epi8(bf_lo, bf_hi);
  const __m256i bf1 = _mm256_unpackhi_epi8(bf_lo, bf_hi);
  w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf0));
  w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf0));
  w2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf1));
  w3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf1));
}

CPU_MOE_TARGET("avx2,fma")
static inline __m256 load_f32_inlane(const float* p_lo, const float* p_hi) {
  return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p_lo)), _mm_loadu_ps(p_hi), 1);
}

CPU_MOE_TARGET("avx2,fma")
float dot_zf_avx2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                  const uint8_t* esc, const float* x, int K) {
  const int plane = K >> 3;  // 320 for K=2560, 80 for K=640 (multiple of 4!)
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;

  const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut)));
  const __m256i bit_mask = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m256i byte_sel = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i m7f  = _mm256_set1_epi8(0x7F);

  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  int eidx = 0;

  for (int b = 0; b + 4 <= plane; b += 4) {
    _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    const __m256i exp32 = zf_unpack32_exp_avx2(ec0, ec1, ec2, b, lut256, byte_sel, bit_mask, zero, esc, eidx);
    const float* xb = x + (b << 3);
    __m256 w0, w1, w2, w3;
    zf_bf16_32_to_f32_inlane(p8 + (b << 3), exp32, zero, m7f, w0, w1, w2, w3);
    a0 = _mm256_fmadd_ps(w0, load_f32_inlane(xb +  0, xb + 16), a0);
    a1 = _mm256_fmadd_ps(w1, load_f32_inlane(xb +  4, xb + 20), a1);
    a2 = _mm256_fmadd_ps(w2, load_f32_inlane(xb +  8, xb + 24), a2);
    a3 = _mm256_fmadd_ps(w3, load_f32_inlane(xb + 12, xb + 28), a3);
  }
  return hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

// Dual-token register-reused AVX2 ZipFloat dot: unpacks bit-planes + LUT + escapes ONCE for 2 tokens (0 spills!).
CPU_MOE_TARGET("avx2,fma")
void dot2_zf_avx2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                  const uint8_t* esc, const float* xa, const float* xb_in, int K,
                  float& out0, float& out1) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;

  const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut)));
  const __m256i bit_mask = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m256i byte_sel = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i m7f  = _mm256_set1_epi8(0x7F);

  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  int eidx = 0;

  for (int b = 0; b + 4 <= plane; b += 4) {
    _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    const __m256i exp32 = zf_unpack32_exp_avx2(ec0, ec1, ec2, b, lut256, byte_sel, bit_mask, zero, esc, eidx);
    const float* pa = xa + (b << 3);
    const float* pq = xb_in + (b << 3);
    __m256 w0, w1, w2, w3;
    zf_bf16_32_to_f32_inlane(p8 + (b << 3), exp32, zero, m7f, w0, w1, w2, w3);

    a0 = _mm256_fmadd_ps(w0, load_f32_inlane(pa +  0, pa + 16), a0);
    b0 = _mm256_fmadd_ps(w0, load_f32_inlane(pq +  0, pq + 16), b0);
    a1 = _mm256_fmadd_ps(w1, load_f32_inlane(pa +  4, pa + 20), a1);
    b1 = _mm256_fmadd_ps(w1, load_f32_inlane(pq +  4, pq + 20), b1);
    a2 = _mm256_fmadd_ps(w2, load_f32_inlane(pa +  8, pa + 24), a2);
    b2 = _mm256_fmadd_ps(w2, load_f32_inlane(pq +  8, pq + 24), b2);
    a3 = _mm256_fmadd_ps(w3, load_f32_inlane(pa + 12, pa + 28), a3);
    b3 = _mm256_fmadd_ps(w3, load_f32_inlane(pq + 12, pq + 28), b3);
  }
  out0 = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  out1 = hsum256(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
}

// Multi-token (m >= 3) single-unpack AVX2 ZipFloat dot: unpacks bit-planes + LUT + escapes ONCE into
// L1d stack scratch, then runs 3/2/1-token register-reused FMA chains (<= 13 YMMs, 0 spills!).
CPU_MOE_TARGET("avx2,fma")
void dot_multi_zf_avx2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                       const uint8_t* esc, const float* const* xf_ptrs, int m, int K,
                       float* outs, int out_stride) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;

  const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut)));
  const __m256i bit_mask = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m256i byte_sel = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i m7f  = _mm256_set1_epi8(0x7F);

  constexpr int kTileElems = 512;  // 2 KB in L1d!
  constexpr int kTilePlanes = kTileElems >> 3;
  alignas(32) float w_tile[kTileElems];
  __m256 acc[kMaxMultiTokens][4];
  for (int t = 0; t < m; ++t) {
    acc[t][0] = _mm256_setzero_ps(); acc[t][1] = _mm256_setzero_ps();
    acc[t][2] = _mm256_setzero_ps(); acc[t][3] = _mm256_setzero_ps();
  }
  int eidx = 0;
  for (int b0 = 0; b0 < plane; b0 += kTilePlanes) {
    const int b_end = std::min(plane, b0 + kTilePlanes);
    const int n_elem = (b_end - b0) << 3;
    for (int b = b0; b < b_end; b += 4) {
      _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_NTA);
      const __m256i exp32 = zf_unpack32_exp_avx2(ec0, ec1, ec2, b, lut256, byte_sel, bit_mask, zero, esc, eidx);
      float* wt = w_tile + ((b - b0) << 3);
      __m256 w0, w1, w2, w3;
      zf_bf16_32_to_f32_inlane(p8 + (b << 3), exp32, zero, m7f, w0, w1, w2, w3);
      _mm_store_ps(wt +  0, _mm256_castps256_ps128(w0));
      _mm_store_ps(wt +  4, _mm256_castps256_ps128(w1));
      _mm_store_ps(wt +  8, _mm256_castps256_ps128(w2));
      _mm_store_ps(wt + 12, _mm256_castps256_ps128(w3));
      _mm_store_ps(wt + 16, _mm256_extractf128_ps(w0, 1));
      _mm_store_ps(wt + 20, _mm256_extractf128_ps(w1, 1));
      _mm_store_ps(wt + 24, _mm256_extractf128_ps(w2, 1));
      _mm_store_ps(wt + 28, _mm256_extractf128_ps(w3, 1));
    }
    const int k_base = b0 << 3;
    int t = 0;
    for (; t + 3 <= m; t += 3) {
      const float* x0 = xf_ptrs[t] + k_base;
      const float* x1 = xf_ptrs[t + 1] + k_base;
      const float* x2 = xf_ptrs[t + 2] + k_base;
      __m256 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      __m256 b_0 = acc[t + 1][0], b_1 = acc[t + 1][1], b_2 = acc[t + 1][2], b_3 = acc[t + 1][3];
      __m256 c_0 = acc[t + 2][0], c_1 = acc[t + 2][1], c_2 = acc[t + 2][2], c_3 = acc[t + 2][3];
      for (int k = 0; k < n_elem; k += 32) {
        const __m256 w0 = _mm256_load_ps(w_tile + k +  0);
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + k +  0), a0);
        b_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + k +  0), b_0);
        c_0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + k +  0), c_0);
        const __m256 w1 = _mm256_load_ps(w_tile + k +  8);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + k +  8), a1);
        b_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + k +  8), b_1);
        c_1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + k +  8), c_1);
        const __m256 w2 = _mm256_load_ps(w_tile + k + 16);
        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x0 + k + 16), a2);
        b_2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x1 + k + 16), b_2);
        c_2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + k + 16), c_2);
        const __m256 w3 = _mm256_load_ps(w_tile + k + 24);
        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x0 + k + 24), a3);
        b_3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x1 + k + 24), b_3);
        c_3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x2 + k + 24), c_3);
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
      acc[t + 1][0] = b_0; acc[t + 1][1] = b_1; acc[t + 1][2] = b_2; acc[t + 1][3] = b_3;
      acc[t + 2][0] = c_0; acc[t + 2][1] = c_1; acc[t + 2][2] = c_2; acc[t + 2][3] = c_3;
    }
    for (; t < m; ++t) {
      const float* x0 = xf_ptrs[t] + k_base;
      __m256 a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
      for (int k = 0; k < n_elem; k += 32) {
        a0 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + k +  0), _mm256_loadu_ps(x0 + k +  0), a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + k +  8), _mm256_loadu_ps(x0 + k +  8), a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + k + 16), _mm256_loadu_ps(x0 + k + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(w_tile + k + 24), _mm256_loadu_ps(x0 + k + 24), a3);
      }
      acc[t][0] = a0; acc[t][1] = a1; acc[t][2] = a2; acc[t][3] = a3;
    }
  }
  for (int t = 0; t < m; ++t) {
    outs[t * out_stride] = hsum256(_mm256_add_ps(_mm256_add_ps(acc[t][0], acc[t][1]),
                                                 _mm256_add_ps(acc[t][2], acc[t][3])));
  }
}
#endif  // CPU_MOE_X86

zf_dot_fn select_zf_dot(IsaTier t) {
#if CPU_MOE_X86
  if (t >= ISA_AVX2) return dot_zf_avx2;
  if (t >= ISA_SSE42) return dot_zf_sse42;
  if (t >= ISA_SSE2) return dot_zf_sse2;
#endif
  (void)t;
  return dot_zf_scalar;
}

class ZipBf16BlobFormat final : public MoeFormat {
 public:
  ZipBf16BlobFormat(const MoeParams& p, const FormatArgs& a)
      : MoeFormat(p),
        isa_(pick_isa()),
        dot_(select_zf_dot(isa_)),
        gate_up_(a.bank("gate_up")),
        down_(a.bank("down")),
        gu_stride_(static_cast<size_t>(a.option("gu_stride"))),
        dn_stride_(static_cast<size_t>(a.option("dn_stride"))) {
    if ((p.H % 32) != 0 || (p.I % 32) != 0) {
      throw std::invalid_argument("zip_bf16_blob CPU MoE requires H and I divisible by 32");
    }
    const int64_t gu_n = 2LL * p.I;
    const int64_t gu_k = p.H;
    gu_ec_row_ = (gu_k / 8LL) * 3LL;
    gu_off_p8_ = 0LL;
    gu_off_ec_ = gu_n * gu_k;
    gu_off_lut_ = gu_off_ec_ + gu_n * gu_ec_row_;
    gu_off_eo_ = gu_off_lut_ + gu_n * 8LL;
    gu_off_esc_ = gu_off_eo_ + (((gu_n + 1LL) * 4LL + 15LL) & ~15LL);

    const int64_t dn_n = p.H;
    const int64_t dn_k = p.I;
    dn_ec_row_ = (dn_k / 8LL) * 3LL;
    dn_off_p8_ = 0LL;
    dn_off_ec_ = dn_n * dn_k;
    dn_off_lut_ = dn_off_ec_ + dn_n * dn_ec_row_;
    dn_off_eo_ = dn_off_lut_ + dn_n * 8LL;
    dn_off_esc_ = dn_off_eo_ + (((dn_n + 1LL) * 4LL + 15LL) & ~15LL);
    xf_.resize(static_cast<size_t>(p.max_tokens) * p.H);
    gf_.resize(static_cast<size_t>(p.max_tokens) * p.top_k * p.I);
  }

  std::string isa_name() const override {
#if CPU_MOE_X86
    if (isa_ >= ISA_AVX2) return "avx2_zipbf16";
    if (isa_ >= ISA_SSE42) return "sse42_zipbf16";
    if (isa_ >= ISA_SSE2) return "sse2_zipbf16";
#endif
    return "scalar_zipbf16";
  }

  void prep_input(int tok, const bf16_t* x) override {
    widen_bf16_row_f32(x, xf_.data() + static_cast<size_t>(tok) * p.H, p.H, isa_);
  }

  bool preps_inter() const override { return true; }

  void prep_inter(int64_t r, bf16_t* g) override {
    widen_bf16_row_f32(g, gf_.data() + static_cast<size_t>(r) * p.I, p.I, isa_);
  }

  void gate_up(int layer, int e, int tok, int i0, int i1, const bf16_t* /*x*/, float w_in,
               bf16_t* g) const override {
    const uint8_t* base = static_cast<const uint8_t*>(tbl_at(gate_up_, layer)) + static_cast<size_t>(e) * gu_stride_;
    const uint8_t* p8_base  = base + gu_off_p8_;
    const uint8_t* ec_base  = base + gu_off_ec_;
    const uint8_t* lut_base = base + gu_off_lut_;
    const int32_t* eo_base  = reinterpret_cast<const int32_t*>(base + gu_off_eo_);
    const uint8_t* esc_base = base + gu_off_esc_;
    const size_t H_sz = static_cast<size_t>(p.H);
    const size_t ec_r = static_cast<size_t>(gu_ec_row_);
    const float* xf = xf_.data() + static_cast<size_t>(tok) * H_sz;
#if CPU_MOE_X86
    if (dot_ == dot_zf_sse42) {
      const bool clamped = p.act == ACT_SWIGLUOAI || p.act == ACT_SWIGLU_CLAMP;
      const float up_bias = p.act == ACT_SWIGLUOAI ? 1.0f : 0.0f;
      const float lim = p.swiglu_limit, alpha = p.swiglu_alpha;
      for (int i = i0; i < i1; ++i) {
        const int iu = p.I + i;
        float gate = 0.0f, up = 0.0f;
        dot_pair_zf_sse42(p8_base + static_cast<size_t>(i) * H_sz, ec_base + static_cast<size_t>(i) * ec_r,
                          lut_base + static_cast<size_t>(i) * 8, esc_base + eo_base[i],
                          p8_base + static_cast<size_t>(iu) * H_sz, ec_base + static_cast<size_t>(iu) * ec_r,
                          lut_base + static_cast<size_t>(iu) * 8, esc_base + eo_base[iu],
                          xf, p.H, gate, up);
        gate *= w_in;
        up *= w_in;
        if (clamped) {
          if (gate > lim) gate = lim;
          if (up > lim) up = lim;
          else if (up < -lim) up = -lim;
          const float glu = gate / (1.0f + std::exp(-gate * alpha));
          g[i] = f32_to_bf16(glu * (up + up_bias));
        } else {
          g[i] = f32_to_bf16(act_apply(p.act, gate) * up);
        }
      }
      return;
    }
#endif
    gated_rows(p, i0, i1, w_in, g, [&](int row) {
      return dot_(p8_base + static_cast<size_t>(row) * H_sz,
                  ec_base + static_cast<size_t>(row) * ec_r,
                  lut_base + static_cast<size_t>(row) * 8,
                  esc_base + eo_base[row], xf, p.H);
    });
  }

  void down(int layer, int h0, int h1, const DownRoute* routes, int n, float* out) const override {
    const uint8_t* layer_base = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const size_t I_sz = static_cast<size_t>(p.I);
    const size_t ec_r = static_cast<size_t>(dn_ec_row_);
    for (int h = h0; h < h1; ++h) {
      for (int j = 0; j < n; ++j) {
        const uint8_t* base = layer_base + static_cast<size_t>(routes[j].e) * dn_stride_;
        const int32_t* eo = reinterpret_cast<const int32_t*>(base + dn_off_eo_);
        const float* gf = gf_.data() + static_cast<size_t>(routes[j].r) * I_sz;
        out[j * kRowBlock + h - h0] = dot_(
            base + dn_off_p8_ + static_cast<size_t>(h) * I_sz,
            base + dn_off_ec_ + static_cast<size_t>(h) * ec_r,
            base + dn_off_lut_ + static_cast<size_t>(h) * 8,
            base + dn_off_esc_ + eo[h], gf, p.I);
      }
    }
  }

  void gate_up_multi(int layer, int e, const MultiTokRoute* items, int m, int i0, int i1) const override {
    if (m == 1) {
      gate_up(layer, e, items[0].tok, i0, i1, items[0].x, items[0].w_in, items[0].g_out);
      return;
    }
    const uint8_t* base = static_cast<const uint8_t*>(tbl_at(gate_up_, layer)) + static_cast<size_t>(e) * gu_stride_;
    const uint8_t* p8_base  = base + gu_off_p8_;
    const uint8_t* ec_base  = base + gu_off_ec_;
    const uint8_t* lut_base = base + gu_off_lut_;
    const int32_t* eo_base  = reinterpret_cast<const int32_t*>(base + gu_off_eo_);
    const uint8_t* esc_base = base + gu_off_esc_;
    const size_t H_sz = static_cast<size_t>(p.H);
    const size_t ec_r = static_cast<size_t>(gu_ec_row_);
    const bool clamped = p.act == ACT_SWIGLUOAI || p.act == ACT_SWIGLU_CLAMP;
    const float up_bias = p.act == ACT_SWIGLUOAI ? 1.0f : 0.0f;
    const float lim = p.swiglu_limit, alpha = p.swiglu_alpha;
    const float* xf_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) xf_p[k] = xf_.data() + static_cast<size_t>(items[k].tok) * H_sz;
    for (int i = i0; i < i1; ++i) {
      const int iu = p.I + i;
      const uint8_t* p8_g = p8_base + (size_t)i * H_sz, *ec_g = ec_base + (size_t)i * ec_r, *lut_g = lut_base + (size_t)i * 8, *esc_g = esc_base + eo_base[i];
      const uint8_t* p8_u = p8_base + (size_t)iu * H_sz, *ec_u = ec_base + (size_t)iu * ec_r, *lut_u = lut_base + (size_t)iu * 8, *esc_u = esc_base + eo_base[iu];
      float gates[kMaxMultiTokens], ups[kMaxMultiTokens];
      eval_multi_row(p8_g, ec_g, lut_g, esc_g, xf_p, m, p.H, gates, 1);
      eval_multi_row(p8_u, ec_u, lut_u, esc_u, xf_p, m, p.H, ups, 1);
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
    const uint8_t* base = static_cast<const uint8_t*>(tbl_at(down_, layer)) + static_cast<size_t>(e) * dn_stride_;
    const int32_t* eo = reinterpret_cast<const int32_t*>(base + dn_off_eo_);
    const size_t I_sz = static_cast<size_t>(p.I);
    const size_t ec_r = static_cast<size_t>(dn_ec_row_);
    const float* gf_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) gf_p[k] = gf_.data() + static_cast<size_t>(items[k].r) * I_sz;
    for (int h = h0; h < h1; ++h) {
      const uint8_t* p8_h = base + dn_off_p8_ + (size_t)h * I_sz;
      const uint8_t* ec_h = base + dn_off_ec_ + (size_t)h * ec_r;
      const uint8_t* lut_h = base + dn_off_lut_ + (size_t)h * 8;
      const uint8_t* esc_h = base + dn_off_esc_ + eo[h];
      eval_multi_row(p8_h, ec_h, lut_h, esc_h, gf_p, m, p.I, out + (h - h0), kRowBlock);
    }
  }

 private:
  void eval_multi_row(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut, const uint8_t* esc,
                      const float* const* xf_p, int m, int K, float* outs, int out_stride) const {
    if (m == 1) {
      outs[0] = dot_(p8, ec, lut, esc, xf_p[0], K);
      return;
    }
#if CPU_MOE_X86
    if (dot_ == dot_zf_avx2) {
      if (m == 2) dot2_zf_avx2(p8, ec, lut, esc, xf_p[0], xf_p[1], K, outs[0], outs[out_stride]);
      else dot_multi_zf_avx2(p8, ec, lut, esc, xf_p, m, K, outs, out_stride);
      return;
    }
    if (dot_ == dot_zf_sse42) {
      if (m == 2) dot2_zf_sse42(p8, ec, lut, esc, xf_p[0], xf_p[1], K, outs[0], outs[out_stride]);
      else dot_multi_zf_sse42(p8, ec, lut, esc, xf_p, m, K, outs, out_stride);
      return;
    }
    if (dot_ == dot_zf_sse2) {
      if (m == 2) dot2_zf_sse2(p8, ec, lut, esc, xf_p[0], xf_p[1], K, outs[0], outs[out_stride]);
      else dot_multi_zf_sse2(p8, ec, lut, esc, xf_p, m, K, outs, out_stride);
      return;
    }
#endif
    dot_multi_zf_scalar(p8, ec, lut, esc, xf_p, m, K, outs, out_stride);
  }

  IsaTier isa_;
  zf_dot_fn dot_;
  const uint64_t* gate_up_;
  const uint64_t* down_;
  size_t gu_stride_;
  size_t dn_stride_;
  int64_t gu_ec_row_, gu_off_p8_, gu_off_ec_, gu_off_lut_, gu_off_eo_, gu_off_esc_;
  int64_t dn_ec_row_, dn_off_p8_, dn_off_ec_, dn_off_lut_, dn_off_eo_, dn_off_esc_;
  AlignedVector<float> xf_, gf_;
};

}  // namespace

std::unique_ptr<MoeFormat> make_zip_bf16_blob_format(const MoeParams& p, const FormatArgs& a) {
  return std::make_unique<ZipBf16BlobFormat>(p, a);
}

}  // namespace freetoken::cpu_moe
