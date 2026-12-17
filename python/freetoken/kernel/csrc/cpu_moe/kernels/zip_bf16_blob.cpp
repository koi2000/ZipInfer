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

#if CPU_MOE_X86
CPU_MOE_TARGET("avx2")
void widen_bf16_row_f32_avx2(const bf16_t* src, float* dst, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16)));
  }
  for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}
#endif

inline void widen_bf16_row_f32(const bf16_t* src, float* dst, int n) {
#if CPU_MOE_X86
  if (pick_isa() >= ISA_AVX2) {
    widen_bf16_row_f32_avx2(src, dst, n);
    return;
  }
#endif
  for (int i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

float dot_zf_scalar(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                    const uint8_t* esc, const float* xf, int K) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;
  int eidx = 0;
  float acc = 0.0f;
  for (int b = 0; b < plane; ++b) {
    const uint8_t m0 = ec0[b], m1 = ec1[b], m2 = ec2[b];
    const uint8_t* pb = p8 + (b << 3);
    const float* xb = xf + (b << 3);
    for (int j = 0; j < 8; ++j) {
      const uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
      const uint32_t ex = (c == 7u) ? static_cast<uint32_t>(esc[eidx++]) : static_cast<uint32_t>(lut[c]);
      const uint32_t sm = pb[j];
      const uint16_t bf_u16 = static_cast<uint16_t>(((sm & 0x80u) << 8) | (ex << 7) | (sm & 0x7Fu));
      acc += bf16_to_f32(bf_u16) * xb[j];
    }
  }
  return acc;
}

#if CPU_MOE_X86
// AVX2 + FMA register-resident inline ZipFloat decompressor + dot product (32 elems/iter, 4 accumulators).
// Uses 16-elem 256-bit bit-plane unpack + zero-memory GPR escape patching (eliminates Zen3 store-forwarding stalls!).
CPU_MOE_TARGET("avx2,fma")
static inline __m256 zf_bf16_8_to_f32(
    const uint8_t* p8_ptr, __m128i exp8, __m256i sign_m, __m256i mant_m
) {
  const __m128i p8_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8_ptr));
  const __m256i p32 = _mm256_cvtepu8_epi32(p8_8);
  const __m256i e32 = _mm256_cvtepu8_epi32(exp8);
  const __m256i s_bits = _mm256_slli_epi32(_mm256_and_si256(p32, sign_m), 24);
  const __m256i e_bits = _mm256_slli_epi32(e32, 23);
  const __m256i m_bits = _mm256_slli_epi32(_mm256_and_si256(p32, mant_m), 16);
  return _mm256_castsi256_ps(_mm256_or_si256(_mm256_or_si256(s_bits, e_bits), m_bits));
}

CPU_MOE_TARGET("avx2,fma")
static inline __m128i zf_patch_esc_gpr(__m128i exp8, uint32_t em, const uint8_t* esc, int& eidx) {
  uint64_t v = static_cast<uint64_t>(_mm_cvtsi128_si64(exp8));
  while (em) {
    const int sh = __builtin_ctz(em) << 3;
    v = (v & ~(0xFFULL << sh)) | (static_cast<uint64_t>(esc[eidx++]) << sh);
    em &= (em - 1u);
  }
  return _mm_cvtsi64_si128(static_cast<long long>(v));
}

CPU_MOE_TARGET("avx2,fma")
float dot_zf_avx2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                  const uint8_t* esc, const float* x, int K) {
  const int plane = K >> 3;  // 320 for K=2560, 80 for K=640 (multiple of 4!)
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;

  const __m128i lut128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut));
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m256i bit_mask = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m256i byte_sel = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i one_v  = _mm256_set1_epi8(1);
  const __m256i two_v  = _mm256_set1_epi8(2);
  const __m256i four_v = _mm256_set1_epi8(4);
  const __m256i sign_m = _mm256_set1_epi32(0x80);
  const __m256i mant_m = _mm256_set1_epi32(0x7F);

  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  int eidx = 0;

  for (int b = 0; b + 4 <= plane; b += 4) {
    _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);

    // Load 4 bytes (32 elements!) of each bit-plane in 3 scalar loads -> unpack ALL 32 codes in ONE AVX2 pass!
    uint32_t u0, u1, u2;
    std::memcpy(&u0, ec0 + b, 4);
    std::memcpy(&u1, ec1 + b, 4);
    std::memcpy(&u2, ec2 + b, 4);

    const __m256i v0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u0)), byte_sel);
    const __m256i v1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u1)), byte_sel);
    const __m256i v2 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u2)), byte_sel);
    const __m256i c0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v0, bit_mask), bit_mask), one_v);
    const __m256i c1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v1, bit_mask), bit_mask), two_v);
    const __m256i c2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v2, bit_mask), bit_mask), four_v);
    const __m256i codes32 = _mm256_or_si256(_mm256_or_si256(c0, c1), c2);
    const __m256i exp32 = _mm256_shuffle_epi8(lut256, codes32);

    const __m128i elo = _mm256_castsi256_si128(exp32);
    const __m128i ehi = _mm256_extracti128_si256(exp32, 1);
    __m128i e_0 = elo;
    __m128i e_1 = _mm_srli_si128(elo, 8);
    __m128i e_2 = ehi;
    __m128i e_3 = _mm_srli_si128(ehi, 8);

    const uint32_t em32 = u0 & u1 & u2;
    if (__builtin_expect(em32 != 0u, 0)) {
      if (em32 & 0x000000FFu) e_0 = zf_patch_esc_gpr(e_0,  em32        & 0xFFu, esc, eidx);
      if (em32 & 0x0000FF00u) e_1 = zf_patch_esc_gpr(e_1, (em32 >>  8) & 0xFFu, esc, eidx);
      if (em32 & 0x00FF0000u) e_2 = zf_patch_esc_gpr(e_2, (em32 >> 16) & 0xFFu, esc, eidx);
      if (em32 & 0xFF000000u) e_3 = zf_patch_esc_gpr(e_3, (em32 >> 24) & 0xFFu, esc, eidx);
    }

    const uint8_t* pb = p8 + (b << 3);
    const float* xb = x + (b << 3);

    a0 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb +  0, e_0, sign_m, mant_m), _mm256_loadu_ps(xb +  0), a0);
    a1 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb +  8, e_1, sign_m, mant_m), _mm256_loadu_ps(xb +  8), a1);
    a2 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb + 16, e_2, sign_m, mant_m), _mm256_loadu_ps(xb + 16), a2);
    a3 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb + 24, e_3, sign_m, mant_m), _mm256_loadu_ps(xb + 24), a3);
  }
  return hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

// Dual-token register-reused AVX2 ZipFloat dot: unpacks bit-planes + LUT + escapes ONCE for 2 tokens (0 ULP diff!).
CPU_MOE_TARGET("avx2,fma")
void dot2_zf_avx2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                  const uint8_t* esc, const float* xa, const float* xb_in, int K,
                  float& out0, float& out1) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;

  const __m128i lut128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut));
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m256i bit_mask = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m256i byte_sel = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i one_v  = _mm256_set1_epi8(1);
  const __m256i two_v  = _mm256_set1_epi8(2);
  const __m256i four_v = _mm256_set1_epi8(4);
  const __m256i sign_m = _mm256_set1_epi32(0x80);
  const __m256i mant_m = _mm256_set1_epi32(0x7F);

  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  int eidx = 0;

  for (int b = 0; b + 4 <= plane; b += 4) {
    _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + PF_AHEAD, _MM_HINT_T0);
    uint32_t u0, u1, u2;
    std::memcpy(&u0, ec0 + b, 4);
    std::memcpy(&u1, ec1 + b, 4);
    std::memcpy(&u2, ec2 + b, 4);

    const __m256i v0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u0)), byte_sel);
    const __m256i v1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u1)), byte_sel);
    const __m256i v2 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u2)), byte_sel);
    const __m256i c0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v0, bit_mask), bit_mask), one_v);
    const __m256i c1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v1, bit_mask), bit_mask), two_v);
    const __m256i c2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v2, bit_mask), bit_mask), four_v);
    const __m256i codes32 = _mm256_or_si256(_mm256_or_si256(c0, c1), c2);
    const __m256i exp32 = _mm256_shuffle_epi8(lut256, codes32);

    const __m128i elo = _mm256_castsi256_si128(exp32);
    const __m128i ehi = _mm256_extracti128_si256(exp32, 1);
    __m128i e_0 = elo, e_1 = _mm_srli_si128(elo, 8), e_2 = ehi, e_3 = _mm_srli_si128(ehi, 8);

    const uint32_t em32 = u0 & u1 & u2;
    if (__builtin_expect(em32 != 0u, 0)) {
      if (em32 & 0x000000FFu) e_0 = zf_patch_esc_gpr(e_0,  em32        & 0xFFu, esc, eidx);
      if (em32 & 0x0000FF00u) e_1 = zf_patch_esc_gpr(e_1, (em32 >>  8) & 0xFFu, esc, eidx);
      if (em32 & 0x00FF0000u) e_2 = zf_patch_esc_gpr(e_2, (em32 >> 16) & 0xFFu, esc, eidx);
      if (em32 & 0xFF000000u) e_3 = zf_patch_esc_gpr(e_3, (em32 >> 24) & 0xFFu, esc, eidx);
    }

    const uint8_t* pb = p8 + (b << 3);
    const float* pa = xa + (b << 3);
    const float* pq = xb_in + (b << 3);

    const __m256 w0 = zf_bf16_8_to_f32(pb +  0, e_0, sign_m, mant_m);
    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(pa +  0), a0);
    b0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(pq +  0), b0);

    const __m256 w1 = zf_bf16_8_to_f32(pb +  8, e_1, sign_m, mant_m);
    a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(pa +  8), a1);
    b1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(pq +  8), b1);

    const __m256 w2 = zf_bf16_8_to_f32(pb + 16, e_2, sign_m, mant_m);
    a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(pa + 16), a2);
    b2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(pq + 16), b2);

    const __m256 w3 = zf_bf16_8_to_f32(pb + 24, e_3, sign_m, mant_m);
    a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(pa + 24), a3);
    b3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(pq + 24), b3);
  }
  out0 = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  out1 = hsum256(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
}

// Multi-token (m >= 3) single-unpack AVX2 ZipFloat dot: unpacks bit-planes + LUT + escapes ONCE into
// L1d stack scratch, then runs 3/2/1-token register-reused FMA chains (<= 13 YMMs, 0 spills, 0 ULP diff!).
CPU_MOE_TARGET("avx2,fma")
void dot_multi_zf_avx2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                       const uint8_t* esc, const float* const* xf_ptrs, int m, int K,
                       float* outs, int out_stride) {
  const int plane = K >> 3;
  const uint8_t* ec0 = ec;
  const uint8_t* ec1 = ec + plane;
  const uint8_t* ec2 = ec + 2 * plane;

  const __m128i lut128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut));
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m256i bit_mask = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
      1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m256i byte_sel = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i one_v  = _mm256_set1_epi8(1);
  const __m256i two_v  = _mm256_set1_epi8(2);
  const __m256i four_v = _mm256_set1_epi8(4);
  const __m256i sign_m = _mm256_set1_epi32(0x80);
  const __m256i mant_m = _mm256_set1_epi32(0x7F);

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
      uint32_t u0, u1, u2;
      std::memcpy(&u0, ec0 + b, 4);
      std::memcpy(&u1, ec1 + b, 4);
      std::memcpy(&u2, ec2 + b, 4);
      const __m256i v0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u0)), byte_sel);
      const __m256i v1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u1)), byte_sel);
      const __m256i v2 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(u2)), byte_sel);
      const __m256i c0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v0, bit_mask), bit_mask), one_v);
      const __m256i c1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v1, bit_mask), bit_mask), two_v);
      const __m256i c2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v2, bit_mask), bit_mask), four_v);
      const __m256i codes32 = _mm256_or_si256(_mm256_or_si256(c0, c1), c2);
      const __m256i exp32 = _mm256_shuffle_epi8(lut256, codes32);
      const __m128i elo = _mm256_castsi256_si128(exp32);
      const __m128i ehi = _mm256_extracti128_si256(exp32, 1);
      __m128i e_0 = elo, e_1 = _mm_srli_si128(elo, 8), e_2 = ehi, e_3 = _mm_srli_si128(ehi, 8);
      const uint32_t em32 = u0 & u1 & u2;
      if (__builtin_expect(em32 != 0u, 0)) {
        if (em32 & 0x000000FFu) e_0 = zf_patch_esc_gpr(e_0,  em32        & 0xFFu, esc, eidx);
        if (em32 & 0x0000FF00u) e_1 = zf_patch_esc_gpr(e_1, (em32 >>  8) & 0xFFu, esc, eidx);
        if (em32 & 0x00FF0000u) e_2 = zf_patch_esc_gpr(e_2, (em32 >> 16) & 0xFFu, esc, eidx);
        if (em32 & 0xFF000000u) e_3 = zf_patch_esc_gpr(e_3, (em32 >> 24) & 0xFFu, esc, eidx);
      }
      const uint8_t* pb = p8 + (b << 3);
      float* wt = w_tile + ((b - b0) << 3);
      _mm256_store_ps(wt +  0, zf_bf16_8_to_f32(pb +  0, e_0, sign_m, mant_m));
      _mm256_store_ps(wt +  8, zf_bf16_8_to_f32(pb +  8, e_1, sign_m, mant_m));
      _mm256_store_ps(wt + 16, zf_bf16_8_to_f32(pb + 16, e_2, sign_m, mant_m));
      _mm256_store_ps(wt + 24, zf_bf16_8_to_f32(pb + 24, e_3, sign_m, mant_m));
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

zf_dot_fn select_zf_dot() {
#if CPU_MOE_X86
  if (pick_isa() >= ISA_AVX2) return dot_zf_avx2;
#endif
  return dot_zf_scalar;
}

class ZipBf16BlobFormat final : public MoeFormat {
 public:
  ZipBf16BlobFormat(const MoeParams& p, const FormatArgs& a)
      : MoeFormat(p),
        dot_(select_zf_dot()),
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
    return pick_isa() >= ISA_AVX2 ? "avx2_zipbf16" : "scalar_zipbf16";
#else
    return "scalar_zipbf16";
#endif
  }

  void prep_input(int tok, const bf16_t* x) override {
    widen_bf16_row_f32(x, xf_.data() + static_cast<size_t>(tok) * p.H, p.H);
  }

  bool preps_inter() const override { return true; }

  void prep_inter(int64_t r, bf16_t* g) override {
    widen_bf16_row_f32(g, gf_.data() + static_cast<size_t>(r) * p.I, p.I);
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
#if CPU_MOE_X86
    const bool use_avx2_pair = (dot_ == dot_zf_avx2);
#else
    const bool use_avx2_pair = false;
#endif
    const float* xf_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) xf_p[k] = xf_.data() + static_cast<size_t>(items[k].tok) * H_sz;
    for (int i = i0; i < i1; ++i) {
      const int iu = p.I + i;
      const uint8_t* p8_g = p8_base + (size_t)i * H_sz, *ec_g = ec_base + (size_t)i * ec_r, *lut_g = lut_base + (size_t)i * 8, *esc_g = esc_base + eo_base[i];
      const uint8_t* p8_u = p8_base + (size_t)iu * H_sz, *ec_u = ec_base + (size_t)iu * ec_r, *lut_u = lut_base + (size_t)iu * 8, *esc_u = esc_base + eo_base[iu];
      float gates[kMaxMultiTokens], ups[kMaxMultiTokens];
      int j = 0;
#if CPU_MOE_X86
      if (use_avx2_pair && m >= 3) {
        dot_multi_zf_avx2(p8_g, ec_g, lut_g, esc_g, xf_p, m, p.H, gates, 1);
        dot_multi_zf_avx2(p8_u, ec_u, lut_u, esc_u, xf_p, m, p.H, ups, 1);
        j = m;
      } else if (use_avx2_pair) {
        for (; j + 2 <= m; j += 2) {
          dot2_zf_avx2(p8_g, ec_g, lut_g, esc_g, xf_p[j], xf_p[j + 1], p.H, gates[j], gates[j + 1]);
          dot2_zf_avx2(p8_u, ec_u, lut_u, esc_u, xf_p[j], xf_p[j + 1], p.H, ups[j], ups[j + 1]);
        }
      }
#endif
      for (; j < m; ++j) {
        gates[j] = dot_(p8_g, ec_g, lut_g, esc_g, xf_p[j], p.H);
        ups[j]   = dot_(p8_u, ec_u, lut_u, esc_u, xf_p[j], p.H);
      }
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
#if CPU_MOE_X86
    const bool use_avx2_pair = (dot_ == dot_zf_avx2);
#else
    const bool use_avx2_pair = false;
#endif
    const float* gf_p[kMaxMultiTokens];
    for (int k = 0; k < m; ++k) gf_p[k] = gf_.data() + static_cast<size_t>(items[k].r) * I_sz;
    for (int h = h0; h < h1; ++h) {
      const uint8_t* p8_h = base + dn_off_p8_ + (size_t)h * I_sz;
      const uint8_t* ec_h = base + dn_off_ec_ + (size_t)h * ec_r;
      const uint8_t* lut_h = base + dn_off_lut_ + (size_t)h * 8;
      const uint8_t* esc_h = base + dn_off_esc_ + eo[h];
      int j = 0;
#if CPU_MOE_X86
      if (use_avx2_pair && m >= 3) {
        dot_multi_zf_avx2(p8_h, ec_h, lut_h, esc_h, gf_p, m, p.I, out + (h - h0), kRowBlock);
        j = m;
      } else if (use_avx2_pair) {
        for (; j + 2 <= m; j += 2) {
          dot2_zf_avx2(p8_h, ec_h, lut_h, esc_h, gf_p[j], gf_p[j + 1], p.I,
                       out[j * kRowBlock + (h - h0)], out[(j + 1) * kRowBlock + (h - h0)]);
        }
      }
#endif
      for (; j < m; ++j) {
        out[j * kRowBlock + (h - h0)] = dot_(p8_h, ec_h, lut_h, esc_h, gf_p[j], p.I);
      }
    }
  }

 private:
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
