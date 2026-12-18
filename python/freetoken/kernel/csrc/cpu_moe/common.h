// Numeric helpers and ISA detection shared by the CPU MoE formats.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_MOE_X86 1
#else
#define CPU_MOE_X86 0
#endif

// Each SIMD kernel is compiled for its own ISA and picked at runtime (pick_isa), so the build sets no global -march.
#define CPU_MOE_TARGET(...) __attribute__((target(__VA_ARGS__)))

#if CPU_MOE_X86 && ((defined(__GNUC__) && __GNUC__ >= 10) || defined(__clang__))
#define CPU_MOE_HAS_AVX512BF16 1
#define CPU_MOE_HAS_AVX512VNNI 1
#endif

namespace freetoken::cpu_moe {

// Scratch rows are read with 64-byte SIMD loads, so their base is cache-line aligned whatever the heap state; std::vector alone guarantees 16 bytes.
template <class T>
struct CacheLineAllocator {
  using value_type = T;
  CacheLineAllocator() = default;
  template <class U>
  CacheLineAllocator(const CacheLineAllocator<U>&) {}
  T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
  void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
  template <class U>
  bool operator==(const CacheLineAllocator<U>&) const { return true; }
};

template <class T>
using AlignedVector = std::vector<T, CacheLineAllocator<T>>;

using bf16_t = uint16_t;

inline float bf16_to_f32(bf16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline bf16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  // round-to-nearest-even
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<bf16_t>(u >> 16);
}

// ACT_SWIGLUOAI is the clamped (up + 1) swiglu (gpt-oss "swigluoai" /
// MiniMax-M3): gate/up are combined jointly with the runtime alpha/limit
// scalars, so it is handled in the gated_rows epilogue (act_apply never sees it;
// the mxfp4 kernel additionally fuses its own copy of the same math).
// ACT_SWIGLU_CLAMP (GLM-5.3 "swiglu_limit") is the same clamped form WITHOUT
// the (up + 1) bias: clamp(gate, max=lim) * sigmoid(alpha*gate) * clamp(up, +-lim).
enum ActKind {
  ACT_SILU = 0,
  ACT_GELU = 1,
  ACT_GELU_TANH = 2,
  ACT_SWIGLUOAI = 3,
  ACT_SWIGLU_CLAMP = 4,
};

inline float act_apply(int act, float x) {
  if (act == ACT_SILU) return x / (1.0f + std::exp(-x));
  if (act == ACT_GELU)
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
  // gelu_tanh
  const float k0 = 0.79788456080286535588f;  // sqrt(2/pi)
  const float inner = k0 * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

// Software prefetch distance (bytes) ahead of the current weight row stream. The
// weight stream is the bandwidth bottleneck (read once, never reused); nudging the
// HW prefetcher with a few cache lines of lookahead raises sustained throughput.
constexpr int PF_AHEAD = 512;

const float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                         -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// e4m3 (OCP "fn": finite, max-normal 448, exp bias 7). Decoded into a 256-entry LUT.
inline float e4m3_decode(uint8_t v) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const uint32_t exp = (v >> 3) & 0xFu;
  const uint32_t man = v & 0x7u;
  if (exp == 0) return sign * (man / 8.0f) * 0.015625f;  // 2^(1-7) = 2^-6
  return sign * (1.0f + man / 8.0f) * std::ldexp(1.0f, (int)exp - 7);
}

#if CPU_MOE_X86
CPU_MOE_TARGET("sse2")
inline float hsum128(__m128 v) {
  v = _mm_add_ps(v, _mm_movehl_ps(v, v));
  v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55));
  return _mm_cvtss_f32(v);
}

// Pure SSE2 bit-exact E2M1 nibble decode: 8 codes (0..15) in uint16 lanes -> 8 exact BF16 values.
// Calling _mm_unpacklo/hi_epi16(zero, bf16) then yields 2x4 exact FP32 weights at 2x the
// throughput of 32-bit decode (zero LUT, zero pshufb, zero AVX).
CPU_MOE_TARGET("sse2")
inline __m128i e2m1_decode8_bf16_sse2(__m128i codes16) {
  const __m128i c = _mm_and_si128(codes16, _mm_set1_epi16(7));
  const __m128i sgn = _mm_slli_epi16(_mm_and_si128(codes16, _mm_set1_epi16(8)), 12);
  const __m128i is_zero = _mm_cmpeq_epi16(c, _mm_setzero_si128());
  const __m128i is_one = _mm_cmpeq_epi16(c, _mm_set1_epi16(1));
  const __m128i c_adj = _mm_add_epi16(c, is_one);  // 1 -> 0, 2..7 -> 2..7
  const __m128i mag = _mm_andnot_si128(
      is_zero, _mm_add_epi16(_mm_slli_epi16(c_adj, 6), _mm_set1_epi16(0x3F00)));
  return _mm_or_si128(mag, sgn);
}

// Pure SSE2 bit-exact E2M1 nibble decode: 4 codes (0..15) in int32 lanes -> fp32.
CPU_MOE_TARGET("sse2")
inline __m128 e2m1_decode4_sse2(__m128i codes) {
  const __m128i c = _mm_and_si128(codes, _mm_set1_epi32(7));
  const __m128i sgn = _mm_slli_epi32(_mm_and_si128(codes, _mm_set1_epi32(8)), 28);
  const __m128i is_zero = _mm_cmpeq_epi32(c, _mm_setzero_si128());
  const __m128i is_one = _mm_cmpeq_epi32(c, _mm_set1_epi32(1));
  const __m128i c_adj = _mm_add_epi32(c, is_one);  // 1 -> 0, 2..7 -> 2..7
  const __m128i mag = _mm_andnot_si128(
      is_zero, _mm_add_epi32(_mm_slli_epi32(c_adj, 22), _mm_set1_epi32(0x3F000000)));
  return _mm_castsi128_ps(_mm_or_si128(mag, sgn));
}

// Pure SSE2 bit-exact FP8-E4M3 decode: 4 bytes (0..255) in int32 lanes -> fp32.
// Normals (abs >= 8): ((exp + 120) << 23) | (man << 20) = (abs << 20) + 0x3C000000.
// Subnormals (abs < 8): (2^-6 * (1 + man/8)) - 2^-6 = ((abs << 20) + 0x3C800000) - 0x3C800000.
// Matches e4m3_decode() bit-for-bit across all 256 byte values (including +-0 and 0x7F/0xFF -> +-480).
CPU_MOE_TARGET("sse2")
inline __m128 fp8_e4m3_decode4_sse2(__m128i v) {
  const __m128i abs_b = _mm_and_si128(v, _mm_set1_epi32(0x7F));
  const __m128i sgn = _mm_slli_epi32(_mm_and_si128(v, _mm_set1_epi32(0x80)), 24);
  const __m128i is_sub = _mm_cmplt_epi32(abs_b, _mm_set1_epi32(8));
  const __m128i exp_bias = _mm_sub_epi32(_mm_set1_epi32(0x3C000000), _mm_slli_epi32(is_sub, 23));
  const __m128 mag = _mm_castsi128_ps(_mm_add_epi32(_mm_slli_epi32(abs_b, 20), exp_bias));
  const __m128 sub_corr = _mm_castsi128_ps(_mm_and_si128(is_sub, _mm_set1_epi32(0x3C800000)));
  return _mm_or_ps(_mm_sub_ps(mag, sub_corr), _mm_castsi128_ps(sgn));
}

CPU_MOE_TARGET("avx2,fma")
inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  lo = _mm_add_ps(lo, _mm256_extractf128_ps(v, 1));
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55));
  return _mm_cvtss_f32(lo);
}

// AVX2 e2m1 nibble decode: codes (0..15) in 8 int32 lanes -> fp32. AVX2 vpermps is
// only 8-wide, so instead of a 16-entry LUT we use the e2m1 sign/magnitude symmetry:
// value = (code&8 ? - : +) * mag8[code&7], mag8 = e2m1[0..7]. The sign is bit 3 of
// the code shifted into the fp32 sign bit (bit 31). Bit-identical to the e2m1 LUT.
CPU_MOE_TARGET("avx2,fma")
inline __m256 e2m1_decode8(__m256i codes, __m256 mag8) {
  __m256 mag = _mm256_permutevar8x32_ps(mag8, _mm256_and_si256(codes, _mm256_set1_epi32(7)));
  __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(codes, _mm256_set1_epi32(8)), 28);
  return _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
}
#endif  // CPU_MOE_X86

// SIMD tiers, ascending. Each format picks the highest tier <= the one chosen by
// pick_isa() that it implements (non-AVX x86-64 CPUs pick SSE4.2 or baseline SSE2
// instead of falling back to scalar).
enum IsaTier {
  ISA_SCALAR = 0,
  ISA_SSE2 = 1,
  ISA_SSE42 = 2,
  ISA_AVX2 = 3,
  ISA_AVX512 = 4,
  ISA_AVX512BF16 = 5,
};

// Best tier the CPU+build supports, optionally capped DOWN by
// FREETOKEN_CPU_MOE_ISA={scalar,sse2,sse42,avx2,avx512,avx512bf16} (A/B testing on a machine
// that supports more). FREETOKEN_CPU_MOE_SCALAR=1 forces scalar (legacy alias).
inline IsaTier pick_isa() {
#if CPU_MOE_X86
  if (getenv("FREETOKEN_CPU_MOE_SCALAR")) return ISA_SCALAR;
  IsaTier best = ISA_SCALAR;
  if (__builtin_cpu_supports("sse2")) best = ISA_SSE2;
  if (best >= ISA_SSE2 && __builtin_cpu_supports("ssse3") &&
      __builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("sse4.2"))
    best = ISA_SSE42;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) best = ISA_AVX2;
  if (best >= ISA_AVX2 && __builtin_cpu_supports("avx512f")) best = ISA_AVX512;
#ifdef CPU_MOE_HAS_AVX512BF16
  if (best >= ISA_AVX512 && __builtin_cpu_supports("avx512bf16")) best = ISA_AVX512BF16;
#endif
  if (const char* f = getenv("FREETOKEN_CPU_MOE_ISA")) {
    IsaTier want = best;
    if (!std::strcmp(f, "scalar")) want = ISA_SCALAR;
    else if (!std::strcmp(f, "sse2")) want = ISA_SSE2;
    else if (!std::strcmp(f, "sse42") || !std::strcmp(f, "sse4.2")) want = ISA_SSE42;
    else if (!std::strcmp(f, "avx2")) want = ISA_AVX2;
    else if (!std::strcmp(f, "avx512")) want = ISA_AVX512;
    else if (!std::strcmp(f, "avx512bf16")) want = ISA_AVX512BF16;
    if (want < best) best = want;  // cap downward; never force above hw/build support
  }
  return best;
#else
  return ISA_SCALAR;
#endif
}

inline const char* tier_name(IsaTier t) {
#if CPU_MOE_X86
#ifdef CPU_MOE_HAS_AVX512BF16
  if (t >= ISA_AVX512BF16) return "avx512bf16";
#endif
  if (t >= ISA_AVX512) return "avx512f";
  if (t >= ISA_AVX2) return "avx2";
  if (t >= ISA_SSE42) return "sse42";
  if (t >= ISA_SSE2) return "sse2";
#endif
  (void)t;
  return "scalar";
}

// AVX-VNNI (VEX-256 VPDPBUSD) availability: Alder/Raptor Lake, Sapphire Rapids+, Zen5.
// Distinct from AVX-512 VNNI. Opt out with FREETOKEN_CPU_MOE_NO_VNNI=1 (A/B the W4A8 path).
inline bool cpu_has_avxvnni() {
#if CPU_MOE_X86
  const char* no = getenv("FREETOKEN_CPU_MOE_NO_VNNI");
  if (no && no[0] && no[0] != '0') return false;  // ignore unset/empty/"0"
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni");
#else
  return false;
#endif
}

// AVX-512 VNNI (512-bit VPDPBUSD): Cascade Lake+, Ice Lake, Sapphire/Emerald Rapids,
// Zen4+. 2x the 256-bit AVX-VNNI width. FREETOKEN_CPU_MOE_NO_AVX512VNNI=1 forces the
// 256-bit path (A/B the two W4A8 kernels on the same box); FREETOKEN_CPU_MOE_NO_VNNI=1
// still disables the whole W4A8 family (back to the faithful fp32 nvdot), so it is
// honored here too.
inline bool cpu_has_avx512vnni() {
#if CPU_MOE_X86 && defined(CPU_MOE_HAS_AVX512VNNI)
  const char* no = getenv("FREETOKEN_CPU_MOE_NO_AVX512VNNI");
  if (no && no[0] && no[0] != '0') return false;
  const char* no_vnni = getenv("FREETOKEN_CPU_MOE_NO_VNNI");
  if (no_vnni && no_vnni[0] && no_vnni[0] != '0') return false;
  return __builtin_cpu_supports("avx512vnni");
#else
  return false;
#endif
}

#if CPU_MOE_X86
CPU_MOE_TARGET("sse2")
inline void widen_bf16_row_f32_sse2(const bf16_t* src, float* dst, int n) {
  const __m128i zero = _mm_setzero_si128();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm_storeu_ps(dst + i,     _mm_castsi128_ps(_mm_unpacklo_epi16(zero, raw)));
    _mm_storeu_ps(dst + i + 4, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, raw)));
  }
  for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

CPU_MOE_TARGET("avx2")
inline void widen_bf16_row_f32_avx2(const bf16_t* src, float* dst, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16)));
  }
  for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

CPU_MOE_TARGET("sse2")
inline void deinterleave_bf16_f32_sse2(const bf16_t* src, float* even, float* odd, int K) {
  const __m128i zero = _mm_setzero_si128();
  const int half = K / 2;
  int m = 0;
  for (; m + 4 <= half; m += 4) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2 * m));
    const __m128 f0 = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, raw));
    const __m128 f1 = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, raw));
    _mm_storeu_ps(even + m, _mm_shuffle_ps(f0, f1, _MM_SHUFFLE(2, 0, 2, 0)));
    _mm_storeu_ps(odd + m,  _mm_shuffle_ps(f0, f1, _MM_SHUFFLE(3, 1, 3, 1)));
  }
  for (; m < half; ++m) {
    even[m] = bf16_to_f32(src[2 * m]);
    odd[m] = bf16_to_f32(src[2 * m + 1]);
  }
}
#endif  // CPU_MOE_X86

inline void widen_bf16_row_f32(const bf16_t* src, float* dst, int n, IsaTier tier = ISA_SSE2) {
#if CPU_MOE_X86
  if (tier >= ISA_AVX2) {
    widen_bf16_row_f32_avx2(src, dst, n);
    return;
  }
  if (tier >= ISA_SSE2) {
    widen_bf16_row_f32_sse2(src, dst, n);
    return;
  }
#endif
  (void)tier;
  for (int i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

// Split an interleaved bf16 row into fp32 even/odd halves (even[m]=src[2m]).
// bf16->fp32 is exact, so this only reorders -- done once per token/route and
// reused across every output row of the GEMV.
inline void deinterleave_bf16_f32(const bf16_t* src, float* even, float* odd, int K, IsaTier tier = ISA_SSE2) {
#if CPU_MOE_X86
  if (tier >= ISA_SSE2) {
    deinterleave_bf16_f32_sse2(src, even, odd, K);
    return;
  }
#endif
  (void)tier;
  for (int m = 0; m < K / 2; ++m) {
    even[m] = bf16_to_f32(src[2 * m]);
    odd[m] = bf16_to_f32(src[2 * m + 1]);
  }
}

}  // namespace freetoken::cpu_moe
