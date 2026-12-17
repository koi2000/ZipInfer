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

fp8_block_dot_fn select_fp8_block_dot() {
  const IsaTier t = pick_isa();
#if CPU_MOE_X86
  // the avx512bf16 tier keeps the fp32 kernel: on Sapphire Rapids it is faster than widening to bf16 for dpbf16
  if (t >= ISA_AVX512) return dot_fp8_block_avx512f;
  if (t >= ISA_AVX2) return dot_fp8_block_avx2;
#endif
  (void)t;
  return dot_fp8_block_scalar;
}

class Fp8BlockFormat final : public MoeFormat {
 public:
  Fp8BlockFormat(const MoeParams& p, const FormatArgs& a) : MoeFormat(p), dot_(select_fp8_block_dot()) {
    gate_up_ = a.bank("gate_up");
    gu_scale_ = a.bank("gate_up_scale");
    down_ = a.bank("down");
    dn_scale_ = a.bank("down_scale");
    gu_scale_stride_ = a.option("gu_scale_stride");
    dn_scale_stride_ = a.option("dn_scale_stride");
    const size_t tokens = p.max_tokens, routes = (size_t)p.max_tokens * p.top_k;
    xe_.resize(tokens * (p.H / 2));
    xo_.resize(tokens * (p.H / 2));
    ge_.resize(routes * (p.I / 2));
    go_.resize(routes * (p.I / 2));
    for (int i = 0; i < 256; ++i) e4m3_lut_[i] = e4m3_decode((uint8_t)i);
  }

  std::string isa_name() const override { return tier_name(pick_isa()); }


  void prep_input(int tok, const bf16_t* x) override {
    deinterleave_bf16_f32(x, xe_.data() + (size_t)tok * (p.H / 2), xo_.data() + (size_t)tok * (p.H / 2), p.H);
  }

  bool preps_inter() const override { return true; }

  void prep_inter(int64_t r, bf16_t* g) override {
    deinterleave_bf16_f32(g, ge_.data() + (size_t)r * (p.I / 2), go_.data() + (size_t)r * (p.I / 2), p.I);
  }

  // The halves cover whole 128-blocks; the bf16 row covers a ragged tail.
  void gate_up(int layer, int e, int tok, int i0, int i1, const bf16_t* x, float w_in,
               bf16_t* g) const override {
    const int H = p.H, I = p.I;
    const uint8_t* packed = static_cast<const uint8_t*>(tbl_at(gate_up_, layer));
    const bf16_t* scale = static_cast<const bf16_t*>(tbl_at(gu_scale_, layer));
    const float* xe = xe_.data() + (size_t)tok * (H / 2);
    const float* xo = xo_.data() + (size_t)tok * (H / 2);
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
        out[j * kRowBlock + h - h0] =
            dot_(w, ge_.data() + r * (I / 2), go_.data() + r * (I / 2), routes[j].g, sc, I, e4m3_lut_);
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
#if CPU_MOE_X86
    const bool use_avx2_pair = (dot_ == dot_fp8_block_avx2);
#else
    const bool use_avx2_pair = false;
#endif
    // Outer loop over row `i` keeps the 2.5 KB weight rows hot in L1d across all m tokens!
    for (int i = i0; i < i1; ++i) {
      const uint8_t* w_g = packed + ((size_t)e * (2 * I) + i) * (size_t)H;
      const bf16_t* sc_g = scale + ((size_t)e * ((2 * I + FP8_BLK - 1) / FP8_BLK) + i / FP8_BLK) * (size_t)gu_scale_stride_;
      const uint8_t* w_u = packed + ((size_t)e * (2 * I) + (I + i)) * (size_t)H;
      const bf16_t* sc_u = scale + ((size_t)e * ((2 * I + FP8_BLK - 1) / FP8_BLK) + (I + i) / FP8_BLK) * (size_t)gu_scale_stride_;

      float gates[kMaxMultiTokens], ups[kMaxMultiTokens];
      int j = 0;
#if CPU_MOE_X86
      if (use_avx2_pair && m >= 3) {
        const float* xe_p[kMaxMultiTokens];
        const float* xo_p[kMaxMultiTokens];
        const bf16_t* x_p[kMaxMultiTokens];
        for (int k = 0; k < m; ++k) {
          const size_t tk = (size_t)items[k].tok * (H / 2);
          xe_p[k] = xe_.data() + tk;
          xo_p[k] = xo_.data() + tk;
          x_p[k]  = items[k].x;
        }
        dot_multi_fp8_block_avx2(w_g, xe_p, xo_p, x_p, m, sc_g, H, e4m3_lut_, gates, 1);
        dot_multi_fp8_block_avx2(w_u, xe_p, xo_p, x_p, m, sc_u, H, e4m3_lut_, ups, 1);
        j = m;
      } else if (use_avx2_pair) {
        for (; j + 2 <= m; j += 2) {
          const int t0 = items[j].tok, t1 = items[j + 1].tok;
          dot2_fp8_block_avx2(w_g,
                              xe_.data() + (size_t)t0 * (H / 2), xo_.data() + (size_t)t0 * (H / 2), items[j].x,
                              xe_.data() + (size_t)t1 * (H / 2), xo_.data() + (size_t)t1 * (H / 2), items[j + 1].x,
                              sc_g, H, e4m3_lut_, gates[j], gates[j + 1]);
          dot2_fp8_block_avx2(w_u,
                              xe_.data() + (size_t)t0 * (H / 2), xo_.data() + (size_t)t0 * (H / 2), items[j].x,
                              xe_.data() + (size_t)t1 * (H / 2), xo_.data() + (size_t)t1 * (H / 2), items[j + 1].x,
                              sc_u, H, e4m3_lut_, ups[j], ups[j + 1]);
        }
      }
#endif
      for (; j < m; ++j) {
        const int t0 = items[j].tok;
        gates[j] = dot_(w_g, xe_.data() + (size_t)t0 * (H / 2), xo_.data() + (size_t)t0 * (H / 2), items[j].x, sc_g, H, e4m3_lut_);
        ups[j]   = dot_(w_u, xe_.data() + (size_t)t0 * (H / 2), xo_.data() + (size_t)t0 * (H / 2), items[j].x, sc_u, H, e4m3_lut_);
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
    const int H = p.H, I = p.I;
    const uint8_t* packed = static_cast<const uint8_t*>(tbl_at(down_, layer));
    const bf16_t* scale = static_cast<const bf16_t*>(tbl_at(dn_scale_, layer));
#if CPU_MOE_X86
    const bool use_avx2_pair = (dot_ == dot_fp8_block_avx2);
#else
    const bool use_avx2_pair = false;
#endif
    const float* ge_p[kMaxMultiTokens];
    const float* go_p[kMaxMultiTokens];
    const bf16_t* x_p[kMaxMultiTokens];
    if (use_avx2_pair && m >= 3) {
      for (int k = 0; k < m; ++k) {
        const size_t rk = (size_t)items[k].r * (I / 2);
        ge_p[k] = ge_.data() + rk;
        go_p[k] = go_.data() + rk;
        x_p[k]  = items[k].x;
      }
    }
    for (int h = h0; h < h1; ++h) {
      const uint8_t* w = packed + ((size_t)e * H + h) * (size_t)I;
      const bf16_t* sc = scale + ((size_t)e * ((H + FP8_BLK - 1) / FP8_BLK) + h / FP8_BLK) * (size_t)dn_scale_stride_;
      int j = 0;
#if CPU_MOE_X86
      if (use_avx2_pair && m >= 3) {
        dot_multi_fp8_block_avx2(w, ge_p, go_p, x_p, m, sc, I, e4m3_lut_, out + (h - h0), kRowBlock);
        j = m;
      } else if (use_avx2_pair) {
        for (; j + 2 <= m; j += 2) {
          const size_t r0 = (size_t)items[j].r, r1 = (size_t)items[j + 1].r;
          dot2_fp8_block_avx2(w,
                              ge_.data() + r0 * (I / 2), go_.data() + r0 * (I / 2), items[j].x,
                              ge_.data() + r1 * (I / 2), go_.data() + r1 * (I / 2), items[j + 1].x,
                              sc, I, e4m3_lut_,
                              out[j * kRowBlock + (h - h0)], out[(j + 1) * kRowBlock + (h - h0)]);
        }
      }
#endif
      for (; j < m; ++j) {
        const size_t r0 = (size_t)items[j].r;
        out[j * kRowBlock + (h - h0)] =
            dot_(w, ge_.data() + r0 * (I / 2), go_.data() + r0 * (I / 2), items[j].x, sc, I, e4m3_lut_);
      }
    }
  }

 private:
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
