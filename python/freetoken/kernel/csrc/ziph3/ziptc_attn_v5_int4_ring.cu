// ZipTC Attention V5-H v3 (Ring-2): SM89 mma.sync.m16n8k64.s4.s4 (1421 TOPS) Bk=128 QK + Ex2Pipe4 INT8-PV!
// Key v3 microarchitectural upgrades (targeting 520-580 TFLOPS, STACK:0 on all 3 merge modes!):
//   - Bk=128 Asym-s4 [-8, +7] (+ FWHT-128): accumulates BOTH m16n8k64.s4.s4 (k=0..63 & k=64..127)
//     directly into ONE int32 dq[q] using MAGIC_I! Cuts dq regs in HALF (-16 regs), cuts metadata in HALF
//     (META_F = 4 floats = 1 float4 load!), and cuts ZP ops by 4x!
//   - Also instantiates HAS_ZP=false (Bk=128 Sym-s4) to measure pure zero-ZP TFLOPS ceiling!
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace za5r {

constexpr int D = 128;
constexpr int D_U4_BYTES = 64;
constexpr int META_F = 4;        // [s, z_or_sqs, sum_or_z, 0] -> 16B aligned (1 float4 load!)
constexpr float MAGIC_F = 12582912.0f;
constexpr int32_t MAGIC_I = 0x4b400000;
constexpr float INV_255 = 1.0f / 255.0f;
constexpr float LOG2_255 = 7.994353436858858f;
constexpr float INV_15 = 1.0f / 15.0f;
constexpr float LOG2_15 = 3.9068905956085187f;
constexpr float INV_SQRT128 = 0.08838834764831844f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool ok) {
  if (ok) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void mma_s4(int d[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                       int c0, int c1, int c2, int c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ void mma_u4s4(int d[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                         int c0, int c1, int c2, int c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ int vperm_s4(int p) {
  int st = p >> 6, r64 = p & 63, hh = r64 >> 5, r32 = r64 & 31;
  int t4 = r32 >> 3, nib = r32 & 7, j = nib >> 1, e = nib & 1;
  return 8 * (8 * st + 4 * hh + j) + 2 * t4 + e;
}
__device__ __forceinline__ void mma_u8s8(int d[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                         int c0, int c1, int c2, int c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ int swz64(int r, int c4) { return c4 ^ ((r >> 1) & 3); }
__device__ __forceinline__ int vswz128(int r, int c8) { return c8 ^ (r & 7); }
__device__ __forceinline__ int vperm(int p) {
  int s = p >> 5, pp = p & 31, half = pp >> 4, q = pp & 15, t = q >> 2, r = q & 3, jj = r >> 1, e = r & 1;
  return 8 * (4 * s + 2 * half + jj) + 2 * t + e;
}

__device__ __forceinline__ uint32_t pack32(int q, int lane) {
  int q_odd = __shfl_down_sync(0xffffffffu, q, 1);
  uint32_t b = (uint32_t)((q & 0xF) | ((q_odd & 0xF) << 4));
  uint32_t b1 = __shfl_down_sync(0xffffffffu, b, 2);
  uint32_t b2 = __shfl_down_sync(0xffffffffu, b, 4);
  uint32_t b3 = __shfl_down_sync(0xffffffffu, b, 6);
  return b | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void fwht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
    float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
    float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
    float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
    bool hi = (lane & mask) != 0;
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
  v0 = (a0 + a2) * INV_SQRT128;
  v1 = (a1 + a3) * INV_SQRT128;
  v2 = (a0 - a2) * INV_SQRT128;
  v3 = (a1 - a3) * INV_SQRT128;
}

__device__ __forceinline__ void quant_bk128_sym_s4(
    float v0, float v1, float v2, float v3, int lane,
    uint8_t* dst64, float& out_sc) {
  float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  #pragma unroll
  for (int m = 16; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
  const bool nz = am > 1e-12f;
  const float sc = nz ? (am * (1.0f / 7.0f)) : 0.0f;
  const float inv_sc = nz ? (7.0f / am) : 0.0f;
  int q0 = nz ? min(7, max(-7, __float2int_rn(v0 * inv_sc))) : 0;
  int q1 = nz ? min(7, max(-7, __float2int_rn(v1 * inv_sc))) : 0;
  int q2 = nz ? min(7, max(-7, __float2int_rn(v2 * inv_sc))) : 0;
  int q3 = nz ? min(7, max(-7, __float2int_rn(v3 * inv_sc))) : 0;
  uint32_t w0 = pack32(q0, lane), w1 = pack32(q1, lane), w2 = pack32(q2, lane), w3 = pack32(q3, lane);
  if ((lane & 7) == 0) {
    int g = lane >> 3;
    uint32_t* p32 = reinterpret_cast<uint32_t*>(dst64);
    p32[g] = w0; p32[g + 4] = w1; p32[g + 8] = w2; p32[g + 12] = w3;
  }
  out_sc = sc;
}

__device__ __forceinline__ void quant_bk128_asym_s4(
    float v0, float v1, float v2, float v3, int lane,
    uint8_t* dst64, float& out_sc, float& out_zmid, int& out_sumq) {
  float lo = fminf(fminf(v0, v1), fminf(v2, v3));
  float hi = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
  #pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, m));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, m));
  }
  const float span = hi - lo;
  const bool nz = span > 1e-12f;
  const float sc = nz ? (span * (1.0f / 15.0f)) : 0.0f;
  const float inv_sc = nz ? (15.0f / span) : 0.0f;
  const float z_mid = nz ? (lo + 8.0f * sc) : 0.0f;
  int q0 = nz ? (min(15, max(0, __float2int_rn((v0 - lo) * inv_sc))) - 8) : 0;
  int q1 = nz ? (min(15, max(0, __float2int_rn((v1 - lo) * inv_sc))) - 8) : 0;
  int q2 = nz ? (min(15, max(0, __float2int_rn((v2 - lo) * inv_sc))) - 8) : 0;
  int q3 = nz ? (min(15, max(0, __float2int_rn((v3 - lo) * inv_sc))) - 8) : 0;
  int sq = (q0 + q1) + (q2 + q3);
  #pragma unroll
  for (int m = 16; m >= 1; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
  uint32_t w0 = pack32(q0, lane), w1 = pack32(q1, lane), w2 = pack32(q2, lane), w3 = pack32(q3, lane);
  if ((lane & 7) == 0) {
    int g = lane >> 3;
    uint32_t* p32 = reinterpret_cast<uint32_t*>(dst64);
    p32[g] = w0; p32[g + 4] = w1; p32[g + 8] = w2; p32[g + 12] = w3;
  }
  out_sc = sc;
  out_zmid = z_mid;
  out_sumq = sq;
}

template <typename PosT>
__global__ void fused_qnorm_rope_fwht128_s4_bk128_nhd(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ QW,
    const __nv_bfloat16* __restrict__ CosSin, const PosT* __restrict__ Pos,
    uint8_t* __restrict__ Q4, float* __restrict__ QM,
    int Nq, int H, int64_t stride_n, int64_t stride_h, int rope_dim, float eps) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok_h = blockIdx.x * 8 + warp;
  if (tok_h >= Nq * H) return;
  const int t = tok_h / H, h = tok_h - t * H;
  const __nv_bfloat16* q_ptr = Q + (size_t)t * stride_n + (size_t)h * stride_h;
  float v0 = __bfloat162float(q_ptr[lane]);
  float v1 = __bfloat162float(q_ptr[lane + 32]);
  float v2 = __bfloat162float(q_ptr[lane + 64]);
  float v3 = __bfloat162float(q_ptr[lane + 96]);
  float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  #pragma unroll
  for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  float rstd = rsqrtf(ss * (1.0f / 128.0f) + eps);
  __nv_bfloat16 b0 = __float2bfloat16(v0 * rstd * __bfloat162float(QW[lane]));
  __nv_bfloat16 b1 = __float2bfloat16(v1 * rstd * __bfloat162float(QW[lane + 32]));
  __nv_bfloat16 b2 = __float2bfloat16(v2 * rstd * __bfloat162float(QW[lane + 64]));
  __nv_bfloat16 b3 = __float2bfloat16(v3 * rstd * __bfloat162float(QW[lane + 96]));

  const int64_t pos = (int64_t)Pos[t];
  const __nv_bfloat16* cs = CosSin + pos * rope_dim;
  if (rope_dim == 128) {
    __nv_bfloat16 c0 = cs[lane], s0 = cs[64 + lane];
    __nv_bfloat16 c1 = cs[lane + 32], s1 = cs[64 + lane + 32];
    __nv_bfloat16 r0 = __hsub(__hmul(b0, c0), __hmul(b2, s0));
    __nv_bfloat16 r2 = __hadd(__hmul(b2, c0), __hmul(b0, s0));
    __nv_bfloat16 r1 = __hsub(__hmul(b1, c1), __hmul(b3, s1));
    __nv_bfloat16 r3 = __hadd(__hmul(b3, c1), __hmul(b1, s1));
    b0 = r0; b1 = r1; b2 = r2; b3 = r3;
  } else if (rope_dim == 64) {
    __nv_bfloat16 c0 = cs[lane], s0 = cs[32 + lane];
    __nv_bfloat16 r0 = __hsub(__hmul(b0, c0), __hmul(b1, s0));
    __nv_bfloat16 r1 = __hadd(__hmul(b1, c0), __hmul(b0, s0));
    b0 = r0; b1 = r1;
  }
  v0 = __bfloat162float(b0); v1 = __bfloat162float(b1); v2 = __bfloat162float(b2); v3 = __bfloat162float(b3);
  fwht128_warp(v0, v1, v2, v3, lane);
  float sc, zmid;
  int sq;
  quant_bk128_asym_s4(v0, v1, v2, v3, lane, Q4 + ((size_t)h * Nq + t) * D_U4_BYTES, sc, zmid, sq);
  if (lane == 0) {
    // QM = [sq, sq*sum_q, zq, 0]
    float4* mp = reinterpret_cast<float4*>(QM + ((size_t)h * Nq + t) * META_F);
    *mp = make_float4(sc, sc * (float)sq, zmid, 0.0f);
  }
}

__global__ void quant_q_fwht128_s4_bk128_nhd(
    const __nv_bfloat16* __restrict__ Q, uint8_t* __restrict__ Q4, float* __restrict__ QM,
    int Nq, int H, int64_t stride_n, int64_t stride_h) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok_h = blockIdx.x * 8 + warp;
  if (tok_h >= Nq * H) return;
  const int t = tok_h / H, h = tok_h - t * H;
  const __nv_bfloat16* q_ptr = Q + (size_t)t * stride_n + (size_t)h * stride_h;
  float v0 = __bfloat162float(q_ptr[lane]);
  float v1 = __bfloat162float(q_ptr[lane + 32]);
  float v2 = __bfloat162float(q_ptr[lane + 64]);
  float v3 = __bfloat162float(q_ptr[lane + 96]);
  fwht128_warp(v0, v1, v2, v3, lane);
  float sc, zmid;
  int sq;
  quant_bk128_asym_s4(v0, v1, v2, v3, lane, Q4 + ((size_t)h * Nq + t) * D_U4_BYTES, sc, zmid, sq);
  if (lane == 0) {
    float4* mp = reinterpret_cast<float4*>(QM + ((size_t)h * Nq + t) * META_F);
    *mp = make_float4(sc, sc * (float)sq, zmid, 0.0f);
  }
}

__global__ void quant_k_fwht128_s4_bk128_nhd(
    const __nv_bfloat16* __restrict__ K, const float* __restrict__ km_global,
    uint8_t* __restrict__ K4, float* __restrict__ KM,
    int N_used, int Np, int H, int64_t stride_n, int64_t stride_h, float k_extra) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok_h = blockIdx.x * 8 + warp;
  if (tok_h >= Np * H) return;
  const int h = tok_h / Np, t = tok_h - h * Np;
  uint8_t* k4_dst = K4 + ((size_t)h * Np + t) * D_U4_BYTES;
  float4* mp = reinterpret_cast<float4*>(KM + ((size_t)h * Np + t) * META_F);
  if (t >= N_used) {
    if ((lane & 7) == 0) {
      int g = lane >> 3;
      uint32_t* p32 = reinterpret_cast<uint32_t*>(k4_dst);
      p32[g] = 0; p32[g + 4] = 0; p32[g + 8] = 0; p32[g + 12] = 0;
    }
    if (lane == 0) *mp = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  const __nv_bfloat16* k_ptr = K + (size_t)t * stride_n + (size_t)h * stride_h;
  float v0 = __bfloat162float(k_ptr[lane]);
  float v1 = __bfloat162float(k_ptr[lane + 32]);
  float v2 = __bfloat162float(k_ptr[lane + 64]);
  float v3 = __bfloat162float(k_ptr[lane + 96]);
  if (km_global != nullptr) {
    const float* mrow = km_global + (size_t)h * D;
    v0 -= mrow[lane]; v1 -= mrow[lane + 32]; v2 -= mrow[lane + 64]; v3 -= mrow[lane + 96];
  }
  fwht128_warp(v0, v1, v2, v3, lane);
  float sc, zmid;
  int sq;
  quant_bk128_asym_s4(v0, v1, v2, v3, lane, k4_dst, sc, zmid, sq);
  if (lane == 0) {
    // KM = [sk*ke, zk*ke, (sk*sum_k + 128*zk)*ke, 0]
    *mp = make_float4(sc * k_extra, zmid * k_extra, (sc * (float)sq + 128.0f * zmid) * k_extra, 0.0f);
  }
}

template <int BKV>
__global__ void quant_v_int8_nhd(
    const __nv_bfloat16* __restrict__ V, int N, int Np, int64_t stride_n, int64_t stride_h,
    int8_t* __restrict__ Vt, float* __restrict__ SV) {
  const int kt = blockIdx.x, h = blockIdx.y, d = threadIdx.x, ntiles = Np / BKV;
  __shared__ __nv_bfloat16 tile[BKV][D + 8];
  const __nv_bfloat16* h_base = V + (size_t)h * stride_h;
  for (int i = d; i < BKV * 16; i += D) {
    int r = i >> 4, c = i & 15, nr = kt * BKV + r;
    uint4 v = (nr < N) ? *reinterpret_cast<const uint4*>(h_base + (size_t)nr * stride_n + c * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&tile[r][c * 8]) = v;
  }
  __syncthreads();
  float am = 0.f;
  #pragma unroll
  for (int r = 0; r < BKV; r++) am = fmaxf(am, fabsf(__bfloat162float(tile[r][d])));
  float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.f;
  float inv = (am > 1e-12f) ? (127.0f / am) : 0.f;
  SV[((size_t)h * ntiles + kt) * D + d] = sc;
  uint4* dst = reinterpret_cast<uint4*>(Vt + (((size_t)h * ntiles + kt) * D + d) * BKV);
  #pragma unroll
  for (int c4 = 0; c4 < BKV / 16; c4++) {
    uint32_t out[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t f[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        float x = __bfloat162float(tile[vperm(c4 * 16 + i * 4 + u)][d]);
        f[u] = __float_as_uint(fminf(fmaxf(fmaf(x, inv, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
      }
      out[i] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
    }
    dst[c4] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// Per-tile per-channel INT4 s4 [-7, +7] V quantizer (+ optional -vm_global Global Smooth-V!)
// Writes Vt_s4 [H, Np/128, D, 64] uint8 (HALF the bytes of INT8 V!) and SV [H, Np/128, D] float32.
template <int BKV>
__global__ void quant_v_s4_nhd(
    const __nv_bfloat16* __restrict__ V, const float* __restrict__ vm_global,
    int N, int Np, int64_t stride_n, int64_t stride_h,
    uint8_t* __restrict__ Vt4, float* __restrict__ SV) {
  const int kt = blockIdx.x, h = blockIdx.y, d = threadIdx.x, ntiles = Np / BKV;
  __shared__ __nv_bfloat16 tile[BKV][D + 8];
  const __nv_bfloat16* h_base = V + (size_t)h * stride_h;
  for (int i = d; i < BKV * 16; i += D) {
    int r = i >> 4, c = i & 15, nr = kt * BKV + r;
    uint4 v = (nr < N) ? *reinterpret_cast<const uint4*>(h_base + (size_t)nr * stride_n + c * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&tile[r][c * 8]) = v;
  }
  __syncthreads();
  const float vm = (vm_global != nullptr) ? vm_global[(size_t)h * D + d] : 0.0f;
  float am = 0.f;
  #pragma unroll
  for (int r = 0; r < BKV; r++) {
    float val = (kt * BKV + r < N) ? (__bfloat162float(tile[r][d]) - vm) : 0.0f;
    am = fmaxf(am, fabsf(val));
  }
  float sc = (am > 1e-12f) ? (am * (1.0f / 7.0f)) : 0.f;
  float inv = (am > 1e-12f) ? (7.0f / am) : 0.f;
  SV[((size_t)h * ntiles + kt) * D + d] = sc;
  // Pack 128 s4 nibbles -> 64 bytes = 4 x uint4 (16 uint32_t)
  uint4* dst = reinterpret_cast<uint4*>(Vt4 + (((size_t)h * ntiles + kt) * D + d) * 64);
  #pragma unroll
  for (int c4 = 0; c4 < 4; c4++) {
    uint32_t out[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t word = 0;
      #pragma unroll
      for (int u = 0; u < 8; u++) {
        int p = c4 * 32 + i * 8 + u;
        int kr = vperm_s4(p);
        float val = (kt * BKV + kr < N) ? (__bfloat162float(tile[kr][d]) - vm) : 0.0f;
        int q = min(7, max(-7, __float2int_rn(val * inv)));
        word |= ((uint32_t)(q & 0xF)) << (u * 4);
      }
      out[i] = word;
    }
    dst[c4] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

template <int BQ, int BKV>
struct SmemV5Full {
  static constexpr int K_OFF = 0;
  static constexpr int K_BYTES = BKV * D_U4_BYTES;    // 8 KB
  static constexpr int V_OFF = K_OFF + K_BYTES;
  static constexpr int V_BYTES = D * (BKV / 2);       // 8 KB (HALF of INT8 V!)
  static constexpr int KM_OFF = V_OFF + V_BYTES;
  static constexpr int KM_BYTES = BKV * META_F * 4;   // 2 KB
  static constexpr int SV_OFF = KM_OFF + KM_BYTES;
  static constexpr int SV_BYTES = D * 4;              // 512 B
  static constexpr int QM_OFF = SV_OFF + SV_BYTES;
  static constexpr int QM_BYTES = BQ * META_F * 4;    // 1 KB
  static constexpr int TOTAL = ((QM_OFF + QM_BYTES) + 127) / 128 * 128;  // 19.6 KB -> 3-4 CTAs/SM!!
};

// V5-Full: BOTH QK (m16n8k64.s4.s4) AND PV (m16n8k64.u4.s4) on SM89 1421 TOPS INT4 Tensor Core!
template <int BQ, int BKV, int MERGE_MODE, int MIN_CTA>
__global__ void __launch_bounds__((BQ / 16) * 32, MIN_CTA)
attn_v5_full_s4_fwd(
    const uint8_t* __restrict__ Q4, const float* __restrict__ QM,
    const uint8_t* __restrict__ K4, const float* __restrict__ KM,
    const uint8_t* __restrict__ Vt4, const float* __restrict__ SV,
    const float* __restrict__ VM_global,
    __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
    const __nv_bfloat16* __restrict__ O_prev, const float* __restrict__ LSE_prev,
    int H, int Hkv, int Nq, int Nkv, int Nkv_p) {
  using L = SmemV5Full<BQ, BKV>;
  constexpr int THREADS = (BQ / 16) * 32;
  constexpr int NTK = BKV / 8;   // 16
  constexpr int KST = BKV / 64;  // 2 (HALF of INT8 PV!)

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int qb = blockIdx.x, h = blockIdx.y, b = blockIdx.z, hk = h / (H / Hkv);
  const size_t bh = (size_t)b * H + h, bhk = (size_t)b * Hkv + hk;
  const int q0 = qb * BQ;
  const uint32_t sbase = smem_u32(smem);

  const uint8_t* Qg = Q4 + (bh * Nq + q0) * D_U4_BYTES;
  const uint8_t* Kg = K4 + bhk * (size_t)Nkv_p * D_U4_BYTES;
  const uint8_t* Vg = Vt4 + bhk * (size_t)(Nkv_p / BKV) * D * (BKV / 2);
  const float* KMg = KM + bhk * (size_t)Nkv_p * META_F;
  const float* SVg = SV + bhk * (size_t)(Nkv_p / BKV) * D;
  const int ntiles = (Nkv + BKV - 1) / BKV;

  {
    constexpr int Q_IT = (BQ * 4) / THREADS;
    #pragma unroll
    for (int it = 0; it < Q_IT; it++) {
      int i = tid + it * THREADS, r = i >> 2, c4 = i & 3;
      bool ok = q0 + r < Nq;
      cp_async16(sbase + r * D_U4_BYTES + (swz64(r, c4) << 4),
                 ok ? (const void*)(Qg + (size_t)r * D_U4_BYTES + (c4 << 4)) : (const void*)Q4, ok);
    }
    if (tid < BQ) {
      bool ok = q0 + tid < Nq;
      cp_async16(sbase + L::QM_OFF + tid * 16,
                 ok ? (const void*)(QM + (bh * Nq + q0 + tid) * META_F) : (const void*)QM, ok);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;
  const int wq = warp * 16;

  uint32_t qf[2][4];
  #pragma unroll
  for (int bb = 0; bb < 2; bb++) {
    int r = wq + a_row_l, c4 = bb * 2 + a_ch_l;
    ldsm_x4(qf[bb][0], qf[bb][1], qf[bb][2], qf[bb][3], sbase + r * D_U4_BYTES + (swz64(r, c4) << 4));
  }
  __syncthreads();

  auto load_k = [&](int j) {
    const int k0 = j * BKV;
    constexpr int K_IT = (BKV * 4) / THREADS;
    #pragma unroll
    for (int it = 0; it < K_IT; it++) {
      int i = tid + it * THREADS, r = i >> 2, c4 = i & 3;
      bool ok = k0 + r < Nkv;
      cp_async16(sbase + L::K_OFF + r * D_U4_BYTES + (swz64(r, c4) << 4),
                 ok ? (const void*)(Kg + (size_t)(k0 + r) * D_U4_BYTES + (c4 << 4)) : (const void*)K4, ok);
    }
    if (tid < BKV) {
      cp_async16(sbase + L::KM_OFF + tid * 16, KMg + (size_t)(k0 + tid) * META_F, true);
    }
  };
  auto load_v = [&](int j) {
    const uint8_t* Vtile = Vg + (size_t)j * D * (BKV / 2);
    constexpr int V_IT = (D * 4) / THREADS;  // 4 loads/thread (HALF of INT8 V!)
    #pragma unroll
    for (int it = 0; it < V_IT; it++) {
      int i = tid + it * THREADS, r = i >> 2, c4 = i & 3;
      cp_async16(sbase + L::V_OFF + r * 64 + (swz64(r, c4) << 4), Vtile + (size_t)r * 64 + (c4 << 4), true);
    }
    if (tid < D / 4) {
      cp_async16(sbase + L::SV_OFF + tid * 16, SVg + (size_t)j * D + tid * 4, true);
    }
  };

  load_k(0);
  cp_commit();

  float o[16][4];
  #pragma unroll
  for (int i = 0; i < 16; i++)
    #pragma unroll
    for (int r = 0; r < 4; r++) o[i][r] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

  const uint32_t sK = sbase + L::K_OFF, sV = sbase + L::V_OFF;
  const float4* kmp = reinterpret_cast<const float4*>(smem + L::KM_OFF);
  const float* svp = reinterpret_cast<const float*>(smem + L::SV_OFF);
  const float4* qmp = reinterpret_cast<const float4*>(smem + L::QM_OFF);

  for (int j = 0; j < ntiles; j++) {
    cp_wait<0>();
    __syncthreads();
    load_v(j);
    cp_commit();

    float s[NTK][4];
    float4 qm0 = qmp[wq + g];
    float4 qm1 = qmp[wq + g + 8];
    const float nq0 = qm0.x * -MAGIC_F;
    const float nq1 = qm1.x * -MAGIC_F;

    constexpr int QK_CH = 4;
    #pragma unroll
    for (int nt0 = 0; nt0 < NTK; nt0 += QK_CH) {
      int dq[QK_CH][4];
      #pragma unroll
      for (int bb = 0; bb < 2; bb++) {
        uint32_t kb[QK_CH][2];
        #pragma unroll
        for (int q2 = 0; q2 < QK_CH / 2; q2++) {
          int r = (nt0 / 2 + q2) * 16 + b_row_l, c4 = bb * 2 + b_ch_l;
          ldsm_x4(kb[2 * q2][0], kb[2 * q2][1], kb[2 * q2 + 1][0], kb[2 * q2 + 1][1],
                  sK + r * D_U4_BYTES + (swz64(r, c4) << 4));
        }
        #pragma unroll
        for (int q = 0; q < QK_CH; q++) {
          if (bb == 0) mma_s4(dq[q], qf[0], kb[q][0], kb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
          else mma_s4(dq[q], qf[1], kb[q][0], kb[q][1], dq[q][0], dq[q][1], dq[q][2], dq[q][3]);
        }
      }
      #pragma unroll
      for (int q = 0; q < QK_CH; q++) {
        const int nt = nt0 + q;
        float4 ka = kmp[nt * 8 + 2 * t4];
        float4 kbv = kmp[nt * 8 + 2 * t4 + 1];
        s[nt][0] = fmaf(__int_as_float(dq[q][0]), qm0.x, nq0) * ka.x;
        s[nt][1] = fmaf(__int_as_float(dq[q][1]), qm0.x, nq0) * kbv.x;
        s[nt][2] = fmaf(__int_as_float(dq[q][2]), qm1.x, nq1) * ka.x;
        s[nt][3] = fmaf(__int_as_float(dq[q][3]), qm1.x, nq1) * kbv.x;
      }
    }

    const int k0 = j * BKV;
    if (k0 + BKV > Nkv) {
      #pragma unroll
      for (int nt = 0; nt < NTK; nt++)
        #pragma unroll
        for (int r = 0; r < 4; r++) {
          int key = k0 + nt * 8 + 2 * t4 + (r & 1);
          if (key >= Nkv) s[nt][r] = -1e30f;
        }
    }

    float tm0 = -1e30f, tm1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < NTK; nt++) {
      tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

    const bool ok0 = tm0 > -1e20f, ok1 = tm1 > -1e20f;
    const float mx0 = fmaxf(m0, tm0), mx1 = fmaxf(m1, tm1);
    const float al0 = ok0 ? ex2(m0 - mx0) : 1.0f;
    const float al1 = ok1 ? ex2(m1 - mx1) : 1.0f;
    const float sp0 = ok0 ? (ex2(tm0 - mx0) * INV_15) : 0.f;
    const float sp1 = ok1 ? (ex2(tm1 - mx1) * INV_15) : 0.f;
    const float b0 = ok0 ? (tm0 - LOG2_15) : 0.f;
    const float b1 = ok1 ? (tm1 - LOG2_15) : 0.f;
    m0 = mx0;
    m1 = mx1;

    const float np0 = sp0 * -MAGIC_F, np1 = sp1 * -MAGIC_F;
    if (al0 != 1.0f) {
      #pragma unroll
      for (int on = 0; on < 16; on++) { o[on][0] *= al0; o[on][1] *= al0; }
    }
    if (al1 != 1.0f) {
      #pragma unroll
      for (int on = 0; on < 16; on++) { o[on][2] *= al1; o[on][3] *= al1; }
    }

    cp_wait<0>();
    __syncthreads();
    if (j + 1 < ntiles) {
      load_k(j + 1);
      cp_commit();
    }

    // Ex2Pipe2 U4xS4 PV: ONLY KST=2 (32 mma.m16n8k64.u4.s4 @ 1421 TOPS!)
    float ps0 = 0.f, ps1 = 0.f;
    int dv[16][4];
    #pragma unroll
    for (int st = 0; st < KST; st++) {
      uint32_t pf[4];
      #pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        uint32_t w0 = 0, w1 = 0;
        #pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          const int nt = 8 * st + 4 * hh + jj;
          float p0 = ex2(s[nt][0] - b0), p1 = ex2(s[nt][1] - b0);
          float p2 = ex2(s[nt][2] - b1), p3 = ex2(s[nt][3] - b1);
          ps0 += p0 + p1;
          ps1 += p2 + p3;
          uint32_t u0 = __float_as_uint(p0 + MAGIC_F) & 0xFu;
          uint32_t u1 = __float_as_uint(p1 + MAGIC_F) & 0xFu;
          uint32_t u2 = __float_as_uint(p2 + MAGIC_F) & 0xFu;
          uint32_t u3 = __float_as_uint(p3 + MAGIC_F) & 0xFu;
          w0 |= (u0 << (jj * 8)) | (u1 << (jj * 8 + 4));
          w1 |= (u2 << (jj * 8)) | (u3 << (jj * 8 + 4));
        }
        pf[2 * hh] = w0;
        pf[2 * hh + 1] = w1;
      }
      #pragma unroll
      for (int grp = 0; grp < 4; grp++) {
        uint32_t vb[4][2];
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; nt2++) {
          int r = grp * 32 + nt2 * 16 + b_row_l, c4 = st * 2 + b_ch_l;
          ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                  sV + r * 64 + (swz64(r, c4) << 4));
        }
        #pragma unroll
        for (int q = 0; q < 4; q++) {
          const int on = grp * 4 + q;
          if (st == 0) mma_u4s4(dv[on], pf, vb[q][0], vb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
          else mma_u4s4(dv[on], pf, vb[q][0], vb[q][1], dv[on][0], dv[on][1], dv[on][2], dv[on][3]);
        }
      }
    }
    l0 = fmaf(l0, al0, ps0 * sp0);
    l1 = fmaf(l1, al1, ps1 * sp1);
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      float2 v2 = *reinterpret_cast<const float2*>(svp + on * 8 + 2 * t4);
      o[on][0] = fmaf(fmaf(__int_as_float(dv[on][0]), sp0, np0), v2.x, o[on][0]);
      o[on][1] = fmaf(fmaf(__int_as_float(dv[on][1]), sp0, np0), v2.y, o[on][1]);
      o[on][2] = fmaf(fmaf(__int_as_float(dv[on][2]), sp1, np1), v2.x, o[on][2]);
      o[on][3] = fmaf(fmaf(__int_as_float(dv[on][3]), sp1, np1), v2.y, o[on][3]);
    }
  }

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f, inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
  const int rq0 = q0 + wq + g, rq1 = rq0 + 8;
  constexpr float LN2 = 0.69314718055994530942f;
  const float* vmh = (VM_global != nullptr) ? (VM_global + (size_t)h * D) : nullptr;

  if constexpr (MERGE_MODE == 1) {
    const float lse1_0 = (l0 > 0.f) ? (m0 * LN2 + logf(l0)) : -1e30f;
    const float lse1_1 = (l1 > 0.f) ? (m1 * LN2 + logf(l1)) : -1e30f;
    const float lse0_0 = (rq0 < Nq) ? LSE_prev[bh * Nq + rq0] : -1e30f;
    const float lse0_1 = (rq1 < Nq) ? LSE_prev[bh * Nq + rq1] : -1e30f;
    const float mx_0 = fmaxf(lse0_0, lse1_0), e0_0 = expf(lse0_0 - mx_0), e1_0 = expf(lse1_0 - mx_0);
    const float invs_0 = 1.f / (e0_0 + e1_0), w0_0 = e0_0 * invs_0, w1_0 = e1_0 * invs_0 * inv0;
    const float mx_1 = fmaxf(lse0_1, lse1_1), e0_1 = expf(lse0_1 - mx_1), e1_1 = expf(lse1_1 - mx_1);
    const float invs_1 = 1.f / (e0_1 + e1_1), w0_1 = e0_1 * invs_1, w1_1 = e1_1 * invs_1 * inv1;
    const __nv_bfloat16* Op = O_prev + bh * Nq * D;
    __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
    const size_t nhd_stride = (size_t)H * D;
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      float vx = vmh ? vmh[c] : 0.f, vy = vmh ? vmh[c + 1] : 0.f;
      if (rq0 < Nq) {
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq0 * D + c));
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) =
            __floats2bfloat162_rn(fmaf(w0_0, p0.x, w1_0 * o[on][0]) + vx, fmaf(w0_0, p0.y, w1_0 * o[on][1]) + vy);
      }
      if (rq1 < Nq) {
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq1 * D + c));
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) =
            __floats2bfloat162_rn(fmaf(w0_1, p1.x, w1_1 * o[on][2]) + vx, fmaf(w0_1, p1.y, w1_1 * o[on][3]) + vy);
      }
    }
  } else if constexpr (MERGE_MODE == 2) {
    __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
    const size_t nhd_stride = (size_t)H * D;
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      float vx = vmh ? vmh[c] : 0.f, vy = vmh ? vmh[c + 1] : 0.f;
      if (rq0 < Nq) *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) = __floats2bfloat162_rn(o[on][0] * inv0 + vx, o[on][1] * inv0 + vy);
      if (rq1 < Nq) *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) = __floats2bfloat162_rn(o[on][2] * inv1 + vx, o[on][3] * inv1 + vy);
    }
  } else {
    __nv_bfloat16* Og = O + bh * Nq * D;
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      if (rq0 < Nq) *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq0 * D + c) = __floats2bfloat162_rn(o[on][0] * inv0, o[on][1] * inv0);
      if (rq1 < Nq) *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq1 * D + c) = __floats2bfloat162_rn(o[on][2] * inv1, o[on][3] * inv1);
    }
    if (LSE != nullptr && t4 == 0) {
      if (rq0 < Nq) LSE[bh * Nq + rq0] = (l0 > 0.f) ? (m0 * LN2 + logf(l0)) : -1e30f;
      if (rq1 < Nq) LSE[bh * Nq + rq1] = (l1 > 0.f) ? (m1 * LN2 + logf(l1)) : -1e30f;
    }
  }
}

template <int BQ, int BKV>
struct SmemV5 {
  static constexpr int K_OFF = 0;
  static constexpr int K_BYTES = BKV * D_U4_BYTES;    // 8 KB
  static constexpr int V_OFF = K_OFF + K_BYTES;
  static constexpr int V_BYTES = D * BKV;             // 16 KB
  static constexpr int KM_OFF = V_OFF + V_BYTES;
  static constexpr int KM_BYTES = BKV * META_F * 4;   // 2 KB
  static constexpr int SV_OFF = KM_OFF + KM_BYTES;
  static constexpr int SV_BYTES = D * 4;              // 512 B
  static constexpr int QM_OFF = SV_OFF + SV_BYTES;
  static constexpr int QM_BYTES = BQ * META_F * 4;    // 1 KB
  static constexpr int TOTAL = ((QM_OFF + QM_BYTES) + 127) / 128 * 128;  // 27.6 KB -> 2-3 CTAs/SM!!
};

// STACK:0 Bk=128 Asym-s4 QK (1421 TOPS!) + Ex2Pipe4 INT8-PV + Fused Ring Merge!
template <int BQ, int BKV, int MERGE_MODE, bool HAS_ZP, int MIN_CTA>
__global__ void __launch_bounds__((BQ / 16) * 32, MIN_CTA)
attn_v5_bk128_fwd(
    const uint8_t* __restrict__ Q4, const float* __restrict__ QM,
    const uint8_t* __restrict__ K4, const float* __restrict__ KM,
    const int8_t* __restrict__ Vt, const float* __restrict__ SV,
    __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
    const __nv_bfloat16* __restrict__ O_prev, const float* __restrict__ LSE_prev,
    int H, int Hkv, int Nq, int Nkv, int Nkv_p) {
  using L = SmemV5<BQ, BKV>;
  constexpr int THREADS = (BQ / 16) * 32;
  constexpr int NTK = BKV / 8;
  constexpr int KST = BKV / 32;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int qb = blockIdx.x, h = blockIdx.y, b = blockIdx.z, hk = h / (H / Hkv);
  const size_t bh = (size_t)b * H + h, bhk = (size_t)b * Hkv + hk;
  const int q0 = qb * BQ;
  const uint32_t sbase = smem_u32(smem);

  const uint8_t* Qg = Q4 + (bh * Nq + q0) * D_U4_BYTES;
  const uint8_t* Kg = K4 + bhk * (size_t)Nkv_p * D_U4_BYTES;
  const int8_t* Vg = Vt + bhk * (size_t)Nkv_p * D;
  const float* KMg = KM + bhk * (size_t)Nkv_p * META_F;
  const float* SVg = SV + bhk * (size_t)(Nkv_p / BKV) * D;
  const int ntiles = (Nkv + BKV - 1) / BKV;

  {
    constexpr int Q_IT = (BQ * 4) / THREADS;
    #pragma unroll
    for (int it = 0; it < Q_IT; it++) {
      int i = tid + it * THREADS, r = i >> 2, c4 = i & 3;
      bool ok = q0 + r < Nq;
      cp_async16(sbase + r * D_U4_BYTES + (swz64(r, c4) << 4),
                 ok ? (const void*)(Qg + (size_t)r * D_U4_BYTES + (c4 << 4)) : (const void*)Q4, ok);
    }
    if (tid < BQ) {
      bool ok = q0 + tid < Nq;
      cp_async16(sbase + L::QM_OFF + tid * 16,
                 ok ? (const void*)(QM + (bh * Nq + q0 + tid) * META_F) : (const void*)QM, ok);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;
  const int wq = warp * 16;

  uint32_t qf[2][4];
  #pragma unroll
  for (int bb = 0; bb < 2; bb++) {
    int r = wq + a_row_l, c4 = bb * 2 + a_ch_l;
    ldsm_x4(qf[bb][0], qf[bb][1], qf[bb][2], qf[bb][3], sbase + r * D_U4_BYTES + (swz64(r, c4) << 4));
  }
  __syncthreads();

  auto load_k = [&](int j) {
    const int k0 = j * BKV;
    constexpr int K_IT = (BKV * 4) / THREADS;
    #pragma unroll
    for (int it = 0; it < K_IT; it++) {
      int i = tid + it * THREADS, r = i >> 2, c4 = i & 3;
      bool ok = k0 + r < Nkv;
      cp_async16(sbase + L::K_OFF + r * D_U4_BYTES + (swz64(r, c4) << 4),
                 ok ? (const void*)(Kg + (size_t)(k0 + r) * D_U4_BYTES + (c4 << 4)) : (const void*)K4, ok);
    }
    if (tid < BKV) {
      cp_async16(sbase + L::KM_OFF + tid * 16, KMg + (size_t)(k0 + tid) * META_F, true);
    }
  };
  auto load_v = [&](int j) {
    const int8_t* Vtile = Vg + (size_t)j * D * BKV;
    constexpr int V_IT = (D * 8) / THREADS;
    #pragma unroll
    for (int it = 0; it < V_IT; it++) {
      int i = tid + it * THREADS, r = i >> 3, c8 = i & 7;
      cp_async16(sbase + L::V_OFF + r * BKV + (vswz128(r, c8) << 4), Vtile + (size_t)r * BKV + (c8 << 4), true);
    }
    if (tid < D / 4) {
      cp_async16(sbase + L::SV_OFF + tid * 16, SVg + (size_t)j * D + tid * 4, true);
    }
  };

  load_k(0);
  cp_commit();

  float o[16][4];
  #pragma unroll
  for (int i = 0; i < 16; i++)
    #pragma unroll
    for (int r = 0; r < 4; r++) o[i][r] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

  const uint32_t sK = sbase + L::K_OFF, sV = sbase + L::V_OFF;
  const float4* kmp = reinterpret_cast<const float4*>(smem + L::KM_OFF);
  const float* svp = reinterpret_cast<const float*>(smem + L::SV_OFF);
  const float4* qmp = reinterpret_cast<const float4*>(smem + L::QM_OFF);

  for (int j = 0; j < ntiles; j++) {
    cp_wait<0>();
    __syncthreads();
    load_v(j);
    cp_commit();

    float s[NTK][4];
    float4 qm0 = qmp[wq + g];
    float4 qm1 = qmp[wq + g + 8];
    const float nq0 = qm0.x * -MAGIC_F;
    const float nq1 = qm1.x * -MAGIC_F;

    constexpr int QK_CH = 4;
    #pragma unroll
    for (int nt0 = 0; nt0 < NTK; nt0 += QK_CH) {
      int dq[QK_CH][4];
      // Accumulate BOTH k=0..63 and k=64..127 into single int32 dq[q]!
      #pragma unroll
      for (int bb = 0; bb < 2; bb++) {
        uint32_t kb[QK_CH][2];
        #pragma unroll
        for (int q2 = 0; q2 < QK_CH / 2; q2++) {
          int r = (nt0 / 2 + q2) * 16 + b_row_l, c4 = bb * 2 + b_ch_l;
          ldsm_x4(kb[2 * q2][0], kb[2 * q2][1], kb[2 * q2 + 1][0], kb[2 * q2 + 1][1],
                  sK + r * D_U4_BYTES + (swz64(r, c4) << 4));
        }
        #pragma unroll
        for (int q = 0; q < QK_CH; q++) {
          if (bb == 0) mma_s4(dq[q], qf[0], kb[q][0], kb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
          else mma_s4(dq[q], qf[1], kb[q][0], kb[q][1], dq[q][0], dq[q][1], dq[q][2], dq[q][3]);
        }
      }
      #pragma unroll
      for (int q = 0; q < QK_CH; q++) {
        const int nt = nt0 + q;
        float4 ka = kmp[nt * 8 + 2 * t4];
        float4 kbv = kmp[nt * 8 + 2 * t4 + 1];
        if constexpr (HAS_ZP) {
          float zp0a = fmaf(qm0.y, ka.y, qm0.z * ka.z);
          float zp0b = fmaf(qm0.y, kbv.y, qm0.z * kbv.z);
          float zp1a = fmaf(qm1.y, ka.y, qm1.z * ka.z);
          float zp1b = fmaf(qm1.y, kbv.y, qm1.z * kbv.z);
          s[nt][0] = fmaf(fmaf(__int_as_float(dq[q][0]), qm0.x, nq0), ka.x, zp0a);
          s[nt][1] = fmaf(fmaf(__int_as_float(dq[q][1]), qm0.x, nq0), kbv.x, zp0b);
          s[nt][2] = fmaf(fmaf(__int_as_float(dq[q][2]), qm1.x, nq1), ka.x, zp1a);
          s[nt][3] = fmaf(fmaf(__int_as_float(dq[q][3]), qm1.x, nq1), kbv.x, zp1b);
        } else {
          s[nt][0] = fmaf(__int_as_float(dq[q][0]), qm0.x, nq0) * ka.x;
          s[nt][1] = fmaf(__int_as_float(dq[q][1]), qm0.x, nq0) * kbv.x;
          s[nt][2] = fmaf(__int_as_float(dq[q][2]), qm1.x, nq1) * ka.x;
          s[nt][3] = fmaf(__int_as_float(dq[q][3]), qm1.x, nq1) * kbv.x;
        }
      }
    }

    const int k0 = j * BKV;
    if (k0 + BKV > Nkv) {
      #pragma unroll
      for (int nt = 0; nt < NTK; nt++)
        #pragma unroll
        for (int r = 0; r < 4; r++) {
          int key = k0 + nt * 8 + 2 * t4 + (r & 1);
          if (key >= Nkv) s[nt][r] = -1e30f;
        }
    }

    float tm0 = -1e30f, tm1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < NTK; nt++) {
      tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

    const bool ok0 = tm0 > -1e20f, ok1 = tm1 > -1e20f;
    const float mx0 = fmaxf(m0, tm0), mx1 = fmaxf(m1, tm1);
    const float al0 = ok0 ? ex2(m0 - mx0) : 1.0f;
    const float al1 = ok1 ? ex2(m1 - mx1) : 1.0f;
    const float sp0 = ok0 ? (ex2(tm0 - mx0) * INV_255) : 0.f;
    const float sp1 = ok1 ? (ex2(tm1 - mx1) * INV_255) : 0.f;
    const float b0 = ok0 ? (tm0 - LOG2_255) : 0.f;
    const float b1 = ok1 ? (tm1 - LOG2_255) : 0.f;
    m0 = mx0;
    m1 = mx1;

    const float np0 = sp0 * -MAGIC_F, np1 = sp1 * -MAGIC_F;
    if (al0 != 1.0f) {
      #pragma unroll
      for (int on = 0; on < 16; on++) { o[on][0] *= al0; o[on][1] *= al0; }
    }
    if (al1 != 1.0f) {
      #pragma unroll
      for (int on = 0; on < 16; on++) { o[on][2] *= al1; o[on][3] *= al1; }
    }

    cp_wait<0>();
    __syncthreads();
    if (j + 1 < ntiles) {
      load_k(j + 1);
      cp_commit();
    }

    float ps0 = 0.f, ps1 = 0.f;
    int dv[16][4];
    #pragma unroll
    for (int st = 0; st < KST; st++) {
      uint32_t pf[4];
      #pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int ja = 4 * st + 2 * hh, jb = ja + 1;
        float p0 = ex2(s[ja][0] - b0), p1 = ex2(s[ja][1] - b0);
        float p2 = ex2(s[jb][0] - b0), p3 = ex2(s[jb][1] - b0);
        float p4 = ex2(s[ja][2] - b1), p5 = ex2(s[ja][3] - b1);
        float p6 = ex2(s[jb][2] - b1), p7 = ex2(s[jb][3] - b1);
        ps0 += (p0 + p1) + (p2 + p3);
        ps1 += (p4 + p5) + (p6 + p7);
        uint32_t f0 = __float_as_uint(p0 + MAGIC_F), f1 = __float_as_uint(p1 + MAGIC_F);
        uint32_t f2 = __float_as_uint(p2 + MAGIC_F), f3 = __float_as_uint(p3 + MAGIC_F);
        uint32_t f4 = __float_as_uint(p4 + MAGIC_F), f5 = __float_as_uint(p5 + MAGIC_F);
        uint32_t f6 = __float_as_uint(p6 + MAGIC_F), f7 = __float_as_uint(p7 + MAGIC_F);
        pf[2 * hh] = __byte_perm(__byte_perm(f0, f1, 0x0040), __byte_perm(f2, f3, 0x0040), 0x5410);
        pf[2 * hh + 1] = __byte_perm(__byte_perm(f4, f5, 0x0040), __byte_perm(f6, f7, 0x0040), 0x5410);
      }
      #pragma unroll
      for (int grp = 0; grp < 4; grp++) {
        uint32_t vb[4][2];
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; nt2++) {
          int r = grp * 32 + nt2 * 16 + b_row_l, c8 = st * 2 + b_ch_l;
          ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                  sV + r * BKV + (vswz128(r, c8) << 4));
        }
        #pragma unroll
        for (int q = 0; q < 4; q++) {
          const int on = grp * 4 + q;
          if (st == 0) mma_u8s8(dv[on], pf, vb[q][0], vb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
          else mma_u8s8(dv[on], pf, vb[q][0], vb[q][1], dv[on][0], dv[on][1], dv[on][2], dv[on][3]);
        }
      }
    }
    l0 = fmaf(l0, al0, ps0 * sp0);
    l1 = fmaf(l1, al1, ps1 * sp1);
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      float2 v2 = *reinterpret_cast<const float2*>(svp + on * 8 + 2 * t4);
      o[on][0] = fmaf(fmaf(__int_as_float(dv[on][0]), sp0, np0), v2.x, o[on][0]);
      o[on][1] = fmaf(fmaf(__int_as_float(dv[on][1]), sp0, np0), v2.y, o[on][1]);
      o[on][2] = fmaf(fmaf(__int_as_float(dv[on][2]), sp1, np1), v2.x, o[on][2]);
      o[on][3] = fmaf(fmaf(__int_as_float(dv[on][3]), sp1, np1), v2.y, o[on][3]);
    }
  }

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f, inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
  const int rq0 = q0 + wq + g, rq1 = rq0 + 8;
  constexpr float LN2 = 0.69314718055994530942f;

  if constexpr (MERGE_MODE == 1) {
    const float lse1_0 = (l0 > 0.f) ? (m0 * LN2 + logf(l0)) : -1e30f;
    const float lse1_1 = (l1 > 0.f) ? (m1 * LN2 + logf(l1)) : -1e30f;
    const float lse0_0 = (rq0 < Nq) ? LSE_prev[bh * Nq + rq0] : -1e30f;
    const float lse0_1 = (rq1 < Nq) ? LSE_prev[bh * Nq + rq1] : -1e30f;
    const float mx_0 = fmaxf(lse0_0, lse1_0), e0_0 = expf(lse0_0 - mx_0), e1_0 = expf(lse1_0 - mx_0);
    const float invs_0 = 1.f / (e0_0 + e1_0), w0_0 = e0_0 * invs_0, w1_0 = e1_0 * invs_0 * inv0;
    const float mx_1 = fmaxf(lse0_1, lse1_1), e0_1 = expf(lse0_1 - mx_1), e1_1 = expf(lse1_1 - mx_1);
    const float invs_1 = 1.f / (e0_1 + e1_1), w0_1 = e0_1 * invs_1, w1_1 = e1_1 * invs_1 * inv1;
    const __nv_bfloat16* Op = O_prev + bh * Nq * D;
    __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
    const size_t nhd_stride = (size_t)H * D;
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      if (rq0 < Nq) {
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq0 * D + c));
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) =
            __floats2bfloat162_rn(fmaf(w0_0, p0.x, w1_0 * o[on][0]), fmaf(w0_0, p0.y, w1_0 * o[on][1]));
      }
      if (rq1 < Nq) {
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq1 * D + c));
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) =
            __floats2bfloat162_rn(fmaf(w0_1, p1.x, w1_1 * o[on][2]), fmaf(w0_1, p1.y, w1_1 * o[on][3]));
      }
    }
  } else if constexpr (MERGE_MODE == 2) {
    __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
    const size_t nhd_stride = (size_t)H * D;
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      if (rq0 < Nq) *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) = __floats2bfloat162_rn(o[on][0] * inv0, o[on][1] * inv0);
      if (rq1 < Nq) *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) = __floats2bfloat162_rn(o[on][2] * inv1, o[on][3] * inv1);
    }
  } else {
    __nv_bfloat16* Og = O + bh * Nq * D;
    #pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      if (rq0 < Nq) *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq0 * D + c) = __floats2bfloat162_rn(o[on][0] * inv0, o[on][1] * inv0);
      if (rq1 < Nq) *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq1 * D + c) = __floats2bfloat162_rn(o[on][2] * inv1, o[on][3] * inv1);
    }
    if (LSE != nullptr && t4 == 0) {
      if (rq0 < Nq) LSE[bh * Nq + rq0] = (l0 > 0.f) ? (m0 * LN2 + logf(l0)) : -1e30f;
      if (rq1 < Nq) LSE[bh * Nq + rq1] = (l1 > 0.f) ? (m1 * LN2 + logf(l1)) : -1e30f;
    }
  }
}

// Symmetric Bk=128 FWHT-128 Q/K quantizers (matching HAS_ZP=false & V5-Full!)
__global__ void quant_q_fwht128_sym_s4_nhd(
    const __nv_bfloat16* __restrict__ Q, uint8_t* __restrict__ Q4, float* __restrict__ QM,
    int Nq, int H, int64_t stride_n, int64_t stride_h) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok_h = blockIdx.x * 8 + warp;
  if (tok_h >= Nq * H) return;
  const int t = tok_h / H, h = tok_h - t * H;
  const __nv_bfloat16* q_ptr = Q + (size_t)t * stride_n + (size_t)h * stride_h;
  float v0 = __bfloat162float(q_ptr[lane]), v1 = __bfloat162float(q_ptr[lane + 32]);
  float v2 = __bfloat162float(q_ptr[lane + 64]), v3 = __bfloat162float(q_ptr[lane + 96]);
  fwht128_warp(v0, v1, v2, v3, lane);
  float sc;
  quant_bk128_sym_s4(v0, v1, v2, v3, lane, Q4 + ((size_t)h * Nq + t) * D_U4_BYTES, sc);
  if (lane == 0) *reinterpret_cast<float4*>(QM + ((size_t)h * Nq + t) * META_F) = make_float4(sc, 0.f, 0.f, 0.f);
}

__global__ void quant_k_fwht128_sym_s4_nhd(
    const __nv_bfloat16* __restrict__ K, const float* __restrict__ km_global,
    uint8_t* __restrict__ K4, float* __restrict__ KM,
    int N_used, int Np, int H, int64_t stride_n, int64_t stride_h, float k_extra) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok_h = blockIdx.x * 8 + warp;
  if (tok_h >= Np * H) return;
  const int h = tok_h / Np, t = tok_h - h * Np;
  uint8_t* k4_dst = K4 + ((size_t)h * Np + t) * D_U4_BYTES;
  float4* mp = reinterpret_cast<float4*>(KM + ((size_t)h * Np + t) * META_F);
  if (t >= N_used) {
    if ((lane & 7) == 0) {
      int g = lane >> 3;
      uint32_t* p32 = reinterpret_cast<uint32_t*>(k4_dst);
      p32[g] = 0; p32[g + 4] = 0; p32[g + 8] = 0; p32[g + 12] = 0;
    }
    if (lane == 0) *mp = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  const __nv_bfloat16* k_ptr = K + (size_t)t * stride_n + (size_t)h * stride_h;
  float v0 = __bfloat162float(k_ptr[lane]), v1 = __bfloat162float(k_ptr[lane + 32]);
  float v2 = __bfloat162float(k_ptr[lane + 64]), v3 = __bfloat162float(k_ptr[lane + 96]);
  if (km_global != nullptr) {
    const float* mrow = km_global + (size_t)h * D;
    v0 -= mrow[lane]; v1 -= mrow[lane + 32]; v2 -= mrow[lane + 64]; v3 -= mrow[lane + 96];
  }
  fwht128_warp(v0, v1, v2, v3, lane);
  float sc;
  quant_bk128_sym_s4(v0, v1, v2, v3, lane, k4_dst, sc);
  if (lane == 0) *mp = make_float4(sc * k_extra, 0.f, 0.f, 0.f);
}

}  // namespace za5r

void ziptc_v5_quant_q_sym_s4_nhd(torch::Tensor q, torch::Tensor q4, torch::Tensor qm) {
  const int Nq = (int)q.size(0), H = (int)q.size(1);
  za5r::quant_q_fwht128_sym_s4_nhd<<<(Nq * H + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      q4.data_ptr<uint8_t>(), qm.data_ptr<float>(), Nq, H, q.stride(0), q.stride(1));
}

void ziptc_v5_quant_kv_full_s4_nhd(
    torch::Tensor k, torch::Tensor v, int64_t n_used,
    c10::optional<torch::Tensor> km_global, c10::optional<torch::Tensor> vm_global, double sm_scale,
    torch::Tensor k4, torch::Tensor km, torch::Tensor vt4, torch::Tensor sv) {
  const int H = (int)k.size(1), Np = (int)k4.size(2);
  const float* kmp = (km_global.has_value() && km_global.value().numel() > 0) ? km_global.value().data_ptr<float>() : nullptr;
  const float* vmp = (vm_global.has_value() && vm_global.value().numel() > 0) ? vm_global.value().data_ptr<float>() : nullptr;
  const float k_extra = (float)(sm_scale * 1.4426950408889634);
  auto st = at::cuda::getCurrentCUDAStream();
  za5r::quant_k_fwht128_sym_s4_nhd<<<(Np * H + 7) / 8, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      kmp, k4.data_ptr<uint8_t>(), km.data_ptr<float>(), (int)n_used, Np, H, k.stride(0), k.stride(1), k_extra);
  dim3 vg(Np / 128, H);
  za5r::quant_v_s4_nhd<128><<<vg, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), vmp,
      (int)n_used, Np, v.stride(0), v.stride(1), vt4.data_ptr<uint8_t>(), sv.data_ptr<float>());
}

template <int MERGE_MODE>
static void launch_v5_full(
    torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km,
    torch::Tensor vt4, torch::Tensor sv, const float* vm_ptr, torch::Tensor O,
    float* lse_ptr, const __nv_bfloat16* op_ptr, const float* lp_ptr,
    int B, int H, int Hkv, int Nq, int Nkv, int Nkv_p) {
  constexpr int BQ = 64, BKV = 128;
  constexpr int SM = za5r::SmemV5Full<BQ, BKV>::TOTAL;
  constexpr int TH = (BQ / 16) * 32;
  auto kern = za5r::attn_v5_full_s4_fwd<BQ, BKV, MERGE_MODE, 2>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    attr = true;
  }
  dim3 grid((Nq + BQ - 1) / BQ, H, B);
  kern<<<grid, TH, SM, at::cuda::getCurrentCUDAStream()>>>(
      q4.data_ptr<uint8_t>(), qm.data_ptr<float>(),
      k4.data_ptr<uint8_t>(), km.data_ptr<float>(),
      vt4.data_ptr<uint8_t>(), sv.data_ptr<float>(), vm_ptr,
      reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
      lse_ptr, op_ptr, lp_ptr, H, Hkv, Nq, Nkv, Nkv_p);
}

void ziptc_v5_full_ring_attn_fwd_into(
    torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km,
    torch::Tensor vt4, torch::Tensor sv, c10::optional<torch::Tensor> vm_global,
    torch::Tensor O, c10::optional<torch::Tensor> LSE,
    c10::optional<torch::Tensor> O_prev, c10::optional<torch::Tensor> LSE_prev,
    int64_t Nkv, int64_t merge_mode) {
  const int B = (int)q4.size(0), H = (int)q4.size(1), Nq = (int)q4.size(2);
  const int Hkv = (int)k4.size(1), Nkv_p = (int)k4.size(2);
  const float* vm_ptr = (vm_global.has_value() && vm_global.value().numel() > 0) ? vm_global.value().data_ptr<float>() : nullptr;
  float* lse_ptr = (LSE.has_value() && LSE.value().numel() > 0) ? LSE.value().data_ptr<float>() : nullptr;
  const __nv_bfloat16* op_ptr = (O_prev.has_value() && O_prev.value().numel() > 0)
                                    ? reinterpret_cast<const __nv_bfloat16*>(O_prev.value().data_ptr<at::BFloat16>()) : nullptr;
  const float* lp_ptr = (LSE_prev.has_value() && LSE_prev.value().numel() > 0) ? LSE_prev.value().data_ptr<float>() : nullptr;
  if (merge_mode == 1) launch_v5_full<1>(q4, qm, k4, km, vt4, sv, vm_ptr, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
  else if (merge_mode == 2) launch_v5_full<2>(q4, qm, k4, km, vt4, sv, vm_ptr, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
  else launch_v5_full<0>(q4, qm, k4, km, vt4, sv, vm_ptr, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
}

void ziptc_v5_fused_qnorm_rope_s4_nhd(
    torch::Tensor q, torch::Tensor qw, torch::Tensor cos_sin, torch::Tensor positions,
    double eps, torch::Tensor q4, torch::Tensor qm) {
  const int Nq = (int)q.size(0), H = (int)q.size(1), rope_dim = (int)cos_sin.size(-1);
  int grid = (Nq * H + 7) / 8;
  auto st = at::cuda::getCurrentCUDAStream();
  if (positions.dtype() == torch::kInt32) {
    za5r::fused_qnorm_rope_fwht128_s4_bk128_nhd<int32_t><<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
        positions.data_ptr<int32_t>(), q4.data_ptr<uint8_t>(), qm.data_ptr<float>(),
        Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps);
  } else {
    za5r::fused_qnorm_rope_fwht128_s4_bk128_nhd<int64_t><<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
        positions.data_ptr<int64_t>(), q4.data_ptr<uint8_t>(), qm.data_ptr<float>(),
        Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps);
  }
}

void ziptc_v5_quant_q_s4_nhd(torch::Tensor q, torch::Tensor q4, torch::Tensor qm) {
  const int Nq = (int)q.size(0), H = (int)q.size(1);
  za5r::quant_q_fwht128_s4_bk128_nhd<<<(Nq * H + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      q4.data_ptr<uint8_t>(), qm.data_ptr<float>(), Nq, H, q.stride(0), q.stride(1));
}

void ziptc_v5_quant_kv_s4_nhd(
    torch::Tensor k, torch::Tensor v, int64_t n_used,
    c10::optional<torch::Tensor> km_global, double sm_scale,
    torch::Tensor k4, torch::Tensor km, torch::Tensor vt, torch::Tensor sv) {
  const int H = (int)k.size(1), Np = (int)k4.size(2);
  const float* kmp = (km_global.has_value() && km_global.value().numel() > 0)
                         ? km_global.value().data_ptr<float>() : nullptr;
  const float k_extra = (float)(sm_scale * 1.4426950408889634);
  auto st = at::cuda::getCurrentCUDAStream();
  za5r::quant_k_fwht128_s4_bk128_nhd<<<(Np * H + 7) / 8, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      kmp, k4.data_ptr<uint8_t>(), km.data_ptr<float>(),
      (int)n_used, Np, H, k.stride(0), k.stride(1), k_extra);
  dim3 vg(Np / 128, H);
  za5r::quant_v_int8_nhd<128><<<vg, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      (int)n_used, Np, v.stride(0), v.stride(1), vt.data_ptr<int8_t>(), sv.data_ptr<float>());
}

template <int MERGE_MODE, bool HAS_ZP>
static void launch_v5(
    torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km,
    torch::Tensor vt, torch::Tensor sv, torch::Tensor O,
    float* lse_ptr, const __nv_bfloat16* op_ptr, const float* lp_ptr,
    int B, int H, int Hkv, int Nq, int Nkv, int Nkv_p) {
  constexpr int BQ = 64, BKV = 128;
  constexpr int SM = za5r::SmemV5<BQ, BKV>::TOTAL;
  constexpr int TH = (BQ / 16) * 32;
  auto kern = za5r::attn_v5_bk128_fwd<BQ, BKV, MERGE_MODE, HAS_ZP, 2>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    attr = true;
  }
  dim3 grid((Nq + BQ - 1) / BQ, H, B);
  kern<<<grid, TH, SM, at::cuda::getCurrentCUDAStream()>>>(
      q4.data_ptr<uint8_t>(), qm.data_ptr<float>(),
      k4.data_ptr<uint8_t>(), km.data_ptr<float>(),
      vt.data_ptr<int8_t>(), sv.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
      lse_ptr, op_ptr, lp_ptr, H, Hkv, Nq, Nkv, Nkv_p);
}

void ziptc_v5_ring_attn_fwd_into(
    torch::Tensor q4, torch::Tensor qm, torch::Tensor k4, torch::Tensor km,
    torch::Tensor vt, torch::Tensor sv, torch::Tensor O,
    c10::optional<torch::Tensor> LSE,
    c10::optional<torch::Tensor> O_prev,
    c10::optional<torch::Tensor> LSE_prev,
    int64_t Nkv, int64_t merge_mode, bool has_zp) {
  const int B = (int)q4.size(0), H = (int)q4.size(1), Nq = (int)q4.size(2);
  const int Hkv = (int)k4.size(1), Nkv_p = (int)k4.size(2);
  float* lse_ptr = (LSE.has_value() && LSE.value().numel() > 0) ? LSE.value().data_ptr<float>() : nullptr;
  const __nv_bfloat16* op_ptr = (O_prev.has_value() && O_prev.value().numel() > 0)
                                    ? reinterpret_cast<const __nv_bfloat16*>(O_prev.value().data_ptr<at::BFloat16>())
                                    : nullptr;
  const float* lp_ptr = (LSE_prev.has_value() && LSE_prev.value().numel() > 0)
                            ? LSE_prev.value().data_ptr<float>() : nullptr;
  if (has_zp) {
    if (merge_mode == 1) launch_v5<1, true>(q4, qm, k4, km, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else if (merge_mode == 2) launch_v5<2, true>(q4, qm, k4, km, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else launch_v5<0, true>(q4, qm, k4, km, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
  } else {
    if (merge_mode == 1) launch_v5<1, false>(q4, qm, k4, km, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else if (merge_mode == 2) launch_v5<2, false>(q4, qm, k4, km, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else launch_v5<0, false>(q4, qm, k4, km, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
  }
}
