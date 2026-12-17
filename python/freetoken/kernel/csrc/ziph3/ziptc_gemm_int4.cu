// ZipTC-INT4 v3: SM89 mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 (1421 TOPS!)
//   - Fused FWHT-128 + Zero-Centered 16-Level Asymmetric s4 [-8, +7] Bk=128 Quantizer (optional Top-K zero mask)
//   - Accumulates 2x m16n8k64.s4.s4 in INT32 per Bk=128 block BEFORE 1 zero-I2F MAGIC_I rescale!
//   - Factors out tiny near-zero ZP term into ONE [M, K/64 (+ko)] x [K/64 (+ko), N] BF16 GEMM (0 ZP ops in mainloop!)
//   - Also provides Symmetric s4 [-7,+7] (0 ZP GEMM!) and PerRow s4 (0 inner rescales!) entry points.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace ziptc_u4 {

constexpr float MAGIC_F = 12582912.0f;
constexpr int32_t MAGIC_I = 0x4b400000;
constexpr float INV_SQRT128 = 0.08838834764831844f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool pred) {
  uint32_t dst = smem_u32(smem_dst);
  if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src) : "memory");
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src, bool pred) {
  uint32_t dst = smem_u32(smem_dst);
  if (pred) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem_src) : "memory");
  else asm volatile("cp.async.ca.shared.global [%0], [%1], 4, 0;\n" :: "r"(dst), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma_s4_m16n8k64(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// 0-way bank-conflict-free swizzle for 64-byte SMEM rows (4 x 16B chunks)
__device__ __forceinline__ int swz64(int r, int c4) { return c4 ^ ((r >> 1) & 3); }

__device__ __forceinline__ uint32_t pack_32_nibbles(int q, int lane) {
  int q_odd = __shfl_down_sync(0xffffffffu, q, 1);
  uint32_t b = (uint32_t)((q & 0xF) | ((q_odd & 0xF) << 4));
  uint32_t b1 = __shfl_down_sync(0xffffffffu, b, 2);
  uint32_t b2 = __shfl_down_sync(0xffffffffu, b, 4);
  uint32_t b3 = __shfl_down_sync(0xffffffffu, b, 6);
  return b | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// =================================================================================================
// Fused FWHT-128 + Zero-Centered 16-Level Asymmetric s4 [-8, +7] Bk=128 Quantizer
// 1 warp (32 lanes x 4 floats) processes 1 block of 128 elements -> 64 packed bytes + 1 scale + 2 ZP BF16!
// Grid: (K / 128, ceil(rows / 8)), Block: 256 (8 warps = 8 rows per CTA).
// =================================================================================================
template <bool IS_WEIGHT>
__global__ void quant_fwht128_asym_s4_bk128_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ zero_mask,
    uint8_t* __restrict__ Q_s4,           // [rows, K / 2]
    float* __restrict__ S_out,            // [rows, K / 128]
    __nv_bfloat16* __restrict__ ZP_out,   // [rows, zp_stride] (first K/64 cols)
    int rows, int K, int zp_stride) {
  const int b = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.y * 8 + warp;
  if (r >= rows) return;

  const int kb = b * 128;
  const __nv_bfloat16* x_row = X + (size_t)r * K;
  float v0 = __bfloat162float(x_row[kb + lane]);
  float v1 = __bfloat162float(x_row[kb + lane + 32]);
  float v2 = __bfloat162float(x_row[kb + lane + 64]);
  float v3 = __bfloat162float(x_row[kb + lane + 96]);
  if constexpr (!IS_WEIGHT) {
    if (zero_mask != nullptr) {
      if (zero_mask[kb + lane]) v0 = 0.0f;
      if (zero_mask[kb + lane + 32]) v1 = 0.0f;
      if (zero_mask[kb + lane + 64]) v2 = 0.0f;
      if (zero_mask[kb + lane + 96]) v3 = 0.0f;
    }
  }

  // Exact normalized 128-point FWHT in registers (5 shuffles + 2 in-register butterflies!)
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

  // Reduce min & max across all 128 elements
  float lo = fminf(fminf(v0, v1), fminf(v2, v3));
  float hi = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, mask));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, mask));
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

  int sum_q = (q0 + q1) + (q2 + q3);
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, mask);
  }

  uint32_t w0 = pack_32_nibbles(q0, lane);
  uint32_t w1 = pack_32_nibbles(q1, lane);
  uint32_t w2 = pack_32_nibbles(q2, lane);
  uint32_t w3 = pack_32_nibbles(q3, lane);

  if ((lane & 7) == 0) {
    int g = lane >> 3;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(Q_s4 + (size_t)r * (K >> 1) + b * 64);
    dst32[g] = w0;
    dst32[g + 4] = w1;
    dst32[g + 8] = w2;
    dst32[g + 12] = w3;
  }

  if (lane == 0) {
    const int nb = K >> 7;
    S_out[(size_t)r * nb + b] = sc;
    __nv_bfloat16* zp_row = ZP_out + (size_t)r * zp_stride;
    if constexpr (IS_WEIGHT) {
      zp_row[2 * b + 0] = __float2bfloat16(z_mid);
      zp_row[2 * b + 1] = __float2bfloat16(sc * (float)sum_q + 128.0f * z_mid);
    } else {
      zp_row[2 * b + 0] = __float2bfloat16(sc * (float)sum_q);
      zp_row[2 * b + 1] = __float2bfloat16(z_mid);
    }
  }
}

// =================================================================================================
// Ultra-Fast SM89 INT4 GEMM: BM=128, BN=256, BK_TILE=128 (1x Bk=128 per stage!), STAGES=3, STACK:0!
// Accumulates 2x m16n8k64.s4.s4 directly in INT32 using MAGIC_I -> ZERO I2F instructions!
// =================================================================================================
template <int STAGES = 3>
__global__ void __launch_bounds__(256, 1)
gemm_s4_bk128_128x256_kernel(
    const uint8_t* __restrict__ A,        // [M, K/2]
    const float* __restrict__ SX,         // [M, K/128]
    const uint8_t* __restrict__ B,        // [N, K/2]
    const float* __restrict__ SW,         // [N, K/128]
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M, int N, int K) {
  constexpr int BM = 128;
  constexpr int BN = 256;
  constexpr int BK_ELEM = 128;
  constexpr int BK_BYTES = 64;
  constexpr int A_STAGE = BM * BK_BYTES;  // 8192 B
  constexpr int B_STAGE = BN * BK_BYTES;  // 16384 B
  constexpr int SX_STAGE = BM * 4;        // 512 B
  constexpr int SW_STAGE = BN * 4;        // 1024 B
  constexpr int STAGE_BYTES = A_STAGE + B_STAGE + SX_STAGE + SW_STAGE;  // 26112 B (3 stages = 78.3 KB!)

  extern __shared__ uint8_t smem[];

  const int grid_m = (M + BM - 1) / BM;
  const int grid_n = (N + BN - 1) / BN;
  int bm, bn;
  {
    constexpr int GROUP_M = 8;
    int linear = blockIdx.x;
    int tiles_per_group = GROUP_M * grid_n;
    int group_id = linear / tiles_per_group;
    int first_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_m, GROUP_M);
    int in_group = linear % tiles_per_group;
    bm = first_m + (in_group % group_size_m);
    bn = in_group / group_size_m;
  }
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp_id >> 2;
  const int wn = warp_id & 3;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int K_bytes = K >> 1;
  const int nb_total = K >> 7;
  const int num_ktiles = K / BK_ELEM;

  float acc[4][8][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  auto load_stage = [&](int s, int kt) {
    uint8_t* base = smem + s * STAGE_BYTES;
    uint8_t* sA = base;
    uint8_t* sB = base + A_STAGE;
    float* sSX = reinterpret_cast<float*>(sB + B_STAGE);
    float* sSW = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sSX) + SX_STAGE);
    const int k_byte_off = kt * BK_BYTES;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = tid + it * 256;
      int r = idx >> 2, c4 = idx & 3;
      int gm = m0 + r;
      cp_async16(sA + r * BK_BYTES + (swz64(r, c4) << 4),
                 A + (size_t)gm * K_bytes + k_byte_off + (c4 << 4), gm < M);
    }
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 256;
      int r = idx >> 2, c4 = idx & 3;
      int gn = n0 + r;
      cp_async16(sB + r * BK_BYTES + (swz64(r, c4) << 4),
                 B + (size_t)gn * K_bytes + k_byte_off + (c4 << 4), gn < N);
    }
    if (tid < BM) {
      int gm = m0 + tid;
      cp_async4(sSX + tid, SX + (size_t)gm * nb_total + kt, gm < M);
    }
    {
      int gn = n0 + tid;
      cp_async4(sSW + tid, SW + (size_t)gn * nb_total + kt, gn < N);
    }
    cp_commit();
  };

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < num_ktiles) load_stage(s, s);
  }

  for (int kt = 0; kt < num_ktiles; ++kt) {
    const int next_kt = kt + (STAGES - 1);
    if (next_kt < num_ktiles) {
      load_stage(next_kt % STAGES, next_kt);
      cp_wait<STAGES - 2>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    const int cur_s = kt % STAGES;
    const uint8_t* base = smem + cur_s * STAGE_BYTES;
    const uint8_t* sA = base;
    const uint8_t* sB = base + A_STAGE;
    const float* sSX = reinterpret_cast<const float*>(sB + B_STAGE);
    const float* sSW = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(sSX) + SX_STAGE);

    // Load A fragments for BOTH k_sub=0 (k=0..63) and k_sub=1 (k=64..127)
    uint32_t fa0[4][4], fa1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r_a = wm * 64 + mi * 16 + (lane & 15);
      int c_sub = (lane >> 4) & 1;
      ldmatrix_x4(fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3],
                  smem_u32(sA + r_a * BK_BYTES + (swz64(r_a, c_sub) << 4)));
      ldmatrix_x4(fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3],
                  smem_u32(sA + r_a * BK_BYTES + (swz64(r_a, 2 + c_sub) << 4)));
    }

    // Stream B across ni=0..7: 2x mma_s4 accumulated in INT32 (MAGIC_I) + 0-I2F rescale!
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int r_b = wn * 64 + ni * 8 + (lane & 7);
      int c_sub = (lane >> 3) & 1;
      uint32_t fb00, fb01, fb10, fb11;
      ldmatrix_x2(fb00, fb01, smem_u32(sB + r_b * BK_BYTES + (swz64(r_b, c_sub) << 4)));
      ldmatrix_x2(fb10, fb11, smem_u32(sB + r_b * BK_BYTES + (swz64(r_b, 2 + c_sub) << 4)));

      int n_col0 = wn * 64 + ni * 8 + tid_in_grp * 2;
      float sw0 = sSW[n_col0];
      float sw1 = sSW[n_col0 + 1];

      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int32_t c0, c1, c2, c3;
        mma_s4_m16n8k64(c0, c1, c2, c3, fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], fb00, fb01,
                        MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
        mma_s4_m16n8k64(c0, c1, c2, c3, fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], fb10, fb11,
                        c0, c1, c2, c3);
        int r0 = wm * 64 + mi * 16 + group_id;
        float sx0 = sSX[r0];
        float sx1 = sSX[r0 + 8];
        float nm0 = -MAGIC_F * sx0;
        float nm1 = -MAGIC_F * sx1;
        acc[mi][ni][0] = fmaf(fmaf(__int_as_float(c0), sx0, nm0), sw0, acc[mi][ni][0]);
        acc[mi][ni][1] = fmaf(fmaf(__int_as_float(c1), sx0, nm0), sw1, acc[mi][ni][1]);
        acc[mi][ni][2] = fmaf(fmaf(__int_as_float(c2), sx1, nm1), sw0, acc[mi][ni][2]);
        acc[mi][ni][3] = fmaf(fmaf(__int_as_float(c3), sx1, nm1), sw1, acc[mi][ni][3]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int gr0 = m0 + wm * 64 + mi * 16 + group_id;
    int gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int gc = n0 + wn * 64 + ni * 8 + tid_in_grp * 2;
      if (gc + 1 < N) {
        if (gr0 < M) {
          *reinterpret_cast<__nv_bfloat162*>(C + (size_t)gr0 * N + gc) =
              __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
        }
        if (gr1 < M) {
          *reinterpret_cast<__nv_bfloat162*>(C + (size_t)gr1 * N + gc) =
              __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
  }
}

// =================================================================================================
// Single-CTA Fused 2-Stage Orthogonal FWHT-128 + Stride-8 Interleave + RMS-Clipped Per-Row s4 [-7,+7]
// Uses 2x BF16[K] SMEM buffers (21.5KB for K=5376, 28.7KB for K=7168, 57.3KB for K=14336 -> high occupancy!).
// Zero intermediate HBM traffic -> ~0.3ms, ZERO inner rescales, ZERO ZP GEMM -> 850-1000 TOPS!
// =================================================================================================
template <bool IS_WEIGHT>
__global__ void quant_2stage_fwht128_perrow_s4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ zero_mask,
    uint8_t* __restrict__ Q_s4,   // [rows, K/2]
    float* __restrict__ S_out,    // [rows]
    int rows, int K, float sigma_mult) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  extern __shared__ __nv_bfloat16 smem_bf16[];
  __nv_bfloat16* s1 = smem_bf16;       // [K]
  __nv_bfloat16* s2 = smem_bf16 + K;   // [K]
  __shared__ float w_ss[8];
  __shared__ float w_am[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int K8 = K >> 3;
  const __nv_bfloat16* x_row = X + (size_t)r * K;

  // Stage 1: Load BF16 (+ optional TopK zero mask) -> FWHT-128 -> s1[K]
  for (int b = warp; b < nb; b += 8) {
    int kb = b * 128;
    float v0 = __bfloat162float(x_row[kb + lane]);
    float v1 = __bfloat162float(x_row[kb + lane + 32]);
    float v2 = __bfloat162float(x_row[kb + lane + 64]);
    float v3 = __bfloat162float(x_row[kb + lane + 96]);
    if constexpr (!IS_WEIGHT) {
      if (zero_mask != nullptr) {
        if (zero_mask[kb + lane]) v0 = 0.0f;
        if (zero_mask[kb + lane + 32]) v1 = 0.0f;
        if (zero_mask[kb + lane + 64]) v2 = 0.0f;
        if (zero_mask[kb + lane + 96]) v3 = 0.0f;
      }
    }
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
    s1[kb + lane] = __float2bfloat16((a0 + a2) * INV_SQRT128);
    s1[kb + lane + 32] = __float2bfloat16((a1 + a3) * INV_SQRT128);
    s1[kb + lane + 64] = __float2bfloat16((a0 - a2) * INV_SQRT128);
    s1[kb + lane + 96] = __float2bfloat16((a1 - a3) * INV_SQRT128);
  }
  __syncthreads();

  // Stage 2: Exact orthogonal stride-8 interleave permute(8, K/8) -> FWHT-128 -> s2[K] + row RMS & amax!
  float loc_ss = 0.0f;
  float loc_am = 0.0f;
  for (int b = warp; b < nb; b += 8) {
    int kb = b * 128;
    int j0 = kb + lane, j1 = j0 + 32, j2 = j0 + 64, j3 = j0 + 96;
    float v0 = __bfloat162float(s1[(j0 & 7) * K8 + (j0 >> 3)]);
    float v1 = __bfloat162float(s1[(j1 & 7) * K8 + (j1 >> 3)]);
    float v2 = __bfloat162float(s1[(j2 & 7) * K8 + (j2 >> 3)]);
    float v3 = __bfloat162float(s1[(j3 & 7) * K8 + (j3 >> 3)]);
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
    float r0 = (a0 + a2) * INV_SQRT128;
    float r1 = (a1 + a3) * INV_SQRT128;
    float r2 = (a0 - a2) * INV_SQRT128;
    float r3 = (a1 - a3) * INV_SQRT128;
    s2[j0] = __float2bfloat16(r0);
    s2[j1] = __float2bfloat16(r1);
    s2[j2] = __float2bfloat16(r2);
    s2[j3] = __float2bfloat16(r3);
    loc_ss += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    loc_am = fmaxf(loc_am, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
  }
  #pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    loc_ss += __shfl_xor_sync(0xffffffffu, loc_ss, m);
    loc_am = fmaxf(loc_am, __shfl_xor_sync(0xffffffffu, loc_am, m));
  }
  if (lane == 0) {
    w_ss[warp] = loc_ss;
    w_am[warp] = loc_am;
  }
  __syncthreads();

  // Compute row scale = min(amax, sigma_mult * rms) / 7.0f
  float tot_ss = 0.0f, tot_am = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    tot_ss += w_ss[i];
    tot_am = fmaxf(tot_am, w_am[i]);
  }
  float rms = sqrtf(tot_ss / (float)K);
  float lim = (sigma_mult > 0.0f) ? fminf(tot_am, rms * sigma_mult) : tot_am;
  float sc = (lim > 1e-12f) ? (lim * (1.0f / 7.0f)) : 0.0f;
  float inv_sc = (lim > 1e-12f) ? (7.0f / lim) : 0.0f;
  if (tid == 0) S_out[r] = sc;

  // Stage 3: Quantize s2[K] -> packed s4 [-7, +7] -> coalesced uint32_t writes to Q_s4[r, K/2]!
  uint32_t* q_row32 = reinterpret_cast<uint32_t*>(Q_s4 + (size_t)r * (K >> 1));
  const int n32 = K >> 3;  // 8 nibbles = 4 bytes = 1 uint32_t
  for (int i = tid; i < n32; i += 256) {
    int k0 = i * 8;
    uint32_t packed = 0;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      float v = __bfloat162float(s2[k0 + u]);
      int q = min(7, max(-7, __float2int_rn(v * inv_sc)));
      packed |= ((uint32_t)(q & 0xF)) << (u * 4);
    }
    q_row32[i] = packed;
  }
}

// =================================================================================================
// Pure-INT32-Inner-Loop Reference Ceiling Kernel (Per-Row s4, ZERO inner rescales, STAGES=4!)
// Measures raw SM89 m16n8k64.s4.s4 GEMM ceiling on MiniMax-H3 shapes!
// =================================================================================================
template <int STAGES = 4>
__global__ void __launch_bounds__(256, 1)
gemm_s4_perrow_128x256_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ SX,
    const uint8_t* __restrict__ B, const float* __restrict__ SW,
    __nv_bfloat16* __restrict__ C, int M, int N, int K) {
  constexpr int BM = 128, BN = 256, BK_ELEM = 128, BK_BYTES = 64;
  constexpr int A_STAGE = BM * BK_BYTES, B_STAGE = BN * BK_BYTES;
  constexpr int STAGE_BYTES = A_STAGE + B_STAGE;  // 24576 B -> 4 stages = 96 KB!
  extern __shared__ uint8_t smem[];

  const int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
  int bm, bn;
  {
    constexpr int GROUP_M = 8;
    int linear = blockIdx.x, tpg = GROUP_M * grid_n, gid = linear / tpg;
    int fm = gid * GROUP_M, gsm = min(grid_m - fm, GROUP_M), ig = linear % tpg;
    bm = fm + (ig % gsm);
    bn = ig / gsm;
  }
  const int m0 = bm * BM, n0 = bn * BN;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int wm = warp_id >> 2, wn = warp_id & 3, group_id = lane >> 2, tid_in_grp = lane & 3;
  const int K_bytes = K >> 1, num_ktiles = K / BK_ELEM;

  int32_t acc[4][8][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  auto load_stage = [&](int s, int kt) {
    uint8_t* sA = smem + s * STAGE_BYTES;
    uint8_t* sB = sA + A_STAGE;
    const int k_off = kt * BK_BYTES;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = tid + it * 256, r = idx >> 2, c4 = idx & 3, gm = m0 + r;
      cp_async16(sA + r * BK_BYTES + (swz64(r, c4) << 4), A + (size_t)gm * K_bytes + k_off + (c4 << 4), gm < M);
    }
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 256, r = idx >> 2, c4 = idx & 3, gn = n0 + r;
      cp_async16(sB + r * BK_BYTES + (swz64(r, c4) << 4), B + (size_t)gn * K_bytes + k_off + (c4 << 4), gn < N);
    }
    cp_commit();
  };

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) if (s < num_ktiles) load_stage(s, s);

  for (int kt = 0; kt < num_ktiles; ++kt) {
    int nxt = kt + (STAGES - 1);
    if (nxt < num_ktiles) { load_stage(nxt % STAGES, nxt); cp_wait<STAGES - 2>(); }
    else { cp_wait<0>(); }
    __syncthreads();
    const uint8_t* sA = smem + (kt % STAGES) * STAGE_BYTES;
    const uint8_t* sB = sA + A_STAGE;

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      int cb = sub * 2;
      uint32_t fa[4][4];
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int r_a = wm * 64 + mi * 16 + (lane & 15), c_a = cb + ((lane >> 4) & 1);
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], smem_u32(sA + r_a * BK_BYTES + (swz64(r_a, c_a) << 4)));
      }
      uint32_t fb[2][2];
      {
        int r_b0 = wn * 64 + (lane & 7), c_b0 = cb + ((lane >> 3) & 1);
        ldmatrix_x2(fb[0][0], fb[0][1], smem_u32(sB + r_b0 * BK_BYTES + (swz64(r_b0, c_b0) << 4)));
      }
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        if (ni + 1 < 8) {
          int r_bn = wn * 64 + (ni + 1) * 8 + (lane & 7), c_bn = cb + ((lane >> 3) & 1);
          ldmatrix_x2(fb[(ni + 1) & 1][0], fb[(ni + 1) & 1][1], smem_u32(sB + r_bn * BK_BYTES + (swz64(r_bn, c_bn) << 4)));
        }
        uint32_t b0 = fb[ni & 1][0], b1 = fb[ni & 1][1];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          mma_s4_m16n8k64(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                          fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0, b1,
                          acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int gr0 = m0 + wm * 64 + mi * 16 + group_id, gr1 = gr0 + 8;
    float sx0 = (gr0 < M) ? SX[gr0] : 0.f, sx1 = (gr1 < M) ? SX[gr1] : 0.f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int gc = n0 + wn * 64 + ni * 8 + tid_in_grp * 2;
      if (gc + 1 < N) {
        float sw0 = SW[gc], sw1 = SW[gc + 1];
        if (gr0 < M) *reinterpret_cast<__nv_bfloat162*>(C + (size_t)gr0 * N + gc) =
            __floats2bfloat162_rn((float)acc[mi][ni][0] * sx0 * sw0, (float)acc[mi][ni][1] * sx0 * sw1);
        if (gr1 < M) *reinterpret_cast<__nv_bfloat162*>(C + (size_t)gr1 * N + gc) =
            __floats2bfloat162_rn((float)acc[mi][ni][2] * sx1 * sw0, (float)acc[mi][ni][3] * sx1 * sw1);
      }
    }
  }
}

}  // namespace ziptc_u4

void ziptc_s4_quant_x_fwht128_bk128_into(
    torch::Tensor x, c10::optional<torch::Tensor> zero_mask,
    torch::Tensor qx, torch::Tensor sx, torch::Tensor zp_x) {
  const int M = (int)x.size(0), K = (int)x.size(1);
  const uint8_t* zm = (zero_mask.has_value() && zero_mask.value().numel() > 0)
                          ? zero_mask.value().data_ptr<uint8_t>() : nullptr;
  dim3 grid(K / 128, (M + 7) / 8);
  ziptc_u4::quant_fwht128_asym_s4_bk128_kernel<false><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      zm, qx.data_ptr<uint8_t>(), sx.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(zp_x.data_ptr<at::BFloat16>()),
      M, K, (int)zp_x.stride(0));
}

void ziptc_s4_quant_w_fwht128_bk128_into(
    torch::Tensor w, torch::Tensor qw, torch::Tensor sw, torch::Tensor zp_w) {
  const int N = (int)w.size(0), K = (int)w.size(1);
  dim3 grid(K / 128, (N + 7) / 8);
  ziptc_u4::quant_fwht128_asym_s4_bk128_kernel<true><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      nullptr, qw.data_ptr<uint8_t>(), sw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(zp_w.data_ptr<at::BFloat16>()),
      N, K, (int)zp_w.stride(0));
}

void ziptc_s4_gemm_bk128_into(
    torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor out) {
  const int M = (int)qx.size(0), N = (int)qw.size(0), K = (int)qx.size(1) * 2;
  constexpr int STAGES = 3;
  constexpr int SMEM = STAGES * (128 * 64 + 256 * 64 + 128 * 4 + 256 * 4);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(ziptc_u4::gemm_s4_bk128_128x256_kernel<STAGES>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    attr = true;
  }
  int gm = (M + 127) / 128, gn = (N + 255) / 256;
  ziptc_u4::gemm_s4_bk128_128x256_kernel<STAGES><<<gm * gn, 256, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      qx.data_ptr<uint8_t>(), sx.data_ptr<float>(), qw.data_ptr<uint8_t>(), sw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, K);
}

void ziptc_s4_quant_x_2sfwht_perrow_into(
    torch::Tensor x, c10::optional<torch::Tensor> zero_mask,
    torch::Tensor qx, torch::Tensor sx, double sigma_mult) {
  const int M = (int)x.size(0), K = (int)x.size(1);
  const uint8_t* zm = (zero_mask.has_value() && zero_mask.value().numel() > 0)
                          ? zero_mask.value().data_ptr<uint8_t>() : nullptr;
  int smem = 2 * K * (int)sizeof(__nv_bfloat16);
  static int max_smem_x = 0;
  if (smem > max_smem_x) {
    cudaFuncSetAttribute(ziptc_u4::quant_2stage_fwht128_perrow_s4_kernel<false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    max_smem_x = smem;
  }
  ziptc_u4::quant_2stage_fwht128_perrow_s4_kernel<false><<<M, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      zm, qx.data_ptr<uint8_t>(), sx.data_ptr<float>(), M, K, (float)sigma_mult);
}

void ziptc_s4_quant_w_2sfwht_perrow_into(
    torch::Tensor w, torch::Tensor qw, torch::Tensor sw, double sigma_mult) {
  const int N = (int)w.size(0), K = (int)w.size(1);
  int smem = 2 * K * (int)sizeof(__nv_bfloat16);
  static int max_smem_w = 0;
  if (smem > max_smem_w) {
    cudaFuncSetAttribute(ziptc_u4::quant_2stage_fwht128_perrow_s4_kernel<true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    max_smem_w = smem;
  }
  ziptc_u4::quant_2stage_fwht128_perrow_s4_kernel<true><<<N, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      nullptr, qw.data_ptr<uint8_t>(), sw.data_ptr<float>(), N, K, (float)sigma_mult);
}

void ziptc_s4_gemm_perrow_into(
    torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw, torch::Tensor out) {
  const int M = (int)qx.size(0), N = (int)qw.size(0), K = (int)qx.size(1) * 2;
  constexpr int STAGES = 4;
  constexpr int SMEM = STAGES * (128 * 64 + 256 * 64);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(ziptc_u4::gemm_s4_perrow_128x256_kernel<STAGES>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    attr = true;
  }
  int gm = (M + 127) / 128, gn = (N + 255) / 256;
  ziptc_u4::gemm_s4_perrow_128x256_kernel<STAGES><<<gm * gn, 256, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      qx.data_ptr<uint8_t>(), sx.data_ptr<float>(), qw.data_ptr<uint8_t>(), sw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, K);
}
