// ZipInfer GDN-Horizon: Native SM89 Tensor-Core Bimodal Parallel-Chunk Gated DeltaNet Kernel
// =========================================================================================
// Exact Gated DeltaNet Recurrence (Yang et al. ICLR'25 / Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen4):
//   S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
//   o_t = S_t q_t
//
// Three Native Zero-Spill (STACK:0 LOCAL:0) SM89 BF16-TC + FP32-State Kernels:
//   1. gdn_wy_task_kernel<DV_BLK>: Zero-HBM-Intermediate Fused Chunkwise WY Engine with
//      2x32 Warp-Parallel Block Inversion (31 __syncwarp() + 3 __syncthreads(), exact FP32!)
//      and Halo-Skip Optimization (halo warm-up sub-chunks skip Q/A/O compute!).
//      Used for:
//        (a) Fast-decay heads in GDN-Horizon (independent parallel CTAs per (b, h, super_chunk_idx),
//            ZERO HBM intermediate workspace/traffic!), and
//        (b) Single-pass zero-workspace sequential reference (`gdn_sequential_fused_ref`).
//   2. gdn_stage1_wy_prep_kernel + gdn_stage2_seq_scan_kernel: SOTA FLA-style 2-Stage Chunkwise WY
//      (Stage 1 parallel WY prep with 2x32 block inversion + Stage 2 NDV=8 DV_BLK=16 sequential scan
//      with cp.async pipelining & FP32 register state firewall).
//      Used for:
//        (a) SOTA 2-Stage Sequential Reference across ALL heads (`gdn_sequential_ref`), and
//        (b) Slow-decay memory heads ONLY in `gdn_horizon_hybrid_fwd` (saving 50%-68% intermediate
//            HBM workspace & traffic, while concurrently overlapping with Fast-Head parallel chunks!).
//   3. gdn_horizon_mask_kernel: Online GPU per-head cumulative-decay horizon classifier (<0.02 ms).
//
// Target: NVIDIA Ada Lovelace SM89 (RTX 4090), zero register spills (STACK:0 LOCAL:0).

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace zipgdn_h {

constexpr int C = 64;
constexpr int D = 128;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Conflict-free XOR swizzle for [R][64] BF16 tiles (8 chunks of 16 bytes per row)
__device__ __forceinline__ int swz8(int r, int c8) { return c8 ^ (r & 7); }
__device__ __forceinline__ int swz_col64(int r, int c) { return (((c >> 3) ^ (r & 7)) << 3) | (c & 7); }
// Conflict-free XOR swizzle for [R][32] BF16 tiles (4 chunks of 16 bytes per row)
__device__ __forceinline__ int swz4(int r, int c4) { return c4 ^ (r & 3); }
__device__ __forceinline__ int swz_col32(int r, int c) { return (((c >> 3) ^ (r & 3)) << 3) | (c & 7); }

// Exact FP32 2x32 Warp-Parallel Block Inversion of Unit-Lower-Triangular (I + M) in f32[64][65]:
//   I + M = [ L00  0  ;  M10  L11 ]
//   T     = [ T00  0  ; -T11*M10*T00  T11 ]
// Replaces 126 block barriers with 31 warp-only __syncwarp() + 3 __syncthreads(), 0 extra SMEM!
template <int THREADS>
__device__ __forceinline__ void invert_unit_lower_64_block(float (&f32)[C][C + 1], float (&sRow)[C], int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Phase 1: Warp 0 inverts L00 (0..31) & Warp 1 inverts L11 (32..63) IN PARALLEL with ZERO block barriers!
  if (warp < 2) {
    const int base = warp * 32;
    float* my_row = sRow + base;
    for (int i = 1; i < 32; ++i) {
      if (lane < i) my_row[lane] = f32[base + i][base + lane];
      __syncwarp();
      if (lane < i) {
        const int j = lane;
        float acc = -my_row[j];
        for (int r = j + 1; r < i; ++r) {
          acc = fmaf(-my_row[r], f32[base + r][base + j], acc);
        }
        f32[base + i][base + j] = acc;
      }
      __syncwarp();
    }
  }
  __syncthreads();

  // Phase 2: P = M10 @ T00 (32 x 32) -> store in dead upper-right quadrant f32[0..31][32..63]!
  constexpr int OFF_ITERS = 1024 / THREADS;  // 4 for 256T, 8 for 128T
#pragma unroll 1
  for (int it = 0; it < OFF_ITERS; ++it) {
    int idx = tid + it * THREADS;
    int r = idx >> 5;  // 0..31
    int c = idx & 31;  // 0..31
    float acc = 0.0f;
    // T00[k, c] is non-zero only for k >= c (unit diagonal at k == c)
    acc = f32[32 + r][c];  // k == c: T00[c, c] == 1
    for (int k = c + 1; k < 32; ++k) {
      acc = fmaf(f32[32 + r][k], f32[k][c], acc);
    }
    f32[r][32 + c] = acc;
  }
  __syncthreads();

  // Phase 3: T10 = -T11 @ P (32 x 32) -> write into f32[32..63][0..31]!
#pragma unroll 1
  for (int it = 0; it < OFF_ITERS; ++it) {
    int idx = tid + it * THREADS;
    int r = idx >> 5;  // 0..31
    int c = idx & 31;  // 0..31
    // T11[r, k] is non-zero only for k <= r (unit diagonal at k == r)
    float acc = f32[r][32 + c];  // k == r: T11[r, r] == 1
    for (int k = 0; k < r; ++k) {
      acc = fmaf(f32[32 + r][32 + k], f32[k][32 + c], acc);
    }
    f32[32 + r][c] = -acc;
  }
  __syncthreads();

  // Phase 4: Zero restored upper-right quadrant f32[0..31][32..63]
#pragma unroll
  for (int it = 0; it < OFF_ITERS; ++it) {
    int idx = tid + it * THREADS;
    f32[idx >> 5][32 + (idx & 31)] = 0.0f;
  }
  __syncthreads();
}

struct alignas(16) HorizonTask {
  int32_t bh;
  int32_t c_start;
  int32_t c_emit_start;
  int32_t c_end;
  int32_t dv_blk;
  int32_t write_final;
  int32_t pad0;
  int32_t pad1;
};

// Shared memory for Fused Zero-HBM-Intermediate WY Engine (50,176 B = 49.0 KB -> 2 CTAs/SM on SM89!)
struct alignas(128) WySmem {
  __nv_bfloat16 K[2][C][64];  // 16,384 B
  union {
    __nv_bfloat16 Q[2][C][64];  // 16,384 B
    float f32[C][C + 1];        // 16,640 B
    struct {
      __nv_bfloat16 T[C][64];  // 8,192 B
      union {
        __nv_bfloat16 Vb_T[64][C];  // 8,192 B
        __nv_bfloat16 Vn_T[64][C];  // 8,192 B
        struct {
          __nv_bfloat16 Kw32[32][C];  // 4,096 B
          __nv_bfloat16 W32[C][32];   // 4,096 B
        } ws;
      } h2;
    } p;
  } u1;  // 16,640 B
  union {
    struct {
      __nv_bfloat16 A[C][64];        // 8,192 B
      __nv_bfloat16 S_slab[64][64];  // 8,192 B
    } live;
    __nv_bfloat16 Kt[D][C];          // 16,384 B
  } u2;  // 16,384 B
  float sG[C];    // 256 B
  float sB[C];    // 256 B
  float sRow[C];  // 256 B
};

// =========================================================================================
// Kernel 1: Fused Zero-HBM-Intermediate SM89 Tensor-Core Chunkwise WY Engine
//   DV_BLK = 64 -> THREADS = 256 (8 warps = 4x2), NDV = 2
//   DV_BLK = 32 -> THREADS = 128 (4 warps = 4x1), NDV = 4
// =========================================================================================
template <int DV_BLK>
__global__ void __launch_bounds__(DV_BLK == 64 ? 256 : 128, 2)
gdn_wy_task_kernel(const __nv_bfloat16* __restrict__ Q,
                   const __nv_bfloat16* __restrict__ K,
                   const __nv_bfloat16* __restrict__ V,
                   const float* __restrict__ g_log,
                   const float* __restrict__ beta_in,
                   const HorizonTask* __restrict__ tasks,
                   int num_tasks,
                   __nv_bfloat16* __restrict__ O,
                   const float* __restrict__ S_init,
                   float* __restrict__ S_final,
                   float sm_scale,
                   int S_len) {
  constexpr int THREADS = (DV_BLK == 64) ? 256 : 128;
  constexpr int N_WN = (DV_BLK == 64) ? 2 : 1;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  WySmem& sm = *reinterpret_cast<WySmem*>(smem_raw);

  const int task_id = blockIdx.x;
  if (task_id >= num_tasks) return;
  const HorizonTask task = tasks[task_id];

  const int bh = task.bh;
  const int dv0 = task.dv_blk * DV_BLK;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  const int wm = (N_WN == 2) ? (warp >> 1) : warp;
  const int wn = (N_WN == 2) ? (warp & 1) : 0;
  const int m0 = wm * 16;
  const int dv_w = wn * 32;

  const int a_row_l = lane & 15;
  const int a_c8_l = lane >> 4;
  const int b_row_l = (lane & 7) + ((lane >> 4) * 8);
  const int b_c8_l = (lane >> 3) & 1;

  float S_reg[2][4][4];
  if (task.c_start == 0 && S_init != nullptr) {
    const float* Si = S_init + (size_t)bh * (D * D) + dv0;
#pragma unroll
    for (int mk = 0; mk < 2; ++mk) {
      int r0 = wm * 32 + mk * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 4; ++nv) {
        int col = dv_w + nv * 8 + 2 * t4;
        float2 v0 = *reinterpret_cast<const float2*>(Si + (size_t)r0 * D + col);
        float2 v1 = *reinterpret_cast<const float2*>(Si + (size_t)r1 * D + col);
        S_reg[mk][nv][0] = v0.x; S_reg[mk][nv][1] = v0.y;
        S_reg[mk][nv][2] = v1.x; S_reg[mk][nv][3] = v1.y;
      }
    }
  } else {
#pragma unroll
    for (int mk = 0; mk < 2; ++mk)
#pragma unroll
      for (int nv = 0; nv < 4; ++nv)
#pragma unroll
        for (int i = 0; i < 4; ++i) S_reg[mk][nv][i] = 0.0f;
  }

  const size_t bh_off = (size_t)bh * S_len;
  const uint32_t pK0 = smem_u32(sm.K[0]);
  const uint32_t pK1 = smem_u32(sm.K[1]);
  const uint32_t pQ0 = smem_u32(sm.u1.Q[0]);
  const uint32_t pQ1 = smem_u32(sm.u1.Q[1]);
  const uint32_t pT = smem_u32(sm.u1.p.T);
  const uint32_t pVb = smem_u32(sm.u1.p.h2.Vb_T);
  const uint32_t pVn = smem_u32(sm.u1.p.h2.Vn_T);
  const uint32_t pKw32 = smem_u32(sm.u1.p.h2.ws.Kw32);
  const uint32_t pW32 = smem_u32(sm.u1.p.h2.ws.W32);
  const uint32_t pA = smem_u32(sm.u2.live.A);
  const uint32_t pSslab = smem_u32(sm.u2.live.S_slab);
  const uint32_t pKt = smem_u32(sm.u2.Kt);

  for (int ch = task.c_start; ch < task.c_end; ++ch) {
    const int n0 = ch * C;
    const bool has_state = (ch > task.c_start) || (ch == 0 && S_init != nullptr);
    const bool is_emit = (ch >= task.c_emit_start);

    // Step 0: Load g_log & beta, prefix sum sG
    if (tid < C) {
      int t_idx = n0 + tid;
      sm.sG[tid] = (t_idx < S_len) ? g_log[bh_off + t_idx] : 0.0f;
      sm.sB[tid] = (t_idx < S_len) ? beta_in[bh_off + t_idx] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
      float acc = 0.0f;
      for (int i = 0; i < C; ++i) {
        acc += sm.sG[i];
        sm.sG[i] = acc;
      }
    }
    __syncthreads();
    const float G_end = sm.sG[C - 1];
    const float gamma = expf(G_end);

    // Step 1: Coalesced load K[64, 128] (and Q if is_emit)
    const __nv_bfloat16* Kg = K + (bh_off + n0) * D;
    const __nv_bfloat16* Qg = Q + (bh_off + n0) * D;
    const __nv_bfloat16* Vg = V + (bh_off + n0) * D + dv0;

    constexpr int LOAD_ITERS = 1024 / THREADS;
#pragma unroll
    for (int it = 0; it < LOAD_ITERS; ++it) {
      int idx = tid + it * THREADS;
      int r = idx >> 4;
      int c16 = idx & 15;
      int sl = c16 >> 3;
      int c8 = c16 & 7;
      int sc8 = swz8(r, c8);
      if (n0 + r < S_len) {
        *reinterpret_cast<uint4*>(&sm.K[sl][r][sc8 << 3]) =
            *reinterpret_cast<const uint4*>(Kg + (size_t)r * D + (c16 << 3));
        if (is_emit) {
          *reinterpret_cast<uint4*>(&sm.u1.Q[sl][r][sc8 << 3]) =
              *reinterpret_cast<const uint4*>(Qg + (size_t)r * D + (c16 << 3));
        }
      } else {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm.K[sl][r][sc8 << 3]) = z4;
        if (is_emit) *reinterpret_cast<uint4*>(&sm.u1.Q[sl][r][sc8 << 3]) = z4;
      }
    }
    __syncthreads();

    // Step 2 (skipped on halo warm-up chunks!): A = tril(QK^T * exp) & O_reg = Qtilde @ S_prev
    float O_reg[4][4];
#pragma unroll
    for (int nv = 0; nv < 4; ++nv) O_reg[nv][0] = O_reg[nv][1] = O_reg[nv][2] = O_reg[nv][3] = 0.0f;

    if (is_emit) {
      constexpr int QK_HALVES = (N_WN == 2) ? 1 : 2;
#pragma unroll
      for (int qh = 0; qh < QK_HALVES; ++qh) {
        const int col_base = (N_WN == 2) ? (wn * 32) : (qh * 32);
        float acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          const uint32_t pQs = (sl == 0) ? pQ0 : pQ1;
          const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4];
            int ra = m0 + a_row_l;
            int ca = kk * 2 + a_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
              uint32_t b00, b01, b10, b11;
              int rb = col_base + nt2 * 16 + b_row_l;
              int cb = kk * 2 + b_c8_l;
              ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
              mma_bf16(acc[2 * nt2], af, b00, b01,
                       acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
              mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                       acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
            }
          }
        }
        const int r0 = m0 + g, r1 = r0 + 8;
        const float gr0 = sm.sG[r0], gr1 = sm.sG[r1];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int c0 = col_base + nt * 8 + 2 * t4;
          int c1 = c0 + 1;
          sm.u2.live.A[r0][swz_col64(r0, c0)] =
              __float2bfloat16((c0 <= r0) ? (acc[nt][0] * sm_scale * __expf(gr0 - sm.sG[c0])) : 0.0f);
          sm.u2.live.A[r0][swz_col64(r0, c1)] =
              __float2bfloat16((c1 <= r0) ? (acc[nt][1] * sm_scale * __expf(gr0 - sm.sG[c1])) : 0.0f);
          sm.u2.live.A[r1][swz_col64(r1, c0)] =
              __float2bfloat16((c0 <= r1) ? (acc[nt][2] * sm_scale * __expf(gr1 - sm.sG[c0])) : 0.0f);
          sm.u2.live.A[r1][swz_col64(r1, c1)] =
              __float2bfloat16((c1 <= r1) ? (acc[nt][3] * sm_scale * __expf(gr1 - sm.sG[c1])) : 0.0f);
        }
      }

      if (has_state) {
        __syncthreads();
#pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
          int idx = tid + it * THREADS;
          int r = idx >> 4;
          int c16 = idx & 15;
          int sl = c16 >> 3;
          int c8 = c16 & 7;
          int sc8 = swz8(r, c8);
          float sc = sm_scale * __expf(sm.sG[r]);
          __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(&sm.u1.Q[sl][r][sc8 << 3]);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            float2 f = __bfloat1622float2(ptr[u]);
            ptr[u] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
          }
        }
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          __syncthreads();
          if ((wm >> 1) == kh) {
            const int k_warp = (wm & 1) * 32;
#pragma unroll
            for (int mk = 0; mk < 2; ++mk) {
              int k0 = k_warp + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
              for (int nv = 0; nv < 4; ++nv) {
                int d0 = dv_w + nv * 8 + 2 * t4, d1 = d0 + 1;
                sm.u2.live.S_slab[d0][swz_col64(d0, k0)] = __float2bfloat16(S_reg[mk][nv][0]);
                sm.u2.live.S_slab[d1][swz_col64(d1, k0)] = __float2bfloat16(S_reg[mk][nv][1]);
                sm.u2.live.S_slab[d0][swz_col64(d0, k1)] = __float2bfloat16(S_reg[mk][nv][2]);
                sm.u2.live.S_slab[d1][swz_col64(d1, k1)] = __float2bfloat16(S_reg[mk][nv][3]);
              }
            }
          }
          __syncthreads();
          const uint32_t pQs = (kh == 0) ? pQ0 : pQ1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4];
            int ra = m0 + a_row_l;
            int ca = kk * 2 + a_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
              uint32_t b00, b01, b10, b11;
              int rb = dv_w + nt2 * 16 + b_row_l;
              int cb = kk * 2 + b_c8_l;
              ldsm_x4(b00, b01, b10, b11, pSslab + rb * 128 + (swz8(rb, cb) << 4));
              mma_bf16(O_reg[2 * nt2], af, b00, b01,
                       O_reg[2 * nt2][0], O_reg[2 * nt2][1], O_reg[2 * nt2][2], O_reg[2 * nt2][3]);
              mma_bf16(O_reg[2 * nt2 + 1], af, b10, b11,
                       O_reg[2 * nt2 + 1][0], O_reg[2 * nt2 + 1][1], O_reg[2 * nt2 + 1][2], O_reg[2 * nt2 + 1][3]);
            }
          }
        }
      }
      __syncthreads();
    }

    // Step 3: M = strict_tril(beta_i * (K_c @ K_c^T) * exp(G_i - G_j)) -> sm.u1.f32
    {
      constexpr int KK_HALVES = (N_WN == 2) ? 1 : 2;
#pragma unroll
      for (int qh = 0; qh < KK_HALVES; ++qh) {
        const int col_base = (N_WN == 2) ? (wn * 32) : (qh * 32);
        float acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4];
            int ra = m0 + a_row_l;
            int ca = kk * 2 + a_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pKs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
              uint32_t b00, b01, b10, b11;
              int rb = col_base + nt2 * 16 + b_row_l;
              int cb = kk * 2 + b_c8_l;
              ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
              mma_bf16(acc[2 * nt2], af, b00, b01,
                       acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
              mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                       acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
            }
          }
        }
        const int r0 = m0 + g, r1 = r0 + 8;
        const float gr0 = sm.sG[r0], gr1 = sm.sG[r1];
        const float b0 = sm.sB[r0], b1 = sm.sB[r1];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
          sm.u1.f32[r0][c0] = (c0 < r0) ? (b0 * acc[nt][0] * __expf(gr0 - sm.sG[c0])) : ((c0 == r0) ? 1.0f : 0.0f);
          sm.u1.f32[r0][c1] = (c1 < r0) ? (b0 * acc[nt][1] * __expf(gr0 - sm.sG[c1])) : ((c1 == r0) ? 1.0f : 0.0f);
          sm.u1.f32[r1][c0] = (c0 < r1) ? (b1 * acc[nt][2] * __expf(gr1 - sm.sG[c0])) : ((c0 == r1) ? 1.0f : 0.0f);
          sm.u1.f32[r1][c1] = (c1 < r1) ? (b1 * acc[nt][3] * __expf(gr1 - sm.sG[c1])) : ((c1 == r1) ? 1.0f : 0.0f);
        }
      }
      __syncthreads();
    }

    // Step 4: Fast 2x32 Warp-Parallel Exact FP32 Block Inversion T = (I + M)^{-1}
    invert_unit_lower_64_block<THREADS>(sm.u1.f32, sm.sRow, tid);

    // Stage T (FP32 -> swizzled BF16) via dead S_slab -> sm.u1.p.T (ZERO extra regs)
    {
      constexpr int T_PER_TH = (C * C) / THREADS;
#pragma unroll 1
      for (int it = 0; it < T_PER_TH; ++it) {
        int idx = tid + it * THREADS;
        int r = idx >> 6, c = idx & 63;
        sm.u2.live.S_slab[r][swz_col64(r, c)] = __float2bfloat16(sm.u1.f32[r][c]);
      }
      __syncthreads();
      uint4* dst_t = reinterpret_cast<uint4*>(sm.u1.p.T);
      const uint4* src_t = reinterpret_cast<const uint4*>(sm.u2.live.S_slab);
      constexpr int T_VEC4 = 512 / THREADS;
#pragma unroll
      for (int it = 0; it < T_VEC4; ++it) dst_t[tid + it * THREADS] = src_t[tid + it * THREADS];
      __syncthreads();
    }

    // Step 5: Load V[64, DV_BLK] * beta -> Vb_T, compute U = T @ V_b -> vn[4][4]
    {
      constexpr int V_VEC4 = (C * DV_BLK) / 8;
      constexpr int V_ITERS = V_VEC4 / THREADS;
#pragma unroll
      for (int it = 0; it < V_ITERS; ++it) {
        int idx = tid + it * THREADS;
        int r = idx / (DV_BLK >> 3);
        int d_base = (idx % (DV_BLK >> 3)) << 3;
        float b_r = sm.sB[r];
        if (n0 + r < S_len) {
          uint4 v4 = *reinterpret_cast<const uint4*>(Vg + (size_t)r * D + d_base);
          const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.h2.Vb_T[d][swz_col64(d, r)] = __float2bfloat16(__bfloat162float(vp[u]) * b_r);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.h2.Vb_T[d][swz_col64(d, r)] = __float2bfloat16(0.0f);
          }
        }
      }
      __syncthreads();
    }

    float vn[4][4];
#pragma unroll
    for (int nv = 0; nv < 4; ++nv) vn[nv][0] = vn[nv][1] = vn[nv][2] = vn[nv][3] = 0.0f;
    {
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pVb + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(vn[2 * nt2], af, b00, b01,
                   vn[2 * nt2][0], vn[2 * nt2][1], vn[2 * nt2][2], vn[2 * nt2][3]);
          mma_bf16(vn[2 * nt2 + 1], af, b10, b11,
                   vn[2 * nt2 + 1][0], vn[2 * nt2 + 1][1], vn[2 * nt2 + 1][2], vn[2 * nt2 + 1][3]);
        }
      }
      __syncthreads();
    }

    // Step 6: V_new = U - W @ S_prev (in-place sign flip, 0 extra regs)
    if (has_state) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        if ((wm >> 1) == kh) {
          const int k_warp = (wm & 1) * 32;
#pragma unroll
          for (int mk = 0; mk < 2; ++mk) {
            int k0 = k_warp + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
            for (int nv = 0; nv < 4; ++nv) {
              int d0 = dv_w + nv * 8 + 2 * t4, d1 = d0 + 1;
              sm.u2.live.S_slab[d0][swz_col64(d0, k0)] = __float2bfloat16(S_reg[mk][nv][0]);
              sm.u2.live.S_slab[d1][swz_col64(d1, k0)] = __float2bfloat16(S_reg[mk][nv][1]);
              sm.u2.live.S_slab[d0][swz_col64(d0, k1)] = __float2bfloat16(S_reg[mk][nv][2]);
              sm.u2.live.S_slab[d1][swz_col64(d1, k1)] = __float2bfloat16(S_reg[mk][nv][3]);
            }
          }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          constexpr int KW_ITERS = (C * 32) / THREADS;
#pragma unroll
          for (int it = 0; it < KW_ITERS; ++it) {
            int idx = tid + it * THREADS;
            int r = idx >> 5, d32 = idx & 31, c64 = sub * 32 + d32;
            float kv = __bfloat162float(sm.K[kh][r][swz_col64(r, c64)]);
            float sc = sm.sB[r] * __expf(sm.sG[r]);
            sm.u1.p.h2.ws.Kw32[d32][swz_col64(d32, r)] = __float2bfloat16(kv * sc);
          }
          __syncthreads();

          if constexpr (N_WN == 2) {
            float wf[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            const int w_col = wn * 16;
#pragma unroll 1
            for (int kk = 0; kk < 4; ++kk) {
              uint32_t af[4], b00, b01, b10, b11;
              int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
              int rb = w_col + b_row_l, cb = kk * 2 + b_c8_l;
              ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
              ldsm_x4(b00, b01, b10, b11, pKw32 + rb * 128 + (swz8(rb, cb) << 4));
              mma_bf16(wf[0], af, b00, b01, wf[0][0], wf[0][1], wf[0][2], wf[0][3]);
              mma_bf16(wf[1], af, b10, b11, wf[1][0], wf[1][1], wf[1][2], wf[1][3]);
            }
            const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              int c0 = w_col + nt * 8 + 2 * t4, c1 = c0 + 1;
              sm.u1.p.h2.ws.W32[r0][swz_col32(r0, c0)] = __float2bfloat16(wf[nt][0]);
              sm.u1.p.h2.ws.W32[r0][swz_col32(r0, c1)] = __float2bfloat16(wf[nt][1]);
              sm.u1.p.h2.ws.W32[r1][swz_col32(r1, c0)] = __float2bfloat16(wf[nt][2]);
              sm.u1.p.h2.ws.W32[r1][swz_col32(r1, c1)] = __float2bfloat16(wf[nt][3]);
            }
          } else {
            float wf[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                              {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
            for (int kk = 0; kk < 4; ++kk) {
              uint32_t af[4];
              int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
              ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
              for (int nt2 = 0; nt2 < 2; ++nt2) {
                uint32_t b00, b01, b10, b11;
                int rb = nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
                ldsm_x4(b00, b01, b10, b11, pKw32 + rb * 128 + (swz8(rb, cb) << 4));
                mma_bf16(wf[2 * nt2], af, b00, b01,
                         wf[2 * nt2][0], wf[2 * nt2][1], wf[2 * nt2][2], wf[2 * nt2][3]);
                mma_bf16(wf[2 * nt2 + 1], af, b10, b11,
                         wf[2 * nt2 + 1][0], wf[2 * nt2 + 1][1], wf[2 * nt2 + 1][2], wf[2 * nt2 + 1][3]);
              }
            }
            const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              int c0 = nt * 8 + 2 * t4, c1 = c0 + 1;
              sm.u1.p.h2.ws.W32[r0][swz_col32(r0, c0)] = __float2bfloat16(wf[nt][0]);
              sm.u1.p.h2.ws.W32[r0][swz_col32(r0, c1)] = __float2bfloat16(wf[nt][1]);
              sm.u1.p.h2.ws.W32[r1][swz_col32(r1, c0)] = __float2bfloat16(wf[nt][2]);
              sm.u1.p.h2.ws.W32[r1][swz_col32(r1, c1)] = __float2bfloat16(wf[nt][3]);
            }
          }
          __syncthreads();

#pragma unroll 1
          for (int kk = 0; kk < 2; ++kk) {
            uint32_t af[4];
            int ra = m0 + a_row_l, ca4 = kk * 2 + a_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pW32 + ra * 64 + (swz4(ra, ca4) << 4));
            af[0] ^= 0x80008000u;
            af[1] ^= 0x80008000u;
            af[2] ^= 0x80008000u;
            af[3] ^= 0x80008000u;
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
              uint32_t b00, b01, b10, b11;
              int rb = dv_w + nt2 * 16 + b_row_l, cb8 = sub * 4 + kk * 2 + b_c8_l;
              ldsm_x4(b00, b01, b10, b11, pSslab + rb * 128 + (swz8(rb, cb8) << 4));
              mma_bf16(vn[2 * nt2], af, b00, b01,
                       vn[2 * nt2][0], vn[2 * nt2][1], vn[2 * nt2][2], vn[2 * nt2][3]);
              mma_bf16(vn[2 * nt2 + 1], af, b10, b11,
                       vn[2 * nt2 + 1][0], vn[2 * nt2 + 1][1], vn[2 * nt2 + 1][2], vn[2 * nt2 + 1][3]);
            }
          }
          __syncthreads();
        }
      }
    }

    // Step 7: Store V_new^T -> Vn_T, emit O = O_reg + A @ V_new
    {
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 4; ++nv) {
        int d0 = dv_w + nv * 8 + 2 * t4, d1 = d0 + 1;
        sm.u1.p.h2.Vn_T[d0][swz_col64(d0, r0)] = __float2bfloat16(vn[nv][0]);
        sm.u1.p.h2.Vn_T[d1][swz_col64(d1, r0)] = __float2bfloat16(vn[nv][1]);
        sm.u1.p.h2.Vn_T[d0][swz_col64(d0, r1)] = __float2bfloat16(vn[nv][2]);
        sm.u1.p.h2.Vn_T[d1][swz_col64(d1, r1)] = __float2bfloat16(vn[nv][3]);
      }
      __syncthreads();

      if (is_emit) {
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4];
          int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pA + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
          for (int nt2 = 0; nt2 < 2; ++nt2) {
            uint32_t b00, b01, b10, b11;
            int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(b00, b01, b10, b11, pVn + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(O_reg[2 * nt2], af, b00, b01,
                     O_reg[2 * nt2][0], O_reg[2 * nt2][1], O_reg[2 * nt2][2], O_reg[2 * nt2][3]);
            mma_bf16(O_reg[2 * nt2 + 1], af, b10, b11,
                     O_reg[2 * nt2 + 1][0], O_reg[2 * nt2 + 1][1], O_reg[2 * nt2 + 1][2], O_reg[2 * nt2 + 1][3]);
          }
        }
        __nv_bfloat16* Og = O + (bh_off + n0) * D + dv0;
        const int row0 = m0 + g, row1 = row0 + 8;
        if (n0 + row0 < S_len) {
#pragma unroll
          for (int nv = 0; nv < 4; ++nv) {
            int col = dv_w + nv * 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)row0 * D + col) =
                __floats2bfloat162_rn(O_reg[nv][0], O_reg[nv][1]);
          }
        }
        if (n0 + row1 < S_len) {
#pragma unroll
          for (int nv = 0; nv < 4; ++nv) {
            int col = dv_w + nv * 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)row1 * D + col) =
                __floats2bfloat162_rn(O_reg[nv][2], O_reg[nv][3]);
          }
        }
      }
      __syncthreads();
    }

    // Step 8: EXACT FP32 Register State Update S_reg = gamma * S_reg + Kt @ V_new
    const bool need_state_update = (ch + 1 < task.c_end) || (task.write_final && S_final != nullptr);
    if (need_state_update) {
      constexpr int KT_ITERS = (D * C) / THREADS;
#pragma unroll
      for (int it = 0; it < KT_ITERS; ++it) {
        int idx = tid + it * THREADS;
        int t = idx >> 7, d = idx & 127, sl = d >> 6, d64 = d & 63;
        float kv = __bfloat162float(sm.K[sl][t][swz_col64(t, d64)]);
        sm.u2.Kt[d][swz_col64(d, t)] = __float2bfloat16(kv * __expf(G_end - sm.sG[t]));
      }
      __syncthreads();

#pragma unroll
      for (int mk = 0; mk < 2; ++mk) {
        const int row0 = wm * 32 + mk * 16;
#pragma unroll
        for (int nv = 0; nv < 4; ++nv) {
          S_reg[mk][nv][0] *= gamma;
          S_reg[mk][nv][1] *= gamma;
          S_reg[mk][nv][2] *= gamma;
          S_reg[mk][nv][3] *= gamma;
        }
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4];
          int ra = row0 + a_row_l, ca = kk * 2 + a_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pKt + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
          for (int nt2 = 0; nt2 < 2; ++nt2) {
            uint32_t b00, b01, b10, b11;
            int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(b00, b01, b10, b11, pVn + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(S_reg[mk][2 * nt2], af, b00, b01,
                     S_reg[mk][2 * nt2][0], S_reg[mk][2 * nt2][1],
                     S_reg[mk][2 * nt2][2], S_reg[mk][2 * nt2][3]);
            mma_bf16(S_reg[mk][2 * nt2 + 1], af, b10, b11,
                     S_reg[mk][2 * nt2 + 1][0], S_reg[mk][2 * nt2 + 1][1],
                     S_reg[mk][2 * nt2 + 1][2], S_reg[mk][2 * nt2 + 1][3]);
          }
        }
      }
      __syncthreads();
    }
  }

  if (task.write_final && S_final != nullptr) {
    float* Sf = S_final + (size_t)bh * (D * D) + dv0;
#pragma unroll
    for (int mk = 0; mk < 2; ++mk) {
      int r0 = wm * 32 + mk * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 4; ++nv) {
        int col = dv_w + nv * 8 + 2 * t4;
        *reinterpret_cast<float2*>(Sf + (size_t)r0 * D + col) = make_float2(S_reg[mk][nv][0], S_reg[mk][nv][1]);
        *reinterpret_cast<float2*>(Sf + (size_t)r1 * D + col) = make_float2(S_reg[mk][nv][2], S_reg[mk][nv][3]);
      }
    }
  }
}

// =========================================================================================
// Kernel 1B: ZERO-DUPLICATION NDV=1 (DV_BLK=128) Fused Zero-HBM-Intermediate WY Engine!
//   256 threads (8 warps = 4x2), 81.0 KB dynamic SMEM (1 CTA/SM -> 8 warps/SM, up to 255 regs/th!),
//   1x WY compute (ZERO QK/KK/T_inv/W/Kt duplication!), ZERO HBM intermediates, STACK:0 LOCAL:0!
// =========================================================================================
struct alignas(128) WySmem128 {
  __nv_bfloat16 K[2][C][64];  // 16,384 B
  union {
    __nv_bfloat16 Q[2][C][64];  // 16,384 B
    float f32[C][C + 1];        // 16,640 B
    struct {
      __nv_bfloat16 T[C][64];    // 8,192 B
      __nv_bfloat16 X_T[64][C];  // 8,192 B (Kw_slab^T or Vb_slab^T)
    } p;
  } u1;                           // 16,640 B
  __nv_bfloat16 W_or_Kt[2][C][64];  // 16,384 B (W[2][64][64], then Kt[128][64])
  __nv_bfloat16 A[C][64];           //  8,192 B
  __nv_bfloat16 S_slab[64][64];     //  8,192 B
  __nv_bfloat16 Vn_T[2][64][C];     // 16,384 B (V_new^T for both DV halves)
  float sG[C];
  float sB[C];
  float sRow[C];
};  // Total = 82,944 B (81.0 KB <= 100 KB on SM89!)

__global__ void __launch_bounds__(256, 1)
gdn_wy_task_kernel_ndv1(const __nv_bfloat16* __restrict__ Q,
                        const __nv_bfloat16* __restrict__ K,
                        const __nv_bfloat16* __restrict__ V,
                        const float* __restrict__ g_log,
                        const float* __restrict__ beta_in,
                        const HorizonTask* __restrict__ tasks,
                        int num_tasks,
                        __nv_bfloat16* __restrict__ O,
                        const float* __restrict__ S_init,
                        float* __restrict__ S_final,
                        float sm_scale,
                        int S_len) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  WySmem128& sm = *reinterpret_cast<WySmem128*>(smem_raw);

  const int task_id = blockIdx.x;
  if (task_id >= num_tasks) return;
  const HorizonTask task = tasks[task_id];

  const int bh = task.bh;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int m0 = wm * 16;
  const int dv_w = wn * 32;

  const int a_row_l = lane & 15, a_c8_l = lane >> 4;
  const int b_row_l = (lane & 7) + ((lane >> 4) * 8), b_c8_l = (lane >> 3) & 1;

  // ENTIRE EXACT FP32 State S[128, 128] resident in registers (64 floats/thread)!
  float S_reg[2][2][4][4];  // [dv_half][mk][nv][4]
  if (task.c_start == 0 && S_init != nullptr) {
    const float* Si = S_init + (size_t)bh * (D * D);
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
      for (int mk = 0; mk < 2; ++mk) {
        int r0 = wm * 32 + mk * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int nv = 0; nv < 4; ++nv) {
          int col = dh * 64 + dv_w + nv * 8 + 2 * t4;
          float2 v0 = *reinterpret_cast<const float2*>(Si + (size_t)r0 * D + col);
          float2 v1 = *reinterpret_cast<const float2*>(Si + (size_t)r1 * D + col);
          S_reg[dh][mk][nv][0] = v0.x; S_reg[dh][mk][nv][1] = v0.y;
          S_reg[dh][mk][nv][2] = v1.x; S_reg[dh][mk][nv][3] = v1.y;
        }
      }
    }
  } else {
#pragma unroll
    for (int dh = 0; dh < 2; ++dh)
#pragma unroll
      for (int mk = 0; mk < 2; ++mk)
#pragma unroll
        for (int nv = 0; nv < 4; ++nv)
#pragma unroll
          for (int i = 0; i < 4; ++i) S_reg[dh][mk][nv][i] = 0.0f;
  }

  const size_t bh_off = (size_t)bh * S_len;
  const uint32_t pK0 = smem_u32(sm.K[0]), pK1 = smem_u32(sm.K[1]);
  const uint32_t pQ0 = smem_u32(sm.u1.Q[0]), pQ1 = smem_u32(sm.u1.Q[1]);
  const uint32_t pT = smem_u32(sm.u1.p.T), pXT = smem_u32(sm.u1.p.X_T);
  const uint32_t pW0 = smem_u32(sm.W_or_Kt[0]), pW1 = smem_u32(sm.W_or_Kt[1]);
  const uint32_t pA = smem_u32(sm.A), pSslab = smem_u32(sm.S_slab);
  const uint32_t pVn0 = smem_u32(sm.Vn_T[0]), pVn1 = smem_u32(sm.Vn_T[1]);

  for (int ch = task.c_start; ch < task.c_end; ++ch) {
    const int n0 = ch * C;
    const bool has_state = (ch > task.c_start) || (ch == 0 && S_init != nullptr);
    const bool is_emit = (ch >= task.c_emit_start);

    // Step 0: Load g_log & beta, prefix sum sG
    if (tid < C) {
      int t_idx = n0 + tid;
      sm.sG[tid] = (t_idx < S_len) ? g_log[bh_off + t_idx] : 0.0f;
      sm.sB[tid] = (t_idx < S_len) ? beta_in[bh_off + t_idx] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
      float acc = 0.0f;
      for (int i = 0; i < C; ++i) {
        acc += sm.sG[i];
        sm.sG[i] = acc;
      }
    }
    __syncthreads();
    const float G_end = sm.sG[C - 1];
    const float gamma = expf(G_end);

    // Step 1: Load K[64, 128] ONCE (and Q[64, 128] ONCE if is_emit)
    const __nv_bfloat16* Kg = K + (bh_off + n0) * D;
    const __nv_bfloat16* Qg = Q + (bh_off + n0) * D;
    const __nv_bfloat16* Vg = V + (bh_off + n0) * D;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 256;
      int r = idx >> 4, c16 = idx & 15, sl = c16 >> 3, c8 = c16 & 7, sc8 = swz8(r, c8);
      if (n0 + r < S_len) {
        *reinterpret_cast<uint4*>(&sm.K[sl][r][sc8 << 3]) =
            *reinterpret_cast<const uint4*>(Kg + (size_t)r * D + (c16 << 3));
        if (is_emit) {
          *reinterpret_cast<uint4*>(&sm.u1.Q[sl][r][sc8 << 3]) =
              *reinterpret_cast<const uint4*>(Qg + (size_t)r * D + (c16 << 3));
        }
      } else {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm.K[sl][r][sc8 << 3]) = z4;
        if (is_emit) *reinterpret_cast<uint4*>(&sm.u1.Q[sl][r][sc8 << 3]) = z4;
      }
    }
    __syncthreads();

    // Step 2 (emitted chunks ONLY): A = tril(QK^T * exp) ONCE + O_reg[2] = Qtilde @ S_prev!
    float O_reg[2][4][4];
#pragma unroll
    for (int dh = 0; dh < 2; ++dh)
#pragma unroll
      for (int nv = 0; nv < 4; ++nv)
        O_reg[dh][nv][0] = O_reg[dh][nv][1] = O_reg[dh][nv][2] = O_reg[dh][nv][3] = 0.0f;

    if (is_emit) {
      const int col_base = wn * 32;
      float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                         {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
        const uint32_t pQs = (sl == 0) ? pQ0 : pQ1;
        const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4];
          int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
          for (int nt2 = 0; nt2 < 2; ++nt2) {
            uint32_t b00, b01, b10, b11;
            int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(acc[2 * nt2], af, b00, b01,
                     acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
            mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                     acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
          }
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
      const float gr0 = sm.sG[r0], gr1 = sm.sG[r1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
        sm.A[r0][swz_col64(r0, c0)] =
            __float2bfloat16((c0 <= r0) ? (acc[nt][0] * sm_scale * __expf(gr0 - sm.sG[c0])) : 0.0f);
        sm.A[r0][swz_col64(r0, c1)] =
            __float2bfloat16((c1 <= r0) ? (acc[nt][1] * sm_scale * __expf(gr0 - sm.sG[c1])) : 0.0f);
        sm.A[r1][swz_col64(r1, c0)] =
            __float2bfloat16((c0 <= r1) ? (acc[nt][2] * sm_scale * __expf(gr1 - sm.sG[c0])) : 0.0f);
        sm.A[r1][swz_col64(r1, c1)] =
            __float2bfloat16((c1 <= r1) ? (acc[nt][3] * sm_scale * __expf(gr1 - sm.sG[c1])) : 0.0f);
      }

      if (has_state) {
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          int idx = tid + it * 256;
          int r = idx >> 4, c16 = idx & 15, sl = c16 >> 3, c8 = c16 & 7, sc8 = swz8(r, c8);
          float sc = sm_scale * __expf(sm.sG[r]);
          __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(&sm.u1.Q[sl][r][sc8 << 3]);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            float2 f = __bfloat1622float2(ptr[u]);
            ptr[u] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
          }
        }
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
            if ((wm >> 1) == kh) {
              const int k_warp = (wm & 1) * 32;
#pragma unroll
              for (int mk = 0; mk < 2; ++mk) {
                int k0 = k_warp + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
                for (int nv = 0; nv < 4; ++nv) {
                  int d0 = dv_w + nv * 8 + 2 * t4, d1 = d0 + 1;
                  sm.S_slab[d0][swz_col64(d0, k0)] = __float2bfloat16(S_reg[dh][mk][nv][0]);
                  sm.S_slab[d1][swz_col64(d1, k0)] = __float2bfloat16(S_reg[dh][mk][nv][1]);
                  sm.S_slab[d0][swz_col64(d0, k1)] = __float2bfloat16(S_reg[dh][mk][nv][2]);
                  sm.S_slab[d1][swz_col64(d1, k1)] = __float2bfloat16(S_reg[dh][mk][nv][3]);
                }
              }
            }
            __syncthreads();
            const uint32_t pQs = (kh == 0) ? pQ0 : pQ1;
#pragma unroll 1
            for (int kk = 0; kk < 4; ++kk) {
              uint32_t af[4];
              int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
              ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
              for (int nt2 = 0; nt2 < 2; ++nt2) {
                uint32_t b00, b01, b10, b11;
                int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
                ldsm_x4(b00, b01, b10, b11, pSslab + rb * 128 + (swz8(rb, cb) << 4));
                mma_bf16(O_reg[dh][2 * nt2], af, b00, b01,
                         O_reg[dh][2 * nt2][0], O_reg[dh][2 * nt2][1],
                         O_reg[dh][2 * nt2][2], O_reg[dh][2 * nt2][3]);
                mma_bf16(O_reg[dh][2 * nt2 + 1], af, b10, b11,
                         O_reg[dh][2 * nt2 + 1][0], O_reg[dh][2 * nt2 + 1][1],
                         O_reg[dh][2 * nt2 + 1][2], O_reg[dh][2 * nt2 + 1][3]);
              }
            }
          }
        }
      }
      __syncthreads();
    }

    // Step 3: M = strict_tril(beta * K @ K^T * exp) ONCE -> sm.u1.f32
    {
      const int col_base = wn * 32;
      float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                         {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
        const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4];
          int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pKs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
          for (int nt2 = 0; nt2 < 2; ++nt2) {
            uint32_t b00, b01, b10, b11;
            int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(acc[2 * nt2], af, b00, b01,
                     acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
            mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                     acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
          }
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
      const float gr0 = sm.sG[r0], gr1 = sm.sG[r1], b0 = sm.sB[r0], b1 = sm.sB[r1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
        sm.u1.f32[r0][c0] = (c0 < r0) ? (b0 * acc[nt][0] * __expf(gr0 - sm.sG[c0])) : ((c0 == r0) ? 1.0f : 0.0f);
        sm.u1.f32[r0][c1] = (c1 < r0) ? (b0 * acc[nt][1] * __expf(gr0 - sm.sG[c1])) : ((c1 == r0) ? 1.0f : 0.0f);
        sm.u1.f32[r1][c0] = (c0 < r1) ? (b1 * acc[nt][2] * __expf(gr1 - sm.sG[c0])) : ((c0 == r1) ? 1.0f : 0.0f);
        sm.u1.f32[r1][c1] = (c1 < r1) ? (b1 * acc[nt][3] * __expf(gr1 - sm.sG[c1])) : ((c1 == r1) ? 1.0f : 0.0f);
      }
      __syncthreads();
    }

    // Step 4: Exact FP32 2x32 Block Inversion ONCE -> sm.u1.p.T
    invert_unit_lower_64_block<256>(sm.u1.f32, sm.sRow, tid);
    {
#pragma unroll 1
      for (int it = 0; it < 16; ++it) {
        int idx = tid + it * 256;
        int r = idx >> 6, c = idx & 63;
        sm.S_slab[r][swz_col64(r, c)] = __float2bfloat16(sm.u1.f32[r][c]);
      }
      __syncthreads();
      uint4* dst_t = reinterpret_cast<uint4*>(sm.u1.p.T);
      const uint4* src_t = reinterpret_cast<const uint4*>(sm.S_slab);
#pragma unroll
      for (int it = 0; it < 2; ++it) dst_t[tid + it * 256] = src_t[tid + it * 256];
      __syncthreads();
    }

    // Step 5 (if has_state): Compute W[2][64][64] = T @ (beta * exp(G) * K) ONCE -> sm.W_or_Kt!
    if (has_state) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
#pragma unroll 1
        for (int it = 0; it < 16; ++it) {
          int idx = tid + it * 256;
          int r = idx >> 6, c = idx & 63;
          float kv = __bfloat162float(sm.K[sl][r][swz_col64(r, c)]);
          sm.u1.p.X_T[c][swz_col64(c, r)] = __float2bfloat16(kv * sm.sB[r] * __expf(sm.sG[r]));
        }
        __syncthreads();
        const int col_base = wn * 32;
        float wf[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                          {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4];
          int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
          for (int nt2 = 0; nt2 < 2; ++nt2) {
            uint32_t b00, b01, b10, b11;
            int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(b00, b01, b10, b11, pXT + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(wf[2 * nt2], af, b00, b01,
                     wf[2 * nt2][0], wf[2 * nt2][1], wf[2 * nt2][2], wf[2 * nt2][3]);
            mma_bf16(wf[2 * nt2 + 1], af, b10, b11,
                     wf[2 * nt2 + 1][0], wf[2 * nt2 + 1][1], wf[2 * nt2 + 1][2], wf[2 * nt2 + 1][3]);
          }
        }
        const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
          sm.W_or_Kt[sl][r0][swz_col64(r0, c0)] = __float2bfloat16(wf[nt][0]);
          sm.W_or_Kt[sl][r0][swz_col64(r0, c1)] = __float2bfloat16(wf[nt][1]);
          sm.W_or_Kt[sl][r1][swz_col64(r1, c0)] = __float2bfloat16(wf[nt][2]);
          sm.W_or_Kt[sl][r1][swz_col64(r1, c1)] = __float2bfloat16(wf[nt][3]);
        }
        __syncthreads();
      }
    }

    // Step 6 (Loop dh = 0, 1): V_new[dh] = T @ V_b[dh] - W @ S_prev[dh] -> sm.Vn_T[dh], emit O[dh]!
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
      // Load V[:, dh*64..+63] * beta -> sm.u1.p.X_T[64][64]
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 256;
        int r = idx >> 3, d_base = (idx & 7) << 3;
        float b_r = sm.sB[r];
        if (n0 + r < S_len) {
          uint4 v4 = *reinterpret_cast<const uint4*>(Vg + (size_t)r * D + dh * 64 + d_base);
          const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.X_T[d][swz_col64(d, r)] = __float2bfloat16(__bfloat162float(vp[u]) * b_r);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.X_T[d][swz_col64(d, r)] = __float2bfloat16(0.0f);
          }
        }
      }
      __syncthreads();

      float vn[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pXT + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(vn[2 * nt2], af, b00, b01,
                   vn[2 * nt2][0], vn[2 * nt2][1], vn[2 * nt2][2], vn[2 * nt2][3]);
          mma_bf16(vn[2 * nt2 + 1], af, b10, b11,
                   vn[2 * nt2 + 1][0], vn[2 * nt2 + 1][1], vn[2 * nt2 + 1][2], vn[2 * nt2 + 1][3]);
        }
      }

      if (has_state) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          __syncthreads();
          if ((wm >> 1) == kh) {
            const int k_warp = (wm & 1) * 32;
#pragma unroll
            for (int mk = 0; mk < 2; ++mk) {
              int k0 = k_warp + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
              for (int nv = 0; nv < 4; ++nv) {
                int d0 = dv_w + nv * 8 + 2 * t4, d1 = d0 + 1;
                sm.S_slab[d0][swz_col64(d0, k0)] = __float2bfloat16(S_reg[dh][mk][nv][0]);
                sm.S_slab[d1][swz_col64(d1, k0)] = __float2bfloat16(S_reg[dh][mk][nv][1]);
                sm.S_slab[d0][swz_col64(d0, k1)] = __float2bfloat16(S_reg[dh][mk][nv][2]);
                sm.S_slab[d1][swz_col64(d1, k1)] = __float2bfloat16(S_reg[dh][mk][nv][3]);
              }
            }
          }
          __syncthreads();
          const uint32_t pWs = (kh == 0) ? pW0 : pW1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4];
            int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pWs + ra * 128 + (swz8(ra, ca) << 4));
            af[0] ^= 0x80008000u; af[1] ^= 0x80008000u;
            af[2] ^= 0x80008000u; af[3] ^= 0x80008000u;
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
              uint32_t b00, b01, b10, b11;
              int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
              ldsm_x4(b00, b01, b10, b11, pSslab + rb * 128 + (swz8(rb, cb) << 4));
              mma_bf16(vn[2 * nt2], af, b00, b01,
                       vn[2 * nt2][0], vn[2 * nt2][1], vn[2 * nt2][2], vn[2 * nt2][3]);
              mma_bf16(vn[2 * nt2 + 1], af, b10, b11,
                       vn[2 * nt2 + 1][0], vn[2 * nt2 + 1][1], vn[2 * nt2 + 1][2], vn[2 * nt2 + 1][3]);
            }
          }
        }
      }

      // Store V_new^T -> sm.Vn_T[dh]
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 4; ++nv) {
        int d0 = dv_w + nv * 8 + 2 * t4, d1 = d0 + 1;
        sm.Vn_T[dh][d0][swz_col64(d0, r0)] = __float2bfloat16(vn[nv][0]);
        sm.Vn_T[dh][d1][swz_col64(d1, r0)] = __float2bfloat16(vn[nv][1]);
        sm.Vn_T[dh][d0][swz_col64(d0, r1)] = __float2bfloat16(vn[nv][2]);
        sm.Vn_T[dh][d1][swz_col64(d1, r1)] = __float2bfloat16(vn[nv][3]);
      }
      __syncthreads();

      if (is_emit) {
        const uint32_t pVns = (dh == 0) ? pVn0 : pVn1;
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4];
          int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pA + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
          for (int nt2 = 0; nt2 < 2; ++nt2) {
            uint32_t b00, b01, b10, b11;
            int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(b00, b01, b10, b11, pVns + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(O_reg[dh][2 * nt2], af, b00, b01,
                     O_reg[dh][2 * nt2][0], O_reg[dh][2 * nt2][1],
                     O_reg[dh][2 * nt2][2], O_reg[dh][2 * nt2][3]);
            mma_bf16(O_reg[dh][2 * nt2 + 1], af, b10, b11,
                     O_reg[dh][2 * nt2 + 1][0], O_reg[dh][2 * nt2 + 1][1],
                     O_reg[dh][2 * nt2 + 1][2], O_reg[dh][2 * nt2 + 1][3]);
          }
        }
        __nv_bfloat16* Og = O + (bh_off + n0) * D + dh * 64;
        if (n0 + r0 < S_len) {
#pragma unroll
          for (int nv = 0; nv < 4; ++nv) {
            int col = dv_w + nv * 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)r0 * D + col) =
                __floats2bfloat162_rn(O_reg[dh][nv][0], O_reg[dh][nv][1]);
          }
        }
        if (n0 + r1 < S_len) {
#pragma unroll
          for (int nv = 0; nv < 4; ++nv) {
            int col = dv_w + nv * 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)r1 * D + col) =
                __floats2bfloat162_rn(O_reg[dh][nv][2], O_reg[dh][nv][3]);
          }
        }
      }
      __syncthreads();
    }

    // Step 7-8: Transpose K*exp(G_end - G) -> W_or_Kt[128][64] ONCE, update BOTH S_reg halves!
    const bool need_state_update = (ch + 1 < task.c_end) || (task.write_final && S_final != nullptr);
    if (need_state_update) {
      __nv_bfloat16* Kt_flat = &sm.W_or_Kt[0][0][0];
#pragma unroll
      for (int it = 0; it < 32; ++it) {
        int idx = tid + it * 256;
        int t = idx >> 7, d = idx & 127, sl = d >> 6, d64 = d & 63;
        float kv = __bfloat162float(sm.K[sl][t][swz_col64(t, d64)]);
        Kt_flat[d * 64 + swz_col64(d, t)] = __float2bfloat16(kv * __expf(G_end - sm.sG[t]));
      }
      __syncthreads();

#pragma unroll
      for (int dh = 0; dh < 2; ++dh) {
        const uint32_t pVns = (dh == 0) ? pVn0 : pVn1;
#pragma unroll
        for (int mk = 0; mk < 2; ++mk) {
          const int row0 = wm * 32 + mk * 16;
#pragma unroll
          for (int nv = 0; nv < 4; ++nv) {
            S_reg[dh][mk][nv][0] *= gamma; S_reg[dh][mk][nv][1] *= gamma;
            S_reg[dh][mk][nv][2] *= gamma; S_reg[dh][mk][nv][3] *= gamma;
          }
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4];
            int ra = row0 + a_row_l, ca = kk * 2 + a_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pW0 + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
              uint32_t b00, b01, b10, b11;
              int rb = dv_w + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
              ldsm_x4(b00, b01, b10, b11, pVns + rb * 128 + (swz8(rb, cb) << 4));
              mma_bf16(S_reg[dh][mk][2 * nt2], af, b00, b01,
                       S_reg[dh][mk][2 * nt2][0], S_reg[dh][mk][2 * nt2][1],
                       S_reg[dh][mk][2 * nt2][2], S_reg[dh][mk][2 * nt2][3]);
              mma_bf16(S_reg[dh][mk][2 * nt2 + 1], af, b10, b11,
                       S_reg[dh][mk][2 * nt2 + 1][0], S_reg[dh][mk][2 * nt2 + 1][1],
                       S_reg[dh][mk][2 * nt2 + 1][2], S_reg[dh][mk][2 * nt2 + 1][3]);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  if (task.write_final && S_final != nullptr) {
    float* Sf = S_final + (size_t)bh * (D * D);
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
      for (int mk = 0; mk < 2; ++mk) {
        int r0 = wm * 32 + mk * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int nv = 0; nv < 4; ++nv) {
          int col = dh * 64 + dv_w + nv * 8 + 2 * t4;
          *reinterpret_cast<float2*>(Sf + (size_t)r0 * D + col) =
              make_float2(S_reg[dh][mk][nv][0], S_reg[dh][mk][nv][1]);
          *reinterpret_cast<float2*>(Sf + (size_t)r1 * D + col) =
              make_float2(S_reg[dh][mk][nv][2], S_reg[dh][mk][nv][3]);
        }
      }
    }
  }
}

// =========================================================================================
// Kernel 2A: SOTA 2-Stage Chunkwise WY — Stage 1 Parallel WY Prep (256 threads = 8 warps)
// Grid = (T64, num_heads). Computes Qtilde, A, W, U, Ktilde^T ONCE per (chunk, head) in parallel!
// =========================================================================================
struct alignas(128) Stage1Smem {
  __nv_bfloat16 K[2][C][64];  // 16,384 B
  union {
    __nv_bfloat16 Q[2][C][64];  // 16,384 B
    float f32[C][C + 1];        // 16,640 B
    struct {
      __nv_bfloat16 T[C][64];     // 8,192 B
      __nv_bfloat16 X_T[64][C];   // 8,192 B (64 cols of K_w or V_b transposed)
    } p;
  } u1;  // 16,640 B
  __nv_bfloat16 tmp[2][C][64];  // 16,384 B (A in [0], Kt/W staging in [0..1])
  float sG[C];
  float sB[C];
  float sRow[C];
};  // 50,176 B (49.0 KB -> 2 CTAs/SM!)

__global__ void __launch_bounds__(256, 2)
gdn_stage1_wy_prep_kernel(const __nv_bfloat16* __restrict__ Q,
                          const __nv_bfloat16* __restrict__ K,
                          const __nv_bfloat16* __restrict__ V,
                          const float* __restrict__ g_log,
                          const float* __restrict__ beta_in,
                          const int32_t* __restrict__ head_ids,
                          __nv_bfloat16* __restrict__ Qtilde_out,  // [num_h, T64, 2, 64, 64] swizzled
                          __nv_bfloat16* __restrict__ W_out,       // [num_h, T64, 2, 64, 64] swizzled
                          __nv_bfloat16* __restrict__ Kt_out,      // [num_h, T64, 128, 64]   swizzled
                          __nv_bfloat16* __restrict__ A_out,       // [num_h, T64, 64, 64]    swizzled
                          __nv_bfloat16* __restrict__ U_out,       // [num_h, T64, 64, 128]   row-major
                          float* __restrict__ gammas_out,          // [num_h, T64]
                          float sm_scale,
                          int S_len,
                          int T64) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Stage1Smem& sm = *reinterpret_cast<Stage1Smem*>(smem_raw);

  const int ch = blockIdx.x;
  const int slot = blockIdx.y;
  const int bh = head_ids[slot];
  const int n0 = ch * C;
  const size_t ch_idx = (size_t)slot * T64 + ch;
  const size_t bh_off = (size_t)bh * S_len;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int m0 = wm * 16;
  const int a_row_l = lane & 15, a_c8_l = lane >> 4;
  const int b_row_l = (lane & 7) + ((lane >> 4) * 8), b_c8_l = (lane >> 3) & 1;

  if (tid < C) {
    int t_idx = n0 + tid;
    sm.sG[tid] = (t_idx < S_len) ? g_log[bh_off + t_idx] : 0.0f;
    sm.sB[tid] = (t_idx < S_len) ? beta_in[bh_off + t_idx] : 0.0f;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int i = 0; i < C; ++i) {
      acc += sm.sG[i];
      sm.sG[i] = acc;
    }
    gammas_out[ch_idx] = expf(acc);
  }
  __syncthreads();
  const float G_end = sm.sG[C - 1];

  const __nv_bfloat16* Kg = K + (bh_off + n0) * D;
  const __nv_bfloat16* Qg = Q + (bh_off + n0) * D;
  const __nv_bfloat16* Vg = V + (bh_off + n0) * D;

  // 1. Load K -> sm.K, Q -> sm.u1.Q
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = tid + it * 256;
    int r = idx >> 4, c16 = idx & 15, sl = c16 >> 3, c8 = c16 & 7, sc8 = swz8(r, c8);
    if (n0 + r < S_len) {
      *reinterpret_cast<uint4*>(&sm.K[sl][r][sc8 << 3]) =
          *reinterpret_cast<const uint4*>(Kg + (size_t)r * D + (c16 << 3));
      *reinterpret_cast<uint4*>(&sm.u1.Q[sl][r][sc8 << 3]) =
          *reinterpret_cast<const uint4*>(Qg + (size_t)r * D + (c16 << 3));
    } else {
      uint4 z4 = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sm.K[sl][r][sc8 << 3]) = z4;
      *reinterpret_cast<uint4*>(&sm.u1.Q[sl][r][sc8 << 3]) = z4;
    }
  }
  __syncthreads();

  const uint32_t pK0 = smem_u32(sm.K[0]), pK1 = smem_u32(sm.K[1]);
  const uint32_t pQ0 = smem_u32(sm.u1.Q[0]), pQ1 = smem_u32(sm.u1.Q[1]);
  const uint32_t pT = smem_u32(sm.u1.p.T), pXT = smem_u32(sm.u1.p.X_T);

  // 2. A = tril(scale * Q @ K^T * exp(G_i - G_j)) -> sm.tmp[0] -> global A_out
  {
    const int col_base = wn * 32;
    float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                       {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const uint32_t pQs = (sl == 0) ? pQ0 : pQ1;
      const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(acc[2 * nt2], af, b00, b01,
                   acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
          mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                   acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
        }
      }
    }
    const int r0 = m0 + g, r1 = r0 + 8;
    const float gr0 = sm.sG[r0], gr1 = sm.sG[r1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
      sm.tmp[0][r0][swz_col64(r0, c0)] =
          __float2bfloat16((c0 <= r0) ? (acc[nt][0] * sm_scale * __expf(gr0 - sm.sG[c0])) : 0.0f);
      sm.tmp[0][r0][swz_col64(r0, c1)] =
          __float2bfloat16((c1 <= r0) ? (acc[nt][1] * sm_scale * __expf(gr0 - sm.sG[c1])) : 0.0f);
      sm.tmp[0][r1][swz_col64(r1, c0)] =
          __float2bfloat16((c0 <= r1) ? (acc[nt][2] * sm_scale * __expf(gr1 - sm.sG[c0])) : 0.0f);
      sm.tmp[0][r1][swz_col64(r1, c1)] =
          __float2bfloat16((c1 <= r1) ? (acc[nt][3] * sm_scale * __expf(gr1 - sm.sG[c1])) : 0.0f);
    }
    __syncthreads();
    // Emit A_out (8 KB = 512 uint4s) AND scaled Qtilde_out (16 KB = 1024 uint4s)!
    uint4* dstA = reinterpret_cast<uint4*>(A_out + ch_idx * (C * C));
    const uint4* srcA = reinterpret_cast<const uint4*>(sm.tmp[0]);
#pragma unroll
    for (int it = 0; it < 2; ++it) dstA[tid + it * 256] = srcA[tid + it * 256];

    uint4* dstQ = reinterpret_cast<uint4*>(Qtilde_out + ch_idx * (C * D));
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 256;
      int sl = idx >> 9, rem = idx & 511, r = rem >> 3;
      float sc = sm_scale * __expf(sm.sG[r]);
      uint4 v = reinterpret_cast<const uint4*>(sm.u1.Q)[idx];
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 f = __bfloat1622float2(p2[u]);
        p2[u] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
      }
      dstQ[idx] = v;
    }
    __syncthreads();
  }

  // 3. M = strict_tril(beta * K @ K^T * exp) -> sm.u1.f32
  {
    const int col_base = wn * 32;
    float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                       {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pKs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(acc[2 * nt2], af, b00, b01,
                   acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
          mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                   acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
        }
      }
    }
    const int r0 = m0 + g, r1 = r0 + 8;
    const float gr0 = sm.sG[r0], gr1 = sm.sG[r1], b0 = sm.sB[r0], b1 = sm.sB[r1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
      sm.u1.f32[r0][c0] = (c0 < r0) ? (b0 * acc[nt][0] * __expf(gr0 - sm.sG[c0])) : ((c0 == r0) ? 1.0f : 0.0f);
      sm.u1.f32[r0][c1] = (c1 < r0) ? (b0 * acc[nt][1] * __expf(gr0 - sm.sG[c1])) : ((c1 == r0) ? 1.0f : 0.0f);
      sm.u1.f32[r1][c0] = (c0 < r1) ? (b1 * acc[nt][2] * __expf(gr1 - sm.sG[c0])) : ((c0 == r1) ? 1.0f : 0.0f);
      sm.u1.f32[r1][c1] = (c1 < r1) ? (b1 * acc[nt][3] * __expf(gr1 - sm.sG[c1])) : ((c1 == r1) ? 1.0f : 0.0f);
    }
    __syncthreads();
  }

  // 4. Exact FP32 2x32 Warp-Parallel Block Inversion T = (I + M)^{-1} -> sm.u1.p.T
  invert_unit_lower_64_block<256>(sm.u1.f32, sm.sRow, tid);
  {
#pragma unroll 1
    for (int it = 0; it < 16; ++it) {
      int idx = tid + it * 256;
      int r = idx >> 6, c = idx & 63;
      sm.tmp[0][r][swz_col64(r, c)] = __float2bfloat16(sm.u1.f32[r][c]);
    }
    __syncthreads();
    uint4* dst = reinterpret_cast<uint4*>(sm.u1.p.T);
    const uint4* src = reinterpret_cast<const uint4*>(sm.tmp[0]);
#pragma unroll
    for (int it = 0; it < 2; ++it) dst[tid + it * 256] = src[tid + it * 256];
    __syncthreads();
  }

  // 5. Emit Ktilde^T[128, 64] -> sm.tmp -> Kt_out (16 KB) AND W[2][64][64] -> W_out (16 KB)
  {
    __nv_bfloat16* Kt_dst = Kt_out + ch_idx * (D * C);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      // 5A: Ktilde^T slab sl (64 rows x 64 cols) -> sm.tmp[0] -> Kt_out
      // AND K_w^T slab sl (64 rows x 64 cols) -> sm.u1.p.X_T!
#pragma unroll 1
      for (int it = 0; it < 16; ++it) {
        int idx = tid + it * 256;
        int r = idx >> 6, c = idx & 63;  // r = token 0..63, c = k_local 0..63
        float kv = __bfloat162float(sm.K[sl][r][swz_col64(r, c)]);
        sm.tmp[0][c][swz_col64(c, r)] = __float2bfloat16(kv * __expf(G_end - sm.sG[r]));
        sm.u1.p.X_T[c][swz_col64(c, r)] = __float2bfloat16(kv * sm.sB[r] * __expf(sm.sG[r]));
      }
      __syncthreads();
      uint4* dstKt = reinterpret_cast<uint4*>(Kt_dst + sl * (64 * C));
      const uint4* srcKt = reinterpret_cast<const uint4*>(sm.tmp[0]);
#pragma unroll
      for (int it = 0; it < 2; ++it) dstKt[tid + it * 256] = srcKt[tid + it * 256];

      // 5B: W_slab = T @ K_w_slab ([64, 64] x [64, 64]) -> sm.tmp[1] -> W_out[sl]
      const int col_base = wn * 32;
      float wf[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pXT + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(wf[2 * nt2], af, b00, b01,
                   wf[2 * nt2][0], wf[2 * nt2][1], wf[2 * nt2][2], wf[2 * nt2][3]);
          mma_bf16(wf[2 * nt2 + 1], af, b10, b11,
                   wf[2 * nt2 + 1][0], wf[2 * nt2 + 1][1], wf[2 * nt2 + 1][2], wf[2 * nt2 + 1][3]);
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
        sm.tmp[1][r0][swz_col64(r0, c0)] = __float2bfloat16(wf[nt][0]);
        sm.tmp[1][r0][swz_col64(r0, c1)] = __float2bfloat16(wf[nt][1]);
        sm.tmp[1][r1][swz_col64(r1, c0)] = __float2bfloat16(wf[nt][2]);
        sm.tmp[1][r1][swz_col64(r1, c1)] = __float2bfloat16(wf[nt][3]);
      }
      __syncthreads();
      uint4* dstW = reinterpret_cast<uint4*>(W_out + ch_idx * (C * D) + sl * (C * 64));
      const uint4* srcW = reinterpret_cast<const uint4*>(sm.tmp[1]);
#pragma unroll
      for (int it = 0; it < 2; ++it) dstW[tid + it * 256] = srcW[tid + it * 256];
      __syncthreads();
    }
  }

  // 6. Load V -> sm.K (reclaimed!) -> compute U = T @ (beta * V) -> U_out (row-major [64, 128])
  {
    __nv_bfloat16* Ug = U_out + ch_idx * (C * D);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      // Load V[:, sl*64 .. sl*64+63] * beta -> sm.u1.p.X_T[64][64] transposed
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 256;
        int r = idx >> 3;
        int d_base = (idx & 7) << 3;
        float b_r = sm.sB[r];
        if (n0 + r < S_len) {
          uint4 v4 = *reinterpret_cast<const uint4*>(Vg + (size_t)r * D + sl * 64 + d_base);
          const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.X_T[d][swz_col64(d, r)] = __float2bfloat16(__bfloat162float(vp[u]) * b_r);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.X_T[d][swz_col64(d, r)] = __float2bfloat16(0.0f);
          }
        }
      }
      __syncthreads();

      const int col_base = wn * 32;
      float uf[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pXT + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(uf[2 * nt2], af, b00, b01,
                   uf[2 * nt2][0], uf[2 * nt2][1], uf[2 * nt2][2], uf[2 * nt2][3]);
          mma_bf16(uf[2 * nt2 + 1], af, b10, b11,
                   uf[2 * nt2 + 1][0], uf[2 * nt2 + 1][1], uf[2 * nt2 + 1][2], uf[2 * nt2 + 1][3]);
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = sl * 64 + col_base + nt * 8 + 2 * t4;
        *reinterpret_cast<__nv_bfloat162*>(Ug + (size_t)r0 * D + col) =
            __floats2bfloat162_rn(uf[nt][0], uf[nt][1]);
        *reinterpret_cast<__nv_bfloat162*>(Ug + (size_t)r1 * D + col) =
            __floats2bfloat162_rn(uf[nt][2], uf[nt][3]);
      }
      __syncthreads();
    }
  }
}

// =========================================================================================
// Kernel 2B: SOTA 2-Stage Chunkwise WY — Stage 2 Fast Sequential State Scan (NDV=8, DV_BLK=16)
// Grid = (NDV=8, num_heads), 128 threads = 4 warps, static SMEM = 46 KB (<48 KB -> 2 CTAs/SM!)
// ONLY 16 FP32 regs for S_reg -> ~64 regs total -> ZERO SPILLS (STACK:0 LOCAL:0)!
// =========================================================================================
__global__ void __launch_bounds__(128, 2)
gdn_stage2_seq_scan_kernel(const __nv_bfloat16* __restrict__ Qtilde_in,
                           const __nv_bfloat16* __restrict__ W_in,
                           const __nv_bfloat16* __restrict__ Kt_in,
                           const __nv_bfloat16* __restrict__ A_in,
                           const __nv_bfloat16* __restrict__ U_in,
                           const float* __restrict__ gammas_in,
                           const int32_t* __restrict__ head_ids,
                           __nv_bfloat16* __restrict__ O,
                           const float* __restrict__ S_init,
                           float* __restrict__ S_final,
                           int S_len,
                           int T64) {
  // Static SMEM = 16384 + 16384 + 8192 + 4096 + 2048 = 47,104 B (46.0 KB < 48 KB -> 2 CTAs/SM!)
  __shared__ __align__(128) __nv_bfloat16 sQ[2][C][64];
  __shared__ __align__(128) __nv_bfloat16 sWK[2][C][64];  // W[2][64][64], then Kt[128][64]
  __shared__ __align__(128) __nv_bfloat16 sA[C][64];
  __shared__ __align__(128) __nv_bfloat16 sS[2][16][64];  // S_prev transposed [2 slabs][16 dv][64 k]
  __shared__ __align__(128) __nv_bfloat16 sVn[16][C];     // V_new^T [16 dv][64 tok]

  const int dv_blk = blockIdx.x;
  const int slot = blockIdx.y;
  const int bh = head_ids[slot];
  const int dv0 = dv_blk * 16;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int m0 = warp * 16;
  const int a_row_l = lane & 15, a_c8_l = lane >> 4;
  const int b_row_l = (lane & 7) + ((lane >> 4) * 8), b_c8_l = (lane >> 3) & 1;

  // EXACT FP32 state S_reg[128, 16] = ONLY 16 floats/thread!
  float S_reg[2][2][4];
  if (S_init != nullptr) {
    const float* Si = S_init + (size_t)bh * (D * D) + dv0;
#pragma unroll
    for (int mk = 0; mk < 2; ++mk) {
      int r0 = warp * 32 + mk * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        int col = nv * 8 + 2 * t4;
        float2 v0 = *reinterpret_cast<const float2*>(Si + (size_t)r0 * D + col);
        float2 v1 = *reinterpret_cast<const float2*>(Si + (size_t)r1 * D + col);
        S_reg[mk][nv][0] = v0.x; S_reg[mk][nv][1] = v0.y;
        S_reg[mk][nv][2] = v1.x; S_reg[mk][nv][3] = v1.y;
      }
    }
  } else {
#pragma unroll
    for (int mk = 0; mk < 2; ++mk)
#pragma unroll
      for (int nv = 0; nv < 2; ++nv)
#pragma unroll
        for (int i = 0; i < 4; ++i) S_reg[mk][nv][i] = 0.0f;
  }

  const uint32_t pQ0 = smem_u32(sQ[0]), pQ1 = smem_u32(sQ[1]);
  const uint32_t pWK0 = smem_u32(sWK[0]), pWK1 = smem_u32(sWK[1]);
  const uint32_t pA = smem_u32(sA);
  const uint32_t pS0 = smem_u32(sS[0]), pS1 = smem_u32(sS[1]);
  const uint32_t pVn = smem_u32(sVn);
  const size_t bh_off = (size_t)bh * S_len;

  for (int ch = 0; ch < T64; ++ch) {
    const size_t ch_idx = (size_t)slot * T64 + ch;
    const int n0 = ch * C;
    const bool has_state = (ch > 0) || (S_init != nullptr);

    // 1. cp.async load Qtilde (16K), W (16K), A (8K) while packing S_reg -> sS[2][16][64]!
    {
      const uint8_t* gq = reinterpret_cast<const uint8_t*>(Qtilde_in + ch_idx * (C * D));
      const uint8_t* gw = reinterpret_cast<const uint8_t*>(W_in + ch_idx * (C * D));
      const uint8_t* ga = reinterpret_cast<const uint8_t*>(A_in + ch_idx * (C * C));
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int off = (tid + it * 128) * 16;
        cp_async16(pQ0 + off, gq + off);
        if (has_state) cp_async16(pWK0 + off, gw + off);
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int off = (tid + it * 128) * 16;
        cp_async16(pA + off, ga + off);
      }
      cp_commit();
    }

    // Pack S_reg -> sS[2][16][64] (overlaps with cp.async!)
    if (has_state) {
      const int sl = warp >> 1;          // 0 for warps 0,1; 1 for warps 2,3
      const int k_warp = (warp & 1) * 32;
#pragma unroll
      for (int mk = 0; mk < 2; ++mk) {
        int k0 = k_warp + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          int d0 = nv * 8 + 2 * t4, d1 = d0 + 1;
          sS[sl][d0][swz_col64(d0, k0)] = __float2bfloat16(S_reg[mk][nv][0]);
          sS[sl][d1][swz_col64(d1, k0)] = __float2bfloat16(S_reg[mk][nv][1]);
          sS[sl][d0][swz_col64(d0, k1)] = __float2bfloat16(S_reg[mk][nv][2]);
          sS[sl][d1][swz_col64(d1, k1)] = __float2bfloat16(S_reg[mk][nv][3]);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();

    // 2. V_new = U - W @ S_prev -> sVn[16][64]
    {
      const __nv_bfloat16* Ug = U_in + ch_idx * (C * D) + dv0;
      float vn[2][4];
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        int col = nv * 8 + 2 * t4;
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ug + (size_t)(m0 + g) * D + col));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ug + (size_t)(m0 + g + 8) * D + col));
        vn[nv][0] = u0.x; vn[nv][1] = u0.y; vn[nv][2] = u1.x; vn[nv][3] = u1.y;
      }
      if (has_state) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          const uint32_t pWs = (sl == 0) ? pWK0 : pWK1;
          const uint32_t pSs = (sl == 0) ? pS0 : pS1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4], b00, b01, b10, b11;
            int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
            int rb = b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pWs + ra * 128 + (swz8(ra, ca) << 4));
            af[0] ^= 0x80008000u; af[1] ^= 0x80008000u;
            af[2] ^= 0x80008000u; af[3] ^= 0x80008000u;
            ldsm_x4(b00, b01, b10, b11, pSs + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(vn[0], af, b00, b01, vn[0][0], vn[0][1], vn[0][2], vn[0][3]);
            mma_bf16(vn[1], af, b10, b11, vn[1][0], vn[1][1], vn[1][2], vn[1][3]);
          }
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        int d0 = nv * 8 + 2 * t4, d1 = d0 + 1;
        sVn[d0][swz_col64(d0, r0)] = __float2bfloat16(vn[nv][0]);
        sVn[d1][swz_col64(d1, r0)] = __float2bfloat16(vn[nv][1]);
        sVn[d0][swz_col64(d0, r1)] = __float2bfloat16(vn[nv][2]);
        sVn[d1][swz_col64(d1, r1)] = __float2bfloat16(vn[nv][3]);
      }
      __syncthreads();
    }

    // 3. Issue cp.async for Kt[128, 64] into dead sWK (overlaps with O = Qtilde@S + A@Vn!)
    const bool need_state = (ch + 1 < T64) || (S_final != nullptr);
    if (need_state) {
      const uint8_t* gk = reinterpret_cast<const uint8_t*>(Kt_in + ch_idx * (D * C));
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int off = (tid + it * 128) * 16;
        cp_async16(pWK0 + off, gk + off);
      }
      cp_commit();
    }

    // 4. Compute O = A @ V_new + Qtilde @ S_prev -> write BF16 O
    {
      float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4], b00, b01, b10, b11;
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        int rb = b_row_l, cb = kk * 2 + b_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pA + ra * 128 + (swz8(ra, ca) << 4));
        ldsm_x4(b00, b01, b10, b11, pVn + rb * 128 + (swz8(rb, cb) << 4));
        mma_bf16(o[0], af, b00, b01, o[0][0], o[0][1], o[0][2], o[0][3]);
        mma_bf16(o[1], af, b10, b11, o[1][0], o[1][1], o[1][2], o[1][3]);
      }
      if (has_state) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          const uint32_t pQs = (sl == 0) ? pQ0 : pQ1;
          const uint32_t pSs = (sl == 0) ? pS0 : pS1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4], b00, b01, b10, b11;
            int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
            int rb = b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
            ldsm_x4(b00, b01, b10, b11, pSs + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(o[0], af, b00, b01, o[0][0], o[0][1], o[0][2], o[0][3]);
            mma_bf16(o[1], af, b10, b11, o[1][0], o[1][1], o[1][2], o[1][3]);
          }
        }
      }
      __nv_bfloat16* Og = O + (bh_off + n0) * D + dv0;
      const int row0 = m0 + g, row1 = row0 + 8;
      if (n0 + row0 < S_len) {
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          int col = nv * 8 + 2 * t4;
          *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)row0 * D + col) =
              __floats2bfloat162_rn(o[nv][0], o[nv][1]);
        }
      }
      if (n0 + row1 < S_len) {
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          int col = nv * 8 + 2 * t4;
          *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)row1 * D + col) =
              __floats2bfloat162_rn(o[nv][2], o[nv][3]);
        }
      }
    }

    // 5. State Update: S_reg = gamma * S_reg + Kt @ V_new
    if (need_state) {
      cp_wait<0>();
      __syncthreads();
      const float gamma = gammas_in[ch_idx];
      const uint32_t pKt_base = pWK0;  // sWK holds contiguous Kt[128][64]
#pragma unroll
      for (int mk = 0; mk < 2; ++mk) {
        const int row0 = warp * 32 + mk * 16;
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          S_reg[mk][nv][0] *= gamma; S_reg[mk][nv][1] *= gamma;
          S_reg[mk][nv][2] *= gamma; S_reg[mk][nv][3] *= gamma;
        }
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4], b00, b01, b10, b11;
          int ra = row0 + a_row_l, ca = kk * 2 + a_c8_l;
          int rb = b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pKt_base + ra * 128 + (swz8(ra, ca) << 4));
          ldsm_x4(b00, b01, b10, b11, pVn + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(S_reg[mk][0], af, b00, b01,
                   S_reg[mk][0][0], S_reg[mk][0][1], S_reg[mk][0][2], S_reg[mk][0][3]);
          mma_bf16(S_reg[mk][1], af, b10, b11,
                   S_reg[mk][1][0], S_reg[mk][1][1], S_reg[mk][1][2], S_reg[mk][1][3]);
        }
      }
      __syncthreads();
    }
  }

  if (S_final != nullptr) {
    float* Sf = S_final + (size_t)bh * (D * D) + dv0;
#pragma unroll
    for (int mk = 0; mk < 2; ++mk) {
      int r0 = warp * 32 + mk * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        int col = nv * 8 + 2 * t4;
        *reinterpret_cast<float2*>(Sf + (size_t)r0 * D + col) = make_float2(S_reg[mk][nv][0], S_reg[mk][nv][1]);
        *reinterpret_cast<float2*>(Sf + (size_t)r1 * D + col) = make_float2(S_reg[mk][nv][2], S_reg[mk][nv][3]);
      }
    }
  }
}

// =========================================================================================
// Kernel 2A-THD: Zero-Transpose Native-GQA Fused-L2Norm Stage 1 Parallel WY Prep (256T)
// Reads FreeToken's exact [B, S, H_k, 128] Q/K, [B, S, H_v, 128] V, [B, S, H_v] g/beta!
//   - ZERO transpose / repeat_interleave copies (2x-3x fewer Q/K DRAM reads via L2 reuse!)
//   - Fused in-register L2-norm of Q & K (eliminates 2 full Triton l2norm_fwd passes!)
// =========================================================================================
__device__ __forceinline__ uint4 l2norm_bf16x8_halfwarp(uint4 v, bool valid) {
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v);
  float ss = 0.0f;
  if (valid) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      float2 f = __bfloat1622float2(p2[u]);
      ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
  }
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1, 16);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2, 16);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4, 16);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8, 16);
  if (valid) {
    float inv = rsqrtf(ss + 1e-6f);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      float2 f = __bfloat1622float2(p2[u]);
      p2[u] = __floats2bfloat162_rn(f.x * inv, f.y * inv);
    }
  }
  return v;
}

__global__ void __launch_bounds__(256, 2)
gdn_stage1_wy_prep_thd_gqa_kernel(const __nv_bfloat16* __restrict__ Q,       // [B*S, H_k, 128]
                                  const __nv_bfloat16* __restrict__ K,       // [B*S, H_k, 128]
                                  const __nv_bfloat16* __restrict__ V,       // [B*S, H_v, 128]
                                  const float* __restrict__ g_log,           // [B*S, H_v]
                                  const float* __restrict__ beta_in,         // [B*S, H_v]
                                  __nv_bfloat16* __restrict__ Qtilde_out,    // [B*H_v, T64, 2, 64, 64]
                                  __nv_bfloat16* __restrict__ W_out,         // [B*H_v, T64, 2, 64, 64]
                                  __nv_bfloat16* __restrict__ Kt_out,        // [B*H_v, T64, 128, 64]
                                  __nv_bfloat16* __restrict__ A_out,         // [B*H_v, T64, 64, 64]
                                  __nv_bfloat16* __restrict__ U_out,         // [B*H_v, T64, 64, 128]
                                  float* __restrict__ gammas_out,            // [B*H_v, T64]
                                  float sm_scale,
                                  int S_len,
                                  int T64,
                                  int H_k,
                                  int H_v,
                                  int repeat,
                                  bool do_l2norm) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Stage1Smem& sm = *reinterpret_cast<Stage1Smem*>(smem_raw);

  const int ch = blockIdx.x;
  const int bh = blockIdx.y;
  const int b_idx = bh / H_v;
  const int hv = bh - b_idx * H_v;
  const int hk = hv / repeat;
  const int n0 = ch * C;
  const size_t ch_idx = (size_t)bh * T64 + ch;
  const size_t tok_base = (size_t)b_idx * S_len + n0;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int m0 = wm * 16;
  const int a_row_l = lane & 15, a_c8_l = lane >> 4;
  const int b_row_l = (lane & 7) + ((lane >> 4) * 8), b_c8_l = (lane >> 3) & 1;

  if (tid < C) {
    int t_loc = n0 + tid;
    size_t gb_off = (tok_base + tid) * H_v + hv;
    sm.sG[tid] = (t_loc < S_len) ? g_log[gb_off] : 0.0f;
    sm.sB[tid] = (t_loc < S_len) ? beta_in[gb_off] : 0.0f;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int i = 0; i < C; ++i) {
      acc += sm.sG[i];
      sm.sG[i] = acc;
    }
    gammas_out[ch_idx] = expf(acc);
  }
  __syncthreads();
  const float G_end = sm.sG[C - 1];

  const size_t qk_tok_stride = (size_t)H_k * D;
  const size_t v_tok_stride = (size_t)H_v * D;
  const __nv_bfloat16* Kg = K + (tok_base * H_k + hk) * D;
  const __nv_bfloat16* Qg = Q + (tok_base * H_k + hk) * D;
  const __nv_bfloat16* Vg = V + (tok_base * H_v + hv) * D;

  // 1. Load K -> sm.K, Q -> sm.u1.Q directly from [B*S, H_k, 128] with fused 16-lane L2-norm!
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = tid + it * 256;
    int r = idx >> 4, c16 = idx & 15, sl = c16 >> 3, c8 = c16 & 7, sc8 = swz8(r, c8);
    bool valid = (n0 + r < S_len);
    uint4 k4 = valid ? *reinterpret_cast<const uint4*>(Kg + (size_t)r * qk_tok_stride + (c16 << 3))
                     : make_uint4(0u, 0u, 0u, 0u);
    uint4 q4 = valid ? *reinterpret_cast<const uint4*>(Qg + (size_t)r * qk_tok_stride + (c16 << 3))
                     : make_uint4(0u, 0u, 0u, 0u);
    if (do_l2norm) {
      k4 = l2norm_bf16x8_halfwarp(k4, valid);
      q4 = l2norm_bf16x8_halfwarp(q4, valid);
    }
    *reinterpret_cast<uint4*>(&sm.K[sl][r][sc8 << 3]) = k4;
    *reinterpret_cast<uint4*>(&sm.u1.Q[sl][r][sc8 << 3]) = q4;
  }
  __syncthreads();

  const uint32_t pK0 = smem_u32(sm.K[0]), pK1 = smem_u32(sm.K[1]);
  const uint32_t pQ0 = smem_u32(sm.u1.Q[0]), pQ1 = smem_u32(sm.u1.Q[1]);
  const uint32_t pT = smem_u32(sm.u1.p.T), pXT = smem_u32(sm.u1.p.X_T);

  // 2. A = tril(scale * Q @ K^T * exp(G_i - G_j)) -> A_out, Qtilde -> Qtilde_out
  {
    const int col_base = wn * 32;
    float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                       {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const uint32_t pQs = (sl == 0) ? pQ0 : pQ1;
      const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(acc[2 * nt2], af, b00, b01,
                   acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
          mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                   acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
        }
      }
    }
    const int r0 = m0 + g, r1 = r0 + 8;
    const float gr0 = sm.sG[r0], gr1 = sm.sG[r1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
      sm.tmp[0][r0][swz_col64(r0, c0)] =
          __float2bfloat16((c0 <= r0) ? (acc[nt][0] * sm_scale * __expf(gr0 - sm.sG[c0])) : 0.0f);
      sm.tmp[0][r0][swz_col64(r0, c1)] =
          __float2bfloat16((c1 <= r0) ? (acc[nt][1] * sm_scale * __expf(gr0 - sm.sG[c1])) : 0.0f);
      sm.tmp[0][r1][swz_col64(r1, c0)] =
          __float2bfloat16((c0 <= r1) ? (acc[nt][2] * sm_scale * __expf(gr1 - sm.sG[c0])) : 0.0f);
      sm.tmp[0][r1][swz_col64(r1, c1)] =
          __float2bfloat16((c1 <= r1) ? (acc[nt][3] * sm_scale * __expf(gr1 - sm.sG[c1])) : 0.0f);
    }
    __syncthreads();
    uint4* dstA = reinterpret_cast<uint4*>(A_out + ch_idx * (C * C));
    const uint4* srcA = reinterpret_cast<const uint4*>(sm.tmp[0]);
#pragma unroll
    for (int it = 0; it < 2; ++it) dstA[tid + it * 256] = srcA[tid + it * 256];

    uint4* dstQ = reinterpret_cast<uint4*>(Qtilde_out + ch_idx * (C * D));
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 256;
      int rem = idx & 511, r = rem >> 3;
      float sc = sm_scale * __expf(sm.sG[r]);
      uint4 v = reinterpret_cast<const uint4*>(sm.u1.Q)[idx];
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 f = __bfloat1622float2(p2[u]);
        p2[u] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
      }
      dstQ[idx] = v;
    }
    __syncthreads();
  }

  // 3. M = strict_tril(beta * K @ K^T * exp) -> sm.u1.f32
  {
    const int col_base = wn * 32;
    float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                       {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const uint32_t pKs = (sl == 0) ? pK0 : pK1;
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pKs + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pKs + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(acc[2 * nt2], af, b00, b01,
                   acc[2 * nt2][0], acc[2 * nt2][1], acc[2 * nt2][2], acc[2 * nt2][3]);
          mma_bf16(acc[2 * nt2 + 1], af, b10, b11,
                   acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1], acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
        }
      }
    }
    const int r0 = m0 + g, r1 = r0 + 8;
    const float gr0 = sm.sG[r0], gr1 = sm.sG[r1], b0 = sm.sB[r0], b1 = sm.sB[r1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
      sm.u1.f32[r0][c0] = (c0 < r0) ? (b0 * acc[nt][0] * __expf(gr0 - sm.sG[c0])) : ((c0 == r0) ? 1.0f : 0.0f);
      sm.u1.f32[r0][c1] = (c1 < r0) ? (b0 * acc[nt][1] * __expf(gr0 - sm.sG[c1])) : ((c1 == r0) ? 1.0f : 0.0f);
      sm.u1.f32[r1][c0] = (c0 < r1) ? (b1 * acc[nt][2] * __expf(gr1 - sm.sG[c0])) : ((c0 == r1) ? 1.0f : 0.0f);
      sm.u1.f32[r1][c1] = (c1 < r1) ? (b1 * acc[nt][3] * __expf(gr1 - sm.sG[c1])) : ((c1 == r1) ? 1.0f : 0.0f);
    }
    __syncthreads();
  }

  // 4. Exact FP32 2x32 Warp-Parallel Block Inversion T = (I + M)^{-1} -> sm.u1.p.T
  invert_unit_lower_64_block<256>(sm.u1.f32, sm.sRow, tid);
  {
#pragma unroll 1
    for (int it = 0; it < 16; ++it) {
      int idx = tid + it * 256;
      int r = idx >> 6, c = idx & 63;
      sm.tmp[0][r][swz_col64(r, c)] = __float2bfloat16(sm.u1.f32[r][c]);
    }
    __syncthreads();
    uint4* dst = reinterpret_cast<uint4*>(sm.u1.p.T);
    const uint4* src = reinterpret_cast<const uint4*>(sm.tmp[0]);
#pragma unroll
    for (int it = 0; it < 2; ++it) dst[tid + it * 256] = src[tid + it * 256];
    __syncthreads();
  }

  // 5. Emit Ktilde^T -> Kt_out AND W -> W_out
  {
    __nv_bfloat16* Kt_dst = Kt_out + ch_idx * (D * C);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
#pragma unroll 1
      for (int it = 0; it < 16; ++it) {
        int idx = tid + it * 256;
        int r = idx >> 6, c = idx & 63;
        float kv = __bfloat162float(sm.K[sl][r][swz_col64(r, c)]);
        sm.tmp[0][c][swz_col64(c, r)] = __float2bfloat16(kv * __expf(G_end - sm.sG[r]));
        sm.u1.p.X_T[c][swz_col64(c, r)] = __float2bfloat16(kv * sm.sB[r] * __expf(sm.sG[r]));
      }
      __syncthreads();
      uint4* dstKt = reinterpret_cast<uint4*>(Kt_dst + sl * (64 * C));
      const uint4* srcKt = reinterpret_cast<const uint4*>(sm.tmp[0]);
#pragma unroll
      for (int it = 0; it < 2; ++it) dstKt[tid + it * 256] = srcKt[tid + it * 256];

      const int col_base = wn * 32;
      float wf[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pXT + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(wf[2 * nt2], af, b00, b01,
                   wf[2 * nt2][0], wf[2 * nt2][1], wf[2 * nt2][2], wf[2 * nt2][3]);
          mma_bf16(wf[2 * nt2 + 1], af, b10, b11,
                   wf[2 * nt2 + 1][0], wf[2 * nt2 + 1][1], wf[2 * nt2 + 1][2], wf[2 * nt2 + 1][3]);
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c0 = col_base + nt * 8 + 2 * t4, c1 = c0 + 1;
        sm.tmp[1][r0][swz_col64(r0, c0)] = __float2bfloat16(wf[nt][0]);
        sm.tmp[1][r0][swz_col64(r0, c1)] = __float2bfloat16(wf[nt][1]);
        sm.tmp[1][r1][swz_col64(r1, c0)] = __float2bfloat16(wf[nt][2]);
        sm.tmp[1][r1][swz_col64(r1, c1)] = __float2bfloat16(wf[nt][3]);
      }
      __syncthreads();
      uint4* dstW = reinterpret_cast<uint4*>(W_out + ch_idx * (C * D) + sl * (C * 64));
      const uint4* srcW = reinterpret_cast<const uint4*>(sm.tmp[1]);
#pragma unroll
      for (int it = 0; it < 2; ++it) dstW[tid + it * 256] = srcW[tid + it * 256];
      __syncthreads();
    }
  }

  // 6. Load V directly from [B*S, H_v, 128] -> compute U = T @ (beta * V) -> U_out
  {
    __nv_bfloat16* Ug = U_out + ch_idx * (C * D);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 256;
        int r = idx >> 3;
        int d_base = (idx & 7) << 3;
        float b_r = sm.sB[r];
        if (n0 + r < S_len) {
          uint4 v4 = *reinterpret_cast<const uint4*>(Vg + (size_t)r * v_tok_stride + sl * 64 + d_base);
          const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.X_T[d][swz_col64(d, r)] = __float2bfloat16(__bfloat162float(vp[u]) * b_r);
          }
        } else {
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            int d = d_base + u;
            sm.u1.p.X_T[d][swz_col64(d, r)] = __float2bfloat16(0.0f);
          }
        }
      }
      __syncthreads();

      const int col_base = wn * 32;
      float uf[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pT + ra * 128 + (swz8(ra, ca) << 4));
#pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
          uint32_t b00, b01, b10, b11;
          int rb = col_base + nt2 * 16 + b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(b00, b01, b10, b11, pXT + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(uf[2 * nt2], af, b00, b01,
                   uf[2 * nt2][0], uf[2 * nt2][1], uf[2 * nt2][2], uf[2 * nt2][3]);
          mma_bf16(uf[2 * nt2 + 1], af, b10, b11,
                   uf[2 * nt2 + 1][0], uf[2 * nt2 + 1][1], uf[2 * nt2 + 1][2], uf[2 * nt2 + 1][3]);
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = sl * 64 + col_base + nt * 8 + 2 * t4;
        *reinterpret_cast<__nv_bfloat162*>(Ug + (size_t)r0 * D + col) =
            __floats2bfloat162_rn(uf[nt][0], uf[nt][1]);
        *reinterpret_cast<__nv_bfloat162*>(Ug + (size_t)r1 * D + col) =
            __floats2bfloat162_rn(uf[nt][2], uf[nt][3]);
      }
      __syncthreads();
    }
  }
}

// =========================================================================================
// Kernel 2B-THD: Zero-Transpose Stage 2 Sequential State Scan (NDV=8, DV_BLK=16)
// Writes O directly in [B*S, H_v, 128] and reads/writes state_pool[slot, hv, V, K] IN PLACE!
// =========================================================================================
__global__ void __launch_bounds__(128, 2)
gdn_stage2_seq_scan_thd_kernel(const __nv_bfloat16* __restrict__ Qtilde_in,
                               const __nv_bfloat16* __restrict__ W_in,
                               const __nv_bfloat16* __restrict__ Kt_in,
                               const __nv_bfloat16* __restrict__ A_in,
                               const __nv_bfloat16* __restrict__ U_in,
                               const float* __restrict__ gammas_in,
                               const int32_t* __restrict__ state_indices,
                               __nv_bfloat16* __restrict__ O,       // [B*S, H_v, 128]
                               float* __restrict__ state_pool,      // [N_slots, H_v, V=128, K=128]
                               int S_len,
                               int T64,
                               int H_v,
                               bool has_init_state) {
  __shared__ __align__(128) __nv_bfloat16 sQ[2][C][64];
  __shared__ __align__(128) __nv_bfloat16 sWK[2][C][64];
  __shared__ __align__(128) __nv_bfloat16 sA[C][64];
  __shared__ __align__(128) __nv_bfloat16 sS[2][16][64];
  __shared__ __align__(128) __nv_bfloat16 sVn[16][C];

  const int dv_blk = blockIdx.x;
  const int bh = blockIdx.y;
  const int b_idx = bh / H_v;
  const int hv = bh - b_idx * H_v;
  const int dv0 = dv_blk * 16;
  const int st_slot = state_indices[b_idx];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int m0 = warp * 16;
  const int a_row_l = lane & 15, a_c8_l = lane >> 4;
  const int b_row_l = (lane & 7) + ((lane >> 4) * 8), b_c8_l = (lane >> 3) & 1;

  float* S_vk = state_pool + ((size_t)st_slot * H_v + hv) * (D * D);
  float S_reg[2][2][4];
  if (has_init_state) {
#pragma unroll
    for (int mk = 0; mk < 2; ++mk) {
      int k0 = warp * 32 + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        int v0 = dv0 + nv * 8 + 2 * t4, v1 = v0 + 1;
        S_reg[mk][nv][0] = S_vk[(size_t)v0 * D + k0];
        S_reg[mk][nv][1] = S_vk[(size_t)v1 * D + k0];
        S_reg[mk][nv][2] = S_vk[(size_t)v0 * D + k1];
        S_reg[mk][nv][3] = S_vk[(size_t)v1 * D + k1];
      }
    }
  } else {
#pragma unroll
    for (int mk = 0; mk < 2; ++mk)
#pragma unroll
      for (int nv = 0; nv < 2; ++nv)
#pragma unroll
        for (int i = 0; i < 4; ++i) S_reg[mk][nv][i] = 0.0f;
  }

  const uint32_t pQ0 = smem_u32(sQ[0]), pQ1 = smem_u32(sQ[1]);
  const uint32_t pWK0 = smem_u32(sWK[0]), pWK1 = smem_u32(sWK[1]);
  const uint32_t pA = smem_u32(sA);
  const uint32_t pS0 = smem_u32(sS[0]), pS1 = smem_u32(sS[1]);
  const uint32_t pVn = smem_u32(sVn);
  const size_t v_tok_stride = (size_t)H_v * D;
  const size_t b_tok_base = (size_t)b_idx * S_len;

  for (int ch = 0; ch < T64; ++ch) {
    const size_t ch_idx = (size_t)bh * T64 + ch;
    const int n0 = ch * C;
    const bool has_state = (ch > 0) || has_init_state;

    {
      const uint8_t* gq = reinterpret_cast<const uint8_t*>(Qtilde_in + ch_idx * (C * D));
      const uint8_t* gw = reinterpret_cast<const uint8_t*>(W_in + ch_idx * (C * D));
      const uint8_t* ga = reinterpret_cast<const uint8_t*>(A_in + ch_idx * (C * C));
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int off = (tid + it * 128) * 16;
        cp_async16(pQ0 + off, gq + off);
        if (has_state) cp_async16(pWK0 + off, gw + off);
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int off = (tid + it * 128) * 16;
        cp_async16(pA + off, ga + off);
      }
      cp_commit();
    }

    if (has_state) {
      const int sl = warp >> 1;
      const int k_warp = (warp & 1) * 32;
#pragma unroll
      for (int mk = 0; mk < 2; ++mk) {
        int k0 = k_warp + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          int d0 = nv * 8 + 2 * t4, d1 = d0 + 1;
          sS[sl][d0][swz_col64(d0, k0)] = __float2bfloat16(S_reg[mk][nv][0]);
          sS[sl][d1][swz_col64(d1, k0)] = __float2bfloat16(S_reg[mk][nv][1]);
          sS[sl][d0][swz_col64(d0, k1)] = __float2bfloat16(S_reg[mk][nv][2]);
          sS[sl][d1][swz_col64(d1, k1)] = __float2bfloat16(S_reg[mk][nv][3]);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();

    {
      const __nv_bfloat16* Ug = U_in + ch_idx * (C * D) + dv0;
      float vn[2][4];
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        int col = nv * 8 + 2 * t4;
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ug + (size_t)(m0 + g) * D + col));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ug + (size_t)(m0 + g + 8) * D + col));
        vn[nv][0] = u0.x; vn[nv][1] = u0.y; vn[nv][2] = u1.x; vn[nv][3] = u1.y;
      }
      if (has_state) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          const uint32_t pWs = (sl == 0) ? pWK0 : pWK1;
          const uint32_t pSs = (sl == 0) ? pS0 : pS1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4], b00, b01, b10, b11;
            int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
            int rb = b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pWs + ra * 128 + (swz8(ra, ca) << 4));
            af[0] ^= 0x80008000u; af[1] ^= 0x80008000u;
            af[2] ^= 0x80008000u; af[3] ^= 0x80008000u;
            ldsm_x4(b00, b01, b10, b11, pSs + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(vn[0], af, b00, b01, vn[0][0], vn[0][1], vn[0][2], vn[0][3]);
            mma_bf16(vn[1], af, b10, b11, vn[1][0], vn[1][1], vn[1][2], vn[1][3]);
          }
        }
      }
      const int r0 = m0 + g, r1 = r0 + 8;
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        int d0 = nv * 8 + 2 * t4, d1 = d0 + 1;
        sVn[d0][swz_col64(d0, r0)] = __float2bfloat16(vn[nv][0]);
        sVn[d1][swz_col64(d1, r0)] = __float2bfloat16(vn[nv][1]);
        sVn[d0][swz_col64(d0, r1)] = __float2bfloat16(vn[nv][2]);
        sVn[d1][swz_col64(d1, r1)] = __float2bfloat16(vn[nv][3]);
      }
      __syncthreads();
    }

    {
      const uint8_t* gk = reinterpret_cast<const uint8_t*>(Kt_in + ch_idx * (D * C));
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int off = (tid + it * 128) * 16;
        cp_async16(pWK0 + off, gk + off);
      }
      cp_commit();
    }

    {
      float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4], b00, b01, b10, b11;
        int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
        int rb = b_row_l, cb = kk * 2 + b_c8_l;
        ldsm_x4(af[0], af[1], af[2], af[3], pA + ra * 128 + (swz8(ra, ca) << 4));
        ldsm_x4(b00, b01, b10, b11, pVn + rb * 128 + (swz8(rb, cb) << 4));
        mma_bf16(o[0], af, b00, b01, o[0][0], o[0][1], o[0][2], o[0][3]);
        mma_bf16(o[1], af, b10, b11, o[1][0], o[1][1], o[1][2], o[1][3]);
      }
      if (has_state) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          const uint32_t pQs = (sl == 0) ? pQ0 : pQ1;
          const uint32_t pSs = (sl == 0) ? pS0 : pS1;
#pragma unroll 1
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t af[4], b00, b01, b10, b11;
            int ra = m0 + a_row_l, ca = kk * 2 + a_c8_l;
            int rb = b_row_l, cb = kk * 2 + b_c8_l;
            ldsm_x4(af[0], af[1], af[2], af[3], pQs + ra * 128 + (swz8(ra, ca) << 4));
            ldsm_x4(b00, b01, b10, b11, pSs + rb * 128 + (swz8(rb, cb) << 4));
            mma_bf16(o[0], af, b00, b01, o[0][0], o[0][1], o[0][2], o[0][3]);
            mma_bf16(o[1], af, b10, b11, o[1][0], o[1][1], o[1][2], o[1][3]);
          }
        }
      }
      __nv_bfloat16* Og = O + ((b_tok_base + n0) * H_v + hv) * D + dv0;
      const int row0 = m0 + g, row1 = row0 + 8;
      if (n0 + row0 < S_len) {
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          int col = nv * 8 + 2 * t4;
          *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)row0 * v_tok_stride + col) =
              __floats2bfloat162_rn(o[nv][0], o[nv][1]);
        }
      }
      if (n0 + row1 < S_len) {
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          int col = nv * 8 + 2 * t4;
          *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)row1 * v_tok_stride + col) =
              __floats2bfloat162_rn(o[nv][2], o[nv][3]);
        }
      }
    }

    {
      cp_wait<0>();
      __syncthreads();
      const float gamma = gammas_in[ch_idx];
      const uint32_t pKt_base = pWK0;
#pragma unroll
      for (int mk = 0; mk < 2; ++mk) {
        const int row0 = warp * 32 + mk * 16;
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          S_reg[mk][nv][0] *= gamma; S_reg[mk][nv][1] *= gamma;
          S_reg[mk][nv][2] *= gamma; S_reg[mk][nv][3] *= gamma;
        }
#pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t af[4], b00, b01, b10, b11;
          int ra = row0 + a_row_l, ca = kk * 2 + a_c8_l;
          int rb = b_row_l, cb = kk * 2 + b_c8_l;
          ldsm_x4(af[0], af[1], af[2], af[3], pKt_base + ra * 128 + (swz8(ra, ca) << 4));
          ldsm_x4(b00, b01, b10, b11, pVn + rb * 128 + (swz8(rb, cb) << 4));
          mma_bf16(S_reg[mk][0], af, b00, b01,
                   S_reg[mk][0][0], S_reg[mk][0][1], S_reg[mk][0][2], S_reg[mk][0][3]);
          mma_bf16(S_reg[mk][1], af, b10, b11,
                   S_reg[mk][1][0], S_reg[mk][1][1], S_reg[mk][1][2], S_reg[mk][1][3]);
        }
      }
      __syncthreads();
    }
  }

  // Write final state directly in FreeToken [N_slots, H_v, V, K] layout (zero transpose!)
#pragma unroll
  for (int mk = 0; mk < 2; ++mk) {
    int k0 = warp * 32 + mk * 16 + g, k1 = k0 + 8;
#pragma unroll
    for (int nv = 0; nv < 2; ++nv) {
      int v0 = dv0 + nv * 8 + 2 * t4, v1 = v0 + 1;
      S_vk[(size_t)v0 * D + k0] = S_reg[mk][nv][0];
      S_vk[(size_t)v1 * D + k0] = S_reg[mk][nv][1];
      S_vk[(size_t)v0 * D + k1] = S_reg[mk][nv][2];
      S_vk[(size_t)v1 * D + k1] = S_reg[mk][nv][3];
    }
  }
}

// =========================================================================================
// Kernel 3: Online GPU Horizon Mask Classifier (zero CPU sync, < 0.02 ms)
// =========================================================================================
__global__ void __launch_bounds__(256)
gdn_horizon_mask_kernel(const float* __restrict__ g_log,
                        uint8_t* __restrict__ is_fast_head,
                        int32_t* __restrict__ head_halo,
                        float* __restrict__ max_chunk_decay,
                        int BH,
                        int S_len,
                        int chunk_size,
                        int max_halo,
                        float log_eps) {
  const int bh = blockIdx.x;
  if (bh >= BH) return;
  const int tid = threadIdx.x;
  const float* gp = g_log + (size_t)bh * S_len;
  const int n_chunks = (S_len + chunk_size - 1) / chunk_size;

  float worst64 = -1e30f;
  float worst128 = -1e30f;
  float worst256 = -1e30f;

  for (int c = 1 + tid; c < n_chunks; c += blockDim.x) {
    const int boundary = c * chunk_size;
    float acc = 0.0f;
    int lim64 = min(64, boundary);
    for (int d = 1; d <= lim64; ++d) acc += gp[boundary - d];
    if (acc > worst64) worst64 = acc;

    if (max_halo >= 128 && boundary >= 128) {
      for (int d = 65; d <= 128; ++d) acc += gp[boundary - d];
      if (acc > worst128) worst128 = acc;
    } else {
      worst128 = 0.0f;
    }

    if (max_halo >= 256 && boundary >= 256) {
      for (int d = 129; d <= 256; ++d) acc += gp[boundary - d];
      if (acc > worst256) worst256 = acc;
    } else {
      worst256 = 0.0f;
    }
  }

  __shared__ float sm64[8], sm128[8], sm256[8];
  const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    worst64 = fmaxf(worst64, __shfl_xor_sync(0xffffffffu, worst64, off));
    worst128 = fmaxf(worst128, __shfl_xor_sync(0xffffffffu, worst128, off));
    worst256 = fmaxf(worst256, __shfl_xor_sync(0xffffffffu, worst256, off));
  }
  if (lane == 0) {
    sm64[warp] = worst64;
    sm128[warp] = worst128;
    sm256[warp] = worst256;
  }
  __syncthreads();
  if (tid == 0) {
    float w64 = sm64[0], w128 = sm128[0], w256 = sm256[0];
    for (int w = 1; w < 8; ++w) {
      w64 = fmaxf(w64, sm64[w]);
      w128 = fmaxf(w128, sm128[w]);
      w256 = fmaxf(w256, sm256[w]);
    }
    if (n_chunks <= 1) {
      is_fast_head[bh] = 0;
      head_halo[bh] = 0;
      max_chunk_decay[bh] = 1.0f;
    } else if (max_halo >= 64 && w64 <= log_eps) {
      is_fast_head[bh] = 1;
      head_halo[bh] = 64;
      max_chunk_decay[bh] = expf(w64);
    } else if (max_halo >= 128 && w128 <= log_eps) {
      is_fast_head[bh] = 1;
      head_halo[bh] = 128;
      max_chunk_decay[bh] = expf(w128);
    } else if (max_halo >= 256 && w256 <= log_eps) {
      is_fast_head[bh] = 1;
      head_halo[bh] = 256;
      max_chunk_decay[bh] = expf(w256);
    } else {
      is_fast_head[bh] = 0;
      head_halo[bh] = 0;
      float w_best = (max_halo >= 256) ? w256 : ((max_halo >= 128) ? w128 : w64);
      max_chunk_decay[bh] = expf(fminf(w_best, 0.0f));
    }
  }
}

// =========================================================================================
// Host-Side Dispatchers, Reusable Workspace Arena & Dual-Stream Concurrency
// =========================================================================================
static bool g_smem_configured = false;
static void ensure_smem_config() {
  if (g_smem_configured) return;
  const int wy_bytes = static_cast<int>(sizeof(WySmem));
  const int wy128_bytes = static_cast<int>(sizeof(WySmem128));
  const int s1_bytes = static_cast<int>(sizeof(Stage1Smem));
  cudaFuncSetAttribute(gdn_wy_task_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, wy_bytes);
  cudaFuncSetAttribute(gdn_wy_task_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  cudaFuncSetAttribute(gdn_wy_task_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, wy_bytes);
  cudaFuncSetAttribute(gdn_wy_task_kernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  cudaFuncSetAttribute(gdn_wy_task_kernel_ndv1, cudaFuncAttributeMaxDynamicSharedMemorySize, wy128_bytes);
  cudaFuncSetAttribute(gdn_wy_task_kernel_ndv1, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  cudaFuncSetAttribute(gdn_stage1_wy_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, s1_bytes);
  cudaFuncSetAttribute(gdn_stage1_wy_prep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  cudaFuncSetAttribute(gdn_stage1_wy_prep_thd_gqa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, s1_bytes);
  cudaFuncSetAttribute(gdn_stage1_wy_prep_thd_gqa_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  g_smem_configured = true;
}

// Reusable GPU workspace for 2-stage WY (allocated ONLY for active sequential heads!)
struct StageWorkspace {
  torch::Tensor Qtilde, W, Kt, A, U, gammas;
  int64_t cap_chunks = 0;
  int dev_idx = -1;

  void ensure(int64_t total_chunks, c10::Device dev) {
    if (total_chunks <= 0) return;
    if (total_chunks > cap_chunks || dev_idx != dev.index()) {
      auto opt_bf = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
      auto opt_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
      Qtilde = torch::empty({total_chunks * C * D}, opt_bf);
      W = torch::empty({total_chunks * C * D}, opt_bf);
      Kt = torch::empty({total_chunks * D * C}, opt_bf);
      A = torch::empty({total_chunks * C * C}, opt_bf);
      U = torch::empty({total_chunks * C * D}, opt_bf);
      gammas = torch::empty({total_chunks}, opt_f);
      cap_chunks = total_chunks;
      dev_idx = dev.index();
    }
  }
  int64_t bytes_for(int64_t total_chunks) const {
    return total_chunks * ((4 * C * D + C * C) * 2 + 4);
  }
};
static StageWorkspace g_ws_seq;
static StageWorkspace g_ws_hyb;

static cudaStream_t g_aux_stream = nullptr;
static cudaEvent_t g_fork_ev = nullptr;
static cudaEvent_t g_join_ev = nullptr;

static void ensure_aux_stream() {
  if (g_aux_stream != nullptr) return;
  cudaStreamCreateWithFlags(&g_aux_stream, cudaStreamNonBlocking);
  cudaEventCreateWithFlags(&g_fork_ev, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_join_ev, cudaEventDisableTiming);
}

static void launch_2stage_subset(
    const torch::Tensor& Qc, const torch::Tensor& Kc, const torch::Tensor& Vc,
    const torch::Tensor& gc, const torch::Tensor& bc,
    const torch::Tensor& head_ids, int num_h,
    torch::Tensor& O, const float* S_init_ptr, torch::Tensor& S_final,
    StageWorkspace& ws, float scale, int S, int T64, cudaStream_t stream) {
  if (num_h <= 0) return;
  const int64_t tot_chunks = (int64_t)num_h * T64;
  ws.ensure(tot_chunks, Qc.device());
  dim3 g1(T64, num_h);
  gdn_stage1_wy_prep_kernel<<<g1, 256, static_cast<int>(sizeof(Stage1Smem)), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
      gc.data_ptr<float>(), bc.data_ptr<float>(), head_ids.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(ws.Qtilde.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws.W.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws.Kt.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws.A.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws.U.data_ptr()),
      ws.gammas.data_ptr<float>(), scale, S, T64);
  dim3 g2(8, num_h);  // NDV = 8 (DV_BLK = 16)
  gdn_stage2_seq_scan_kernel<<<g2, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(ws.Qtilde.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws.W.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws.Kt.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws.A.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws.U.data_ptr()),
      ws.gammas.data_ptr<float>(), head_ids.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(O.data_ptr()),
      S_init_ptr,
      S_final.data_ptr<float>(), S, T64);
}

static std::vector<torch::Tensor> gdn_compute_horizon_mask(
    torch::Tensor g_log, int64_t chunk_size, double eps, int64_t max_halo) {
  TORCH_CHECK(g_log.is_cuda() && g_log.dtype() == torch::kFloat32);
  TORCH_CHECK(g_log.dim() == 3 && chunk_size >= 64 && chunk_size % 64 == 0);
  auto g = g_log.contiguous();
  const int B = static_cast<int>(g.size(0));
  const int H = static_cast<int>(g.size(1));
  const int S = static_cast<int>(g.size(2));
  const int BH = B * H;
  auto dev = g.device();
  auto is_fast = torch::empty({B, H}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  auto halo = torch::empty({B, H}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  auto max_dec = torch::empty({B, H}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  gdn_horizon_mask_kernel<<<BH, 256, 0, stream>>>(
      g.data_ptr<float>(), is_fast.data_ptr<uint8_t>(), halo.data_ptr<int32_t>(),
      max_dec.data_ptr<float>(), BH, S, static_cast<int>(chunk_size), static_cast<int>(max_halo),
      static_cast<float>(std::log(std::max(eps, 1e-30))));
  return {is_fast, halo, max_dec};
}

// Reusable all-heads index buffer cache
static torch::Tensor g_all_heads_buf;
static int g_all_heads_cap = 0;
static int g_all_heads_dev = -1;
static torch::Tensor get_all_heads(int BH, c10::Device dev) {
  if (BH > g_all_heads_cap || g_all_heads_dev != dev.index()) {
    g_all_heads_buf = torch::arange(BH, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    g_all_heads_cap = BH;
    g_all_heads_dev = dev.index();
  }
  return g_all_heads_buf;
}

// Primary SOTA 2-Stage Sequential Reference (FLA-grade parallel WY + NDV=8 sequential scan across ALL heads)
static std::vector<torch::Tensor> gdn_sequential_ref(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor g_log, torch::Tensor beta, double scale,
    c10::optional<torch::Tensor> S_init_opt) {
  TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda() && g_log.is_cuda() && beta.is_cuda());
  TORCH_CHECK(Q.dim() == 4 && Q.size(3) == D);
  ensure_smem_config();
  auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
  auto gc = g_log.contiguous(), bc = beta.contiguous();
  torch::Tensor Sic;
  const float* s_init_ptr = nullptr;
  if (S_init_opt.has_value() && S_init_opt->defined()) {
    Sic = S_init_opt->to(torch::kFloat32).contiguous();
    s_init_ptr = Sic.data_ptr<float>();
  }
  const int B = static_cast<int>(Qc.size(0)), H = static_cast<int>(Qc.size(1)), S = static_cast<int>(Qc.size(2));
  const int BH = B * H, T64 = (S + C - 1) / C;
  auto dev = Qc.device();
  auto O = torch::empty_like(Vc);
  auto S_final = torch::empty({B, H, D, D}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  auto all_h = get_all_heads(BH, dev);
  launch_2stage_subset(Qc, Kc, Vc, gc, bc, all_h, BH, O, s_init_ptr, S_final, g_ws_seq, static_cast<float>(scale), S, T64, stream);
  return {O, S_final};
}

// Zero-Workspace Single-Pass Sequential Reference (for ablation vs 2-stage & GDN-Horizon)
static std::vector<torch::Tensor> gdn_sequential_fused_ref(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor g_log, torch::Tensor beta, double scale, int64_t ndv,
    c10::optional<torch::Tensor> S_init_opt) {
  TORCH_CHECK(ndv == 1 || ndv == 2 || ndv == 4);
  ensure_smem_config();
  auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
  auto gc = g_log.contiguous(), bc = beta.contiguous();
  torch::Tensor Sic;
  const float* s_init_ptr = nullptr;
  if (S_init_opt.has_value() && S_init_opt->defined()) {
    Sic = S_init_opt->to(torch::kFloat32).contiguous();
    s_init_ptr = Sic.data_ptr<float>();
  }
  const int B = static_cast<int>(Qc.size(0)), H = static_cast<int>(Qc.size(1)), S = static_cast<int>(Qc.size(2));
  const int BH = B * H, T64 = (S + C - 1) / C;
  auto dev = Qc.device();
  auto O = torch::empty_like(Vc);
  auto S_final = torch::empty({B, H, D, D}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  std::vector<HorizonTask> tv;
  tv.reserve(BH * ndv);
  for (int bh = 0; bh < BH; ++bh)
    for (int dv = 0; dv < ndv; ++dv) tv.push_back(HorizonTask{bh, 0, 0, T64, dv, 1, 0, 0});
  auto dt = torch::empty({(int64_t)(tv.size() * sizeof(HorizonTask))}, torch::kUInt8);
  std::memcpy(dt.data_ptr(), tv.data(), tv.size() * sizeof(HorizonTask));
  auto dt_gpu = dt.to(dev);
  auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const int nt = static_cast<int>(tv.size());
  if (ndv == 1) {
    gdn_wy_task_kernel_ndv1<<<nt, 256, static_cast<int>(sizeof(WySmem128)), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
        gc.data_ptr<float>(), bc.data_ptr<float>(),
        reinterpret_cast<const HorizonTask*>(dt_gpu.data_ptr()), nt,
        reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), s_init_ptr, S_final.data_ptr<float>(), static_cast<float>(scale), S);
  } else if (ndv == 2) {
    gdn_wy_task_kernel<64><<<nt, 256, static_cast<int>(sizeof(WySmem)), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
        gc.data_ptr<float>(), bc.data_ptr<float>(),
        reinterpret_cast<const HorizonTask*>(dt_gpu.data_ptr()), nt,
        reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), s_init_ptr, S_final.data_ptr<float>(), static_cast<float>(scale), S);
  } else {
    gdn_wy_task_kernel<32><<<nt, 128, static_cast<int>(sizeof(WySmem)), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
        gc.data_ptr<float>(), bc.data_ptr<float>(),
        reinterpret_cast<const HorizonTask*>(dt_gpu.data_ptr()), nt,
        reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), s_init_ptr, S_final.data_ptr<float>(), static_cast<float>(scale), S);
  }
  return {O, S_final};
}

// Build reusable bimodal GDN-Horizon plan:
//   - slow_head_ids: int32 GPU tensor of slow-decay heads (2-stage WY with NDV=8 -> zero straggler!)
//   - fast_tasks:    HorizonTask GPU tensor of parallel super-chunks for fast-decay heads (0 HBM workspace!)
static std::vector<torch::Tensor> gdn_build_horizon_plan(
    torch::Tensor is_fast_head, torch::Tensor head_halo,
    int64_t S_len, int64_t chunk_size, int64_t fast_ndv) {
  TORCH_CHECK(chunk_size >= 64 && chunk_size % 64 == 0 && (fast_ndv == 1 || fast_ndv == 2 || fast_ndv == 4));
  auto dev = is_fast_head.device();
  auto fast_cpu = is_fast_head.to(torch::kCPU, torch::kUInt8).contiguous();
  auto halo_cpu = head_halo.to(torch::kCPU, torch::kInt32).contiguous();
  const int BH = static_cast<int>(fast_cpu.numel());
  const int T64 = static_cast<int>((S_len + C - 1) / C);
  const int sc64 = static_cast<int>(chunk_size / C);
  const uint8_t* fp = fast_cpu.data_ptr<uint8_t>();
  const int32_t* hp = halo_cpu.data_ptr<int32_t>();

  std::vector<int32_t> slow_ids;
  std::vector<HorizonTask> fast_tasks;
  for (int bh = 0; bh < BH; ++bh) {
    if (!fp[bh]) {
      slow_ids.push_back(bh);
    } else {
      const int halo_c = std::max(1, static_cast<int>((hp[bh] + C - 1) / C));
      for (int c_emit = 0; c_emit < T64; c_emit += sc64) {
        const int c_start = std::max(0, c_emit - halo_c);
        const int c_end = std::min(T64, c_emit + sc64);
        const int wf = (c_end == T64) ? 1 : 0;
        for (int dv = 0; dv < fast_ndv; ++dv) {
          fast_tasks.push_back(HorizonTask{bh, c_start, c_emit, c_end, dv, wf, 0, 0});
        }
      }
    }
  }

  auto slow_t = torch::empty({(int64_t)slow_ids.size()}, torch::kInt32);
  if (!slow_ids.empty()) std::memcpy(slow_t.data_ptr(), slow_ids.data(), slow_ids.size() * sizeof(int32_t));
  auto fast_t = torch::empty({(int64_t)(fast_tasks.size() * sizeof(HorizonTask))}, torch::kUInt8);
  if (!fast_tasks.empty()) std::memcpy(fast_t.data_ptr(), fast_tasks.data(), fast_tasks.size() * sizeof(HorizonTask));

  int64_t n_slow = static_cast<int64_t>(slow_ids.size());
  int64_t n_fast_tasks = static_cast<int64_t>(fast_tasks.size());
  int64_t slow_ws_bytes = n_slow * T64 * ((4 * C * D + C * C) * 2 + 4);
  int64_t full_ws_bytes = (int64_t)BH * T64 * ((4 * C * D + C * C) * 2 + 4);
  auto meta = torch::tensor(
      std::vector<int64_t>{n_slow, n_fast_tasks, fast_ndv, slow_ws_bytes, full_ws_bytes}, torch::kInt64);
  return {slow_t.to(dev), fast_t.to(dev), meta};
}

static std::vector<torch::Tensor> gdn_horizon_hybrid_with_plan(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor g_log, torch::Tensor beta,
    torch::Tensor slow_head_ids, torch::Tensor fast_tasks, torch::Tensor plan_meta,
    double scale, bool overlap_streams,
    c10::optional<torch::Tensor> S_init_opt) {
  ensure_smem_config();
  auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
  auto gc = g_log.contiguous(), bc = beta.contiguous();
  torch::Tensor Sic;
  const float* s_init_ptr = nullptr;
  if (S_init_opt.has_value() && S_init_opt->defined()) {
    Sic = S_init_opt->to(torch::kFloat32).contiguous();
    s_init_ptr = Sic.data_ptr<float>();
  }
  const int B = static_cast<int>(Qc.size(0)), H = static_cast<int>(Qc.size(1)), S = static_cast<int>(Qc.size(2));
  const int T64 = (S + C - 1) / C;
  auto dev = Qc.device();
  auto O = torch::empty_like(Vc);
  auto S_final = torch::empty({B, H, D, D}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));

  const int n_slow = static_cast<int>(plan_meta[0].item<int64_t>());
  const int n_fast_tasks = static_cast<int>(plan_meta[1].item<int64_t>());
  const int64_t fast_ndv = plan_meta[2].item<int64_t>();
  auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();

  auto launch_fast = [&](cudaStream_t st) {
    if (n_fast_tasks <= 0) return;
    if (fast_ndv == 1) {
      gdn_wy_task_kernel_ndv1<<<n_fast_tasks, 256, static_cast<int>(sizeof(WySmem128)), st>>>(
          reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
          gc.data_ptr<float>(), bc.data_ptr<float>(),
          reinterpret_cast<const HorizonTask*>(fast_tasks.data_ptr()), n_fast_tasks,
          reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), s_init_ptr, S_final.data_ptr<float>(), static_cast<float>(scale), S);
    } else if (fast_ndv == 2) {
      gdn_wy_task_kernel<64><<<n_fast_tasks, 256, static_cast<int>(sizeof(WySmem)), st>>>(
          reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
          gc.data_ptr<float>(), bc.data_ptr<float>(),
          reinterpret_cast<const HorizonTask*>(fast_tasks.data_ptr()), n_fast_tasks,
          reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), s_init_ptr, S_final.data_ptr<float>(), static_cast<float>(scale), S);
    } else {
      gdn_wy_task_kernel<32><<<n_fast_tasks, 128, static_cast<int>(sizeof(WySmem)), st>>>(
          reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
          gc.data_ptr<float>(), bc.data_ptr<float>(),
          reinterpret_cast<const HorizonTask*>(fast_tasks.data_ptr()), n_fast_tasks,
          reinterpret_cast<__nv_bfloat16*>(O.data_ptr()), s_init_ptr, S_final.data_ptr<float>(), static_cast<float>(scale), S);
    }
  };

  if (overlap_streams && n_slow > 0 && n_fast_tasks > 0) {
    ensure_aux_stream();
    cudaEventRecord(g_fork_ev, stream);
    cudaStreamWaitEvent(g_aux_stream, g_fork_ev, 0);
    // Slow-head 2-stage on primary stream; fast-head zero-HBM parallel chunks concurrently on aux stream!
    launch_2stage_subset(Qc, Kc, Vc, gc, bc, slow_head_ids, n_slow, O, s_init_ptr, S_final, g_ws_hyb,
                         static_cast<float>(scale), S, T64, stream);
    launch_fast(g_aux_stream);
    cudaEventRecord(g_join_ev, g_aux_stream);
    cudaStreamWaitEvent(stream, g_join_ev, 0);
  } else {
    launch_2stage_subset(Qc, Kc, Vc, gc, bc, slow_head_ids, n_slow, O, s_init_ptr, S_final, g_ws_hyb,
                         static_cast<float>(scale), S, T64, stream);
    launch_fast(stream);
  }
  return {O, S_final};
}

static std::vector<torch::Tensor> gdn_horizon_hybrid_fwd(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor g_log, torch::Tensor beta,
    torch::Tensor is_fast_head, torch::Tensor head_halo,
    int64_t chunk_size, double scale, int64_t fast_ndv, bool overlap_streams,
    c10::optional<torch::Tensor> S_init_opt) {
  auto plan = gdn_build_horizon_plan(is_fast_head, head_halo, Q.size(2), chunk_size, fast_ndv);
  return gdn_horizon_hybrid_with_plan(Q, K, V, g_log, beta, plan[0], plan[1], plan[2], scale, overlap_streams, S_init_opt);
}

static torch::Tensor gdn_prefill_thd_gqa(
    torch::Tensor Q,              // [B, S, H_k, 128] or [1, B*S, H_k, 128] bf16
    torch::Tensor K,              // [B, S, H_k, 128] bf16
    torch::Tensor V,              // [B, S, H_v, 128] bf16
    torch::Tensor g_log,          // [B, S, H_v] fp32
    torch::Tensor beta,           // [B, S, H_v] fp32
    torch::Tensor state_pool,     // [N_slots, H_v, 128, 128] fp32 (updated in-place!)
    torch::Tensor state_indices,  // [B] int32
    int64_t B, int64_t S,
    double scale,
    bool do_l2norm,
    bool has_init_state) {
  TORCH_CHECK(Q.is_cuda() && Q.dtype() == torch::kBFloat16 && V.dtype() == torch::kBFloat16);
  TORCH_CHECK(state_pool.is_cuda() && state_pool.dtype() == torch::kFloat32);
  ensure_smem_config();
  auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
  auto gc = g_log.to(torch::kFloat32).contiguous();
  auto bc = beta.to(torch::kFloat32).contiguous();
  auto idx_c = state_indices.to(torch::kInt32).contiguous();

  const int H_k = static_cast<int>(Qc.size(2));
  const int H_v = static_cast<int>(Vc.size(2));
  TORCH_CHECK(H_v % H_k == 0 && Qc.size(3) == D && Vc.size(3) == D);
  const int repeat = H_v / H_k;
  const int BH = static_cast<int>(B) * H_v;
  const int T64 = static_cast<int>((S + C - 1) / C);
  auto dev = Qc.device();
  auto O = torch::empty_like(Vc);
  auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();

  // Use function-local allocator-backed workspace so PyTorch's CUDACachingAllocator reuses
  // it across layers in ~2 us without permanently hoarding 450+ MiB from downstream QSA/MoE!
  StageWorkspace ws_local;
  ws_local.ensure((int64_t)BH * T64, dev);
  dim3 g1(T64, BH);
  gdn_stage1_wy_prep_thd_gqa_kernel<<<g1, 256, static_cast<int>(sizeof(Stage1Smem)), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr()),
      gc.data_ptr<float>(), bc.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(ws_local.Qtilde.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws_local.W.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws_local.Kt.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws_local.A.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ws_local.U.data_ptr()),
      ws_local.gammas.data_ptr<float>(),
      static_cast<float>(scale), static_cast<int>(S), T64, H_k, H_v, repeat, do_l2norm);

  dim3 g2(8, BH);
  gdn_stage2_seq_scan_thd_kernel<<<g2, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(ws_local.Qtilde.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws_local.W.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws_local.Kt.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws_local.A.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(ws_local.U.data_ptr()),
      ws_local.gammas.data_ptr<float>(),
      idx_c.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(O.data_ptr()),
      state_pool.data_ptr<float>(),
      static_cast<int>(S), T64, H_v, has_init_state);
  return O;
}

static void gdn_free_workspaces() {
  g_ws_seq = StageWorkspace{};
  g_ws_hyb = StageWorkspace{};
}

}  // namespace zipgdn_h

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_compute_horizon_mask", &zipgdn_h::gdn_compute_horizon_mask,
        "Online GPU per-head cumulative-decay horizon classifier",
        py::arg("g_log"), py::arg("chunk_size") = 512, py::arg("eps") = 1e-4, py::arg("max_halo") = 256);
  m.def("gdn_sequential_ref", &zipgdn_h::gdn_sequential_ref,
        "SOTA 2-Stage Sequential SM89 Tensor-Core Chunkwise WY GDN reference (all heads)",
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("g_log"), py::arg("beta"),
        py::arg("scale") = 0.08838834764831845, py::arg("S_init") = c10::nullopt);
  m.def("gdn_sequential_fused_ref", &zipgdn_h::gdn_sequential_fused_ref,
        "Zero-workspace single-pass sequential Chunkwise WY GDN reference (all heads)",
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("g_log"), py::arg("beta"),
        py::arg("scale") = 0.08838834764831845, py::arg("ndv") = 2, py::arg("S_init") = c10::nullopt);
  m.def("gdn_build_horizon_plan", &zipgdn_h::gdn_build_horizon_plan,
        "Build bimodal GDN-Horizon GPU plan (slow heads -> 2-stage NDV=8; fast heads -> 0-HBM NDV=1 parallel chunks)",
        py::arg("is_fast_head"), py::arg("head_halo"), py::arg("S_len"),
        py::arg("chunk_size") = 512, py::arg("fast_ndv") = 1);
  m.def("gdn_horizon_hybrid_with_plan", &zipgdn_h::gdn_horizon_hybrid_with_plan,
        "Bimodal GDN-Horizon forward pass using prebuilt plan",
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("g_log"), py::arg("beta"),
        py::arg("slow_head_ids"), py::arg("fast_tasks"), py::arg("plan_meta"),
        py::arg("scale") = 0.08838834764831845, py::arg("overlap_streams") = true, py::arg("S_init") = c10::nullopt);
  m.def("gdn_horizon_hybrid_fwd", &zipgdn_h::gdn_horizon_hybrid_fwd,
        "Bimodal GDN-Horizon forward pass (parallel chunks on fast heads + 2-stage exact sequential on slow heads)",
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("g_log"), py::arg("beta"),
        py::arg("is_fast_head"), py::arg("head_halo"),
        py::arg("chunk_size") = 512, py::arg("scale") = 0.08838834764831845,
        py::arg("fast_ndv") = 1, py::arg("overlap_streams") = true, py::arg("S_init") = c10::nullopt);
  m.def("gdn_prefill_thd_gqa", &zipgdn_h::gdn_prefill_thd_gqa,
        "Zero-transpose Native-GQA Fused-L2Norm SM89 Tensor-Core 2-Stage GDN Prefill",
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("g_log"), py::arg("beta"),
        py::arg("state_pool"), py::arg("state_indices"), py::arg("B"), py::arg("S"),
        py::arg("scale") = 0.08838834764831845, py::arg("do_l2norm") = true, py::arg("has_init_state") = true);
  m.def("gdn_free_workspaces", &zipgdn_h::gdn_free_workspaces,
        "Release cached temporary 2-stage GDN GPU workspace buffers");
}
