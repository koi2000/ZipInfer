// ZipTC-FastPerRow GEMM Engine v2 (SM89 / RTX 4090):
// Zero-Spill, Single-Sync-Per-Tile, Pure Zero-Inner-Rescale 128x256 INT8->INT32 Tensor Core
// + Single-Epilogue Per-Row/Per-Channel FP32 Rescale + In-Register BF16 Top-K Outlier Compensation!
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

namespace zfpr {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int CH>
__device__ __forceinline__ int swz(int r, int c) {
  if constexpr (CH == 4) return c ^ ((r >> 1) & 3);
  else return c ^ (r & 7);
}

__device__ __forceinline__ void swizzle_cta8(int grid_m, int grid_n, int& bm, int& bn) {
  const int lin = blockIdx.y * grid_n + blockIdx.x;
  const int grp_sz = grid_n << 3;
  const int grp = lin / grp_sz;
  const int m0 = grp << 3;
  const int rem = lin - grp * grp_sz;
  if (m0 + 8 <= grid_m) {
    bm = m0 + (rem & 7);
    bn = rem >> 3;
  } else {
    const int span = grid_m - m0;
    bm = m0 + (rem % span);
    bn = rem / span;
  }
}

// =============================================================================
// 1. Zero-Spill Single-Sync 128x256 INT8 GEMM (KT in {64, 128}, STAGES in {2, 3, 4})
// =============================================================================
template <int KT, int STAGES>
__global__ void __launch_bounds__(256, 1)
    gemm_perrow_128x256_v2(const int8_t* __restrict__ QX, const float* __restrict__ SX,
                           const int8_t* __restrict__ QW, const float* __restrict__ SW,
                           __nv_bfloat16* __restrict__ Yb, int M, int N, int K,
                           const __nv_bfloat16* __restrict__ XC, const __nv_bfloat16* __restrict__ WC, int kp) {
  constexpr int BM = 128, BN = 256, WM = 64, WN = 64;
  constexpr int NWN = BN / WN;           // 4
  constexpr int MT = WM / 16, NT = WN / 8;  // 4, 8
  constexpr int KK = KT / 32;            // 2 or 4
  constexpr int CH = KT / 16;            // 4 or 8
  constexpr int A_BYTES = BM * KT;
  constexpr int B_BYTES = BN * KT;
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int RPI = 256 / CH;          // 64 (KT=64) or 32 (KT=128)
  constexpr int IA = BM / RPI;           // 2 or 4
  constexpr int IB = BN / RPI;           // 4 or 8

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int wm = (warp / NWN) * WM, wn = (warp % NWN) * WN;

  int bm = blockIdx.y, bn = blockIdx.x;
  swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
  const int m0 = bm * BM, n0 = bn * BN;
  const int KTILES = K / KT;

  const uint32_t sbase = smem_u32(smem);
  const int cr = tid / CH, cc = tid % CH;
  const int8_t* a_base = QX + (size_t)(m0 + cr) * K + cc * 16;
  const int8_t* b_base = QW + (size_t)(n0 + cr) * K + cc * 16;
  const uint32_t a_dst0 = cr * KT + (swz<CH>(cr, cc) << 4);
  const uint32_t b_dst0 = A_BYTES + cr * KT + (swz<CH>(cr, cc) << 4);
  const int a_rows_left = M - m0 - cr;

  auto load_stage = [&](int stage, int kt) {
    const uint32_t s = sbase + stage * STAGE_BYTES;
    const int k0 = kt * KT;
#pragma unroll
    for (int it = 0; it < IA; it++) {
      const bool ok = it * RPI < a_rows_left;
      cp_async16(s + a_dst0 + it * RPI * KT, ok ? a_base + (size_t)(it * RPI) * K + k0 : QX, ok);
    }
#pragma unroll
    for (int it = 0; it < IB; it++) {
      cp_async16(s + b_dst0 + it * RPI * KT, b_base + (size_t)(it * RPI) * K + k0, true);
    }
  };

  // Single 128-reg accumulator union (reused in-place as float in epilogue -> 0 register spills!)
  union {
    int i[MT][NT][4];
    float f[MT][NT][4];
  } acc;
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int r = 0; r < 4; r++) acc.i[m][n][r] = 0;

#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    if (s < KTILES) load_stage(s, s);
    cp_commit();
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;

  int stage = 0, wstage = STAGES - 1;
  uint32_t af[2][MT][4];
  uint32_t bf[2][NT][2];

  // Wait stage 0 and prefetch kk=0
  cp_wait<STAGES - 2>();
  __syncthreads();
  uint32_t sCur = sbase;
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    int r = wm + mt * 16 + a_row_l, c = a_ch_l;
    ldsm_x4(af[0][mt][0], af[0][mt][1], af[0][mt][2], af[0][mt][3], sCur + r * KT + (swz<CH>(r, c) << 4));
  }
#pragma unroll
  for (int nt2 = 0; nt2 < NT / 2; nt2++) {
    int r = wn + nt2 * 16 + b_row_l, c = b_ch_l;
    ldsm_x4(bf[0][2 * nt2][0], bf[0][2 * nt2][1], bf[0][2 * nt2 + 1][0], bf[0][2 * nt2 + 1][1],
            sCur + A_BYTES + r * KT + (swz<CH>(r, c) << 4));
  }

  // Mainloop: ONLY ONE __syncthreads() per KT tile, STACK:0 (verified by cuobjdump)!
  for (int kt = 0; kt < KTILES; kt++) {
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      const int cur = kk & 1;
      const int nxt = cur ^ 1;
      if (kk + 1 < KK) {
        // Prefetch kk+1 from current SMEM stage while kk MMAs run!
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          int r = wm + mt * 16 + a_row_l, c = (kk + 1) * 2 + a_ch_l;
          ldsm_x4(af[nxt][mt][0], af[nxt][mt][1], af[nxt][mt][2], af[nxt][mt][3],
                  sCur + r * KT + (swz<CH>(r, c) << 4));
        }
#pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; nt2++) {
          int r = wn + nt2 * 16 + b_row_l, c = (kk + 1) * 2 + b_ch_l;
          ldsm_x4(bf[nxt][2 * nt2][0], bf[nxt][2 * nt2][1], bf[nxt][2 * nt2 + 1][0], bf[nxt][2 * nt2 + 1][1],
                  sCur + A_BYTES + r * KT + (swz<CH>(r, c) << 4));
        }
      } else {
        if constexpr (STAGES == 2) {
          __syncthreads();
        }
        int nk = kt + STAGES - 1;
        if (nk < KTILES) load_stage(wstage, nk);
        cp_commit();
        wstage = (wstage == STAGES - 1) ? 0 : wstage + 1;
        stage = (stage == STAGES - 1) ? 0 : stage + 1;
        if (kt + 1 < KTILES) {
          cp_wait<STAGES - 2>();
          __syncthreads();
          sCur = sbase + stage * STAGE_BYTES;
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
            int r = wm + mt * 16 + a_row_l, c = a_ch_l;
            ldsm_x4(af[nxt][mt][0], af[nxt][mt][1], af[nxt][mt][2], af[nxt][mt][3],
                    sCur + r * KT + (swz<CH>(r, c) << 4));
          }
#pragma unroll
          for (int nt2 = 0; nt2 < NT / 2; nt2++) {
            int r = wn + nt2 * 16 + b_row_l, c = b_ch_l;
            ldsm_x4(bf[nxt][2 * nt2][0], bf[nxt][2 * nt2][1], bf[nxt][2 * nt2 + 1][0], bf[nxt][2 * nt2 + 1][1],
                    sCur + A_BYTES + r * KT + (swz<CH>(r, c) << 4));
          }
        }
      }
      // Execute 32 back-to-back IMMA (serpentine N order for better register bank reuse!)
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const int n = (mt & 1) ? (NT - 1 - nt) : nt;
          mma_s8(acc.i[mt][n], af[cur][mt], bf[cur][n][0], bf[cur][n][1]);
        }
      }
    }
  }
  cp_wait<0>();

  // ---------------- Single Epilogue Rescale (IN-PLACE iacc -> acc.f!)
  float swv[NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    float2 s2 = *reinterpret_cast<const float2*>(SW + n0 + wn + nt * 8 + t4 * 2);
    swv[nt][0] = s2.x;
    swv[nt][1] = s2.y;
  }
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
    const float sx0 = (r0 < M) ? SX[r0] : 0.f;
    const float sx1 = (r1 < M) ? SX[r1] : 0.f;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      acc.f[mt][nt][0] = (float)acc.i[mt][nt][0] * (sx0 * swv[nt][0]);
      acc.f[mt][nt][1] = (float)acc.i[mt][nt][1] * (sx0 * swv[nt][1]);
      acc.f[mt][nt][2] = (float)acc.i[mt][nt][2] * (sx1 * swv[nt][0]);
      acc.f[mt][nt][3] = (float)acc.i[mt][nt][3] * (sx1 * swv[nt][1]);
    }
  }

  // ---------------- Optional Fused In-Register BF16 Top-K Outlier Epilogue
  if (kp > 0) {
    constexpr int KP_BLK = 32;
    constexpr int LD_KP = KP_BLK * 2 + 16;
    for (int kbase = 0; kbase < kp; kbase += KP_BLK) {
      const int kcur = min(KP_BLK, kp - kbase);
      const int cpr = kcur / 8;
      __syncthreads();
      for (int i = tid; i < (BM + BN) * cpr; i += 256) {
        int r = i / cpr, c = i % cpr;
        if (r < BM) {
          bool ok = (m0 + r) < M;
          cp_async16(sbase + r * LD_KP + c * 16,
                     ok ? (const void*)(XC + (size_t)(m0 + r) * kp + kbase + c * 8) : (const void*)XC, ok);
        } else {
          r -= BM;
          cp_async16(sbase + (BM + r) * LD_KP + c * 16, WC + (size_t)(n0 + r) * kp + kbase + c * 8, true);
        }
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();
      for (int ks = 0; ks < kcur / 16; ks++) {
        uint32_t bq[NT][2];
#pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; nt2++) {
          int r = BM + wn + nt2 * 16 + b_row_l;
          ldsm_x4(bq[2 * nt2][0], bq[2 * nt2][1], bq[2 * nt2 + 1][0], bq[2 * nt2 + 1][1],
                  sbase + r * LD_KP + (ks * 2 + b_ch_l) * 16);
        }
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          uint32_t a[4];
          int r = wm + mt * 16 + a_row_l;
          ldsm_x4(a[0], a[1], a[2], a[3], sbase + r * LD_KP + (ks * 2 + a_ch_l) * 16);
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            float* d = acc.f[mt][nt];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{%0,%1,%2,%3};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bq[nt][0]), "r"(bq[nt][1]));
          }
        }
      }
    }
  }

  // ---------------- Direct BF162 Store
#pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    const int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
    const bool ok0 = r0 < M, ok1 = r1 < M;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int c = n0 + wn + nt * 8 + t4 * 2;
      if (ok0) *reinterpret_cast<__nv_bfloat162*>(Yb + (size_t)r0 * N + c) = __floats2bfloat162_rn(acc.f[mt][nt][0], acc.f[mt][nt][1]);
      if (ok1) *reinterpret_cast<__nv_bfloat162*>(Yb + (size_t)r1 * N + c) = __floats2bfloat162_rn(acc.f[mt][nt][2], acc.f[mt][nt][3]);
    }
  }
}

// =============================================================================
// 2. Fast Pre-Pass Kernels (Per-Row Quant, Top-K Masked Quant, Weight Quant, Fused SwiGLU)
// =============================================================================
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float block_max_256(float v) {
  __shared__ float sm[8];
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  v = warp_max(v);
  if (l == 0) sm[w] = v;
  __syncthreads();
  float mv = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.f;
  mv = warp_max(mv);
  if (threadIdx.x == 0) sm[0] = mv;
  __syncthreads();
  return sm[0];
}
__device__ __forceinline__ uint2 pack_f8_to_i8(const float (&x)[8], float inv_s) {
  constexpr float MAGIC_F = 12582912.0f;
  uint32_t f[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    f[j] = __float_as_uint(fminf(fmaxf(fmaf(x[j], inv_s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
  }
  uint2 q;
  q.x = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
  q.y = __byte_perm(__byte_perm(f[4], f[5], 0x0040), __byte_perm(f[6], f[7], 0x0040), 0x5410);
  return q;
}

__global__ void __launch_bounds__(256)
    quant_perrow_plain_kernel(const uint4* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ S, int K8) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const uint4* src = X + (size_t)row * K8;
  uint2* dst = reinterpret_cast<uint2*>(Q) + (size_t)row * K8;
  if (K8 <= 1024) {
    // Single-pass register-cached path for K <= 8192 (reads HBM ONCE instead of twice!)
    uint4 reg[4];
    float mx = 0.f;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      if (c < K8) {
        uint4 v = src[c];
        reg[it] = v;
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          mx = fmaxf(mx, fabsf(__uint_as_float(w[j] << 16)));
          mx = fmaxf(mx, fabsf(__uint_as_float(w[j] & 0xFFFF0000u)));
        }
      }
    }
    mx = block_max_256(mx);
    const float scale = (mx > 1e-12f) ? (mx * (1.f / 127.f)) : 0.f;
    const float inv_s = (mx > 1e-12f) ? (127.f / mx) : 0.f;
    if (tid == 0) S[row] = scale;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      if (c < K8) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(&reg[it]);
        float x[8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          x[2 * j] = __uint_as_float(w[j] << 16);
          x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
        }
        dst[c] = pack_f8_to_i8(x, inv_s);
      }
    }
    return;
  }
  float mx = 0.f;
  for (int c = tid; c < K8; c += 256) {
    uint4 v = src[c];
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      mx = fmaxf(mx, fabsf(__uint_as_float(w[j] << 16)));
      mx = fmaxf(mx, fabsf(__uint_as_float(w[j] & 0xFFFF0000u)));
    }
  }
  mx = block_max_256(mx);
  const float scale = (mx > 1e-12f) ? (mx * (1.f / 127.f)) : 0.f;
  const float inv_s = (mx > 1e-12f) ? (127.f / mx) : 0.f;
  if (tid == 0) S[row] = scale;
  for (int c = tid; c < K8; c += 256) {
    uint4 v = src[c];
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      x[2 * j] = __uint_as_float(w[j] << 16);
      x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
    }
    dst[c] = pack_f8_to_i8(x, inv_s);
  }
}

__global__ void __launch_bounds__(256)
    col_absmax_bf16_kernel(const uint4* __restrict__ X, int32_t* __restrict__ col_max, int M, int K) {
  const int c0 = blockIdx.x * 64;
  const int tid = threadIdx.x;
  const int r_id = tid >> 3, c8 = tid & 7;
  const int splits = gridDim.y;
  const int m_start = blockIdx.y * 32 + r_id;
  const int m_step = splits * 32;
  const int K8 = K >> 3;
  uint16_t mx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int m = m_start; m < M; m += m_step) {
    uint4 v = X[(size_t)m * K8 + (c0 >> 3) + c8];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      uint16_t a = h[j] & 0x7FFFu;
      if (a > mx[j]) mx[j] = a;
    }
  }
  __shared__ uint16_t sm[32][64];
#pragma unroll
  for (int j = 0; j < 8; j++) sm[r_id][c8 * 8 + j] = mx[j];
  __syncthreads();
  if (tid < 64) {
    uint16_t bm = 0;
#pragma unroll
    for (int r = 0; r < 32; r++) {
      if (sm[r][tid] > bm) bm = sm[r][tid];
    }
    atomicMax(&col_max[c0 + tid], (int32_t)bm);
  }
}

__global__ void build_col_slot_kernel(const int64_t* __restrict__ topk_idx, int32_t* __restrict__ col_slot,
                                      int32_t* __restrict__ idx_i32, int kp) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kp) {
    int c = (int)topk_idx[i];
    col_slot[c] = i;
    idx_i32[i] = c;
  }
}

__global__ void __launch_bounds__(256)
    quant_perrow_topk_kernel(const uint4* __restrict__ X, const int32_t* __restrict__ col_slot,
                             uint16_t* __restrict__ XC, int kp,
                             int8_t* __restrict__ Q, float* __restrict__ S, int K8) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const uint4* src = X + (size_t)row * K8;
  uint2* dst = reinterpret_cast<uint2*>(Q) + (size_t)row * K8;
  uint16_t* xc_row = XC + (size_t)row * kp;

  if (K8 <= 1024) {
    // Single-pass register-cached path for K <= 8192 (reads X and col_slot ONCE from HBM!)
    uint4 reg[4];
    uint8_t mask[4];
    float mx = 0.f;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      uint8_t m = 0;
      if (c < K8) {
        uint4 v = src[c];
        reg[it] = v;
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
        const int base_col = c << 3;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          int sl = col_slot[base_col + j];
          if (sl >= 0) {
            xc_row[sl] = h[j];
            m |= (uint8_t)(1u << j);
          } else {
            float fv = __uint_as_float((uint32_t)h[j] << 16);
            mx = fmaxf(mx, fabsf(fv));
          }
        }
      }
      mask[it] = m;
    }
    mx = block_max_256(mx);
    const float scale = (mx > 1e-12f) ? (mx * (1.f / 127.f)) : 0.f;
    const float inv_s = (mx > 1e-12f) ? (127.f / mx) : 0.f;
    if (tid == 0) S[row] = scale;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      if (c < K8) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&reg[it]);
        const uint8_t m = mask[it];
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          x[j] = ((m >> j) & 1u) ? 0.f : __uint_as_float((uint32_t)h[j] << 16);
        }
        dst[c] = pack_f8_to_i8(x, inv_s);
      }
    }
    return;
  }

  float mx = 0.f;
  for (int c = tid; c < K8; c += 256) {
    uint4 v = src[c];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
    const int base_col = c << 3;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int sl = col_slot[base_col + j];
      if (sl >= 0) {
        xc_row[sl] = h[j];
      } else {
        float fv = __uint_as_float((uint32_t)h[j] << 16);
        mx = fmaxf(mx, fabsf(fv));
      }
    }
  }
  mx = block_max_256(mx);
  const float scale = (mx > 1e-12f) ? (mx * (1.f / 127.f)) : 0.f;
  const float inv_s = (mx > 1e-12f) ? (127.f / mx) : 0.f;
  if (tid == 0) S[row] = scale;

  for (int c = tid; c < K8; c += 256) {
    uint4 v = src[c];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
    const int base_col = c << 3;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      x[j] = (col_slot[base_col + j] >= 0) ? 0.f : __uint_as_float((uint32_t)h[j] << 16);
    }
    dst[c] = pack_f8_to_i8(x, inv_s);
  }
}

__global__ void __launch_bounds__(256)
    gather_w_perrow_dequant_kernel(const int8_t* __restrict__ QW, const float* __restrict__ SW,
                                   const int32_t* __restrict__ idx_i32, __nv_bfloat16* __restrict__ WC,
                                   int N, int K, int kp) {
  const int r0 = blockIdx.x * 8;
  const int r_in = threadIdx.x >> 5, l = threadIdx.x & 31;
  const int r = r0 + r_in;
  if (r >= N) return;
  const float sw = SW[r];
  const int8_t* qrow = QW + (size_t)r * K;
  __nv_bfloat16* wrow = WC + (size_t)r * kp;
  for (int i = l; i < kp; i += 32) {
    int col = idx_i32[i];
    wrow[i] = __float2bfloat16((float)qrow[col] * sw);
  }
}

__global__ void __launch_bounds__(256)
    fused_swiglu_perrow_plain_kernel(const uint4* __restrict__ G, const uint4* __restrict__ U, int ld_gu8,
                                     int8_t* __restrict__ Q, float* __restrict__ S, int K8) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const uint4* gsrc = G + (size_t)row * ld_gu8;
  const uint4* usrc = U + (size_t)row * ld_gu8;
  uint2* dst = reinterpret_cast<uint2*>(Q) + (size_t)row * K8;
  float mx = 0.f;
  for (int c = tid; c < K8; c += 256) {
    uint4 gv = gsrc[c], uv = usrc[c];
    const uint32_t* gw = reinterpret_cast<const uint32_t*>(&gv);
    const uint32_t* uw = reinterpret_cast<const uint32_t*>(&uv);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float g0 = __uint_as_float(gw[j] << 16), u0 = __uint_as_float(uw[j] << 16);
      float g1 = __uint_as_float(gw[j] & 0xFFFF0000u), u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
      float y0 = (g0 / (1.f + __expf(-g0))) * u0;
      float y1 = (g1 / (1.f + __expf(-g1))) * u1;
      mx = fmaxf(mx, fmaxf(fabsf(y0), fabsf(y1)));
    }
  }
  mx = block_max_256(mx);
  const float scale = (mx > 1e-12f) ? (mx * (1.f / 127.f)) : 0.f;
  const float inv_s = (mx > 1e-12f) ? (127.f / mx) : 0.f;
  if (tid == 0) S[row] = scale;
  for (int c = tid; c < K8; c += 256) {
    uint4 gv = gsrc[c], uv = usrc[c];
    const uint32_t* gw = reinterpret_cast<const uint32_t*>(&gv);
    const uint32_t* uw = reinterpret_cast<const uint32_t*>(&uv);
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float g0 = __uint_as_float(gw[j] << 16), u0 = __uint_as_float(uw[j] << 16);
      float g1 = __uint_as_float(gw[j] & 0xFFFF0000u), u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
      x[2 * j] = (g0 / (1.f + __expf(-g0))) * u0;
      x[2 * j + 1] = (g1 / (1.f + __expf(-g1))) * u1;
    }
    dst[c] = pack_f8_to_i8(x, inv_s);
  }
}

// Fused SwiGLU -> BF16 + col_max (for Top-K fc2: eliminates separate _silu_mul + col_absmax_bf16!)
__global__ void __launch_bounds__(256)
    fused_swiglu_colmax_kernel(const uint4* __restrict__ G, const uint4* __restrict__ U, int ld_gu8,
                               uint4* __restrict__ Out, int32_t* __restrict__ col_max, int M, int K) {
  const int c0 = blockIdx.x * 64;
  const int tid = threadIdx.x;
  const int r_id = tid >> 3, c8 = tid & 7;
  const int splits = gridDim.y;
  const int m_start = blockIdx.y * 32 + r_id;
  const int m_step = splits * 32;
  const int K8 = K >> 3;
  uint16_t mx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int m = m_start; m < M; m += m_step) {
    uint4 gv = G[(size_t)m * ld_gu8 + (c0 >> 3) + c8];
    uint4 uv = U[(size_t)m * ld_gu8 + (c0 >> 3) + c8];
    const uint32_t* gw = reinterpret_cast<const uint32_t*>(&gv);
    const uint32_t* uw = reinterpret_cast<const uint32_t*>(&uv);
    uint4 ov;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float g0 = __uint_as_float(gw[j] << 16), u0 = __uint_as_float(uw[j] << 16);
      float g1 = __uint_as_float(gw[j] & 0xFFFF0000u), u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
      float y0 = (g0 / (1.f + __expf(-g0))) * u0;
      float y1 = (g1 / (1.f + __expf(-g1))) * u1;
      oh[j] = __floats2bfloat162_rn(y0, y1);
    }
    Out[(size_t)m * K8 + (c0 >> 3) + c8] = ov;
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      uint16_t a = h[j] & 0x7FFFu;
      if (a > mx[j]) mx[j] = a;
    }
  }
  __shared__ uint16_t sm[32][64];
#pragma unroll
  for (int j = 0; j < 8; j++) sm[r_id][c8 * 8 + j] = mx[j];
  __syncthreads();
  if (tid < 64) {
    uint16_t bm = 0;
#pragma unroll
    for (int r = 0; r < 32; r++) {
      if (sm[r][tid] > bm) bm = sm[r][tid];
    }
    atomicMax(&col_max[c0 + tid], (int32_t)bm);
  }
}

}  // namespace zfpr

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

std::vector<torch::Tensor> prepare_weight_perrow(torch::Tensor w) {
  TORCH_CHECK(w.dtype() == torch::kBFloat16 && w.dim() == 2 && w.is_contiguous() && (w.size(1) % 64 == 0));
  const int N = (int)w.size(0), K = (int)w.size(1);
  auto qw = torch::empty({N, K}, w.options().dtype(torch::kInt8));
  auto sw = torch::empty({N}, w.options().dtype(torch::kFloat32));
  zfpr::quant_perrow_plain_kernel<<<N, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(w.data_ptr<at::BFloat16>()),
      qw.data_ptr<int8_t>(), sw.data_ptr<float>(), K >> 3);
  return {qw, sw};
}

template <int KT, int STAGES>
static void launch_perrow_t(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw,
                            const __nv_bfloat16* xc, const __nv_bfloat16* wc, int kp,
                            torch::Tensor out) {
  const int M = (int)qx.size(0), K = (int)qx.size(1), N = (int)qw.size(0);
  TORCH_CHECK(N % 256 == 0 && K % KT == 0);
  constexpr int SM = STAGES * (128 * KT + 256 * KT);
  auto kern = zfpr::gemm_perrow_128x256_v2<KT, STAGES>;
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    attr_set = true;
  }
  dim3 grid(N / 256, (M + 127) / 128);
  kern<<<grid, 256, SM, at::cuda::getCurrentCUDAStream()>>>(
      qx.data_ptr<int8_t>(), sx.data_ptr<float>(),
      qw.data_ptr<int8_t>(), sw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      M, N, K, xc, wc, kp);
}

static void launch_perrow_dispatch(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw,
                                   const __nv_bfloat16* xc, const __nv_bfloat16* wc, int kp,
                                   torch::Tensor out, int64_t cfg) {
  if (cfg == 1) launch_perrow_t<64, 3>(qx, sx, qw, sw, xc, wc, kp, out);
  else if (cfg == 2) launch_perrow_t<128, 2>(qx, sx, qw, sw, xc, wc, kp, out);
  else launch_perrow_t<64, 4>(qx, sx, qw, sw, xc, wc, kp, out);
}

void gemm_perrow_prequant_into(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw,
                               torch::Tensor out, int64_t cfg) {
  launch_perrow_dispatch(qx, sx, qw, sw, nullptr, nullptr, 0, out, cfg);
}

void gemm_perrow_plain_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw,
                            torch::Tensor qx, torch::Tensor sx, torch::Tensor out, int64_t cfg) {
  const int M = (int)x.size(0), K = (int)x.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  zfpr::quant_perrow_plain_kernel<<<M, 256, 0, st>>>(
      reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()),
      qx.data_ptr<int8_t>(), sx.data_ptr<float>(), K >> 3);
  launch_perrow_dispatch(qx, sx, qw, sw, nullptr, nullptr, 0, out, cfg);
}

void gemm_perrow_topk_into(torch::Tensor x, torch::Tensor qw, torch::Tensor sw,
                           std::vector<torch::Tensor> ws, torch::Tensor out, int64_t kp,
                           bool precomputed_colmax, int64_t cfg) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)qw.size(0);
  TORCH_CHECK(kp > 0 && kp % 32 == 0 && ws.size() == 9);
  auto& qx = ws[0]; auto& sx = ws[1]; auto& col_max = ws[2]; auto& topk_vals = ws[3];
  auto& topk_idx = ws[4]; auto& col_slot = ws[5]; auto& idx_i32 = ws[6];
  auto& xc = ws[7]; auto& wc = ws[8];
  auto st = at::cuda::getCurrentCUDAStream();

  if (!precomputed_colmax) {
    cudaMemsetAsync(col_max.data_ptr<int32_t>(), 0, (size_t)K * sizeof(int32_t), st);
    const int m_splits = std::max(1, std::min(8, (M + 255) / 256));
    zfpr::col_absmax_bf16_kernel<<<dim3(K / 64, m_splits), 256, 0, st>>>(
        reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()), col_max.data_ptr<int32_t>(), M, K);
  }
  at::topk_out(topk_vals, topk_idx, col_max, kp, 0, true, false);
  cudaMemsetAsync(col_slot.data_ptr<int32_t>(), 0xFF, (size_t)K * sizeof(int32_t), st);
  zfpr::build_col_slot_kernel<<<(int)(kp + 63) / 64, 64, 0, st>>>(
      topk_idx.data_ptr<int64_t>(), col_slot.data_ptr<int32_t>(), idx_i32.data_ptr<int32_t>(), (int)kp);
  zfpr::quant_perrow_topk_kernel<<<M, 256, 0, st>>>(
      reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()), col_slot.data_ptr<int32_t>(),
      reinterpret_cast<uint16_t*>(xc.data_ptr<at::BFloat16>()), (int)kp,
      qx.data_ptr<int8_t>(), sx.data_ptr<float>(), K >> 3);
  zfpr::gather_w_perrow_dequant_kernel<<<(N + 7) / 8, 256, 0, st>>>(
      qw.data_ptr<int8_t>(), sw.data_ptr<float>(), idx_i32.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(wc.data_ptr<at::BFloat16>()), N, K, (int)kp);
  launch_perrow_dispatch(
      qx, sx, qw, sw,
      reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()), (int)kp, out, cfg);
}

void gemm_perrow_fused_swiglu_plain_into(torch::Tensor gate_up, torch::Tensor qw, torch::Tensor sw,
                                         torch::Tensor qx, torch::Tensor sx, torch::Tensor out, int64_t cfg) {
  const int M = (int)gate_up.size(0), K = (int)qw.size(1);
  TORCH_CHECK(gate_up.size(1) == 2 * K && gate_up.is_contiguous() && K % 64 == 0);
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* base = reinterpret_cast<const uint4*>(gate_up.data_ptr<at::BFloat16>());
  zfpr::fused_swiglu_perrow_plain_kernel<<<M, 256, 0, st>>>(
      base, base + (K >> 3), (2 * K) >> 3, qx.data_ptr<int8_t>(), sx.data_ptr<float>(), K >> 3);
  launch_perrow_dispatch(qx, sx, qw, sw, nullptr, nullptr, 0, out, cfg);
}

void gemm_perrow_fused_swiglu_topk_into(torch::Tensor gate_up, torch::Tensor qw, torch::Tensor sw,
                                        torch::Tensor act_buf, std::vector<torch::Tensor> ws,
                                        torch::Tensor out, int64_t kp, int64_t cfg) {
  const int M = (int)gate_up.size(0), K = (int)qw.size(1);
  TORCH_CHECK(gate_up.size(1) == 2 * K && gate_up.is_contiguous() && K % 64 == 0);
  auto st = at::cuda::getCurrentCUDAStream();
  auto& col_max = ws[2];
  cudaMemsetAsync(col_max.data_ptr<int32_t>(), 0, (size_t)K * sizeof(int32_t), st);
  const int m_splits = std::max(1, std::min(8, (M + 255) / 256));
  const auto* base = reinterpret_cast<const uint4*>(gate_up.data_ptr<at::BFloat16>());
  zfpr::fused_swiglu_colmax_kernel<<<dim3(K / 64, m_splits), 256, 0, st>>>(
      base, base + (K >> 3), (2 * K) >> 3,
      reinterpret_cast<uint4*>(act_buf.data_ptr<at::BFloat16>()),
      col_max.data_ptr<int32_t>(), M, K);
  gemm_perrow_topk_into(act_buf, qw, sw, ws, out, kp, true, cfg);
}
