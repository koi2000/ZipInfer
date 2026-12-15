#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int BK = 128;

// Strict IEEE-754 float ops (zero FMA contraction) so GPU DP4A, GPU small-M TC,
// GPU 128x128 TC, and CPU AVX2 match bit-for-bit (0 ULP) across ALL M, tiles, and devices!
__device__ __forceinline__ float ieee_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float ieee_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float ieee_div(float a, float b) { return __fdiv_rn(a, b); }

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

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_s8_acc(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Bank-conflict-free XOR swizzle for CH=8 (128B row = 8 x 16B chunks)
__device__ __forceinline__ int swz8(int r, int c) { return c ^ (r & 7); }

// L2-friendly CTA swizzling (groups of 8 along M)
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

// Exact bit-identical power-of-2 scaling matching CPU std::ldexp / IEEE-754
__device__ __forceinline__ float scale_pow2_ieee(float val, int exp_shift) {
  if (val == 0.0f) return 0.0f;
  while (exp_shift > 120) {
    val = ieee_mul(val, __uint_as_float(static_cast<uint32_t>(120 + 127) << 23));
    exp_shift -= 120;
  }
  while (exp_shift < -120) {
    val = ieee_mul(val, __uint_as_float(static_cast<uint32_t>(-120 + 127) << 23));
    exp_shift += 120;
  }
  float p2 = __uint_as_float(static_cast<uint32_t>(exp_shift + 127) << 23);
  return ieee_mul(val, p2);
}

// =========================================================================
// 0. Vectorized Warp-Per-Block Deterministic BK=128 Quantization
//    1 warp (32 lanes) handles 128 BF16 elements via 8B uint2 loads + 4B uint32 stores!
//    Zero __syncthreads(), zero SMEM, 0-ULP identical to zipdet_quant_cpu!
// =========================================================================
__global__ void zipdet_quant_vec_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ qx,
    __nv_bfloat16* __restrict__ sx,
    int Rows, int KB) {
  int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int total_blks = Rows * KB;
  if (global_warp >= total_blks) return;

  int row = global_warp / KB;
  int blk = global_warp % KB;
  int64_t K = static_cast<int64_t>(KB) * BK;
  int64_t base = static_cast<int64_t>(row) * K + static_cast<int64_t>(blk) * BK + lane * 4;

  uint2 raw = *reinterpret_cast<const uint2*>(X + base);
  const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float v0 = __bfloat162float(bf[0]);
  float v1 = __bfloat162float(bf[1]);
  float v2 = __bfloat162float(bf[2]);
  float v3 = __bfloat162float(bf[3]);

  float a = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
  }

  float sf = (a > 0.0f) ? ieee_div(a, 127.0f) : 1.0f;
  __nv_bfloat16 s_bf = __float2bfloat16(sf);
  float s_exact = __bfloat162float(s_bf);
  float inv_s = (a > 0.0f && s_exact > 0.0f) ? ieee_div(1.0f, s_exact) : 0.0f;

  if (lane == 0) {
    sx[static_cast<int64_t>(row) * KB + blk] = s_bf;
  }

  auto q_elem = [&](float v) -> uint32_t {
    int q = __float2int_rn(ieee_mul(v, inv_s));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
  };

  uint32_t packed = q_elem(v0) | (q_elem(v1) << 8) | (q_elem(v2) << 16) | (q_elem(v3) << 24);
  *reinterpret_cast<uint32_t*>(qx + base) = packed;
}

// =========================================================================
// 0b. ZipFold Fused Gain-Free Deterministic RMSNorm + BK=128 Quantization
//     Reads X ONCE, computes strict binary-tree inv_rms, normalizes to BF16,
//     and immediately quantizes each BK=128 block to (qx, sx) in 1 HBM pass!
// =========================================================================
__global__ void zipdet_rmsnorm_unit_quant_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ qx,
    __nv_bfloat16* __restrict__ sx,
    int Rows, int H, float eps) {
  int row = blockIdx.x;
  int tid = threadIdx.x;  // 0..255
  if (row >= Rows) return;

  const __nv_bfloat16* xr = X + static_cast<int64_t>(row) * H;
  int8_t* qr = qx + static_cast<int64_t>(row) * H;
  int KB = H / BK;
  __nv_bfloat16* sr = sx + static_cast<int64_t>(row) * KB;

  // Fixed lane stride summation matching zipdet_rmsnorm_kernel
  float sum = 0.0f;
  for (int c = tid; c < H; c += 256) {
    float v = __bfloat162float(xr[c]);
    sum = ieee_add(sum, ieee_mul(v, v));
  }
  __shared__ float s_part[256];
  s_part[tid] = sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_part[tid] = ieee_add(s_part[tid], s_part[tid + stride]);
    }
    __syncthreads();
  }
  float inv_rms = rsqrtf(ieee_add(ieee_div(s_part[0], static_cast<float>(H)), eps));

  // 8 warps quantize KB blocks of 128 elements (1 warp per block, 4 elems per lane)
  int warp = tid >> 5;
  int lane = tid & 31;
  for (int blk = warp; blk < KB; blk += 8) {
    int base = blk * BK + lane * 4;
    uint2 raw = *reinterpret_cast<const uint2*>(xr + base);
    const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&raw);
    // Round normalized activation to BF16 first so it matches unfused rmsnorm_unit + quant bit-for-bit!
    float v0 = __bfloat162float(__float2bfloat16(ieee_mul(__bfloat162float(bf[0]), inv_rms)));
    float v1 = __bfloat162float(__float2bfloat16(ieee_mul(__bfloat162float(bf[1]), inv_rms)));
    float v2 = __bfloat162float(__float2bfloat16(ieee_mul(__bfloat162float(bf[2]), inv_rms)));
    float v3 = __bfloat162float(__float2bfloat16(ieee_mul(__bfloat162float(bf[3]), inv_rms)));

    float a = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    }
    float sf = (a > 0.0f) ? ieee_div(a, 127.0f) : 1.0f;
    __nv_bfloat16 s_bf = __float2bfloat16(sf);
    float s_exact = __bfloat162float(s_bf);
    float inv_s = (a > 0.0f && s_exact > 0.0f) ? ieee_div(1.0f, s_exact) : 0.0f;
    if (lane == 0) sr[blk] = s_bf;

    auto q_elem = [&](float v) -> uint32_t {
      int q = __float2int_rn(ieee_mul(v, inv_s));
      if (q < -127) q = -127;
      if (q > 127) q = 127;
      return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    uint32_t packed = q_elem(v0) | (q_elem(v1) << 8) | (q_elem(v2) << 16) | (q_elem(v3) << 24);
    *reinterpret_cast<uint32_t*>(qr + base) = packed;
  }
}

// =========================================================================
// 1. GPU Deterministic Decode DP4A GEMV (M <= 8, optimal for M in {1, 2})
// =========================================================================
template <int ROWS_PER_CTA>
__global__ void zipdet_gemv_dp4a_kernel(
    const int8_t* __restrict__ qx,
    const __nv_bfloat16* __restrict__ sx,  // [M, KB]
    const int8_t* __restrict__ qw,         // [N, K]
    const __nv_bfloat16* __restrict__ sw,  // [N, KB]
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int K) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * ROWS_PER_CTA + warp_id;
  if (row >= N) return;

  int KB = K / BK;
  const int8_t* qw_row = qw + static_cast<int64_t>(row) * K;
  const __nv_bfloat16* sw_row = sw + static_cast<int64_t>(row) * KB;

  float acc[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

  for (int b = 0; b < KB; ++b) {
    int w4 = *reinterpret_cast<const int*>(qw_row + b * BK + lane * 4);
    float sw_f = __bfloat162float(sw_row[b]);

    for (int m = 0; m < M; ++m) {
      int x4 = *reinterpret_cast<const int*>(qx + static_cast<int64_t>(m) * K + b * BK + lane * 4);
      int d = __dp4a(x4, w4, 0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_down_sync(0xffffffffu, d, off);
      }
      if (lane == 0) {
        float sx_f = __bfloat162float(sx[static_cast<int64_t>(m) * KB + b]);
        float prod = ieee_mul(ieee_mul(sx_f, sw_f), static_cast<float>(d));
        acc[m] = ieee_add(acc[m], prod);
      }
    }
  }

  if (lane == 0) {
    for (int m = 0; m < M; ++m) {
      Y[static_cast<int64_t>(m) * N + row] = __float2bfloat16(acc[m]);
    }
  }
}

// =========================================================================
// 2a. Small-M High-Occupancy 16x32 cp.async + ldmatrix + 2-Stage INT8 TC GEMM
//     Saturates all 128 SMs even at M=2..64 (e.g., 4096/32 = 128 CTAs at M=8!)
//     0-ULP identical to DP4A, 128x128 TC, and CPU AVX2!
// =========================================================================
__global__ void __launch_bounds__(64, 4)
zipdet_gemm_tc_smallm_kernel(
    const int8_t* __restrict__ qx,         // [M, K]
    const __nv_bfloat16* __restrict__ sx,  // [M, KB]
    const int8_t* __restrict__ qw,         // [N, K]
    const __nv_bfloat16* __restrict__ sw,  // [N, KB]
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int K) {
  constexpr int BM = 16, BN = 32;
  constexpr int A_BYTES = BM * BK;    // 2048
  constexpr int B_BYTES = BN * BK;    // 4096
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES + 256; // 6400 (128B aligned)

  __shared__ __align__(128) uint8_t smem[2 * STAGE_BYTES];

  const int tid = threadIdx.x;  // 0..63 (2 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int wn = warp * 16;

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int KB = K / BK;

  const uint32_t sbase = smem_u32(smem);
  const int cr = tid >> 3;   // 0..7
  const int cc = tid & 7;    // 0..7

  auto load_stage = [&](int st, int b) {
    const uint32_t s = sbase + st * STAGE_BYTES;
    const int k0 = b * BK;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = cr + it * 8;
      bool ok = (m0 + r) < M;
      cp_async16(s + r * BK + (swz8(r, cc) << 4),
                 ok ? (qx + static_cast<size_t>(m0 + r) * K + k0 + cc * 16) : qx, ok);
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = cr + it * 8;
      bool ok = (n0 + r) < N;
      cp_async16(s + A_BYTES + r * BK + (swz8(r, cc) << 4),
                 ok ? (qw + static_cast<size_t>(n0 + r) * K + k0 + cc * 16) : qw, ok);
    }
    float* sSx = reinterpret_cast<float*>(smem + st * STAGE_BYTES + A_BYTES + B_BYTES);
    float* sSw = sSx + BM;
    if (tid < BM) {
      int gm = m0 + tid;
      sSx[tid] = (gm < M) ? __bfloat162float(__ldg(&sx[static_cast<size_t>(gm) * KB + b])) : 0.0f;
    } else if (tid < BM + BN) {
      int r = tid - BM;
      int gn = n0 + r;
      sSw[r] = (gn < N) ? __bfloat162float(__ldg(&sw[static_cast<size_t>(gn) * KB + b])) : 0.0f;
    }
  };

  float acc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8;
  const int b_ch_l = (lane >> 3) & 1;

  load_stage(0, 0);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  for (int b = 0; b < KB; ++b) {
    const int st = b & 1;
    const int nst = st ^ 1;
    if (b + 1 < KB) {
      load_stage(nst, b + 1);
      cp_commit();
    }

    const uint32_t sCur = sbase + st * STAGE_BYTES;
    int32_t d[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

    uint32_t af[4];
    uint32_t bf[2][2];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      int ca = kk * 2 + a_ch_l;
      ldsm_x4(af[0], af[1], af[2], af[3], sCur + a_row_l * BK + (swz8(a_row_l, ca) << 4));
      int rb = wn + b_row_l;
      int cb = kk * 2 + b_ch_l;
      ldsm_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], sCur + A_BYTES + rb * BK + (swz8(rb, cb) << 4));
      mma_s8_acc(d[0], af, bf[0][0], bf[0][1]);
      mma_s8_acc(d[1], af, bf[1][0], bf[1][1]);
    }

    const float* sSx = reinterpret_cast<const float*>(smem + st * STAGE_BYTES + A_BYTES + B_BYTES);
    const float* sSw = sSx + BM;
    float sx0 = sSx[g];
    float sx1 = sSx[g + 8];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int c_lo = wn + nt * 8 + t4 * 2;
      float sw0 = sSw[c_lo];
      float sw1 = sSw[c_lo + 1];
      acc[nt][0] = ieee_add(acc[nt][0], ieee_mul(ieee_mul(sx0, sw0), static_cast<float>(d[nt][0])));
      acc[nt][1] = ieee_add(acc[nt][1], ieee_mul(ieee_mul(sx0, sw1), static_cast<float>(d[nt][1])));
      acc[nt][2] = ieee_add(acc[nt][2], ieee_mul(ieee_mul(sx1, sw0), static_cast<float>(d[nt][2])));
      acc[nt][3] = ieee_add(acc[nt][3], ieee_mul(ieee_mul(sx1, sw1), static_cast<float>(d[nt][3])));
    }

    if (b + 1 < KB) {
      cp_wait<0>();
      __syncthreads();
    }
  }

  int r0 = m0 + g;
  int r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int c0 = n0 + wn + nt * 8 + t4 * 2;
    int c1 = c0 + 1;
    if (r0 < M) {
      if (c0 < N) Y[static_cast<size_t>(r0) * N + c0] = __float2bfloat16(acc[nt][0]);
      if (c1 < N) Y[static_cast<size_t>(r0) * N + c1] = __float2bfloat16(acc[nt][1]);
    }
    if (r1 < M) {
      if (c0 < N) Y[static_cast<size_t>(r1) * N + c0] = __float2bfloat16(acc[nt][2]);
      if (c1 < N) Y[static_cast<size_t>(r1) * N + c1] = __float2bfloat16(acc[nt][3]);
    }
  }
}

// =========================================================================
// 2b. UPGRADED High-Throughput 128x128 cp.async + ldmatrix + 2-Stage Pipeline
//     Zero-spill, single-sync-per-BK, XOR-swizzled SMEM, L2 CTA swizzling,
//     serpentine IMMA + overlapped kk=3 FP32 rescale!
//     0-ULP bit-exact identity with DP4A GEMV, small-M TC, and CPU AVX2!
// =========================================================================
__global__ void __launch_bounds__(256, 1)
zipdet_gemm_tc_128x128_kernel(
    const int8_t* __restrict__ qx,         // [M, K]
    const __nv_bfloat16* __restrict__ sx,  // [M, KB]
    const int8_t* __restrict__ qw,         // [N, K]
    const __nv_bfloat16* __restrict__ sw,  // [N, KB]
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128;
  constexpr int WM = 64, WN = 32;
  constexpr int NWN = BN / WN;  // 4
  constexpr int MT = WM / 16;   // 4
  constexpr int NT = WN / 8;    // 4
  constexpr int A_BYTES = BM * BK;  // 16384
  constexpr int B_BYTES = BN * BK;  // 16384
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES + (BM + BN) * 4;  // 33792 (1024B aligned)

  extern __shared__ __align__(128) uint8_t smem[];

  const int tid = threadIdx.x;  // 0..255 (8 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int wm = (warp / NWN) * WM;
  const int wn = (warp % NWN) * WN;

  int bm = blockIdx.y, bn = blockIdx.x;
  swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;
  const int KB = K / BK;

  const uint32_t sbase = smem_u32(smem);
  const int cr = tid >> 3;  // 0..31 (RPI=32)
  const int cc = tid & 7;   // 0..7  (CH=8)
  const uint32_t a_dst_base = cr * BK + (swz8(cr, cc) << 4);
  const uint32_t b_dst_base = A_BYTES + cr * BK + (swz8(cr, cc) << 4);

  auto load_stage = [&](int st, int b) {
    const uint32_t s = sbase + st * STAGE_BYTES;
    const int k0 = b * BK;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = cr + it * 32;
      bool ok_a = (m0 + r) < M;
      bool ok_b = (n0 + r) < N;
      // Note: r & 7 == (cr + it*32) & 7 == cr & 7 since 32 is multiple of 8!
      cp_async16(s + a_dst_base + it * 32 * BK,
                 ok_a ? (qx + static_cast<size_t>(m0 + r) * K + k0 + cc * 16) : qx, ok_a);
      cp_async16(s + b_dst_base + it * 32 * BK,
                 ok_b ? (qw + static_cast<size_t>(n0 + r) * K + k0 + cc * 16) : qw, ok_b);
    }
    float* sSx = reinterpret_cast<float*>(smem + st * STAGE_BYTES + A_BYTES + B_BYTES);
    float* sSw = sSx + BM;
    if (tid < BM) {
      int gm = m0 + tid;
      sSx[tid] = (gm < M) ? __bfloat162float(__ldg(&sx[static_cast<size_t>(gm) * KB + b])) : 0.0f;
    } else {
      int r = tid - BM;
      int gn = n0 + r;
      sSw[r] = (gn < N) ? __bfloat162float(__ldg(&sw[static_cast<size_t>(gn) * KB + b])) : 0.0f;
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8;
  const int b_ch_l = (lane >> 3) & 1;

  load_stage(0, 0);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t af[2][MT][4];
  uint32_t bf[2][NT][2];
  uint32_t sCur = sbase;

  // Prefetch kk=0 of block 0
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r = wm + mt * 16 + a_row_l;
    ldsm_x4(af[0][mt][0], af[0][mt][1], af[0][mt][2], af[0][mt][3],
            sCur + r * BK + (swz8(r, a_ch_l) << 4));
  }
#pragma unroll
  for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
    int r = wn + nt2 * 16 + b_row_l;
    ldsm_x4(bf[0][2 * nt2][0], bf[0][2 * nt2][1], bf[0][2 * nt2 + 1][0], bf[0][2 * nt2 + 1][1],
            sCur + A_BYTES + r * BK + (swz8(r, b_ch_l) << 4));
  }

  for (int b = 0; b < KB; ++b) {
    const int st = b & 1;
    const int nst = st ^ 1;

    // Immediately issue cp.async for b+1 into the opposite SMEM stage!
    if (b + 1 < KB) {
      load_stage(nst, b + 1);
      cp_commit();
    }

    int32_t d[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) d[mt][nt][e] = 0;

    // Slices kk = 0, 1, 2 (double-buffered ldmatrix + serpentine IMMA)
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int cur = kk & 1;
      const int nxt = cur ^ 1;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r = wm + mt * 16 + a_row_l;
        int c = (kk + 1) * 2 + a_ch_l;
        ldsm_x4(af[nxt][mt][0], af[nxt][mt][1], af[nxt][mt][2], af[nxt][mt][3],
                sCur + r * BK + (swz8(r, c) << 4));
      }
#pragma unroll
      for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
        int r = wn + nt2 * 16 + b_row_l;
        int c = (kk + 1) * 2 + b_ch_l;
        ldsm_x4(bf[nxt][2 * nt2][0], bf[nxt][2 * nt2][1], bf[nxt][2 * nt2 + 1][0], bf[nxt][2 * nt2 + 1][1],
                sCur + A_BYTES + r * BK + (swz8(r, c) << 4));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int n = (mt & 1) ? (NT - 1 - nt) : nt;
          mma_s8_acc(d[mt][n], af[cur][mt], bf[cur][n][0], bf[cur][n][1]);
        }
      }
    }

    // Slice kk = 3: interleave final IMMA with FP32 block rescale per mt row!
    // (Dual-issue TC IMMA + CUDA-core FP32 rescale while cp.async for b+1 finishes!)
    const float* sSx = reinterpret_cast<const float*>(smem + st * STAGE_BYTES + A_BYTES + B_BYTES);
    const float* sSw = sSx + BM;
    float sw_r[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      int c_lo = wn + nt * 8 + t4 * 2;
      sw_r[nt][0] = sSw[c_lo];
      sw_r[nt][1] = sSw[c_lo + 1];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int n = (mt & 1) ? (NT - 1 - nt) : nt;
        mma_s8_acc(d[mt][n], af[1][mt], bf[1][n][0], bf[1][n][1]);
      }
      float sx0 = sSx[wm + mt * 16 + g];
      float sx1 = sSx[wm + mt * 16 + g + 8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        acc[mt][nt][0] = ieee_add(acc[mt][nt][0], ieee_mul(ieee_mul(sx0, sw_r[nt][0]), static_cast<float>(d[mt][nt][0])));
        acc[mt][nt][1] = ieee_add(acc[mt][nt][1], ieee_mul(ieee_mul(sx0, sw_r[nt][1]), static_cast<float>(d[mt][nt][1])));
        acc[mt][nt][2] = ieee_add(acc[mt][nt][2], ieee_mul(ieee_mul(sx1, sw_r[nt][0]), static_cast<float>(d[mt][nt][2])));
        acc[mt][nt][3] = ieee_add(acc[mt][nt][3], ieee_mul(ieee_mul(sx1, sw_r[nt][1]), static_cast<float>(d[mt][nt][3])));
      }
    }

    if (b + 1 < KB) {
      cp_wait<0>();
      __syncthreads();
      sCur = sbase + nst * STAGE_BYTES;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r = wm + mt * 16 + a_row_l;
        ldsm_x4(af[0][mt][0], af[0][mt][1], af[0][mt][2], af[0][mt][3],
                sCur + r * BK + (swz8(r, a_ch_l) << 4));
      }
#pragma unroll
      for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
        int r = wn + nt2 * 16 + b_row_l;
        ldsm_x4(bf[0][2 * nt2][0], bf[0][2 * nt2][1], bf[0][2 * nt2 + 1][0], bf[0][2 * nt2 + 1][1],
                sCur + A_BYTES + r * BK + (swz8(r, b_ch_l) << 4));
      }
    }
  }

  // Vectorized BF162 epilogue store (with exact boundary predicates)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r0 = m0 + wm + mt * 16 + g;
    int r1 = r0 + 8;
    bool ok0 = r0 < M, ok1 = r1 < M;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      int c0 = n0 + wn + nt * 8 + t4 * 2;
      int c1 = c0 + 1;
      if (c1 < N) {
        if (ok0) *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(r0) * N + c0) = __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
        if (ok1) *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(r1) * N + c0) = __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
      } else if (c0 < N) {
        if (ok0) Y[static_cast<size_t>(r0) * N + c0] = __float2bfloat16(acc[mt][nt][0]);
        if (ok1) Y[static_cast<size_t>(r1) * N + c0] = __float2bfloat16(acc[mt][nt][2]);
      }
    }
  }
}

// =========================================================================
// 2c. Pilot 64x64 INT8 TC GEMM (kept solely for Exp 1 before/after comparison!)
// =========================================================================
__global__ void zipdet_gemm_tc_pilot64_kernel(
    const int8_t* __restrict__ qx,
    const __nv_bfloat16* __restrict__ sx,
    const int8_t* __restrict__ qw,
    const __nv_bfloat16* __restrict__ sw,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = 64, BN = 64, SMEM_STRIDE = 144;
  __shared__ __align__(16) int8_t sA[2][BM * SMEM_STRIDE];
  __shared__ __align__(16) int8_t sB[2][BN * SMEM_STRIDE];
  __shared__ float sSx[2][BM];
  __shared__ float sSw[2][BN];

  int bx = blockIdx.x, by = blockIdx.y, tid = threadIdx.x;
  int warp_id = tid >> 5, lane = tid & 31;
  int wm = (warp_id >> 1) * 32, wn = (warp_id & 1) * 32;
  int m_base = by * BM, n_base = bx * BN, KB = K / BK;

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

  auto load_stage = [&](int b, int st) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx16 = tid + i * 128;
      int r = idx16 >> 3, c16 = (idx16 & 7) << 4;
      int gm = m_base + r, gn = n_base + r;
      int4 va = (gm < M) ? *reinterpret_cast<const int4*>(qx + static_cast<int64_t>(gm) * K + b * BK + c16) : make_int4(0, 0, 0, 0);
      int4 vb = (gn < N) ? *reinterpret_cast<const int4*>(qw + static_cast<int64_t>(gn) * K + b * BK + c16) : make_int4(0, 0, 0, 0);
      *reinterpret_cast<int4*>(&sA[st][r * SMEM_STRIDE + c16]) = va;
      *reinterpret_cast<int4*>(&sB[st][r * SMEM_STRIDE + c16]) = vb;
    }
    if (tid < BM) {
      int gm = m_base + tid;
      sSx[st][tid] = (gm < M) ? __bfloat162float(sx[static_cast<int64_t>(gm) * KB + b]) : 0.0f;
    }
    if (tid >= 64 && tid < 64 + BN) {
      int r = tid - 64, gn = n_base + r;
      sSw[st][r] = (gn < N) ? __bfloat162float(sw[static_cast<int64_t>(gn) * KB + b]) : 0.0f;
    }
  };

  int groupID = lane >> 2, threadID_in_group = lane & 3;
  load_stage(0, 0);
  __syncthreads();

  for (int b = 0; b < KB; ++b) {
    int st = b & 1, next_st = st ^ 1;
    if (b + 1 < KB) load_stage(b + 1, next_st);
    int32_t d[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) d[mi][ni][e] = 0;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int k_off = ks * 32;
      uint32_t a_reg[2][4], b_reg[4][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + groupID, r1 = r0 + 8;
        int c0 = k_off + threadID_in_group * 4, c1 = c0 + 16;
        a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[st][r0 * SMEM_STRIDE + c0]);
        a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[st][r1 * SMEM_STRIDE + c0]);
        a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[st][r0 * SMEM_STRIDE + c1]);
        a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[st][r1 * SMEM_STRIDE + c1]);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int rn = wn + ni * 8 + groupID;
        int c0 = k_off + threadID_in_group * 4, c1 = c0 + 16;
        b_reg[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[st][rn * SMEM_STRIDE + c0]);
        b_reg[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[st][rn * SMEM_STRIDE + c1]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          mma_s8_m16n8k32(d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                          a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                          b_reg[ni][0], b_reg[ni][1],
                          d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3]);
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      float sx0 = sSx[st][wm + mi * 16 + groupID], sx1 = sSx[st][wm + mi * 16 + groupID + 8];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c_lo = wn + ni * 8 + threadID_in_group * 2;
        float sw0 = sSw[st][c_lo], sw1 = sSw[st][c_lo + 1];
        acc[mi][ni][0] = ieee_add(acc[mi][ni][0], ieee_mul(ieee_mul(sx0, sw0), static_cast<float>(d[mi][ni][0])));
        acc[mi][ni][1] = ieee_add(acc[mi][ni][1], ieee_mul(ieee_mul(sx0, sw1), static_cast<float>(d[mi][ni][1])));
        acc[mi][ni][2] = ieee_add(acc[mi][ni][2], ieee_mul(ieee_mul(sx1, sw0), static_cast<float>(d[mi][ni][2])));
        acc[mi][ni][3] = ieee_add(acc[mi][ni][3], ieee_mul(ieee_mul(sx1, sw1), static_cast<float>(d[mi][ni][3])));
      }
    }
    if (b + 1 < KB) __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r0 = m_base + wm + mi * 16 + groupID, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int c0 = n_base + wn + ni * 8 + threadID_in_group * 2, c1 = c0 + 1;
      if (r0 < M) {
        if (c0 < N) Y[static_cast<int64_t>(r0) * N + c0] = __float2bfloat16(acc[mi][ni][0]);
        if (c1 < N) Y[static_cast<int64_t>(r0) * N + c1] = __float2bfloat16(acc[mi][ni][1]);
      }
      if (r1 < M) {
        if (c0 < N) Y[static_cast<int64_t>(r1) * N + c0] = __float2bfloat16(acc[mi][ni][2]);
        if (c1 < N) Y[static_cast<int64_t>(r1) * N + c1] = __float2bfloat16(acc[mi][ni][3]);
      }
    }
  }
}

// =========================================================================
// 2d. ZipDet-FX32 Exact Associative INT32 Superaccumulator for TP=2 AllReduce!
//     Produces partial int32 matrix Acc[M, N] over ANY K-shard (KB_local blocks),
//     aligned to global (max_ex[m] + max_ew[n]) with provably zero int32 overflow!
//     acc_full == acc_gpu0 + acc_gpu1 == acc_cpu_avx2 (EXACT 0-ULP INT32 AllReduce!)
// =========================================================================
__device__ __forceinline__ int32_t fx32_align_term(
    int32_t d, uint16_t sx_bits, uint16_t sw_bits, int E_max, int q_shift) {
  if (d == 0 || (sx_bits & 0x7FFFu) == 0 || (sw_bits & 0x7FFFu) == 0) return 0;
  int ex = (sx_bits >> 7) & 0xFF;
  int ew = (sw_bits >> 7) & 0xFF;
  // Subnormal BF16 guard: treat subnormal scales (< 2^-126) safely without implicit leading 1
  int mx = (ex == 0) ? (sx_bits & 0x7F) : ((sx_bits & 0x7F) | 0x80);
  int mw = (ew == 0) ? (sw_bits & 0x7F) : ((sw_bits & 0x7F) | 0x80);
  if (ex == 0) ex = 1;
  if (ew == 0) ew = 1;
  int sh = (E_max - (ex + ew)) + q_shift;
  if (sh >= 61) return 0;
  int64_t P = static_cast<int64_t>(d) * static_cast<int64_t>(mx * mw);
  if (sh <= 0) return static_cast<int32_t>(P << (-sh));
  int64_t absP = (P >= 0) ? P : -P;
  int64_t half = int64_t(1) << (sh - 1);
  int32_t mag = static_cast<int32_t>((absP + half) >> sh);
  return (P >= 0) ? mag : -mag;
}

__global__ void zipdet_max_exp_kernel(
    const uint16_t* __restrict__ s_bits,  // [Rows, KB]
    uint8_t* __restrict__ max_e,          // [Rows]
    int Rows, int KB) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= Rows) return;
  const uint16_t* row = s_bits + static_cast<size_t>(r) * KB;
  int me = 0;
  for (int b = 0; b < KB; ++b) {
    uint16_t v = row[b];
    if ((v & 0x7FFFu) != 0) {
      int e = (v >> 7) & 0xFF;
      if (e > me) me = e;
    }
  }
  max_e[r] = static_cast<uint8_t>(me);
}

// Fast 16x32 cp.async + ldmatrix INT8 TC kernel outputting exact INT32 partial sums for TP=2 AllReduce!
__global__ void __launch_bounds__(64, 4)
zipdet_gemm_fx32_partial_tc_kernel(
    const int8_t* __restrict__ qx,         // [M, K_local]
    const uint16_t* __restrict__ sx_bits,  // [M, KB_local]
    const uint8_t* __restrict__ max_ex,    // [M] global max exponent across full K
    const int8_t* __restrict__ qw,         // [N, K_local]
    const uint16_t* __restrict__ sw_bits,  // [N, KB_local]
    const uint8_t* __restrict__ max_ew,    // [N] global max exponent across full K
    int32_t* __restrict__ Acc,             // [M, N] exact int32 partial sum!
    int M, int N, int K_local, int q_shift) {
  constexpr int BM = 16, BN = 32;
  constexpr int A_BYTES = BM * BK;
  constexpr int B_BYTES = BN * BK;
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES + 256;

  __shared__ __align__(128) uint8_t smem[2 * STAGE_BYTES];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int wn = warp * 16;

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int KB = K_local / BK;

  const uint32_t sbase = smem_u32(smem);
  const int cr = tid >> 3, cc = tid & 7;

  auto load_stage = [&](int st, int b) {
    const uint32_t s = sbase + st * STAGE_BYTES;
    const int k0 = b * BK;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = cr + it * 8;
      bool ok = (m0 + r) < M;
      cp_async16(s + r * BK + (swz8(r, cc) << 4),
                 ok ? (qx + static_cast<size_t>(m0 + r) * K_local + k0 + cc * 16) : qx, ok);
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = cr + it * 8;
      bool ok = (n0 + r) < N;
      cp_async16(s + A_BYTES + r * BK + (swz8(r, cc) << 4),
                 ok ? (qw + static_cast<size_t>(n0 + r) * K_local + k0 + cc * 16) : qw, ok);
    }
    uint16_t* sSx = reinterpret_cast<uint16_t*>(smem + st * STAGE_BYTES + A_BYTES + B_BYTES);
    uint16_t* sSw = sSx + BM;
    if (tid < BM) {
      int gm = m0 + tid;
      sSx[tid] = (gm < M) ? __ldg(&sx_bits[static_cast<size_t>(gm) * KB + b]) : 0;
    } else if (tid < BM + BN) {
      int r = tid - BM, gn = n0 + r;
      sSw[r] = (gn < N) ? __ldg(&sw_bits[static_cast<size_t>(gn) * KB + b]) : 0;
    }
  };

  int32_t acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  const int r0 = m0 + g, r1 = r0 + 8;
  const int mex0 = (r0 < M) ? static_cast<int>(max_ex[r0]) : 0;
  const int mex1 = (r1 < M) ? static_cast<int>(max_ex[r1]) : 0;
  int mew[2][2];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int c0 = n0 + wn + nt * 8 + t4 * 2;
    mew[nt][0] = (c0 < N) ? static_cast<int>(max_ew[c0]) : 0;
    mew[nt][1] = (c0 + 1 < N) ? static_cast<int>(max_ew[c0 + 1]) : 0;
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;

  load_stage(0, 0);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  for (int b = 0; b < KB; ++b) {
    const int st = b & 1, nst = st ^ 1;
    if (b + 1 < KB) {
      load_stage(nst, b + 1);
      cp_commit();
    }
    const uint32_t sCur = sbase + st * STAGE_BYTES;
    int32_t d[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    uint32_t af[4], bf[2][2];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      int ca = kk * 2 + a_ch_l;
      ldsm_x4(af[0], af[1], af[2], af[3], sCur + a_row_l * BK + (swz8(a_row_l, ca) << 4));
      int rb = wn + b_row_l, cb = kk * 2 + b_ch_l;
      ldsm_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], sCur + A_BYTES + rb * BK + (swz8(rb, cb) << 4));
      mma_s8_acc(d[0], af, bf[0][0], bf[0][1]);
      mma_s8_acc(d[1], af, bf[1][0], bf[1][1]);
    }

    const uint16_t* sSx = reinterpret_cast<const uint16_t*>(smem + st * STAGE_BYTES + A_BYTES + B_BYTES);
    const uint16_t* sSw = sSx + BM;
    uint16_t sx0 = sSx[g], sx1 = sSx[g + 8];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int c_lo = wn + nt * 8 + t4 * 2;
      uint16_t sw0 = sSw[c_lo], sw1 = sSw[c_lo + 1];
      acc[nt][0] += fx32_align_term(d[nt][0], sx0, sw0, mex0 + mew[nt][0], q_shift);
      acc[nt][1] += fx32_align_term(d[nt][1], sx0, sw1, mex0 + mew[nt][1], q_shift);
      acc[nt][2] += fx32_align_term(d[nt][2], sx1, sw0, mex1 + mew[nt][0], q_shift);
      acc[nt][3] += fx32_align_term(d[nt][3], sx1, sw1, mex1 + mew[nt][1], q_shift);
    }

    if (b + 1 < KB) {
      cp_wait<0>();
      __syncthreads();
    }
  }

#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int c0 = n0 + wn + nt * 8 + t4 * 2, c1 = c0 + 1;
    if (r0 < M) {
      if (c0 < N) Acc[static_cast<size_t>(r0) * N + c0] = acc[nt][0];
      if (c1 < N) Acc[static_cast<size_t>(r0) * N + c1] = acc[nt][1];
    }
    if (r1 < M) {
      if (c0 < N) Acc[static_cast<size_t>(r1) * N + c0] = acc[nt][2];
      if (c1 < N) Acc[static_cast<size_t>(r1) * N + c1] = acc[nt][3];
    }
  }
}

__global__ void zipdet_fx32_dequant_kernel(
    const int32_t* __restrict__ Acc,
    const uint8_t* __restrict__ max_ex,
    const uint8_t* __restrict__ max_ew,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int q_shift) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = static_cast<int64_t>(M) * N;
  if (idx >= total) return;
  int m = static_cast<int>(idx / N);
  int n = static_cast<int>(idx % N);
  int32_t a = Acc[idx];
  if (a == 0) {
    Y[idx] = __float2bfloat16(0.0f);
    return;
  }
  int exp_shift = static_cast<int>(max_ex[m]) + static_cast<int>(max_ew[n]) - 268 + q_shift;
  float val = scale_pow2_ieee(static_cast<float>(a), exp_shift);
  Y[idx] = __float2bfloat16(val);
}

// =========================================================================
// 3. Batch-Invariant & Position-Invariant Deterministic RMSNorm (and Gain-Free Unit RMSNorm)
// =========================================================================
__global__ void zipdet_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int Rows, int H, float eps, bool unit_gain) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  if (row >= Rows) return;

  const __nv_bfloat16* xr = X + static_cast<int64_t>(row) * H;
  __nv_bfloat16* yr = Y + static_cast<int64_t>(row) * H;

  float sum = 0.0f;
  for (int c = tid; c < H; c += blockDim.x) {
    float v = __bfloat162float(xr[c]);
    sum = ieee_add(sum, ieee_mul(v, v));
  }
  __shared__ float s_part[256];
  s_part[tid] = sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_part[tid] = ieee_add(s_part[tid], s_part[tid + stride]);
    }
    __syncthreads();
  }
  float inv_rms = rsqrtf(ieee_add(ieee_div(s_part[0], static_cast<float>(H)), eps));
  if (unit_gain) {
    for (int c = tid; c < H; c += blockDim.x) {
      float v = __bfloat162float(xr[c]);
      yr[c] = __float2bfloat16(ieee_mul(v, inv_rms));
    }
  } else {
    for (int c = tid; c < H; c += blockDim.x) {
      float v = __bfloat162float(xr[c]);
      float w = __bfloat162float(W[c]);
      yr[c] = __float2bfloat16(ieee_mul(ieee_mul(v, inv_rms), w));
    }
  }
}

// =========================================================================
// 4. Batch-, Chunk-, and Spec-Verify-Invariant Deterministic Causal GQA Attention
// =========================================================================
__global__ void zipdet_attn_causal_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int B, int Hq, int Hkv, int Sq, int Skv, int D, int q_offset, float scale) {
  int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int total_q = B * Hq * Sq;
  if (global_warp >= total_q) return;

  int qi = global_warp % Sq;
  int tmp = global_warp / Sq;
  int hq = tmp % Hq;
  int bi = tmp / Hq;
  int gqa = Hq / Hkv;
  int hkv = hq / gqa;
  int abs_pos = q_offset + qi;
  int kv_len = min(abs_pos + 1, Skv);

  const __nv_bfloat16* q_ptr = Q + ((static_cast<int64_t>(bi) * Hq + hq) * Sq + qi) * D;
  const __nv_bfloat16* k_base = K + (static_cast<int64_t>(bi) * Hkv + hkv) * Skv * D;
  const __nv_bfloat16* v_base = V + (static_cast<int64_t>(bi) * Hkv + hkv) * Skv * D;
  __nv_bfloat16* o_ptr = O + ((static_cast<int64_t>(bi) * Hq + hq) * Sq + qi) * D;

  float q_reg[8], o_reg[8];
  int d_per_lane = D >> 5;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < d_per_lane) {
      q_reg[i] = __bfloat162float(q_ptr[lane + i * 32]);
      o_reg[i] = 0.0f;
    }
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;

  for (int ki = 0; ki < kv_len; ++ki) {
    const __nv_bfloat16* kp = k_base + static_cast<int64_t>(ki) * D;
    const __nv_bfloat16* vp = v_base + static_cast<int64_t>(ki) * D;

    float dot_lane = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < d_per_lane) {
        dot_lane = ieee_add(dot_lane, ieee_mul(q_reg[i], __bfloat162float(kp[lane + i * 32])));
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      dot_lane = ieee_add(dot_lane, __shfl_xor_sync(0xffffffffu, dot_lane, off));
    }
    float s = ieee_mul(dot_lane, scale);
    float m_new = fmaxf(m_max, s);
    float alpha = (ki == 0) ? 0.0f : expf(m_max - m_new);
    float p = expf(s - m_new);
    l_sum = ieee_add(ieee_mul(l_sum, alpha), p);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < d_per_lane) {
        float vv = __bfloat162float(vp[lane + i * 32]);
        o_reg[i] = ieee_add(ieee_mul(o_reg[i], alpha), ieee_mul(p, vv));
      }
    }
    m_max = m_new;
  }

  float inv_l = ieee_div(1.0f, l_sum);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < d_per_lane) {
      o_ptr[lane + i * 32] = __float2bfloat16(ieee_mul(o_reg[i], inv_l));
    }
  }
}

// =========================================================================
// 5. Real SM89 BF16 Tensor Core Deterministic Baselines (for fair Exp 2!)
//    5a. tm_bf16_tc_batchinv_kernel: Thinking Machines Lab style fixed-tile
//        (128x128x64, cp.async + ldmatrix + mma.sync.m16n8k16.f32.bf16.bf16.f32,
//         zero Split-K -> ~130-150 TFLOPS, 0-ULP batch-invariant across ALL M!)
//    5b. tbik_bf16_tc_chunks_kernel + tbik_fp32_bintree_reduce_kernel:
//        TBIK (arXiv:2511.17826) style BF16-TC K_CHUNK=512 partial chunks +
//        true hierarchical binary-tree FP32 reduction (~100-135 TFLOPS,
//        0-ULP batch-invariant AND TP-size invariant!)
// =========================================================================
__device__ __forceinline__ void mma_bf16_acc(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool WRITE_FP32_CHUNK>
__global__ void __launch_bounds__(256, 1)
bf16_tc_fixed_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,  // [M, K]
    const __nv_bfloat16* __restrict__ W,  // [N, K]
    __nv_bfloat16* __restrict__ Y_bf16,   // [M, N] if !WRITE_FP32_CHUNK
    float* __restrict__ Y_fp32_chunks,    // [n_chunks, M, N] if WRITE_FP32_CHUNK
    int M, int N, int K, int K_chunk) {
  constexpr int BM = 128, BN = 128, BK_BF = 64;
  constexpr int ROW_BYTES = BK_BF * 2;  // 128 bytes = 8 x 16B chunks (exact swz8!)
  constexpr int WM = 64, WN = 32;
  constexpr int NWN = BN / WN;  // 4
  constexpr int MT = WM / 16;   // 4
  constexpr int NT = WN / 8;    // 4
  constexpr int A_BYTES = BM * ROW_BYTES;  // 16384
  constexpr int B_BYTES = BN * ROW_BYTES;  // 16384
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES;  // 32768

  extern __shared__ __align__(128) uint8_t smem[];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int wm = (warp / NWN) * WM;
  const int wn = (warp % NWN) * WN;

  int bm = blockIdx.y, bn = blockIdx.x;
  swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
  const int m0 = bm * BM;
  const int n0 = bn * BN;

  const int chunk_id = WRITE_FP32_CHUNK ? blockIdx.z : 0;
  const int k_start = WRITE_FP32_CHUNK ? (chunk_id * K_chunk) : 0;
  const int k_len = WRITE_FP32_CHUNK ? min(K_chunk, K - k_start) : K;
  const int KTILES = k_len / BK_BF;

  const uint32_t sbase = smem_u32(smem);
  const int cr = tid >> 3;  // 0..31
  const int cc = tid & 7;   // 0..7
  const uint32_t a_dst_base = cr * ROW_BYTES + (swz8(cr, cc) << 4);
  const uint32_t b_dst_base = A_BYTES + cr * ROW_BYTES + (swz8(cr, cc) << 4);

  const uint8_t* X_b = reinterpret_cast<const uint8_t*>(X);
  const uint8_t* W_b = reinterpret_cast<const uint8_t*>(W);
  const size_t stride_bytes = static_cast<size_t>(K) * 2;

  auto load_stage = [&](int st, int kt) {
    const uint32_t s = sbase + st * STAGE_BYTES;
    const size_t k_off_bytes = static_cast<size_t>(k_start + kt * BK_BF) * 2 + cc * 16;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = cr + it * 32;
      bool ok_a = (m0 + r) < M;
      bool ok_b = (n0 + r) < N;
      cp_async16(s + a_dst_base + it * 32 * ROW_BYTES,
                 ok_a ? (X_b + static_cast<size_t>(m0 + r) * stride_bytes + k_off_bytes) : X_b, ok_a);
      cp_async16(s + b_dst_base + it * 32 * ROW_BYTES,
                 ok_b ? (W_b + static_cast<size_t>(n0 + r) * stride_bytes + k_off_bytes) : W_b, ok_b);
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8;
  const int b_ch_l = (lane >> 3) & 1;

  load_stage(0, 0);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t af[2][MT][4];
  uint32_t bf[2][NT][2];
  uint32_t sCur = sbase;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r = wm + mt * 16 + a_row_l;
    ldsm_x4(af[0][mt][0], af[0][mt][1], af[0][mt][2], af[0][mt][3],
            sCur + r * ROW_BYTES + (swz8(r, a_ch_l) << 4));
  }
#pragma unroll
  for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
    int r = wn + nt2 * 16 + b_row_l;
    ldsm_x4(bf[0][2 * nt2][0], bf[0][2 * nt2][1], bf[0][2 * nt2 + 1][0], bf[0][2 * nt2 + 1][1],
            sCur + A_BYTES + r * ROW_BYTES + (swz8(r, b_ch_l) << 4));
  }

  for (int kt = 0; kt < KTILES; ++kt) {
    const int st = kt & 1;
    const int nst = st ^ 1;
    if (kt + 1 < KTILES) {
      load_stage(nst, kt + 1);
      cp_commit();
    }

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int cur = kk & 1;
      const int nxt = cur ^ 1;
      if (kk < 3) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          int r = wm + mt * 16 + a_row_l;
          int c = (kk + 1) * 2 + a_ch_l;
          ldsm_x4(af[nxt][mt][0], af[nxt][mt][1], af[nxt][mt][2], af[nxt][mt][3],
                  sCur + r * ROW_BYTES + (swz8(r, c) << 4));
        }
#pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
          int r = wn + nt2 * 16 + b_row_l;
          int c = (kk + 1) * 2 + b_ch_l;
          ldsm_x4(bf[nxt][2 * nt2][0], bf[nxt][2 * nt2][1], bf[nxt][2 * nt2 + 1][0], bf[nxt][2 * nt2 + 1][1],
                  sCur + A_BYTES + r * ROW_BYTES + (swz8(r, c) << 4));
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int n = (mt & 1) ? (NT - 1 - nt) : nt;
          mma_bf16_acc(acc[mt][n], af[cur][mt], bf[cur][n][0], bf[cur][n][1]);
        }
      }
    }

    if (kt + 1 < KTILES) {
      cp_wait<0>();
      __syncthreads();
      sCur = sbase + nst * STAGE_BYTES;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r = wm + mt * 16 + a_row_l;
        ldsm_x4(af[0][mt][0], af[0][mt][1], af[0][mt][2], af[0][mt][3],
                sCur + r * ROW_BYTES + (swz8(r, a_ch_l) << 4));
      }
#pragma unroll
      for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
        int r = wn + nt2 * 16 + b_row_l;
        ldsm_x4(bf[0][2 * nt2][0], bf[0][2 * nt2][1], bf[0][2 * nt2 + 1][0], bf[0][2 * nt2 + 1][1],
                sCur + A_BYTES + r * ROW_BYTES + (swz8(r, b_ch_l) << 4));
      }
    }
  }

  if constexpr (WRITE_FP32_CHUNK) {
    float* out_chunk = Y_fp32_chunks + static_cast<size_t>(chunk_id) * M * N;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
      bool ok0 = r0 < M, ok1 = r1 < M;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int c0 = n0 + wn + nt * 8 + t4 * 2, c1 = c0 + 1;
        if (ok0) {
          if (c0 < N) out_chunk[static_cast<size_t>(r0) * N + c0] = acc[mt][nt][0];
          if (c1 < N) out_chunk[static_cast<size_t>(r0) * N + c1] = acc[mt][nt][1];
        }
        if (ok1) {
          if (c0 < N) out_chunk[static_cast<size_t>(r1) * N + c0] = acc[mt][nt][2];
          if (c1 < N) out_chunk[static_cast<size_t>(r1) * N + c1] = acc[mt][nt][3];
        }
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int r0 = m0 + wm + mt * 16 + g, r1 = r0 + 8;
      bool ok0 = r0 < M, ok1 = r1 < M;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int c0 = n0 + wn + nt * 8 + t4 * 2, c1 = c0 + 1;
        if (c1 < N) {
          if (ok0) *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + static_cast<size_t>(r0) * N + c0) = __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
          if (ok1) *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + static_cast<size_t>(r1) * N + c0) = __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
        } else if (c0 < N) {
          if (ok0) Y_bf16[static_cast<size_t>(r0) * N + c0] = __float2bfloat16(acc[mt][nt][0]);
          if (ok1) Y_bf16[static_cast<size_t>(r1) * N + c0] = __float2bfloat16(acc[mt][nt][2]);
        }
      }
    }
  }
}

__global__ void tbik_fp32_bintree_reduce_kernel(
    const float* __restrict__ Chunks,  // [n_chunks, MN]
    __nv_bfloat16* __restrict__ Y,     // [MN]
    int n_chunks, int64_t MN) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= MN) return;
  float buf[32];  // supports up to K = 32 * 512 = 16,384 (or 64 for 32K)
  int n = n_chunks;
  for (int c = 0; c < n; ++c) {
    buf[c] = Chunks[static_cast<int64_t>(c) * MN + idx];
  }
  // Strict canonical binary tree reduction (TP-size & batch-size invariant!)
  while (n > 1) {
    int pairs = n >> 1;
    for (int i = 0; i < pairs; ++i) {
      buf[i] = ieee_add(buf[2 * i], buf[2 * i + 1]);
    }
    if (n & 1) {
      buf[pairs] = buf[n - 1];
      n = pairs + 1;
    } else {
      n = pairs;
    }
  }
  Y[idx] = __float2bfloat16(buf[0]);
}

}  // namespace

std::vector<torch::Tensor> zipdet_quant_cuda(torch::Tensor X) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2);
  const c10::cuda::CUDAGuard device_guard(X.device());
  auto Xc = X.contiguous();
  int Rows = static_cast<int>(Xc.size(0));
  int K = static_cast<int>(Xc.size(1));
  TORCH_CHECK(K % BK == 0, "K must be divisible by 128, got ", K);
  int KB = K / BK;
  auto qx = torch::empty({Rows, K}, torch::TensorOptions().device(X.device()).dtype(torch::kInt8));
  auto sx = torch::empty({Rows, KB}, torch::TensorOptions().device(X.device()).dtype(torch::kBFloat16));
  int total_warps = Rows * KB;
  constexpr int WARPS_PER_CTA = 4;
  int grid = (total_warps + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  auto stream = c10::cuda::getCurrentCUDAStream(X.device().index()).stream();
  zipdet_quant_vec_kernel<<<grid, WARPS_PER_CTA * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
      qx.data_ptr<int8_t>(),
      reinterpret_cast<__nv_bfloat16*>(sx.data_ptr<at::BFloat16>()),
      Rows, KB);
  return {qx, sx};
}

std::vector<torch::Tensor> zipdet_rmsnorm_unit_quant_cuda(torch::Tensor X, double eps) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16);
  const c10::cuda::CUDAGuard device_guard(X.device());
  auto Xc = X.contiguous();
  int H = static_cast<int>(Xc.size(-1));
  int Rows = static_cast<int>(Xc.numel() / H);
  TORCH_CHECK(H % BK == 0, "H must be divisible by 128");
  auto qx = torch::empty({Rows, H}, torch::TensorOptions().device(X.device()).dtype(torch::kInt8));
  auto sx = torch::empty({Rows, H / BK}, torch::TensorOptions().device(X.device()).dtype(torch::kBFloat16));
  auto stream = c10::cuda::getCurrentCUDAStream(X.device().index()).stream();
  zipdet_rmsnorm_unit_quant_kernel<<<Rows, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
      qx.data_ptr<int8_t>(),
      reinterpret_cast<__nv_bfloat16*>(sx.data_ptr<at::BFloat16>()),
      Rows, H, static_cast<float>(eps));
  return {qx, sx};
}

torch::Tensor zipdet_gemv_cuda(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw) {
  const c10::cuda::CUDAGuard device_guard(qx.device());
  int M = static_cast<int>(qx.size(0));
  int K = static_cast<int>(qx.size(1));
  int N = static_cast<int>(qw.size(0));
  TORCH_CHECK(M >= 1 && M <= 8);
  auto Y = torch::empty({M, N}, torch::TensorOptions().device(qx.device()).dtype(torch::kBFloat16));
  constexpr int ROWS_PER_CTA = 4;
  int grid = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
  auto stream = c10::cuda::getCurrentCUDAStream(qx.device().index()).stream();
  zipdet_gemv_dp4a_kernel<ROWS_PER_CTA><<<grid, ROWS_PER_CTA * 32, 0, stream>>>(
      qx.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sx.data_ptr<at::BFloat16>()),
      qw.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      M, N, K);
  return Y;
}

torch::Tensor zipdet_gemm_tc_smallm_cuda(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw) {
  const c10::cuda::CUDAGuard device_guard(qx.device());
  int M = static_cast<int>(qx.size(0));
  int K = static_cast<int>(qx.size(1));
  int N = static_cast<int>(qw.size(0));
  auto Y = torch::empty({M, N}, torch::TensorOptions().device(qx.device()).dtype(torch::kBFloat16));
  dim3 grid((N + 31) / 32, (M + 15) / 16);
  auto stream = c10::cuda::getCurrentCUDAStream(qx.device().index()).stream();
  zipdet_gemm_tc_smallm_kernel<<<grid, 64, 0, stream>>>(
      qx.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sx.data_ptr<at::BFloat16>()),
      qw.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      M, N, K);
  return Y;
}

torch::Tensor zipdet_gemm_tc_128x128_cuda(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw) {
  const c10::cuda::CUDAGuard device_guard(qx.device());
  int M = static_cast<int>(qx.size(0));
  int K = static_cast<int>(qx.size(1));
  int N = static_cast<int>(qw.size(0));
  auto Y = torch::empty({M, N}, torch::TensorOptions().device(qx.device()).dtype(torch::kBFloat16));
  constexpr int STAGE_BYTES = 128 * 128 + 128 * 128 + (128 + 128) * 4;
  constexpr int SMEM_BYTES = 2 * STAGE_BYTES;
  static bool smem_set[8] = {false};
  int dev = qx.device().index();
  if (!smem_set[dev]) {
    cudaFuncSetAttribute(zipdet_gemm_tc_128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    smem_set[dev] = true;
  }
  dim3 grid((N + 127) / 128, (M + 127) / 128);
  auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  zipdet_gemm_tc_128x128_kernel<<<grid, 256, SMEM_BYTES, stream>>>(
      qx.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sx.data_ptr<at::BFloat16>()),
      qw.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      M, N, K);
  return Y;
}

torch::Tensor zipdet_gemm_tc_pilot64_cuda(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw) {
  const c10::cuda::CUDAGuard device_guard(qx.device());
  int M = static_cast<int>(qx.size(0));
  int K = static_cast<int>(qx.size(1));
  int N = static_cast<int>(qw.size(0));
  auto Y = torch::empty({M, N}, torch::TensorOptions().device(qx.device()).dtype(torch::kBFloat16));
  dim3 grid((N + 63) / 64, (M + 63) / 64);
  auto stream = c10::cuda::getCurrentCUDAStream(qx.device().index()).stream();
  zipdet_gemm_tc_pilot64_kernel<<<grid, 128, 0, stream>>>(
      qx.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sx.data_ptr<at::BFloat16>()),
      qw.data_ptr<int8_t>(),
      reinterpret_cast<const __nv_bfloat16*>(sw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      M, N, K);
  return Y;
}

// Smart 0-ULP dispatch: DP4A (M<=2) | Small-M 16x32 TC (small CTA grids) | 128x128 cp.async+ldmatrix TC
torch::Tensor zipdet_gemm_auto_cuda(torch::Tensor qx, torch::Tensor sx, torch::Tensor qw, torch::Tensor sw) {
  int M = static_cast<int>(qx.size(0));
  int N = static_cast<int>(qw.size(0));
  if (M <= 2) {
    return zipdet_gemv_cuda(qx, sx, qw, sw);
  }
  int ctas_128 = ((N + 127) / 128) * ((M + 127) / 128);
  if (M <= 64 && ctas_128 < 96) {
    return zipdet_gemm_tc_smallm_cuda(qx, sx, qw, sw);
  }
  return zipdet_gemm_tc_128x128_cuda(qx, sx, qw, sw);
}

torch::Tensor zipdet_max_exp_cuda(torch::Tensor s_bf16) {
  const c10::cuda::CUDAGuard device_guard(s_bf16.device());
  auto sc = s_bf16.contiguous();
  int Rows = static_cast<int>(sc.size(0));
  int KB = static_cast<int>(sc.size(1));
  auto out = torch::empty({Rows}, torch::TensorOptions().device(sc.device()).dtype(torch::kUInt8));
  int grid = (Rows + 255) / 256;
  auto stream = c10::cuda::getCurrentCUDAStream(sc.device().index()).stream();
  zipdet_max_exp_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(sc.data_ptr<at::BFloat16>()),
      out.data_ptr<uint8_t>(), Rows, KB);
  return out;
}

torch::Tensor zipdet_gemm_fx32_partial_cuda(
    torch::Tensor qx, torch::Tensor sx, torch::Tensor max_ex,
    torch::Tensor qw, torch::Tensor sw, torch::Tensor max_ew, int64_t q_shift) {
  const c10::cuda::CUDAGuard device_guard(qx.device());
  int M = static_cast<int>(qx.size(0));
  int K_local = static_cast<int>(qx.size(1));
  int N = static_cast<int>(qw.size(0));
  auto Acc = torch::empty({M, N}, torch::TensorOptions().device(qx.device()).dtype(torch::kInt32));
  dim3 grid((N + 31) / 32, (M + 15) / 16);
  auto stream = c10::cuda::getCurrentCUDAStream(qx.device().index()).stream();
  zipdet_gemm_fx32_partial_tc_kernel<<<grid, 64, 0, stream>>>(
      qx.data_ptr<int8_t>(),
      reinterpret_cast<const uint16_t*>(sx.data_ptr<at::BFloat16>()),
      max_ex.data_ptr<uint8_t>(),
      qw.data_ptr<int8_t>(),
      reinterpret_cast<const uint16_t*>(sw.data_ptr<at::BFloat16>()),
      max_ew.data_ptr<uint8_t>(),
      Acc.data_ptr<int32_t>(),
      M, N, K_local, static_cast<int>(q_shift));
  return Acc;
}

torch::Tensor zipdet_fx32_dequant_cuda(
    torch::Tensor Acc, torch::Tensor max_ex, torch::Tensor max_ew, int64_t q_shift) {
  const c10::cuda::CUDAGuard device_guard(Acc.device());
  int M = static_cast<int>(Acc.size(0));
  int N = static_cast<int>(Acc.size(1));
  auto Y = torch::empty({M, N}, torch::TensorOptions().device(Acc.device()).dtype(torch::kBFloat16));
  int64_t total = static_cast<int64_t>(M) * N;
  int grid = static_cast<int>((total + 255) / 256);
  auto stream = c10::cuda::getCurrentCUDAStream(Acc.device().index()).stream();
  zipdet_fx32_dequant_kernel<<<grid, 256, 0, stream>>>(
      Acc.data_ptr<int32_t>(), max_ex.data_ptr<uint8_t>(), max_ew.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      M, N, static_cast<int>(q_shift));
  return Y;
}

torch::Tensor zipdet_rmsnorm_cuda(torch::Tensor X, torch::Tensor W, double eps) {
  const c10::cuda::CUDAGuard device_guard(X.device());
  auto Xc = X.contiguous();
  int H = static_cast<int>(Xc.size(-1));
  int Rows = static_cast<int>(Xc.numel() / H);
  auto Y = torch::empty_like(Xc);
  auto stream = c10::cuda::getCurrentCUDAStream(X.device().index()).stream();
  zipdet_rmsnorm_kernel<<<Rows, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(W.contiguous().data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      Rows, H, static_cast<float>(eps), false);
  return Y;
}

torch::Tensor zipdet_rmsnorm_unit_cuda(torch::Tensor X, double eps) {
  const c10::cuda::CUDAGuard device_guard(X.device());
  auto Xc = X.contiguous();
  int H = static_cast<int>(Xc.size(-1));
  int Rows = static_cast<int>(Xc.numel() / H);
  auto Y = torch::empty_like(Xc);
  auto stream = c10::cuda::getCurrentCUDAStream(X.device().index()).stream();
  zipdet_rmsnorm_kernel<<<Rows, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
      nullptr,
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      Rows, H, static_cast<float>(eps), true);
  return Y;
}

torch::Tensor zipdet_attn_causal_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V, int64_t q_offset, double scale) {
  const c10::cuda::CUDAGuard device_guard(Q.device());
  auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
  int B = static_cast<int>(Qc.size(0)), Hq = static_cast<int>(Qc.size(1));
  int Sq = static_cast<int>(Qc.size(2)), D = static_cast<int>(Qc.size(3));
  int Hkv = static_cast<int>(Kc.size(1)), Skv = static_cast<int>(Kc.size(2));
  TORCH_CHECK(D % 32 == 0 && D <= 256);
  auto O = torch::empty_like(Qc);
  int total_warps = B * Hq * Sq;
  constexpr int WARPS_PER_CTA = 4;
  int grid = (total_warps + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  auto stream = c10::cuda::getCurrentCUDAStream(Q.device().index()).stream();
  zipdet_attn_causal_kernel<<<grid, WARPS_PER_CTA * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Qc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(Kc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(Vc.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
      B, Hq, Hkv, Sq, Skv, D, static_cast<int>(q_offset), static_cast<float>(scale));
  return O;
}

torch::Tensor tm_bf16_tc_batchinv_cuda(torch::Tensor X, torch::Tensor W) {
  const c10::cuda::CUDAGuard device_guard(X.device());
  auto Xc = X.contiguous(), Wc = W.contiguous();
  int M = static_cast<int>(Xc.size(0)), K = static_cast<int>(Xc.size(1));
  int N = static_cast<int>(Wc.size(0));
  TORCH_CHECK(K % 64 == 0, "K must be divisible by 64");
  auto Y = torch::empty({M, N}, torch::TensorOptions().device(X.device()).dtype(torch::kBFloat16));
  constexpr int SMEM_BYTES = 2 * (128 * 128 + 128 * 128);  // 65536
  static bool smem_set_tm[8] = {false};
  int dev = X.device().index();
  if (!smem_set_tm[dev]) {
    cudaFuncSetAttribute(bf16_tc_fixed_gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    smem_set_tm[dev] = true;
  }
  dim3 grid((N + 127) / 128, (M + 127) / 128, 1);
  auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  bf16_tc_fixed_gemm_kernel<false><<<grid, 256, SMEM_BYTES, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      nullptr, M, N, K, K);
  return Y;
}

torch::Tensor tbik_bf16_tc_tree_gemm_cuda(torch::Tensor X, torch::Tensor W, torch::Tensor workspace) {
  const c10::cuda::CUDAGuard device_guard(X.device());
  auto Xc = X.contiguous(), Wc = W.contiguous();
  int M = static_cast<int>(Xc.size(0)), K = static_cast<int>(Xc.size(1));
  int N = static_cast<int>(Wc.size(0));
  constexpr int K_CHUNK = 512;
  TORCH_CHECK(K % K_CHUNK == 0 && (K / K_CHUNK) <= 32, "K must be multiple of 512 and <= 16384");
  int n_chunks = K / K_CHUNK;
  auto Y = torch::empty({M, N}, torch::TensorOptions().device(X.device()).dtype(torch::kBFloat16));
  constexpr int SMEM_BYTES = 2 * (128 * 128 + 128 * 128);  // 65536
  static bool smem_set_tb[8] = {false};
  int dev = X.device().index();
  if (!smem_set_tb[dev]) {
    cudaFuncSetAttribute(bf16_tc_fixed_gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    smem_set_tb[dev] = true;
  }
  dim3 grid((N + 127) / 128, (M + 127) / 128, n_chunks);
  auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  bf16_tc_fixed_gemm_kernel<true><<<grid, 256, SMEM_BYTES, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(Wc.data_ptr<at::BFloat16>()),
      nullptr, workspace.data_ptr<float>(), M, N, K, K_CHUNK);
  int64_t MN = static_cast<int64_t>(M) * N;
  int rgrid = static_cast<int>((MN + 255) / 256);
  tbik_fp32_bintree_reduce_kernel<<<rgrid, 256, 0, stream>>>(
      workspace.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()),
      n_chunks, MN);
  return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quant_cuda", &zipdet_quant_cuda, "Vectorized deterministic BK=128 INT8 quantization");
  m.def("rmsnorm_unit_quant_cuda", &zipdet_rmsnorm_unit_quant_cuda, "ZipFold fused gain-free RMSNorm + quant");
  m.def("gemv_cuda", &zipdet_gemv_cuda, "Deterministic GPU DP4A INT8->INT32 GEMV");
  m.def("gemm_tc_smallm_cuda", &zipdet_gemm_tc_smallm_cuda, "Deterministic GPU SM89 16x32 small-M INT8 TC GEMM");
  m.def("gemm_tc_cuda", &zipdet_gemm_tc_128x128_cuda, "Upgraded 128x128 cp.async+ldmatrix 2-stage INT8 TC GEMM");
  m.def("gemm_tc_pilot64_cuda", &zipdet_gemm_tc_pilot64_cuda, "Pilot 64x64 INT8 TC GEMM");
  m.def("gemm_auto_cuda", &zipdet_gemm_auto_cuda, "Auto-dispatched 0-ULP GPU GEMM/GEMV");
  m.def("max_exp_cuda", &zipdet_max_exp_cuda, "Compute per-row max BF16 scale exponent");
  m.def("gemm_fx32_partial_cuda", &zipdet_gemm_fx32_partial_cuda, "Exact INT32 partial GEMM for TP=2 AllReduce");
  m.def("fx32_dequant_cuda", &zipdet_fx32_dequant_cuda, "Exact IEEE-754 power-of-2 dequant for FX32");
  m.def("rmsnorm_cuda", &zipdet_rmsnorm_cuda, "Batch-invariant deterministic RMSNorm");
  m.def("rmsnorm_unit_cuda", &zipdet_rmsnorm_unit_cuda, "Gain-free deterministic RMSNorm for ZipFold");
  m.def("attn_causal_cuda", &zipdet_attn_causal_cuda, "Batch/Chunk/Spec-invariant deterministic Causal GQA Attention");
  m.def("tm_bf16_tc_batchinv_cuda", &tm_bf16_tc_batchinv_cuda, "Thinking Machines style fixed-tile BF16-TC batch-invariant GEMM");
  m.def("tbik_bf16_tc_tree_gemm_cuda", &tbik_bf16_tc_tree_gemm_cuda, "TBIK-style BF16-TC K=512 chunked binary-tree GEMM");
}
