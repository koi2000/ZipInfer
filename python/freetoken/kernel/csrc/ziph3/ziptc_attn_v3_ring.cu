// ZipTC-Attention V3-Ring (Zero-Copy Direct-NHD + Fused Global Smooth-K + Fused Hop-1 Merge Epilogue).
// Eliminates ~9.8 ms/layer of redundant HBM traffic in 2-GPU ZipPipe-Ring2:
//   1. k_sum_nhd: reads strided [T, H, 128] directly (e.g., stride_n=21504 from qkv.split) across 8*H CTAs.
//   2. quant_q_nhd: reads strided Q [Nq, H, 128] directly -> writes Q8 [H, Nq, 128], SQ [H, Nq, NB].
//   3. quant_kv_nhd_into: reads strided K, V [Nkv, H, 128], subtracts km_global in-register, and writes
//      (k8, sk, vt, sv) DIRECTLY into pre-allocated ZipPipe-SHM buffer `buf0` (zero permute, zero copy_!).
//   4. attn_v3_fwd<..., MERGE_NHD>: Hop 0 writes (O0, LSE0); Hop 1 fuses exact FP32 online-softmax merge
//      with (O0, LSE0) IN-REGISTER and writes final BF16 directly in contiguous NHD [Nq, H, 128] layout!
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace za3r {

constexpr int D = 128;
constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;
constexpr float LOG2_255 = 7.9943528f;
constexpr float INV_255 = 1.0f / 255.0f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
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
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int c0, int c1,
                                       int c2, int c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int c0, int c1,
                                         int c2, int c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float pow2f(int e) { return __int_as_float((e + 127) << 23); }

// -----------------------------------------------------------------------------
// Fused QK-Norm + 3D NeoX RoPE + Direct-NHD Quant-Q & Global K-Sum (Zero-Loss!)
// Replaces fused_inplace_qknorm_rope (1.04ms) + k_sum_nhd (0.25ms) + quant_q_nhd (0.39ms)
// with two single-pass kernels (~0.75ms total, -0.93ms/layer, 0 BF16 Q HBM traffic!).
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max_32(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Fused Q-Norm + NeoX RoPE + Direct Quant-Q (BKQ=128): reads strided Q[t, h, 128] ONCE,
// writes Q8[H, Nq, 128] and SQ[H, Nq, 1] directly (ZERO BF16 Q write/read!).
template <typename PosT>
__global__ void __launch_bounds__(256)
fused_qnorm_rope_quant_q_nhd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ QW,
    const __nv_bfloat16* __restrict__ CosSin,  // [S, rope_dim] BF16 (first half=cos, second half=sin)
    const PosT* __restrict__ Pos,              // [Nq]
    int8_t* __restrict__ Q8,
    float* __restrict__ SQ,
    int Nq, int H, int64_t stride_n, int64_t stride_h, int rope_dim, float eps) {
  __shared__ float sm[8][D];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long idx = (long)blockIdx.x * 8 + warp;
  const long total = (long)Nq * H;
  if (idx >= total) return;
  const int t = (int)(idx / H);
  const int h = (int)(idx - (long)t * H);
  const int half = rope_dim >> 1;

  const __nv_bfloat16* q_ptr = Q + (size_t)t * stride_n + (size_t)h * stride_h;
  float v[4];
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    int d = lane + k * 32;
    float x = __bfloat162float(q_ptr[d]);
    v[k] = x;
    sq = fmaf(x, x, sq);
  }
  const float inv_rms = rsqrtf(warp_sum_32(sq) * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    int d = lane + k * 32;
    float y = v[k] * inv_rms * __bfloat162float(QW[d]);
    sm[warp][d] = __bfloat162float(__float2bfloat16_rn(y));  // round_norm_before_rope=True
  }
  __syncwarp();

  const int64_t pos = (int64_t)Pos[t];
  const __nv_bfloat16* cs = CosSin + pos * rope_dim;
  // Rotate NeoX pairs (i, i + half) with exact BF16 product rounding matching SGLang qknorm_rope.cuh
  for (int i = lane; i < half; i += 32) {
    __nv_bfloat16 bc = cs[i], bs = cs[i + half];
    __nv_bfloat16 bx0 = __float2bfloat16_rn(sm[warp][i]);
    __nv_bfloat16 bx1 = __float2bfloat16_rn(sm[warp][i + half]);
    sm[warp][i] = __bfloat162float(__hsub(__hmul(bx0, bc), __hmul(bx1, bs)));
    sm[warp][i + half] = __bfloat162float(__hadd(__hmul(bx1, bc), __hmul(bx0, bs)));
  }
  __syncwarp();

  // Direct BKQ=128 block-aligned INT8 quantization in-register!
  float qv[4];
  float mx = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    float y = sm[warp][lane * 4 + k];
    qv[k] = y;
    mx = fmaxf(mx, fabsf(y));
  }
  mx = warp_max_32(mx);
  const bool nz = mx > 1e-12f;
  const float sc = nz ? (127.0f / mx) : 0.f;
  uint32_t f[4];
#pragma unroll
  for (int k = 0; k < 4; k++)
    f[k] = __float_as_uint(fminf(fmaxf(fmaf(qv[k], sc, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
  uint32_t packed = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
  const long out_row = (long)h * Nq + t;
  reinterpret_cast<uint32_t*>(Q8)[out_row * 32 + lane] = packed;
  if (lane == 0) SQ[out_row] = nz ? (mx * (1.0f / 127.0f)) : 0.f;
}

// Fused K-Norm + NeoX RoPE (in-place K) + Global Smooth-K Sum: grid=(H, splits), 256 threads (8 warps)!
// Reads strided K[t, h, 128] ONCE, writes normalized+rotated K in-place AND accumulates sum_out[H, 128]!
template <typename PosT>
__global__ void __launch_bounds__(256)
fused_knorm_rope_ksum_nhd_kernel(
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ KW,
    const __nv_bfloat16* __restrict__ CosSin,
    const PosT* __restrict__ Pos,
    float* __restrict__ sum_out,
    int N_total, int N_used, int H, int64_t stride_n, int64_t stride_h, int rope_dim, float eps, int splits) {
  __shared__ float sm[8][D];
  __shared__ float kacc_sm[8][D];
  const int h = blockIdx.x, sp = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int half = rope_dim >> 1;

  float kw[4];
#pragma unroll
  for (int k = 0; k < 4; k++) kw[k] = __bfloat162float(KW[lane + k * 32]);

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int t_start = sp * 8 + warp;
  const int t_step = splits * 8;
  __nv_bfloat16* h_base = K + (size_t)h * stride_h;

  for (int t = t_start; t < N_total; t += t_step) {
    __nv_bfloat16* k_ptr = h_base + (size_t)t * stride_n;
    float v[4];
    float sq = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int d = lane + k * 32;
      float x = __bfloat162float(k_ptr[d]);
      v[k] = x;
      sq = fmaf(x, x, sq);
    }
    const float inv_rms = rsqrtf(warp_sum_32(sq) * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int d = lane + k * 32;
      sm[warp][d] = __bfloat162float(__float2bfloat16_rn(v[k] * inv_rms * kw[k]));
    }
    __syncwarp();

    const int64_t pos = (int64_t)Pos[t];
    const __nv_bfloat16* cs = CosSin + pos * rope_dim;
    for (int i = lane; i < half; i += 32) {
      __nv_bfloat16 bc = cs[i], bs = cs[i + half];
      __nv_bfloat16 bx0 = __float2bfloat16_rn(sm[warp][i]);
      __nv_bfloat16 bx1 = __float2bfloat16_rn(sm[warp][i + half]);
      sm[warp][i] = __bfloat162float(__hsub(__hmul(bx0, bc), __hmul(bx1, bs)));
      sm[warp][i + half] = __bfloat162float(__hadd(__hmul(bx1, bc), __hmul(bx0, bs)));
    }
    __syncwarp();

    const bool count_it = (sum_out != nullptr) && (t < N_used);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int d = lane + k * 32;
      float y = sm[warp][d];
      k_ptr[d] = __float2bfloat16_rn(y);
      if (count_it) acc[k] += y;
    }
  }

  if (sum_out != nullptr) {
#pragma unroll
    for (int k = 0; k < 4; k++) kacc_sm[warp][lane + k * 32] = acc[k];
    __syncthreads();
    if (tid < D) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) s += kacc_sm[w][tid];
      atomicAdd(&sum_out[(size_t)h * D + tid], s);
    }
  }
}

// -----------------------------------------------------------------------------
// Zero-Copy Direct-NHD Pre-Pass Kernels (read strided [N, H, 128] directly!)
// -----------------------------------------------------------------------------

// High-occupancy split-N K-sum over strided [N, H, 128]: grid=(H, SPLITS), 256 threads/CTA.
__global__ void __launch_bounds__(256)
    k_sum_nhd(const __nv_bfloat16* __restrict__ K, float* __restrict__ sum_out,
              int N, int H, int64_t stride_n, int64_t stride_h, int splits) {
  __shared__ float sm[16][D];
  const int h = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
  const int r_id = tid >> 4, c8 = tid & 15;
  const int n_start = sp * 16 + r_id;
  const int n_step = splits * 16;
  const __nv_bfloat16* h_base = K + (size_t)h * stride_h;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int n = n_start; n < N; n += n_step) {
    uint4 v = *reinterpret_cast<const uint4*>(h_base + (size_t)n * stride_n + c8 * 8);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      acc[2 * j] += __uint_as_float(w[j] << 16);
      acc[2 * j + 1] += __uint_as_float(w[j] & 0xFFFF0000u);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) sm[r_id][c8 * 8 + j] = acc[j];
  __syncthreads();
  if (tid < D) {
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < 16; r++) s += sm[r][tid];
    atomicAdd(&sum_out[(size_t)h * D + tid], s);
  }
}

// Direct-NHD Q/K quantizer with optional in-register global mean subtraction (`mean` has shape [H, 128]).
// Reads strided X[r_in, h, d] -> writes contiguous [H, Np, 128] Q8 and [H, Np, NB] S directly!
template <int BKQ>
__global__ void quant_qk_nhd(const __nv_bfloat16* __restrict__ X, const float* __restrict__ mean,
                             int N, int Np, int H, int64_t stride_n, int64_t stride_h,
                             int8_t* __restrict__ Q8, float* __restrict__ S, float extra) {
  const long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long row_all = gid >> 4;
  const int c8 = gid & 15;
  const int h = (int)(row_all / Np);
  const int r_in = (int)(row_all - (long)h * Np);
  if (h >= H) return;
  if (r_in >= N) {
    if ((c8 % (BKQ / 8)) == 0) S[row_all * (D / BKQ) + c8 / (BKQ / 8)] = 0.f;
    return;
  }
  uint4 v = *reinterpret_cast<const uint4*>(X + (size_t)r_in * stride_n + (size_t)h * stride_h + c8 * 8);
  const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
  float x[8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    x[2 * j] = __uint_as_float(w[j] << 16);
    x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
  if (mean) {
    const float* mrow = mean + (size_t)h * D + c8 * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) x[j] -= mrow[j];
  }
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) mx = fmaxf(mx, fabsf(x[j]));
#pragma unroll
  for (int o = 1; o < BKQ / 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const bool nz = mx > 1e-12f;
  const float s = nz ? (127.0f / mx) : 0.f;
  uint32_t f[8];
#pragma unroll
  for (int j = 0; j < 8; j++)
    f[j] = __float_as_uint(fminf(fmaxf(fmaf(x[j], s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
  uint2 q;
  q.x = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
  q.y = __byte_perm(__byte_perm(f[4], f[5], 0x0040), __byte_perm(f[6], f[7], 0x0040), 0x5410);
  reinterpret_cast<uint2*>(Q8)[row_all * 16 + c8] = q;
  if ((c8 % (BKQ / 8)) == 0) S[row_all * (D / BKQ) + c8 / (BKQ / 8)] = (nz ? (mx * (1.0f / 127.0f)) : 0.f) * extra;
}

__device__ __forceinline__ int vperm(int p) {
  int s = p >> 5, pp = p & 31, half = pp >> 4, q = pp & 15, t = q >> 2, r = q & 3, jj = r >> 1, e = r & 1;
  return 8 * (4 * s + 2 * half + jj) + 2 * t + e;
}

// Direct-NHD V quantizer reading strided V [N, H, 128] -> writes Vt [H, Np/128, 128, 128] & SV directly!
template <int BKV>
__global__ void __launch_bounds__(128, 2)
    quant_v_nhd(const __nv_bfloat16* __restrict__ V, int N, int Np, int64_t stride_n, int64_t stride_h,
                int8_t* __restrict__ Vt, float* __restrict__ SV) {
  __shared__ __nv_bfloat16 tile[BKV][D + 8];
  const int h = blockIdx.y, kt = blockIdx.x, tid = threadIdx.x;
  const int ntiles = Np / BKV;
  const __nv_bfloat16* h_base = V + (size_t)h * stride_h;
  constexpr int ITERS = (BKV * (D / 8)) / 128;
#pragma unroll
  for (int it = 0; it < ITERS; it++) {
    int idx = tid + it * 128;
    int r = idx >> 4, c = idx & 15;
    int nr = kt * BKV + r;
    uint4 v = (nr < N) ? *reinterpret_cast<const uint4*>(h_base + (size_t)nr * stride_n + c * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&tile[r][c * 8]) = v;
  }
  __syncthreads();
  const int d = tid;
  float mx = 0.f;
#pragma unroll
  for (int k = 0; k < BKV; k++) mx = fmaxf(mx, fabsf(__bfloat162float(tile[k][d])));
  const bool nz = mx > 1e-12f;
  const float s = nz ? (127.0f / mx) : 0.f;
  SV[((size_t)h * ntiles + kt) * D + d] = nz ? (mx * (1.0f / 127.0f)) : 0.f;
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
        f[u] = __float_as_uint(fminf(fmaxf(fmaf(x, s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
      }
      out[i] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
    }
    dst[c4] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// Legacy HND kernels kept for backward compatibility / unit testing
__global__ void __launch_bounds__(256)
    k_mean_vec(const uint4* __restrict__ K, float* __restrict__ mean, int N) {
  __shared__ float sm[16][D];
  const int bh = blockIdx.x, tid = threadIdx.x;
  const int r_id = tid >> 4, c8 = tid & 15;
  const uint4* base = K + (size_t)bh * N * 16;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int n = r_id; n < N; n += 16) {
    uint4 v = base[(size_t)n * 16 + c8];
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      acc[2 * j] += __uint_as_float(w[j] << 16);
      acc[2 * j + 1] += __uint_as_float(w[j] & 0xFFFF0000u);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) sm[r_id][c8 * 8 + j] = acc[j];
  __syncthreads();
  if (tid < D) {
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < 16; r++) s += sm[r][tid];
    mean[(size_t)bh * D + tid] = s / (float)N;
  }
}

template <int BKQ>
__global__ void quant_qk_v3(const uint4* __restrict__ X, const float* __restrict__ mean, int N, int Np,
                            int8_t* __restrict__ Q8, float* __restrict__ S, float extra, int BH) {
  const long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long row_all = gid >> 4;
  const int c8 = gid & 15;
  const int bh = (int)(row_all / Np);
  const int r_in = (int)(row_all - (long)bh * Np);
  if (bh >= BH) return;
  if (r_in >= N) {
    if ((c8 % (BKQ / 8)) == 0) S[row_all * (D / BKQ) + c8 / (BKQ / 8)] = 0.f;
    return;
  }
  const long x_idx = ((long)bh * N + r_in) * 16 + c8;
  uint4 v = X[x_idx];
  const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
  float x[8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    x[2 * j] = __uint_as_float(w[j] << 16);
    x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
  if (mean) {
    const float* mrow = mean + (size_t)bh * D + c8 * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) x[j] -= mrow[j];
  }
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) mx = fmaxf(mx, fabsf(x[j]));
#pragma unroll
  for (int o = 1; o < BKQ / 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const bool nz = mx > 1e-12f;
  const float s = nz ? (127.0f / mx) : 0.f;
  uint32_t f[8];
#pragma unroll
  for (int j = 0; j < 8; j++)
    f[j] = __float_as_uint(fminf(fmaxf(fmaf(x[j], s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
  uint2 q;
  q.x = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
  q.y = __byte_perm(__byte_perm(f[4], f[5], 0x0040), __byte_perm(f[6], f[7], 0x0040), 0x5410);
  reinterpret_cast<uint2*>(Q8)[row_all * 16 + c8] = q;
  if ((c8 % (BKQ / 8)) == 0) S[row_all * (D / BKQ) + c8 / (BKQ / 8)] = (nz ? (mx * (1.0f / 127.0f)) : 0.f) * extra;
}

template <int BKV>
__global__ void __launch_bounds__(128, 2)
    quant_v_v3(const __nv_bfloat16* __restrict__ V, int N, int Np, int8_t* __restrict__ Vt, float* __restrict__ SV) {
  __shared__ __nv_bfloat16 tile[BKV][D + 8];
  const int bh = blockIdx.y, kt = blockIdx.x, tid = threadIdx.x;
  const int ntiles = Np / BKV;
  const __nv_bfloat16* src = V + ((size_t)bh * N + kt * BKV) * D;
  constexpr int ITERS = (BKV * (D / 8)) / 128;
#pragma unroll
  for (int it = 0; it < ITERS; it++) {
    int idx = tid + it * 128;
    int r = idx >> 4, c = idx & 15;
    uint4 v = (kt * BKV + r < N) ? *reinterpret_cast<const uint4*>(src + (size_t)r * D + c * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&tile[r][c * 8]) = v;
  }
  __syncthreads();
  const int d = tid;
  float mx = 0.f;
#pragma unroll
  for (int k = 0; k < BKV; k++) mx = fmaxf(mx, fabsf(__bfloat162float(tile[k][d])));
  const bool nz = mx > 1e-12f;
  const float s = nz ? (127.0f / mx) : 0.f;
  SV[((size_t)bh * ntiles + kt) * D + d] = nz ? (mx * (1.0f / 127.0f)) : 0.f;
  uint4* dst = reinterpret_cast<uint4*>(Vt + (((size_t)bh * ntiles + kt) * D + d) * BKV);
#pragma unroll
  for (int c4 = 0; c4 < BKV / 16; c4++) {
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t f[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float x = __bfloat162float(tile[vperm(c4 * 16 + i * 4 + u)][d]);
        f[u] = __float_as_uint(fminf(fmaxf(fmaf(x, s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
      }
      out[i] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
    }
    dst[c4] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// -----------------------------------------------------------------------------
// Main ZipTC Attention V3 Kernel with Optional Fused Ring-Merge & Direct-NHD Epilogue
// -----------------------------------------------------------------------------

template <int BQ, int BKV, int BKQ>
struct SmemV3 {
  static constexpr int NB = D / BKQ;
  static constexpr int K_OFF = 0;
  static constexpr int K_BYTES = BKV * D;
  static constexpr int V_OFF = K_OFF + K_BYTES;
  static constexpr int V_BYTES = D * BKV;
  static constexpr int SK_OFF = V_OFF + V_BYTES;
  static constexpr int SK_BYTES = NB * BKV * 4;
  static constexpr int SV_OFF = SK_OFF + SK_BYTES;
  static constexpr int SV_BYTES = D * 4;
  static constexpr int SQ_OFF = SV_OFF + SV_BYTES;
  static constexpr int SQ_BYTES = BQ * NB * 4;
  static constexpr int TOTAL = ((SQ_OFF + SQ_BYTES) + 127) / 128 * 128;
};

template <int CH>
__device__ __forceinline__ int vswz(int r, int c) {
  if constexpr (CH == 4) return c ^ ((r >> 1) & 3);
  else return c ^ (r & 7);
}

// MERGE_MODE:
//   0 = standard HND output O [B, H, Nq, 128] + LSE [B, H, Nq]
//   1 = Fused Hop-1 Merge + Direct NHD output O_out [B, Nq, H, 128] (merges in-register with O_prev [B, H, Nq, 128] & LSE_prev [B, H, Nq]!)
//   2 = Direct NHD output O_out [B, Nq, H, 128] (no merge, e.g. single active chunk)
template <int BQ, int BKV, int BKQ, int MERGE_MODE, int MIN_CTA>
__global__ void __launch_bounds__((BQ / 16) * 32, MIN_CTA)
    attn_v3_fwd(const int8_t* __restrict__ Q8, const float* __restrict__ SQ, const int8_t* __restrict__ K8,
                const float* __restrict__ SK, const int8_t* __restrict__ Vt, const float* __restrict__ SV,
                __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
                const __nv_bfloat16* __restrict__ O_prev, const float* __restrict__ LSE_prev,
                int H, int Hkv, int Nq, int Nkv, int Nkv_p, float pv_skip_tau) {
  using L = SmemV3<BQ, BKV, BKQ>;
  constexpr int THREADS = (BQ / 16) * 32;
  constexpr int NB = L::NB, SPB = BKQ / 32;
  constexpr int NTK = BKV / 8;
  constexpr int KST = BKV / 32;
  constexpr int VCH = BKV / 16;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int qb = blockIdx.x, h = blockIdx.y, b = blockIdx.z, hk = h / (H / Hkv);
  const size_t bh = (size_t)b * H + h, bhk = (size_t)b * Hkv + hk;
  const int q0 = qb * BQ;
  const uint32_t sbase = smem_u32(smem);
  const int8_t* Qg = Q8 + (bh * Nq + q0) * D;
  const int8_t* Kg = K8 + bhk * Nkv_p * D;
  const int8_t* Vg = Vt + bhk * (size_t)Nkv_p * D;
  const float* SKg = SK + bhk * Nkv_p * NB;
  const float* SVg = SV + bhk * (Nkv_p / BKV) * D;
  const int ntiles = (Nkv + BKV - 1) / BKV;

  // 1. Prologue: load Q into smem[0..BQ*D) and SQ into smem[SQ_OFF..]
  {
    constexpr int Q_IT = (BQ * 8) / THREADS;
#pragma unroll
    for (int it = 0; it < Q_IT; it++) {
      int i = tid + it * THREADS, r = i >> 3, c = i & 7;
      bool ok = q0 + r < Nq;
      cp_async16(sbase + r * D + ((c ^ (r & 7)) << 4),
                 ok ? (const void*)(Qg + (size_t)r * D + c * 16) : (const void*)Q8, ok);
    }
    float* sSQ = reinterpret_cast<float*>(smem + L::SQ_OFF);
    for (int idx = tid; idx < BQ * NB; idx += THREADS) {
      int r = idx / NB, bb = idx % NB;
      sSQ[idx] = (q0 + r < Nq) ? SQ[(bh * Nq + q0 + r) * NB + bb] : 0.f;
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  const int a_row_l = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch_l = lane >> 4;
  const int b_row_l = (lane & 7) + (lane >> 4) * 8, b_ch_l = (lane >> 3) & 1;
  const int wq = warp * 16;

  uint32_t qf[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    int r = wq + a_row_l, c = kk * 2 + a_ch_l;
    ldsm_x4(qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], sbase + r * D + ((c ^ (r & 7)) << 4));
  }
  __syncthreads();

  auto load_k = [&](int j) {
    const int k0 = j * BKV;
    constexpr int K_IT = (BKV * 8) / THREADS;
#pragma unroll
    for (int it = 0; it < K_IT; it++) {
      int i = tid + it * THREADS, r = i >> 3, c = i & 7;
      bool ok = k0 + r < Nkv;
      cp_async16(sbase + L::K_OFF + r * D + ((c ^ (r & 7)) << 4),
                 ok ? (const void*)(Kg + (size_t)(k0 + r) * D + c * 16) : (const void*)K8, ok);
    }
    constexpr int SK_CH = (NB * BKV) / 4;
    for (int i = tid; i < SK_CH; i += THREADS) {
      cp_async16(sbase + L::SK_OFF + i * 16, SKg + (size_t)k0 * NB + i * 4, true);
    }
  };
  auto load_v = [&](int j) {
    const int8_t* Vtile = Vg + (size_t)j * D * BKV;
    constexpr int V_IT = (D * VCH) / THREADS;
#pragma unroll
    for (int it = 0; it < V_IT; it++) {
      int i = tid + it * THREADS, r = i / VCH, c = i % VCH;
      cp_async16(sbase + L::V_OFF + r * BKV + (vswz<VCH>(r, c) << 4), Vtile + (size_t)r * BKV + c * 16, true);
    }
    if (tid < D / 4) {
      cp_async16(sbase + L::SV_OFF + tid * 16, SVg + (size_t)j * D + tid * 4, true);
    }
  };

  // Self-First circular KV traversal: hits query's local spatial-temporal peak at step=0!
  const int j_start = (ntiles > 0) ? min(ntiles - 1, q0 / BKV) : 0;
  if (ntiles > 0) {
    load_k(j_start);
    cp_commit();
  }

  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; i++)
#pragma unroll
    for (int r = 0; r < 4; r++) o[i][r] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  constexpr float LOG2E = 1.4426950408889634074f;
  float lse_floor0 = -1e30f, lse_floor1 = -1e30f;
  if constexpr (MERGE_MODE == 1) {
    const int rq0_init = q0 + wq + g, rq1_init = rq0_init + 8;
    if (LSE_prev != nullptr && pv_skip_tau > 0.f) {
      lse_floor0 = (rq0_init < Nq) ? (LSE_prev[bh * Nq + rq0_init] * LOG2E) : -1e30f;
      lse_floor1 = (rq1_init < Nq) ? (LSE_prev[bh * Nq + rq1_init] * LOG2E) : -1e30f;
    }
  }

  const uint32_t sK = sbase + L::K_OFF, sV = sbase + L::V_OFF;
  const float* skp = reinterpret_cast<const float*>(smem + L::SK_OFF);
  const float* svp = reinterpret_cast<const float*>(smem + L::SV_OFF);
  const float* sSQ0 = reinterpret_cast<const float*>(smem + L::SQ_OFF) + (wq + g) * NB;
  const float* sSQ1 = sSQ0 + 8 * NB;
  const float sq0_c = (NB == 1) ? sSQ0[0] : 0.f;
  const float sq1_c = (NB == 1) ? sSQ1[0] : 0.f;
  const float nq0_c = sq0_c * -MAGIC_F;
  const float nq1_c = sq1_c * -MAGIC_F;

  for (int step = 0; step < ntiles; step++) {
    const int j = (j_start + step < ntiles) ? (j_start + step) : (j_start + step - ntiles);
    const int j_next = (j + 1 < ntiles) ? (j + 1) : 0;
    cp_wait<0>();
    __syncthreads();
    load_v(j);
    cp_commit();

    float s[NTK][4];
#pragma unroll
    for (int nt = 0; nt < NTK; nt++)
#pragma unroll
      for (int r = 0; r < 4; r++) s[nt][r] = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; bb++) {
      const float sq0 = (NB == 1) ? sq0_c : sSQ0[bb];
      const float sq1 = (NB == 1) ? sq1_c : sSQ1[bb];
      const float nq0 = (NB == 1) ? nq0_c : (sq0 * -MAGIC_F);
      const float nq1 = (NB == 1) ? nq1_c : (sq1 * -MAGIC_F);
      constexpr int QK_CH = 4;
#pragma unroll
      for (int nt0 = 0; nt0 < NTK; nt0 += QK_CH) {
        int dq[QK_CH][4];
#pragma unroll
        for (int kk = 0; kk < SPB; kk++) {
          const int ks = bb * SPB + kk;
          uint32_t kb[QK_CH][2];
#pragma unroll
          for (int q2 = 0; q2 < QK_CH / 2; q2++) {
            int r = (nt0 / 2 + q2) * 16 + b_row_l, c = ks * 2 + b_ch_l;
            ldsm_x4(kb[2 * q2][0], kb[2 * q2][1], kb[2 * q2 + 1][0], kb[2 * q2 + 1][1],
                    sK + r * D + ((c ^ (r & 7)) << 4));
          }
#pragma unroll
          for (int q = 0; q < QK_CH; q++) {
            if (kk == 0) mma_s8(dq[q], qf[ks], kb[q][0], kb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
            else mma_s8(dq[q], qf[ks], kb[q][0], kb[q][1], dq[q][0], dq[q][1], dq[q][2], dq[q][3]);
          }
        }
#pragma unroll
        for (int q = 0; q < QK_CH; q++) {
          const int nt = nt0 + q;
          float k0v = skp[(nt * 8 + 2 * t4) * NB + bb];
          float k1v = skp[(nt * 8 + 2 * t4 + 1) * NB + bb];
          if constexpr (NB == 1) {
            s[nt][0] = fmaf(__int_as_float(dq[q][0]), sq0, nq0) * k0v;
            s[nt][1] = fmaf(__int_as_float(dq[q][1]), sq0, nq0) * k1v;
            s[nt][2] = fmaf(__int_as_float(dq[q][2]), sq1, nq1) * k0v;
            s[nt][3] = fmaf(__int_as_float(dq[q][3]), sq1, nq1) * k1v;
          } else {
            s[nt][0] = fmaf(fmaf(__int_as_float(dq[q][0]), sq0, nq0), k0v, s[nt][0]);
            s[nt][1] = fmaf(fmaf(__int_as_float(dq[q][1]), sq0, nq0), k1v, s[nt][1]);
            s[nt][2] = fmaf(fmaf(__int_as_float(dq[q][2]), sq1, nq1), k0v, s[nt][2]);
            s[nt][3] = fmaf(fmaf(__int_as_float(dq[q][3]), sq1, nq1), k1v, s[nt][3]);
          }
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
    if constexpr (BKQ == 128) {
      // V3+++ Ex2Pipe + Warp-Synchronous Mathematically-Bounded Stage-2 Online Softmax PV-Skip!
      const float ref0 = fmaxf(m0, lse_floor0), ref1 = fmaxf(m1, lse_floor1);
      const bool row_sk = (!ok0 || (tm0 - ref0 < -pv_skip_tau)) && (!ok1 || (tm1 - ref1 < -pv_skip_tau));
      const bool warp_skip = (pv_skip_tau > 0.f) && ((MERGE_MODE == 1) || (step > 0)) && __all_sync(0xffffffffu, row_sk);

      cp_wait<0>();
      __syncthreads();
      if (step + 1 < ntiles) {
        load_k(j_next);
        cp_commit();
      }

      if (!warp_skip) {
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
          for (int on = 0; on < 16; on++) {
            o[on][0] *= al0;
            o[on][1] *= al0;
          }
        }
        if (al1 != 1.0f) {
#pragma unroll
          for (int on = 0; on < 16; on++) {
            o[on][2] *= al1;
            o[on][3] *= al1;
          }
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
              int r = grp * 32 + nt2 * 16 + b_row_l, c = st * 2 + b_ch_l;
              ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                      sV + r * BKV + (vswz<VCH>(r, c) << 4));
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
    } else {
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
      float ps0 = 0.f, ps1 = 0.f;
      uint32_t pf[KST][4];
#pragma unroll
      for (int st = 0; st < KST; st++) {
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
          pf[st][2 * hh] = __byte_perm(__byte_perm(f0, f1, 0x0040), __byte_perm(f2, f3, 0x0040), 0x5410);
          pf[st][2 * hh + 1] = __byte_perm(__byte_perm(f4, f5, 0x0040), __byte_perm(f6, f7, 0x0040), 0x5410);
        }
      }
      l0 = fmaf(l0, al0, ps0 * sp0);
      l1 = fmaf(l1, al1, ps1 * sp1);

      if (al0 != 1.0f) {
#pragma unroll
        for (int on = 0; on < 16; on++) {
          o[on][0] *= al0;
          o[on][1] *= al0;
        }
      }
      if (al1 != 1.0f) {
#pragma unroll
        for (int on = 0; on < 16; on++) {
          o[on][2] *= al1;
          o[on][3] *= al1;
        }
      }

      cp_wait<0>();
      __syncthreads();
      if (step + 1 < ntiles) {
        load_k(j_next);
        cp_commit();
      }

#pragma unroll
      for (int grp = 0; grp < 4; grp++) {
        int dv[4][4];
#pragma unroll
        for (int st = 0; st < KST; st++) {
          uint32_t vb[4][2];
#pragma unroll
          for (int nt2 = 0; nt2 < 2; nt2++) {
            int r = grp * 32 + nt2 * 16 + b_row_l, c = st * 2 + b_ch_l;
            ldsm_x4(vb[2 * nt2][0], vb[2 * nt2][1], vb[2 * nt2 + 1][0], vb[2 * nt2 + 1][1],
                    sV + r * BKV + (vswz<VCH>(r, c) << 4));
          }
#pragma unroll
          for (int q = 0; q < 4; q++) {
            if (st == 0) mma_u8s8(dv[q], pf[0], vb[q][0], vb[q][1], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
            else mma_u8s8(dv[q], pf[st], vb[q][0], vb[q][1], dv[q][0], dv[q][1], dv[q][2], dv[q][3]);
          }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int on = grp * 4 + q;
          float2 v2 = *reinterpret_cast<const float2*>(svp + on * 8 + 2 * t4);
          o[on][0] = fmaf(fmaf(__int_as_float(dv[q][0]), sp0, np0), v2.x, o[on][0]);
          o[on][1] = fmaf(fmaf(__int_as_float(dv[q][1]), sp0, np0), v2.y, o[on][1]);
          o[on][2] = fmaf(fmaf(__int_as_float(dv[q][2]), sp1, np1), v2.x, o[on][2]);
          o[on][3] = fmaf(fmaf(__int_as_float(dv[q][3]), sp1, np1), v2.y, o[on][3]);
        }
      }
    }
  }

  // ---------------- Epilogue
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f, inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
  const int rq0 = q0 + wq + g, rq1 = rq0 + 8;
  constexpr float LN2 = 0.69314718055994530942f;

  if constexpr (MERGE_MODE == 1) {
    // Fused Hop-1 Online-Softmax Merge + Direct NHD [B, Nq, H, 128] Write!
    const float lse1_0 = (l0 > 0.f) ? (m0 * LN2 + logf(l0)) : -1e30f;
    const float lse1_1 = (l1 > 0.f) ? (m1 * LN2 + logf(l1)) : -1e30f;
    const float lse0_0 = (rq0 < Nq) ? LSE_prev[bh * Nq + rq0] : -1e30f;
    const float lse0_1 = (rq1 < Nq) ? LSE_prev[bh * Nq + rq1] : -1e30f;

    const float mx_0 = fmaxf(lse0_0, lse1_0);
    const float e0_0 = expf(lse0_0 - mx_0), e1_0 = expf(lse1_0 - mx_0);
    const float invs_0 = 1.f / (e0_0 + e1_0);
    const float w0_0 = e0_0 * invs_0, w1_0 = e1_0 * invs_0 * inv0;

    const float mx_1 = fmaxf(lse0_1, lse1_1);
    const float e0_1 = expf(lse0_1 - mx_1), e1_1 = expf(lse1_1 - mx_1);
    const float invs_1 = 1.f / (e0_1 + e1_1);
    const float w0_1 = e0_1 * invs_1, w1_1 = e1_1 * invs_1 * inv1;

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
    // Direct NHD [B, Nq, H, 128] output without merge
    __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
    const size_t nhd_stride = (size_t)H * D;
#pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      if (rq0 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) =
            __floats2bfloat162_rn(o[on][0] * inv0, o[on][1] * inv0);
      if (rq1 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) =
            __floats2bfloat162_rn(o[on][2] * inv1, o[on][3] * inv1);
    }
  } else {
    // Standard HND [B, H, Nq, 128] + LSE [B, H, Nq]
    __nv_bfloat16* Og = O + bh * Nq * D;
#pragma unroll
    for (int on = 0; on < 16; on++) {
      int c = on * 8 + 2 * t4;
      if (rq0 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq0 * D + c) =
            __floats2bfloat162_rn(o[on][0] * inv0, o[on][1] * inv0);
      if (rq1 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq1 * D + c) =
            __floats2bfloat162_rn(o[on][2] * inv1, o[on][3] * inv1);
    }
    if (LSE && t4 == 0) {
      if (rq0 < Nq) LSE[bh * Nq + rq0] = (l0 > 0.f) ? (m0 * LN2 + logf(l0)) : -1e30f;
      if (rq1 < Nq) LSE[bh * Nq + rq1] = (l1 > 0.f) ? (m1 * LN2 + logf(l1)) : -1e30f;
    }
  }
}

}  // namespace za3r

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>

// --- Zero-Copy Direct-NHD C++ entry points ---

void ziptc_ring_fused_qnorm_rope_quant_q_nhd(
    torch::Tensor q, torch::Tensor qw, torch::Tensor cos_sin, torch::Tensor positions,
    double eps, torch::Tensor q8, torch::Tensor sq) {
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.dim() == 3 && q.size(2) == 128 && q.stride(2) == 1);
  TORCH_CHECK(cos_sin.dtype() == torch::kBFloat16 && cos_sin.is_contiguous());
  const int Nq = (int)q.size(0), H = (int)q.size(1), rope_dim = (int)cos_sin.size(-1);
  const long total = (long)Nq * H;
  const unsigned blocks = (unsigned)((total + 7) / 8);
  auto st = at::cuda::getCurrentCUDAStream();
  if (positions.dtype() == torch::kInt32) {
    za3r::fused_qnorm_rope_quant_q_nhd_kernel<int32_t><<<blocks, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
        positions.data_ptr<int32_t>(), q8.data_ptr<int8_t>(), sq.data_ptr<float>(),
        Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps);
  } else {
    za3r::fused_qnorm_rope_quant_q_nhd_kernel<int64_t><<<blocks, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
        positions.data_ptr<int64_t>(), q8.data_ptr<int8_t>(), sq.data_ptr<float>(),
        Nq, H, q.stride(0), q.stride(1), rope_dim, (float)eps);
  }
}

void ziptc_ring_fused_knorm_rope_ksum_nhd(
    torch::Tensor k, torch::Tensor kw, torch::Tensor cos_sin, torch::Tensor positions,
    double eps, int64_t n_used, c10::optional<torch::Tensor> sum_out) {
  TORCH_CHECK(k.dtype() == torch::kBFloat16 && k.dim() == 3 && k.size(2) == 128 && k.stride(2) == 1);
  TORCH_CHECK(cos_sin.dtype() == torch::kBFloat16 && cos_sin.is_contiguous());
  const int N_total = (int)k.size(0), H = (int)k.size(1), rope_dim = (int)cos_sin.size(-1);
  float* sum_ptr = nullptr;
  if (sum_out.has_value() && sum_out.value().numel() > 0) {
    sum_out.value().zero_();
    sum_ptr = sum_out.value().data_ptr<float>();
  }
  const int splits = 16;
  dim3 grid(H, splits);
  auto st = at::cuda::getCurrentCUDAStream();
  if (positions.dtype() == torch::kInt32) {
    za3r::fused_knorm_rope_ksum_nhd_kernel<int32_t><<<grid, 256, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
        positions.data_ptr<int32_t>(), sum_ptr,
        N_total, (int)n_used, H, k.stride(0), k.stride(1), rope_dim, (float)eps, splits);
  } else {
    za3r::fused_knorm_rope_ksum_nhd_kernel<int64_t><<<grid, 256, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>()),
        positions.data_ptr<int64_t>(), sum_ptr,
        N_total, (int)n_used, H, k.stride(0), k.stride(1), rope_dim, (float)eps, splits);
  }
}

void ziptc_ring_k_sum_nhd(torch::Tensor k, int64_t n_used, torch::Tensor sum_out) {
  TORCH_CHECK(k.dtype() == torch::kBFloat16 && k.dim() == 3 && k.size(2) == 128 && k.stride(2) == 1);
  sum_out.zero_();
  if (n_used <= 0) return;
  const int H = k.size(1);
  const int splits = 8;
  dim3 grid(H, splits);
  za3r::k_sum_nhd<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      sum_out.data_ptr<float>(), (int)n_used, H, k.stride(0), k.stride(1), splits);
}

void ziptc_ring_quant_q_nhd_into(torch::Tensor q, int64_t bkq, torch::Tensor q8, torch::Tensor sq) {
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.dim() == 3 && q.size(2) == 128 && q.stride(2) == 1);
  const int Nq = q.size(0), H = q.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  int th = 256;
  long nq = (long)H * Nq * 16;
  auto go = [&](auto kern) {
    kern<<<(unsigned)((nq + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()), nullptr,
        Nq, Nq, H, q.stride(0), q.stride(1),
        q8.data_ptr<int8_t>(), sq.data_ptr<float>(), 1.f);
  };
  if (bkq == 32) go(za3r::quant_qk_nhd<32>);
  else if (bkq == 64) go(za3r::quant_qk_nhd<64>);
  else go(za3r::quant_qk_nhd<128>);
}

void ziptc_ring_quant_kv_nhd_into(torch::Tensor k, torch::Tensor v, int64_t n_used, int64_t bkq,
                                  c10::optional<torch::Tensor> km_global, double sm_scale,
                                  torch::Tensor k8, torch::Tensor sk, torch::Tensor vt, torch::Tensor sv) {
  TORCH_CHECK(k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16 && k.dim() == 3 && v.dim() == 3);
  TORCH_CHECK(k.size(2) == 128 && v.size(2) == 128 && k.stride(2) == 1 && v.stride(2) == 1);
  const int H = k.size(1), Np = k8.size(2);
  const float* kmp = (km_global.has_value() && km_global.value().numel() > 0)
                         ? km_global.value().data_ptr<float>()
                         : nullptr;
  const float k_extra = (float)(sm_scale * 1.4426950408889634);
  auto st = at::cuda::getCurrentCUDAStream();
  int th = 256;
  long nk = (long)H * Np * 16;
  auto go = [&](auto kern) {
    kern<<<(unsigned)((nk + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()), kmp,
        (int)n_used, Np, H, k.stride(0), k.stride(1),
        k8.data_ptr<int8_t>(), sk.data_ptr<float>(), k_extra);
  };
  if (bkq == 32) go(za3r::quant_qk_nhd<32>);
  else if (bkq == 64) go(za3r::quant_qk_nhd<64>);
  else go(za3r::quant_qk_nhd<128>);

  dim3 vg(Np / 128, H);
  za3r::quant_v_nhd<128><<<vg, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      (int)n_used, Np, v.stride(0), v.stride(1),
      vt.data_ptr<int8_t>(), sv.data_ptr<float>());
}

template <int BQ, int BKQ, int MERGE_MODE, int MIN_CTA>
static void launch_a3r_m(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk,
                         torch::Tensor vt, torch::Tensor sv, torch::Tensor O,
                         float* lse_ptr, const __nv_bfloat16* op_ptr, const float* lp_ptr,
                         int B, int H, int Hkv, int Nq, int Nkv, int Nkv_p, float pv_skip_tau) {
  constexpr int BKV = 128;
  constexpr int SM = za3r::SmemV3<BQ, BKV, BKQ>::TOTAL;
  constexpr int TH = (BQ / 16) * 32;
  auto kern = za3r::attn_v3_fwd<BQ, BKV, BKQ, MERGE_MODE, MIN_CTA>;
  static bool a = false;
  if (!a) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    a = true;
  }
  dim3 grid((Nq + BQ - 1) / BQ, H, B);
  kern<<<grid, TH, SM, at::cuda::getCurrentCUDAStream()>>>(
      q8.data_ptr<int8_t>(), sq.data_ptr<float>(), k8.data_ptr<int8_t>(), sk.data_ptr<float>(),
      vt.data_ptr<int8_t>(), sv.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
      lse_ptr, op_ptr, lp_ptr, H, Hkv, Nq, Nkv, Nkv_p, pv_skip_tau);
}

void ziptc_ring_attn_fwd_into_opt(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk,
                                  torch::Tensor vt, torch::Tensor sv, torch::Tensor O,
                                  c10::optional<torch::Tensor> LSE,
                                  c10::optional<torch::Tensor> O_prev,
                                  c10::optional<torch::Tensor> LSE_prev,
                                  int64_t Nkv, int64_t bkq, int64_t merge_mode, double pv_skip_tau) {
  const int B = q8.size(0), H = q8.size(1), Nq = q8.size(2), Hkv = k8.size(1), Nkv_p = k8.size(2);
  float* lse_ptr = (LSE.has_value() && LSE.value().numel() > 0) ? LSE.value().data_ptr<float>() : nullptr;
  const __nv_bfloat16* op_ptr = (O_prev.has_value() && O_prev.value().numel() > 0)
                                    ? reinterpret_cast<const __nv_bfloat16*>(O_prev.value().data_ptr<at::BFloat16>())
                                    : nullptr;
  const float* lp_ptr = (LSE_prev.has_value() && LSE_prev.value().numel() > 0)
                            ? LSE_prev.value().data_ptr<float>()
                            : nullptr;
  const float tau = (float)pv_skip_tau;
  if (merge_mode == 1) {
    if (bkq == 32) launch_a3r_m<64, 32, 1, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
    else if (bkq == 64) launch_a3r_m<64, 64, 1, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
    else launch_a3r_m<64, 128, 1, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
  } else if (merge_mode == 2) {
    if (bkq == 32) launch_a3r_m<64, 32, 2, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
    else if (bkq == 64) launch_a3r_m<64, 64, 2, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
    else launch_a3r_m<64, 128, 2, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
  } else {
    if (bkq == 32) launch_a3r_m<64, 32, 0, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
    else if (bkq == 64) launch_a3r_m<64, 64, 0, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
    else launch_a3r_m<64, 128, 0, 2>(q8, sq, k8, sk, vt, sv, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p, tau);
  }
}

void ziptc_ring_attn_fwd_into(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk,
                              torch::Tensor vt, torch::Tensor sv, torch::Tensor O,
                              c10::optional<torch::Tensor> LSE,
                              c10::optional<torch::Tensor> O_prev,
                              c10::optional<torch::Tensor> LSE_prev,
                              int64_t Nkv, int64_t bkq, int64_t merge_mode) {
  ziptc_ring_attn_fwd_into_opt(q8, sq, k8, sk, vt, sv, O, LSE, O_prev, LSE_prev, Nkv, bkq, merge_mode, 0.0);
}

// --- Legacy HND entry points preserved for compatibility ---

std::vector<torch::Tensor> ziptc_ring_quant_q(torch::Tensor q, int64_t bkq) {
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.size(3) == 128 && q.is_contiguous());
  const int B = q.size(0), H = q.size(1), Nq = q.size(2), NB = 128 / bkq;
  auto o = q.options();
  auto q8 = torch::empty({B, H, Nq, 128}, o.dtype(torch::kInt8));
  auto sq = torch::empty({B, H, Nq, NB}, o.dtype(torch::kFloat32));
  auto st = at::cuda::getCurrentCUDAStream();
  int th = 256;
  long nq = (long)B * H * Nq * 16;
  auto go = [&](auto kern) {
    kern<<<(unsigned)((nq + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const uint4*>(q.data_ptr<at::BFloat16>()), nullptr, Nq, Nq,
        q8.data_ptr<int8_t>(), sq.data_ptr<float>(), 1.f, B * H);
  };
  if (bkq == 32) go(za3r::quant_qk_v3<32>);
  else if (bkq == 64) go(za3r::quant_qk_v3<64>);
  else go(za3r::quant_qk_v3<128>);
  return {q8, sq};
}

std::vector<torch::Tensor> ziptc_ring_quant_kv(torch::Tensor k, torch::Tensor v, int64_t bkq,
                                               bool smooth_k, double sm_scale, int64_t pad_len) {
  TORCH_CHECK(k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16 && k.size(3) == 128 &&
              k.is_contiguous() && v.is_contiguous());
  constexpr int bkv = 128;
  const int B = k.size(0), Hkv = k.size(1), Nkv = k.size(2);
  const int Np = ((std::max<int>(Nkv, (int)pad_len) + bkv - 1) / bkv) * bkv;
  const int NB = 128 / bkq;
  auto o = k.options();
  auto k8 = torch::empty({B, Hkv, Np, 128}, o.dtype(torch::kInt8));
  auto sk = torch::empty({B, Hkv, Np, NB}, o.dtype(torch::kFloat32));
  auto vt = torch::empty({B, Hkv, Np / bkv, 128, bkv}, o.dtype(torch::kInt8));
  auto sv = torch::empty({B, Hkv, Np / bkv, 128}, o.dtype(torch::kFloat32));
  auto km = torch::zeros({B, Hkv, 128}, o.dtype(torch::kFloat32));
  auto st = at::cuda::getCurrentCUDAStream();

  const float* kmp = nullptr;
  if (smooth_k && Nkv > 0) {
    za3r::k_mean_vec<<<B * Hkv, 256, 0, st>>>(reinterpret_cast<const uint4*>(k.data_ptr<at::BFloat16>()),
                                              km.data_ptr<float>(), Nkv);
    kmp = km.data_ptr<float>();
  }
  const float k_extra = (float)(sm_scale * 1.4426950408889634);
  int th = 256;
  long nk = (long)B * Hkv * Np * 16;
  auto go = [&](auto kern) {
    kern<<<(unsigned)((nk + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const uint4*>(k.data_ptr<at::BFloat16>()), kmp, Nkv, Np,
        k8.data_ptr<int8_t>(), sk.data_ptr<float>(), k_extra, B * Hkv);
  };
  if (bkq == 32) go(za3r::quant_qk_v3<32>);
  else if (bkq == 64) go(za3r::quant_qk_v3<64>);
  else go(za3r::quant_qk_v3<128>);

  dim3 vg(Np / bkv, B * Hkv);
  za3r::quant_v_v3<128><<<vg, 128, 0, st>>>(reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
                                            Nkv, Np, vt.data_ptr<int8_t>(), sv.data_ptr<float>());
  return {k8, sk, vt, sv, km};
}

std::vector<torch::Tensor> ziptc_ring_attn_fwd_lse(torch::Tensor q8, torch::Tensor sq,
                                                   torch::Tensor k8, torch::Tensor sk,
                                                   torch::Tensor vt, torch::Tensor sv,
                                                   int64_t Nkv, int64_t bkq, int64_t cfg) {
  const int B = q8.size(0), H = q8.size(1), Nq = q8.size(2);
  auto o = q8.options();
  auto O = torch::empty({B, H, Nq, 128}, o.dtype(torch::kBFloat16));
  auto LSE = torch::empty({B, H, Nq}, o.dtype(torch::kFloat32));
  ziptc_ring_attn_fwd_into(q8, sq, k8, sk, vt, sv, O, LSE, c10::nullopt, c10::nullopt, Nkv, bkq, 0);
  return {O, LSE};
}
