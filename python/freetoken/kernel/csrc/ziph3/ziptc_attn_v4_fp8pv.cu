// ZipTC-Attention V4-Ring (SM89 Hybrid INT8 QK^T [660T] + FP8-E4M3->FP16 PV [660T] + Zero-Copy NHD + Fused Merge):
// Explores SM89's native `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (660.6 TFLOPS) for PV:
//   - QK^T stays exact block-aligned INT8->INT32 with Global Smooth-K (preserves sharp attention score ranking)
//   - P converts directly from ex2(s - tm) in [0, 1] to packed e4m3x2 via single PTX `cvt.rn.satfinite.e4m3x2.f32`
//   - V uses global per-channel FP8 E4M3 (scaled to [-16, 16] -> max tile sum <= 2048 << 65504, zero FP16 overflow!)
//   - Zero per-tile SV loads, zero MAGIC_I INT32->FP32 PV rescales, half the PV accumulator registers!
//   - Global per-channel `sv[H, 128]` is applied ONCE at the final NHD epilogue!
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace za4r {

constexpr int D = 128;
constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC_F = 12582912.0f;
constexpr float V_FP8_RANGE = 16.0f;
constexpr float INV_V_FP8_RANGE = 1.0f / 16.0f;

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
__device__ __forceinline__ void mma_fp8_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                            uint32_t c0, uint32_t c1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
      : "=r"(d[0]), "=r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
  uint16_t out;
  // Note: PTX cvt.rn.satfinite.e4m3x2.f32 packs (b in low byte, a in high byte) -> pass (b, a) so low byte = a!
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
  return out;
}
__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4(float a0, float a1, float a2, float a3) {
  uint16_t lo = cvt_f32x2_to_e4m3x2(a0, a1);
  uint16_t hi = cvt_f32x2_to_e4m3x2(a2, a3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float pow2f(int e) { return __int_as_float((e + 127) << 23); }

__device__ __forceinline__ int vperm(int p) {
  int s = p >> 5, pp = p & 31, half = pp >> 4, q = pp & 15, t = q >> 2, r = q & 3, jj = r >> 1, e = r & 1;
  return 8 * (4 * s + 2 * half + jj) + 2 * t + e;
}

// Compute both K sum [H, 128] (for Global Smooth-K) and V absmax [H, 128] (for Global FP8 V scale) in ONE pass!
__global__ void __launch_bounds__(256)
    ksum_vmax_nhd(const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
                  float* __restrict__ k_sum, uint32_t* __restrict__ v_max_u32,
                  int N, int H, int64_t k_sn, int64_t k_sh, int64_t v_sn, int64_t v_sh, int splits) {
  __shared__ float sm_k[16][D];
  __shared__ float sm_v[16][D];
  const int h = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
  const int r_id = tid >> 4, c8 = tid & 15;
  const int n_start = sp * 16 + r_id;
  const int n_step = splits * 16;
  const __nv_bfloat16* kb = K + (size_t)h * k_sh;
  const __nv_bfloat16* vb = V + (size_t)h * v_sh;
  float kacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float vmx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int n = n_start; n < N; n += n_step) {
    uint4 kv = *reinterpret_cast<const uint4*>(kb + (size_t)n * k_sn + c8 * 8);
    uint4 vv = *reinterpret_cast<const uint4*>(vb + (size_t)n * v_sn + c8 * 8);
    const uint32_t* kw = reinterpret_cast<const uint32_t*>(&kv);
    const uint32_t* vw = reinterpret_cast<const uint32_t*>(&vv);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      kacc[2 * j] += __uint_as_float(kw[j] << 16);
      kacc[2 * j + 1] += __uint_as_float(kw[j] & 0xFFFF0000u);
      vmx[2 * j] = fmaxf(vmx[2 * j], fabsf(__uint_as_float(vw[j] << 16)));
      vmx[2 * j + 1] = fmaxf(vmx[2 * j + 1], fabsf(__uint_as_float(vw[j] & 0xFFFF0000u)));
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    sm_k[r_id][c8 * 8 + j] = kacc[j];
    sm_v[r_id][c8 * 8 + j] = vmx[j];
  }
  __syncthreads();
  if (tid < D) {
    float ks = 0.f, vm = 0.f;
#pragma unroll
    for (int r = 0; r < 16; r++) {
      ks += sm_k[r][tid];
      vm = fmaxf(vm, sm_v[r][tid]);
    }
    atomicAdd(&k_sum[(size_t)h * D + tid], ks);
    // Non-negative float bit pattern is strictly monotonic as uint32 -> atomicMax works directly!
    atomicMax(&v_max_u32[(size_t)h * D + tid], __float_as_uint(vm));
  }
}

// Direct-NHD Q/K INT8 quantizer (same as V3)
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
  int E = (__float_as_int(mx) >> 23) & 0xFF;
  if (E > 237 && E < 255) E = 237;
  const float s = E >= 7 ? pow2f(133 - E) : 0.f;
  uint32_t f[8];
#pragma unroll
  for (int j = 0; j < 8; j++)
    f[j] = __float_as_uint(fminf(fmaxf(fmaf(x[j], s, MAGIC_F), MAGIC_F - 127.f), MAGIC_F + 127.f));
  uint2 q;
  q.x = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
  q.y = __byte_perm(__byte_perm(f[4], f[5], 0x0040), __byte_perm(f[6], f[7], 0x0040), 0x5410);
  reinterpret_cast<uint2*>(Q8)[row_all * 16 + c8] = q;
  if ((c8 % (BKQ / 8)) == 0) S[row_all * (D / BKQ) + c8 / (BKQ / 8)] = (E >= 7 ? pow2f(E - 133) : 0.f) * extra;
}

// Direct-NHD V -> Transposed FP8 E4M3 using global per-channel scale `sv_global [H, 128]` (where sv = vmax / 16.0)!
template <int BKV>
__global__ void __launch_bounds__(128, 2)
    quant_v_fp8_nhd(const __nv_bfloat16* __restrict__ V, const float* __restrict__ sv_global,
                    int N, int Np, int64_t stride_n, int64_t stride_h, uint8_t* __restrict__ Vt_f8) {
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
  const float sv = sv_global[(size_t)h * D + d];
  const float inv_s = (sv > 1e-12f) ? (1.0f / sv) : 0.0f;
  uint4* dst = reinterpret_cast<uint4*>(Vt_f8 + (((size_t)h * ntiles + kt) * D + d) * BKV);
#pragma unroll
  for (int c4 = 0; c4 < BKV / 16; c4++) {
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float x0 = __bfloat162float(tile[vperm(c4 * 16 + i * 4 + 0)][d]) * inv_s;
      float x1 = __bfloat162float(tile[vperm(c4 * 16 + i * 4 + 1)][d]) * inv_s;
      float x2 = __bfloat162float(tile[vperm(c4 * 16 + i * 4 + 2)][d]) * inv_s;
      float x3 = __bfloat162float(tile[vperm(c4 * 16 + i * 4 + 3)][d]) * inv_s;
      out[i] = pack_f32x4_to_e4m3x4(x0, x1, x2, x3);
    }
    dst[c4] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

template <int BQ, int BKV, int BKQ>
struct SmemV4 {
  static constexpr int NB = D / BKQ;
  static constexpr int K_OFF = 0;
  static constexpr int K_BYTES = BKV * D;
  static constexpr int V_OFF = K_OFF + K_BYTES;
  static constexpr int V_BYTES = D * BKV;
  static constexpr int SK_OFF = V_OFF + V_BYTES;
  static constexpr int SK_BYTES = NB * BKV * 4;
  static constexpr int SQ_OFF = SK_OFF + SK_BYTES;
  static constexpr int SQ_BYTES = BQ * NB * 4;
  static constexpr int TOTAL = ((SQ_OFF + SQ_BYTES) + 127) / 128 * 128;
};

template <int CH>
__device__ __forceinline__ int vswz(int r, int c) {
  if constexpr (CH == 4) return c ^ ((r >> 1) & 3);
  else return c ^ (r & 7);
}

// MERGE_MODE: 0 = HND O_unscaled + LSE (keeps sv factor out until epilogue? Actually apply sv in Mode 0/2, or in Mode 1 after merge!)
// Applying sv_global in BOTH Hop 0 and Hop 1 epilogue (or only after Hop 1 merge!) — applying ONCE in Mode 1 epilogue is cleanest
// if Hop 0 stores unscaled-by-sv O0! Let's apply sv in Mode 0 (so O0 is valid standalone attention output) & in Mode 1!
template <int BQ, int BKV, int BKQ, int MERGE_MODE, int MIN_CTA>
__global__ void __launch_bounds__((BQ / 16) * 32, MIN_CTA)
    attn_v4_fp8pv_fwd(const int8_t* __restrict__ Q8, const float* __restrict__ SQ, const int8_t* __restrict__ K8,
                      const float* __restrict__ SK, const uint8_t* __restrict__ Vt_f8, const float* __restrict__ SV_glob,
                      __nv_bfloat16* __restrict__ O, float* __restrict__ LSE,
                      const __nv_bfloat16* __restrict__ O_prev, const float* __restrict__ LSE_prev,
                      int H, int Hkv, int Nq, int Nkv, int Nkv_p) {
  using L = SmemV4<BQ, BKV, BKQ>;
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
  const uint8_t* Vg = Vt_f8 + bhk * (size_t)Nkv_p * D;
  const float* SKg = SK + bhk * Nkv_p * NB;
  const int ntiles = (Nkv + BKV - 1) / BKV;

  // Prologue: load Q & SQ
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
  const int rq0 = q0 + wq + g, rq1 = rq0 + 8;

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
    const uint8_t* Vtile = Vg + (size_t)j * D * BKV;
    constexpr int V_IT = (D * VCH) / THREADS;
#pragma unroll
    for (int it = 0; it < V_IT; it++) {
      int i = tid + it * THREADS, r = i / VCH, c = i % VCH;
      cp_async16(sbase + L::V_OFF + r * BKV + (vswz<VCH>(r, c) << 4), Vtile + (size_t)r * BKV + c * 16, true);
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
  const float* skp = reinterpret_cast<const float*>(smem + L::SK_OFF);
  const float* sSQ0 = reinterpret_cast<const float*>(smem + L::SQ_OFF) + (wq + g) * NB;
  const float* sSQ1 = sSQ0 + 8 * NB;

  for (int j = 0; j < ntiles; j++) {
    cp_wait<0>();
    __syncthreads();
    load_v(j);
    cp_commit();

    // ---------------- Phase 1: INT8 QK^T (exact same as V3!)
    float s[NTK][4];
#pragma unroll
    for (int nt = 0; nt < NTK; nt++)
#pragma unroll
      for (int r = 0; r < 4; r++) s[nt][r] = 0.f;

#pragma unroll
    for (int bb = 0; bb < NB; bb++) {
      const float sq0 = sSQ0[bb], sq1 = sSQ1[bb];
      const float nq0 = sq0 * -MAGIC_F, nq1 = sq1 * -MAGIC_F;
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

    // ---------------- Online Softmax + Direct P -> FP8 E4M3 (in [0, 1.0], ZERO sp scale needed when centered at mx!)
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
    m0 = mx0;
    m1 = mx1;

    // Directly compute p = ex2(s - mx) in [0, 1.0] -> pack via single cvt.rn.satfinite.e4m3x2.f32!
    // ZERO sp0/sp1 scale needed in PV!
    float ps0 = 0.f, ps1 = 0.f;
    uint32_t pf[KST][4];
#pragma unroll
    for (int st = 0; st < KST; st++) {
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int ja = 4 * st + 2 * hh, jb = ja + 1;
        float p0 = ex2(s[ja][0] - mx0), p1 = ex2(s[ja][1] - mx0);
        float p2 = ex2(s[jb][0] - mx0), p3 = ex2(s[jb][1] - mx0);
        float p4 = ex2(s[ja][2] - mx1), p5 = ex2(s[ja][3] - mx1);
        float p6 = ex2(s[jb][2] - mx1), p7 = ex2(s[jb][3] - mx1);
        ps0 += (p0 + p1) + (p2 + p3);
        ps1 += (p4 + p5) + (p6 + p7);
        pf[st][2 * hh]     = pack_f32x4_to_e4m3x4(p0, p1, p2, p3);
        pf[st][2 * hh + 1] = pack_f32x4_to_e4m3x4(p4, p5, p6, p7);
      }
    }
    l0 = fmaf(l0, al0, ps0);
    l1 = fmaf(l1, al1, ps1);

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
    if (j + 1 < ntiles) {
      load_k(j + 1);
      cp_commit();
    }

    // ---------------- Phase 2: Ultra-Clean FP8-E4M3 -> FP16 PV (660 TFLOPS, ZERO SV/SP rescale!)
    uint32_t dh[2][4][2];  // Double-buffered FP16 acc (ONLY 16 regs total vs 32 regs for INT32!)
    auto accum_pv = [&](int pgrp, const uint32_t (&d)[4][2]) {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int on = pgrp * 4 + q;
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[q][0]));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[q][1]));
        o[on][0] += f0.x;
        o[on][1] += f0.y;
        o[on][2] += f1.x;
        o[on][3] += f1.y;
      }
    };
#pragma unroll
    for (int grp = 0; grp <= 4; grp++) {
      if (grp < 4) {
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
            if (st == 0) mma_fp8_f16(dh[grp & 1][q], pf[0], vb[q][0], vb[q][1], 0u, 0u);
            else mma_fp8_f16(dh[grp & 1][q], pf[st], vb[q][0], vb[q][1], dh[grp & 1][q][0], dh[grp & 1][q][1]);
          }
          if (grp > 0 && st == 0) accum_pv(grp - 1, dh[(grp - 1) & 1]);
        }
      } else {
        accum_pv(3, dh[1]);
      }
    }
  }

  // ---------------- Epilogue (apply global SV_glob[h, d] ONCE!)
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f, inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
  constexpr float LN2 = 0.69314718055994530942f;
  const float* svg = SV_glob + bhk * D;

  if constexpr (MERGE_MODE == 1) {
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
      float2 sv2 = *reinterpret_cast<const float2*>(svg + c);
      if (rq0 < Nq) {
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq0 * D + c));
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) =
            __floats2bfloat162_rn(fmaf(w0_0, p0.x, (w1_0 * o[on][0]) * sv2.x),
                                  fmaf(w0_0, p0.y, (w1_0 * o[on][1]) * sv2.y));
      }
      if (rq1 < Nq) {
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Op + (size_t)rq1 * D + c));
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) =
            __floats2bfloat162_rn(fmaf(w0_1, p1.x, (w1_1 * o[on][2]) * sv2.x),
                                  fmaf(w0_1, p1.y, (w1_1 * o[on][3]) * sv2.y));
      }
    }
  } else if constexpr (MERGE_MODE == 2) {
    __nv_bfloat16* Onhd = O + (size_t)b * Nq * H * D + (size_t)h * D;
    const size_t nhd_stride = (size_t)H * D;
#pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      float2 sv2 = *reinterpret_cast<const float2*>(svg + c);
      if (rq0 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq0 * nhd_stride + c) =
            __floats2bfloat162_rn(o[on][0] * inv0 * sv2.x, o[on][1] * inv0 * sv2.y);
      if (rq1 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Onhd + (size_t)rq1 * nhd_stride + c) =
            __floats2bfloat162_rn(o[on][2] * inv1 * sv2.x, o[on][3] * inv1 * sv2.y);
    }
  } else {
    __nv_bfloat16* Og = O + bh * Nq * D;
#pragma unroll
    for (int on = 0; on < 16; on++) {
      const int c = on * 8 + 2 * t4;
      float2 sv2 = *reinterpret_cast<const float2*>(svg + c);
      if (rq0 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq0 * D + c) =
            __floats2bfloat162_rn(o[on][0] * inv0 * sv2.x, o[on][1] * inv0 * sv2.y);
      if (rq1 < Nq)
        *reinterpret_cast<__nv_bfloat162*>(Og + (size_t)rq1 * D + c) =
            __floats2bfloat162_rn(o[on][2] * inv1 * sv2.x, o[on][3] * inv1 * sv2.y);
    }
    if (LSE && t4 == 0) {
      if (rq0 < Nq) LSE[bh * Nq + rq0] = (l0 > 0.f) ? (m0 * LN2 + logf(l0)) : -1e30f;
      if (rq1 < Nq) LSE[bh * Nq + rq1] = (l1 > 0.f) ? (m1 * LN2 + logf(l1)) : -1e30f;
    }
  }
}

}  // namespace za4r

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>

void ziptc_v4_ksum_vmax_nhd(torch::Tensor k, torch::Tensor v, int64_t n_used,
                            torch::Tensor k_sum, torch::Tensor v_max) {
  k_sum.zero_();
  v_max.zero_();
  if (n_used <= 0) return;
  const int H = k.size(1), splits = 8;
  za4r::ksum_vmax_nhd<<<dim3(H, splits), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      k_sum.data_ptr<float>(), reinterpret_cast<uint32_t*>(v_max.data_ptr<float>()),
      (int)n_used, H, k.stride(0), k.stride(1), v.stride(0), v.stride(1), splits);
}

void ziptc_v4_quant_q_nhd_into(torch::Tensor q, int64_t bkq, torch::Tensor q8, torch::Tensor sq) {
  const int Nq = q.size(0), H = q.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  int th = 256;
  long nq = (long)H * Nq * 16;
  auto go = [&](auto kern) {
    kern<<<(unsigned)((nq + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()), nullptr,
        Nq, Nq, H, q.stride(0), q.stride(1), q8.data_ptr<int8_t>(), sq.data_ptr<float>(), 1.f);
  };
  if (bkq == 64) go(za4r::quant_qk_nhd<64>);
  else go(za4r::quant_qk_nhd<128>);
}

void ziptc_v4_quant_kv_nhd_into(torch::Tensor k, torch::Tensor v, int64_t n_used, int64_t bkq,
                                c10::optional<torch::Tensor> km_global, torch::Tensor sv_global,
                                double sm_scale, torch::Tensor k8, torch::Tensor sk, torch::Tensor vt_f8) {
  const int H = k.size(1), Np = k8.size(2);
  const float* kmp = (km_global.has_value() && km_global.value().numel() > 0) ? km_global.value().data_ptr<float>() : nullptr;
  const float k_extra = (float)(sm_scale * 1.4426950408889634);
  auto st = at::cuda::getCurrentCUDAStream();
  int th = 256;
  long nk = (long)H * Np * 16;
  auto go = [&](auto kern) {
    kern<<<(unsigned)((nk + th - 1) / th), th, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()), kmp,
        (int)n_used, Np, H, k.stride(0), k.stride(1), k8.data_ptr<int8_t>(), sk.data_ptr<float>(), k_extra);
  };
  if (bkq == 64) go(za4r::quant_qk_nhd<64>);
  else go(za4r::quant_qk_nhd<128>);

  dim3 vg(Np / 128, H);
  za4r::quant_v_fp8_nhd<128><<<vg, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      sv_global.data_ptr<float>(), (int)n_used, Np, v.stride(0), v.stride(1), vt_f8.data_ptr<uint8_t>());
}

template <int BQ, int BKQ, int MERGE_MODE, int MIN_CTA>
static void launch_a4r_m(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk,
                         torch::Tensor vt_f8, torch::Tensor sv_glob, torch::Tensor O,
                         float* lse_ptr, const __nv_bfloat16* op_ptr, const float* lp_ptr,
                         int B, int H, int Hkv, int Nq, int Nkv, int Nkv_p) {
  constexpr int BKV = 128;
  constexpr int SM = za4r::SmemV4<BQ, BKV, BKQ>::TOTAL;
  constexpr int TH = (BQ / 16) * 32;
  auto kern = za4r::attn_v4_fp8pv_fwd<BQ, BKV, BKQ, MERGE_MODE, MIN_CTA>;
  static bool a = false;
  if (!a) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    a = true;
  }
  dim3 grid((Nq + BQ - 1) / BQ, H, B);
  kern<<<grid, TH, SM, at::cuda::getCurrentCUDAStream()>>>(
      q8.data_ptr<int8_t>(), sq.data_ptr<float>(), k8.data_ptr<int8_t>(), sk.data_ptr<float>(),
      vt_f8.data_ptr<uint8_t>(), sv_glob.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
      lse_ptr, op_ptr, lp_ptr, H, Hkv, Nq, Nkv, Nkv_p);
}

void ziptc_v4_attn_fwd_into(torch::Tensor q8, torch::Tensor sq, torch::Tensor k8, torch::Tensor sk,
                            torch::Tensor vt_f8, torch::Tensor sv_glob, torch::Tensor O,
                            c10::optional<torch::Tensor> LSE,
                            c10::optional<torch::Tensor> O_prev,
                            c10::optional<torch::Tensor> LSE_prev,
                            int64_t Nkv, int64_t bkq, int64_t merge_mode, int64_t cfg) {
  const int B = q8.size(0), H = q8.size(1), Nq = q8.size(2), Hkv = k8.size(1), Nkv_p = k8.size(2);
  float* lse_ptr = (LSE.has_value() && LSE.value().numel() > 0) ? LSE.value().data_ptr<float>() : nullptr;
  const __nv_bfloat16* op_ptr = (O_prev.has_value() && O_prev.value().numel() > 0)
                                    ? reinterpret_cast<const __nv_bfloat16*>(O_prev.value().data_ptr<at::BFloat16>())
                                    : nullptr;
  const float* lp_ptr = (LSE_prev.has_value() && LSE_prev.value().numel() > 0)
                            ? LSE_prev.value().data_ptr<float>()
                            : nullptr;
  if (cfg == 1) {
    // BQ=128 (8 warps, 1 CTA/SM, 2x K/V SMEM reuse!)
    if (merge_mode == 1) launch_a4r_m<128, 128, 1, 1>(q8, sq, k8, sk, vt_f8, sv_glob, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else if (merge_mode == 2) launch_a4r_m<128, 128, 2, 1>(q8, sq, k8, sk, vt_f8, sv_glob, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else launch_a4r_m<128, 128, 0, 1>(q8, sq, k8, sk, vt_f8, sv_glob, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
  } else {
    // BQ=64 (4 warps, 2 async CTAs/SM!)
    if (merge_mode == 1) launch_a4r_m<64, 128, 1, 2>(q8, sq, k8, sk, vt_f8, sv_glob, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else if (merge_mode == 2) launch_a4r_m<64, 128, 2, 2>(q8, sq, k8, sk, vt_f8, sv_glob, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
    else launch_a4r_m<64, 128, 0, 2>(q8, sq, k8, sk, vt_f8, sv_glob, O, lse_ptr, op_ptr, lp_ptr, B, H, Hkv, Nq, (int)Nkv, Nkv_p);
  }
}
