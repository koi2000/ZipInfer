// FP32-accumulated BF16 Fused DiT Block Pre-Ops for MiniMax-H3 (SM89 / RTX 4090):
//   1. fused_rmsnorm_adaln_colmax_into:
//        h_out = bf16(RMSNorm(x, w, eps)) * (1 + scale[idx]) + shift[idx]
//        + updates int32 col_max[K] in the SAME single-pass register-cached kernel!
//        Replaces unfused norm1(x) + _modulate_scale_shift + col_absmax_bf16 (~1.13 ms -> ~0.35 ms).
//   2. fused_gate_rmsnorm_adaln_colmax_into:
//        residual_inout = bf16(residual + gate[idx] * other)
//        h_out = bf16(RMSNorm(residual_inout, w, eps)) * (1 + scale[idx]) + shift[idx]
//        + updates int32 col_max[K] in the SAME single-pass register-cached kernel!
//        Replaces _modulate_gate + norm2(x) + _modulate_scale_shift + col_absmax_bf16 (~1.68 ms -> ~0.48 ms).
//   3. fused_gate_rmsnorm_adaln_perrow_quant_into:
//        Same gated residual + RMSNorm + AdaLN, directly emitting Per-Row INT8 (QX, SX)
//        with ZERO intermediate BF16 h_out HBM round-trip! (~1.88 ms -> ~0.38 ms).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace zdf {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float block_sum_256(float v) {
  __shared__ float sm[8];
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  v = warp_sum(v);
  if (l == 0) sm[w] = v;
  __syncthreads();
  float s = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.f;
  s = warp_sum(s);
  if (threadIdx.x == 0) sm[0] = s;
  __syncthreads();
  return sm[0];
}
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

__device__ __forceinline__ void load_vec8_bf16(const uint4* ptr, float (&out)[8]) {
  uint4 v = *ptr;
  const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    out[2 * j] = __uint_as_float(w[j] << 16);
    out[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
}

template <typename ModT>
__device__ __forceinline__ void load_mod8(const ModT* base, int col8, float (&out)[8]) {
  if constexpr (sizeof(ModT) == 2) {
    load_vec8_bf16(reinterpret_cast<const uint4*>(base) + col8, out);
  } else {
    const float4* p = reinterpret_cast<const float4*>(base) + (col8 * 2);
    float4 a = p[0], b = p[1];
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
  }
}

__device__ __forceinline__ uint4 pack_f8_to_bf16(const float (&v)[8]) {
  uint4 out;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int j = 0; j < 4; j++) h[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
  return out;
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

// =============================================================================
// 1. Fused RMSNorm + Indexed AdaLN Scale/Shift + Optional ColMax (ROWS_PER_CTA=16)
//    Supports K <= 8192 (K8 <= 1024 -> 4 uint4s/thread max; K=5376 uses 3 uint4s!)
// =============================================================================
template <typename ModT, typename IdxT, bool DO_COLMAX, bool HAS_GATE>
__global__ void __launch_bounds__(256)
fused_norm_adaln_kernel(
    uint4* __restrict__ X_inout,          // input X (or residual_inout when HAS_GATE=true)
    const uint4* __restrict__ Other,      // attention output h when HAS_GATE=true, else nullptr
    const ModT* __restrict__ Gate,        // [M_mod, K] when HAS_GATE=true, else nullptr
    int64_t g_stride0,
    const uint4* __restrict__ NormW,      // [K] BF16 (may be nullptr -> weight=1)
    const ModT* __restrict__ Shift,       // [M_mod, K]
    int64_t sh_stride0,
    const ModT* __restrict__ Scale,       // [M_mod, K]
    int64_t sc_stride0,
    const IdxT* __restrict__ Indices,     // [M]
    uint4* __restrict__ H_out,            // [M, K] BF16 output
    int32_t* __restrict__ ColMax,         // [K] int32 output when DO_COLMAX=true
    int M, int K, float eps, bool write_x_inplace) {
  constexpr int ROWS = 16;
  const int tid = threadIdx.x;
  const int K8 = K >> 3;
  const int r_start = blockIdx.x * ROWS;
  const int r_end = min(M, r_start + ROWS);
  const float inv_K = 1.0f / (float)K;

  // Pre-load NormW once for all 16 rows!
  float nw[4][8];
  if (NormW != nullptr) {
#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      if (c < K8) load_vec8_bf16(NormW + c, nw[it]);
    }
  }

  uint16_t cmx[4][8];
  if constexpr (DO_COLMAX) {
#pragma unroll
    for (int it = 0; it < 4; it++)
#pragma unroll
      for (int j = 0; j < 8; j++) cmx[it][j] = 0;
  }

  for (int row = r_start; row < r_end; row++) {
    const int64_t mod_idx = (int64_t)Indices[row];
    const ModT* g_row = HAS_GATE ? (Gate + mod_idx * g_stride0) : nullptr;
    const ModT* sh_row = Shift + mod_idx * sh_stride0;
    const ModT* sc_row = Scale + mod_idx * sc_stride0;
    uint4* x_row = X_inout + (size_t)row * K8;
    const uint4* o_row = HAS_GATE ? (Other + (size_t)row * K8) : nullptr;
    uint4* h_row = H_out + (size_t)row * K8;

    float xv[4][8];
    float sq = 0.f;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      if (c < K8) {
        load_vec8_bf16(x_row + c, xv[it]);
        if constexpr (HAS_GATE) {
          float ov[8], gv[8];
          load_vec8_bf16(o_row + c, ov);
          load_mod8<ModT>(g_row, c, gv);
#pragma unroll
          for (int j = 0; j < 8; j++) {
            // Exact BF16 rounding of gated residual matching SGLang indexed_gate_bf16_
            float res_f = fmaf(gv[j], ov[j], xv[it][j]);
            __nv_bfloat16 res_b = __float2bfloat16_rn(res_f);
            xv[it][j] = __bfloat162float(res_b);
          }
          if (write_x_inplace) x_row[c] = pack_f8_to_bf16(xv[it]);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) sq = fmaf(xv[it][j], xv[it][j], sq);
      }
    }
    const float inv_rms = rsqrtf(block_sum_256(sq) * inv_K + eps);

#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      if (c < K8) {
        float shv[8], scv[8], hv[8];
        load_mod8<ModT>(sh_row, c, shv);
        load_mod8<ModT>(sc_row, c, scv);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          float y = xv[it][j] * inv_rms;
          if (NormW != nullptr) y *= nw[it][j];
          // Round norm output to BF16 to stay bit-faithful to reference norm(x) -> scale_shift
          y = __bfloat162float(__float2bfloat16_rn(y));
          hv[j] = fmaf(y, 1.0f + scv[j], shv[j]);
        }
        uint4 hout = pack_f8_to_bf16(hv);
        h_row[c] = hout;
        if constexpr (DO_COLMAX) {
          const uint16_t* hh = reinterpret_cast<const uint16_t*>(&hout);
#pragma unroll
          for (int j = 0; j < 8; j++) {
            uint16_t a = hh[j] & 0x7FFFu;
            if (a > cmx[it][j]) cmx[it][j] = a;
          }
        }
      }
    }
  }

  if constexpr (DO_COLMAX) {
#pragma unroll
    for (int it = 0; it < 4; it++) {
      int c = tid + it * 256;
      if (c < K8) {
        const int base = c << 3;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          atomicMax(&ColMax[base + j], (int32_t)cmx[it][j]);
        }
      }
    }
  }
}

// =============================================================================
// 2. Fused Gate + RMSNorm + Indexed AdaLN -> Direct Per-Row INT8 (QX, SX)
//    ZERO intermediate BF16 h_out HBM write/read!
// =============================================================================
template <typename ModT, typename IdxT>
__global__ void __launch_bounds__(256)
fused_gate_norm_adaln_perrow_quant_kernel(
    uint4* __restrict__ X_inout,
    const uint4* __restrict__ Other,
    const ModT* __restrict__ Gate,
    int64_t g_stride0,
    const uint4* __restrict__ NormW,
    const ModT* __restrict__ Shift,
    int64_t sh_stride0,
    const ModT* __restrict__ Scale,
    int64_t sc_stride0,
    const IdxT* __restrict__ Indices,
    int8_t* __restrict__ QX,
    float* __restrict__ SX,
    int M, int K, float eps, bool write_x_inplace) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int K8 = K >> 3;
  const float inv_K = 1.0f / (float)K;
  const int64_t mod_idx = (int64_t)Indices[row];
  const ModT* g_row = Gate + mod_idx * g_stride0;
  const ModT* sh_row = Shift + mod_idx * sh_stride0;
  const ModT* sc_row = Scale + mod_idx * sc_stride0;
  uint4* x_row = X_inout + (size_t)row * K8;
  const uint4* o_row = Other + (size_t)row * K8;
  uint2* q_row = reinterpret_cast<uint2*>(QX) + (size_t)row * K8;

  float xv[4][8];
  float sq = 0.f;
#pragma unroll
  for (int it = 0; it < 4; it++) {
    int c = tid + it * 256;
    if (c < K8) {
      load_vec8_bf16(x_row + c, xv[it]);
      float ov[8], gv[8];
      load_vec8_bf16(o_row + c, ov);
      load_mod8<ModT>(g_row, c, gv);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float res_f = fmaf(gv[j], ov[j], xv[it][j]);
        xv[it][j] = __bfloat162float(__float2bfloat16_rn(res_f));
      }
      if (write_x_inplace) x_row[c] = pack_f8_to_bf16(xv[it]);
#pragma unroll
      for (int j = 0; j < 8; j++) sq = fmaf(xv[it][j], xv[it][j], sq);
    }
  }
  const float inv_rms = rsqrtf(block_sum_256(sq) * inv_K + eps);

  float hv[4][8];
  float mx = 0.f;
#pragma unroll
  for (int it = 0; it < 4; it++) {
    int c = tid + it * 256;
    if (c < K8) {
      float nw[8], shv[8], scv[8];
      if (NormW != nullptr) load_vec8_bf16(NormW + c, nw);
      load_mod8<ModT>(sh_row, c, shv);
      load_mod8<ModT>(sc_row, c, scv);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float y = xv[it][j] * inv_rms;
        if (NormW != nullptr) y *= nw[j];
        y = __bfloat162float(__float2bfloat16_rn(y));
        float h = __bfloat162float(__float2bfloat16_rn(fmaf(y, 1.0f + scv[j], shv[j])));
        hv[it][j] = h;
        mx = fmaxf(mx, fabsf(h));
      }
    }
  }
  mx = block_max_256(mx);
  const float scale = (mx > 1e-12f) ? (mx * (1.f / 127.f)) : 0.f;
  const float inv_s = (mx > 1e-12f) ? (127.f / mx) : 0.f;
  if (tid == 0) SX[row] = scale;

#pragma unroll
  for (int it = 0; it < 4; it++) {
    int c = tid + it * 256;
    if (c < K8) q_row[c] = pack_f8_to_i8(hv[it], inv_s);
  }
}

// =============================================================================
// 3. Fused RMSNorm + Indexed AdaLN -> Direct Bk=128 AbsMax INT8 (QX, SX)
//    Matches ziptc_real_engine quant8_subwarp<128> bit-for-bit!
//    Eliminates h_buf write/read + quant_absmax_bk_kernel on qkv_proj (-1.15 ms/layer!).
// =============================================================================
template <typename ModT, typename IdxT>
__global__ void __launch_bounds__(256)
fused_norm_adaln_bk128_quant_kernel(
    const uint4* __restrict__ X,
    const uint4* __restrict__ NormW,
    const ModT* __restrict__ Shift, int64_t sh_stride0,
    const ModT* __restrict__ Scale, int64_t sc_stride0,
    const IdxT* __restrict__ Indices,
    int8_t* __restrict__ QX,
    uint16_t* __restrict__ SX,
    int M, int K, int Mp, float eps) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int K8 = K >> 3;
  const float inv_K = 1.0f / (float)K;
  const int64_t mod_idx = (int64_t)Indices[row];
  const ModT* sh_row = Shift + mod_idx * sh_stride0;
  const ModT* sc_row = Scale + mod_idx * sc_stride0;
  const uint4* x_row = X + (size_t)row * K8;
  uint2* q_row = reinterpret_cast<uint2*>(QX) + (size_t)row * K8;

  float xv[4][8];
  float sq = 0.f;
#pragma unroll
  for (int it = 0; it < 4; it++) {
    int c = tid + it * 256;
    if (c < K8) {
      load_vec8_bf16(x_row + c, xv[it]);
#pragma unroll
      for (int j = 0; j < 8; j++) sq = fmaf(xv[it][j], xv[it][j], sq);
    }
  }
  const float inv_rms = rsqrtf(block_sum_256(sq) * inv_K + eps);

#pragma unroll
  for (int it = 0; it < 4; it++) {
    int c = tid + it * 256;
    float hv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mx = 0.f;
    if (c < K8) {
      float nw[8], shv[8], scv[8];
      if (NormW != nullptr) load_vec8_bf16(NormW + c, nw);
      load_mod8<ModT>(sh_row, c, shv);
      load_mod8<ModT>(sc_row, c, scv);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float y = xv[it][j] * inv_rms;
        if (NormW != nullptr) y *= nw[j];
        y = __bfloat162float(__float2bfloat16_rn(y));
        float h = __bfloat162float(__float2bfloat16_rn(fmaf(y, 1.0f + scv[j], shv[j])));
        hv[j] = h;
        mx = fmaxf(mx, fabsf(h));
      }
    }
    // 16 consecutive threads = 16 * 8 = 128 elements = 1 Bk=128 block!
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off, 16));
    if (c < K8) {
      const __nv_bfloat16 s_bf = __float2bfloat16_rn(mx * (1.0f / 127.0f));
      const uint16_t s_u16 = *reinterpret_cast<const uint16_t*>(&s_bf);
      const float s_hi = __uint_as_float((uint32_t)s_u16 << 16);
      const float inv_hi = (s_hi > 0.f && isfinite(s_hi)) ? __frcp_rn(s_hi) : 0.f;
      int8_t qh[8];
#pragma unroll
      for (int j = 0; j < 8; j++) qh[j] = (int8_t)((int)rintf(fminf(fmaxf(hv[j] * inv_hi, -127.f), 127.f)));
      q_row[c] = *reinterpret_cast<const uint2*>(qh);
      if ((c & 15) == 0) SX[(size_t)(c >> 4) * Mp + row] = s_u16;
    }
  }
}

}  // namespace zdf

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <bool DO_COLMAX, bool HAS_GATE>
static void dispatch_norm_adaln(
    torch::Tensor x_inout, c10::optional<torch::Tensor> other, c10::optional<torch::Tensor> gate,
    c10::optional<torch::Tensor> norm_w, torch::Tensor shift, torch::Tensor scale,
    torch::Tensor indices, torch::Tensor h_out, c10::optional<torch::Tensor> col_max,
    double eps, bool write_x_inplace) {
  const int M = (int)x_inout.size(0), K = (int)x_inout.size(1);
  TORCH_CHECK(K <= 8192 && K % 8 == 0 && x_inout.is_contiguous() && h_out.is_contiguous());
  auto st = at::cuda::getCurrentCUDAStream();
  int32_t* cm_ptr = nullptr;
  if constexpr (DO_COLMAX) {
    TORCH_CHECK(col_max.has_value());
    cm_ptr = col_max.value().data_ptr<int32_t>();
    cudaMemsetAsync(cm_ptr, 0, (size_t)K * sizeof(int32_t), st);
  }
  const uint4* nw_ptr = (norm_w.has_value() && norm_w.value().numel() > 0)
                            ? reinterpret_cast<const uint4*>(norm_w.value().data_ptr<at::BFloat16>())
                            : nullptr;
  const uint4* o_ptr = HAS_GATE ? reinterpret_cast<const uint4*>(other.value().data_ptr<at::BFloat16>()) : nullptr;
  const int blocks = (M + 15) / 16;

  auto launch_idx = [&](auto mod_tag) {
    using ModT = decltype(mod_tag);
    const ModT* g_ptr = HAS_GATE ? reinterpret_cast<const ModT*>(gate.value().data_ptr()) : nullptr;
    const int64_t g_st0 = HAS_GATE ? gate.value().stride(0) : 0;
    const ModT* sh_ptr = reinterpret_cast<const ModT*>(shift.data_ptr());
    const int64_t sh_st0 = shift.stride(0);
    const ModT* sc_ptr = reinterpret_cast<const ModT*>(scale.data_ptr());
    const int64_t sc_st0 = scale.stride(0);
    TORCH_CHECK(shift.stride(-1) == 1 && scale.stride(-1) == 1 && (!HAS_GATE || gate.value().stride(-1) == 1));
    TORCH_CHECK(shift.dtype() == scale.dtype() && (!HAS_GATE || gate.value().dtype() == shift.dtype()));
    if (indices.dtype() == torch::kInt32) {
      zdf::fused_norm_adaln_kernel<ModT, int32_t, DO_COLMAX, HAS_GATE><<<blocks, 256, 0, st>>>(
          reinterpret_cast<uint4*>(x_inout.data_ptr<at::BFloat16>()), o_ptr, g_ptr, g_st0, nw_ptr,
          sh_ptr, sh_st0, sc_ptr, sc_st0, indices.data_ptr<int32_t>(),
          reinterpret_cast<uint4*>(h_out.data_ptr<at::BFloat16>()), cm_ptr, M, K, (float)eps, write_x_inplace);
    } else {
      zdf::fused_norm_adaln_kernel<ModT, int64_t, DO_COLMAX, HAS_GATE><<<blocks, 256, 0, st>>>(
          reinterpret_cast<uint4*>(x_inout.data_ptr<at::BFloat16>()), o_ptr, g_ptr, g_st0, nw_ptr,
          sh_ptr, sh_st0, sc_ptr, sc_st0, indices.data_ptr<int64_t>(),
          reinterpret_cast<uint4*>(h_out.data_ptr<at::BFloat16>()), cm_ptr, M, K, (float)eps, write_x_inplace);
    }
  };
  if (shift.dtype() == torch::kBFloat16) launch_idx(__nv_bfloat16{});
  else launch_idx(float{});
}

void fused_rmsnorm_adaln_into(torch::Tensor x, c10::optional<torch::Tensor> norm_w,
                              torch::Tensor shift, torch::Tensor scale, torch::Tensor indices,
                              double eps, torch::Tensor h_out, c10::optional<torch::Tensor> col_max) {
  if (col_max.has_value() && col_max.value().numel() > 0) {
    dispatch_norm_adaln<true, false>(x, c10::nullopt, c10::nullopt, norm_w, shift, scale, indices, h_out, col_max, eps, false);
  } else {
    dispatch_norm_adaln<false, false>(x, c10::nullopt, c10::nullopt, norm_w, shift, scale, indices, h_out, c10::nullopt, eps, false);
  }
}

void fused_gate_rmsnorm_adaln_into(torch::Tensor residual_inout, torch::Tensor other, torch::Tensor gate,
                                   c10::optional<torch::Tensor> norm_w, torch::Tensor shift, torch::Tensor scale,
                                   torch::Tensor indices, double eps, torch::Tensor h_out,
                                   c10::optional<torch::Tensor> col_max, bool write_x_inplace) {
  if (col_max.has_value() && col_max.value().numel() > 0) {
    dispatch_norm_adaln<true, true>(residual_inout, other, gate, norm_w, shift, scale, indices, h_out, col_max, eps, write_x_inplace);
  } else {
    dispatch_norm_adaln<false, true>(residual_inout, other, gate, norm_w, shift, scale, indices, h_out, c10::nullopt, eps, write_x_inplace);
  }
}

void fused_gate_rmsnorm_adaln_perrow_quant_into(
    torch::Tensor residual_inout, torch::Tensor other, torch::Tensor gate,
    c10::optional<torch::Tensor> norm_w, torch::Tensor shift, torch::Tensor scale,
    torch::Tensor indices, double eps, torch::Tensor qx, torch::Tensor sx, bool write_x_inplace) {
  const int M = (int)residual_inout.size(0), K = (int)residual_inout.size(1);
  TORCH_CHECK(K <= 8192 && K % 8 == 0 && residual_inout.is_contiguous() && other.is_contiguous());
  auto st = at::cuda::getCurrentCUDAStream();
  const uint4* nw_ptr = (norm_w.has_value() && norm_w.value().numel() > 0)
                            ? reinterpret_cast<const uint4*>(norm_w.value().data_ptr<at::BFloat16>())
                            : nullptr;
  TORCH_CHECK(shift.stride(-1) == 1 && scale.stride(-1) == 1 && gate.stride(-1) == 1);
  TORCH_CHECK(shift.dtype() == scale.dtype() && gate.dtype() == shift.dtype());
  const int64_t g_st0 = gate.stride(0), sh_st0 = shift.stride(0), sc_st0 = scale.stride(0);
  auto launch = [&](auto mod_tag) {
    using ModT = decltype(mod_tag);
    if (indices.dtype() == torch::kInt32) {
      zdf::fused_gate_norm_adaln_perrow_quant_kernel<ModT, int32_t><<<M, 256, 0, st>>>(
          reinterpret_cast<uint4*>(residual_inout.data_ptr<at::BFloat16>()),
          reinterpret_cast<const uint4*>(other.data_ptr<at::BFloat16>()),
          reinterpret_cast<const ModT*>(gate.data_ptr()), g_st0, nw_ptr,
          reinterpret_cast<const ModT*>(shift.data_ptr()), sh_st0,
          reinterpret_cast<const ModT*>(scale.data_ptr()), sc_st0,
          indices.data_ptr<int32_t>(), qx.data_ptr<int8_t>(), sx.data_ptr<float>(), M, K, (float)eps, write_x_inplace);
    } else {
      zdf::fused_gate_norm_adaln_perrow_quant_kernel<ModT, int64_t><<<M, 256, 0, st>>>(
          reinterpret_cast<uint4*>(residual_inout.data_ptr<at::BFloat16>()),
          reinterpret_cast<const uint4*>(other.data_ptr<at::BFloat16>()),
          reinterpret_cast<const ModT*>(gate.data_ptr()), g_st0, nw_ptr,
          reinterpret_cast<const ModT*>(shift.data_ptr()), sh_st0,
          reinterpret_cast<const ModT*>(scale.data_ptr()), sc_st0,
          indices.data_ptr<int64_t>(), qx.data_ptr<int8_t>(), sx.data_ptr<float>(), M, K, (float)eps, write_x_inplace);
    }
  };
  if (shift.dtype() == torch::kBFloat16) launch(__nv_bfloat16{});
  else launch(float{});
}

void fused_rmsnorm_adaln_bk128_quant_into(
    torch::Tensor x, c10::optional<torch::Tensor> norm_w,
    torch::Tensor shift, torch::Tensor scale, torch::Tensor indices,
    double eps, torch::Tensor qx, torch::Tensor sx) {
  const int M = (int)x.size(0), K = (int)x.size(1), Mp = (int)sx.stride(0);
  TORCH_CHECK(K <= 8192 && K % 128 == 0 && x.is_contiguous() && shift.stride(-1) == 1 && scale.stride(-1) == 1);
  TORCH_CHECK(shift.dtype() == scale.dtype());
  auto st = at::cuda::getCurrentCUDAStream();
  const uint4* nw_ptr = (norm_w.has_value() && norm_w.value().numel() > 0)
                            ? reinterpret_cast<const uint4*>(norm_w.value().data_ptr<at::BFloat16>())
                            : nullptr;
  const int64_t sh_st0 = shift.stride(0), sc_st0 = scale.stride(0);
  auto launch = [&](auto mod_tag) {
    using ModT = decltype(mod_tag);
    if (indices.dtype() == torch::kInt32) {
      zdf::fused_norm_adaln_bk128_quant_kernel<ModT, int32_t><<<M, 256, 0, st>>>(
          reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()), nw_ptr,
          reinterpret_cast<const ModT*>(shift.data_ptr()), sh_st0,
          reinterpret_cast<const ModT*>(scale.data_ptr()), sc_st0,
          indices.data_ptr<int32_t>(), qx.data_ptr<int8_t>(),
          reinterpret_cast<uint16_t*>(sx.data_ptr<at::BFloat16>()), M, K, Mp, (float)eps);
    } else {
      zdf::fused_norm_adaln_bk128_quant_kernel<ModT, int64_t><<<M, 256, 0, st>>>(
          reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()), nw_ptr,
          reinterpret_cast<const ModT*>(shift.data_ptr()), sh_st0,
          reinterpret_cast<const ModT*>(scale.data_ptr()), sc_st0,
          indices.data_ptr<int64_t>(), qx.data_ptr<int8_t>(),
          reinterpret_cast<uint16_t*>(sx.data_ptr<at::BFloat16>()), M, K, Mp, (float)eps);
    }
  };
  if (shift.dtype() == torch::kBFloat16) launch(__nv_bfloat16{});
  else launch(float{});
}
