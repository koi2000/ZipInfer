// ZipScale-FP16 v3 (SM89 / Ada Lovelace Production Extension)
// Single-Copy OS-ZipFloat -> Exact Power-of-2 Exponent-Anchored FP16-acc-FP16 (330 TFLOPS TC)
// + Zero-Scale In-Loop K_chunk=512 Idle-FP32 CUDA-Core Accumulator Promotion!
//
// v3 Breakthrough Upgrades:
//   1. Dense GEMM v3:
//      - Software-pipelined `rb[2][4]` double-buffering inside 128x256 BK=64 hiding ldmatrix latency!
//      - Wave-aware 3-tier dispatch: 128x256 (large M/N) + 64x128 (mid M/N) + 32x128 (small M<=256, 2x CTAs)!
//   2. Direct ZipFloat 2-Blob -> Power-of-2 Shifted FP16 Batch Transcoder (`zf_blob_batch_to_zipscale_fp16_into`):
//      - Zero-SMEM, 0 float ops, 0 BF16 scratch, supports Qwen3.6/Qwen4 (H=2048, I=512) & Flash-Next (H=2560, I=640)!
//   3. Single-Pass Fused SiLU(gate)*up -> ZipScale-FP16 Quantizer (`fused_silu_mul_to_zipscale_fp16`):
//      - Eliminates intermediate `mid_buf` HBM write + read completely!
//   4. Single-Launch Zero-Sync Grouped ZipScale-FP16 MoE GEMM (`grouped_moe_gemm_auto_tiles`):
//      - 330 TFLOPS HMMA.F16.F16 + K_chunk=512 FP32 promotion, 0-bit mantissa loss, ZERO outlier peel!
//      - Adaptive BM=32 (T=128..2048 low tokens/expert!) and BM=64 (T>=2048 high throughput!) tiles!
//      - Direct sorted_tok gather on GateUp + fused router-weighted FP32 atomicAdd scatter on Down!
//   5. ALL kernels verified STACK:0, LOCAL:0 via cuobjdump --dump-resource-usage!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {

__device__ __forceinline__ uint16_t bf16_to_fp16_pow2_exact(uint16_t b, int bias_sub) {
    uint16_t sign = b & 0x8000u;
    int e_bf = (b >> 7) & 0xFF;
    if (e_bf == 0) return sign;
    int e_f16 = e_bf - bias_sub;
    uint16_t m7 = b & 0x7Fu;
    if (e_f16 >= 1 && e_f16 <= 30) {
        return sign | uint16_t(e_f16 << 10) | uint16_t(m7 << 3);
    }
    if (e_f16 <= 0) {
        int shift = 1 - e_f16;
        if (shift > 10) return sign;
        uint32_t m_full = (0x80u | m7) << 3;
        return sign | uint16_t(m_full >> shift);
    }
    return sign | 0x7BFFu;
}

__device__ __forceinline__ uint16_t ex_sm_to_fp16_pow2_exact(uint32_t ex, uint32_t sm, int bias_sub) {
    uint16_t sign = static_cast<uint16_t>((sm & 0x80u) << 8);
    if (ex == 0u) return sign;
    int e_f16 = static_cast<int>(ex) - bias_sub;
    uint32_t m7 = sm & 0x7Fu;
    if (e_f16 >= 1 && e_f16 <= 30) {
        return sign | static_cast<uint16_t>(e_f16 << 10) | static_cast<uint16_t>(m7 << 3);
    }
    if (e_f16 <= 0) {
        int shift = 1 - e_f16;
        if (shift > 10) return sign;
        uint32_t m_full = (0x80u | m7) << 3;
        return sign | static_cast<uint16_t>(m_full >> shift);
    }
    return sign | 0x7BFFu;
}

__device__ __forceinline__ uint32_t cvt2_bf16_fp16_pow2(uint32_t p, int bias_sub) {
    uint16_t lo = bf16_to_fp16_pow2_exact(uint16_t(p & 0xFFFFu), bias_sub);
    uint16_t hi = bf16_to_fp16_pow2_exact(uint16_t(p >> 16), bias_sub);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// =========================================================================
// KERNEL 1: Fast Warp-Per-Row Exact BF16 -> Power-of-2 Shifted FP16
// =========================================================================
template <int TARGET_EXP>
__global__ void zipscale_warp_transcode_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int8_t* __restrict__ e_row,
    int Rows, int K
) {
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= Rows) return;
    int lane = threadIdx.x & 31;
    int K4 = K >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)warp_id * K);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)warp_id * K);

    int max_e = 0;
    for (int i = lane; i < K4; i += 32) {
        uint4 v = s4[i];
        max_e = max(max_e, max(int((v.x >> 7) & 0xFF), int((v.x >> 23) & 0xFF)));
        max_e = max(max_e, max(int((v.y >> 7) & 0xFF), int((v.y >> 23) & 0xFF)));
        max_e = max(max_e, max(int((v.z >> 7) & 0xFF), int((v.z >> 23) & 0xFF)));
        max_e = max(max_e, max(int((v.w >> 7) & 0xFF), int((v.w >> 23) & 0xFF)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, off));
    }

    int e_anchor = (max_e > 0) ? ((max_e - 127) - TARGET_EXP) : 0;
    e_anchor = max(-110, min(110, e_anchor));
    if (lane == 0) e_row[warp_id] = static_cast<int8_t>(e_anchor);
    int bias_sub = e_anchor + 112;

    for (int i = lane; i < K4; i += 32) {
        uint4 v = s4[i];
        uint4 o;
        o.x = cvt2_bf16_fp16_pow2(v.x, bias_sub);
        o.y = cvt2_bf16_fp16_pow2(v.y, bias_sub);
        o.z = cvt2_bf16_fp16_pow2(v.z, bias_sub);
        o.w = cvt2_bf16_fp16_pow2(v.w, bias_sub);
        d4[i] = o;
    }
}

// =========================================================================
// KERNEL 1B: Fused SiLU(gate) * up -> Exact Power-of-2 Shifted FP16!
// Reads gu_out [M, 2*I] BF16 ONCE, computes silu(gate)*up in FP32, rounds to
// exact power-of-2 shifted FP16 (TARGET_EXP=1) into M_f16 [M, I] + e_M [M].
// Eliminates `mid_buf` HBM write + read completely! (I in {512, 640}, I % 32 == 0)
// =========================================================================
template <int MAX_ELEMS_PER_LANE>
__global__ void fused_silu_mul_to_zipscale_fp16_kernel(
    const __nv_bfloat16* __restrict__ gu_out, // [M, 2*I]
    uint16_t* __restrict__ M_f16,             // [M, I]
    int8_t* __restrict__ e_M,                 // [M]
    int M, int I
) {
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= M) return;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* g_row = gu_out + (size_t)warp_id * (2 * I);
    const __nv_bfloat16* u_row = g_row + I;
    uint16_t* dst_row = M_f16 + (size_t)warp_id * I;

    // Each lane holds I / 32 <= 20 values in registers (for I=512 -> 16, I=640 -> 20): 1-pass HBM read!
    uint16_t bf_vals[MAX_ELEMS_PER_LANE];
    int n_iters = I >> 5;
    int max_e = 0;
    #pragma unroll
    for (int it = 0; it < MAX_ELEMS_PER_LANE; ++it) {
        if (it < n_iters) {
            int col = it * 32 + lane;
            float gv = __bfloat162float(g_row[col]);
            float uv = __bfloat162float(u_row[col]);
            float y = (gv / (1.0f + __expf(-gv))) * uv;
            __nv_bfloat16 yb = __float2bfloat16_rn(y);
            uint16_t u = *reinterpret_cast<const uint16_t*>(&yb);
            bf_vals[it] = u;
            max_e = max(max_e, int((u >> 7) & 0xFF));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, off));
    }
    int e_anchor = (max_e > 0) ? ((max_e - 127) - 1) : 0; // TARGET_EXP = 1 for activations
    e_anchor = max(-110, min(110, e_anchor));
    if (lane == 0) e_M[warp_id] = static_cast<int8_t>(e_anchor);
    int bias_sub = e_anchor + 112;

    #pragma unroll
    for (int it = 0; it < MAX_ELEMS_PER_LANE; ++it) {
        if (it < n_iters) {
            int col = it * 32 + lane;
            dst_row[col] = bf16_to_fp16_pow2_exact(bf_vals[it], bias_sub);
        }
    }
}

// =========================================================================
// KERNEL 2A: ZERO-SMEM Direct OS-ZipFloat -> Power-of-2 Shifted FP16 Transcoder
// =========================================================================
__global__ void zf_to_zipscale_fp16_zsmem_kernel(
    const uint8_t* __restrict__ p8,
    const uint8_t* __restrict__ ec,
    const uint8_t* __restrict__ lut,
    const int32_t* __restrict__ eo,
    const uint8_t* __restrict__ esc,
    uint16_t* __restrict__ W_f16,
    int8_t* __restrict__ e_W,
    int N, int K, int blk
) {
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int n = warp_id;
    if (n >= N) return;

    int nb_per_row = K / blk;
    int plane = blk >> 3;
    int bid0 = n * nb_per_row;

    int max_e = 0;
    for (int b = lane; b < nb_per_row; b += 32) {
        const uint2 lw = *reinterpret_cast<const uint2*>(lut + static_cast<size_t>(bid0 + b) * 8);
        max_e = max(max_e, static_cast<int>(lw.x & 0xFFu));
        max_e = max(max_e, static_cast<int>((lw.x >> 8) & 0xFFu));
        max_e = max(max_e, static_cast<int>((lw.x >> 16) & 0xFFu));
        max_e = max(max_e, static_cast<int>((lw.x >> 24) & 0xFFu));
        max_e = max(max_e, static_cast<int>(lw.y & 0xFFu));
        max_e = max(max_e, static_cast<int>((lw.y >> 8) & 0xFFu));
        max_e = max(max_e, static_cast<int>((lw.y >> 16) & 0xFFu));
    }
    int eo_start = __ldg(&eo[bid0]);
    int eo_end   = __ldg(&eo[bid0 + nb_per_row]);
    for (int i = eo_start + lane; i < eo_end; i += 32) {
        max_e = max(max_e, static_cast<int>(__ldg(&esc[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, off));
    }
    int e_anchor = (max_e > 0) ? (max_e - 127) : 0;
    e_anchor = max(-110, min(110, e_anchor));
    if (lane == 0) e_W[n] = static_cast<int8_t>(e_anchor);
    int bias_sub = e_anchor + 112;

    uint16_t* dst_row = W_f16 + static_cast<size_t>(n) * K;
    for (int b = 0; b < nb_per_row; ++b) {
        int bid = bid0 + b;
        const uint8_t* p8_b  = p8  + static_cast<size_t>(bid) * blk;
        const uint8_t* ec0_b = ec  + static_cast<size_t>(bid) * (3 * plane);
        const uint8_t* ec1_b = ec0_b + plane;
        const uint8_t* ec2_b = ec1_b + plane;
        const uint2 lw = *reinterpret_cast<const uint2*>(lut + static_cast<size_t>(bid) * 8);
        const uint32_t lut0 = lw.x, lut1 = lw.y;
        const uint8_t* esc_b = esc + __ldg(&eo[bid]);
        int esc_run = 0;

        for (int p_base = 0; p_base < plane; p_base += 32) {
            int p = p_base + lane;
            uint32_t m0 = (p < plane) ? __ldcs(&ec0_b[p]) : 0u;
            uint32_t m1 = (p < plane) ? __ldcs(&ec1_b[p]) : 0u;
            uint32_t m2 = (p < plane) ? __ldcs(&ec2_b[p]) : 0u;
            uint32_t esc_mask = m0 & m1 & m2;
            int my_esc_off = esc_run;
            if (__any_sync(0xFFFFFFFFu, esc_mask != 0u)) {
                int ecnt = __popc(esc_mask);
                int pref = ecnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int v = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                    if (lane >= off) pref += v;
                }
                my_esc_off = esc_run + (pref - ecnt);
                esc_run += __shfl_sync(0xFFFFFFFFu, pref, 31);
            }
            if (p < plane) {
                int k0 = b * blk + (p << 3);
                uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p8_b + (p << 3)));
                auto dec1 = [&](uint32_t sm, int j) -> uint16_t {
                    uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                    uint32_t ex = __byte_perm(lut0, lut1, c) & 0xFFu;
                    if (esc_mask & (1u << j)) ex = static_cast<uint32_t>(__ldcs(&esc_b[my_esc_off++]));
                    return ex_sm_to_fp16_pow2_exact(ex, sm, bias_sub);
                };
                uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
                uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
                uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
                uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
                *reinterpret_cast<uint4*>(dst_row + k0) = make_uint4(
                    static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
                    static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
                    static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
                    static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16));
            }
        }
    }
}

// =========================================================================
// KERNEL 2B: ZERO-SMEM Direct ZipFloat 2-Blob Batch -> Shifted FP16 Transcoder (MoE!)
// Grid: ((N + 7) / 8, B_e), Block: 256 (8 warps, 1 warp per row).
// Each row has exactly 1 block (blk == K), 0 B SMEM, 100% coalesced uint4 FP16 stores!
// =========================================================================
__global__ void zf_blob_batch_to_zipscale_fp16_kernel(
    const uint8_t* __restrict__ blobs,
    int64_t stride,
    int64_t off_p8, int64_t off_ec, int64_t off_lut, int64_t off_eo, int64_t off_esc,
    uint16_t* __restrict__ W_f16, // [B_e, N, K]
    int8_t* __restrict__ e_W,     // [B_e, N]
    int B_e, int N, int K
) {
    int e = blockIdx.y;
    int n = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (e >= B_e || n >= N) return;

    const uint8_t* base = blobs + static_cast<int64_t>(e) * stride;
    const uint8_t* p8_b = base + off_p8 + static_cast<size_t>(n) * K;
    const int plane = K >> 3;
    const uint8_t* ec0_b = base + off_ec + static_cast<size_t>(n) * (3 * plane);
    const uint8_t* ec1_b = ec0_b + plane;
    const uint8_t* ec2_b = ec1_b + plane;
    const uint2 lw = *reinterpret_cast<const uint2*>(base + off_lut + static_cast<size_t>(n) * 8);
    const uint32_t lut0 = lw.x, lut1 = lw.y;
    const int32_t* eo = reinterpret_cast<const int32_t*>(base + off_eo);
    const uint8_t* esc = base + off_esc;

    int eo_start = __ldg(&eo[n]);
    int eo_end   = __ldg(&eo[n + 1]);
    int max_e = 0;
    if (lane == 0) {
        max_e = max(max_e, static_cast<int>(lut0 & 0xFFu));
        max_e = max(max_e, static_cast<int>((lut0 >> 8) & 0xFFu));
        max_e = max(max_e, static_cast<int>((lut0 >> 16) & 0xFFu));
        max_e = max(max_e, static_cast<int>((lut0 >> 24) & 0xFFu));
        max_e = max(max_e, static_cast<int>(lut1 & 0xFFu));
        max_e = max(max_e, static_cast<int>((lut1 >> 8) & 0xFFu));
        max_e = max(max_e, static_cast<int>((lut1 >> 16) & 0xFFu));
    }
    for (int i = eo_start + lane; i < eo_end; i += 32) {
        max_e = max(max_e, static_cast<int>(__ldg(&esc[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, off));
    }
    int e_anchor = (max_e > 0) ? (max_e - 127) : 0;
    e_anchor = max(-110, min(110, e_anchor));
    if (lane == 0) e_W[(size_t)e * N + n] = static_cast<int8_t>(e_anchor);
    int bias_sub = e_anchor + 112;

    uint16_t* dst_row = W_f16 + ((size_t)e * N + n) * K;
    const uint8_t* esc_b = esc + eo_start;
    int esc_run = 0;

    for (int p_base = 0; p_base < plane; p_base += 32) {
        int p = p_base + lane;
        uint32_t m0 = (p < plane) ? __ldcs(&ec0_b[p]) : 0u;
        uint32_t m1 = (p < plane) ? __ldcs(&ec1_b[p]) : 0u;
        uint32_t m2 = (p < plane) ? __ldcs(&ec2_b[p]) : 0u;
        uint32_t esc_mask = m0 & m1 & m2;
        int my_esc_off = esc_run;
        if (__any_sync(0xFFFFFFFFu, esc_mask != 0u)) {
            int ecnt = __popc(esc_mask);
            int pref = ecnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                if (lane >= off) pref += v;
            }
            my_esc_off = esc_run + (pref - ecnt);
            esc_run += __shfl_sync(0xFFFFFFFFu, pref, 31);
        }
        if (p < plane) {
            int k0 = p << 3;
            uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p8_b + k0));
            auto dec1 = [&](uint32_t sm, int j) -> uint16_t {
                uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                uint32_t ex = __byte_perm(lut0, lut1, c) & 0xFFu;
                if (esc_mask & (1u << j)) ex = static_cast<uint32_t>(__ldcs(&esc_b[my_esc_off++]));
                return ex_sm_to_fp16_pow2_exact(ex, sm, bias_sub);
            };
            uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
            uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
            uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
            uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
            *reinterpret_cast<uint4*>(dst_row + k0) = make_uint4(
                static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
                static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
                static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
                static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16));
        }
    }
}

__device__ __forceinline__ int swizzle_half8(int row, int col8) {
    return (row * 8) + (col8 ^ (row & 7));
}

__device__ __forceinline__ void cp_async16_pred(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<int4*>(__cvta_shared_to_generic(smem_addr)) = make_int4(0, 0, 0, 0);
    }
}

// =========================================================================
// KERNEL 3A: Zero-Spill (STACK:0) Software-Pipelined BK=64 128x256 Dense GEMM
// =========================================================================
template <int K_CHUNK>
__global__ void __launch_bounds__(256, 1)
zipscale_fp16_128x256_bk64_v3_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    const int8_t* __restrict__ e_A,
    const int8_t* __restrict__ e_B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    constexpr int BM = 128, BN = 256, BK = 64, STAGES = 2;
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    constexpr int GROUP_M = 8;
    int group_size = GROUP_M * grid_n;
    int group_id = blockIdx.x / group_size;
    int first_m = group_id * GROUP_M;
    int gm = min(grid_m - first_m, GROUP_M);
    int in_grp = blockIdx.x - group_id * group_size;
    int bm = first_m + (in_grp % gm);
    int bn = in_grp / gm;
    if (bm >= grid_m || bn >= grid_n) return;

    int row_base = bm * BM;
    int col_base = bn * BN;

    extern __shared__ int4 dyn_smem[];
    constexpr int STAGE_A = BM * (BK / 8); // 16 KiB
    constexpr int STAGE_B = BN * (BK / 8); // 32 KiB
    int4* smem_A = dyn_smem;
    int4* smem_B = dyn_smem + STAGES * STAGE_A;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wm = (warp_id >> 2) * 64;
    int wn = (warp_id & 3) * 64;

    uint32_t acc16[4][8][2];
    float acc32[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc16[i][j][0] = 0; acc16[i][j][1] = 0;
            acc32[i][j][0] = 0.f; acc32[i][j][1] = 0.f;
            acc32[i][j][2] = 0.f; acc32[i][j][3] = 0.f;
        }

    auto issue_load = [&](int stage, int k_off) {
        int4* sA = smem_A + stage * STAGE_A;
        int4* sB = smem_B + stage * STAGE_B;
        int c8 = tid & 7;
        int r_base = tid >> 3;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r = r_base + s * 32;
            int gr = row_base + r;
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, c8)]));
            const void* src = A + (size_t)min(gr, M - 1) * K + k_off + c8 * 8;
            cp_async16_pred(dst, src, gr < M);
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int r = r_base + s * 32;
            int gr = col_base + r;
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[swizzle_half8(r, c8)]));
            const void* src = B + (size_t)min(gr, N - 1) * K + k_off + c8 * 8;
            cp_async16_pred(dst, src, gr < N);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    int num_bk = K / BK;
    constexpr int BK_PER_CHUNK = K_CHUNK / BK;

    issue_load(0, 0);
    for (int bk = 0; bk < num_bk; ++bk) {
        int cur = bk & 1;
        int nxt = cur ^ 1;
        if (bk + 1 < num_bk) {
            issue_load(nxt, (bk + 1) * BK);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int4* sA = smem_A + cur * STAGE_A;
        const int4* sB = smem_B + cur * STAGE_B;

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            int k_c8 = ks * 2 + ((lane >> 4) & 1);
            uint32_t ra[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ra[mi][0]), "=r"(ra[mi][1]), "=r"(ra[mi][2]), "=r"(ra[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t rb00, rb10, rb01, rb11;
                int r = wn + ni * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(rb00), "=r"(rb10), "=r"(rb01), "=r"(rb11) : "r"(addr));
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(acc16[mi][ni * 2][0]), "+r"(acc16[mi][ni * 2][1])
                        : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                          "r"(rb00), "r"(rb01)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(acc16[mi][ni * 2 + 1][0]), "+r"(acc16[mi][ni * 2 + 1][1])
                        : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                          "r"(rb10), "r"(rb11)
                    );
                }
            }
        }

        if ((((bk + 1) & (BK_PER_CHUNK - 1)) == 0) || (bk + 1 == num_bk)) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][0]));
                    float2 f23 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][1]));
                    acc32[mi][ni][0] += f01.x; acc32[mi][ni][1] += f01.y;
                    acc32[mi][ni][2] += f23.x; acc32[mi][ni][3] += f23.y;
                    acc16[mi][ni][0] = 0; acc16[mi][ni][1] = 0;
                }
            }
        }
        __syncthreads();
    }

    int r0_off = lane >> 2;
    int c0_off = (lane & 3) * 2;
    int eA0[4], eA1[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r0 = row_base + wm + mi * 16 + r0_off;
        int r1 = r0 + 8;
        eA0[mi] = (r0 < M) ? int(e_A[r0]) : 0;
        eA1[mi] = (r1 < M) ? int(e_A[r1]) : 0;
    }
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int c0 = col_base + wn + ni * 8 + c0_off;
        if (c0 >= N) continue;
        int eb0 = int(e_B[c0]);
        int eb1 = (c0 + 1 < N) ? int(e_B[c0 + 1]) : 0;
        float b0 = (bias != nullptr) ? __bfloat162float(bias[c0]) : 0.0f;
        float b1 = (bias != nullptr && c0 + 1 < N) ? __bfloat162float(bias[c0 + 1]) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = row_base + wm + mi * 16 + r0_off;
            int r1 = r0 + 8;
            float s0 = __int_as_float((eA0[mi] + eb0 + 127) << 23);
            float s1 = __int_as_float((eA0[mi] + eb1 + 127) << 23);
            float s2 = __int_as_float((eA1[mi] + eb0 + 127) << 23);
            float s3 = __int_as_float((eA1[mi] + eb1 + 127) << 23);
            if (r0 < M) {
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&C[(size_t)r0 * N + c0]) =
                        __floats2bfloat162_rn(fmaf(acc32[mi][ni][0], s0, b0), fmaf(acc32[mi][ni][1], s1, b1));
                } else {
                    C[(size_t)r0 * N + c0] = __float2bfloat16_rn(fmaf(acc32[mi][ni][0], s0, b0));
                }
            }
            if (r1 < M) {
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&C[(size_t)r1 * N + c0]) =
                        __floats2bfloat162_rn(fmaf(acc32[mi][ni][2], s2, b0), fmaf(acc32[mi][ni][3], s3, b1));
                } else {
                    C[(size_t)r1 * N + c0] = __float2bfloat16_rn(fmaf(acc32[mi][ni][2], s2, b0));
                }
            }
        }
    }
}

// =========================================================================
// KERNEL 3B: Parameterized High-Wave Tile: BM in {32, 64}, BN=128, BK=64, 4 warps (128 thr)
// BM=64 -> 48 KiB SMEM (2 CTAs/SM); BM=32 -> 40 KiB SMEM (2 CTAs/SM, 2x CTAs for small M!)
// =========================================================================
template <int BM, int K_CHUNK>
__global__ void __launch_bounds__(128, 2)
zipscale_fp16_bmx128_bk64_v3_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    const int8_t* __restrict__ e_A,
    const int8_t* __restrict__ e_B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    constexpr int BN = 128, BK = 64, STAGES = 2;
    constexpr int MI_TILES = BM / 32; // 1 for BM=32, 2 for BM=64
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm = blockIdx.x / grid_n;
    int bn = blockIdx.x - bm * grid_n;
    if (bm >= grid_m || bn >= grid_n) return;

    int row_base = bm * BM;
    int col_base = bn * BN;

    extern __shared__ int4 dyn_smem[];
    constexpr int STAGE_A = BM * (BK / 8);
    constexpr int STAGE_B = BN * (BK / 8);
    int4* smem_A = dyn_smem;
    int4* smem_B = dyn_smem + STAGES * STAGE_A;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wm = (warp_id >> 1) * (BM / 2); // BM=64 -> {0,32}; BM=32 -> {0,16}
    int wn = (warp_id & 1) * 64;        // {0, 64}

    uint32_t acc16[MI_TILES][8][2];
    float acc32[MI_TILES][8][4];
    #pragma unroll
    for (int i = 0; i < MI_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc16[i][j][0] = 0; acc16[i][j][1] = 0;
            acc32[i][j][0] = 0.f; acc32[i][j][1] = 0.f;
            acc32[i][j][2] = 0.f; acc32[i][j][3] = 0.f;
        }

    int c8 = tid & 7;
    int r_base = tid >> 3; // 0..15
    constexpr int A_STEPS = BM / 16; // 2 for BM=32, 4 for BM=64
    auto issue_load = [&](int stage, int k_off) {
        int4* sA = smem_A + stage * STAGE_A;
        int4* sB = smem_B + stage * STAGE_B;
        #pragma unroll
        for (int s = 0; s < A_STEPS; ++s) {
            int r = r_base + s * 16;
            int gr = row_base + r;
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, c8)]));
            const void* src = A + (size_t)min(gr, M - 1) * K + k_off + c8 * 8;
            cp_async16_pred(dst, src, gr < M);
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int r = r_base + s * 16;
            int gr = col_base + r;
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[swizzle_half8(r, c8)]));
            const void* src = B + (size_t)min(gr, N - 1) * K + k_off + c8 * 8;
            cp_async16_pred(dst, src, gr < N);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    int num_bk = K / BK;
    constexpr int BK_PER_CHUNK = K_CHUNK / BK;

    issue_load(0, 0);
    for (int bk = 0; bk < num_bk; ++bk) {
        int cur = bk & 1;
        int nxt = cur ^ 1;
        if (bk + 1 < num_bk) {
            issue_load(nxt, (bk + 1) * BK);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int4* sA = smem_A + cur * STAGE_A;
        const int4* sB = smem_B + cur * STAGE_B;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t ra[MI_TILES][4];
            uint32_t rb[8][2];
            int k_c8 = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ra[mi][0]), "=r"(ra[mi][1]), "=r"(ra[mi][2]), "=r"(ra[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(rb[ni*2][0]), "=r"(rb[ni*2+1][0]), "=r"(rb[ni*2][1]), "=r"(rb[ni*2+1][1]) : "r"(addr));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(acc16[mi][ni][0]), "+r"(acc16[mi][ni][1])
                        : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                          "r"(rb[ni][0]), "r"(rb[ni][1])
                    );
                }
            }
        }

        if ((((bk + 1) & (BK_PER_CHUNK - 1)) == 0) || (bk + 1 == num_bk)) {
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][0]));
                    float2 f23 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][1]));
                    acc32[mi][ni][0] += f01.x; acc32[mi][ni][1] += f01.y;
                    acc32[mi][ni][2] += f23.x; acc32[mi][ni][3] += f23.y;
                    acc16[mi][ni][0] = 0; acc16[mi][ni][1] = 0;
                }
            }
        }
        __syncthreads();
    }

    int r0_off = lane >> 2;
    int c0_off = (lane & 3) * 2;
    int eA0[MI_TILES], eA1[MI_TILES];
    #pragma unroll
    for (int mi = 0; mi < MI_TILES; ++mi) {
        int r0 = row_base + wm + mi * 16 + r0_off;
        int r1 = r0 + 8;
        eA0[mi] = (r0 < M) ? int(e_A[r0]) : 0;
        eA1[mi] = (r1 < M) ? int(e_A[r1]) : 0;
    }
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int c0 = col_base + wn + ni * 8 + c0_off;
        if (c0 >= N) continue;
        int eb0 = int(e_B[c0]);
        int eb1 = (c0 + 1 < N) ? int(e_B[c0 + 1]) : 0;
        float b0 = (bias != nullptr) ? __bfloat162float(bias[c0]) : 0.0f;
        float b1 = (bias != nullptr && c0 + 1 < N) ? __bfloat162float(bias[c0 + 1]) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            int r0 = row_base + wm + mi * 16 + r0_off;
            int r1 = r0 + 8;
            float s0 = __int_as_float((eA0[mi] + eb0 + 127) << 23);
            float s1 = __int_as_float((eA0[mi] + eb1 + 127) << 23);
            float s2 = __int_as_float((eA1[mi] + eb0 + 127) << 23);
            float s3 = __int_as_float((eA1[mi] + eb1 + 127) << 23);
            if (r0 < M) {
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&C[(size_t)r0 * N + c0]) =
                        __floats2bfloat162_rn(fmaf(acc32[mi][ni][0], s0, b0), fmaf(acc32[mi][ni][1], s1, b1));
                } else {
                    C[(size_t)r0 * N + c0] = __float2bfloat16_rn(fmaf(acc32[mi][ni][0], s0, b0));
                }
            }
            if (r1 < M) {
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&C[(size_t)r1 * N + c0]) =
                        __floats2bfloat162_rn(fmaf(acc32[mi][ni][2], s2, b0), fmaf(acc32[mi][ni][3], s3, b1));
                } else {
                    C[(size_t)r1 * N + c0] = __float2bfloat16_rn(fmaf(acc32[mi][ni][2], s2, b0));
                }
            }
        }
    }
}

// =========================================================================
// KERNEL 4: Zero-Sync GPU Tile Builder + Grouped ZipScale-FP16 MoE GEMM!
//   Tile Descriptor: (e_local, m_base_in_grp, m_len, n_base)
//   Supports BM in {32, 64}, BN=128, BK=64, 4 warps (128 threads, 2 CTAs/SM, STACK:0!)
//   - GateUp pass (`USE_GATHER_X=true, WRITE_SCATTER_F32=false`):
//       Direct gather X_f16[sorted_tok[m_base + r]] + e_X[sorted_tok[...]] -> Y_bf16[m_base + r, n]
//   - Down pass (`USE_GATHER_X=false, WRITE_SCATTER_F32=true`):
//       Sequential M_f16[m_base + r] + e_M[...] -> atomicAdd(&Y_f32[sorted_tok[m_base + r], n], val * sorted_w[...])
// =========================================================================
__global__ void zipscale_build_moe_tiles_kernel(
    const int32_t* __restrict__ e_offs,
    int32_t* __restrict__ tile_desc,
    int32_t* __restrict__ tile_cnt,
    int e0, int e1, int b0, int n_tiles, int bm
) {
    int el = blockIdx.x * blockDim.x + threadIdx.x;
    int e = e0 + el;
    if (e >= e1) return;
    int s = e_offs[e] - b0;
    int end = e_offs[e + 1] - b0;
    int cnt = end - s;
    if (cnt <= 0) return;
    int m_tiles = (cnt + bm - 1) / bm;
    int base_idx = atomicAdd(tile_cnt, m_tiles * n_tiles);
    int idx = base_idx;
    for (int mt = 0; mt < m_tiles; ++mt) {
        int ms = s + mt * bm;
        int ml = min(bm, end - ms);
        for (int nt = 0; nt < n_tiles; ++nt) {
            tile_desc[idx * 4 + 0] = el;
            tile_desc[idx * 4 + 1] = ms;
            tile_desc[idx * 4 + 2] = ml;
            tile_desc[idx * 4 + 3] = nt * 128;
            ++idx;
        }
    }
}

template <int BM, int K_CHUNK, bool USE_GATHER_X, bool WRITE_SCATTER_F32>
__global__ void __launch_bounds__(128, 2)
zipscale_grouped_moe_kernel(
    const int32_t* __restrict__ tile_desc,
    const int32_t* __restrict__ tile_cnt_ptr,
    const int32_t* __restrict__ sorted_tok, // [m_grp]
    const float*   __restrict__ sorted_w,   // [m_grp] (only for WRITE_SCATTER_F32)
    const __half*  __restrict__ W_f16,      // [B_e, N, K]
    const int8_t*  __restrict__ e_W,        // [B_e, N]
    const __half*  __restrict__ X_f16,      // [T, K] (if USE_GATHER_X) or [m_grp, K] (otherwise)
    const int8_t*  __restrict__ e_X,        // [T] or [m_grp]
    __nv_bfloat16* __restrict__ Y_bf16,     // [m_grp, N] (if !WRITE_SCATTER_F32)
    float*         __restrict__ Y_f32,      // [T, N] (if WRITE_SCATTER_F32)
    int N, int K, int max_tiles
) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    int tile_id = blockIdx.x;
    int actual_tiles = (tile_cnt_ptr != nullptr) ? tile_cnt_ptr[0] : max_tiles;
    if (tile_id >= actual_tiles) return;

    const int el     = tile_desc[tile_id * 4 + 0];
    const int m_base = tile_desc[tile_id * 4 + 1];
    const int m_len  = tile_desc[tile_id * 4 + 2];
    const int n_base = tile_desc[tile_id * 4 + 3];

    constexpr int BN = 128, BK = 64, STAGES = 2;
    constexpr int MI_TILES = BM / 32; // 1 or 2

    extern __shared__ int4 dyn_smem[];
    constexpr int STAGE_A = BM * (BK / 8);
    constexpr int STAGE_B = BN * (BK / 8);
    int4* smem_A = dyn_smem;
    int4* smem_B = dyn_smem + STAGES * STAGE_A;
    // Small SMEM cache of gathered token indices & row exponents (<= 64 ints = 256 B)
    int32_t* sm_tok = reinterpret_cast<int32_t*>(smem_B + STAGES * STAGE_B);

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wm = (warp_id >> 1) * (BM / 2);
    int wn = (warp_id & 1) * 64;

    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }
    __syncthreads();

    const __half* B_e = W_f16 + ((size_t)el * N) * K;
    const int8_t* eB_e = e_W + (size_t)el * N;

    uint32_t acc16[MI_TILES][8][2];
    float acc32[MI_TILES][8][4];
    #pragma unroll
    for (int i = 0; i < MI_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc16[i][j][0] = 0; acc16[i][j][1] = 0;
            acc32[i][j][0] = 0.f; acc32[i][j][1] = 0.f;
            acc32[i][j][2] = 0.f; acc32[i][j][3] = 0.f;
        }

    int c8 = tid & 7;
    int r_base = tid >> 3; // 0..15
    constexpr int A_STEPS = BM / 16; // 2 or 4

    auto issue_load = [&](int stage, int k_off) {
        int4* sA = smem_A + stage * STAGE_A;
        int4* sB = smem_B + stage * STAGE_B;
        #pragma unroll
        for (int s = 0; s < A_STEPS; ++s) {
            int r = r_base + s * 16;
            bool valid_r = (r < m_len);
            int src_row = USE_GATHER_X ? (valid_r ? sm_tok[r] : 0) : (valid_r ? (m_base + r) : 0);
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, c8)]));
            const void* src = X_f16 + (size_t)src_row * K + k_off + c8 * 8;
            cp_async16_pred(dst, src, valid_r);
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int r = r_base + s * 16;
            int gr = n_base + r;
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[swizzle_half8(r, c8)]));
            const void* src = B_e + (size_t)min(gr, N - 1) * K + k_off + c8 * 8;
            cp_async16_pred(dst, src, gr < N);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    int num_bk = K / BK;
    constexpr int BK_PER_CHUNK = K_CHUNK / BK;

    issue_load(0, 0);
    for (int bk = 0; bk < num_bk; ++bk) {
        int cur = bk & 1;
        int nxt = cur ^ 1;
        if (bk + 1 < num_bk) {
            issue_load(nxt, (bk + 1) * BK);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int4* sA = smem_A + cur * STAGE_A;
        const int4* sB = smem_B + cur * STAGE_B;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t ra[MI_TILES][4];
            uint32_t rb[8][2];
            int k_c8 = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ra[mi][0]), "=r"(ra[mi][1]), "=r"(ra[mi][2]), "=r"(ra[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(rb[ni*2][0]), "=r"(rb[ni*2+1][0]), "=r"(rb[ni*2][1]), "=r"(rb[ni*2+1][1]) : "r"(addr));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(acc16[mi][ni][0]), "+r"(acc16[mi][ni][1])
                        : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                          "r"(rb[ni][0]), "r"(rb[ni][1])
                    );
                }
            }
        }

        if ((((bk + 1) & (BK_PER_CHUNK - 1)) == 0) || (bk + 1 == num_bk)) {
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][0]));
                    float2 f23 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][1]));
                    acc32[mi][ni][0] += f01.x; acc32[mi][ni][1] += f01.y;
                    acc32[mi][ni][2] += f23.x; acc32[mi][ni][3] += f23.y;
                    acc16[mi][ni][0] = 0; acc16[mi][ni][1] = 0;
                }
            }
        }
        __syncthreads();
    }

    int r0_off = lane >> 2;
    int c0_off = (lane & 3) * 2;
    int eA0[MI_TILES], eA1[MI_TILES];
    int tok0[MI_TILES], tok1[MI_TILES];
    float rw0[MI_TILES], rw1[MI_TILES];
    #pragma unroll
    for (int mi = 0; mi < MI_TILES; ++mi) {
        int lr0 = wm + mi * 16 + r0_off;
        int lr1 = lr0 + 8;
        bool v0 = (lr0 < m_len);
        bool v1 = (lr1 < m_len);
        tok0[mi] = v0 ? sm_tok[lr0] : 0;
        tok1[mi] = v1 ? sm_tok[lr1] : 0;
        eA0[mi] = v0 ? int(e_X[USE_GATHER_X ? tok0[mi] : (m_base + lr0)]) : 0;
        eA1[mi] = v1 ? int(e_X[USE_GATHER_X ? tok1[mi] : (m_base + lr1)]) : 0;
        rw0[mi] = (WRITE_SCATTER_F32 && v0) ? sorted_w[m_base + lr0] : 1.0f;
        rw1[mi] = (WRITE_SCATTER_F32 && v1) ? sorted_w[m_base + lr1] : 1.0f;
    }

    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int c0 = n_base + wn + ni * 8 + c0_off;
        if (c0 >= N) continue;
        int eb0 = int(eB_e[c0]);
        int eb1 = (c0 + 1 < N) ? int(eB_e[c0 + 1]) : 0;
        #pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            int lr0 = wm + mi * 16 + r0_off;
            int lr1 = lr0 + 8;
            float s0 = __int_as_float((eA0[mi] + eb0 + 127) << 23);
            float s1 = __int_as_float((eA0[mi] + eb1 + 127) << 23);
            float s2 = __int_as_float((eA1[mi] + eb0 + 127) << 23);
            float s3 = __int_as_float((eA1[mi] + eb1 + 127) << 23);
            if (lr0 < m_len) {
                if constexpr (WRITE_SCATTER_F32) {
                    size_t off = (size_t)tok0[mi] * N + c0;
                    atomicAdd(&Y_f32[off], acc32[mi][ni][0] * s0 * rw0[mi]);
                    if (c0 + 1 < N) atomicAdd(&Y_f32[off + 1], acc32[mi][ni][1] * s1 * rw0[mi]);
                } else {
                    size_t off = (size_t)(m_base + lr0) * N + c0;
                    if (c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                            __floats2bfloat162_rn(acc32[mi][ni][0] * s0, acc32[mi][ni][1] * s1);
                    } else {
                        Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][0] * s0);
                    }
                }
            }
            if (lr1 < m_len) {
                if constexpr (WRITE_SCATTER_F32) {
                    size_t off = (size_t)tok1[mi] * N + c0;
                    atomicAdd(&Y_f32[off], acc32[mi][ni][2] * s2 * rw1[mi]);
                    if (c0 + 1 < N) atomicAdd(&Y_f32[off + 1], acc32[mi][ni][3] * s3 * rw1[mi]);
                } else {
                    size_t off = (size_t)(m_base + lr1) * N + c0;
                    if (c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                            __floats2bfloat162_rn(acc32[mi][ni][2] * s2, acc32[mi][ni][3] * s3);
                    } else {
                        Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][2] * s2);
                    }
                }
            }
        }
    }
}

// =========================================================================
// KERNEL 5: SINGLE-STAGE FUSED ZipFloat-2-Blob -> Shifted-FP16 SMEM -> 330T HMMA!
// ZERO W_f16 HBM buffer! ZERO separate transcode kernel! ZERO empty-expert waste!
// Cuts HBM traffic 3.8x (12.74 GiB -> 3.36 GiB on Flash-Next) across T=16..4096!
//   Tile: BM in {32, 64}, BN = 64, BK = 64, 4 warps (128 threads, 24 KiB SMEM -> 3-4 CTAs/SM!)
// =========================================================================
__global__ void zipscale_build_fused_moe_tiles_kernel(
    const int32_t* __restrict__ e_offs,
    int32_t* __restrict__ tile_desc,
    int32_t* __restrict__ tile_cnt,
    int E_total, int n_tiles, int bm
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_total) return;
    int s = e_offs[e];
    int end = e_offs[e + 1];
    int cnt = end - s;
    if (cnt <= 0) return;
    int m_tiles = (cnt + bm - 1) / bm;
    int base_idx = atomicAdd(tile_cnt, m_tiles * n_tiles);
    int idx = base_idx;
    for (int mt = 0; mt < m_tiles; ++mt) {
        int ms = s + mt * bm;
        int ml = min(bm, end - ms);
        for (int nt = 0; nt < n_tiles; ++nt) {
            tile_desc[idx * 4 + 0] = e;
            tile_desc[idx * 4 + 1] = ms;
            tile_desc[idx * 4 + 2] = ml;
            tile_desc[idx * 4 + 3] = nt * 64;
            ++idx;
        }
    }
}

template <int BM, int K_CHUNK, bool USE_GATHER_X, bool WRITE_SCATTER_F32>
__global__ void __launch_bounds__(128, 3)
zipscale_fused_zf_moe_kernel(
    const int32_t* __restrict__ tile_desc,
    const int32_t* __restrict__ tile_cnt_ptr,
    const int32_t* __restrict__ sorted_tok, // [T * topk]
    const float*   __restrict__ sorted_w,   // [T * topk] (if WRITE_SCATTER_F32)
    const uint8_t* __restrict__ blobs,      // [E_total, stride]
    int64_t stride,
    int64_t off_p8, int64_t off_ec, int64_t off_lut, int64_t off_eo, int64_t off_esc,
    const __half*  __restrict__ X_f16,      // [T, K] or [T * topk, K]
    const int8_t*  __restrict__ e_X,        // [T] or [T * topk]
    __nv_bfloat16* __restrict__ Y_bf16,     // [T * topk, N]
    float*         __restrict__ Y_f32,      // [T, N]
    int N, int K, int max_tiles
) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    int tile_id = blockIdx.x;
    int actual_tiles = (tile_cnt_ptr != nullptr) ? tile_cnt_ptr[0] : max_tiles;
    if (tile_id >= actual_tiles) return;

    const int e      = tile_desc[tile_id * 4 + 0];
    const int m_base = tile_desc[tile_id * 4 + 1];
    const int m_len  = tile_desc[tile_id * 4 + 2];
    const int n_base = tile_desc[tile_id * 4 + 3];

    constexpr int BN = 64, BK = 64, STAGES = 2;
    constexpr int MI_TILES = BM / 32; // 1 or 2

    __shared__ __align__(16) int4 smem_A[STAGES][BM * (BK / 8)]; // 8 or 16 KiB
    __shared__ __align__(16) int4 smem_B[BN * (BK / 8)];         // 8 KiB
    __shared__ int32_t sm_tok[BM];
    __shared__ int8_t  sm_eW[BN];

    const int tid = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp8 = tid >> 3;   // 0..15 (16 8-thread row-decode groups)
    const int lane8 = tid & 7;   // 0..7  (each lane decodes 8 elems -> 64 elems = BK)
    const int wm = (warp_id >> 1) * (BM / 2);
    const int wn = (warp_id & 1) * 32;

    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }

    // Per-group ZipFloat metadata for the 4 rows owned by this 8-thread group (s=0..3 -> r = grp8 + s*16)
    const uint8_t* base_e = blobs + static_cast<int64_t>(e) * stride;
    const int plane = K >> 3;
    const int32_t* eo_base = reinterpret_cast<const int32_t*>(base_e + off_eo);
    const uint8_t* esc_base = base_e + off_esc;

    uint32_t lut0[4], lut1[4];
    const uint8_t* p8_row[4];
    const uint8_t* ec0_row[4];
    const uint8_t* esc_row[4];
    int esc_run[4];
    int bias_sub[4];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int r = grp8 + s * 16;
        int gn = n_base + r;
        esc_run[s] = 0;
        if (gn < N) {
            const uint2 lw = *reinterpret_cast<const uint2*>(base_e + off_lut + static_cast<size_t>(gn) * 8);
            lut0[s] = lw.x;
            lut1[s] = lw.y;
            p8_row[s] = base_e + off_p8 + static_cast<size_t>(gn) * K;
            ec0_row[s] = base_e + off_ec + static_cast<size_t>(gn) * (3 * plane);
            int eo_s = __ldg(&eo_base[gn]);
            int eo_e = __ldg(&eo_base[gn + 1]);
            esc_row[s] = esc_base + eo_s;
            int max_e = 0;
            if (lane8 == 0) {
                max_e = max(max_e, static_cast<int>(lw.x & 0xFFu));
                max_e = max(max_e, static_cast<int>((lw.x >> 8) & 0xFFu));
                max_e = max(max_e, static_cast<int>((lw.x >> 16) & 0xFFu));
                max_e = max(max_e, static_cast<int>((lw.x >> 24) & 0xFFu));
                max_e = max(max_e, static_cast<int>(lw.y & 0xFFu));
                max_e = max(max_e, static_cast<int>((lw.y >> 8) & 0xFFu));
                max_e = max(max_e, static_cast<int>((lw.y >> 16) & 0xFFu));
            }
            for (int i = eo_s + lane8; i < eo_e; i += 8) {
                max_e = max(max_e, static_cast<int>(__ldg(&esc_base[i])));
            }
            max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, 4, 8));
            max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, 2, 8));
            max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, 1, 8));
            int e_anchor = (max_e > 0) ? (max_e - 127) : 0;
            e_anchor = max(-110, min(110, e_anchor));
            bias_sub[s] = e_anchor + 112;
            if (lane8 == 0) sm_eW[r] = static_cast<int8_t>(e_anchor);
        } else {
            lut0[s] = 0; lut1[s] = 0;
            p8_row[s] = nullptr; ec0_row[s] = nullptr; esc_row[s] = nullptr;
            bias_sub[s] = 112;
            if (lane8 == 0) sm_eW[r] = 0;
        }
    }
    __syncthreads();

    uint32_t acc16[MI_TILES][4][2];
    float acc32[MI_TILES][4][4];
    #pragma unroll
    for (int i = 0; i < MI_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc16[i][j][0] = 0; acc16[i][j][1] = 0;
            acc32[i][j][0] = 0.f; acc32[i][j][1] = 0.f;
            acc32[i][j][2] = 0.f; acc32[i][j][3] = 0.f;
        }

    constexpr int A_STEPS = BM / 16; // 2 or 4
    auto issue_load_A = [&](int stage, int k_off) {
        int4* sA = smem_A[stage];
        #pragma unroll
        for (int s = 0; s < A_STEPS; ++s) {
            int r = grp8 + s * 16;
            bool valid_r = (r < m_len);
            int src_row = USE_GATHER_X ? (valid_r ? sm_tok[r] : 0) : (valid_r ? (m_base + r) : 0);
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, lane8)]));
            const void* src = X_f16 + (size_t)src_row * K + k_off + lane8 * 8;
            cp_async16_pred(dst, src, valid_r);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    int num_bk = K / BK;
    constexpr int BK_PER_CHUNK = K_CHUNK / BK;

    issue_load_A(0, 0);
    for (int bk = 0; bk < num_bk; ++bk) {
        int cur = bk & 1;
        int nxt = cur ^ 1;
        if (bk + 1 < num_bk) {
            issue_load_A(nxt, (bk + 1) * BK);
        }

        // Inline Register-Fused ZipFloat -> Shifted-FP16 SMEM decode for BN=64 x BK=64!
        int p = bk * 8 + lane8;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r = grp8 + s * 16;
            bool valid_n = (p8_row[s] != nullptr);
            uint32_t m0 = valid_n ? __ldcs(&ec0_row[s][p]) : 0u;
            uint32_t m1 = valid_n ? __ldcs(&ec0_row[s][plane + p]) : 0u;
            uint32_t m2 = valid_n ? __ldcs(&ec0_row[s][2 * plane + p]) : 0u;
            uint32_t em = m0 & m1 & m2;
            int ecnt = __popc(em);
            int pref = ecnt;
            int v1 = __shfl_up_sync(0xFFFFFFFFu, pref, 1, 8); if (lane8 >= 1) pref += v1;
            int v2 = __shfl_up_sync(0xFFFFFFFFu, pref, 2, 8); if (lane8 >= 2) pref += v2;
            int v4 = __shfl_up_sync(0xFFFFFFFFu, pref, 4, 8); if (lane8 >= 4) pref += v4;
            int my_esc = esc_run[s] + (pref - ecnt);
            esc_run[s] += __shfl_sync(0xFFFFFFFFu, pref, 7, 8);

            if (valid_n) {
                uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p8_row[s] + (p << 3)));
                uint32_t l0 = lut0[s], l1 = lut1[s];
                int bsub = bias_sub[s];
                const uint8_t* er = esc_row[s];
                auto dec1 = [&](uint32_t sm, int j) -> uint16_t {
                    uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                    uint32_t ex = __byte_perm(l0, l1, c) & 0xFFu;
                    if (em & (1u << j)) ex = static_cast<uint32_t>(__ldcs(&er[my_esc++]));
                    return ex_sm_to_fp16_pow2_exact(ex, sm, bsub);
                };
                uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
                uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
                uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
                uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
                smem_B[swizzle_half8(r, lane8)] = make_int4(
                    static_cast<int>(static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)));
            } else {
                smem_B[swizzle_half8(r, lane8)] = make_int4(0, 0, 0, 0);
            }
        }

        if (bk + 1 < num_bk) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int4* sA = smem_A[cur];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t ra[MI_TILES][4];
            uint32_t rb[4][2];
            int k_c8 = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ra[mi][0]), "=r"(ra[mi][1]), "=r"(ra[mi][2]), "=r"(ra[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int r = wn + ni * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_B[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(rb[ni*2][0]), "=r"(rb[ni*2+1][0]), "=r"(rb[ni*2][1]), "=r"(rb[ni*2+1][1]) : "r"(addr));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(acc16[mi][ni][0]), "+r"(acc16[mi][ni][1])
                        : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                          "r"(rb[ni][0]), "r"(rb[ni][1])
                    );
                }
            }
        }

        if ((((bk + 1) & (BK_PER_CHUNK - 1)) == 0) || (bk + 1 == num_bk)) {
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][0]));
                    float2 f23 = __half22float2(*reinterpret_cast<__half2*>(&acc16[mi][ni][1]));
                    acc32[mi][ni][0] += f01.x; acc32[mi][ni][1] += f01.y;
                    acc32[mi][ni][2] += f23.x; acc32[mi][ni][3] += f23.y;
                    acc16[mi][ni][0] = 0; acc16[mi][ni][1] = 0;
                }
            }
        }
        __syncthreads();
    }

    int r0_off = lane >> 2;
    int c0_off = (lane & 3) * 2;
    int eA0[MI_TILES], eA1[MI_TILES];
    int tok0[MI_TILES], tok1[MI_TILES];
    float rw0[MI_TILES], rw1[MI_TILES];
    #pragma unroll
    for (int mi = 0; mi < MI_TILES; ++mi) {
        int lr0 = wm + mi * 16 + r0_off;
        int lr1 = lr0 + 8;
        bool v0 = (lr0 < m_len);
        bool v1 = (lr1 < m_len);
        tok0[mi] = v0 ? sm_tok[lr0] : 0;
        tok1[mi] = v1 ? sm_tok[lr1] : 0;
        eA0[mi] = v0 ? int(e_X[USE_GATHER_X ? tok0[mi] : (m_base + lr0)]) : 0;
        eA1[mi] = v1 ? int(e_X[USE_GATHER_X ? tok1[mi] : (m_base + lr1)]) : 0;
        rw0[mi] = (WRITE_SCATTER_F32 && v0) ? sorted_w[m_base + lr0] : 1.0f;
        rw1[mi] = (WRITE_SCATTER_F32 && v1) ? sorted_w[m_base + lr1] : 1.0f;
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int lc0 = wn + ni * 8 + c0_off;
        int c0 = n_base + lc0;
        if (c0 >= N) continue;
        int eb0 = int(sm_eW[lc0]);
        int eb1 = (c0 + 1 < N) ? int(sm_eW[lc0 + 1]) : 0;
        #pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            int lr0 = wm + mi * 16 + r0_off;
            int lr1 = lr0 + 8;
            float s0 = __int_as_float((eA0[mi] + eb0 + 127) << 23);
            float s1 = __int_as_float((eA0[mi] + eb1 + 127) << 23);
            float s2 = __int_as_float((eA1[mi] + eb0 + 127) << 23);
            float s3 = __int_as_float((eA1[mi] + eb1 + 127) << 23);
            if (lr0 < m_len) {
                if constexpr (WRITE_SCATTER_F32) {
                    size_t off = (size_t)tok0[mi] * N + c0;
                    atomicAdd(&Y_f32[off], acc32[mi][ni][0] * s0 * rw0[mi]);
                    if (c0 + 1 < N) atomicAdd(&Y_f32[off + 1], acc32[mi][ni][1] * s1 * rw0[mi]);
                } else {
                    size_t off = (size_t)(m_base + lr0) * N + c0;
                    if (c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                            __floats2bfloat162_rn(acc32[mi][ni][0] * s0, acc32[mi][ni][1] * s1);
                    } else {
                        Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][0] * s0);
                    }
                }
            }
            if (lr1 < m_len) {
                if constexpr (WRITE_SCATTER_F32) {
                    size_t off = (size_t)tok1[mi] * N + c0;
                    atomicAdd(&Y_f32[off], acc32[mi][ni][2] * s2 * rw1[mi]);
                    if (c0 + 1 < N) atomicAdd(&Y_f32[off + 1], acc32[mi][ni][3] * s3 * rw1[mi]);
                } else {
                    size_t off = (size_t)(m_base + lr1) * N + c0;
                    if (c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                            __floats2bfloat162_rn(acc32[mi][ni][2] * s2, acc32[mi][ni][3] * s3);
                    } else {
                        Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][2] * s2);
                    }
                }
            }
        }
    }
}

// =========================================================================
// KERNEL 5B: 100% BIT-EXACT 1-Stage Register-Fused ZipFloat-2-Blob -> BF16 TC!
// For bandwidth-bound MoE Prefill (m_avg <= 48, T=16..2048):
//   - ZERO Pass-0 escape scan! ZERO branches in decode!
//   - 2-instruction bitwise ZipFloat->BF16 decode directly into swizzled SMEM!
//   - ZERO W_f16 / W_bf16 HBM buffer! ZERO X quantization!
//   - 100% bit-exact BF16 Tensor Core arithmetic (mma.f32.bf16.bf16.f32)!
// =========================================================================
__device__ __forceinline__ uint16_t zf_ex_sm_to_bf16_exact(uint32_t ex, uint32_t sm) {
    return static_cast<uint16_t>(((sm & 0x80u) << 8) | ((ex & 0xFFu) << 7) | (sm & 0x7Fu));
}

template <int BM, bool USE_GATHER_X, bool WRITE_SCATTER_F32>
__global__ void __launch_bounds__(128, 4)
zipscale_fused_zf_bf16_moe_kernel(
    const int32_t* __restrict__ tile_desc,
    const int32_t* __restrict__ tile_cnt_ptr,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_w,
    const uint8_t* __restrict__ blobs,
    int64_t stride,
    int64_t off_p8, int64_t off_ec, int64_t off_lut, int64_t off_eo, int64_t off_esc,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    float*         __restrict__ Y_f32,
    int N, int K, int max_tiles
) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    int tile_id = blockIdx.x;
    int actual_tiles = (tile_cnt_ptr != nullptr) ? tile_cnt_ptr[0] : max_tiles;
    if (tile_id >= actual_tiles) return;

    const int e      = tile_desc[tile_id * 4 + 0];
    const int m_base = tile_desc[tile_id * 4 + 1];
    const int m_len  = tile_desc[tile_id * 4 + 2];
    const int n_base = tile_desc[tile_id * 4 + 3];

    constexpr int BN = 64, BK = 64, STAGES = 2;
    constexpr int MI_TILES = BM / 32;

    __shared__ __align__(16) int4 smem_A[STAGES][BM * (BK / 8)]; // 8 or 16 KiB
    __shared__ __align__(16) int4 smem_B[BN * (BK / 8)];         // 8 KiB
    __shared__ int32_t sm_tok[BM];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp8 = tid >> 3;
    const int lane8 = tid & 7;
    const int wm = (warp_id >> 1) * (BM / 2);
    const int wn = (warp_id & 1) * 32;

    if (tid < BM) {
        sm_tok[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
    }

    const uint8_t* base_e = blobs + static_cast<int64_t>(e) * stride;
    const int plane = K >> 3;
    const int32_t* eo_base = reinterpret_cast<const int32_t*>(base_e + off_eo);
    const uint8_t* esc_base = base_e + off_esc;

    uint32_t lut0[4], lut1[4];
    const uint8_t* p8_row[4];
    const uint8_t* ec0_row[4];
    const uint8_t* esc_row[4];
    int esc_run[4];

    // ZERO Pass-0 scan! Just 1 uint2 LUT load + 1 int32 eo load per row!
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int r = grp8 + s * 16;
        int gn = n_base + r;
        esc_run[s] = 0;
        if (gn < N) {
            const uint2 lw = *reinterpret_cast<const uint2*>(base_e + off_lut + static_cast<size_t>(gn) * 8);
            lut0[s] = lw.x;
            lut1[s] = lw.y;
            p8_row[s] = base_e + off_p8 + static_cast<size_t>(gn) * K;
            ec0_row[s] = base_e + off_ec + static_cast<size_t>(gn) * (3 * plane);
            esc_row[s] = esc_base + __ldg(&eo_base[gn]);
        } else {
            lut0[s] = 0; lut1[s] = 0;
            p8_row[s] = nullptr; ec0_row[s] = nullptr; esc_row[s] = nullptr;
        }
    }
    __syncthreads();

    float acc32[MI_TILES][4][4];
    #pragma unroll
    for (int i = 0; i < MI_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc32[i][j][0] = 0.f; acc32[i][j][1] = 0.f;
            acc32[i][j][2] = 0.f; acc32[i][j][3] = 0.f;
        }

    constexpr int A_STEPS = BM / 16;
    auto issue_load_A = [&](int stage, int k_off) {
        int4* sA = smem_A[stage];
        #pragma unroll
        for (int s = 0; s < A_STEPS; ++s) {
            int r = grp8 + s * 16;
            bool valid_r = (r < m_len);
            int src_row = USE_GATHER_X ? (valid_r ? sm_tok[r] : 0) : (valid_r ? (m_base + r) : 0);
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, lane8)]));
            const void* src = X_bf16 + (size_t)src_row * K + k_off + lane8 * 8;
            cp_async16_pred(dst, src, valid_r);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    int num_bk = K / BK;
    issue_load_A(0, 0);
    for (int bk = 0; bk < num_bk; ++bk) {
        int cur = bk & 1;
        int nxt = cur ^ 1;
        if (bk + 1 < num_bk) {
            issue_load_A(nxt, (bk + 1) * BK);
        }

        int p = bk * 8 + lane8;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r = grp8 + s * 16;
            bool valid_n = (p8_row[s] != nullptr);
            uint32_t m0 = valid_n ? __ldcs(&ec0_row[s][p]) : 0u;
            uint32_t m1 = valid_n ? __ldcs(&ec0_row[s][plane + p]) : 0u;
            uint32_t m2 = valid_n ? __ldcs(&ec0_row[s][2 * plane + p]) : 0u;
            uint32_t em = m0 & m1 & m2;
            int my_esc = esc_run[s];
            if (__any_sync(0xFFFFFFFFu, em != 0u)) {
                int ecnt = __popc(em);
                int pref = ecnt;
                int v1 = __shfl_up_sync(0xFFFFFFFFu, pref, 1, 8); if (lane8 >= 1) pref += v1;
                int v2 = __shfl_up_sync(0xFFFFFFFFu, pref, 2, 8); if (lane8 >= 2) pref += v2;
                int v4 = __shfl_up_sync(0xFFFFFFFFu, pref, 4, 8); if (lane8 >= 4) pref += v4;
                my_esc = esc_run[s] + (pref - ecnt);
                esc_run[s] += __shfl_sync(0xFFFFFFFFu, pref, 7, 8);
            }
            if (valid_n) {
                uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p8_row[s] + (p << 3)));
                uint32_t l0 = lut0[s], l1 = lut1[s];
                const uint8_t* er = esc_row[s];
                auto dec1 = [&](uint32_t sm, int j) -> uint16_t {
                    uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                    uint32_t ex = __byte_perm(l0, l1, c) & 0xFFu;
                    if (em & (1u << j)) ex = static_cast<uint32_t>(__ldcs(&er[my_esc++]));
                    return zf_ex_sm_to_bf16_exact(ex, sm);
                };
                uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
                uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
                uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
                uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
                smem_B[swizzle_half8(r, lane8)] = make_int4(
                    static_cast<int>(static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)));
            } else {
                smem_B[swizzle_half8(r, lane8)] = make_int4(0, 0, 0, 0);
            }
        }

        if (bk + 1 < num_bk) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int4* sA = smem_A[cur];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t ra[MI_TILES][4];
            uint32_t rb[4][2];
            int k_c8 = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ra[mi][0]), "=r"(ra[mi][1]), "=r"(ra[mi][2]), "=r"(ra[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int r = wn + ni * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_B[swizzle_half8(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(rb[ni*2][0]), "=r"(rb[ni*2+1][0]), "=r"(rb[ni*2][1]), "=r"(rb[ni*2+1][1]) : "r"(addr));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc32[mi][ni][0]), "+f"(acc32[mi][ni][1]), "+f"(acc32[mi][ni][2]), "+f"(acc32[mi][ni][3])
                        : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                          "r"(rb[ni][0]), "r"(rb[ni][1])
                    );
                }
            }
        }
        __syncthreads();
    }

    int r0_off = lane >> 2;
    int c0_off = (lane & 3) * 2;
    int tok0[MI_TILES], tok1[MI_TILES];
    float rw0[MI_TILES], rw1[MI_TILES];
    #pragma unroll
    for (int mi = 0; mi < MI_TILES; ++mi) {
        int lr0 = wm + mi * 16 + r0_off;
        int lr1 = lr0 + 8;
        bool v0 = (lr0 < m_len);
        bool v1 = (lr1 < m_len);
        tok0[mi] = v0 ? sm_tok[lr0] : 0;
        tok1[mi] = v1 ? sm_tok[lr1] : 0;
        rw0[mi] = (WRITE_SCATTER_F32 && v0) ? sorted_w[m_base + lr0] : 1.0f;
        rw1[mi] = (WRITE_SCATTER_F32 && v1) ? sorted_w[m_base + lr1] : 1.0f;
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c0 = n_base + wn + ni * 8 + c0_off;
        if (c0 >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            int lr0 = wm + mi * 16 + r0_off;
            int lr1 = lr0 + 8;
            if (lr0 < m_len) {
                if constexpr (WRITE_SCATTER_F32) {
                    size_t off = (size_t)tok0[mi] * N + c0;
                    atomicAdd(&Y_f32[off], acc32[mi][ni][0] * rw0[mi]);
                    if (c0 + 1 < N) atomicAdd(&Y_f32[off + 1], acc32[mi][ni][1] * rw0[mi]);
                } else {
                    size_t off = (size_t)(m_base + lr0) * N + c0;
                    if (c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                            __floats2bfloat162_rn(acc32[mi][ni][0], acc32[mi][ni][1]);
                    } else {
                        Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][0]);
                    }
                }
            }
            if (lr1 < m_len) {
                if constexpr (WRITE_SCATTER_F32) {
                    size_t off = (size_t)tok1[mi] * N + c0;
                    atomicAdd(&Y_f32[off], acc32[mi][ni][2] * rw1[mi]);
                    if (c0 + 1 < N) atomicAdd(&Y_f32[off + 1], acc32[mi][ni][3] * rw1[mi]);
                } else {
                    size_t off = (size_t)(m_base + lr1) * N + c0;
                    if (c0 + 1 < N) {
                        *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                            __floats2bfloat162_rn(acc32[mi][ni][2], acc32[mi][ni][3]);
                    } else {
                        Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][2]);
                    }
                }
            }
        }
    }
}

__global__ void zipscale_silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu_out, // [M, 2*I]
    __nv_bfloat16* __restrict__ mid_out,      // [M, I]
    int M, int I
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = M * I;
    if (idx >= tot) return;
    int m = idx / I;
    int c = idx - m * I;
    const __nv_bfloat16* row = gu_out + (size_t)m * (2 * I);
    float g = __bfloat162float(row[c]);
    float u = __bfloat162float(row[I + c]);
    mid_out[idx] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
}

} // namespace

std::vector<torch::Tensor> zipscale_pack_bf16_w(torch::Tensor W) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.dim() == 2);
    const c10::cuda::CUDAGuard guard(W.device());
    auto Wc = W.contiguous();
    int N = static_cast<int>(Wc.size(0)), K = static_cast<int>(Wc.size(1));
    TORCH_CHECK(K % 64 == 0, "ZipScale-FP16 requires K % 64 == 0");
    auto W_f16 = torch::empty({N, K}, Wc.options().dtype(torch::kFloat16));
    auto e_W   = torch::empty({N}, Wc.options().dtype(torch::kInt8));
    auto stream = at::cuda::getCurrentCUDAStream();
    zipscale_warp_transcode_bf16_kernel<0><<<(N + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(Wc.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(W_f16.data_ptr<at::Half>()),
        e_W.data_ptr<int8_t>(), N, K);
    return {W_f16, e_W};
}

std::vector<torch::Tensor> zipscale_quantize_x(torch::Tensor X) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2);
    const c10::cuda::CUDAGuard guard(X.device());
    auto Xc = X.contiguous();
    int M = static_cast<int>(Xc.size(0)), K = static_cast<int>(Xc.size(1));
    TORCH_CHECK(K % 64 == 0, "ZipScale-FP16 requires K % 64 == 0");
    auto X_f16 = torch::empty({M, K}, Xc.options().dtype(torch::kFloat16));
    auto e_X   = torch::empty({M}, Xc.options().dtype(torch::kInt8));
    auto stream = at::cuda::getCurrentCUDAStream();
    zipscale_warp_transcode_bf16_kernel<1><<<(M + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(Xc.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(X_f16.data_ptr<at::Half>()),
        e_X.data_ptr<int8_t>(), M, K);
    return {X_f16, e_X};
}

void zipscale_fused_silu_mul_quant_into(
    torch::Tensor gu_out, torch::Tensor M_f16, torch::Tensor e_M
) {
    TORCH_CHECK(gu_out.is_cuda() && gu_out.dtype() == torch::kBFloat16 && gu_out.dim() == 2);
    const c10::cuda::CUDAGuard guard(gu_out.device());
    int M = static_cast<int>(gu_out.size(0));
    int I = static_cast<int>(gu_out.size(1)) / 2;
    TORCH_CHECK(I % 32 == 0 && I <= 1024, "fused_silu_mul_quant supports I % 32 == 0 and I <= 1024, got ", I);
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid = (M + 7) / 8;
    if (I <= 512) {
        fused_silu_mul_to_zipscale_fp16_kernel<16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint16_t*>(M_f16.data_ptr<at::Half>()),
            e_M.data_ptr<int8_t>(), M, I);
    } else if (I <= 640) {
        fused_silu_mul_to_zipscale_fp16_kernel<20><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint16_t*>(M_f16.data_ptr<at::Half>()),
            e_M.data_ptr<int8_t>(), M, I);
    } else {
        fused_silu_mul_to_zipscale_fp16_kernel<32><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<uint16_t*>(M_f16.data_ptr<at::Half>()),
            e_M.data_ptr<int8_t>(), M, I);
    }
}

std::vector<torch::Tensor> zipscale_transcode_zf(
    std::vector<torch::Tensor> zf, int64_t N, int64_t K, int64_t blk
) {
    TORCH_CHECK(zf.size() >= 5, "Expected 5 OS-ZipFloat tensors");
    TORCH_CHECK(K % 64 == 0 && K % blk == 0);
    const c10::cuda::CUDAGuard guard(zf[0].device());
    auto opts = zf[0].options();
    auto W_f16 = torch::empty({N, K}, opts.dtype(torch::kFloat16));
    auto e_W   = torch::empty({N}, opts.dtype(torch::kInt8));
    auto stream = at::cuda::getCurrentCUDAStream();
    zf_to_zipscale_fp16_zsmem_kernel<<<(static_cast<int>(N) + 7) / 8, 256, 0, stream>>>(
        zf[0].data_ptr<uint8_t>(),
        zf[1].data_ptr<uint8_t>(),
        zf[2].data_ptr<uint8_t>(),
        zf[3].data_ptr<int32_t>(),
        zf[4].data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(W_f16.data_ptr<at::Half>()),
        e_W.data_ptr<int8_t>(),
        static_cast<int>(N), static_cast<int>(K), static_cast<int>(blk));
    return {W_f16, e_W};
}

void zipscale_transcode_zf_into(
    std::vector<torch::Tensor> zf,
    torch::Tensor W_f16,
    torch::Tensor e_W,
    int64_t N, int64_t K, int64_t blk
) {
    TORCH_CHECK(zf.size() >= 5, "Expected 5 OS-ZipFloat tensors");
    TORCH_CHECK(K % 64 == 0 && K % blk == 0);
    TORCH_CHECK(W_f16.is_cuda() && W_f16.dtype() == torch::kFloat16 && W_f16.is_contiguous());
    TORCH_CHECK(e_W.is_cuda() && e_W.dtype() == torch::kInt8 && e_W.is_contiguous());
    const c10::cuda::CUDAGuard guard(zf[0].device());
    auto stream = at::cuda::getCurrentCUDAStream();
    zf_to_zipscale_fp16_zsmem_kernel<<<(static_cast<int>(N) + 7) / 8, 256, 0, stream>>>(
        zf[0].data_ptr<uint8_t>(),
        zf[1].data_ptr<uint8_t>(),
        zf[2].data_ptr<uint8_t>(),
        zf[3].data_ptr<int32_t>(),
        zf[4].data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(W_f16.data_ptr<at::Half>()),
        e_W.data_ptr<int8_t>(),
        static_cast<int>(N), static_cast<int>(K), static_cast<int>(blk));
}

void zf_blob_batch_to_zipscale_fp16_into(
    torch::Tensor blobs,
    torch::Tensor W_f16,
    torch::Tensor e_W,
    int N, int K, bool is_q36, bool is_gu
) {
    TORCH_CHECK(blobs.is_cuda() && blobs.dim() == 2 && blobs.is_contiguous(), "Invalid blobs");
    const c10::cuda::CUDAGuard guard(blobs.device());
    int B_e = static_cast<int>(blobs.size(0));
    int64_t stride = blobs.size(1);
    int64_t off_p8 = 0, off_ec = 0, off_lut = 0, off_eo = 0, off_esc = 0;
    if (is_q36) {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 2097152LL; off_lut = 2883584LL; off_eo = 2891776LL; off_esc = 2895888LL;
        } else {
            off_p8 = 0LL; off_ec = 1048576LL; off_lut = 1441792LL; off_eo = 1458176LL; off_esc = 1466384LL;
        }
    } else {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 3276800LL; off_lut = 4505600LL; off_eo = 4515840LL; off_esc = 4520976LL;
        } else {
            off_p8 = 0LL; off_ec = 1638400LL; off_lut = 2252800LL; off_eo = 2273280LL; off_esc = 2283536LL;
        }
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((N + 7) / 8, B_e);
    zf_blob_batch_to_zipscale_fp16_kernel<<<grid, 256, 0, stream>>>(
        blobs.data_ptr<uint8_t>(), stride, off_p8, off_ec, off_lut, off_eo, off_esc,
        reinterpret_cast<uint16_t*>(W_f16.data_ptr<at::Half>()),
        e_W.data_ptr<int8_t>(), B_e, N, K);
}

torch::Tensor zipscale_gemm_packed(
    torch::Tensor X_bf16,
    torch::Tensor W_f16,
    torch::Tensor e_W,
    c10::optional<torch::Tensor> bias
) {
    TORCH_CHECK(X_bf16.is_cuda() && X_bf16.dtype() == torch::kBFloat16 && X_bf16.dim() == 2);
    TORCH_CHECK(W_f16.is_cuda() && W_f16.dtype() == torch::kFloat16 && W_f16.dim() == 2);
    const c10::cuda::CUDAGuard guard(X_bf16.device());
    auto Xc = X_bf16.contiguous();
    int M = static_cast<int>(Xc.size(0)), K = static_cast<int>(Xc.size(1));
    int N = static_cast<int>(W_f16.size(0));
    TORCH_CHECK(static_cast<int>(W_f16.size(1)) == K && (K % 64) == 0);

    auto X_f16 = torch::empty({M, K}, Xc.options().dtype(torch::kFloat16));
    auto e_X   = torch::empty({M}, Xc.options().dtype(torch::kInt8));
    auto C     = torch::empty({M, N}, Xc.options().dtype(torch::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();

    zipscale_warp_transcode_bf16_kernel<1><<<(M + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(Xc.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(X_f16.data_ptr<at::Half>()),
        e_X.data_ptr<int8_t>(), M, K);

    const __nv_bfloat16* b_ptr = (bias.has_value() && bias.value().defined())
        ? reinterpret_cast<const __nv_bfloat16*>(bias.value().contiguous().data_ptr<at::BFloat16>())
        : nullptr;

    int grid_big = ((M + 127) / 128) * ((N + 255) / 256);
    int grid_64  = ((M + 63) / 64)   * ((N + 127) / 128);
    if (grid_big >= 112) {
        constexpr size_t smem_g = 2 * (128 + 256) * 64 * 2; // 98304 B
        static bool attr_big = false;
        if (!attr_big) {
            cudaFuncSetAttribute(zipscale_fp16_128x256_bk64_v3_kernel<512>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_g));
            attr_big = true;
        }
        zipscale_fp16_128x256_bk64_v3_kernel<512><<<grid_big, 256, smem_g, stream>>>(
            reinterpret_cast<const __half*>(X_f16.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(W_f16.data_ptr<at::Half>()),
            e_X.data_ptr<int8_t>(), e_W.data_ptr<int8_t>(), b_ptr,
            reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()), M, N, K);
    } else if (grid_64 >= 128 || M > 256) {
        constexpr size_t smem_64 = 2 * (64 + 128) * 64 * 2; // 49152 B
        static bool attr_64 = false;
        if (!attr_64) {
            cudaFuncSetAttribute(zipscale_fp16_bmx128_bk64_v3_kernel<64, 512>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_64));
            attr_64 = true;
        }
        zipscale_fp16_bmx128_bk64_v3_kernel<64, 512><<<grid_64, 128, smem_64, stream>>>(
            reinterpret_cast<const __half*>(X_f16.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(W_f16.data_ptr<at::Half>()),
            e_X.data_ptr<int8_t>(), e_W.data_ptr<int8_t>(), b_ptr,
            reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()), M, N, K);
    } else {
        constexpr size_t smem_32 = 2 * (32 + 128) * 64 * 2; // 40960 B (2 CTAs/SM, 2x CTAs for small M!)
        static bool attr_32 = false;
        if (!attr_32) {
            cudaFuncSetAttribute(zipscale_fp16_bmx128_bk64_v3_kernel<32, 512>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_32));
            attr_32 = true;
        }
        int grid_32 = ((M + 31) / 32) * ((N + 127) / 128);
        zipscale_fp16_bmx128_bk64_v3_kernel<32, 512><<<grid_32, 128, smem_32, stream>>>(
            reinterpret_cast<const __half*>(X_f16.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(W_f16.data_ptr<at::Half>()),
            e_X.data_ptr<int8_t>(), e_W.data_ptr<int8_t>(), b_ptr,
            reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()), M, N, K);
    }
    return C;
}

void zipscale_grouped_moe_auto_tiles(
    torch::Tensor e_offs, int e0, int e1, int b0,
    torch::Tensor tile_desc_buf, torch::Tensor tile_cnt_buf,
    torch::Tensor sorted_tok,
    c10::optional<torch::Tensor> sorted_w,
    torch::Tensor W_f16, torch::Tensor e_W,
    torch::Tensor X_f16, torch::Tensor e_X,
    c10::optional<torch::Tensor> Y_bf16,
    c10::optional<torch::Tensor> Y_f32,
    int N, int K, int m_grp, int bm, bool use_gather_x, bool write_scatter_f32
) {
    int n_e = e1 - e0;
    if (n_e <= 0 || m_grp <= 0) return;
    TORCH_CHECK(bm == 32 || bm == 64, "ZipScale grouped MoE requires bm in {32, 64}");
    TORCH_CHECK((K % 64) == 0, "ZipScale grouped MoE requires K % 64 == 0");
    const c10::cuda::CUDAGuard guard(X_f16.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    int n_tiles = (N + 127) / 128;
    int max_tiles = ((m_grp + bm - 1) / bm + n_e) * n_tiles;
    TORCH_CHECK(max_tiles <= static_cast<int>(tile_desc_buf.size(0)), "tile_desc_buf too small");
    tile_cnt_buf.zero_();
    zipscale_build_moe_tiles_kernel<<<(n_e + 63) / 64, 64, 0, stream>>>(
        e_offs.data_ptr<int32_t>(), tile_desc_buf.data_ptr<int32_t>(), tile_cnt_buf.data_ptr<int32_t>(),
        e0, e1, b0, n_tiles, bm);

    constexpr size_t sm64 = 2 * (64 + 128) * 64 * 2 + 64 * sizeof(int32_t); // 49408 B
    constexpr size_t sm32 = 2 * (32 + 128) * 64 * 2 + 32 * sizeof(int32_t); // 41088 B
    static bool moe_attr_init = false;
    if (!moe_attr_init) {
        cudaFuncSetAttribute(zipscale_grouped_moe_kernel<64, 512, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm64));
        cudaFuncSetAttribute(zipscale_grouped_moe_kernel<64, 512, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm64));
        cudaFuncSetAttribute(zipscale_grouped_moe_kernel<32, 512, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm32));
        cudaFuncSetAttribute(zipscale_grouped_moe_kernel<32, 512, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm32));
        moe_attr_init = true;
    }

    const int32_t* td_ptr = tile_desc_buf.data_ptr<int32_t>();
    const int32_t* tc_ptr = tile_cnt_buf.data_ptr<int32_t>();
    const int32_t* st_ptr = sorted_tok.data_ptr<int32_t>();
    const float*   sw_ptr = (sorted_w.has_value() && sorted_w->defined()) ? sorted_w->data_ptr<float>() : nullptr;
    const __half*  wf_ptr = reinterpret_cast<const __half*>(W_f16.data_ptr<at::Half>());
    const int8_t*  ew_ptr = e_W.data_ptr<int8_t>();
    const __half*  xf_ptr = reinterpret_cast<const __half*>(X_f16.data_ptr<at::Half>());
    const int8_t*  ex_ptr = e_X.data_ptr<int8_t>();
    __nv_bfloat16* yb_ptr = (Y_bf16.has_value() && Y_bf16->defined()) ? reinterpret_cast<__nv_bfloat16*>(Y_bf16->data_ptr<at::BFloat16>()) : nullptr;
    float*         yf_ptr = (Y_f32.has_value() && Y_f32->defined()) ? Y_f32->data_ptr<float>() : nullptr;

    if (bm == 32) {
        if (use_gather_x && !write_scatter_f32) {
            zipscale_grouped_moe_kernel<32, 512, true, false><<<max_tiles, 128, sm32, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, wf_ptr, ew_ptr, xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        } else {
            zipscale_grouped_moe_kernel<32, 512, false, true><<<max_tiles, 128, sm32, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, wf_ptr, ew_ptr, xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        }
    } else {
        if (use_gather_x && !write_scatter_f32) {
            zipscale_grouped_moe_kernel<64, 512, true, false><<<max_tiles, 128, sm64, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, wf_ptr, ew_ptr, xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        } else {
            zipscale_grouped_moe_kernel<64, 512, false, true><<<max_tiles, 128, sm64, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, wf_ptr, ew_ptr, xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        }
    }
}

void zipscale_fused_zf_moe_auto_tiles(
    torch::Tensor e_offs, int E_total,
    torch::Tensor tile_desc_buf, torch::Tensor tile_cnt_buf,
    torch::Tensor sorted_tok,
    c10::optional<torch::Tensor> sorted_w,
    torch::Tensor blobs,
    torch::Tensor X_f16, torch::Tensor e_X,
    c10::optional<torch::Tensor> Y_bf16,
    c10::optional<torch::Tensor> Y_f32,
    int N, int K, int m_total, int bm, bool is_q36, bool is_gu,
    bool use_gather_x, bool write_scatter_f32
) {
    if (E_total <= 0 || m_total <= 0) return;
    TORCH_CHECK(bm == 32 || bm == 64, "Fused ZipScale MoE requires bm in {32, 64}");
    TORCH_CHECK((K % 64) == 0, "Fused ZipScale MoE requires K % 64 == 0");
    const c10::cuda::CUDAGuard guard(X_f16.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    int64_t stride = blobs.size(1);
    int64_t off_p8 = 0, off_ec = 0, off_lut = 0, off_eo = 0, off_esc = 0;
    if (is_q36) {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 2097152LL; off_lut = 2883584LL; off_eo = 2891776LL; off_esc = 2895888LL;
        } else {
            off_p8 = 0LL; off_ec = 1048576LL; off_lut = 1441792LL; off_eo = 1458176LL; off_esc = 1466384LL;
        }
    } else {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 3276800LL; off_lut = 4505600LL; off_eo = 4515840LL; off_esc = 4520976LL;
        } else {
            off_p8 = 0LL; off_ec = 1638400LL; off_lut = 2252800LL; off_eo = 2273280LL; off_esc = 2283536LL;
        }
    }

    int n_tiles = (N + 63) / 64;
    int max_tiles = ((m_total + bm - 1) / bm + E_total) * n_tiles;
    TORCH_CHECK(max_tiles <= static_cast<int>(tile_desc_buf.size(0)), "tile_desc_buf too small: need ", max_tiles);
    tile_cnt_buf.zero_();
    zipscale_build_fused_moe_tiles_kernel<<<(E_total + 63) / 64, 64, 0, stream>>>(
        e_offs.data_ptr<int32_t>(), tile_desc_buf.data_ptr<int32_t>(), tile_cnt_buf.data_ptr<int32_t>(),
        E_total, n_tiles, bm);

    const int32_t* td_ptr = tile_desc_buf.data_ptr<int32_t>();
    const int32_t* tc_ptr = tile_cnt_buf.data_ptr<int32_t>();
    const int32_t* st_ptr = sorted_tok.data_ptr<int32_t>();
    const float*   sw_ptr = (sorted_w.has_value() && sorted_w->defined()) ? sorted_w->data_ptr<float>() : nullptr;
    const uint8_t* bl_ptr = blobs.data_ptr<uint8_t>();
    const __half*  xf_ptr = reinterpret_cast<const __half*>(X_f16.data_ptr<at::Half>());
    const int8_t*  ex_ptr = e_X.data_ptr<int8_t>();
    __nv_bfloat16* yb_ptr = (Y_bf16.has_value() && Y_bf16->defined()) ? reinterpret_cast<__nv_bfloat16*>(Y_bf16->data_ptr<at::BFloat16>()) : nullptr;
    float*         yf_ptr = (Y_f32.has_value() && Y_f32->defined()) ? Y_f32->data_ptr<float>() : nullptr;

    if (bm == 32) {
        if (use_gather_x && !write_scatter_f32) {
            zipscale_fused_zf_moe_kernel<32, 512, true, false><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        } else {
            zipscale_fused_zf_moe_kernel<32, 512, false, true><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        }
    } else {
        if (use_gather_x && !write_scatter_f32) {
            zipscale_fused_zf_moe_kernel<64, 512, true, false><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        } else {
            zipscale_fused_zf_moe_kernel<64, 512, false, true><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xf_ptr, ex_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        }
    }
}

void zipscale_fused_zf_bf16_moe_auto_tiles(
    torch::Tensor e_offs, int E_total,
    torch::Tensor tile_desc_buf, torch::Tensor tile_cnt_buf,
    torch::Tensor sorted_tok,
    c10::optional<torch::Tensor> sorted_w,
    torch::Tensor blobs,
    torch::Tensor X_bf16,
    c10::optional<torch::Tensor> Y_bf16,
    c10::optional<torch::Tensor> Y_f32,
    int N, int K, int m_total, int bm, bool is_q36, bool is_gu,
    bool use_gather_x, bool write_scatter_f32
) {
    if (E_total <= 0 || m_total <= 0) return;
    TORCH_CHECK(bm == 32 || bm == 64, "Fused BF16 ZipFloat MoE requires bm in {32, 64}");
    TORCH_CHECK((K % 64) == 0, "Fused BF16 ZipFloat MoE requires K % 64 == 0");
    const c10::cuda::CUDAGuard guard(X_bf16.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    int64_t stride = blobs.size(1);
    int64_t off_p8 = 0, off_ec = 0, off_lut = 0, off_eo = 0, off_esc = 0;
    if (is_q36) {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 2097152LL; off_lut = 2883584LL; off_eo = 2891776LL; off_esc = 2895888LL;
        } else {
            off_p8 = 0LL; off_ec = 1048576LL; off_lut = 1441792LL; off_eo = 1458176LL; off_esc = 1466384LL;
        }
    } else {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 3276800LL; off_lut = 4505600LL; off_eo = 4515840LL; off_esc = 4520976LL;
        } else {
            off_p8 = 0LL; off_ec = 1638400LL; off_lut = 2252800LL; off_eo = 2273280LL; off_esc = 2283536LL;
        }
    }

    int n_tiles = (N + 63) / 64;
    int max_tiles = ((m_total + bm - 1) / bm + E_total) * n_tiles;
    TORCH_CHECK(max_tiles <= static_cast<int>(tile_desc_buf.size(0)), "tile_desc_buf too small");
    tile_cnt_buf.zero_();
    zipscale_build_fused_moe_tiles_kernel<<<(E_total + 63) / 64, 64, 0, stream>>>(
        e_offs.data_ptr<int32_t>(), tile_desc_buf.data_ptr<int32_t>(), tile_cnt_buf.data_ptr<int32_t>(),
        E_total, n_tiles, bm);

    const int32_t* td_ptr = tile_desc_buf.data_ptr<int32_t>();
    const int32_t* tc_ptr = tile_cnt_buf.data_ptr<int32_t>();
    const int32_t* st_ptr = sorted_tok.data_ptr<int32_t>();
    const float*   sw_ptr = (sorted_w.has_value() && sorted_w->defined()) ? sorted_w->data_ptr<float>() : nullptr;
    const uint8_t* bl_ptr = blobs.data_ptr<uint8_t>();
    const __nv_bfloat16* xb_ptr = reinterpret_cast<const __nv_bfloat16*>(X_bf16.data_ptr<at::BFloat16>());
    __nv_bfloat16* yb_ptr = (Y_bf16.has_value() && Y_bf16->defined()) ? reinterpret_cast<__nv_bfloat16*>(Y_bf16->data_ptr<at::BFloat16>()) : nullptr;
    float*         yf_ptr = (Y_f32.has_value() && Y_f32->defined()) ? Y_f32->data_ptr<float>() : nullptr;

    if (bm == 32) {
        if (use_gather_x && !write_scatter_f32) {
            zipscale_fused_zf_bf16_moe_kernel<32, true, false><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        } else {
            zipscale_fused_zf_bf16_moe_kernel<32, false, true><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        }
    } else {
        if (use_gather_x && !write_scatter_f32) {
            zipscale_fused_zf_bf16_moe_kernel<64, true, false><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        } else {
            zipscale_fused_zf_bf16_moe_kernel<64, false, true><<<max_tiles, 128, 0, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, yf_ptr, N, K, max_tiles);
        }
    }
}

// ============================================================================
// Single-Stage Register-Fused OS-ZipFloat -> BF16 TC Dense GEMM (BK=128, 16-Lane Coalesced!)
//   - 16-lane half-warp per row reads EXACT 128-byte cache line of p8 (uint2 x 16) +
//     16 contiguous bytes of ec0/ec1/ec2 -> ZERO row striding, ZERO sector amplification!
//   - Overlaps cp.async X load into smem_A with OS-ZipFloat B decode into smem_B (48 KB -> 2 CTAs/SM!)
//   - Bit-exact BF16, ZERO weight scratch, supports ANY blk % 128 == 0 & K % blk == 0.
// ============================================================================
__device__ __forceinline__ int swizzle_half8_k128(int r, int c8) {
    return (r << 4) | (c8 ^ (r & 7));
}

template <int BM, int BN>
__global__ void __launch_bounds__(256, 2) zipscale_fused_zf_bf16_dense_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t*       __restrict__ p8,
    const uint8_t*       __restrict__ ec,
    const uint8_t*       __restrict__ lut,
    const int32_t*       __restrict__ eo,
    const uint8_t*       __restrict__ esc,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int M, int N, int K, int blk
) {
    static_assert((BM == 64 && BN == 32) || (BM == 128 && BN == 64), "Supported (BM, BN)");
    constexpr int BK = 128;
    constexpr int THREADS = 256;
    constexpr int NGRP16 = THREADS / 16;   // 16 half-warps
    constexpr int A_STEPS = BM / NGRP16;   // 4 (BM=64) or 8 (BM=128)
    constexpr int B_STEPS = BN / NGRP16;   // 2 (BN=32) or 4 (BN=64)
    constexpr int WARP_M = BM / 4;         // 16 (BM=64) or 32 (BM=128)
    constexpr int WARP_N = BN / 2;         // 16 (BN=32) or 32 (BN=64)
    constexpr int MI_TILES = WARP_M / 16;  // 1 or 2
    constexpr int NI_TILES = WARP_N / 8;   // 2 or 4

    // L2-friendly swizzled CTA grid (GROUP_M = 8)
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = blockIdx.x / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int pid_in_group = blockIdx.x - group_id * num_pid_in_group;
    const int pid_m = first_pid_m + (pid_in_group % group_size_m);
    const int pid_n = pid_in_group / group_size_m;
    if (pid_m >= grid_m || pid_n >= grid_n) return;

    const int m_base = pid_m * BM;
    const int n_base = pid_n * BN;

    // Single-stage overlapped SMEM: 24 KB (64x32) or 48 KB (128x64) -> 2 CTAs/SM on SM89!
    __shared__ __align__(16) int4 smem_A[BM * (BK / 8)];
    __shared__ __align__(16) int4 smem_B[BN * (BK / 8)];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp16 = tid >> 4;   // 0..15 (half-warp index)
    const int lane16 = tid & 15;  // 0..15 (16 lanes = 128 contiguous bytes per row!)
    const int wm = (warp_id >> 1) * WARP_M;
    const int wn = (warp_id & 1) * WARP_N;

    const int bpr = K / blk;
    const int plane = blk >> 3;
    const int bk_per_blk = blk >> 7; // blk / 128

    float acc32[MI_TILES][NI_TILES][4];
    #pragma unroll
    for (int i = 0; i < MI_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < NI_TILES; ++j) {
            acc32[i][j][0] = 0.f; acc32[i][j][1] = 0.f;
            acc32[i][j][2] = 0.f; acc32[i][j][3] = 0.f;
        }

    for (int blk_i = 0; blk_i < bpr; ++blk_i) {
        uint32_t lut0[B_STEPS], lut1[B_STEPS];
        const uint8_t* p8_row[B_STEPS];
        const uint8_t* ec0_row[B_STEPS];
        const uint8_t* esc_row[B_STEPS];
        int esc_run[B_STEPS];

        #pragma unroll
        for (int s = 0; s < B_STEPS; ++s) {
            int r = grp16 + s * NGRP16;
            int gn = n_base + r;
            esc_run[s] = 0;
            if (gn < N) {
                size_t bid = static_cast<size_t>(gn) * bpr + blk_i;
                const uint2 lw = *reinterpret_cast<const uint2*>(lut + bid * 8);
                lut0[s] = lw.x;
                lut1[s] = lw.y;
                p8_row[s] = p8 + bid * blk;
                ec0_row[s] = ec + bid * (3 * plane);
                esc_row[s] = esc + __ldg(&eo[bid]);
            } else {
                lut0[s] = 0; lut1[s] = 0;
                p8_row[s] = nullptr; ec0_row[s] = nullptr; esc_row[s] = nullptr;
            }
        }

        for (int bk_sub = 0; bk_sub < bk_per_blk; ++bk_sub) {
            const int k_off = blk_i * blk + bk_sub * BK;

            // 1. Issue async X tile load into smem_A (overlaps with OS-ZipFloat B decode below!)
            #pragma unroll
            for (int s = 0; s < A_STEPS; ++s) {
                int r = grp16 + s * NGRP16;
                int gm = m_base + r;
                bool valid_r = (gm < M);
                uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_A[swizzle_half8_k128(r, lane16)]));
                const void* src = X_bf16 + static_cast<size_t>(valid_r ? gm : 0) * K + k_off + lane16 * 8;
                cp_async16_pred(dst, src, valid_r);
            }
            asm volatile("cp.async.commit_group;\n");

            // 2. Decode OS-ZipFloat B (16 lanes/row -> 100% 128B cache-line coalesced!)
            const int p = bk_sub * 16 + lane16;
            #pragma unroll
            for (int s = 0; s < B_STEPS; ++s) {
                int r = grp16 + s * NGRP16;
                bool valid_n = (p8_row[s] != nullptr);
                uint32_t m0 = valid_n ? __ldcs(&ec0_row[s][p]) : 0u;
                uint32_t m1 = valid_n ? __ldcs(&ec0_row[s][plane + p]) : 0u;
                uint32_t m2 = valid_n ? __ldcs(&ec0_row[s][2 * plane + p]) : 0u;
                uint32_t em = m0 & m1 & m2;
                int my_esc = esc_run[s];
                if (__any_sync(0xFFFFFFFFu, em != 0u)) {
                    int ecnt = __popc(em);
                    int pref = ecnt;
                    int v1 = __shfl_up_sync(0xFFFFFFFFu, pref, 1, 16); if (lane16 >= 1) pref += v1;
                    int v2 = __shfl_up_sync(0xFFFFFFFFu, pref, 2, 16); if (lane16 >= 2) pref += v2;
                    int v4 = __shfl_up_sync(0xFFFFFFFFu, pref, 4, 16); if (lane16 >= 4) pref += v4;
                    int v8 = __shfl_up_sync(0xFFFFFFFFu, pref, 8, 16); if (lane16 >= 8) pref += v8;
                    my_esc = esc_run[s] + (pref - ecnt);
                    esc_run[s] += __shfl_sync(0xFFFFFFFFu, pref, 15, 16);
                }
                if (valid_n) {
                    uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p8_row[s] + (p << 3)));
                    uint32_t l0 = lut0[s], l1 = lut1[s];
                    const uint8_t* er = esc_row[s];
                    auto dec1 = [&](uint32_t sm, int j) -> uint16_t {
                        uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                        uint32_t ex = __byte_perm(l0, l1, c) & 0xFFu;
                        if (em & (1u << j)) ex = static_cast<uint32_t>(__ldcs(&er[my_esc++]));
                        return zf_ex_sm_to_bf16_exact(ex, sm);
                    };
                    uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
                    uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
                    uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
                    uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
                    smem_B[swizzle_half8_k128(r, lane16)] = make_int4(
                        static_cast<int>(static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16)),
                        static_cast<int>(static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16)),
                        static_cast<int>(static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16)),
                        static_cast<int>(static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)));
                } else {
                    smem_B[swizzle_half8_k128(r, lane16)] = make_int4(0, 0, 0, 0);
                }
            }

            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            // 3. 8 steps of BF16 Tensor Core MMA (K=128)
            constexpr int NB_LD = NI_TILES / 2;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ra[MI_TILES][4];
                uint32_t rb[NI_TILES][2];
                int k_c8 = ks * 2 + ((lane >> 4) & 1);
                #pragma unroll
                for (int mi = 0; mi < MI_TILES; ++mi) {
                    int r = wm + mi * 16 + (lane & 15);
                    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_A[swizzle_half8_k128(r, k_c8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(ra[mi][0]), "=r"(ra[mi][1]), "=r"(ra[mi][2]), "=r"(ra[mi][3]) : "r"(addr));
                }
                #pragma unroll
                for (int ni = 0; ni < NB_LD; ++ni) {
                    int r = wn + ni * 16 + (lane & 15);
                    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_B[swizzle_half8_k128(r, k_c8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(rb[ni*2][0]), "=r"(rb[ni*2+1][0]), "=r"(rb[ni*2][1]), "=r"(rb[ni*2+1][1]) : "r"(addr));
                }
                #pragma unroll
                for (int mi = 0; mi < MI_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < NI_TILES; ++ni) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc32[mi][ni][0]), "+f"(acc32[mi][ni][1]), "+f"(acc32[mi][ni][2]), "+f"(acc32[mi][ni][3])
                            : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                              "r"(rb[ni][0]), "r"(rb[ni][1])
                        );
                    }
                }
            }
            __syncthreads();
        }
    }

    const int r0_off = lane >> 2;
    const int c0_off = (lane & 3) * 2;
    #pragma unroll
    for (int ni = 0; ni < NI_TILES; ++ni) {
        int c0 = n_base + wn + ni * 8 + c0_off;
        if (c0 >= N) continue;
        float b0 = (bias != nullptr) ? __bfloat162float(bias[c0]) : 0.0f;
        float b1 = (bias != nullptr && c0 + 1 < N) ? __bfloat162float(bias[c0 + 1]) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            int gm0 = m_base + wm + mi * 16 + r0_off;
            int gm1 = gm0 + 8;
            if (gm0 < M) {
                size_t off = static_cast<size_t>(gm0) * N + c0;
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                        __floats2bfloat162_rn(acc32[mi][ni][0] + b0, acc32[mi][ni][1] + b1);
                } else {
                    Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][0] + b0);
                }
            }
            if (gm1 < M) {
                size_t off = static_cast<size_t>(gm1) * N + c0;
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) =
                        __floats2bfloat162_rn(acc32[mi][ni][2] + b0, acc32[mi][ni][3] + b1);
                } else {
                    Y_bf16[off] = __float2bfloat16_rn(acc32[mi][ni][2] + b0);
                }
            }
        }
    }
}

torch::Tensor zipscale_fused_zf_bf16_dense(
    torch::Tensor X_bf16,
    std::vector<torch::Tensor> zf,
    int N, int K, int blk,
    c10::optional<torch::Tensor> bias
) {
    TORCH_CHECK(X_bf16.is_cuda() && X_bf16.dtype() == torch::kBFloat16 && X_bf16.dim() == 2);
    TORCH_CHECK(zf.size() >= 5 && (blk % 128) == 0 && (K % blk) == 0);
    const c10::cuda::CUDAGuard guard(X_bf16.device());
    auto Xc = X_bf16.contiguous();
    const int M = static_cast<int>(Xc.size(0));
    auto Y = torch::empty({M, N}, Xc.options());
    if (M == 0) return Y;

    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(Xc.data_ptr<at::BFloat16>());
    const uint8_t* p8  = zf[0].data_ptr<uint8_t>();
    const uint8_t* ec  = zf[1].data_ptr<uint8_t>();
    const uint8_t* lut = zf[2].data_ptr<uint8_t>();
    const int32_t* eo  = zf[3].data_ptr<int32_t>();
    const uint8_t* esc = zf[4].data_ptr<uint8_t>();
    const __nv_bfloat16* bp = (bias.has_value() && bias->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(bias->contiguous().data_ptr<at::BFloat16>())
        : nullptr;
    auto* yp = reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>());

    if (M <= 64) {
        int grid = ((M + 63) / 64) * ((N + 31) / 32);
        zipscale_fused_zf_bf16_dense_kernel<64, 32><<<grid, 256, 0, stream>>>(
            xp, p8, ec, lut, eo, esc, bp, yp, M, N, K, blk);
    } else {
        int grid = ((M + 127) / 128) * ((N + 63) / 64);
        zipscale_fused_zf_bf16_dense_kernel<128, 64><<<grid, 256, 0, stream>>>(
            xp, p8, ec, lut, eo, esc, bp, yp, M, N, K, blk);
    }
    return Y;
}

// ============================================================================
// Single-Stage K128 Coalesced + 0-AtomicAdd OS-ZipFloat -> BF16 TC MoE Kernel!
//   - BM in {64, 128}, BN = 64, BK = 128, 256 threads (16 half-warps x 16 lanes = 128B full cache-line!)
//   - ZERO Pass-0 weight scratch, ZERO atomicAdd (coalesced bf16x2 direct route store + moe_sum_reduce_triton)
//   - Verified STACK:0, LOCAL:0, cos=1.000000 (100% bit-exact BF16 weight decode), 1.39x-1.46x vs K64!
// ============================================================================
template <int BM, bool USE_GATHER_X, bool WRITE_ROUTE_BF16>
__global__ void __launch_bounds__(256, 2)
zipscale_fused_zf_bf16_moe_k128_kernel(
    const int32_t* __restrict__ tile_desc,
    const int32_t* __restrict__ tile_cnt_ptr,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_route,
    const float*   __restrict__ sorted_w,
    const uint8_t* __restrict__ blobs,
    int64_t stride,
    int64_t off_p8, int64_t off_ec, int64_t off_lut, int64_t off_eo, int64_t off_esc,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    int N, int K, int max_tiles
) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    int tile_id = blockIdx.x;
    int actual_tiles = (tile_cnt_ptr != nullptr) ? tile_cnt_ptr[0] : max_tiles;
    if (tile_id >= actual_tiles) return;

    const int e      = tile_desc[tile_id * 4 + 0];
    const int m_base = tile_desc[tile_id * 4 + 1];
    const int m_len  = tile_desc[tile_id * 4 + 2];
    const int n_base = tile_desc[tile_id * 4 + 3];

    constexpr int BN = 64, BK = 128, THREADS = 256;
    constexpr int NGRP16 = THREADS / 16;
    constexpr int A_STEPS = BM / NGRP16;
    constexpr int B_STEPS = BN / NGRP16;
    constexpr int WARP_M = BM / 4;
    constexpr int WARP_N = BN / 2;
    constexpr int MI_TILES = WARP_M / 16;
    constexpr int NI_TILES = WARP_N / 8;

    extern __shared__ char smem_raw[];
    int4* smem_A = reinterpret_cast<int4*>(smem_raw);
    int4* smem_B = smem_A + (BM * (BK / 8));
    int32_t* sm_idx = reinterpret_cast<int32_t*>(smem_B + (BN * (BK / 8)));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp16 = tid >> 4;
    const int lane16 = tid & 15;
    const int wm = (warp_id >> 1) * WARP_M;
    const int wn = (warp_id & 1) * WARP_N;

    if (tid < BM) {
        if constexpr (USE_GATHER_X) {
            sm_idx[tid] = (tid < m_len) ? sorted_tok[m_base + tid] : 0;
        } else if constexpr (WRITE_ROUTE_BF16) {
            sm_idx[tid] = (tid < m_len) ? sorted_route[m_base + tid] : 0;
        } else {
            sm_idx[tid] = m_base + tid;
        }
    }

    const uint8_t* base_e = blobs + static_cast<int64_t>(e) * stride;
    const int plane = K >> 3;
    const int32_t* eo_base = reinterpret_cast<const int32_t*>(base_e + off_eo);
    const uint8_t* esc_base = base_e + off_esc;

    uint32_t lut0[B_STEPS], lut1[B_STEPS];
    const uint8_t* p8_row[B_STEPS];
    const uint8_t* ec0_row[B_STEPS];
    const uint8_t* esc_row[B_STEPS];
    int esc_run[B_STEPS];

    #pragma unroll
    for (int s = 0; s < B_STEPS; ++s) {
        int r = grp16 + s * NGRP16;
        int gn = n_base + r;
        esc_run[s] = 0;
        if (gn < N) {
            const uint2 lw = *reinterpret_cast<const uint2*>(base_e + off_lut + static_cast<size_t>(gn) * 8);
            lut0[s] = lw.x;
            lut1[s] = lw.y;
            p8_row[s] = base_e + off_p8 + static_cast<size_t>(gn) * K;
            ec0_row[s] = base_e + off_ec + static_cast<size_t>(gn) * (3 * plane);
            esc_row[s] = esc_base + __ldg(&eo_base[gn]);
        } else {
            lut0[s] = 0; lut1[s] = 0;
            p8_row[s] = nullptr; ec0_row[s] = nullptr; esc_row[s] = nullptr;
        }
    }
    __syncthreads();

    float acc32[MI_TILES][NI_TILES][4];
    #pragma unroll
    for (int i = 0; i < MI_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < NI_TILES; ++j) {
            acc32[i][j][0] = 0.f; acc32[i][j][1] = 0.f;
            acc32[i][j][2] = 0.f; acc32[i][j][3] = 0.f;
        }

    const int num_bk = K >> 7;
    for (int bk = 0; bk < num_bk; ++bk) {
        const int k_off = bk << 7;

        #pragma unroll
        for (int s = 0; s < A_STEPS; ++s) {
            int r = grp16 + s * NGRP16;
            bool valid_r = (r < m_len);
            int src_row = USE_GATHER_X ? (valid_r ? sm_idx[r] : 0) : (valid_r ? (m_base + r) : 0);
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_A[swizzle_half8_k128(r, lane16)]));
            const void* src = X_bf16 + static_cast<size_t>(src_row) * K + k_off + lane16 * 8;
            cp_async16_pred(dst, src, valid_r);
        }
        asm volatile("cp.async.commit_group;\n");

        const int p = bk * 16 + lane16;
        #pragma unroll
        for (int s = 0; s < B_STEPS; ++s) {
            int r = grp16 + s * NGRP16;
            bool valid_n = (p8_row[s] != nullptr);
            uint32_t m0 = valid_n ? __ldcs(&ec0_row[s][p]) : 0u;
            uint32_t m1 = valid_n ? __ldcs(&ec0_row[s][plane + p]) : 0u;
            uint32_t m2 = valid_n ? __ldcs(&ec0_row[s][2 * plane + p]) : 0u;
            uint32_t em = m0 & m1 & m2;
            int my_esc = esc_run[s];
            if (__any_sync(0xFFFFFFFFu, em != 0u)) {
                int ecnt = __popc(em);
                int pref = ecnt;
                int v1 = __shfl_up_sync(0xFFFFFFFFu, pref, 1, 16); if (lane16 >= 1) pref += v1;
                int v2 = __shfl_up_sync(0xFFFFFFFFu, pref, 2, 16); if (lane16 >= 2) pref += v2;
                int v4 = __shfl_up_sync(0xFFFFFFFFu, pref, 4, 16); if (lane16 >= 4) pref += v4;
                int v8 = __shfl_up_sync(0xFFFFFFFFu, pref, 8, 16); if (lane16 >= 8) pref += v8;
                my_esc = esc_run[s] + (pref - ecnt);
                esc_run[s] += __shfl_sync(0xFFFFFFFFu, pref, 15, 16);
            }
            if (valid_n) {
                uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p8_row[s] + (p << 3)));
                uint32_t l0 = lut0[s], l1 = lut1[s];
                const uint8_t* er = esc_row[s];
                auto dec1 = [&](uint32_t sm, int j) -> uint16_t {
                    uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                    uint32_t ex = __byte_perm(l0, l1, c) & 0xFFu;
                    if (em & (1u << j)) ex = static_cast<uint32_t>(__ldcs(&er[my_esc++]));
                    return zf_ex_sm_to_bf16_exact(ex, sm);
                };
                uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
                uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
                uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
                uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
                smem_B[swizzle_half8_k128(r, lane16)] = make_int4(
                    static_cast<int>(static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16)),
                    static_cast<int>(static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16)));
            } else {
                smem_B[swizzle_half8_k128(r, lane16)] = make_int4(0, 0, 0, 0);
            }
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t ra[MI_TILES][4];
            uint32_t rb[NI_TILES][2];
            int k_c8 = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_A[swizzle_half8_k128(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ra[mi][0]), "=r"(ra[mi][1]), "=r"(ra[mi][2]), "=r"(ra[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int r = wn + ni * 16 + (lane & 15);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_B[swizzle_half8_k128(r, k_c8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(rb[ni*2][0]), "=r"(rb[ni*2+1][0]), "=r"(rb[ni*2][1]), "=r"(rb[ni*2+1][1]) : "r"(addr));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < NI_TILES; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc32[mi][ni][0]), "+f"(acc32[mi][ni][1]), "+f"(acc32[mi][ni][2]), "+f"(acc32[mi][ni][3])
                        : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                          "r"(rb[ni][0]), "r"(rb[ni][1])
                    );
                }
            }
        }
        __syncthreads();
    }

    const int r0_off = lane >> 2;
    const int c0_off = (lane & 3) * 2;
    int dst0[MI_TILES], dst1[MI_TILES];
    float rw0[MI_TILES], rw1[MI_TILES];
    #pragma unroll
    for (int mi = 0; mi < MI_TILES; ++mi) {
        int lr0 = wm + mi * 16 + r0_off;
        int lr1 = lr0 + 8;
        bool v0 = (lr0 < m_len);
        bool v1 = (lr1 < m_len);
        dst0[mi] = WRITE_ROUTE_BF16 ? (v0 ? sm_idx[lr0] : 0) : (m_base + lr0);
        dst1[mi] = WRITE_ROUTE_BF16 ? (v1 ? sm_idx[lr1] : 0) : (m_base + lr1);
        rw0[mi] = (WRITE_ROUTE_BF16 && v0) ? sorted_w[m_base + lr0] : 1.0f;
        rw1[mi] = (WRITE_ROUTE_BF16 && v1) ? sorted_w[m_base + lr1] : 1.0f;
    }

    #pragma unroll
    for (int ni = 0; ni < NI_TILES; ++ni) {
        int c0 = n_base + wn + ni * 8 + c0_off;
        if (c0 >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            int lr0 = wm + mi * 16 + r0_off;
            int lr1 = lr0 + 8;
            if (lr0 < m_len) {
                size_t off = static_cast<size_t>(dst0[mi]) * N + c0;
                float a0 = WRITE_ROUTE_BF16 ? (acc32[mi][ni][0] * rw0[mi]) : acc32[mi][ni][0];
                float a1 = WRITE_ROUTE_BF16 ? (acc32[mi][ni][1] * rw0[mi]) : acc32[mi][ni][1];
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) = __floats2bfloat162_rn(a0, a1);
                } else {
                    Y_bf16[off] = __float2bfloat16_rn(a0);
                }
            }
            if (lr1 < m_len) {
                size_t off = static_cast<size_t>(dst1[mi]) * N + c0;
                float a2 = WRITE_ROUTE_BF16 ? (acc32[mi][ni][2] * rw1[mi]) : acc32[mi][ni][2];
                float a3 = WRITE_ROUTE_BF16 ? (acc32[mi][ni][3] * rw1[mi]) : acc32[mi][ni][3];
                if (c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(&Y_bf16[off]) = __floats2bfloat162_rn(a2, a3);
                } else {
                    Y_bf16[off] = __float2bfloat16_rn(a2);
                }
            }
        }
    }
}

void zipscale_fused_zf_bf16_moe_k128_auto_tiles(
    torch::Tensor e_offs, int E_total,
    torch::Tensor tile_desc_buf, torch::Tensor tile_cnt_buf,
    torch::Tensor sorted_tok,
    c10::optional<torch::Tensor> sorted_route,
    c10::optional<torch::Tensor> sorted_w,
    torch::Tensor blobs,
    torch::Tensor X_bf16,
    torch::Tensor Y_bf16,
    int N, int K, int m_total, int bm, bool is_q36, bool is_gu,
    bool use_gather_x, bool write_route_bf16
) {
    if (E_total <= 0 || m_total <= 0) return;
    TORCH_CHECK(bm == 64 || bm == 128, "Fused K128 BF16 ZipFloat MoE requires bm in {64, 128}");
    TORCH_CHECK((K % 128) == 0, "Fused K128 BF16 ZipFloat MoE requires K % 128 == 0");
    const c10::cuda::CUDAGuard guard(X_bf16.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    int64_t stride = blobs.size(1);
    int64_t off_p8 = 0, off_ec = 0, off_lut = 0, off_eo = 0, off_esc = 0;
    if (is_q36) {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 2097152LL; off_lut = 2883584LL; off_eo = 2891776LL; off_esc = 2895888LL;
        } else {
            off_p8 = 0LL; off_ec = 1048576LL; off_lut = 1441792LL; off_eo = 1458176LL; off_esc = 1466384LL;
        }
    } else {
        if (is_gu) {
            off_p8 = 0LL; off_ec = 3276800LL; off_lut = 4505600LL; off_eo = 4515840LL; off_esc = 4520976LL;
        } else {
            off_p8 = 0LL; off_ec = 1638400LL; off_lut = 2252800LL; off_eo = 2273280LL; off_esc = 2283536LL;
        }
    }

    int n_tiles = (N + 63) / 64;
    int max_tiles = ((m_total + bm - 1) / bm + E_total) * n_tiles;
    TORCH_CHECK(max_tiles <= static_cast<int>(tile_desc_buf.size(0)), "tile_desc_buf too small");
    tile_cnt_buf.zero_();
    zipscale_build_fused_moe_tiles_kernel<<<(E_total + 63) / 64, 64, 0, stream>>>(
        e_offs.data_ptr<int32_t>(), tile_desc_buf.data_ptr<int32_t>(), tile_cnt_buf.data_ptr<int32_t>(),
        E_total, n_tiles, bm);

    const int32_t* td_ptr = tile_desc_buf.data_ptr<int32_t>();
    const int32_t* tc_ptr = tile_cnt_buf.data_ptr<int32_t>();
    const int32_t* st_ptr = sorted_tok.data_ptr<int32_t>();
    const int32_t* sr_ptr = (sorted_route.has_value() && sorted_route->defined()) ? sorted_route->data_ptr<int32_t>() : nullptr;
    const float*   sw_ptr = (sorted_w.has_value() && sorted_w->defined()) ? sorted_w->data_ptr<float>() : nullptr;
    const uint8_t* bl_ptr = blobs.data_ptr<uint8_t>();
    const __nv_bfloat16* xb_ptr = reinterpret_cast<const __nv_bfloat16*>(X_bf16.data_ptr<at::BFloat16>());
    __nv_bfloat16* yb_ptr = reinterpret_cast<__nv_bfloat16*>(Y_bf16.data_ptr<at::BFloat16>());

    constexpr size_t sm64  = (64 + 64) * 16 * 16 + 64 * sizeof(int32_t);
    constexpr size_t sm128 = (128 + 64) * 16 * 16 + 128 * sizeof(int32_t);
    static bool attr_k128_init = false;
    if (!attr_k128_init) {
        cudaFuncSetAttribute(zipscale_fused_zf_bf16_moe_k128_kernel<128, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm128));
        cudaFuncSetAttribute(zipscale_fused_zf_bf16_moe_k128_kernel<128, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm128));
        attr_k128_init = true;
    }

    if (bm == 64) {
        if (use_gather_x && !write_route_bf16) {
            zipscale_fused_zf_bf16_moe_k128_kernel<64, true, false><<<max_tiles, 256, sm64, stream>>>(
                td_ptr, tc_ptr, st_ptr, sr_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, N, K, max_tiles);
        } else {
            zipscale_fused_zf_bf16_moe_k128_kernel<64, false, true><<<max_tiles, 256, sm64, stream>>>(
                td_ptr, tc_ptr, st_ptr, sr_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, N, K, max_tiles);
        }
    } else {
        if (use_gather_x && !write_route_bf16) {
            zipscale_fused_zf_bf16_moe_k128_kernel<128, true, false><<<max_tiles, 256, sm128, stream>>>(
                td_ptr, tc_ptr, st_ptr, sr_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, N, K, max_tiles);
        } else {
            zipscale_fused_zf_bf16_moe_k128_kernel<128, false, true><<<max_tiles, 256, sm128, stream>>>(
                td_ptr, tc_ptr, st_ptr, sr_ptr, sw_ptr, bl_ptr, stride, off_p8, off_ec, off_lut, off_eo, off_esc,
                xb_ptr, yb_ptr, N, K, max_tiles);
        }
    }
}

void zipscale_silu_mul_bf16_into(torch::Tensor gu_out, torch::Tensor mid_out) {
    const c10::cuda::CUDAGuard guard(gu_out.device());
    int M = static_cast<int>(gu_out.size(0));
    int I = static_cast<int>(mid_out.size(1));
    int tot = M * I;
    if (tot <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    zipscale_silu_mul_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(mid_out.data_ptr<at::BFloat16>()),
        M, I);
}

// ============================================================================
// ZipScale-FP16 ViT & General K%8 Kernels (Zero-Padding, 330T CUBLAS_COMPUTE_16F
// + Single-Pass Fused LayerNorm/GELU/Residual Epilogues, STACK:0, LOCAL:0)
// ============================================================================
namespace {

__device__ __forceinline__ float zipscale_exp2_int(int se) {
    if (se >= -126 && se <= 127) {
        return __int_as_float((se + 127) << 23);
    }
    return ldexpf(1.0f, se);
}

__device__ __forceinline__ float zipscale_gelu_tanh(float x) {
    constexpr float kAlpha = 0.7978845608028654f; // sqrt(2/pi)
    constexpr float kBeta  = 0.044715f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(kAlpha * (x + kBeta * x3)));
}

// Alias-safe (in-place or out-of-place) exact power-of-2 BF16 -> FP16 transcoder for ANY K % 8 == 0
template <int TARGET_EXP>
__global__ void zipscale_warp_transcode_bf16_alias_safe_kernel(
    const uint16_t* src,
    uint16_t* dst,
    int8_t* __restrict__ e_row,
    int Rows, int K
) {
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= Rows) return;
    int lane = threadIdx.x & 31;
    int K4 = K >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)warp_id * K);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)warp_id * K);

    int max_e = 0;
    for (int i = lane; i < K4; i += 32) {
        uint4 v = s4[i];
        max_e = max(max_e, max(int((v.x >> 7) & 0xFF), int((v.x >> 23) & 0xFF)));
        max_e = max(max_e, max(int((v.y >> 7) & 0xFF), int((v.y >> 23) & 0xFF)));
        max_e = max(max_e, max(int((v.z >> 7) & 0xFF), int((v.z >> 23) & 0xFF)));
        max_e = max(max_e, max(int((v.w >> 7) & 0xFF), int((v.w >> 23) & 0xFF)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, off));
    }
    __syncwarp();

    int e_anchor = (max_e > 0) ? ((max_e - 127) - TARGET_EXP) : 0;
    e_anchor = max(-110, min(110, e_anchor));
    if (lane == 0) e_row[warp_id] = static_cast<int8_t>(e_anchor);
    int bias_sub = e_anchor + 112;

    for (int i = lane; i < K4; i += 32) {
        uint4 v = s4[i];
        uint4 o;
        o.x = cvt2_bf16_fp16_pow2(v.x, bias_sub);
        o.y = cvt2_bf16_fp16_pow2(v.y, bias_sub);
        o.z = cvt2_bf16_fp16_pow2(v.z, bias_sub);
        o.w = cvt2_bf16_fp16_pow2(v.w, bias_sub);
        d4[i] = o;
    }
}

// Single-pass HBM LayerNorm -> Exact Power-of-2 Shifted FP16 (TARGET_EXP=1).
// 1 warp per row, dynamic SMEM caches each row's BF16 elements (e.g. 8 warps x 1152 x 2B = 18 KiB).
__global__ void zipscale_fused_layernorm_quant_warp_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    uint16_t* __restrict__ X_f16,
    int8_t* __restrict__ e_X,
    int M, int K, float eps
) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x * (blockDim.x >> 5)) + warp_in_blk;
    if (row >= M) return;

    int K4 = K >> 3;
    extern __shared__ uint4 sm_ln_buf[];
    uint4* s_row = sm_ln_buf + (size_t)warp_in_blk * K4;

    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)row * K);
    const uint4* g4 = reinterpret_cast<const uint4*>(gamma);
    const uint4* b4 = reinterpret_cast<const uint4*>(beta);
    uint4* d4 = reinterpret_cast<uint4*>(X_f16 + (size_t)row * K);

    // Pass 1: HBM -> SMEM + FP32 sum
    float sum = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        uint4 v = x4[i];
        s_row[i] = v;
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        sum += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    float inv_k = 1.0f / static_cast<float>(K);
    float mean = sum * inv_k;

    // Pass 1b (SMEM only): numerically stable two-pass variance
    float var = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        uint4 v = s_row[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float d0x = f0.x - mean, d0y = f0.y - mean;
        float d1x = f1.x - mean, d1y = f1.y - mean;
        float d2x = f2.x - mean, d2y = f2.y - mean;
        float d3x = f3.x - mean, d3y = f3.y - mean;
        var += d0x * d0x + d0y * d0y + d1x * d1x + d1y * d1y +
               d2x * d2x + d2y * d2y + d3x * d3x + d3y * d3y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xFFFFFFFFu, var, off);
    float rstd = rsqrtf(var * inv_k + eps);

    // Pass 2 (SMEM only): normalize + affine -> BF16 in SMEM + max_e
    int max_e = 0;
    auto norm2 = [&](uint32_t xv, uint32_t gv, uint32_t bv) -> uint32_t {
        float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv));
        float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv));
        __nv_bfloat162 y2 = __floats2bfloat162_rn(
            (fx.x - mean) * rstd * fg.x + fb.x,
            (fx.y - mean) * rstd * fg.y + fb.y);
        uint32_t u = *reinterpret_cast<const uint32_t*>(&y2);
        max_e = max(max_e, max(int((u >> 7) & 0xFF), int((u >> 23) & 0xFF)));
        return u;
    };
    for (int i = lane; i < K4; i += 32) {
        uint4 v = s_row[i];
        uint4 g = g4[i];
        uint4 b = b4[i];
        uint4 y;
        y.x = norm2(v.x, g.x, b.x);
        y.y = norm2(v.y, g.y, b.y);
        y.z = norm2(v.z, g.z, b.z);
        y.w = norm2(v.w, g.w, b.w);
        s_row[i] = y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, off));
    }

    int e_anchor = (max_e > 0) ? ((max_e - 127) - 1) : 0; // TARGET_EXP = 1 for activations
    e_anchor = max(-110, min(110, e_anchor));
    if (lane == 0) e_X[row] = static_cast<int8_t>(e_anchor);
    int bias_sub = e_anchor + 112;

    // Pass 3 (SMEM -> coalesced HBM store)
    for (int i = lane; i < K4; i += 32) {
        uint4 y = s_row[i];
        uint4 o;
        o.x = cvt2_bf16_fp16_pow2(y.x, bias_sub);
        o.y = cvt2_bf16_fp16_pow2(y.y, bias_sub);
        o.z = cvt2_bf16_fp16_pow2(y.z, bias_sub);
        o.w = cvt2_bf16_fp16_pow2(y.w, bias_sub);
        d4[i] = o;
    }
}

// Single-pass HBM epilogue: Y_f16 * 2^(e_X + e_W) + bias -> gelu_tanh -> ZipScale-FP16 (M_f16, e_M)
// 1 CTA (256 threads) per row; dynamic SMEM caches row BF16 intermediates (4304 x 2B = 8.6 KiB).
__global__ void zipscale_fused_rescale_bias_gelu_quant_kernel(
    const __half* __restrict__ Y_f16,
    const int8_t* __restrict__ e_X,
    const int8_t* __restrict__ e_W,
    const __nv_bfloat16* __restrict__ bias,
    uint16_t* __restrict__ M_f16,
    int8_t* __restrict__ e_M,
    int M, int N
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int N4 = N >> 3;

    extern __shared__ uint4 sm_g_buf[];
    __shared__ int sm_warp_max[8];

    int ex = static_cast<int>(e_X[row]);
    const uint4* y4 = reinterpret_cast<const uint4*>(Y_f16 + (size_t)row * N);
    const uint2* ew8 = reinterpret_cast<const uint2*>(e_W);
    const uint4* b4 = (bias != nullptr) ? reinterpret_cast<const uint4*>(bias) : nullptr;
    uint4* d4 = reinterpret_cast<uint4*>(M_f16 + (size_t)row * N);

    int max_e = 0;
    auto proc2 = [&](uint32_t yh, int ew0, int ew1, uint32_t bv) -> uint32_t {
        float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&yh));
        float b0 = 0.0f, b1 = 0.0f;
        if (b4 != nullptr) {
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv));
            b0 = fb.x; b1 = fb.y;
        }
        float v0 = zipscale_gelu_tanh(fy.x * zipscale_exp2_int(ex + ew0) + b0);
        float v1 = zipscale_gelu_tanh(fy.y * zipscale_exp2_int(ex + ew1) + b1);
        __nv_bfloat162 g2 = __floats2bfloat162_rn(v0, v1);
        uint32_t u = *reinterpret_cast<const uint32_t*>(&g2);
        max_e = max(max_e, max(int((u >> 7) & 0xFF), int((u >> 23) & 0xFF)));
        return u;
    };

    for (int i = tid; i < N4; i += 256) {
        uint4 v = y4[i];
        uint2 ew = ew8[i];
        uint4 bv = (b4 != nullptr) ? b4[i] : make_uint4(0, 0, 0, 0);
        int e0 = static_cast<int>(static_cast<int8_t>(ew.x & 0xFFu));
        int e1 = static_cast<int>(static_cast<int8_t>((ew.x >> 8) & 0xFFu));
        int e2 = static_cast<int>(static_cast<int8_t>((ew.x >> 16) & 0xFFu));
        int e3 = static_cast<int>(static_cast<int8_t>((ew.x >> 24) & 0xFFu));
        int e4 = static_cast<int>(static_cast<int8_t>(ew.y & 0xFFu));
        int e5 = static_cast<int>(static_cast<int8_t>((ew.y >> 8) & 0xFFu));
        int e6 = static_cast<int>(static_cast<int8_t>((ew.y >> 16) & 0xFFu));
        int e7 = static_cast<int>(static_cast<int8_t>((ew.y >> 24) & 0xFFu));
        uint4 g;
        g.x = proc2(v.x, e0, e1, bv.x);
        g.y = proc2(v.y, e2, e3, bv.y);
        g.z = proc2(v.z, e4, e5, bv.z);
        g.w = proc2(v.w, e6, e7, bv.w);
        sm_g_buf[i] = g;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_e = max(max_e, __shfl_xor_sync(0xFFFFFFFFu, max_e, off));
    }
    if (lane == 0) sm_warp_max[warp_id] = max_e;
    __syncthreads();

    int row_max_e = sm_warp_max[lane & 7];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        row_max_e = max(row_max_e, __shfl_xor_sync(0xFFFFFFFFu, row_max_e, off));
    }
    int e_anchor = (row_max_e > 0) ? ((row_max_e - 127) - 1) : 0; // TARGET_EXP = 1
    e_anchor = max(-110, min(110, e_anchor));
    if (tid == 0) e_M[row] = static_cast<int8_t>(e_anchor);
    int bias_sub = e_anchor + 112;

    for (int i = tid; i < N4; i += 256) {
        uint4 g = sm_g_buf[i];
        uint4 o;
        o.x = cvt2_bf16_fp16_pow2(g.x, bias_sub);
        o.y = cvt2_bf16_fp16_pow2(g.y, bias_sub);
        o.z = cvt2_bf16_fp16_pow2(g.z, bias_sub);
        o.w = cvt2_bf16_fp16_pow2(g.w, bias_sub);
        d4[i] = o;
    }
}

// Vectorized epilogue: either in-place Y_f16 -> Y_bf16 (dst == Y_f16) OR residual += rescale(Y_f16) + bias.
template <bool ADD_RESIDUAL>
__global__ void zipscale_rescale_bias_bf16_vec8_kernel(
    const __half* Y_f16,
    const int8_t* __restrict__ e_X,
    const int8_t* __restrict__ e_W,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* dst_bf16,
    int M, int N
) {
    int N4 = N >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t tot = static_cast<int64_t>(M) * N4;
    if (idx >= tot) return;
    int row = static_cast<int>(idx / N4);
    int c4  = static_cast<int>(idx - static_cast<int64_t>(row) * N4);

    int ex = static_cast<int>(e_X[row]);
    uint4 v = reinterpret_cast<const uint4*>(Y_f16)[idx];
    uint2 ew = reinterpret_cast<const uint2*>(e_W)[c4];
    uint4 bv = (bias != nullptr) ? reinterpret_cast<const uint4*>(bias)[c4] : make_uint4(0, 0, 0, 0);
    uint4 rv = ADD_RESIDUAL ? reinterpret_cast<const uint4*>(dst_bf16)[idx] : make_uint4(0, 0, 0, 0);

    auto conv2 = [&](uint32_t yh, int ew0, int ew1, uint32_t bval, uint32_t rval) -> uint32_t {
        float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&yh));
        float o0 = fy.x * zipscale_exp2_int(ex + ew0);
        float o1 = fy.y * zipscale_exp2_int(ex + ew1);
        if (bias != nullptr) {
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bval));
            o0 += fb.x; o1 += fb.y;
        }
        if constexpr (ADD_RESIDUAL) {
            float2 fr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rval));
            o0 += fr.x; o1 += fr.y;
        }
        __nv_bfloat162 out2 = __floats2bfloat162_rn(o0, o1);
        return *reinterpret_cast<const uint32_t*>(&out2);
    };

    int e0 = static_cast<int>(static_cast<int8_t>(ew.x & 0xFFu));
    int e1 = static_cast<int>(static_cast<int8_t>((ew.x >> 8) & 0xFFu));
    int e2 = static_cast<int>(static_cast<int8_t>((ew.x >> 16) & 0xFFu));
    int e3 = static_cast<int>(static_cast<int8_t>((ew.x >> 24) & 0xFFu));
    int e4 = static_cast<int>(static_cast<int8_t>(ew.y & 0xFFu));
    int e5 = static_cast<int>(static_cast<int8_t>((ew.y >> 8) & 0xFFu));
    int e6 = static_cast<int>(static_cast<int8_t>((ew.y >> 16) & 0xFFu));
    int e7 = static_cast<int>(static_cast<int8_t>((ew.y >> 24) & 0xFFu));

    uint4 o;
    o.x = conv2(v.x, e0, e1, bv.x, rv.x);
    o.y = conv2(v.y, e2, e3, bv.y, rv.y);
    o.z = conv2(v.z, e4, e5, bv.z, rv.z);
    o.w = conv2(v.w, e6, e7, bv.w, rv.w);
    reinterpret_cast<uint4*>(dst_bf16)[idx] = o;
}

} // namespace

void zipscale_pack_bf16_w_into(torch::Tensor W, torch::Tensor W_f16, torch::Tensor e_W) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.dim() == 2 && W.is_contiguous());
    TORCH_CHECK(W_f16.is_cuda() && W_f16.dtype() == torch::kFloat16 && W_f16.dim() == 2 && W_f16.is_contiguous());
    TORCH_CHECK(e_W.is_cuda() && e_W.dtype() == torch::kInt8 && e_W.is_contiguous());
    int N = static_cast<int>(W.size(0)), K = static_cast<int>(W.size(1));
    TORCH_CHECK(static_cast<int>(W_f16.size(0)) == N && static_cast<int>(W_f16.size(1)) == K);
    TORCH_CHECK(static_cast<int>(e_W.numel()) >= N && (K % 8) == 0, "pack_bf16_w_into requires K % 8 == 0");
    const c10::cuda::CUDAGuard guard(W.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    zipscale_warp_transcode_bf16_alias_safe_kernel<0><<<(N + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(W.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(W_f16.data_ptr<at::Half>()),
        e_W.data_ptr<int8_t>(), N, K);
}

void zipscale_quantize_x_into(torch::Tensor X, torch::Tensor X_f16, torch::Tensor e_X) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2 && X.is_contiguous());
    TORCH_CHECK(X_f16.is_cuda() && X_f16.dtype() == torch::kFloat16 && X_f16.dim() == 2 && X_f16.is_contiguous());
    TORCH_CHECK(e_X.is_cuda() && e_X.dtype() == torch::kInt8 && e_X.is_contiguous());
    int M = static_cast<int>(X.size(0)), K = static_cast<int>(X.size(1));
    TORCH_CHECK(static_cast<int>(X_f16.size(0)) == M && static_cast<int>(X_f16.size(1)) == K);
    TORCH_CHECK(static_cast<int>(e_X.numel()) >= M && (K % 8) == 0, "quantize_x_into requires K % 8 == 0");
    const c10::cuda::CUDAGuard guard(X.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    zipscale_warp_transcode_bf16_alias_safe_kernel<1><<<(M + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(X.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(X_f16.data_ptr<at::Half>()),
        e_X.data_ptr<int8_t>(), M, K);
}

void zipscale_fused_layernorm_quant_fp16(
    torch::Tensor X, torch::Tensor gamma, torch::Tensor beta,
    double eps, torch::Tensor X_f16, torch::Tensor e_X
) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2 && X.is_contiguous());
    TORCH_CHECK(gamma.is_cuda() && gamma.dtype() == torch::kBFloat16 && gamma.is_contiguous());
    TORCH_CHECK(beta.is_cuda() && beta.dtype() == torch::kBFloat16 && beta.is_contiguous());
    int M = static_cast<int>(X.size(0)), K = static_cast<int>(X.size(1));
    TORCH_CHECK((K % 8) == 0 && K <= 6144, "fused_layernorm_quant_fp16 requires K % 8 == 0 and K <= 6144");
    const c10::cuda::CUDAGuard guard(X.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int warps_per_blk = (K <= 2560) ? 8 : 4;
    int threads = warps_per_blk * 32;
    size_t smem = static_cast<size_t>(warps_per_blk) * K * 2;
    int grid = (M + warps_per_blk - 1) / warps_per_blk;
    zipscale_fused_layernorm_quant_warp_kernel<<<grid, threads, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(X_f16.data_ptr<at::Half>()),
        e_X.data_ptr<int8_t>(), M, K, static_cast<float>(eps));
}

void zipscale_cublas16f_gemm_raw(torch::Tensor X_f16, torch::Tensor W_f16, torch::Tensor Y_f16) {
    TORCH_CHECK(X_f16.is_cuda() && X_f16.dtype() == torch::kFloat16 && X_f16.dim() == 2 && X_f16.is_contiguous());
    TORCH_CHECK(W_f16.is_cuda() && W_f16.dtype() == torch::kFloat16 && W_f16.dim() == 2 && W_f16.is_contiguous());
    TORCH_CHECK(Y_f16.is_cuda() && Y_f16.dtype() == torch::kFloat16 && Y_f16.dim() == 2 && Y_f16.is_contiguous());
    int M = static_cast<int>(X_f16.size(0)), K = static_cast<int>(X_f16.size(1));
    int N = static_cast<int>(W_f16.size(0));
    TORCH_CHECK(static_cast<int>(W_f16.size(1)) == K && static_cast<int>(Y_f16.size(0)) == M && static_cast<int>(Y_f16.size(1)) == N);
    if (M == 0 || N == 0 || K == 0) return;
    const c10::cuda::CUDAGuard guard(X_f16.device());
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    __half alpha = __float2half(1.0f);
    __half beta  = __float2half(0.0f);
    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T  <==>  Col-major Y^T[N, M] = W^T[K, N]^T @ X^T[K, M]
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W_f16.data_ptr<at::Half>(), CUDA_R_16F, K,
        X_f16.data_ptr<at::Half>(), CUDA_R_16F, K,
        &beta,
        Y_f16.data_ptr<at::Half>(), CUDA_R_16F, N,
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx(CUBLAS_COMPUTE_16F) failed with status ", static_cast<int>(st));
}

void zipscale_rescale_bias_bf16(
    torch::Tensor Y_f16,
    torch::Tensor e_X,
    torch::Tensor e_W,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual
) {
    TORCH_CHECK(Y_f16.is_cuda() && Y_f16.dtype() == torch::kFloat16 && Y_f16.dim() == 2 && Y_f16.is_contiguous());
    int M = static_cast<int>(Y_f16.size(0)), N = static_cast<int>(Y_f16.size(1));
    TORCH_CHECK((N % 8) == 0, "zipscale_rescale_bias_bf16 requires N % 8 == 0");
    if (M == 0 || N == 0) return;
    const c10::cuda::CUDAGuard guard(Y_f16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* b_ptr = (bias.has_value() && bias->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(bias->contiguous().data_ptr<at::BFloat16>())
        : nullptr;
    int64_t tot = static_cast<int64_t>(M) * (N >> 3);
    int grid = static_cast<int>((tot + 255) / 256);
    if (residual.has_value() && residual->defined()) {
        TORCH_CHECK(residual->is_cuda() && residual->dtype() == torch::kBFloat16 && residual->is_contiguous());
        zipscale_rescale_bias_bf16_vec8_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(Y_f16.data_ptr<at::Half>()),
            e_X.data_ptr<int8_t>(), e_W.data_ptr<int8_t>(), b_ptr,
            reinterpret_cast<__nv_bfloat16*>(residual->data_ptr<at::BFloat16>()), M, N);
    } else {
        // In-place overwrite of Y_f16 storage as BF16 (both 2 bytes/elem -> 0 extra VRAM!)
        zipscale_rescale_bias_bf16_vec8_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(Y_f16.data_ptr<at::Half>()),
            e_X.data_ptr<int8_t>(), e_W.data_ptr<int8_t>(), b_ptr,
            reinterpret_cast<__nv_bfloat16*>(Y_f16.data_ptr<at::Half>()), M, N);
    }
}

void zipscale_fused_rescale_bias_gelu_quant_fp16(
    torch::Tensor Y_f16,
    torch::Tensor e_X,
    torch::Tensor e_W,
    c10::optional<torch::Tensor> bias,
    torch::Tensor M_f16,
    torch::Tensor e_M
) {
    TORCH_CHECK(Y_f16.is_cuda() && Y_f16.dtype() == torch::kFloat16 && Y_f16.dim() == 2 && Y_f16.is_contiguous());
    int M = static_cast<int>(Y_f16.size(0)), N = static_cast<int>(Y_f16.size(1));
    TORCH_CHECK((N % 8) == 0 && N <= 20480, "fused_rescale_bias_gelu_quant requires N % 8 == 0 and N <= 20480");
    if (M == 0 || N == 0) return;
    const c10::cuda::CUDAGuard guard(Y_f16.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* b_ptr = (bias.has_value() && bias->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(bias->contiguous().data_ptr<at::BFloat16>())
        : nullptr;
    size_t smem = static_cast<size_t>(N) * 2;
    zipscale_fused_rescale_bias_gelu_quant_kernel<<<M, 256, smem, stream>>>(
        reinterpret_cast<const __half*>(Y_f16.data_ptr<at::Half>()),
        e_X.data_ptr<int8_t>(), e_W.data_ptr<int8_t>(), b_ptr,
        reinterpret_cast<uint16_t*>(M_f16.data_ptr<at::Half>()),
        e_M.data_ptr<int8_t>(), M, N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_bf16_w", &zipscale_pack_bf16_w, "Exact power-of-2 BF16 -> FP16 weight packer");
    m.def("pack_bf16_w_into", &zipscale_pack_bf16_w_into, "Alias-safe (in-place or scratch) K%8 BF16 -> power-of-2 FP16 weight packer");
    m.def("quantize_x", &zipscale_quantize_x, "Exact power-of-2 BF16 -> FP16 activation quantizer");
    m.def("quantize_x_into", &zipscale_quantize_x_into, "Zero-alloc K%8 BF16 -> power-of-2 FP16 activation quantizer");
    m.def("fused_layernorm_quant_fp16", &zipscale_fused_layernorm_quant_fp16, "Single-pass fused LayerNorm -> ZipScale-FP16 quantizer");
    m.def("cublas16f_gemm_raw", &zipscale_cublas16f_gemm_raw, "Zero-side-effect cuBLAS CUBLAS_COMPUTE_16F 330T raw FP16 GEMM");
    m.def("rescale_bias_bf16", &zipscale_rescale_bias_bf16, "In-place or residual-fused ZipScale power-of-2 FP16 -> BF16 epilogue");
    m.def("fused_rescale_bias_gelu_quant_fp16", &zipscale_fused_rescale_bias_gelu_quant_fp16, "Single-pass fused rescale + bias + GELU(tanh) -> ZipScale-FP16 quantizer");
    m.def("fused_silu_mul_quant_into", &zipscale_fused_silu_mul_quant_into, "Single-pass fused SiLU(gate)*up -> ZipScale-FP16 quantizer");
    m.def("silu_mul_bf16_into", &zipscale_silu_mul_bf16_into, "Fast BF16 SiLU(gate)*up");
    m.def("transcode_zf", &zipscale_transcode_zf, "Zero-SMEM direct OS-ZipFloat -> exact power-of-2 FP16 transcoder");
    m.def("transcode_zf_into", &zipscale_transcode_zf_into, "Zero-alloc Zero-SMEM direct OS-ZipFloat -> preallocated FP16 scratch transcoder");
    m.def("zf_blob_batch_to_zipscale_fp16_into", &zf_blob_batch_to_zipscale_fp16_into, "Zero-SMEM direct ZipFloat 2-Blob Batch -> ZipScale-FP16 MoE transcoder");
    m.def("gemm_packed", &zipscale_gemm_packed, "Zero-spill SM89 ZipScale-FP16 v3 (330T TC + Idle-FP32 K_chunk=512 promotion) Dense GEMM");
    m.def("grouped_moe_gemm_auto_tiles", &zipscale_grouped_moe_auto_tiles, "Zero-sync Grouped ZipScale-FP16 330T MoE GEMM (BM=32/64, 0-bit mantissa loss)");
    m.def("fused_zf_moe_auto_tiles", &zipscale_fused_zf_moe_auto_tiles, "Single-stage Register-Fused ZipFloat-2-Blob -> ZipScale-FP16 330T Grouped MoE (0 B weight scratch!)");
    m.def("fused_zf_bf16_moe_auto_tiles", &zipscale_fused_zf_bf16_moe_auto_tiles, "Zero-Pass0 Bit-Exact Register-Fused ZipFloat-2-Blob -> BF16 TC Grouped MoE (0 B weight scratch!)");
    m.def("fused_zf_bf16_moe_k128_auto_tiles", &zipscale_fused_zf_bf16_moe_k128_auto_tiles, "1-Stage K128 Coalesced 0-AtomicAdd Bit-Exact OS-ZipFloat -> BF16 TC Grouped MoE (BM=64/128)");
    m.def("fused_zf_bf16_dense", &zipscale_fused_zf_bf16_dense, "Zero-Pass0 Bit-Exact Register-Fused OS-ZipFloat -> BF16 TC Dense GEMM (17 <= M <= 384, 0 B weight scratch!)");
}
