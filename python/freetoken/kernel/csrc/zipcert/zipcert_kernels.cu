// ZipCert Production SM89 CUDA Kernels:
//   Single-Copy Progressive Mid-Tread Bit-Planes (q8 = 16 * hi + lo, hi in [-7,7], lo in [-8,7]):
//     - Plane 0 (W_p0): 4-bit MSB nibbles (offset +8 -> [1..15]), 0.5 B/elem
//     - Plane 1 (W_p1): 4-bit LSB nibbles (offset +8 -> [0..15]), 0.5 B/elem
//     - Shared block-128 scale S (bf16, 0.0156 B/elem) + exact L2 residual norms R_p0, R_p01 (fp32)
//     -> ZERO duplicate copies between P0, P01, and lossless P0+P1+P2!
//
// 1. ZipCert-LMHead (Batched B in {1, 4, 8, 16}, Zero-Sync Device-Driven Progressive P0 -> P1 -> BF16):
//    - lmhead_stage1_p0_batched:   128B-coalesced Plane-0 scan + exact Cauchy-Schwarz [L0, U0]
//    - lmhead_stage1_p01_batched:  128B-coalesced Single-Copy Plane-0+1 scan + exact [L01, U01]
//    - lmhead_compact_batched:     Warp-ballot compaction emitting flat (b, v) survivor pairs
//    - lmhead_progressive_p1_pairs: Zero-sync device-driven P1-ONLY refinement on P0 survivors!
//    - lmhead_verify_bf16_pairs:   Zero-sync device-driven exact BF16 verification on final survivors!
//
// 2. ZipCert-Attn (D in {128, 256}, GQA-Fused Stage 1 + GPU Compaction + Multi-CTA Split-S FlashDecoding):
//    - attn_stage1_gqa_p0:         Reads K_p0 ONCE per GQA group, outputs [H_q, S] exact bounds
//    - attn_stage1_gqa_p01:        Reads single-copy (K_p0, K_p1) ONCE per GQA group, 16x tighter bounds
//    - attn_compact_survivors:     Warp-ballot per-head compaction into surv_ids[H_q, S] + surv_cnt[H_q]
//    - attn_stage2_splitS_dense:   Full 128-SM Multi-CTA Split-S Dense BF16 FlashDecoding baseline
//    - attn_stage2_splitS_sparse:  Full 128-SM Multi-CTA Split-S Sparse BF16 FlashDecoding over surv_ids (0-sync!)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

#define CHECK_CUDA(x) TORCH_CHECK((x) == cudaSuccess, "CUDA error: ", cudaGetErrorString(x))

// ============================================================================
// PART 1: ZipCert-LMHead (Batched B_TILE in {1, 4, 8, 16}, Single-Copy P0 / P01 / Progressive P0->P1->BF16)
// ============================================================================

template <int B_TILE>
__global__ void __launch_bounds__(256, 2) zipcert_lmhead_stage1_p0_batched_kernel(
    const uint8_t* __restrict__ W_p0,      // [V, K/2] uint8
    const __nv_bfloat16* __restrict__ S,   // [V, K/128] bf16 (scale for q8; P0 scale is 16*S)
    const float* __restrict__ R_p0,        // [V] fp32 exact ||w - w^(P0)||_2
    const float* __restrict__ X,           // [B, K] fp32
    const float* __restrict__ X_norm,      // [B] fp32
    float* __restrict__ s_hat,             // [B, V] fp32
    float* __restrict__ lower_out,         // [B, V] fp32
    float* __restrict__ upper_out,         // [B, V] fp32
    int B, int V, int K
) {
    __shared__ float sm_X[B_TILE][256];

    int tid = threadIdx.x;
    int warp_in_cta = tid >> 5;
    int lane = tid & 31;
    int v = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    bool valid_v = (v < V);

    int num_blocks = K >> 7; // K / 128
    const uint8_t* w_row = valid_v ? (W_p0 + (size_t)v * (K >> 1)) : W_p0;
    const __nv_bfloat16* s_row = valid_v ? (S + (size_t)v * num_blocks) : S;

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    int half_id = lane >> 4;   // 0 or 1
    int half_lane = lane & 15; // 0..15 -> 8 weights (4 bytes) per lane!
    int pair_blocks = num_blocks >> 1;
    int total_f4 = B_TILE * 64; // B_TILE * 256 floats / 4

    for (int bp = 0; bp < pair_blocks; ++bp) {
        // Cooperatively stage X[0..B-1, bp*256 .. bp*256+255] into fast on-chip SMEM!
        int k_tile_base = bp * 256;
        for (int idx = tid; idx < total_f4; idx += 256) {
            int bi = idx >> 6;        // 0..B_TILE-1
            int f4_off = idx & 63;    // 0..63 -> float offset f4_off*4
            float4 val = (bi < B) ? *reinterpret_cast<const float4*>(X + (size_t)bi * K + k_tile_base + f4_off * 4)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&sm_X[bi][f4_off * 4]) = val;
        }
        __syncthreads();

        if (valid_v) {
            int b_idx = (bp << 1) + half_id;
            float scale = 16.0f * __bfloat162float(s_row[b_idx]);
            uint32_t packed4 = *reinterpret_cast<const uint32_t*>(w_row + (size_t)bp * 128 + lane * 4);

            uint8_t c0 = packed4 & 0xFFu;
            uint8_t c1 = (packed4 >> 8) & 0xFFu;
            uint8_t c2 = (packed4 >> 16) & 0xFFu;
            uint8_t c3 = (packed4 >> 24) & 0xFFu;

            float w0 = (float)((int)(c0 & 0xFu) - 8) * scale;
            float w1 = (float)((int)(c0 >> 4) - 8) * scale;
            float w2 = (float)((int)(c1 & 0xFu) - 8) * scale;
            float w3 = (float)((int)(c1 >> 4) - 8) * scale;
            float w4 = (float)((int)(c2 & 0xFu) - 8) * scale;
            float w5 = (float)((int)(c2 >> 4) - 8) * scale;
            float w6 = (float)((int)(c3 & 0xFu) - 8) * scale;
            float w7 = (float)((int)(c3 >> 4) - 8) * scale;

            int sm_off = half_id * 128 + half_lane * 8;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                float4 xa = *reinterpret_cast<const float4*>(&sm_X[bi][sm_off]);
                float4 xb = *reinterpret_cast<const float4*>(&sm_X[bi][sm_off + 4]);
                acc[bi] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w
                         + w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
            }
        }
        __syncthreads();
    }

    if ((num_blocks & 1) && valid_v) {
        int b_idx = num_blocks - 1;
        float scale = 16.0f * __bfloat162float(s_row[b_idx]);
        uint16_t packed2 = *reinterpret_cast<const uint16_t*>(w_row + (size_t)b_idx * 64 + lane * 2);
        uint8_t c0 = packed2 & 0xFFu;
        uint8_t c1 = packed2 >> 8;
        float w0 = (float)((int)(c0 & 0xFu) - 8) * scale;
        float w1 = (float)((int)(c0 >> 4) - 8) * scale;
        float w2 = (float)((int)(c1 & 0xFu) - 8) * scale;
        float w3 = (float)((int)(c1 >> 4) - 8) * scale;
        int k_off = b_idx * 128 + lane * 4;
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi < B) {
                float4 xa = *reinterpret_cast<const float4*>(X + (size_t)bi * K + k_off);
                acc[bi] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w;
            }
        }
    }

    if (!valid_v) return;
    float r_v = R_p0[v];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < B) {
            float val = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, off);
            }
            if (lane == 0) {
                float delta = X_norm[bi] * r_v * 1.0001f + 1e-5f;
                size_t out_i = (size_t)bi * V + v;
                s_hat[out_i] = val;
                lower_out[out_i] = val - delta;
                upper_out[out_i] = val + delta;
            }
        }
    }
}

// Single-Copy Plane 0 + Plane 1 (8-bit, q8 = 16 * hi + lo) Batched Scan with SMEM X Staging!
template <int B_TILE>
__global__ void __launch_bounds__(256, 2) zipcert_lmhead_stage1_p01_batched_kernel(
    const uint8_t* __restrict__ W_p0,      // [V, K/2] uint8
    const uint8_t* __restrict__ W_p1,      // [V, K/2] uint8
    const __nv_bfloat16* __restrict__ S,   // [V, K/128] bf16
    const float* __restrict__ R_p01,       // [V] fp32 exact ||w - w^(P01)||_2
    const float* __restrict__ X,           // [B, K] fp32
    const float* __restrict__ X_norm,      // [B] fp32
    float* __restrict__ s_hat,             // [B, V] fp32
    float* __restrict__ lower_out,         // [B, V] fp32
    float* __restrict__ upper_out,         // [B, V] fp32
    int B, int V, int K
) {
    __shared__ float sm_X[B_TILE][256];

    int tid = threadIdx.x;
    int warp_in_cta = tid >> 5;
    int lane = tid & 31;
    int v = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    bool valid_v = (v < V);

    int num_blocks = K >> 7;
    const uint8_t* w0_row = valid_v ? (W_p0 + (size_t)v * (K >> 1)) : W_p0;
    const uint8_t* w1_row = valid_v ? (W_p1 + (size_t)v * (K >> 1)) : W_p1;
    const __nv_bfloat16* s_row = valid_v ? (S + (size_t)v * num_blocks) : S;

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    int half_id = lane >> 4;
    int half_lane = lane & 15;
    int pair_blocks = num_blocks >> 1;
    int total_f4 = B_TILE * 64;

    for (int bp = 0; bp < pair_blocks; ++bp) {
        int k_tile_base = bp * 256;
        for (int idx = tid; idx < total_f4; idx += 256) {
            int bi = idx >> 6;
            int f4_off = idx & 63;
            float4 val = (bi < B) ? *reinterpret_cast<const float4*>(X + (size_t)bi * K + k_tile_base + f4_off * 4)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&sm_X[bi][f4_off * 4]) = val;
        }
        __syncthreads();

        if (valid_v) {
            int b_idx = (bp << 1) + half_id;
            float scale = __bfloat162float(s_row[b_idx]);
            size_t off_b = (size_t)bp * 128 + lane * 4;
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(w0_row + off_b);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(w1_row + off_b);

            float w[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t a = (p0 >> (j * 8)) & 0xFFu;
                uint8_t b = (p1 >> (j * 8)) & 0xFFu;
                int q_lo = (((int)(a & 0xFu) - 8) << 4) + ((int)(b & 0xFu) - 8);
                int q_hi = (((int)(a >> 4) - 8) << 4) + ((int)(b >> 4) - 8);
                w[2 * j]     = (float)q_lo * scale;
                w[2 * j + 1] = (float)q_hi * scale;
            }

            int sm_off = half_id * 128 + half_lane * 8;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                float4 xa = *reinterpret_cast<const float4*>(&sm_X[bi][sm_off]);
                float4 xb = *reinterpret_cast<const float4*>(&sm_X[bi][sm_off + 4]);
                acc[bi] += w[0] * xa.x + w[1] * xa.y + w[2] * xa.z + w[3] * xa.w
                         + w[4] * xb.x + w[5] * xb.y + w[6] * xb.z + w[7] * xb.w;
            }
        }
        __syncthreads();
    }

    if ((num_blocks & 1) && valid_v) {
        int b_idx = num_blocks - 1;
        float scale = __bfloat162float(s_row[b_idx]);
        size_t off_b = (size_t)b_idx * 64 + lane * 2;
        uint16_t p0 = *reinterpret_cast<const uint16_t*>(w0_row + off_b);
        uint16_t p1 = *reinterpret_cast<const uint16_t*>(w1_row + off_b);
        float w[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint8_t a = (p0 >> (j * 8)) & 0xFFu;
            uint8_t b = (p1 >> (j * 8)) & 0xFFu;
            w[2 * j]     = (float)((((int)(a & 0xFu) - 8) << 4) + ((int)(b & 0xFu) - 8)) * scale;
            w[2 * j + 1] = (float)((((int)(a >> 4) - 8) << 4) + ((int)(b >> 4) - 8)) * scale;
        }
        int k_off = b_idx * 128 + lane * 4;
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi < B) {
                float4 xa = *reinterpret_cast<const float4*>(X + (size_t)bi * K + k_off);
                acc[bi] += w[0] * xa.x + w[1] * xa.y + w[2] * xa.z + w[3] * xa.w;
            }
        }
    }

    if (!valid_v) return;
    float r_v = R_p01[v];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < B) {
            float val = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, off);
            }
            if (lane == 0) {
                float delta = X_norm[bi] * r_v * 1.0001f + 1e-5f;
                size_t out_i = (size_t)bi * V + v;
                s_hat[out_i] = val;
                lower_out[out_i] = val - delta;
                upper_out[out_i] = val + delta;
            }
        }
    }
}

// Single-Copy Plane 0 + Plane 1 2-Limb DP4A Batched Scan (B in {1, 4, 8, 16}):
// Decomposes X per-block-128 into TWO INT8 limbs: x_hat = s_hi * x_hi + s_lo * x_lo (~15-bit precision!)
// -> eliminates activation outlier blowup (R_x shrinks 100x!), keeping Stage-2 survivors tiny (<0.01%)!
// 100% mathematically sound dual-quantized Cauchy-Schwarz certificate:
//   |w.x - w_01.x_hat| <= ||x||_2 * R_p01[v] + ||w_01||_2 * R_x[b]
template <int B_TILE>
__global__ void __launch_bounds__(256, 3) zipcert_lmhead_stage1_p01_dp4a_batched_kernel(
    const uint8_t* __restrict__ W_p0,      // [V, K/2] uint8
    const uint8_t* __restrict__ W_p1,      // [V, K/2] uint8
    const __nv_bfloat16* __restrict__ S,   // [V, K/128] bf16
    const float* __restrict__ R_p01,       // [V] fp32 exact ||w - w^(P01)||_2
    const float* __restrict__ W01_norm,    // [V] fp32 sound upper bound on ||w^(P01)||_2
    const int8_t* __restrict__ X_qhi,      // [B, K] int8 high limb
    const int8_t* __restrict__ X_qlo,      // [B, K] int8 low limb
    const float* __restrict__ S_xhi,       // [B, K/128] fp32 high limb scale
    const float* __restrict__ S_xlo,       // [B, K/128] fp32 low limb scale
    const float* __restrict__ X_norm,      // [B] fp32 exact ||x||_2
    const float* __restrict__ R_x,         // [B] fp32 exact ||x - (x_hi*s_hi + x_lo*s_lo)||_2
    float* __restrict__ s_hat,             // [B, V] fp32
    float* __restrict__ lower_out,         // [B, V] fp32
    float* __restrict__ upper_out,         // [B, V] fp32
    int B, int V, int K
) {
    __shared__ int32_t sm_Xhi[B_TILE][64]; // 4 KB at B=16
    __shared__ int32_t sm_Xlo[B_TILE][64]; // 4 KB at B=16 -> total 8 KB (half of FP32!)
    __shared__ float sm_Shi[B_TILE][2];
    __shared__ float sm_Slo[B_TILE][2];

    int tid = threadIdx.x;
    int warp_in_cta = tid >> 5;
    int lane = tid & 31;
    int v = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    bool valid_v = (v < V);

    int num_blocks = K >> 7;
    const uint8_t* w0_row = valid_v ? (W_p0 + (size_t)v * (K >> 1)) : W_p0;
    const uint8_t* w1_row = valid_v ? (W_p1 + (size_t)v * (K >> 1)) : W_p1;
    const __nv_bfloat16* s_row = valid_v ? (S + (size_t)v * num_blocks) : S;

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    int half_id = lane >> 4;
    int half_lane = lane & 15;
    int pair_blocks = num_blocks >> 1;
    int total_i4 = B_TILE * 16;

    for (int bp = 0; bp < pair_blocks; ++bp) {
        int k_tile_base = bp * 256;
        for (int idx = tid; idx < total_i4; idx += 256) {
            int bi = idx >> 4;
            int i4_off = idx & 15;
            size_t x_off = (size_t)bi * K + k_tile_base + i4_off * 16;
            int4 vhi = (bi < B) ? *reinterpret_cast<const int4*>(X_qhi + x_off) : make_int4(0, 0, 0, 0);
            int4 vlo = (bi < B) ? *reinterpret_cast<const int4*>(X_qlo + x_off) : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&sm_Xhi[bi][i4_off * 4]) = vhi;
            *reinterpret_cast<int4*>(&sm_Xlo[bi][i4_off * 4]) = vlo;
        }
        if (tid < B_TILE * 2) {
            int bi = tid >> 1;
            int h = tid & 1;
            size_t s_off = (size_t)bi * num_blocks + (bp << 1) + h;
            sm_Shi[bi][h] = (bi < B) ? S_xhi[s_off] : 0.0f;
            sm_Slo[bi][h] = (bi < B) ? S_xlo[s_off] : 0.0f;
        }
        __syncthreads();

        if (valid_v) {
            int b_idx = (bp << 1) + half_id;
            float w_scale = __bfloat162float(s_row[b_idx]);
            size_t off_b = (size_t)bp * 128 + lane * 4;
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(w0_row + off_b);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(w1_row + off_b);

            int8_t wb[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t a = (p0 >> (j * 8)) & 0xFFu;
                uint8_t b = (p1 >> (j * 8)) & 0xFFu;
                wb[2 * j]     = (int8_t)((((int)(a & 0xFu) - 8) << 4) + ((int)(b & 0xFu) - 8));
                wb[2 * j + 1] = (int8_t)((((int)(a >> 4) - 8) << 4) + ((int)(b >> 4) - 8));
            }
            int32_t w_i32_0 = *reinterpret_cast<const int32_t*>(&wb[0]);
            int32_t w_i32_1 = *reinterpret_cast<const int32_t*>(&wb[4]);

            int sm_i32_off = half_id * 32 + half_lane * 2;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                int32_t d_hi = __dp4a(w_i32_0, sm_Xhi[bi][sm_i32_off], 0);
                d_hi = __dp4a(w_i32_1, sm_Xhi[bi][sm_i32_off + 1], d_hi);
                int32_t d_lo = __dp4a(w_i32_0, sm_Xlo[bi][sm_i32_off], 0);
                d_lo = __dp4a(w_i32_1, sm_Xlo[bi][sm_i32_off + 1], d_lo);
                acc[bi] += ((float)d_hi * sm_Shi[bi][half_id] + (float)d_lo * sm_Slo[bi][half_id]) * w_scale;
            }
        }
        __syncthreads();
    }

    if ((num_blocks & 1) && valid_v) {
        int b_idx = num_blocks - 1;
        float w_scale = __bfloat162float(s_row[b_idx]);
        size_t off_b = (size_t)b_idx * 64 + lane * 2;
        uint16_t p0 = *reinterpret_cast<const uint16_t*>(w0_row + off_b);
        uint16_t p1 = *reinterpret_cast<const uint16_t*>(w1_row + off_b);
        int8_t wb[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint8_t a = (p0 >> (j * 8)) & 0xFFu;
            uint8_t b = (p1 >> (j * 8)) & 0xFFu;
            wb[2 * j]     = (int8_t)((((int)(a & 0xFu) - 8) << 4) + ((int)(b & 0xFu) - 8));
            wb[2 * j + 1] = (int8_t)((((int)(a >> 4) - 8) << 4) + ((int)(b >> 4) - 8));
        }
        int32_t w_i32 = *reinterpret_cast<const int32_t*>(&wb[0]);
        int k_off = b_idx * 128 + lane * 4;
        #pragma unroll
        for (int bi = 0; bi < B_TILE; ++bi) {
            if (bi < B) {
                int32_t xhi = *reinterpret_cast<const int32_t*>(X_qhi + (size_t)bi * K + k_off);
                int32_t xlo = *reinterpret_cast<const int32_t*>(X_qlo + (size_t)bi * K + k_off);
                int32_t d_hi = __dp4a(w_i32, xhi, 0);
                int32_t d_lo = __dp4a(w_i32, xlo, 0);
                size_t s_off = (size_t)bi * num_blocks + b_idx;
                acc[bi] += ((float)d_hi * S_xhi[s_off] + (float)d_lo * S_xlo[s_off]) * w_scale;
            }
        }
    }

    if (!valid_v) return;
    float r_v = R_p01[v];
    float nw_v = W01_norm[v];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < B) {
            float val = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, off);
            }
            if (lane == 0) {
                float delta = (X_norm[bi] * r_v + nw_v * R_x[bi]) * 1.0002f + 1e-5f;
                size_t out_i = (size_t)bi * V + v;
                s_hat[out_i] = val;
                lower_out[out_i] = val - delta;
                upper_out[out_i] = val + delta;
            }
        }
    }
}

// Batched Warp-Ballot Compaction: collects all (b, v) where upper[b, v] >= thresh[b]
// Writes flat pairs (surv_b, surv_v) and per-batch counts + global count (0 CPU sync!)
__global__ void zipcert_lmhead_compact_batched_kernel(
    const float* __restrict__ upper,    // [B, V]
    const float* __restrict__ thresh,   // [B]
    int32_t* __restrict__ surv_b,       // [max_cap]
    int32_t* __restrict__ surv_v,       // [max_cap]
    int32_t* __restrict__ total_cnt,    // [1]
    int32_t* __restrict__ batch_cnt,    // [B]
    int B, int V, int max_cap
) {
    int bi = blockIdx.y;
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = (v < V) && (upper[(size_t)bi * V + v] >= thresh[bi]);
    unsigned mask = __ballot_sync(0xffffffff, keep);
    if (mask == 0) return;
    int lane = threadIdx.x & 31;
    int warp_cnt = __popc(mask);
    int base = 0;
    if (lane == 0) {
        base = atomicAdd(total_cnt, warp_cnt);
        atomicAdd(batch_cnt + bi, warp_cnt);
    }
    base = __shfl_sync(0xffffffff, base, 0);
    if (keep) {
        int pos = base + __popc(mask & ((1u << lane) - 1u));
        if (pos < max_cap) {
            surv_b[pos] = bi;
            surv_v[pos] = v;
        }
    }
}

// Stage 1.5 (Progressive P0 -> P1 Refinement): ZERO-SYNC device-driven!
// Reads ONLY W_p1 for surviving (b, v) pairs, adds delta to s_hat_p0[b, v], outputs exact P01 [L01, U01]!
__global__ void zipcert_lmhead_progressive_p1_pairs_kernel(
    const uint8_t* __restrict__ W_p1,      // [V, K/2] uint8
    const __nv_bfloat16* __restrict__ S,   // [V, K/128] bf16
    const float* __restrict__ R_p01,       // [V] fp32
    const float* __restrict__ X,           // [B, K] fp32
    const float* __restrict__ X_norm,      // [B] fp32
    const float* __restrict__ s_hat_p0,    // [B, V] fp32
    const int32_t* __restrict__ surv_b,    // [n_surv]
    const int32_t* __restrict__ surv_v,    // [n_surv]
    const int32_t* __restrict__ d_n_surv,  // [1] device count
    float* __restrict__ out_s01,           // [max_cap]
    float* __restrict__ out_l01,           // [max_cap]
    float* __restrict__ out_u01,           // [max_cap]
    int V, int K, int max_cap
) {
    int n_surv = min(*d_n_surv, max_cap);
    int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int total_warps = gridDim.x * (blockDim.x >> 5);
    int lane = threadIdx.x & 31;
    int half_id = lane >> 4;
    int half_lane = lane & 15;
    int num_blocks = K >> 7;
    int pair_blocks = num_blocks >> 1;

    for (int idx = warp_global; idx < n_surv; idx += total_warps) {
        int bi = surv_b[idx];
        int v = surv_v[idx];
        const uint8_t* w1_row = W_p1 + (size_t)v * (K >> 1);
        const __nv_bfloat16* s_row = S + (size_t)v * num_blocks;
        const float* x_row = X + (size_t)bi * K;

        float acc = 0.0f;
        for (int bp = 0; bp < pair_blocks; ++bp) {
            int b_idx = (bp << 1) + half_id;
            float scale = __bfloat162float(s_row[b_idx]);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(w1_row + (size_t)bp * 128 + lane * 4);
            uint8_t c0 = p1 & 0xFFu;
            uint8_t c1 = (p1 >> 8) & 0xFFu;
            uint8_t c2 = (p1 >> 16) & 0xFFu;
            uint8_t c3 = (p1 >> 24) & 0xFFu;

            int k_off = b_idx * 128 + half_lane * 8;
            float4 xa = *reinterpret_cast<const float4*>(x_row + k_off);
            float4 xb = *reinterpret_cast<const float4*>(x_row + k_off + 4);
            float d = (float)((int)(c0 & 0xFu) - 8) * xa.x + (float)((int)(c0 >> 4) - 8) * xa.y
                    + (float)((int)(c1 & 0xFu) - 8) * xa.z + (float)((int)(c1 >> 4) - 8) * xa.w
                    + (float)((int)(c2 & 0xFu) - 8) * xb.x + (float)((int)(c2 >> 4) - 8) * xb.y
                    + (float)((int)(c3 & 0xFu) - 8) * xb.z + (float)((int)(c3 >> 4) - 8) * xb.w;
            acc += d * scale;
        }
        if (num_blocks & 1) {
            int b_idx = num_blocks - 1;
            float scale = __bfloat162float(s_row[b_idx]);
            uint16_t p1 = *reinterpret_cast<const uint16_t*>(w1_row + (size_t)b_idx * 64 + lane * 2);
            uint8_t c0 = p1 & 0xFFu;
            uint8_t c1 = p1 >> 8;
            float4 xa = *reinterpret_cast<const float4*>(x_row + b_idx * 128 + lane * 4);
            acc += ((float)((int)(c0 & 0xFu) - 8) * xa.x + (float)((int)(c0 >> 4) - 8) * xa.y
                  + (float)((int)(c1 & 0xFu) - 8) * xa.z + (float)((int)(c1 >> 4) - 8) * xa.w) * scale;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) {
            float s01 = s_hat_p0[(size_t)bi * V + v] + acc;
            float delta = X_norm[bi] * R_p01[v] * 1.0001f + 1e-5f;
            out_s01[idx] = s01;
            out_l01[idx] = s01 - delta;
            out_u01[idx] = s01 + delta;
        }
    }
}

// Compute per-batch max(out_l01) directly on GPU for Stage 1.5 -> Stage 2 threshold (0-sync!)
__global__ void zipcert_lmhead_pairs_max_lower_kernel(
    const int32_t* __restrict__ surv_b,
    const float* __restrict__ out_l01,
    const int32_t* __restrict__ d_n_surv,
    float* __restrict__ batch_tau, // initialized to -1e30 (or existing seed tau)
    int max_cap
) {
    int n_surv = min(*d_n_surv, max_cap);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int idx = i; idx < n_surv; idx += stride) {
        int bi = surv_b[idx];
        float val = out_l01[idx];
        // atomicMax for float via ordered int cast
        int* addr = reinterpret_cast<int*>(batch_tau + bi);
        int old = *addr, assumed;
        do {
            assumed = old;
            float cur = __int_as_float(assumed);
            if (cur >= val) break;
            old = atomicCAS(addr, assumed, __float_as_int(val));
        } while (assumed != old);
    }
}

// Compact Stage 1.5 survivors into Stage 2 final survivors (0-sync, separate max_cap_in & max_cap_out!)
__global__ void zipcert_lmhead_compact_p1_pairs_kernel(
    const int32_t* __restrict__ in_b,
    const int32_t* __restrict__ in_v,
    const float* __restrict__ in_u01,
    const float* __restrict__ batch_tau,
    const int32_t* __restrict__ d_n_in,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_v,
    int32_t* __restrict__ d_n_out,
    int32_t* __restrict__ batch_cnt2,
    int max_cap_in, int max_cap_out
) {
    int n_in = min(*d_n_in, max_cap_in);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int lane = threadIdx.x & 31;

    for (int i = idx; i < ((n_in + 31) & ~31); i += stride) {
        bool keep = (i < n_in) && (in_u01[i] >= batch_tau[in_b[i]] - 1e-4f);
        unsigned mask = __ballot_sync(0xffffffff, keep);
        if (mask == 0) continue;
        int warp_cnt = __popc(mask);
        int base = 0;
        if (lane == 0) base = atomicAdd(d_n_out, warp_cnt);
        base = __shfl_sync(0xffffffff, base, 0);
        if (keep) {
            int pos = base + __popc(mask & ((1u << lane) - 1u));
            int bi = in_b[i];
            atomicAdd(batch_cnt2 + bi, 1);
            if (pos < max_cap_out) {
                out_b[pos] = bi;
                out_v[pos] = in_v[i];
            }
        }
    }
}

// Fast 1-Row Exact BF16 Seed Kernel (DoSA-style seed threshold, 0-sync, ~3 us!):
// Given argmax_v(s_hat_p0) [B], computes exact BF16 dot product W_bf16[seed_v[b]] . X_bf16[b] -> tight tau0[b]!
__global__ void zipcert_lmhead_seed_top1_bf16_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [V, K]
    const __nv_bfloat16* __restrict__ X_bf16, // [B, K]
    const int64_t* __restrict__ seed_v,       // [B]
    float* __restrict__ tau_out,              // [B] (updated with exact seed - 1e-4f)
    int B, int K
) {
    int bi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (bi >= B) return;
    int v = (int)seed_v[bi];
    const uint4* wv = reinterpret_cast<const uint4*>(W_bf16 + (size_t)v * K);
    const uint4* xv = reinterpret_cast<const uint4*>(X_bf16 + (size_t)bi * K);
    int k_vec = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        uint4 a = wv[i], b = xv[i];
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(a2[j]);
            float2 fb = __bfloat1622float2(b2[j]);
            acc += fa.x * fb.x + fa.y * fb.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) {
        tau_out[bi] = fmaxf(tau_out[bi], acc) - 1e-4f;
    }
}

// Stage 2: ZERO-SYNC Exact BF16 Verification over surviving (b, v) pairs!
__global__ void zipcert_lmhead_verify_bf16_pairs_kernel(
    const __nv_bfloat16* __restrict__ W_bf16, // [V, K]
    const __nv_bfloat16* __restrict__ X_bf16, // [B, K]
    const int32_t* __restrict__ surv_b,       // [n_surv]
    const int32_t* __restrict__ surv_v,       // [n_surv]
    const int32_t* __restrict__ d_n_surv,     // [1]
    float* __restrict__ exact_logits,         // [max_cap]
    int K, int max_cap
) {
    int n_surv = min(*d_n_surv, max_cap);
    int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int total_warps = gridDim.x * (blockDim.x >> 5);
    int lane = threadIdx.x & 31;
    int k_vec = K >> 3; // 8 bf16 per uint4

    for (int idx = warp_global; idx < n_surv; idx += total_warps) {
        int bi = surv_b[idx];
        int v = surv_v[idx];
        const uint4* wv = reinterpret_cast<const uint4*>(W_bf16 + (size_t)v * K);
        const uint4* xv = reinterpret_cast<const uint4*>(X_bf16 + (size_t)bi * K);
        float acc = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 a = wv[i];
            uint4 b = xv[i];
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fa = __bfloat1622float2(a2[j]);
                float2 fb = __bfloat1622float2(b2[j]);
                acc += fa.x * fb.x + fa.y * fb.y;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) exact_logits[idx] = acc;
    }
}

// Fast per-batch Argmax reduction directly on GPU (optional helper for Top-1 latency path)
__global__ void zipcert_lmhead_reduce_max_lower_kernel(
    const float* __restrict__ lower, // [B, V]
    float* __restrict__ max_out,     // [B]
    int B, int V
) {
    int bi = blockIdx.y;
    const float* row = lower + (size_t)bi * V;
    float mx = -1e30f;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x) {
        mx = fmaxf(mx, row[v]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < 8) ? sm[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, off));
        if (lane == 0) {
            int* addr = reinterpret_cast<int*>(max_out + bi);
            int old = *addr, assumed;
            do {
                assumed = old;
                if (__int_as_float(assumed) >= val) break;
                old = atomicCAS(addr, assumed, __float_as_int(val));
            } while (assumed != old);
        }
    }
}

// ============================================================================
// PART 2: ZipCert-Attn (D in {128, 256}, GQA-Fused Stage 1 + GPU Compaction + Multi-CTA Split-S FlashDecoding)
// ============================================================================

// GQA-Fused Stage 1A (Plane 0, 4-bit K): Reads K_p0 ONCE per GQA group, computes bounds for ALL gqa heads!
template <int D>
__global__ void zipcert_attn_stage1_gqa_p0_kernel(
    const uint8_t* __restrict__ K_p0,      // [H_kv, S, D/2] uint8
    const __nv_bfloat16* __restrict__ S_k, // [H_kv, S, D/128] bf16
    const float* __restrict__ R_k,         // [H_kv, S] fp32
    const float* __restrict__ Q,           // [H_q, D] fp32 (pre-scaled by 1/sqrt(D))
    const float* __restrict__ Q_norm,      // [H_q] fp32
    float* __restrict__ lower_out,         // [H_q, S] fp32
    float* __restrict__ upper_out,         // [H_q, S] fp32
    int H_q, int H_kv, int S
) {
    constexpr int MAX_GQA = 16;
    __shared__ float sm_Q[MAX_GQA][D];
    __shared__ float sm_Qn[MAX_GQA];

    int hkv = blockIdx.y;
    int gqa = H_q / H_kv;
    int hq_base = hkv * gqa;

    // Cooperatively load ALL gqa query heads into shared memory!
    for (int i = threadIdx.x; i < gqa * D; i += blockDim.x) {
        int g = i / D;
        int d = i % D;
        sm_Q[g][d] = Q[(size_t)(hq_base + g) * D + d];
    }
    if (threadIdx.x < gqa) sm_Qn[threadIdx.x] = Q_norm[hq_base + threadIdx.x];
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    if constexpr (D == 128) {
        // 2 tokens per warp (16 lanes/token) -> FULL 128B coalesced read (uint32_t per lane = 8 nibbles!)
        int half_id = lane >> 4;
        int half_lane = lane & 15;
        int t = blockIdx.x * 16 + wid * 2 + half_id;
        float k[8];
        float r_t = 0.0f;
        if (t < S) {
            const uint8_t* k_ptr = K_p0 + ((size_t)hkv * S + t) * 64;
            const __nv_bfloat16* s_ptr = S_k + ((size_t)hkv * S + t);
            r_t = R_k[(size_t)hkv * S + t];
            float sc = 16.0f * __bfloat162float(s_ptr[0]);
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(k_ptr + half_lane * 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t c = (p0 >> (j * 8)) & 0xFFu;
                k[2 * j]     = (float)((int)(c & 0xFu) - 8) * sc;
                k[2 * j + 1] = (float)((int)(c >> 4) - 8) * sc;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = 0.0f;
        }
        int d_off = half_lane * 8;
        for (int g = 0; g < gqa; ++g) {
            float4 qa = *reinterpret_cast<const float4*>(&sm_Q[g][d_off]);
            float4 qb = *reinterpret_cast<const float4*>(&sm_Q[g][d_off + 4]);
            float dot = k[0] * qa.x + k[1] * qa.y + k[2] * qa.z + k[3] * qa.w
                      + k[4] * qb.x + k[5] * qb.y + k[6] * qb.z + k[7] * qb.w;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (half_lane == 0 && t < S) {
                float delta = sm_Qn[g] * r_t * 1.0001f + 1e-5f;
                size_t oi = (size_t)(hq_base + g) * S + t;
                lower_out[oi] = dot - delta;
                upper_out[oi] = dot + delta;
            }
        }
    } else {
        int t = blockIdx.x * 8 + wid;
        if (t >= S) return;
        const uint8_t* k_ptr = K_p0 + ((size_t)hkv * S + t) * (D >> 1);
        const __nv_bfloat16* s_ptr = S_k + ((size_t)hkv * S + t) * (D >> 7);
        float r_t = R_k[(size_t)hkv * S + t];
        // D == 256: half-warp per 128-element block -> 128B coalesced read (uint32_t per lane = 8 nibbles!)
        int half_id = lane >> 4;
        int half_lane = lane & 15;
        float sc = 16.0f * __bfloat162float(s_ptr[half_id]);
        uint32_t p0 = *reinterpret_cast<const uint32_t*>(k_ptr + lane * 4);
        float k[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t c = (p0 >> (j * 8)) & 0xFFu;
            k[2 * j]     = (float)((int)(c & 0xFu) - 8) * sc;
            k[2 * j + 1] = (float)((int)(c >> 4) - 8) * sc;
        }
        int d_off = half_id * 128 + half_lane * 8;
        for (int g = 0; g < gqa; ++g) {
            float4 qa = *reinterpret_cast<const float4*>(&sm_Q[g][d_off]);
            float4 qb = *reinterpret_cast<const float4*>(&sm_Q[g][d_off + 4]);
            float dot = k[0] * qa.x + k[1] * qa.y + k[2] * qa.z + k[3] * qa.w
                      + k[4] * qb.x + k[5] * qb.y + k[6] * qb.z + k[7] * qb.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) {
                float delta = sm_Qn[g] * r_t * 1.0001f + 1e-5f;
                size_t oi = (size_t)(hq_base + g) * S + t;
                lower_out[oi] = dot - delta;
                upper_out[oi] = dot + delta;
            }
        }
    }
}

// GQA-Fused Stage 1B (Single-Copy Plane 0+1, 8-bit K): Reads (K_p0, K_p1) ONCE per GQA group!
template <int D>
__global__ void zipcert_attn_stage1_gqa_p01_kernel(
    const uint8_t* __restrict__ K_p0,      // [H_kv, S, D/2]
    const uint8_t* __restrict__ K_p1,      // [H_kv, S, D/2]
    const __nv_bfloat16* __restrict__ S_k, // [H_kv, S, D/128]
    const float* __restrict__ R_k,         // [H_kv, S]
    const float* __restrict__ Q,           // [H_q, D]
    const float* __restrict__ Q_norm,      // [H_q]
    float* __restrict__ lower_out,         // [H_q, S]
    float* __restrict__ upper_out,         // [H_q, S]
    int H_q, int H_kv, int S
) {
    constexpr int MAX_GQA = 16;
    __shared__ float sm_Q[MAX_GQA][D];
    __shared__ float sm_Qn[MAX_GQA];

    int hkv = blockIdx.y;
    int gqa = H_q / H_kv;
    int hq_base = hkv * gqa;

    for (int i = threadIdx.x; i < gqa * D; i += blockDim.x) {
        int g = i / D;
        int d = i % D;
        sm_Q[g][d] = Q[(size_t)(hq_base + g) * D + d];
    }
    if (threadIdx.x < gqa) sm_Qn[threadIdx.x] = Q_norm[hq_base + threadIdx.x];
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    if constexpr (D == 128) {
        // 2 tokens per warp (16 lanes/token) -> FULL 128B coalesced reads for BOTH K_p0 and K_p1!
        int half_id = lane >> 4;
        int half_lane = lane & 15;
        int t = blockIdx.x * 16 + wid * 2 + half_id;
        float k[8];
        float r_t = 0.0f;
        if (t < S) {
            const uint8_t* k0_ptr = K_p0 + ((size_t)hkv * S + t) * 64;
            const uint8_t* k1_ptr = K_p1 + ((size_t)hkv * S + t) * 64;
            const __nv_bfloat16* s_ptr = S_k + ((size_t)hkv * S + t);
            r_t = R_k[(size_t)hkv * S + t];
            float sc = __bfloat162float(s_ptr[0]);
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(k0_ptr + half_lane * 4);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(k1_ptr + half_lane * 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t a = (p0 >> (j * 8)) & 0xFFu;
                uint8_t b = (p1 >> (j * 8)) & 0xFFu;
                k[2 * j]     = (float)((((int)(a & 0xFu) - 8) << 4) + ((int)(b & 0xFu) - 8)) * sc;
                k[2 * j + 1] = (float)((((int)(a >> 4) - 8) << 4) + ((int)(b >> 4) - 8)) * sc;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = 0.0f;
        }
        int d_off = half_lane * 8;
        for (int g = 0; g < gqa; ++g) {
            float4 qa = *reinterpret_cast<const float4*>(&sm_Q[g][d_off]);
            float4 qb = *reinterpret_cast<const float4*>(&sm_Q[g][d_off + 4]);
            float dot = k[0] * qa.x + k[1] * qa.y + k[2] * qa.z + k[3] * qa.w
                      + k[4] * qb.x + k[5] * qb.y + k[6] * qb.z + k[7] * qb.w;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (half_lane == 0 && t < S) {
                float delta = sm_Qn[g] * r_t * 1.0001f + 1e-5f;
                size_t oi = (size_t)(hq_base + g) * S + t;
                lower_out[oi] = dot - delta;
                upper_out[oi] = dot + delta;
            }
        }
    } else {
        int t = blockIdx.x * 8 + wid;
        if (t >= S) return;
        const uint8_t* k0_ptr = K_p0 + ((size_t)hkv * S + t) * (D >> 1);
        const uint8_t* k1_ptr = K_p1 + ((size_t)hkv * S + t) * (D >> 1);
        const __nv_bfloat16* s_ptr = S_k + ((size_t)hkv * S + t) * (D >> 7);
        float r_t = R_k[(size_t)hkv * S + t];
        int half_id = lane >> 4;
        int half_lane = lane & 15;
        float sc = __bfloat162float(s_ptr[half_id]);
        uint32_t p0 = *reinterpret_cast<const uint32_t*>(k0_ptr + lane * 4);
        uint32_t p1 = *reinterpret_cast<const uint32_t*>(k1_ptr + lane * 4);
        float k[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t a = (p0 >> (j * 8)) & 0xFFu;
            uint8_t b = (p1 >> (j * 8)) & 0xFFu;
            k[2 * j]     = (float)((((int)(a & 0xFu) - 8) << 4) + ((int)(b & 0xFu) - 8)) * sc;
            k[2 * j + 1] = (float)((((int)(a >> 4) - 8) << 4) + ((int)(b >> 4) - 8)) * sc;
        }
        int d_off = half_id * 128 + half_lane * 8;
        for (int g = 0; g < gqa; ++g) {
            float4 qa = *reinterpret_cast<const float4*>(&sm_Q[g][d_off]);
            float4 qb = *reinterpret_cast<const float4*>(&sm_Q[g][d_off + 4]);
            float dot = k[0] * qa.x + k[1] * qa.y + k[2] * qa.z + k[3] * qa.w
                      + k[4] * qb.x + k[5] * qb.y + k[6] * qb.z + k[7] * qb.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) {
                float delta = sm_Qn[g] * r_t * 1.0001f + 1e-5f;
                size_t oi = (size_t)(hq_base + g) * S + t;
                lower_out[oi] = dot - delta;
                upper_out[oi] = dot + delta;
            }
        }
    }
}

// GPU Per-Head Survivor Compaction (Warp-Ballot -> Compact surv_ids[H_q, S] + surv_cnt[H_q])
__global__ void zipcert_attn_compact_kernel(
    const float* __restrict__ upper,       // [H_q, S]
    const float* __restrict__ head_thresh, // [H_q]
    int32_t* __restrict__ surv_ids,        // [H_q, S]
    int32_t* __restrict__ surv_cnt,        // [H_q]
    int S
) {
    int hq = blockIdx.y;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = (t < S) && (upper[(size_t)hq * S + t] >= head_thresh[hq]);
    unsigned mask = __ballot_sync(0xffffffff, keep);
    if (mask == 0) return;
    int lane = threadIdx.x & 31;
    int warp_cnt = __popc(mask);
    int base = 0;
    if (lane == 0) base = atomicAdd(surv_cnt + hq, warp_cnt);
    base = __shfl_sync(0xffffffff, base, 0);
    if (keep) {
        int rank = __popc(mask & ((1u << lane) - 1u));
        surv_ids[(size_t)hq * S + base + rank] = t;
    }
}

// Multi-CTA Split-S FlashDecoding (Stage 2A: Partial Online Softmax per Split CTA -> 100% 128-SM utilization!)
// Supports BOTH SPARSE (iterates compacted surv_ids ONLY, 0 CPU sync!) and DENSE (iterates 0..S-1) for D in {128, 256}!
template <int D, bool SPARSE>
__global__ void zipcert_attn_stage2_splitS_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16, // [H_q, D]
    const __nv_bfloat16* __restrict__ K_bf16, // [H_kv, S, D]
    const __nv_bfloat16* __restrict__ V_bf16, // [H_kv, S, D]
    const int32_t* __restrict__ surv_ids,     // [H_q, S] (unused if !SPARSE)
    const int32_t* __restrict__ surv_cnt,     // [H_q] (unused if !SPARSE)
    float inv_sqrt_d,
    float* __restrict__ part_m,               // [H_q, num_splits]
    float* __restrict__ part_l,               // [H_q, num_splits]
    float* __restrict__ part_o,               // [H_q, num_splits, D]
    int H_q, int H_kv, int S, int num_splits
) {
    int split_id = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (H_q / H_kv);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int total_items = SPARSE ? surv_cnt[hq] : S;
    int chunk = (total_items + num_splits - 1) / num_splits;
    int start = split_id * chunk;
    int end = min(start + chunk, total_items);

    size_t part_idx = (size_t)hq * num_splits + split_id;
    if (start >= end) {
        if (threadIdx.x == 0) {
            part_m[part_idx] = -1e30f;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    constexpr int E = D / 32; // 4 for D=128, 8 for D=256
    float q_reg[E];
    {
        const __nv_bfloat16* qp = Q_bf16 + (size_t)hq * D + lane * E;
        #pragma unroll
        for (int j = 0; j < E; j += 2) {
            float2 fq = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + j));
            q_reg[j]     = fq.x * inv_sqrt_d;
            q_reg[j + 1] = fq.y * inv_sqrt_d;
        }
    }

    const __nv_bfloat16* k_base = K_bf16 + (size_t)hkv * S * D;
    const __nv_bfloat16* v_base = V_bf16 + (size_t)hkv * S * D;
    const int32_t* s_row = SPARSE ? (surv_ids + (size_t)hq * S) : nullptr;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_reg[E];
    #pragma unroll
    for (int j = 0; j < E; ++j) o_reg[j] = 0.0f;

    for (int i = start + wid; i < end; i += 8) {
        int t = SPARSE ? s_row[i] : i;
        const __nv_bfloat16* kp = k_base + (size_t)t * D + lane * E;
        float dot = 0.0f;
        if constexpr (E == 4) {
            uint2 kv = *reinterpret_cast<const uint2*>(kp);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float2 fa = __bfloat1622float2(k2[0]);
            float2 fb = __bfloat1622float2(k2[1]);
            dot = q_reg[0] * fa.x + q_reg[1] * fa.y + q_reg[2] * fb.x + q_reg[3] * fb.y;
        } else {
            uint4 kv = *reinterpret_cast<const uint4*>(kp);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fk = __bfloat1622float2(k2[j]);
                dot += q_reg[2 * j] * fk.x + q_reg[2 * j + 1] * fk.y;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

        float m_new = fmaxf(m_max, dot);
        float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_sum = l_sum * alpha + p;

        const __nv_bfloat16* vp = v_base + (size_t)t * D + lane * E;
        if constexpr (E == 4) {
            uint2 vv = *reinterpret_cast<const uint2*>(vp);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float2 va = __bfloat1622float2(v2[0]);
            float2 vb = __bfloat1622float2(v2[1]);
            o_reg[0] = o_reg[0] * alpha + p * va.x;
            o_reg[1] = o_reg[1] * alpha + p * va.y;
            o_reg[2] = o_reg[2] * alpha + p * vb.x;
            o_reg[3] = o_reg[3] * alpha + p * vb.y;
        } else {
            uint4 vv = *reinterpret_cast<const uint4*>(vp);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fv = __bfloat1622float2(v2[j]);
                o_reg[2 * j]     = o_reg[2 * j] * alpha + p * fv.x;
                o_reg[2 * j + 1] = o_reg[2 * j + 1] * alpha + p * fv.y;
            }
        }
        m_max = m_new;
    }

    // Reduce 8 warps inside this CTA
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][D];
    if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
    #pragma unroll
    for (int j = 0; j < E; ++j) sm_o[wid][lane * E + j] = o_reg[j];
    __syncthreads();

    if (wid == 0) {
        float g_max = -1e30f;
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, sm_m[w]);
        float g_l = 0.0f;
        float go[E];
        #pragma unroll
        for (int j = 0; j < E; ++j) go[j] = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float sc = (sm_l[w] > 0.0f) ? expf(sm_m[w] - g_max) : 0.0f;
            g_l += sm_l[w] * sc;
            #pragma unroll
            for (int j = 0; j < E; ++j) go[j] += sm_o[w][lane * E + j] * sc;
        }
        if (lane == 0) {
            part_m[part_idx] = g_max;
            part_l[part_idx] = g_l;
        }
        float* op = part_o + part_idx * D + lane * E;
        #pragma unroll
        for (int j = 0; j < E; ++j) op[j] = go[j];
    }
}

// ============================================================================
// Multi-CTA Split-S Histogram Thresholds (128-SM Saturated, ~15 us at S=128K!)
// ============================================================================

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
    } while (assumed != old);
}

// Pass 1 (Shared by Top-K and eps-Softmax): Multi-CTA Split-S max_t lower[hq, t]
__global__ void zipcert_attn_max_lower_split_kernel(
    const float* __restrict__ lower, // [H_q, S]
    float* __restrict__ d_max,       // [H_q] init -1e30f
    int S, int num_splits
) {
    int split_id = blockIdx.x;
    int hq = blockIdx.y;
    int chunk = (S + num_splits - 1) / num_splits;
    int start = split_id * chunk;
    int end = min(start + chunk, S);
    const float* l_row = lower + (size_t)hq * S;

    float local_m = -1e30f;
    for (int t = start + threadIdx.x; t < end; t += blockDim.x) {
        local_m = fmaxf(local_m, l_row[t]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_m = fmaxf(local_m, __shfl_down_sync(0xffffffff, local_m, off));
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        if (lane == 0 && v > -1e29f) atomicMaxFloat(d_max + hq, v);
    }
}

// Pass 2 (Top-K): Multi-CTA Split-S 256-Bin Histogram over lower[hq, :]
__global__ void zipcert_attn_topk_hist_split_kernel(
    const float* __restrict__ lower, // [H_q, S]
    const float* __restrict__ d_max, // [H_q]
    int32_t* __restrict__ d_hist,    // [H_q, 257]
    int S, int num_splits
) {
    constexpr int NBINS = 256;
    constexpr float SPAN = 16.0f;
    constexpr float INV_BIN_W = (float)NBINS / SPAN;

    int split_id = blockIdx.x;
    int hq = blockIdx.y;
    int tid = threadIdx.x;
    int chunk = (S + num_splits - 1) / num_splits;
    int start = split_id * chunk;
    int end = min(start + chunk, S);
    if (start >= end) return;

    float m_lb = d_max[hq];
    const float* l_row = lower + (size_t)hq * S;

    __shared__ int sm_cnt[NBINS + 1];
    sm_cnt[tid] = 0;
    if (tid == 0) sm_cnt[NBINS] = 0;
    __syncthreads();

    for (int t = start + tid; t < end; t += blockDim.x) {
        float rel = l_row[t] - m_lb;
        int b = 0;
        if (rel >= -SPAN) {
            b = 1 + (int)((rel + SPAN) * INV_BIN_W);
            if (b > NBINS) b = NBINS;
        }
        atomicAdd(&sm_cnt[b], 1);
    }
    __syncthreads();

    int32_t* gh = d_hist + (size_t)hq * (NBINS + 1);
    if (sm_cnt[tid] > 0) atomicAdd(gh + tid, sm_cnt[tid]);
    if (tid == 0 && sm_cnt[NBINS] > 0) atomicAdd(gh + NBINS, sm_cnt[NBINS]);
}

// Pass 3 (Top-K): Single-thread per head reduction over 257 bins -> sound conservative tau_k
__global__ void zipcert_attn_topk_hist_finish_kernel(
    const float* __restrict__ d_max,   // [H_q]
    const int32_t* __restrict__ d_hist,// [H_q, 257]
    int K_top,
    float* __restrict__ thresh_out     // [H_q]
) {
    constexpr int NBINS = 256;
    constexpr float SPAN = 16.0f;
    constexpr float BIN_W = SPAN / (float)NBINS;
    int hq = blockIdx.x;
    const int32_t* gh = d_hist + (size_t)hq * (NBINS + 1);
    int cum = 0;
    int b_star = 0;
    for (int b = NBINS; b >= 0; --b) {
        cum += gh[b];
        if (cum >= K_top) { b_star = b; break; }
    }
    float m_lb = d_max[hq];
    thresh_out[hq] = (b_star == 0) ? -1e30f : (m_lb - SPAN + (float)(b_star - 1) * BIN_W - 1e-4f);
}

// Fair GQA-Fused Multi-CTA Split-S Dense BF16 FlashDecoding Baseline (reads K,V ONCE per GQA group, ZERO spills!)
template <int D, int GQA>
__global__ void zipcert_attn_stage2_gqa_dense_splitS_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16, // [H_q, D]
    const __nv_bfloat16* __restrict__ K_bf16, // [H_kv, S, D]
    const __nv_bfloat16* __restrict__ V_bf16, // [H_kv, S, D]
    float inv_sqrt_d,
    float* __restrict__ part_m,               // [H_q, num_splits]
    float* __restrict__ part_l,               // [H_q, num_splits]
    float* __restrict__ part_o,               // [H_q, num_splits, D]
    int H_q, int H_kv, int S, int num_splits
) {
    constexpr int E = D / 32; // 4 for D=128, 8 for D=256
    __shared__ float sm_Q[GQA][D];

    int split_id = blockIdx.x;
    int hkv = blockIdx.y;
    int hq_base = hkv * GQA;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int chunk = (S + num_splits - 1) / num_splits;
    int start = split_id * chunk;
    int end = min(start + chunk, S);
    if (start >= end) {
        if (tid < GQA) {
            size_t pidx = (size_t)(hq_base + tid) * num_splits + split_id;
            part_m[pidx] = -1e30f;
            part_l[pidx] = 0.0f;
        }
        return;
    }

    for (int i = tid; i < GQA * D; i += blockDim.x) {
        int g = i / D;
        int d = i % D;
        sm_Q[g][d] = __bfloat162float(Q_bf16[(size_t)(hq_base + g) * D + d]) * inv_sqrt_d;
    }
    __syncthreads();

    const __nv_bfloat16* k_base = K_bf16 + (size_t)hkv * S * D;
    const __nv_bfloat16* v_base = V_bf16 + (size_t)hkv * S * D;

    float m_max[GQA], l_sum[GQA];
    float o_reg[GQA][E];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < E; ++j) o_reg[g][j] = 0.0f;
    }

    const int nwarps = blockDim.x >> 5;
    for (int t = start + wid; t < end; t += nwarps) {
        float k_reg[E], v_reg[E];
        const __nv_bfloat16* kp = k_base + (size_t)t * D + lane * E;
        const __nv_bfloat16* vp = v_base + (size_t)t * D + lane * E;
        if constexpr (E == 4) {
            uint2 kv = *reinterpret_cast<const uint2*>(kp);
            uint2 vv = *reinterpret_cast<const uint2*>(vp);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
            float2 ka = __bfloat1622float2(k2[0]), kb = __bfloat1622float2(k2[1]);
            float2 va = __bfloat1622float2(v2[0]), vb = __bfloat1622float2(v2[1]);
            k_reg[0] = ka.x; k_reg[1] = ka.y; k_reg[2] = kb.x; k_reg[3] = kb.y;
            v_reg[0] = va.x; v_reg[1] = va.y; v_reg[2] = vb.x; v_reg[3] = vb.y;
        } else {
            uint4 kv = *reinterpret_cast<const uint4*>(kp);
            uint4 vv = *reinterpret_cast<const uint4*>(vp);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fk = __bfloat1622float2(k2[j]);
                float2 fv = __bfloat1622float2(v2[j]);
                k_reg[2 * j] = fk.x; k_reg[2 * j + 1] = fk.y;
                v_reg[2 * j] = fv.x; v_reg[2 * j + 1] = fv.y;
            }
        }

        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < E; ++j) dot += sm_Q[g][lane * E + j] * k_reg[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
            float m_new = fmaxf(m_max[g], dot);
            float alpha = (l_sum[g] > 0.0f) ? expf(m_max[g] - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_sum[g] = l_sum[g] * alpha + p;
            #pragma unroll
            for (int j = 0; j < E; ++j) o_reg[g][j] = o_reg[g][j] * alpha + p * v_reg[j];
            m_max[g] = m_new;
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][D];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { sm_m[wid] = m_max[g]; sm_l[wid] = l_sum[g]; }
        #pragma unroll
        for (int j = 0; j < E; ++j) sm_o[wid][lane * E + j] = o_reg[g][j];
        __syncthreads();
        if (wid == 0) {
            float g_max = -1e30f;
            for (int w = 0; w < nwarps; ++w) g_max = fmaxf(g_max, sm_m[w]);
            float g_l = 0.0f;
            float go[E];
            #pragma unroll
            for (int j = 0; j < E; ++j) go[j] = 0.0f;
            for (int w = 0; w < nwarps; ++w) {
                float sc = (sm_l[w] > 0.0f) ? expf(sm_m[w] - g_max) : 0.0f;
                g_l += sm_l[w] * sc;
                #pragma unroll
                for (int j = 0; j < E; ++j) go[j] += sm_o[w][lane * E + j] * sc;
            }
            size_t pidx = (size_t)(hq_base + g) * num_splits + split_id;
            if (lane == 0) { part_m[pidx] = g_max; part_l[pidx] = g_l; }
            float* op = part_o + pidx * D + lane * E;
            #pragma unroll
            for (int j = 0; j < E; ++j) op[j] = go[j];
        }
        __syncthreads();
    }
}

// Pass 2 (eps-Softmax): Multi-CTA Split-S 128-Bin Water-Level Histogram over (lower, upper)
__global__ void zipcert_attn_eps_hist_split_kernel(
    const float* __restrict__ lower, // [H_q, S]
    const float* __restrict__ upper, // [H_q, S]
    const float* __restrict__ d_max, // [H_q]
    float* __restrict__ d_zlb,       // [H_q]
    float* __restrict__ d_bins,      // [H_q, 129]
    int S, int num_splits
) {
    constexpr int NBINS = 128;
    constexpr float SPAN = 24.0f;
    constexpr float INV_BIN_W = (float)NBINS / SPAN;

    int split_id = blockIdx.x;
    int hq = blockIdx.y;
    int tid = threadIdx.x;
    int chunk = (S + num_splits - 1) / num_splits;
    int start = split_id * chunk;
    int end = min(start + chunk, S);
    if (start >= end) return;

    float m_lb = d_max[hq];
    const float* l_row = lower + (size_t)hq * S;
    const float* u_row = upper + (size_t)hq * S;

    __shared__ float sm_bins[NBINS + 1];
    if (tid <= NBINS) sm_bins[tid] = 0.0f;
    __syncthreads();

    float local_z = 0.0f;
    for (int t = start + tid; t < end; t += blockDim.x) {
        local_z += expf(l_row[t] - m_lb);
        float u_rel = u_row[t] - m_lb;
        float eu = expf(fminf(u_rel, 20.0f));
        int b = 0;
        if (u_rel >= -SPAN) {
            b = 1 + (int)((u_rel + SPAN) * INV_BIN_W);
            if (b > NBINS) b = NBINS;
        }
        atomicAdd(&sm_bins[b], eu);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_z += __shfl_down_sync(0xffffffff, local_z, off);
    __shared__ float sm_z[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm_z[wid] = local_z;
    __syncthreads();
    if (tid == 0) {
        float tz = 0.0f;
        for (int w = 0; w < 8; ++w) tz += sm_z[w];
        atomicAdd(d_zlb + hq, tz);
    }
    if (tid <= NBINS && sm_bins[tid] > 0.0f) {
        atomicAdd(d_bins + (size_t)hq * (NBINS + 1) + tid, sm_bins[tid]);
    }
}

// Pass 3 (eps-Softmax): Single-thread per head water-level threshold reduction
__global__ void zipcert_attn_eps_hist_finish_kernel(
    const float* __restrict__ d_max,  // [H_q]
    const float* __restrict__ d_zlb,  // [H_q]
    const float* __restrict__ d_bins, // [H_q, 129]
    float eps,
    float* __restrict__ thresh_out    // [H_q]
) {
    constexpr int NBINS = 128;
    constexpr float SPAN = 24.0f;
    constexpr float BIN_W = SPAN / (float)NBINS;
    int hq = blockIdx.x;
    const float* gb = d_bins + (size_t)hq * (NBINS + 1);
    float budget = (eps / (1.0f - eps)) * d_zlb[hq];
    float cum = 0.0f;
    int pruned_bins = 0;
    for (int b = 0; b < NBINS; ++b) {
        if (cum + gb[b] <= budget) {
            cum += gb[b];
            pruned_bins = b + 1;
        } else {
            break;
        }
    }
    float m_lb = d_max[hq];
    thresh_out[hq] = (pruned_bins == 0) ? -1e30f : (m_lb - SPAN + (float)(pruned_bins - 1) * BIN_W);
}

// In-Order Multi-CTA Split-S Masked BF16 FlashDecoding (preserves 100% sequential HBM coalescing for eps-Softmax!)
template <int D>
__global__ void zipcert_attn_stage2_splitS_inorder_masked_kernel(
    const __nv_bfloat16* __restrict__ Q_bf16, // [H_q, D]
    const __nv_bfloat16* __restrict__ K_bf16, // [H_kv, S, D]
    const __nv_bfloat16* __restrict__ V_bf16, // [H_kv, S, D]
    const float* __restrict__ upper,          // [H_q, S]
    const float* __restrict__ head_thresh,    // [H_q]
    float inv_sqrt_d,
    float* __restrict__ part_m,               // [H_q, num_splits]
    float* __restrict__ part_l,               // [H_q, num_splits]
    float* __restrict__ part_o,               // [H_q, num_splits, D]
    int32_t* __restrict__ kept_cnt,           // [H_q]
    int H_q, int H_kv, int S, int num_splits
) {
    int split_id = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (H_q / H_kv);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int chunk = (S + num_splits - 1) / num_splits;
    int start = split_id * chunk;
    int end = min(start + chunk, S);
    size_t part_idx = (size_t)hq * num_splits + split_id;
    if (start >= end) {
        if (threadIdx.x == 0) { part_m[part_idx] = -1e30f; part_l[part_idx] = 0.0f; }
        return;
    }

    constexpr int E = D / 32;
    float q_reg[E];
    {
        const __nv_bfloat16* qp = Q_bf16 + (size_t)hq * D + lane * E;
        #pragma unroll
        for (int j = 0; j < E; j += 2) {
            float2 fq = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + j));
            q_reg[j]     = fq.x * inv_sqrt_d;
            q_reg[j + 1] = fq.y * inv_sqrt_d;
        }
    }

    float thresh = head_thresh[hq];
    const float* u_row = upper + (size_t)hq * S;
    const __nv_bfloat16* k_base = K_bf16 + (size_t)hkv * S * D;
    const __nv_bfloat16* v_base = V_bf16 + (size_t)hkv * S * D;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_reg[E];
    #pragma unroll
    for (int j = 0; j < E; ++j) o_reg[j] = 0.0f;
    int local_kept = 0;

    // Warp-level fast scan: each lane checks 32 tokens of upper[] in parallel via __ballot_sync!
    // Only surviving tokens in that 32-token tile load K_bf16 & V_bf16 in STRICT IN-ORDER sequence!
    for (int t_tile = start + wid * 32; t_tile < end; t_tile += 8 * 32) {
        int t_chk = t_tile + lane;
        bool keep = (t_chk < end) && (u_row[t_chk] >= thresh);
        unsigned mask = __ballot_sync(0xffffffff, keep);
        while (mask != 0) {
            int bit = __ffs(mask) - 1;
            mask &= (mask - 1);
            int t = t_tile + bit;
            local_kept++;

            const __nv_bfloat16* kp = k_base + (size_t)t * D + lane * E;
            float dot = 0.0f;
            if constexpr (E == 4) {
                uint2 kv = *reinterpret_cast<const uint2*>(kp);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 fa = __bfloat1622float2(k2[0]);
                float2 fb = __bfloat1622float2(k2[1]);
                dot = q_reg[0] * fa.x + q_reg[1] * fa.y + q_reg[2] * fb.x + q_reg[3] * fb.y;
            } else {
                uint4 kv = *reinterpret_cast<const uint4*>(kp);
                const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(k2[j]);
                    dot += q_reg[2 * j] * fk.x + q_reg[2 * j + 1] * fk.y;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

            float m_new = fmaxf(m_max, dot);
            float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_sum = l_sum * alpha + p;

            const __nv_bfloat16* vp = v_base + (size_t)t * D + lane * E;
            if constexpr (E == 4) {
                uint2 vv = *reinterpret_cast<const uint2*>(vp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                float2 va = __bfloat1622float2(v2[0]);
                float2 vb = __bfloat1622float2(v2[1]);
                o_reg[0] = o_reg[0] * alpha + p * va.x;
                o_reg[1] = o_reg[1] * alpha + p * va.y;
                o_reg[2] = o_reg[2] * alpha + p * vb.x;
                o_reg[3] = o_reg[3] * alpha + p * vb.y;
            } else {
                uint4 vv = *reinterpret_cast<const uint4*>(vp);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fv = __bfloat1622float2(v2[j]);
                    o_reg[2 * j]     = o_reg[2 * j] * alpha + p * fv.x;
                    o_reg[2 * j + 1] = o_reg[2 * j + 1] * alpha + p * fv.y;
                }
            }
            m_max = m_new;
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][D];
    __shared__ int sm_k[8];
    if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; sm_k[wid] = local_kept; }
    #pragma unroll
    for (int j = 0; j < E; ++j) sm_o[wid][lane * E + j] = o_reg[j];
    __syncthreads();

    if (wid == 0) {
        float g_max = -1e30f;
        int tot_k = 0;
        for (int w = 0; w < 8; ++w) { g_max = fmaxf(g_max, sm_m[w]); tot_k += sm_k[w]; }
        float g_l = 0.0f;
        float go[E];
        #pragma unroll
        for (int j = 0; j < E; ++j) go[j] = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float sc = (sm_l[w] > 0.0f) ? expf(sm_m[w] - g_max) : 0.0f;
            g_l += sm_l[w] * sc;
            #pragma unroll
            for (int j = 0; j < E; ++j) go[j] += sm_o[w][lane * E + j] * sc;
        }
        if (lane == 0) {
            part_m[part_idx] = g_max;
            part_l[part_idx] = g_l;
            atomicAdd(kept_cnt + hq, tot_k);
        }
        float* op = part_o + part_idx * D + lane * E;
        #pragma unroll
        for (int j = 0; j < E; ++j) op[j] = go[j];
    }
}

// Stage 2B: Merge Split-S partial results across num_splits CTAs (1 CTA per head H_q)
template <int D>
__global__ void zipcert_attn_reduce_splitS_kernel(
    const float* __restrict__ part_m, // [H_q, num_splits]
    const float* __restrict__ part_l, // [H_q, num_splits]
    const float* __restrict__ part_o, // [H_q, num_splits, D]
    float* __restrict__ out,          // [H_q, D]
    int num_splits
) {
    int hq = blockIdx.x;
    int d = threadIdx.x; // D threads (128 or 256)
    const float* pm = part_m + (size_t)hq * num_splits;
    const float* pl = part_l + (size_t)hq * num_splits;

    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (pl[s] > 0.0f) g_max = fmaxf(g_max, pm[s]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float lv = pl[s];
        if (lv > 0.0f) {
            float sc = expf(pm[s] - g_max);
            g_l += lv * sc;
            g_o += part_o[((size_t)hq * num_splits + s) * D + d] * sc;
        }
    }
    out[(size_t)hq * D + d] = g_o / fmaxf(g_l, 1e-30f);
}

// ============================================================================
// PyTorch C++ Bindings
// ============================================================================

std::vector<torch::Tensor> lmhead_stage1_p0_batched(
    torch::Tensor W_p0, torch::Tensor S, torch::Tensor R_p0, torch::Tensor X, torch::Tensor X_norm
) {
    int V = W_p0.size(0), B = X.size(0), K = X.size(1);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto s_hat = torch::empty({B, V}, opts);
    auto lower = torch::empty({B, V}, opts);
    auto upper = torch::empty({B, V}, opts);
    int warps_per_cta = 8;
    int blocks = (V + warps_per_cta - 1) / warps_per_cta;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto b_tag) {
        constexpr int BT = decltype(b_tag)::value;
        zipcert_lmhead_stage1_p0_batched_kernel<BT><<<blocks, warps_per_cta * 32, 0, stream>>>(
            W_p0.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(S.data_ptr<at::BFloat16>()),
            R_p0.data_ptr<float>(), X.data_ptr<float>(), X_norm.data_ptr<float>(),
            s_hat.data_ptr<float>(), lower.data_ptr<float>(), upper.data_ptr<float>(), B, V, K
        );
    };
    if (B == 1) launch(std::integral_constant<int, 1>{});
    else if (B <= 4) launch(std::integral_constant<int, 4>{});
    else if (B <= 8) launch(std::integral_constant<int, 8>{});
    else if (B <= 16) launch(std::integral_constant<int, 16>{});
    else TORCH_CHECK(false, "B > 16 not templated");
    return {s_hat, lower, upper};
}

std::vector<torch::Tensor> lmhead_stage1_p01_batched(
    torch::Tensor W_p0, torch::Tensor W_p1, torch::Tensor S, torch::Tensor R_p01, torch::Tensor X, torch::Tensor X_norm
) {
    int V = W_p0.size(0), B = X.size(0), K = X.size(1);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto s_hat = torch::empty({B, V}, opts);
    auto lower = torch::empty({B, V}, opts);
    auto upper = torch::empty({B, V}, opts);
    int warps_per_cta = 8;
    int blocks = (V + warps_per_cta - 1) / warps_per_cta;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto b_tag) {
        constexpr int BT = decltype(b_tag)::value;
        zipcert_lmhead_stage1_p01_batched_kernel<BT><<<blocks, warps_per_cta * 32, 0, stream>>>(
            W_p0.data_ptr<uint8_t>(), W_p1.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(S.data_ptr<at::BFloat16>()),
            R_p01.data_ptr<float>(), X.data_ptr<float>(), X_norm.data_ptr<float>(),
            s_hat.data_ptr<float>(), lower.data_ptr<float>(), upper.data_ptr<float>(), B, V, K
        );
    };
    if (B == 1) launch(std::integral_constant<int, 1>{});
    else if (B <= 4) launch(std::integral_constant<int, 4>{});
    else if (B <= 8) launch(std::integral_constant<int, 8>{});
    else if (B <= 16) launch(std::integral_constant<int, 16>{});
    else TORCH_CHECK(false, "B > 16 not templated");
    return {s_hat, lower, upper};
}

std::vector<torch::Tensor> lmhead_stage1_p01_dp4a_batched(
    torch::Tensor W_p0, torch::Tensor W_p1, torch::Tensor S,
    torch::Tensor R_p01, torch::Tensor W01_norm,
    torch::Tensor X_qhi, torch::Tensor X_qlo,
    torch::Tensor S_xhi, torch::Tensor S_xlo,
    torch::Tensor X_norm, torch::Tensor R_x
) {
    int V = W_p0.size(0), B = X_qhi.size(0), K = X_qhi.size(1);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(X_qhi.device());
    auto s_hat = torch::empty({B, V}, opts);
    auto lower = torch::empty({B, V}, opts);
    auto upper = torch::empty({B, V}, opts);
    int warps_per_cta = 8;
    int blocks = (V + warps_per_cta - 1) / warps_per_cta;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto b_tag) {
        constexpr int BT = decltype(b_tag)::value;
        zipcert_lmhead_stage1_p01_dp4a_batched_kernel<BT><<<blocks, warps_per_cta * 32, 0, stream>>>(
            W_p0.data_ptr<uint8_t>(), W_p1.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(S.data_ptr<at::BFloat16>()),
            R_p01.data_ptr<float>(), W01_norm.data_ptr<float>(),
            X_qhi.data_ptr<int8_t>(), X_qlo.data_ptr<int8_t>(),
            S_xhi.data_ptr<float>(), S_xlo.data_ptr<float>(),
            X_norm.data_ptr<float>(), R_x.data_ptr<float>(),
            s_hat.data_ptr<float>(), lower.data_ptr<float>(), upper.data_ptr<float>(), B, V, K
        );
    };
    if (B == 1) launch(std::integral_constant<int, 1>{});
    else if (B <= 4) launch(std::integral_constant<int, 4>{});
    else if (B <= 8) launch(std::integral_constant<int, 8>{});
    else if (B <= 16) launch(std::integral_constant<int, 16>{});
    else TORCH_CHECK(false, "B > 16 not templated");
    return {s_hat, lower, upper};
}

// Zero-sync E2E Batched Direct Stage-2 Verify (for P0-only or P01-only given threshold tensor [B])
std::vector<torch::Tensor> lmhead_compact_and_verify_batched(
    torch::Tensor W_bf16, torch::Tensor X_bf16, torch::Tensor upper, torch::Tensor thresh, int max_cap
) {
    int V = W_bf16.size(0), K = W_bf16.size(1), B = X_bf16.size(0);
    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(W_bf16.device());
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(W_bf16.device());
    auto surv_b = torch::empty({max_cap}, iopts);
    auto surv_v = torch::empty({max_cap}, iopts);
    auto total_cnt = torch::zeros({1}, iopts);
    auto batch_cnt = torch::zeros({B}, iopts);
    auto exact_logits = torch::empty({max_cap}, fopts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 g_cmp((V + 255) / 256, B);
    zipcert_lmhead_compact_batched_kernel<<<g_cmp, 256, 0, stream>>>(
        upper.data_ptr<float>(), thresh.data_ptr<float>(),
        surv_b.data_ptr<int32_t>(), surv_v.data_ptr<int32_t>(),
        total_cnt.data_ptr<int32_t>(), batch_cnt.data_ptr<int32_t>(), B, V, max_cap
    );
    // Persistent zero-sync launch: 256 CTAs (2048 warps)
    zipcert_lmhead_verify_bf16_pairs_kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(X_bf16.data_ptr<at::BFloat16>()),
        surv_b.data_ptr<int32_t>(), surv_v.data_ptr<int32_t>(),
        total_cnt.data_ptr<int32_t>(), exact_logits.data_ptr<float>(), K, max_cap
    );
    return {surv_b, surv_v, exact_logits, total_cnt, batch_cnt};
}

// Zero-Sync 2-Stage Progressive P0 -> P1 -> BF16 Batched Pipeline (for Top-1 or given tau0 [B] + optional tau1_init [B])!
std::vector<torch::Tensor> lmhead_progressive_p0_p1_bf16_batched(
    torch::Tensor W_p0, torch::Tensor W_p1, torch::Tensor S,
    torch::Tensor R_p0, torch::Tensor R_p01,
    torch::Tensor W_bf16, torch::Tensor X_f32, torch::Tensor X_bf16, torch::Tensor X_norm,
    torch::Tensor tau_p0_override, // empty tensor -> auto max(lower_p0) on GPU (Top-1 zero-sync!); else [B] fp32
    torch::Tensor tau_p1_override, // empty tensor -> auto max(lower_p01) on GPU; else [B] fp32
    int max_cap_p0, int max_cap_p1
) {
    int V = W_p0.size(0), B = X_f32.size(0), K = X_f32.size(1);
    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(W_p0.device());
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(W_p0.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // Stage 1: Plane 0 (4-bit, 0.516 B/e)
    auto s1 = lmhead_stage1_p0_batched(W_p0, S, R_p0, X_f32, X_norm);
    auto s_hat0 = s1[0], lower0 = s1[1], upper0 = s1[2];

    torch::Tensor tau0;
    if (tau_p0_override.numel() == B) {
        tau0 = tau_p0_override;
    } else {
        // DoSA-style 1-row exact BF16 seed on argmax(s_hat0) -> cuts P0 interval margin in HALF (2d -> 1d), 0 CPU sync!
        tau0 = torch::full({B}, -1e30f, fopts);
        dim3 g_max(256, B);
        zipcert_lmhead_reduce_max_lower_kernel<<<g_max, 256, 0, stream>>>(
            lower0.data_ptr<float>(), tau0.data_ptr<float>(), B, V
        );
        auto seed_v = std::get<1>(s_hat0.max(/*dim=*/1)); // [B] int64 on GPU, 0 sync!
        int seed_blocks = (B + 7) / 8;
        zipcert_lmhead_seed_top1_bf16_kernel<<<seed_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(X_bf16.data_ptr<at::BFloat16>()),
            seed_v.data_ptr<int64_t>(), tau0.data_ptr<float>(), B, K
        );
    }

    // Compact P0 survivors
    auto surv0_b = torch::empty({max_cap_p0}, iopts);
    auto surv0_v = torch::empty({max_cap_p0}, iopts);
    auto cnt0 = torch::zeros({1}, iopts);
    auto bcnt0 = torch::zeros({B}, iopts);
    dim3 g_cmp((V + 255) / 256, B);
    zipcert_lmhead_compact_batched_kernel<<<g_cmp, 256, 0, stream>>>(
        upper0.data_ptr<float>(), tau0.data_ptr<float>(),
        surv0_b.data_ptr<int32_t>(), surv0_v.data_ptr<int32_t>(),
        cnt0.data_ptr<int32_t>(), bcnt0.data_ptr<int32_t>(), B, V, max_cap_p0
    );

    // Stage 1.5: Refine ONLY P0 survivors using W_p1 (0.5 B/e), ZERO CPU sync!
    auto out_s01 = torch::empty({max_cap_p0}, fopts);
    auto out_l01 = torch::empty({max_cap_p0}, fopts);
    auto out_u01 = torch::empty({max_cap_p0}, fopts);
    zipcert_lmhead_progressive_p1_pairs_kernel<<<256, 256, 0, stream>>>(
        W_p1.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(S.data_ptr<at::BFloat16>()),
        R_p01.data_ptr<float>(), X_f32.data_ptr<float>(), X_norm.data_ptr<float>(),
        s_hat0.data_ptr<float>(),
        surv0_b.data_ptr<int32_t>(), surv0_v.data_ptr<int32_t>(), cnt0.data_ptr<int32_t>(),
        out_s01.data_ptr<float>(), out_l01.data_ptr<float>(), out_u01.data_ptr<float>(),
        V, K, max_cap_p0
    );

    torch::Tensor tau1;
    if (tau_p1_override.numel() == B) {
        tau1 = tau_p1_override;
    } else {
        tau1 = tau0.clone(); // at least as tight as exact seed!
        zipcert_lmhead_pairs_max_lower_kernel<<<128, 256, 0, stream>>>(
            surv0_b.data_ptr<int32_t>(), out_l01.data_ptr<float>(), cnt0.data_ptr<int32_t>(),
            tau1.data_ptr<float>(), max_cap_p0
        );
    }

    // Compact P01 survivors -> Stage 2 Exact BF16 Verify (0-sync, distinct max_cap_p0 & max_cap_p1!)
    auto surv1_b = torch::empty({max_cap_p1}, iopts);
    auto surv1_v = torch::empty({max_cap_p1}, iopts);
    auto cnt1 = torch::zeros({1}, iopts);
    auto bcnt1 = torch::zeros({B}, iopts);
    zipcert_lmhead_compact_p1_pairs_kernel<<<128, 256, 0, stream>>>(
        surv0_b.data_ptr<int32_t>(), surv0_v.data_ptr<int32_t>(),
        out_u01.data_ptr<float>(), tau1.data_ptr<float>(), cnt0.data_ptr<int32_t>(),
        surv1_b.data_ptr<int32_t>(), surv1_v.data_ptr<int32_t>(),
        cnt1.data_ptr<int32_t>(), bcnt1.data_ptr<int32_t>(), max_cap_p0, max_cap_p1
    );

    auto exact_logits = torch::empty({max_cap_p1}, fopts);
    zipcert_lmhead_verify_bf16_pairs_kernel<<<128, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(X_bf16.data_ptr<at::BFloat16>()),
        surv1_b.data_ptr<int32_t>(), surv1_v.data_ptr<int32_t>(),
        cnt1.data_ptr<int32_t>(), exact_logits.data_ptr<float>(), K, max_cap_p1
    );

    return {surv1_b, surv1_v, exact_logits, cnt0, cnt1, bcnt0, bcnt1, s_hat0, lower0, upper0};
}

// Standalone Progressive P1 Refine + Verify given arbitrary tau0 & tau1 (for Top-10, Top-50, Top-p!)
std::vector<torch::Tensor> lmhead_refine_and_verify_from_p0(
    torch::Tensor W_p1, torch::Tensor S, torch::Tensor R_p01,
    torch::Tensor W_bf16, torch::Tensor X_f32, torch::Tensor X_bf16, torch::Tensor X_norm,
    torch::Tensor s_hat0, torch::Tensor upper0,
    torch::Tensor tau0, torch::Tensor tau1_opt,
    int max_cap_p0, int max_cap_p1
) {
    int V = W_p1.size(0), B = X_f32.size(0), K = X_f32.size(1);
    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(W_p1.device());
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(W_p1.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto surv0_b = torch::empty({max_cap_p0}, iopts);
    auto surv0_v = torch::empty({max_cap_p0}, iopts);
    auto cnt0 = torch::zeros({1}, iopts);
    auto bcnt0 = torch::zeros({B}, iopts);
    dim3 g_cmp((V + 255) / 256, B);
    zipcert_lmhead_compact_batched_kernel<<<g_cmp, 256, 0, stream>>>(
        upper0.data_ptr<float>(), tau0.data_ptr<float>(),
        surv0_b.data_ptr<int32_t>(), surv0_v.data_ptr<int32_t>(),
        cnt0.data_ptr<int32_t>(), bcnt0.data_ptr<int32_t>(), B, V, max_cap_p0
    );

    auto out_s01 = torch::empty({max_cap_p0}, fopts);
    auto out_l01 = torch::empty({max_cap_p0}, fopts);
    auto out_u01 = torch::empty({max_cap_p0}, fopts);
    zipcert_lmhead_progressive_p1_pairs_kernel<<<256, 256, 0, stream>>>(
        W_p1.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(S.data_ptr<at::BFloat16>()),
        R_p01.data_ptr<float>(), X_f32.data_ptr<float>(), X_norm.data_ptr<float>(),
        s_hat0.data_ptr<float>(),
        surv0_b.data_ptr<int32_t>(), surv0_v.data_ptr<int32_t>(), cnt0.data_ptr<int32_t>(),
        out_s01.data_ptr<float>(), out_l01.data_ptr<float>(), out_u01.data_ptr<float>(),
        V, K, max_cap_p0
    );

    torch::Tensor tau1 = (tau1_opt.numel() == B) ? tau1_opt : tau0.clone();
    if (tau1_opt.numel() != B) {
        zipcert_lmhead_pairs_max_lower_kernel<<<128, 256, 0, stream>>>(
            surv0_b.data_ptr<int32_t>(), out_l01.data_ptr<float>(), cnt0.data_ptr<int32_t>(),
            tau1.data_ptr<float>(), max_cap_p0
        );
    }

    auto surv1_b = torch::empty({max_cap_p1}, iopts);
    auto surv1_v = torch::empty({max_cap_p1}, iopts);
    auto cnt1 = torch::zeros({1}, iopts);
    auto bcnt1 = torch::zeros({B}, iopts);
    zipcert_lmhead_compact_p1_pairs_kernel<<<128, 256, 0, stream>>>(
        surv0_b.data_ptr<int32_t>(), surv0_v.data_ptr<int32_t>(),
        out_u01.data_ptr<float>(), tau1.data_ptr<float>(), cnt0.data_ptr<int32_t>(),
        surv1_b.data_ptr<int32_t>(), surv1_v.data_ptr<int32_t>(),
        cnt1.data_ptr<int32_t>(), bcnt1.data_ptr<int32_t>(), max_cap_p0, max_cap_p1
    );

    auto exact_logits = torch::empty({max_cap_p1}, fopts);
    zipcert_lmhead_verify_bf16_pairs_kernel<<<128, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(X_bf16.data_ptr<at::BFloat16>()),
        surv1_b.data_ptr<int32_t>(), surv1_v.data_ptr<int32_t>(),
        cnt1.data_ptr<int32_t>(), exact_logits.data_ptr<float>(), K, max_cap_p1
    );
    return {surv1_b, surv1_v, exact_logits, cnt0, cnt1, bcnt0, bcnt1, surv0_b, surv0_v, out_l01, out_u01};
}

// --- ZipCert-Attn Bindings ---
std::vector<torch::Tensor> attn_stage1_gqa_p0(
    torch::Tensor K_p0, torch::Tensor S_k, torch::Tensor R_k, torch::Tensor Q, torch::Tensor Q_norm
) {
    int H_q = Q.size(0), D = Q.size(1);
    int H_kv = K_p0.size(0), S = K_p0.size(1);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
    auto lower = torch::empty({H_q, S}, opts);
    auto upper = torch::empty({H_q, S}, opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (D == 128) {
        dim3 grid((S + 15) / 16, H_kv);
        zipcert_attn_stage1_gqa_p0_kernel<128><<<grid, 256, 0, stream>>>(
            K_p0.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(S_k.data_ptr<at::BFloat16>()),
            R_k.data_ptr<float>(), Q.data_ptr<float>(), Q_norm.data_ptr<float>(),
            lower.data_ptr<float>(), upper.data_ptr<float>(), H_q, H_kv, S
        );
    } else if (D == 256) {
        dim3 grid((S + 7) / 8, H_kv);
        zipcert_attn_stage1_gqa_p0_kernel<256><<<grid, 256, 0, stream>>>(
            K_p0.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(S_k.data_ptr<at::BFloat16>()),
            R_k.data_ptr<float>(), Q.data_ptr<float>(), Q_norm.data_ptr<float>(),
            lower.data_ptr<float>(), upper.data_ptr<float>(), H_q, H_kv, S
        );
    } else TORCH_CHECK(false, "Unsupported head_dim D");
    return {lower, upper};
}

std::vector<torch::Tensor> attn_stage1_gqa_p01(
    torch::Tensor K_p0, torch::Tensor K_p1, torch::Tensor S_k, torch::Tensor R_k, torch::Tensor Q, torch::Tensor Q_norm
) {
    int H_q = Q.size(0), D = Q.size(1);
    int H_kv = K_p0.size(0), S = K_p0.size(1);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
    auto lower = torch::empty({H_q, S}, opts);
    auto upper = torch::empty({H_q, S}, opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (D == 128) {
        dim3 grid((S + 15) / 16, H_kv);
        zipcert_attn_stage1_gqa_p01_kernel<128><<<grid, 256, 0, stream>>>(
            K_p0.data_ptr<uint8_t>(), K_p1.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(S_k.data_ptr<at::BFloat16>()),
            R_k.data_ptr<float>(), Q.data_ptr<float>(), Q_norm.data_ptr<float>(),
            lower.data_ptr<float>(), upper.data_ptr<float>(), H_q, H_kv, S
        );
    } else if (D == 256) {
        dim3 grid((S + 7) / 8, H_kv);
        zipcert_attn_stage1_gqa_p01_kernel<256><<<grid, 256, 0, stream>>>(
            K_p0.data_ptr<uint8_t>(), K_p1.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(S_k.data_ptr<at::BFloat16>()),
            R_k.data_ptr<float>(), Q.data_ptr<float>(), Q_norm.data_ptr<float>(),
            lower.data_ptr<float>(), upper.data_ptr<float>(), H_q, H_kv, S
        );
    } else TORCH_CHECK(false, "Unsupported head_dim D");
    return {lower, upper};
}

std::vector<torch::Tensor> attn_stage2_splitS_dense(
    torch::Tensor Q_bf16, torch::Tensor K_bf16, torch::Tensor V_bf16, float inv_sqrt_d, int num_splits
) {
    int H_q = Q_bf16.size(0), D = Q_bf16.size(1);
    int H_kv = K_bf16.size(0), S = K_bf16.size(1);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(Q_bf16.device());
    auto part_m = torch::empty({H_q, num_splits}, fopts);
    auto part_l = torch::empty({H_q, num_splits}, fopts);
    auto part_o = torch::empty({H_q, num_splits, D}, fopts);
    auto out = torch::empty({H_q, D}, fopts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(num_splits, H_q);
    if (D == 128) {
        zipcert_attn_stage2_splitS_kernel<128, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(K_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(V_bf16.data_ptr<at::BFloat16>()),
            nullptr, nullptr, inv_sqrt_d,
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(),
            H_q, H_kv, S, num_splits
        );
        zipcert_attn_reduce_splitS_kernel<128><<<H_q, 128, 0, stream>>>(
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(), out.data_ptr<float>(), num_splits
        );
    } else if (D == 256) {
        zipcert_attn_stage2_splitS_kernel<256, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(K_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(V_bf16.data_ptr<at::BFloat16>()),
            nullptr, nullptr, inv_sqrt_d,
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(),
            H_q, H_kv, S, num_splits
        );
        zipcert_attn_reduce_splitS_kernel<256><<<H_q, 256, 0, stream>>>(
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(), out.data_ptr<float>(), num_splits
        );
    } else TORCH_CHECK(false, "Unsupported D");
    return {out};
}

// Zero-Sync GPU Compaction + Multi-CTA Split-S Sparse BF16 FlashDecoding!
std::vector<torch::Tensor> attn_compact_and_stage2_splitS_sparse(
    torch::Tensor Q_bf16, torch::Tensor K_bf16, torch::Tensor V_bf16,
    torch::Tensor upper, torch::Tensor head_thresh,
    float inv_sqrt_d, int num_splits
) {
    int H_q = Q_bf16.size(0), D = Q_bf16.size(1);
    int H_kv = K_bf16.size(0), S = K_bf16.size(1);
    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(Q_bf16.device());
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(Q_bf16.device());
    auto surv_ids = torch::empty({H_q, S}, iopts);
    auto surv_cnt = torch::zeros({H_q}, iopts);
    auto part_m = torch::empty({H_q, num_splits}, fopts);
    auto part_l = torch::empty({H_q, num_splits}, fopts);
    auto part_o = torch::empty({H_q, num_splits, D}, fopts);
    auto out = torch::empty({H_q, D}, fopts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 g_cmp((S + 255) / 256, H_q);
    zipcert_attn_compact_kernel<<<g_cmp, 256, 0, stream>>>(
        upper.data_ptr<float>(), head_thresh.data_ptr<float>(),
        surv_ids.data_ptr<int32_t>(), surv_cnt.data_ptr<int32_t>(), S
    );

    dim3 g_s2(num_splits, H_q);
    if (D == 128) {
        zipcert_attn_stage2_splitS_kernel<128, true><<<g_s2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(K_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(V_bf16.data_ptr<at::BFloat16>()),
            surv_ids.data_ptr<int32_t>(), surv_cnt.data_ptr<int32_t>(), inv_sqrt_d,
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(),
            H_q, H_kv, S, num_splits
        );
        zipcert_attn_reduce_splitS_kernel<128><<<H_q, 128, 0, stream>>>(
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(), out.data_ptr<float>(), num_splits
        );
    } else if (D == 256) {
        zipcert_attn_stage2_splitS_kernel<256, true><<<g_s2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(K_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(V_bf16.data_ptr<at::BFloat16>()),
            surv_ids.data_ptr<int32_t>(), surv_cnt.data_ptr<int32_t>(), inv_sqrt_d,
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(),
            H_q, H_kv, S, num_splits
        );
        zipcert_attn_reduce_splitS_kernel<256><<<H_q, 256, 0, stream>>>(
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(), out.data_ptr<float>(), num_splits
        );
    } else TORCH_CHECK(false, "Unsupported D");
    return {out, surv_cnt, surv_ids};
}

torch::Tensor attn_topk_thresh(torch::Tensor lower, int K_top) {
    int H_q = lower.size(0), S = lower.size(1);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(lower.device());
    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(lower.device());
    auto d_max = torch::full({H_q}, -1e30f, fopts);
    auto d_hist = torch::zeros({H_q, 257}, iopts);
    auto thresh = torch::empty({H_q}, fopts);
    int num_splits = std::max(1, std::min(64, (S + 2047) / 2048));
    dim3 grid(num_splits, H_q);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    zipcert_attn_max_lower_split_kernel<<<grid, 256, 0, stream>>>(
        lower.data_ptr<float>(), d_max.data_ptr<float>(), S, num_splits
    );
    zipcert_attn_topk_hist_split_kernel<<<grid, 256, 0, stream>>>(
        lower.data_ptr<float>(), d_max.data_ptr<float>(), d_hist.data_ptr<int32_t>(), S, num_splits
    );
    zipcert_attn_topk_hist_finish_kernel<<<H_q, 1, 0, stream>>>(
        d_max.data_ptr<float>(), d_hist.data_ptr<int32_t>(), K_top, thresh.data_ptr<float>()
    );
    return thresh;
}

std::vector<torch::Tensor> attn_stage2_gqa_dense_splitS(
    torch::Tensor Q_bf16, torch::Tensor K_bf16, torch::Tensor V_bf16, float inv_sqrt_d, int num_splits
) {
    int H_q = Q_bf16.size(0), D = Q_bf16.size(1);
    int H_kv = K_bf16.size(0), S = K_bf16.size(1);
    int gqa = H_q / H_kv;
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(Q_bf16.device());
    auto part_m = torch::empty({H_q, num_splits}, fopts);
    auto part_l = torch::empty({H_q, num_splits}, fopts);
    auto part_o = torch::empty({H_q, num_splits, D}, fopts);
    auto out = torch::empty({H_q, D}, fopts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(num_splits, H_kv);
    auto dispatch_gqa = [&](auto d_tag) {
        constexpr int DT = decltype(d_tag)::value;
        int nthreads = (DT == 256) ? 128 : 256;
        auto run = [&](auto g_tag) {
            constexpr int GT = decltype(g_tag)::value;
            zipcert_attn_stage2_gqa_dense_splitS_kernel<DT, GT><<<grid, nthreads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_bf16.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(K_bf16.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(V_bf16.data_ptr<at::BFloat16>()),
                inv_sqrt_d, part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(),
                H_q, H_kv, S, num_splits
            );
        };
        if (gqa == 1) run(std::integral_constant<int, 1>{});
        else if (gqa == 2) run(std::integral_constant<int, 2>{});
        else if (gqa == 4) run(std::integral_constant<int, 4>{});
        else if (gqa == 6) run(std::integral_constant<int, 6>{});
        else if (gqa == 7) run(std::integral_constant<int, 7>{});
        else if (gqa == 8) run(std::integral_constant<int, 8>{});
        else TORCH_CHECK(false, "Unsupported GQA group size");
        zipcert_attn_reduce_splitS_kernel<DT><<<H_q, DT, 0, stream>>>(
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(), out.data_ptr<float>(), num_splits
        );
    };
    if (D == 128) dispatch_gqa(std::integral_constant<int, 128>{});
    else if (D == 256) dispatch_gqa(std::integral_constant<int, 256>{});
    else TORCH_CHECK(false, "Unsupported D");
    return {out};
}

torch::Tensor attn_eps_softmax_thresh(torch::Tensor lower, torch::Tensor upper, float eps) {
    int H_q = lower.size(0), S = lower.size(1);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(lower.device());
    auto d_max = torch::full({H_q}, -1e30f, fopts);
    auto d_zlb = torch::zeros({H_q}, fopts);
    auto d_bins = torch::zeros({H_q, 129}, fopts);
    auto thresh = torch::empty({H_q}, fopts);
    int num_splits = std::max(1, std::min(64, (S + 2047) / 2048));
    dim3 grid(num_splits, H_q);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    zipcert_attn_max_lower_split_kernel<<<grid, 256, 0, stream>>>(
        lower.data_ptr<float>(), d_max.data_ptr<float>(), S, num_splits
    );
    zipcert_attn_eps_hist_split_kernel<<<grid, 256, 0, stream>>>(
        lower.data_ptr<float>(), upper.data_ptr<float>(), d_max.data_ptr<float>(),
        d_zlb.data_ptr<float>(), d_bins.data_ptr<float>(), S, num_splits
    );
    zipcert_attn_eps_hist_finish_kernel<<<H_q, 1, 0, stream>>>(
        d_max.data_ptr<float>(), d_zlb.data_ptr<float>(), d_bins.data_ptr<float>(), eps, thresh.data_ptr<float>()
    );
    return thresh;
}

std::vector<torch::Tensor> attn_stage2_splitS_inorder_masked(
    torch::Tensor Q_bf16, torch::Tensor K_bf16, torch::Tensor V_bf16,
    torch::Tensor upper, torch::Tensor head_thresh, float inv_sqrt_d, int num_splits
) {
    int H_q = Q_bf16.size(0), D = Q_bf16.size(1);
    int H_kv = K_bf16.size(0), S = K_bf16.size(1);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(Q_bf16.device());
    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(Q_bf16.device());
    auto part_m = torch::empty({H_q, num_splits}, fopts);
    auto part_l = torch::empty({H_q, num_splits}, fopts);
    auto part_o = torch::empty({H_q, num_splits, D}, fopts);
    auto out = torch::empty({H_q, D}, fopts);
    auto kept = torch::zeros({H_q}, iopts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 g_s2(num_splits, H_q);
    if (D == 128) {
        zipcert_attn_stage2_splitS_inorder_masked_kernel<128><<<g_s2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(K_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(V_bf16.data_ptr<at::BFloat16>()),
            upper.data_ptr<float>(), head_thresh.data_ptr<float>(), inv_sqrt_d,
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(),
            kept.data_ptr<int32_t>(), H_q, H_kv, S, num_splits
        );
        zipcert_attn_reduce_splitS_kernel<128><<<H_q, 128, 0, stream>>>(
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(), out.data_ptr<float>(), num_splits
        );
    } else if (D == 256) {
        zipcert_attn_stage2_splitS_inorder_masked_kernel<256><<<g_s2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(K_bf16.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(V_bf16.data_ptr<at::BFloat16>()),
            upper.data_ptr<float>(), head_thresh.data_ptr<float>(), inv_sqrt_d,
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(),
            kept.data_ptr<int32_t>(), H_q, H_kv, S, num_splits
        );
        zipcert_attn_reduce_splitS_kernel<256><<<H_q, 256, 0, stream>>>(
            part_m.data_ptr<float>(), part_l.data_ptr<float>(), part_o.data_ptr<float>(), out.data_ptr<float>(), num_splits
        );
    } else TORCH_CHECK(false, "Unsupported D");
    return {out, kept};
}

// ============================================================================
// PART 3: Single-Copy CertLOD-ZipFloat (0 W_bf16 duplicate, 0 W_p1, <16 b/w VRAM!)
//   - Stage 1: Fused P0 4-bit scan -> writes ONLY L2-hot upper_out[B, V] + GPU atomicMax
//              of (s_hat, v) seed & lower-bound tau[B] (0 s_hat/lower HBM traffic, 0 argmax!)
//   - Stage 2: Exact OS-ZipFloat seed verify on B rows -> tightens tau[B] (~2 us)
//   - Stage 3: Warp-ballot compaction from L2-hot upper_out -> (surv_b, surv_v, d_n_surv)
//   - Stage 4: Direct single-row OS-ZipFloat decode & exact BF16 dot on survivors +
//              GPU uint64 atomicMax argmax with deterministic smallest-v tie-breaking!
// ============================================================================

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -static_cast<int32_t>(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    uint32_t mask = ((o >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(o ^ mask);
}

// Pack (score, v) into uint64 so atomicMax picks largest score and, on ties, smallest v!
__device__ __forceinline__ uint64_t pack_score_vid(float score, int v) {
    uint64_t hi = static_cast<uint64_t>(float_to_ordered_u32(score));
    uint64_t lo = static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(v));
    return (hi << 32) | lo;
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
    } while (assumed != old);
}

// Exact single-row OS-ZipFloat dot product with BF16 activation row (1 warp per row, K % blk == 0).
__device__ __forceinline__ float zf_row_dot_bf16_warp(
    int v, int K, int blk,
    const uint8_t* __restrict__ p8,
    const uint8_t* __restrict__ ec,
    const uint8_t* __restrict__ lut,
    const int32_t* __restrict__ eo,
    const uint8_t* __restrict__ esc,
    const __nv_bfloat16* __restrict__ x_row,
    int lane
) {
    const int nb_per_row = K / blk;
    const int plane = blk >> 3;
    const int bid0 = v * nb_per_row;
    float acc = 0.0f;

    for (int b = 0; b < nb_per_row; ++b) {
        const int bid = bid0 + b;
        const uint8_t* p8_b = p8 + static_cast<size_t>(bid) * blk;
        const uint8_t* ec0_b = ec + static_cast<size_t>(bid) * (3 * plane);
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
            uint32_t em = m0 & m1 & m2;
            int my_esc = esc_run;
            if (__any_sync(0xFFFFFFFFu, em != 0u)) {
                int ecnt = __popc(em);
                int pref = ecnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int val = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                    if (lane >= off) pref += val;
                }
                my_esc = esc_run + (pref - ecnt);
                esc_run += __shfl_sync(0xFFFFFFFFu, pref, 31);
            }
            if (p < plane) {
                int k0 = b * blk + (p << 3);
                uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p8_b + (p << 3)));
                uint4 xv = *reinterpret_cast<const uint4*>(x_row + k0);
                const __nv_bfloat16* x8 = reinterpret_cast<const __nv_bfloat16*>(&xv);
                auto dec_mul = [&](uint32_t sm, int j) -> float {
                    uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                    uint32_t ex = __byte_perm(lut0, lut1, c) & 0xFFu;
                    if (em & (1u << j)) ex = static_cast<uint32_t>(__ldcs(&esc_b[my_esc++]));
                    uint16_t bf_u16 = static_cast<uint16_t>(((sm & 0x80u) << 8) | ((ex & 0xFFu) << 7) | (sm & 0x7Fu));
                    __nv_bfloat16 wb = *reinterpret_cast<const __nv_bfloat16*>(&bf_u16);
                    return __bfloat162float(wb) * __bfloat162float(x8[j]);
                };
                acc += dec_mul((p8v.x >>  0) & 0xFFu, 0) + dec_mul((p8v.x >>  8) & 0xFFu, 1)
                     + dec_mul((p8v.x >> 16) & 0xFFu, 2) + dec_mul((p8v.x >> 24) & 0xFFu, 3)
                     + dec_mul((p8v.y >>  0) & 0xFFu, 4) + dec_mul((p8v.y >>  8) & 0xFFu, 5)
                     + dec_mul((p8v.y >> 16) & 0xFFu, 6) + dec_mul((p8v.y >> 24) & 0xFFu, 7);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc;
}

template <int B_TILE>
__global__ void __launch_bounds__(256, 3) zipcert_p0_scan_fused_kernel(
    const uint8_t* __restrict__ W_p0,      // [V, K/2] uint8
    const __nv_bfloat16* __restrict__ S,   // [V, K/128] bf16
    const float* __restrict__ R_p0,        // [V] fp32
    const __nv_bfloat16* __restrict__ X,   // [B, K] bf16
    const float* __restrict__ X_norm,      // [B] fp32
    float* __restrict__ upper_out,         // [B, V] fp32 (ONLY 1 buffer, L2-resident!)
    unsigned long long* __restrict__ seed_packed, // [B] packed (s_hat, v)
    float* __restrict__ batch_tau,         // [B] max lower bound
    int B, int V, int K
) {
    __shared__ __nv_bfloat16 sm_X[B_TILE][256]; // Half the SMEM of FP32 -> 3-4 CTAs/SM!
    __shared__ unsigned long long sm_seed[B_TILE][8];
    __shared__ float sm_tau[B_TILE][8];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = blockIdx.x * 8 + wid;
    const bool valid_v = (v < V);

    const int num_blocks = K >> 7;
    const int pair_blocks = num_blocks >> 1;
    const uint8_t* w_row = valid_v ? (W_p0 + (size_t)v * (K >> 1)) : W_p0;
    const __nv_bfloat16* s_row = valid_v ? (S + (size_t)v * num_blocks) : S;

    float acc[B_TILE];
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) acc[bi] = 0.0f;

    const int half_id = lane >> 4;
    const int half_lane = lane & 15;
    const int total_u4 = B_TILE * 32; // B_TILE * 256 bf16 / 8

    for (int bp = 0; bp < pair_blocks; ++bp) {
        const int k_base = bp * 256;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int bi = idx >> 5;
            int u4_off = idx & 31;
            uint4 val = (bi < B) ? *reinterpret_cast<const uint4*>(X + (size_t)bi * K + k_base + u4_off * 8)
                                 : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_X[bi][u4_off * 8]) = val;
        }
        __syncthreads();

        if (valid_v) {
            const int b_idx = (bp << 1) + half_id;
            const float scale = 16.0f * __bfloat162float(__ldg(&s_row[b_idx]));
            const uint32_t packed4 = __ldcs(reinterpret_cast<const uint32_t*>(w_row + (size_t)bp * 128 + lane * 4));

            const uint8_t c0 = packed4 & 0xFFu;
            const uint8_t c1 = (packed4 >> 8) & 0xFFu;
            const uint8_t c2 = (packed4 >> 16) & 0xFFu;
            const uint8_t c3 = (packed4 >> 24) & 0xFFu;
            const float w0 = (float)((int)(c0 & 0xFu) - 8) * scale;
            const float w1 = (float)((int)(c0 >> 4) - 8) * scale;
            const float w2 = (float)((int)(c1 & 0xFu) - 8) * scale;
            const float w3 = (float)((int)(c1 >> 4) - 8) * scale;
            const float w4 = (float)((int)(c2 & 0xFu) - 8) * scale;
            const float w5 = (float)((int)(c2 >> 4) - 8) * scale;
            const float w6 = (float)((int)(c3 & 0xFu) - 8) * scale;
            const float w7 = (float)((int)(c3 >> 4) - 8) * scale;

            const int sm_off = half_id * 128 + half_lane * 8;
            #pragma unroll
            for (int bi = 0; bi < B_TILE; ++bi) {
                uint4 xv = *reinterpret_cast<const uint4*>(&sm_X[bi][sm_off]);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 f0 = __bfloat1622float2(x2[0]);
                float2 f1 = __bfloat1622float2(x2[1]);
                float2 f2 = __bfloat1622float2(x2[2]);
                float2 f3 = __bfloat1622float2(x2[3]);
                acc[bi] += w0 * f0.x + w1 * f0.y + w2 * f1.x + w3 * f1.y
                         + w4 * f2.x + w5 * f2.y + w6 * f3.x + w7 * f3.y;
            }
        }
        __syncthreads();
    }

    const float r_v = valid_v ? __ldg(&R_p0[v]) : 0.0f;
    #pragma unroll
    for (int bi = 0; bi < B_TILE; ++bi) {
        if (bi < B) {
            float val = acc[bi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
            if (lane == 0) {
                if (valid_v) {
                    float delta = X_norm[bi] * r_v * 1.0001f + 1e-5f;
                    upper_out[(size_t)bi * V + v] = val + delta;
                    sm_seed[bi][wid] = pack_score_vid(val, v);
                    sm_tau[bi][wid] = val - delta;
                } else {
                    sm_seed[bi][wid] = 0ULL;
                    sm_tau[bi][wid] = -1e30f;
                }
            }
        }
    }
    __syncthreads();
    // CTA-level reduction -> 1 atomic per CTA per batch item (zero contention!)
    if (wid == 0 && lane < B && lane < B_TILE) {
        unsigned long long best_s = sm_seed[lane][0];
        float best_t = sm_tau[lane][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_seed[lane][w] > best_s) best_s = sm_seed[lane][w];
            best_t = fmaxf(best_t, sm_tau[lane][w]);
        }
        atomicMax(&seed_packed[lane], best_s);
        atomic_max_f32(&batch_tau[lane], best_t);
    }
}

// Exact 2-nibble (1 byte of 4-bit P0) -> packed bf16x2 in registers (0 SMEM, 0 bank conflicts).
// Every integer in [-8, +7] is 100% exact in IEEE BF16 (lower 16 bits of FP32 are all zero).
__device__ __forceinline__ uint32_t p0_byte_to_bf16x2(uint32_t c) {
    float f_lo = static_cast<float>(static_cast<int>(c & 0xFu) - 8);
    float f_hi = static_cast<float>(static_cast<int>((c >> 4) & 0xFu) - 8);
    return __byte_perm(__float_as_uint(f_lo), __float_as_uint(f_hi), 0x7632u);
}

__device__ __forceinline__ int p0_swizzle_c8(int r, int c8) {
    return (r << 4) | (c8 ^ (r & 7));
}

// Register-Fused 4-bit P0 -> BF16 Tensor Core (mma.sync.m16n8k16) Batched Scan (2 <= B <= 16):
// Processes 256 K-elements (2 P0 blocks = EXACT 128-byte cache line per row!) per iteration ->
// 100% L2 cache-line utilization, 2x fewer __syncthreads(), 0 scale multiply inside inner K-loop!
__global__ void __launch_bounds__(256, 3) zipcert_p0_scan_tc_kernel(
    const uint8_t* __restrict__ W_p0,             // [V, K/2] uint8
    const __nv_bfloat16* __restrict__ S,          // [V, K/128] bf16
    const float* __restrict__ R_p0,               // [V] fp32
    const __nv_bfloat16* __restrict__ X,          // [B, K] bf16
    const float* __restrict__ X_norm,             // [B] fp32
    float* __restrict__ upper_out,                // [B, V] fp32
    unsigned long long* __restrict__ seed_packed, // [B]
    float* __restrict__ batch_tau,                // [B]
    int B, int V, int K
) {
    // 2 x (16 x 128 bf16) = 512 int4s = 8192 bytes (0 bank conflicts, 4+ CTAs/SM!)
    __shared__ int4 sm_X[2][256];
    __shared__ unsigned long long sm_seed[16][8];
    __shared__ float sm_tau[16][8];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2; // 0..7
    const int tid4 = lane & 3;     // 0..3

    const int v_warp = blockIdx.x * 64 + wid * 8;
    const int v_load = v_warp + groupID;
    const bool valid_load = (v_load < V);

    const int num_blocks = K >> 7;
    const int pair_blocks = num_blocks >> 1;
    const uint8_t* w_row = valid_load ? (W_p0 + static_cast<size_t>(v_load) * (K >> 1)) : W_p0;
    const __nv_bfloat16* s_row = valid_load ? (S + static_cast<size_t>(v_load) * num_blocks) : S;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int r_ld = tid >> 4;   // 0..15
    const int c8_ld = tid & 15;  // 0..15
    const int ld_r = lane & 15;
    const int ld_half = (lane >> 4) & 1;

    for (int bp = 0; bp < pair_blocks; ++bp) {
        const int k_base = bp * 256;
        // Load both 128-element X halves (16 x 256 bf16 = 512 int4s = 2 loads/thread!)
        if (r_ld < B) {
            const __nv_bfloat16* xp = X + static_cast<size_t>(r_ld) * K + k_base + c8_ld * 8;
            sm_X[0][p0_swizzle_c8(r_ld, c8_ld)] = *reinterpret_cast<const int4*>(xp);
            sm_X[1][p0_swizzle_c8(r_ld, c8_ld)] = *reinterpret_cast<const int4*>(xp + 128);
        } else {
            sm_X[0][p0_swizzle_c8(r_ld, c8_ld)] = make_int4(0, 0, 0, 0);
            sm_X[1][p0_swizzle_c8(r_ld, c8_ld)] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();

        // Issue BOTH uint4 weight loads upfront = EXACT 128-byte cache-line per row!
        const uint8_t* wb_ptr = w_row + static_cast<size_t>(bp) * 128 + tid4 * 16;
        uint4 w_u4_0 = valid_load ? __ldcs(reinterpret_cast<const uint4*>(wb_ptr))      : make_uint4(0u, 0u, 0u, 0u);
        uint4 w_u4_1 = valid_load ? __ldcs(reinterpret_cast<const uint4*>(wb_ptr + 64)) : make_uint4(0u, 0u, 0u, 0u);
        __nv_bfloat162 s2 = valid_load
            ? __ldg(reinterpret_cast<const __nv_bfloat162*>(s_row + (bp << 1)))
            : __float2bfloat162_rn(0.0f);
        float2 sf2 = __bfloat1622float2(s2);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 w_u4 = (half == 0) ? w_u4_0 : w_u4_1;
            float s_v = 16.0f * ((half == 0) ? sf2.x : sf2.y);
            float s_even = __shfl_sync(0xFFFFFFFFu, s_v, (tid4 * 2) << 2);
            float s_odd  = __shfl_sync(0xFFFFFFFFu, s_v, (tid4 * 2 + 1) << 2);

            float blk0 = 0.0f, blk1 = 0.0f, blk2 = 0.0f, blk3 = 0.0f;
            const int4* sX = sm_X[half];

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k_c8 = (ks << 1) + ld_half;
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sX[p0_swizzle_c8(ld_r, k_c8)]));
                uint32_t ra0, ra1, ra2, ra3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ra0), "=r"(ra1), "=r"(ra2), "=r"(ra3) : "r"(addr));

                const int src_lane = (groupID << 2) | (ks >> 1);
                uint32_t u_lo = (ks & 1) ? w_u4.z : w_u4.x;
                uint32_t u_hi = (ks & 1) ? w_u4.w : w_u4.y;
                u_lo = __shfl_sync(0xFFFFFFFFu, u_lo, src_lane);
                u_hi = __shfl_sync(0xFFFFFFFFu, u_hi, src_lane);
                uint32_t rb0 = p0_byte_to_bf16x2((u_lo >> (tid4 * 8)) & 0xFFu);
                uint32_t rb1 = p0_byte_to_bf16x2((u_hi >> (tid4 * 8)) & 0xFFu);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(blk0), "+f"(blk1), "+f"(blk2), "+f"(blk3)
                    : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1)
                );
            }
            acc0 += blk0 * s_even;
            acc1 += blk1 * s_odd;
            acc2 += blk2 * s_even;
            acc3 += blk3 * s_odd;
        }
        __syncthreads();
    }

    const int v_even = v_warp + tid4 * 2;
    const int v_odd  = v_even + 1;
    const float r_even = (v_even < V) ? __ldg(&R_p0[v_even]) : 0.0f;
    const float r_odd  = (v_odd  < V) ? __ldg(&R_p0[v_odd])  : 0.0f;

    // Emit upper_out & reduce across tid4=0..3 for row bi0=groupID and bi1=groupID+8
    auto emit_row = [&](int bi, float val_e, float val_o) {
        unsigned long long best_s = 0ULL;
        float best_t = -1e30f;
        if (bi < B) {
            float xn = X_norm[bi];
            if (v_even < V) {
                float de = xn * r_even * 1.0001f + 1e-5f;
                upper_out[static_cast<size_t>(bi) * V + v_even] = val_e + de;
                best_s = pack_score_vid(val_e, v_even);
                best_t = val_e - de;
            }
            if (v_odd < V) {
                float do_ = xn * r_odd * 1.0001f + 1e-5f;
                upper_out[static_cast<size_t>(bi) * V + v_odd] = val_o + do_;
                unsigned long long so = pack_score_vid(val_o, v_odd);
                if (so > best_s) best_s = so;
                best_t = fmaxf(best_t, val_o - do_);
            }
        }
        // Reduce across the 4 lanes of groupID (tid4 = 0..3)
        unsigned long long s1 = __shfl_xor_sync(0xFFFFFFFFu, best_s, 1);
        if (s1 > best_s) best_s = s1;
        best_t = fmaxf(best_t, __shfl_xor_sync(0xFFFFFFFFu, best_t, 1));
        unsigned long long s2 = __shfl_xor_sync(0xFFFFFFFFu, best_s, 2);
        if (s2 > best_s) best_s = s2;
        best_t = fmaxf(best_t, __shfl_xor_sync(0xFFFFFFFFu, best_t, 2));
        if (tid4 == 0 && bi < 16) {
            sm_seed[bi][wid] = best_s;
            sm_tau[bi][wid] = best_t;
        }
    };

    emit_row(groupID, acc0, acc1);
    emit_row(groupID + 8, acc2, acc3);
    __syncthreads();

    if (wid == 0 && lane < B && lane < 16) {
        unsigned long long best_s = sm_seed[lane][0];
        float best_t = sm_tau[lane][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_seed[lane][w] > best_s) best_s = sm_seed[lane][w];
            best_t = fmaxf(best_t, sm_tau[lane][w]);
        }
        atomicMax(&seed_packed[lane], best_s);
        atomic_max_f32(&batch_tau[lane], best_t);
    }
}

__global__ void zipcert_reset_state_kernel(
    unsigned long long* __restrict__ seed_packed,
    unsigned long long* __restrict__ best_packed,
    float* __restrict__ batch_tau,
    int32_t* __restrict__ d_n_surv,
    int B
) {
    int tid = threadIdx.x;
    if (tid < B) {
        seed_packed[tid] = 0ULL;
        best_packed[tid] = 0ULL;
        batch_tau[tid] = -1e30f;
    }
    if (tid == 0) *d_n_surv = 0;
}

__global__ void zipcert_seed_zf_kernel(
    const uint8_t* __restrict__ p8,
    const uint8_t* __restrict__ ec,
    const uint8_t* __restrict__ lut,
    const int32_t* __restrict__ eo,
    const uint8_t* __restrict__ esc,
    const __nv_bfloat16* __restrict__ X,
    const unsigned long long* __restrict__ seed_packed,
    unsigned long long* __restrict__ best_packed,
    float* __restrict__ batch_tau,
    int B, int K, int blk
) {
    int bi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (bi >= B) return;
    int v = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(seed_packed[bi] & 0xFFFFFFFFULL));
    float dot = zf_row_dot_bf16_warp(v, K, blk, p8, ec, lut, eo, esc, X + (size_t)bi * K, lane);
    if (lane == 0) {
        best_packed[bi] = pack_score_vid(dot, v);
        batch_tau[bi] = fmaxf(batch_tau[bi], dot) - 1e-4f;
    }
}

__global__ void zipcert_compact_upper_kernel(
    const float* __restrict__ upper_out,
    const float* __restrict__ batch_tau,
    int32_t* __restrict__ surv_b,
    int32_t* __restrict__ surv_v,
    int32_t* __restrict__ d_n_surv,
    int B, int V, int max_cap
) {
    int bi = blockIdx.y;
    float tau = batch_tau[bi];
    const float* u_row = upper_out + (size_t)bi * V;
    int lane = threadIdx.x & 31;
    int base_v = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int V_pad = (V + 31) & ~31;

    for (int v = base_v; v < V_pad; v += stride) {
        bool keep = (v < V) && (u_row[v] >= tau);
        unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask == 0u) continue;
        int wcnt = __popc(mask);
        int pos_base = 0;
        if (lane == 0) pos_base = atomicAdd(d_n_surv, wcnt);
        pos_base = __shfl_sync(0xFFFFFFFFu, pos_base, 0);
        if (keep) {
            int pos = pos_base + __popc(mask & ((1u << lane) - 1u));
            if (pos < max_cap) {
                surv_b[pos] = bi;
                surv_v[pos] = v;
            }
        }
    }
}

// Self-healing GPU Exact OS-ZipFloat Verifier (100% CUDA-Graph Safe, 0 CPU sync!):
// - Fast path (*d_n_surv <= max_cap): verifies exact compacted pairs (typically 1..30 rows -> ~10 us!)
// - Overflow-safe path (*d_n_surv > max_cap): directly scans L2/HBM upper_out >= batch_tau on GPU
//   so ZERO survivors are EVER dropped even on pathological flat logits, with ZERO CPU fallback!
__global__ void zipcert_verify_zf_pairs_argmax_kernel(
    const uint8_t* __restrict__ p8,
    const uint8_t* __restrict__ ec,
    const uint8_t* __restrict__ lut,
    const int32_t* __restrict__ eo,
    const uint8_t* __restrict__ esc,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ upper_out,
    const float* __restrict__ batch_tau,
    const int32_t* __restrict__ surv_b,
    const int32_t* __restrict__ surv_v,
    const int32_t* __restrict__ d_n_surv,
    unsigned long long* __restrict__ best_packed, // [B] initialized to 0
    int B, int V, int K, int blk, int max_cap
) {
    const int raw_surv = *d_n_surv;
    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int total_warps = gridDim.x * (blockDim.x >> 5);
    const int lane = threadIdx.x & 31;

    if (raw_surv <= max_cap) {
        for (int idx = warp_global; idx < raw_surv; idx += total_warps) {
            int bi = surv_b[idx];
            int v = surv_v[idx];
            float dot = zf_row_dot_bf16_warp(v, K, blk, p8, ec, lut, eo, esc, X + (size_t)bi * K, lane);
            if (lane == 0) {
                atomicMax(&best_packed[bi], pack_score_vid(dot, v));
            }
        }
        return;
    }

    // Overflow-safe exact GPU scan (never drops any surviving row even if n_surv > max_cap!)
    const int total_pairs = B * V;
    for (int idx = warp_global; idx < total_pairs; idx += total_warps) {
        int bi = idx / V;
        int v = idx - bi * V;
        if (upper_out[static_cast<size_t>(bi) * V + v] < batch_tau[bi]) continue;
        float dot = zf_row_dot_bf16_warp(v, K, blk, p8, ec, lut, eo, esc, X + (size_t)bi * K, lane);
        if (lane == 0) {
            atomicMax(&best_packed[bi], pack_score_vid(dot, v));
        }
    }
}

__global__ void zipcert_unpack_best_kernel(
    const unsigned long long* __restrict__ best_packed,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int B
) {
    int bi = threadIdx.x;
    if (bi >= B) return;
    unsigned long long pk = best_packed[bi];
    out_vals[bi] = ordered_u32_to_float(static_cast<uint32_t>(pk >> 32));
    out_ids[bi]  = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(pk & 0xFFFFFFFFULL));
}

void lmhead_certlod_zipfloat_argmax_into(
    torch::Tensor W_p0, torch::Tensor S, torch::Tensor R_p0,
    std::vector<torch::Tensor> zf_lm, int64_t blk,
    torch::Tensor X_bf16, torch::Tensor X_norm,
    torch::Tensor upper_buf,
    torch::Tensor seed_pk, torch::Tensor best_pk, torch::Tensor batch_tau,
    torch::Tensor surv_b, torch::Tensor surv_v, torch::Tensor d_n_surv,
    torch::Tensor out_ids, torch::Tensor out_vals
) {
    TORCH_CHECK(X_bf16.is_cuda() && X_bf16.dtype() == torch::kBFloat16 && X_bf16.dim() == 2);
    TORCH_CHECK(zf_lm.size() >= 5, "Expected 5 OS-ZipFloat tensors");
    const int B = static_cast<int>(X_bf16.size(0));
    const int K = static_cast<int>(X_bf16.size(1));
    const int V = static_cast<int>(W_p0.size(0));
    const int max_cap = static_cast<int>(surv_b.size(0));
    TORCH_CHECK(B >= 1 && B <= 16 && (K % 256) == 0 && (K % blk) == 0);

    auto stream = at::cuda::getCurrentCUDAStream(X_bf16.device().index()).stream();

    const auto* w0p = W_p0.data_ptr<uint8_t>();
    const auto* sp  = reinterpret_cast<const __nv_bfloat16*>(S.data_ptr<at::BFloat16>());
    const auto* rp  = R_p0.data_ptr<float>();
    const auto* xp  = reinterpret_cast<const __nv_bfloat16*>(X_bf16.data_ptr<at::BFloat16>());
    const auto* xnp = X_norm.data_ptr<float>();
    float* up = upper_buf.data_ptr<float>();
    auto* seed_p = reinterpret_cast<unsigned long long*>(seed_pk.data_ptr<int64_t>());
    auto* best_p = reinterpret_cast<unsigned long long*>(best_pk.data_ptr<int64_t>());
    float* tau_p = batch_tau.data_ptr<float>();
    int32_t* n_surv_p = d_n_surv.data_ptr<int32_t>();

    // 1 single 16-thread reset kernel (0 cudaMemset / 0 allocator calls -> 100% CUDA-Graph safe!)
    zipcert_reset_state_kernel<<<1, 32, 0, stream>>>(seed_p, best_p, tau_p, n_surv_p, B);

    if (B == 1) {
        zipcert_p0_scan_fused_kernel<1><<<(V + 7) / 8, 256, 0, stream>>>(
            w0p, sp, rp, xp, xnp, up, seed_p, tau_p, B, V, K);
    } else {
        zipcert_p0_scan_tc_kernel<<<(V + 63) / 64, 256, 0, stream>>>(
            w0p, sp, rp, xp, xnp, up, seed_p, tau_p, B, V, K);
    }

    const uint8_t* z_p8  = zf_lm[0].data_ptr<uint8_t>();
    const uint8_t* z_ec  = zf_lm[1].data_ptr<uint8_t>();
    const uint8_t* z_lut = zf_lm[2].data_ptr<uint8_t>();
    const int32_t* z_eo  = zf_lm[3].data_ptr<int32_t>();
    const uint8_t* z_esc = zf_lm[4].data_ptr<uint8_t>();

    zipcert_seed_zf_kernel<<<(B + 7) / 8, 256, 0, stream>>>(
        z_p8, z_ec, z_lut, z_eo, z_esc, xp, seed_p, best_p, tau_p, B, K, static_cast<int>(blk));

    dim3 g_cmp(std::min(512, (V + 255) / 256), B);
    zipcert_compact_upper_kernel<<<g_cmp, 256, 0, stream>>>(
        up, tau_p, surv_b.data_ptr<int32_t>(), surv_v.data_ptr<int32_t>(), n_surv_p, B, V, max_cap);

    zipcert_verify_zf_pairs_argmax_kernel<<<256, 256, 0, stream>>>(
        z_p8, z_ec, z_lut, z_eo, z_esc, xp, up, tau_p,
        surv_b.data_ptr<int32_t>(), surv_v.data_ptr<int32_t>(), n_surv_p,
        best_p, B, V, K, static_cast<int>(blk), max_cap);

    zipcert_unpack_best_kernel<<<1, B, 0, stream>>>(best_p, out_ids.data_ptr<int64_t>(), out_vals.data_ptr<float>(), B);
}

std::vector<torch::Tensor> lmhead_certlod_zipfloat_argmax(
    torch::Tensor W_p0, torch::Tensor S, torch::Tensor R_p0,
    std::vector<torch::Tensor> zf_lm, int64_t blk,
    torch::Tensor X_bf16, torch::Tensor X_norm,
    torch::Tensor upper_buf, int64_t max_cap
) {
    int B = static_cast<int>(X_bf16.size(0));
    auto dev = X_bf16.device();
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto seed_pk = torch::empty({B}, i64_opts);
    auto best_pk = torch::empty({B}, i64_opts);
    auto batch_tau = torch::empty({B}, f32_opts);
    auto surv_b = torch::empty({max_cap}, i32_opts);
    auto surv_v = torch::empty({max_cap}, i32_opts);
    auto d_n_surv = torch::empty({1}, i32_opts);
    auto out_ids = torch::empty({B}, i64_opts);
    auto out_vals = torch::empty({B}, f32_opts);
    lmhead_certlod_zipfloat_argmax_into(
        W_p0, S, R_p0, zf_lm, blk, X_bf16, X_norm, upper_buf,
        seed_pk, best_pk, batch_tau, surv_b, surv_v, d_n_surv, out_ids, out_vals);
    return {out_ids, out_vals, d_n_surv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lmhead_stage1_p0_batched", &lmhead_stage1_p0_batched);
    m.def("lmhead_stage1_p01_batched", &lmhead_stage1_p01_batched);
    m.def("lmhead_stage1_p01_dp4a_batched", &lmhead_stage1_p01_dp4a_batched);
    m.def("lmhead_compact_and_verify_batched", &lmhead_compact_and_verify_batched);
    m.def("lmhead_progressive_p0_p1_bf16_batched", &lmhead_progressive_p0_p1_bf16_batched);
    m.def("lmhead_refine_and_verify_from_p0", &lmhead_refine_and_verify_from_p0);
    m.def("lmhead_certlod_zipfloat_argmax", &lmhead_certlod_zipfloat_argmax);
    m.def("lmhead_certlod_zipfloat_argmax_into", &lmhead_certlod_zipfloat_argmax_into);
    m.def("attn_stage1_gqa_p0", &attn_stage1_gqa_p0);
    m.def("attn_stage1_gqa_p01", &attn_stage1_gqa_p01);
    m.def("attn_topk_thresh", &attn_topk_thresh);
    m.def("attn_eps_softmax_thresh", &attn_eps_softmax_thresh);
    m.def("attn_stage2_splitS_dense", &attn_stage2_splitS_dense);
    m.def("attn_stage2_gqa_dense_splitS", &attn_stage2_gqa_dense_splitS);
    m.def("attn_compact_and_stage2_splitS_sparse", &attn_compact_and_stage2_splitS_sparse);
    m.def("attn_stage2_splitS_inorder_masked", &attn_stage2_splitS_inorder_masked);
}
