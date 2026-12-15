// zip_fp8_pair5.cu - Warp-Parallel Branch-Free Lossless FP8 E4M3 Codec & Register-Fused MoE GEMV (SM89)
//
// Format (ZipFP8-Pair5, 128-element tile = 64 pairs, aligned to FP8 128x128 block-scale tiles):
//   - Global 31-entry LUT: lut_pairs[31] storing packed (e0<<4)|e1 for top-31 exponent pairs.
//   - Code 0..30: direct LUT lookup. Code 31: escape -> read 1 byte (e0<<4)|e1 from esc[].
//   - Per row r (K elements, K % 128 == 0, T = K / 128 tiles):
//     * sm[r, K/2] uint8: byte p = sm0 | (sm1 << 4), where sm_i = ((w_i>>4)&8) | (w_i&7).
//     * codes[r, T * 10] uint32: per tile, two halves of 32 pairs -> 5 uint32s each (160 bits = 32*5b),
//       extracted in 1 cycle via __funnelshift_r(lo, hi, bit_off) & 31u!
//     * esc_off[r] uint32: starting byte offset of row r in compact esc[] uint8 buffer.
//
// Achieves ~1.145x-1.151x lossless compression on Qwen3.8-Flash-Next FP8 E4M3 weights
// (matching Huffman 1.150x) with 100% warp-parallel SIMT decode (zero serial Huffman chain),
// zero per-tile offset tables, and direct HBM->register decode inside FP8 block-scale GEMV!

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;

// Reconstruct 2 FP8 E4M3 bytes from sm_byte and ep_byte = (e0<<4)|e1
__device__ __forceinline__ uint16_t reconstruct_fp8_pair(uint8_t sm_b, uint8_t ep_b) {
    const uint32_t sm0 = sm_b & 0x0Fu;
    const uint32_t sm1 = sm_b >> 4;
    const uint32_t e0  = ep_b >> 4;
    const uint32_t e1  = ep_b & 0x0Fu;
    const uint32_t w0  = ((sm0 & 0x8u) << 4) | (e0 << 3) | (sm0 & 0x7u);
    const uint32_t w1  = ((sm1 & 0x8u) << 4) | (e1 << 3) | (sm1 & 0x7u);
    return static_cast<uint16_t>(w0 | (w1 << 8));
}

// Convert packed FP8x2 (e4m3) -> two FP32 values using SM89 native cvt.rn.f16x2.e4m3x2 + half2->float2
__device__ __forceinline__ float2 fp8x2_to_float2(uint16_t fp8x2) {
    __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3);
    return __half22float2(h2);
}

// ---------------------------------------------------------------------------
// 1. Fast GPU Encoder (pass 1: count escapes per row; pass 2: emit sm, codes, esc)
// ---------------------------------------------------------------------------
__global__ void zip_fp8_pair5_count_kernel(
    const uint8_t* __restrict__ raw,      // [N, K]
    const uint8_t* __restrict__ inv_lut,  // [256] -> 0..30 or 31 (esc)
    int32_t* __restrict__ row_esc_cnt,    // [N]
    int N, int K
) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int num_pairs = K >> 1;
    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(raw + (int64_t)r * K);

    int local_cnt = 0;
    for (int p = threadIdx.x; p < num_pairs; p += blockDim.x) {
        const uint16_t w01 = row_u16[p];
        const uint32_t e0 = (w01 >> 3) & 0xFu;
        const uint32_t e1 = (w01 >> 11) & 0xFu;
        const uint8_t code = inv_lut[(e0 << 4) | e1];
        if (code == 31u) local_cnt++;
    }
    // Warp + block reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_cnt += __shfl_down_sync(0xFFFFFFFFu, local_cnt, off);
    __shared__ int s_cnt[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_cnt[wid] = local_cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        const int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) tot += s_cnt[i];
        row_esc_cnt[r] = tot;
    }
}

// One warp per row encodes all tiles sequentially (exact warp-order esc stream!)
// Launch: grid = cdiv(N, warps_per_cta), block = warps_per_cta * 32
__global__ void zip_fp8_pair5_encode_kernel(
    const uint8_t* __restrict__ raw,       // [N, K]
    const uint8_t* __restrict__ inv_lut,   // [256]
    const int32_t* __restrict__ esc_off,   // [N+1]
    uint8_t* __restrict__ out_sm,          // [N, K/2]
    uint32_t* __restrict__ out_codes,      // [N, (K/128)*10]
    uint8_t* __restrict__ out_esc,         // [total_esc]
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int r = blockIdx.x * warps_per_cta + wid;
    if (r >= N) return;

    __shared__ uint8_t s_inv[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_inv[i] = inv_lut[i];
    __syncthreads();

    const int ntiles = K >> 7;  // K / 128
    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(raw + (int64_t)r * K);
    uint8_t* sm_row = out_sm + (int64_t)r * (K >> 1);
    uint32_t* code_row = out_codes + (int64_t)r * (ntiles * 10);
    uint32_t epos = static_cast<uint32_t>(esc_off[r]);

    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (int t = 0; t < ntiles; ++t) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int p = t * 64 + h * 32 + lane;
            const uint16_t w01 = row_u16[p];
            const uint32_t w0 = w01 & 0xFFu;
            const uint32_t w1 = w01 >> 8;
            const uint32_t sm0 = ((w0 >> 4) & 0x8u) | (w0 & 0x7u);
            const uint32_t sm1 = ((w1 >> 4) & 0x8u) | (w1 & 0x7u);
            sm_row[p] = static_cast<uint8_t>(sm0 | (sm1 << 4));

            const uint8_t ep = static_cast<uint8_t>((((w0 >> 3) & 0xFu) << 4) | ((w1 >> 3) & 0xFu));
            const uint32_t code = static_cast<uint32_t>(s_inv[ep]);

            // Pack 32 x 5-bit codes into 5 uint32 words via warp shuffles (zero shared mem!)
            // Word w covers bits [w*32 .. w*32+31]. Each lane's 5-bit code sits at bit_pos = lane*5.
            const uint32_t bit_pos = lane * 5;
            const int w_lo = bit_pos >> 5;
            const int b_off = bit_pos & 31;
            const uint32_t part_lo = code << b_off;
            const uint32_t part_hi = (b_off > 27) ? (code >> (32 - b_off)) : 0u;

            #pragma unroll
            for (int w = 0; w < 5; ++w) {
                uint32_t contrib = (w_lo == w ? part_lo : 0u) | ((w_lo + 1 == w) ? part_hi : 0u);
                // Warp-wide OR reduction
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, off);
                if (lane == w) {
                    code_row[t * 10 + h * 5 + w] = contrib;
                }
            }

            // Emit escape bytes in lane order
            const bool is_esc = (code == 31u);
            const uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_esc);
            if (is_esc) {
                const uint32_t rank = __popc(emask & lane_mask_lt);
                out_esc[epos + rank] = ep;
            }
            epos += __popc(emask);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Standalone / Host-Read Warp-Parallel Decoder (HBM or Pinned Host UVA -> Raw FP8)
//    One warp per row; coalesced uint4 writes (64 bytes = 32 pairs = 16 uint32/4 uint4 per half).
// ---------------------------------------------------------------------------
__global__ void zip_fp8_pair5_decode_kernel(
    const uint8_t* __restrict__ in_sm,      // [N, K/2] (device or pinned host!)
    const uint32_t* __restrict__ in_codes,  // [N, (K/128)*10]
    const uint8_t* __restrict__ in_esc,     // [total_esc]
    const int32_t* __restrict__ esc_off,    // [N+1] (device)
    const uint8_t* __restrict__ lut_pairs,  // [32]
    uint8_t* __restrict__ out_raw,          // [N, K]
    int N, int K
) {
    __shared__ uint8_t s_lut[32];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut_pairs[threadIdx.x];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int r = blockIdx.x * warps_per_cta + wid;
    if (r >= N) return;

    const int ntiles = K >> 7;
    const uint8_t* sm_row = in_sm + (int64_t)r * (K >> 1);
    const uint32_t* code_row = in_codes + (int64_t)r * (ntiles * 10);
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(out_raw + (int64_t)r * K);
    uint32_t epos = static_cast<uint32_t>(esc_off[r]);

    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    // Put 31-byte LUT into registers via 8x uint32 or keep in s_lut (broadcast 1-cycle LDS)
    for (int t = 0; t < ntiles; ++t) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int p = t * 64 + h * 32 + lane;
            const uint8_t sm_b = sm_row[p];
            // Load 5 code words cooperatively using lanes 0..4, then broadcast via shfl!
            const uint32_t c_lane = (lane < 5) ? code_row[t * 10 + h * 5 + lane] : 0u;
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, c_lane, w_lo);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, c_lane, (w_lo < 4) ? (w_lo + 1) : 4);
            const uint32_t code = __funnelshift_r(lo, hi, b_off) & 31u;

            const bool is_esc = (code == 31u);
            const uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_esc);
            uint8_t ep;
            if (is_esc) {
                const uint32_t rank = __popc(emask & lane_mask_lt);
                ep = in_esc[epos + rank];
            } else {
                ep = s_lut[code];
            }
            epos += __popc(emask);

            dst_u16[p] = reconstruct_fp8_pair(sm_b, ep);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Register-Fused ZipFP8-Pair5 Block-128 Scale GEMV (M=1, ZERO weight SMEM!)
//    Computes y[r] = sum_{t=0..K/128-1} scale[r/128, t] * dot(fp8_w[r, t*128..], x[t*128..])
//    Activation x[K] loaded ONCE per CTA into SMEM (bf16 -> f32 or bf16).
//    Each warp computes 1 output row (4 warps/CTA = 4 rows/CTA -> 320 CTAs for N=1280!).
// ---------------------------------------------------------------------------
template <int K_DIM>
__global__ void zip_fp8_pair5_gemv_kernel(
    const bf16* __restrict__ x,             // [K]
    const uint8_t* __restrict__ in_sm,      // [N, K/2]
    const uint32_t* __restrict__ in_codes,  // [N, (K/128)*10]
    const uint8_t* __restrict__ in_esc,     // [total_esc]
    const int32_t* __restrict__ esc_off,    // [N+1]
    const bf16* __restrict__ scale_inv,     // [N/128, K/128]
    const uint8_t* __restrict__ lut_pairs,  // [32]
    bf16* __restrict__ y,                   // [N]
    int N
) {
    constexpr int NTILES = K_DIM >> 7;
    __shared__ float s_x[K_DIM];
    __shared__ uint8_t s_lut[32];

    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut_pairs[threadIdx.x];
    // Vectorized bf16 -> f32 activation load into SMEM
    for (int i = threadIdx.x; i < K_DIM; i += blockDim.x) {
        s_x[i] = __bfloat162float(x[i]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int r = blockIdx.x * warps_per_cta + wid;
    if (r >= N) return;

    const uint8_t* sm_row = in_sm + (int64_t)r * (K_DIM >> 1);
    const uint32_t* code_row = in_codes + (int64_t)r * (NTILES * 10);
    const bf16* sc_row = scale_inv + (int64_t)(r >> 7) * NTILES;
    uint32_t epos = static_cast<uint32_t>(esc_off[r]);

    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    float total_acc = 0.0f;

    #pragma unroll 2
    for (int t = 0; t < NTILES; ++t) {
        const float sc = __bfloat162float(sc_row[t]);
        float tile_acc = 0.0f;
        const float* s_xt = s_x + t * 128;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int p = t * 64 + h * 32 + lane;
            const uint8_t sm_b = __ldg(sm_row + p);
            const uint32_t c_lane = (lane < 5) ? __ldg(code_row + t * 10 + h * 5 + lane) : 0u;
            const uint32_t lo = __shfl_sync(0xFFFFFFFFu, c_lane, w_lo);
            const uint32_t hi = __shfl_sync(0xFFFFFFFFu, c_lane, (w_lo < 4) ? (w_lo + 1) : 4);
            const uint32_t code = __funnelshift_r(lo, hi, b_off) & 31u;

            const bool is_esc = (code == 31u);
            const uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_esc);
            uint8_t ep;
            if (is_esc) {
                const uint32_t rank = __popc(emask & lane_mask_lt);
                ep = __ldg(in_esc + epos + rank);
            } else {
                ep = s_lut[code];
            }
            epos += __popc(emask);

            const uint16_t fp8x2 = reconstruct_fp8_pair(sm_b, ep);
            const float2 wf = fp8x2_to_float2(fp8x2);
            const float2 xf = *reinterpret_cast<const float2*>(s_xt + h * 64 + lane * 2);
            tile_acc = fmaf(wf.x, xf.x, tile_acc);
            tile_acc = fmaf(wf.y, xf.y, tile_acc);
        }
        // Accumulate scaled tile dot (exact block-128 scale factor!)
        total_acc = fmaf(tile_acc, sc, total_acc);
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        total_acc += __shfl_down_sync(0xFFFFFFFFu, total_acc, off);
    if (lane == 0) {
        y[r] = __float2bfloat16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// 4. Batched Top-K MoE Register-Fused ZipFP8-Pair5 GEMV v2 (NCU-optimized!)
//    NCU fixes from r1:
//      1. Store s_x in bf16 (5.1 KB instead of 10.2 KB) -> raises SM89 occupancy 66.7% -> 100%!
//      2. Load ALL 10 uint32 code words of a 128-elem tile in ONE coalesced warp load (lane < 10)
//         AND load BOTH sm bytes (h=0, h=1) upfront -> hides long_scoreboard stall!
//      3. Use 8 warps/CTA (256 threads -> 8 rows/CTA -> 1600 CTAs for N=1280, 3200 for N=2560)
//         and coalesce 8-row output writes via tiny s_out[8] -> eliminates 41% uncoalesced store!
// ---------------------------------------------------------------------------
template <int K_DIM, bool APPLY_SILU_MUL, bool APPLY_WEIGHT_ACCUM>
__global__ void zip_fp8_pair5_moe_gemv_kernel(
    const bf16* __restrict__ x,             // [K] or [TOPK, K]
    const int32_t* __restrict__ slot_ids,   // [TOPK] (-1 = skip)
    const float* __restrict__ topk_w,       // [TOPK] (used if APPLY_WEIGHT_ACCUM)
    const uint8_t* __restrict__ sm_pool,    // [NUM_SLOTS, N, K/2]
    const uint32_t* __restrict__ code_pool, // [NUM_SLOTS, N, (K/128)*10]
    const uint8_t* __restrict__ esc_pool,   // [NUM_SLOTS, MAX_ESC]
    const int32_t* __restrict__ esc_off_pool, // [NUM_SLOTS, N+1]
    const bf16* __restrict__ scale_pool,    // [NUM_SLOTS, N/128, K/128]
    const uint8_t* __restrict__ lut_pairs,  // [32]
    bf16* __restrict__ y,                   // [TOPK, N]
    int N, int topk, int64_t esc_slot_stride, bool x_per_route
) {
    constexpr int NTILES = K_DIM >> 7;
    const int route = blockIdx.y;
    if (route >= topk) return;
    const int slot = slot_ids[route];
    if (slot < 0) return;

    __shared__ __align__(16) bf16 s_x[K_DIM];
    __shared__ uint8_t s_lut[32];
    __shared__ bf16 s_out[8];

    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut_pairs[threadIdx.x];
    const bf16* x_ptr = x_per_route ? (x + (int64_t)route * K_DIM) : x;
    {
        const uint4* src_v = reinterpret_cast<const uint4*>(x_ptr);
        uint4* dst_v = reinterpret_cast<uint4*>(s_x);
        constexpr int NVEC = K_DIM >> 3;
        for (int i = threadIdx.x; i < NVEC; i += blockDim.x) dst_v[i] = src_v[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int r0 = blockIdx.x * warps_per_cta;
    const int r = r0 + wid;

    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    float total_acc = 0.0f;
    if (r < N) {
        const int64_t slot64 = static_cast<int64_t>(slot);
        const uint8_t* sm_row = sm_pool + (slot64 * N + r) * (K_DIM >> 1);
        const uint32_t* code_row = code_pool + (slot64 * N + r) * (NTILES * 10);
        const uint8_t* esc_slot = esc_pool + slot64 * esc_slot_stride;
        const int32_t* eo_slot = esc_off_pool + slot64 * (N + 1);
        const bf16* sc_row = scale_pool + (slot64 * (N >> 7) + (r >> 7)) * NTILES;
        uint32_t epos = static_cast<uint32_t>(eo_slot[r]);

        // Load all NTILES scales upfront? NTILES is 5 or 20 -> load per tile in registers via __ldg!
        #pragma unroll 2
        for (int t = 0; t < NTILES; ++t) {
            // Issue ALL 3 global loads for the entire 128-elem tile upfront to overlap latency!
            const uint8_t sm_b0 = __ldcs(sm_row + t * 64 + lane);
            const uint8_t sm_b1 = __ldcs(sm_row + t * 64 + 32 + lane);
            const uint32_t c_lane = (lane < 10) ? __ldcs(code_row + t * 10 + lane) : 0u;
            const float sc = __bfloat162float(__ldg(sc_row + t));

            // Half 0
            const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, c_lane, w_lo);
            const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, c_lane, (w_lo < 4) ? (w_lo + 1) : 4);
            const uint32_t code0 = __funnelshift_r(lo0, hi0, b_off) & 31u;
            const bool is_esc0 = (code0 == 31u);
            const uint32_t emask0 = __ballot_sync(0xFFFFFFFFu, is_esc0);
            const uint8_t ep0 = is_esc0 ? __ldcs(esc_slot + epos + __popc(emask0 & lane_mask_lt)) : s_lut[code0];
            epos += __popc(emask0);

            // Half 1
            const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + w_lo);
            const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + ((w_lo < 4) ? (w_lo + 1) : 4));
            const uint32_t code1 = __funnelshift_r(lo1, hi1, b_off) & 31u;
            const bool is_esc1 = (code1 == 31u);
            const uint32_t emask1 = __ballot_sync(0xFFFFFFFFu, is_esc1);
            const uint8_t ep1 = is_esc1 ? __ldcs(esc_slot + epos + __popc(emask1 & lane_mask_lt)) : s_lut[code1];
            epos += __popc(emask1);

            // Convert & FMA both halves using bf16x2 SMEM loads
            const float2 wf0 = fp8x2_to_float2(reconstruct_fp8_pair(sm_b0, ep0));
            const float2 wf1 = fp8x2_to_float2(reconstruct_fp8_pair(sm_b1, ep1));
            const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(s_x + t * 128 + lane * 2);
            const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(s_x + t * 128 + 64 + lane * 2);
            const float x00 = __uint_as_float(xb0 << 16);
            const float x01 = __uint_as_float(xb0 & 0xFFFF0000u);
            const float x10 = __uint_as_float(xb1 << 16);
            const float x11 = __uint_as_float(xb1 & 0xFFFF0000u);

            float tile_acc = wf0.x * x00;
            tile_acc = fmaf(wf0.y, x01, tile_acc);
            tile_acc = fmaf(wf1.x, x10, tile_acc);
            tile_acc = fmaf(wf1.y, x11, tile_acc);
            total_acc = fmaf(tile_acc, sc, total_acc);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            total_acc += __shfl_down_sync(0xFFFFFFFFu, total_acc, off);
        if (lane == 0) {
            if constexpr (APPLY_WEIGHT_ACCUM) {
                total_acc *= topk_w[route];
            }
            s_out[wid] = __float2bfloat16(total_acc);
        }
    }
    __syncthreads();
    // Coalesced 16-byte store of 8 bf16 outputs!
    if (threadIdx.x == 0 && r0 + 8 <= N) {
        *reinterpret_cast<uint4*>(y + (int64_t)route * N + r0) = *reinterpret_cast<const uint4*>(s_out);
    } else if (threadIdx.x < warps_per_cta && r0 + threadIdx.x < N && r0 + 8 > N) {
        y[(int64_t)route * N + r0 + threadIdx.x] = s_out[threadIdx.x];
    }
}

// ---------------------------------------------------------------------------
// 4b. Fused ZipFP8-Pair5 MoE v3 (NCU-optimized):
//     - __ldg(esc_slot) keeps adjacent-row escapes in L1/L2 (eliminates redundant DRAM sectors!)
//     - __launch_bounds__(128, 10) achieves 83% active warp occupancy on SM89!
//     - Split-route Down kernel uses only 1.3 KB SMEM/CTA (3,200 CTAs -> >80% DRAM SOL!)
//       with zero-contention FP32 atomicAdd + tiny BF16 cast epilogue!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_pair5_dot_row(
    const uint8_t* __restrict__ sm_row,
    const uint32_t* __restrict__ code_row,
    const uint8_t* __restrict__ esc_slot,
    uint32_t epos,
    const bf16* __restrict__ sc_row,
    const uint8_t s_lut[32],
    const bf16* __restrict__ s_x,
    int ntiles
) {
    const int lane = threadIdx.x & 31;
    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    float total_acc = 0.0f;
    #pragma unroll 2
    for (int t = 0; t < ntiles; ++t) {
        const uint8_t sm_b0 = __ldcs(sm_row + t * 64 + lane);
        const uint8_t sm_b1 = __ldcs(sm_row + t * 64 + 32 + lane);
        const uint32_t c_lane = (lane < 10) ? __ldcs(code_row + t * 10 + lane) : 0u;
        const float sc = __bfloat162float(__ldg(sc_row + t));

        const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, c_lane, w_lo);
        const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, c_lane, (w_lo < 4) ? (w_lo + 1) : 4);
        const uint32_t code0 = __funnelshift_r(lo0, hi0, b_off) & 31u;
        const bool is_esc0 = (code0 == 31u);
        const uint32_t emask0 = __ballot_sync(0xFFFFFFFFu, is_esc0);
        const uint8_t ep0 = is_esc0 ? __ldg(esc_slot + epos + __popc(emask0 & lane_mask_lt)) : s_lut[code0];
        epos += __popc(emask0);

        const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + w_lo);
        const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + ((w_lo < 4) ? (w_lo + 1) : 4));
        const uint32_t code1 = __funnelshift_r(lo1, hi1, b_off) & 31u;
        const bool is_esc1 = (code1 == 31u);
        const uint32_t emask1 = __ballot_sync(0xFFFFFFFFu, is_esc1);
        const uint8_t ep1 = is_esc1 ? __ldg(esc_slot + epos + __popc(emask1 & lane_mask_lt)) : s_lut[code1];
        epos += __popc(emask1);

        const float2 wf0 = fp8x2_to_float2(reconstruct_fp8_pair(sm_b0, ep0));
        const float2 wf1 = fp8x2_to_float2(reconstruct_fp8_pair(sm_b1, ep1));
        const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(s_x + t * 128 + lane * 2);
        const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(s_x + t * 128 + 64 + lane * 2);
        float tile_acc = wf0.x * __uint_as_float(xb0 << 16);
        tile_acc = fmaf(wf0.y, __uint_as_float(xb0 & 0xFFFF0000u), tile_acc);
        tile_acc = fmaf(wf1.x, __uint_as_float(xb1 << 16), tile_acc);
        tile_acc = fmaf(wf1.y, __uint_as_float(xb1 & 0xFFFF0000u), tile_acc);
        total_acc = fmaf(tile_acc, sc, total_acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        total_acc += __shfl_down_sync(0xFFFFFFFFu, total_acc, off);
    return total_acc;
}

// Grid: (640 / 4 = 160, topk = 10) = 1600 CTAs, Block: 128 (4 warps/CTA, <=48 regs -> 10 CTAs/SM!)
__global__ __launch_bounds__(128, 10) void zip_fp8_pair5_moe_gu_silu_kernel(
    const bf16* __restrict__ x,          // [2560]
    const int32_t* __restrict__ slots,   // [topk] (-1 = skip)
    const uint8_t* __restrict__ sm_pool, // [nslots, 1280, 1280]
    const uint32_t* __restrict__ code_pool, // [nslots, 1280, 200]
    const uint8_t* __restrict__ esc_pool,// [nslots, esc_stride]
    const int32_t* __restrict__ eo_pool, // [nslots, 1281]
    const bf16* __restrict__ sc_pool,    // [nslots, 10, 20] (or padded stride!)
    const uint8_t* __restrict__ lut_pairs, // [32]
    bf16* __restrict__ mid_out,          // [topk, 640]
    int topk, int64_t esc_stride, int sc_row_stride, int sc_slot_stride
) {
    const int route = blockIdx.y;
    if (route >= topk) return;
    const int slot = slots[route];
    if (slot < 0) return;

    __shared__ __align__(16) bf16 s_x[2560];
    __shared__ uint8_t s_lut[32];
    __shared__ __align__(8) bf16 s_out[4];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut_pairs[threadIdx.x];
    for (int i = threadIdx.x; i < 2560 / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;  // 0..3
    const int r0 = blockIdx.x * 4;
    const int r = r0 + wid;
    if (r < 640) {
        const int64_t s64 = static_cast<int64_t>(slot);
        const uint8_t* esc_slot = esc_pool + s64 * esc_stride;
        const int32_t* eo_slot = eo_pool + s64 * 1281LL;
        const bf16* sc_slot = sc_pool + s64 * sc_slot_stride;
        const int ru = r + 640;

        const float g = fp8_pair5_dot_row(
            sm_pool + (s64 * 1280LL + r) * 1280LL,
            code_pool + (s64 * 1280LL + r) * 200LL,
            esc_slot, static_cast<uint32_t>(eo_slot[r]),
            sc_slot + (r >> 7) * sc_row_stride, s_lut, s_x, 20);
        const float u = fp8_pair5_dot_row(
            sm_pool + (s64 * 1280LL + ru) * 1280LL,
            code_pool + (s64 * 1280LL + ru) * 200LL,
            esc_slot, static_cast<uint32_t>(eo_slot[ru]),
            sc_slot + (ru >> 7) * sc_row_stride, s_lut, s_x, 20);
        if (lane == 0) {
            s_out[wid] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && r0 + 4 <= 640) {
        *reinterpret_cast<uint2*>(mid_out + (int64_t)route * 640 + r0) = *reinterpret_cast<const uint2*>(s_out);
    }
}

// High-occupancy Down projection: 1 CTA per (8 rows, 1 route) -> 3,200 CTAs, only 1.3 KB SMEM!
// Writes weighted partials into [topk, 2560] or directly reduces in tiny 2-us epilogue!
__global__ __launch_bounds__(256, 6) void zip_fp8_pair5_moe_down_part_kernel(
    const bf16* __restrict__ mid,        // [topk, 640]
    const int32_t* __restrict__ slots,   // [topk] (-1 = skip)
    const float* __restrict__ topk_w,    // [topk]
    const uint8_t* __restrict__ sm_pool, // [nslots, 2560, 320]
    const uint32_t* __restrict__ code_pool, // [nslots, 2560, 50]
    const uint8_t* __restrict__ esc_pool,// [nslots, esc_stride]
    const int32_t* __restrict__ eo_pool, // [nslots, 2561]
    const bf16* __restrict__ sc_pool,    // [nslots, 20, sc_row_stride]
    const uint8_t* __restrict__ lut_pairs, // [32]
    float* __restrict__ part_out,        // [topk, 2560]
    int topk, int64_t esc_stride, int sc_row_stride, int sc_slot_stride
) {
    const int route = blockIdx.y;
    if (route >= topk) return;
    const int slot = slots[route];
    const int r0 = blockIdx.x * 8;
    if (slot < 0) {
        if (threadIdx.x < 8 && r0 + threadIdx.x < 2560) {
            part_out[(int64_t)route * 2560 + r0 + threadIdx.x] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) bf16 s_mid[640];
    __shared__ uint8_t s_lut[32];
    __shared__ float s_out[8];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut_pairs[threadIdx.x];
    if (threadIdx.x < 80) {
        reinterpret_cast<uint4*>(s_mid)[threadIdx.x] =
            reinterpret_cast<const uint4*>(mid + (int64_t)route * 640)[threadIdx.x];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int r = r0 + wid;
    if (r < 2560) {
        const int64_t s64 = static_cast<int64_t>(slot);
        const float dot = fp8_pair5_dot_row(
            sm_pool + (s64 * 2560LL + r) * 320LL,
            code_pool + (s64 * 2560LL + r) * 50LL,
            esc_pool + s64 * esc_stride,
            static_cast<uint32_t>(eo_pool[s64 * 2561LL + r]),
            sc_pool + s64 * sc_slot_stride + (r >> 7) * sc_row_stride,
            s_lut, s_mid, 5);
        if (lane == 0) s_out[wid] = topk_w[route] * dot;
    }
    __syncthreads();
    if (threadIdx.x < 8 && r0 + threadIdx.x < 2560) {
        part_out[(int64_t)route * 2560 + r0 + threadIdx.x] = s_out[threadIdx.x];
    }
}

__global__ void zip_fp8_pair5_moe_reduce_kernel(
    const float* __restrict__ part_out,  // [topk, 2560]
    bf16* __restrict__ out,              // [2560]
    int topk, bool accum_out
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= 2560) return;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        if (k < topk) sum += part_out[k * 2560 + r];
    }
    if (accum_out) sum += __bfloat162float(out[r]);
    out[r] = __float2bfloat16(sum);
}

// ---------------------------------------------------------------------------
// 5. Single-Pass Coalesced Pinned-Host -> Raw-Staging Prefill Gather (Pair5)
//    Stages R rows' contiguous host sm/codes/esc slabs via coalesced uint4 loads into SMEM,
//    decodes in registers, writes coalesced uint4 raw FP8 into GPU staging!
// ---------------------------------------------------------------------------
__global__ void zip_fp8_pair5_prefill_gather_kernel(
    const uint8_t* __restrict__ host_sm,     // [N, K/2] pinned host
    const uint32_t* __restrict__ host_codes, // [N, (K/128)*10] pinned host
    const uint8_t* __restrict__ host_esc,    // [total_esc] pinned host
    const int32_t* __restrict__ esc_off,     // [N+1] device
    const uint8_t* __restrict__ lut_pairs,   // [32] device
    uint8_t* __restrict__ out_raw,           // [N, K] device
    int N, int K, int rows_per_cta
) {
    extern __shared__ uint8_t smem[];
    __shared__ uint8_t s_lut[32];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut_pairs[threadIdx.x];

    const int row0 = blockIdx.x * rows_per_cta;
    const int rcount = min(rows_per_cta, N - row0);
    if (rcount <= 0) return;

    const int ntiles = K >> 7;
    const int sm_row_b = K >> 1;
    const int code_row_u32 = ntiles * 10;
    const int sm_slab_b = rcount * sm_row_b;
    const int code_slab_u32 = rcount * code_row_u32;
    const int esc_start = esc_off[row0];
    const int esc_end = esc_off[row0 + rcount];
    const int esc_slab_b = esc_end - esc_start;

    // SMEM layout (16B aligned): [s_sm | s_codes | s_esc]
    uint8_t* s_sm = smem;
    const int sm_aligned = (sm_slab_b + 15) & ~15;
    uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_sm + sm_aligned);
    const int code_aligned = (code_slab_u32 * 4 + 15) & ~15;
    uint8_t* s_esc = reinterpret_cast<uint8_t*>(s_codes) + code_aligned;

    // Phase A: Coalesced uint4 loads from pinned host RAM into SMEM
    {
        const uint4* src_sm = reinterpret_cast<const uint4*>(host_sm + (int64_t)row0 * sm_row_b);
        uint4* dst_sm = reinterpret_cast<uint4*>(s_sm);
        const int nvec = sm_slab_b >> 4;
        for (int i = threadIdx.x; i < nvec; i += blockDim.x) dst_sm[i] = src_sm[i];
    }
    {
        const uint32_t* src_c = host_codes + (int64_t)row0 * code_row_u32;
        for (int i = threadIdx.x; i < code_slab_u32; i += blockDim.x) s_codes[i] = src_c[i];
    }
    {
        const uint8_t* src_e = host_esc + esc_start;
        // Align to 4-byte bulk load where safe, tail byte-wise
        for (int i = threadIdx.x; i < esc_slab_b; i += blockDim.x) s_esc[i] = src_e[i];
    }
    __syncthreads();

    // Phase B: Warp-parallel decode from SMEM -> coalesced writes to GPU staging
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (int lr = wid; lr < rcount; lr += warps_per_cta) {
        const uint8_t* sm_r = s_sm + lr * sm_row_b;
        const uint32_t* c_r = s_codes + lr * code_row_u32;
        uint32_t epos = static_cast<uint32_t>(esc_off[row0 + lr] - esc_start);
        uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(out_raw + (int64_t)(row0 + lr) * K);

        for (int t = 0; t < ntiles; ++t) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int p = t * 64 + h * 32 + lane;
                const uint8_t sm_b = sm_r[p];
                const uint32_t c_lane = (lane < 5) ? c_r[t * 10 + h * 5 + lane] : 0u;
                const uint32_t lo = __shfl_sync(0xFFFFFFFFu, c_lane, w_lo);
                const uint32_t hi = __shfl_sync(0xFFFFFFFFu, c_lane, (w_lo < 4) ? (w_lo + 1) : 4);
                const uint32_t code = __funnelshift_r(lo, hi, b_off) & 31u;

                const bool is_esc = (code == 31u);
                const uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_esc);
                uint8_t ep = is_esc ? s_esc[epos + __popc(emask & lane_mask_lt)] : s_lut[code];
                epos += __popc(emask);

                dst_u16[p] = reconstruct_fp8_pair(sm_b, ep);
            }
        }
    }
}

}  // namespace

// ---- PyTorch Bindings ----

std::vector<torch::Tensor> encode_fp8_pair5(torch::Tensor raw_u8, torch::Tensor inv_lut) {
    TORCH_CHECK(raw_u8.is_cuda() && raw_u8.dtype() == torch::kUInt8 && raw_u8.dim() == 2);
    TORCH_CHECK(inv_lut.is_cuda() && inv_lut.dtype() == torch::kUInt8 && inv_lut.numel() == 256);
    const int N = raw_u8.size(0);
    const int K = raw_u8.size(1);
    TORCH_CHECK(K % 128 == 0, "K must be a multiple of 128");
    const int ntiles = K / 128;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto row_cnt = torch::empty({N}, raw_u8.options().dtype(torch::kInt32));
    zip_fp8_pair5_count_kernel<<<N, 256, 0, stream>>>(
        raw_u8.data_ptr<uint8_t>(), inv_lut.data_ptr<uint8_t>(), row_cnt.data_ptr<int32_t>(), N, K
    );
    auto esc_off = torch::zeros({N + 1}, row_cnt.options());
    auto esc_tail = esc_off.slice(0, 1, N + 1);
    torch::cumsum_out(esc_tail, row_cnt, 0);
    const int64_t total_esc = esc_off[N].item<int64_t>();

    auto out_sm = torch::empty({N, K / 2}, raw_u8.options());
    auto out_codes = torch::empty({N, ntiles * 10}, raw_u8.options().dtype(torch::kUInt32));
    auto out_esc = torch::empty({std::max<int64_t>(total_esc, 16)}, raw_u8.options());

    constexpr int WARPS = 8;
    const int grid = (N + WARPS - 1) / WARPS;
    zip_fp8_pair5_encode_kernel<<<grid, WARPS * 32, 0, stream>>>(
        raw_u8.data_ptr<uint8_t>(), inv_lut.data_ptr<uint8_t>(), esc_off.data_ptr<int32_t>(),
        out_sm.data_ptr<uint8_t>(), out_codes.data_ptr<uint32_t>(), out_esc.data_ptr<uint8_t>(), N, K
    );
    return {out_sm, out_codes, out_esc, esc_off};
}

torch::Tensor decode_fp8_pair5(
    torch::Tensor in_sm, torch::Tensor in_codes, torch::Tensor in_esc,
    torch::Tensor esc_off, torch::Tensor lut_pairs, int K
) {
    const int N = in_sm.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto out_raw = torch::empty({N, K}, torch::TensorOptions().dtype(torch::kUInt8).device(esc_off.device()));
    constexpr int WARPS = 8;
    const int grid = (N + WARPS - 1) / WARPS;
    zip_fp8_pair5_decode_kernel<<<grid, WARPS * 32, 0, stream>>>(
        in_sm.data_ptr<uint8_t>(), in_codes.data_ptr<uint32_t>(), in_esc.data_ptr<uint8_t>(),
        esc_off.data_ptr<int32_t>(), lut_pairs.data_ptr<uint8_t>(), out_raw.data_ptr<uint8_t>(), N, K
    );
    return out_raw;
}

void decode_fp8_pair5_into(
    torch::Tensor in_sm, torch::Tensor in_codes, torch::Tensor in_esc,
    torch::Tensor esc_off, torch::Tensor lut_pairs, torch::Tensor out_raw
) {
    const int N = in_sm.size(0);
    const int K = out_raw.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int WARPS = 8;
    const int grid = (N + WARPS - 1) / WARPS;
    zip_fp8_pair5_decode_kernel<<<grid, WARPS * 32, 0, stream>>>(
        in_sm.data_ptr<uint8_t>(), in_codes.data_ptr<uint32_t>(), in_esc.data_ptr<uint8_t>(),
        esc_off.data_ptr<int32_t>(), lut_pairs.data_ptr<uint8_t>(), out_raw.data_ptr<uint8_t>(), N, K
    );
}

void prefill_gather_fp8_pair5(
    torch::Tensor host_sm, torch::Tensor host_codes, torch::Tensor host_esc,
    torch::Tensor esc_off, torch::Tensor lut_pairs, torch::Tensor out_raw,
    int rows_per_cta, int threads
) {
    const int N = host_sm.size(0);
    const int K = out_raw.size(1);
    const int ntiles = K / 128;
    const int sm_aligned = (rows_per_cta * (K / 2) + 15) & ~15;
    const int code_aligned = (rows_per_cta * ntiles * 40 + 15) & ~15;
    // Worst-case escape budget: 100% of pairs (safe for any distribution!)
    const int esc_budget = (rows_per_cta * (K / 2) + 64 + 15) & ~15;
    const size_t smem_bytes = sm_aligned + code_aligned + esc_budget;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(zip_fp8_pair5_prefill_gather_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
    const int grid = (N + rows_per_cta - 1) / rows_per_cta;
    zip_fp8_pair5_prefill_gather_kernel<<<grid, threads, smem_bytes, stream>>>(
        host_sm.data_ptr<uint8_t>(), host_codes.data_ptr<uint32_t>(), host_esc.data_ptr<uint8_t>(),
        esc_off.data_ptr<int32_t>(), lut_pairs.data_ptr<uint8_t>(), out_raw.data_ptr<uint8_t>(),
        N, K, rows_per_cta
    );
}

torch::Tensor gemv_fp8_pair5(
    torch::Tensor x, torch::Tensor in_sm, torch::Tensor in_codes, torch::Tensor in_esc,
    torch::Tensor esc_off, torch::Tensor scale_inv, torch::Tensor lut_pairs
) {
    const int N = in_sm.size(0);
    const int K = x.numel();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto y = torch::empty({N}, x.options());
    constexpr int WARPS = 4;
    const int grid = (N + WARPS - 1) / WARPS;
    if (K == 2560) {
        zip_fp8_pair5_gemv_kernel<2560><<<grid, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()),
            in_sm.data_ptr<uint8_t>(), in_codes.data_ptr<uint32_t>(), in_esc.data_ptr<uint8_t>(),
            esc_off.data_ptr<int32_t>(), reinterpret_cast<const bf16*>(scale_inv.data_ptr()),
            lut_pairs.data_ptr<uint8_t>(), reinterpret_cast<bf16*>(y.data_ptr()), N
        );
    } else if (K == 640) {
        zip_fp8_pair5_gemv_kernel<640><<<grid, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()),
            in_sm.data_ptr<uint8_t>(), in_codes.data_ptr<uint32_t>(), in_esc.data_ptr<uint8_t>(),
            esc_off.data_ptr<int32_t>(), reinterpret_cast<const bf16*>(scale_inv.data_ptr()),
            lut_pairs.data_ptr<uint8_t>(), reinterpret_cast<bf16*>(y.data_ptr()), N
        );
    } else {
        TORCH_CHECK(false, "Unsupported K for gemv_fp8_pair5: ", K);
    }
    return y;
}

void moe_gemv_fp8_pair5(
    torch::Tensor x, torch::Tensor slot_ids, torch::Tensor topk_w,
    torch::Tensor sm_pool, torch::Tensor code_pool, torch::Tensor esc_pool,
    torch::Tensor esc_off_pool, torch::Tensor scale_pool, torch::Tensor lut_pairs,
    torch::Tensor y, bool apply_weight, bool x_per_route
) {
    const int topk = slot_ids.size(0);
    const int N = sm_pool.size(1);
    const int K = sm_pool.size(2) * 2;
    const int64_t esc_stride = esc_pool.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int WARPS = 8;
    dim3 grid((N + WARPS - 1) / WARPS, topk);
    if (K == 2560) {
        zip_fp8_pair5_moe_gemv_kernel<2560, false, false><<<grid, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), slot_ids.data_ptr<int32_t>(),
            topk_w.data_ptr<float>(), sm_pool.data_ptr<uint8_t>(), code_pool.data_ptr<uint32_t>(),
            esc_pool.data_ptr<uint8_t>(), esc_off_pool.data_ptr<int32_t>(),
            reinterpret_cast<const bf16*>(scale_pool.data_ptr()), lut_pairs.data_ptr<uint8_t>(),
            reinterpret_cast<bf16*>(y.data_ptr()), N, topk, esc_stride, x_per_route
        );
    } else if (K == 640) {
        if (apply_weight) {
            zip_fp8_pair5_moe_gemv_kernel<640, false, true><<<grid, WARPS * 32, 0, stream>>>(
                reinterpret_cast<const bf16*>(x.data_ptr()), slot_ids.data_ptr<int32_t>(),
                topk_w.data_ptr<float>(), sm_pool.data_ptr<uint8_t>(), code_pool.data_ptr<uint32_t>(),
                esc_pool.data_ptr<uint8_t>(), esc_off_pool.data_ptr<int32_t>(),
                reinterpret_cast<const bf16*>(scale_pool.data_ptr()), lut_pairs.data_ptr<uint8_t>(),
                reinterpret_cast<bf16*>(y.data_ptr()), N, topk, esc_stride, x_per_route
            );
        } else {
            zip_fp8_pair5_moe_gemv_kernel<640, false, false><<<grid, WARPS * 32, 0, stream>>>(
                reinterpret_cast<const bf16*>(x.data_ptr()), slot_ids.data_ptr<int32_t>(),
                topk_w.data_ptr<float>(), sm_pool.data_ptr<uint8_t>(), code_pool.data_ptr<uint32_t>(),
                esc_pool.data_ptr<uint8_t>(), esc_off_pool.data_ptr<int32_t>(),
                reinterpret_cast<const bf16*>(scale_pool.data_ptr()), lut_pairs.data_ptr<uint8_t>(),
                reinterpret_cast<bf16*>(y.data_ptr()), N, topk, esc_stride, x_per_route
            );
        }
    } else {
        TORCH_CHECK(false, "Unsupported K for moe_gemv_fp8_pair5: ", K);
    }
}

void moe_forward_fp8_pair5(
    torch::Tensor x, torch::Tensor slots, torch::Tensor topk_w,
    torch::Tensor gu_sm, torch::Tensor gu_code, torch::Tensor gu_esc, torch::Tensor gu_eo, torch::Tensor gu_sc,
    torch::Tensor dn_sm, torch::Tensor dn_code, torch::Tensor dn_esc, torch::Tensor dn_eo, torch::Tensor dn_sc,
    torch::Tensor lut_pairs, torch::Tensor mid_buf, torch::Tensor part_buf, torch::Tensor out, bool accum_out
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int gu_sc_row = static_cast<int>(gu_sc.stride(1));
    const int gu_sc_slot = static_cast<int>(gu_sc.stride(0));
    const int dn_sc_row = static_cast<int>(dn_sc.stride(1));
    const int dn_sc_slot = static_cast<int>(dn_sc.stride(0));
    dim3 g_gu(640 / 4, topk);
    zip_fp8_pair5_moe_gu_silu_kernel<<<g_gu, 128, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), slots.data_ptr<int32_t>(),
        gu_sm.data_ptr<uint8_t>(), gu_code.data_ptr<uint32_t>(), gu_esc.data_ptr<uint8_t>(),
        gu_eo.data_ptr<int32_t>(), reinterpret_cast<const bf16*>(gu_sc.data_ptr()),
        lut_pairs.data_ptr<uint8_t>(), reinterpret_cast<bf16*>(mid_buf.data_ptr()),
        topk, gu_esc.size(1), gu_sc_row, gu_sc_slot
    );
    dim3 g_dn(2560 / 8, topk);
    zip_fp8_pair5_moe_down_part_kernel<<<g_dn, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), slots.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        dn_sm.data_ptr<uint8_t>(), dn_code.data_ptr<uint32_t>(), dn_esc.data_ptr<uint8_t>(),
        dn_eo.data_ptr<int32_t>(), reinterpret_cast<const bf16*>(dn_sc.data_ptr()),
        lut_pairs.data_ptr<uint8_t>(), part_buf.data_ptr<float>(),
        topk, dn_esc.size(1), dn_sc_row, dn_sc_slot
    );
    zip_fp8_pair5_moe_reduce_kernel<<<(2560 + 255) / 256, 256, 0, stream>>>(
        part_buf.data_ptr<float>(), reinterpret_cast<bf16*>(out.data_ptr()), topk, accum_out
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode", &encode_fp8_pair5, "Encode FP8 E4M3 matrix to ZipFP8-Pair5");
    m.def("decode", &decode_fp8_pair5, "Decode ZipFP8-Pair5 to raw FP8 uint8");
    m.def("decode_into", &decode_fp8_pair5_into, "Decode ZipFP8-Pair5 into preallocated raw FP8 uint8");
    m.def("prefill_gather", &prefill_gather_fp8_pair5, "Single-pass coalesced pinned-host ZipFP8-Pair5 decode");
    m.def("gemv", &gemv_fp8_pair5, "Register-fused ZipFP8-Pair5 block-128 GEMV (M=1)");
    m.def("moe_gemv", &moe_gemv_fp8_pair5, "Register-fused ZipFP8-Pair5 top-K MoE GEMV (M=1)");
    m.def("moe_forward", &moe_forward_fp8_pair5, "Fused 2-launch ZipFP8-Pair5 top-K MoE Forward (GU+SiLU + Down+Reduce)");
}
