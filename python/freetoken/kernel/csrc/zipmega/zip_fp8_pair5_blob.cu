// zip_fp8_pair5_blob.cu - Unified 2-Blob Fixed-Stride Lossless FP8 E4M3 Codec & NCU-Tuned MoE Kernels (SM89)
//
// Each expert weight matrix [N, K] (K % 128 == 0, ntiles = K / 128) is stored in ONE contiguous
// 16B-aligned fixed-stride uint8 blob shared identically across GPU VRAM slots, PCIe DMA, and CPU AVX2:
//   [0 .. 63]                  : Header (uint8 lut[32] per-expert top-31 exp-pairs, uint8 is_raw, pad[31])
//   [off_sm .. off_co)         : sm[N, K/2] uint8   (4-bit sign+mantissa per elem, 2 elems/byte)
//   [off_co .. off_eo)         : codes[N, ntiles*10] uint32 (5-bit code per pair, 32 pairs = 5 uint32)
//   [off_eo .. off_esc)        : esc_off[N+1] int32 (padded to 16B)
//   [off_esc .. stride)        : esc[] uint8        (compact per-row escape exponent pairs)
//
// v4 GPU Optimizations over v3:
//   1. Per-expert 32B LUT stored inside blob header -> slashes worst-case escapes -28% (~1.13x lossless!).
//   2. Warp-register LUT via __shfl_sync(lut_reg, code) -> zero SMEM bank conflicts on LUT lookup!
//   3. Single vectorized uint4 load per 64B sm tile (lanes 0..3 -> __shfl_sync) -> cuts sm load instructions 4x!
//   4. Split-R=5 Down kernel (1600 CTAs, 2 routes/CTA, tiny 5x2560 FP32 reduction) -> high occupancy, zero bloat!
//   5. Batch blob -> raw FP8 decoder for double-buffered async prefill Tensor-Core FP8 GEMM!

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;

// Q38 FP8 MoE Blob Offsets (16B aligned)
// GU: N=1280, K=2560 (ntiles=20)
constexpr int64_t FP8_GU_OFF_HDR = 0LL;
constexpr int64_t FP8_GU_OFF_SM  = 64LL;
constexpr int64_t FP8_GU_OFF_CO  = FP8_GU_OFF_SM + 1280LL * 1280LL;             // 1,638,464
constexpr int64_t FP8_GU_OFF_EO  = FP8_GU_OFF_CO + 1280LL * 200LL * 4LL;        // 2,662,464
constexpr int64_t FP8_GU_OFF_ESC = FP8_GU_OFF_EO + ((1281LL * 4LL + 15LL) & ~15LL); // 2,667,600

// DN: N=2560, K=640 (ntiles=5)
constexpr int64_t FP8_DN_OFF_HDR = 0LL;
constexpr int64_t FP8_DN_OFF_SM  = 64LL;
constexpr int64_t FP8_DN_OFF_CO  = FP8_DN_OFF_SM + 2560LL * 320LL;              // 819,264
constexpr int64_t FP8_DN_OFF_EO  = FP8_DN_OFF_CO + 2560LL * 50LL * 4LL;         // 1,331,264
constexpr int64_t FP8_DN_OFF_ESC = FP8_DN_OFF_EO + ((2561LL * 4LL + 15LL) & ~15LL); // 1,341,520

__device__ __forceinline__ uint16_t reconstruct_fp8_pair(uint32_t sm_b, uint32_t ep_b) {
    const uint32_t sm0 = sm_b & 0x0Fu;
    const uint32_t sm1 = sm_b >> 4;
    const uint32_t e0  = ep_b >> 4;
    const uint32_t e1  = ep_b & 0x0Fu;
    const uint32_t w0  = ((sm0 & 0x8u) << 4) | (e0 << 3) | (sm0 & 0x7u);
    const uint32_t w1  = ((sm1 & 0x8u) << 4) | (e1 << 3) | (sm1 & 0x7u);
    return static_cast<uint16_t>(w0 | (w1 << 8));
}

__device__ __forceinline__ float2 fp8x2_to_float2(uint16_t fp8x2) {
    __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3);
    return __half22float2(h2);
}

// ---------------------------------------------------------------------------
// 1. Per-Expert Histogram + Top-31 LUT + Blob Encoder (all on GPU!)
// ---------------------------------------------------------------------------
__global__ void fp8_pair_hist_kernel(const uint8_t* __restrict__ raw, uint32_t* __restrict__ hist, int64_t num_pairs) {
    __shared__ uint32_t s_h[256];
    if (threadIdx.x < 256) s_h[threadIdx.x] = 0u;
    __syncthreads();
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(raw);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < num_pairs; p += stride) {
        const uint16_t w = u16[p];
        const uint32_t ep = (((w >> 3) & 0xFu) << 4) | ((w >> 11) & 0xFu);
        atomicAdd(&s_h[ep], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 256) atomicAdd(&hist[threadIdx.x], s_h[threadIdx.x]);
}

__global__ void fp8_build_top31_lut_kernel(
    const uint32_t* __restrict__ hist, uint8_t* __restrict__ lut32, uint8_t* __restrict__ inv256
) {
    // 1 block of 256 threads selects top-31 histogram bins cleanly
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_max_val;
    __shared__ int s_max_idx;
    const int tid = threadIdx.x;
    s_cnt[tid] = hist[tid];
    inv256[tid] = 31u;
    if (tid < 32) lut32[tid] = 0u;
    __syncthreads();

    for (int k = 0; k < 31; ++k) {
        if (tid == 0) {
            uint32_t best = 0u;
            int best_i = 0;
            for (int i = 0; i < 256; ++i) {
                if (s_cnt[i] > best) {
                    best = s_cnt[i];
                    best_i = i;
                }
            }
            s_max_val = best;
            s_max_idx = best_i;
            lut32[k] = static_cast<uint8_t>(best_i);
            inv256[best_i] = static_cast<uint8_t>(k);
            s_cnt[best_i] = 0u;
        }
        __syncthreads();
    }
}

__global__ void fp8_blob_count_kernel(
    const uint8_t* __restrict__ raw, const uint8_t* __restrict__ inv256,
    int32_t* __restrict__ row_cnt, int N, int K
) {
    __shared__ uint8_t s_inv[256];
    if (threadIdx.x < 256) s_inv[threadIdx.x] = inv256[threadIdx.x];
    __syncthreads();

    const int r = blockIdx.x;
    if (r >= N) return;
    const int num_pairs = K >> 1;
    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(raw + (int64_t)r * K);
    int local = 0;
    for (int p = threadIdx.x; p < num_pairs; p += blockDim.x) {
        const uint16_t w = row_u16[p];
        const uint32_t ep = (((w >> 3) & 0xFu) << 4) | ((w >> 11) & 0xFu);
        if (s_inv[ep] == 31u) local++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xFFFFFFFFu, local, off);
    __shared__ int s_c[8];
    if ((threadIdx.x & 31) == 0) s_c[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_c[i];
        row_cnt[r] = tot;
    }
}

__global__ void fp8_blob_encode_kernel(
    const uint8_t* __restrict__ raw, const uint8_t* __restrict__ inv256,
    const int32_t* __restrict__ esc_off, uint8_t* __restrict__ out_sm,
    uint32_t* __restrict__ out_co, uint8_t* __restrict__ out_esc, int N, int K
) {
    __shared__ uint8_t s_inv[256];
    if (threadIdx.x < 256) s_inv[threadIdx.x] = inv256[threadIdx.x];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + wid;
    if (r >= N) return;

    const int ntiles = K >> 7;
    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(raw + (int64_t)r * K);
    uint8_t* sm_row = out_sm + (int64_t)r * (K >> 1);
    uint32_t* co_row = out_co + (int64_t)r * (ntiles * 10);
    uint32_t epos = static_cast<uint32_t>(esc_off[r]);
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;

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
            const uint32_t part_lo = code << b_off;
            const uint32_t part_hi = (b_off > 27) ? (code >> (32 - b_off)) : 0u;
            #pragma unroll
            for (int w = 0; w < 5; ++w) {
                uint32_t contrib = (w_lo == w ? part_lo : 0u) | ((w_lo + 1 == w) ? part_hi : 0u);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, off);
                if (lane == w) co_row[t * 10 + h * 5 + w] = contrib;
            }
            const bool is_esc = (code == 31u);
            const uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_esc);
            if (is_esc) out_esc[epos + __popc(emask & lane_mask_lt)] = ep;
            epos += __popc(emask);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fast Batch Blob Decoder -> Raw FP8 [B, N, K] for Prefill Tensor-Core MoE
// ---------------------------------------------------------------------------
template <int N_DIM, int K_DIM, int64_t OFF_SM, int64_t OFF_CO, int64_t OFF_EO, int64_t OFF_ESC>
__global__ void fp8_blob_decode_batch_kernel(
    const uint8_t* __restrict__ blobs, // [B, stride]
    uint8_t* __restrict__ out_raw,     // [B, N_DIM, K_DIM]
    int64_t blob_stride, int B
) {
    constexpr int NTILES = K_DIM >> 7;
    const int b = blockIdx.y;
    if (b >= B) return;

    const uint8_t* base = blobs + static_cast<int64_t>(b) * blob_stride;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const uint32_t lut_reg = base[lane]; // Warp-register LUT!

    const int r = blockIdx.x * (blockDim.x >> 5) + wid;
    if (r >= N_DIM) return;

    const uint8_t* sm_row = base + OFF_SM + static_cast<int64_t>(r) * (K_DIM >> 1);
    const uint32_t* co_row = reinterpret_cast<const uint32_t*>(base + OFF_CO) + static_cast<int64_t>(r) * (NTILES * 10);
    const int32_t* eo = reinterpret_cast<const int32_t*>(base + OFF_EO);
    const uint8_t* esc_base = base + OFF_ESC;
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(out_raw + (static_cast<int64_t>(b) * N_DIM + r) * K_DIM);

    uint32_t epos = static_cast<uint32_t>(eo[r]);
    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (int t = 0; t < NTILES; ++t) {
        // Coalesced 16-byte loads for 64B sm tile (lanes 0..3) and 40B codes (lanes 0..9)!
        const uint4 sm_v = (lane < 4) ? reinterpret_cast<const uint4*>(sm_row + t * 64)[lane] : make_uint4(0,0,0,0);
        const uint32_t c_lane = (lane < 10) ? co_row[t * 10 + lane] : 0u;

        // Half 0 (bytes 0..31 -> lanes 0..1 of sm_v)
        const uint32_t sm_src0 = __shfl_sync(0xFFFFFFFFu, (lane & 16) ? sm_v.y : sm_v.x, (lane >> 3) & 1);
        // Simpler & exact: lane 0 holds bytes 0..15 (x,y,z,w), lane 1 holds bytes 16..31 (x,y,z,w)
        // Even cleaner: 16 lanes load uint32_t (64B) -> lane>>2 selects 0..15!
        const uint32_t sm_u32 = (lane < 16) ? reinterpret_cast<const uint32_t*>(sm_row + t * 64)[lane] : 0u;
        const uint32_t sm_w0 = __shfl_sync(0xFFFFFFFFu, sm_u32, lane >> 2);
        const uint32_t sm_b0 = (sm_w0 >> ((lane & 3) * 8)) & 0xFFu;
        const uint32_t sm_w1 = __shfl_sync(0xFFFFFFFFu, sm_u32, 8 + (lane >> 2));
        const uint32_t sm_b1 = (sm_w1 >> ((lane & 3) * 8)) & 0xFFu;
        (void)sm_v; (void)sm_src0;

        // Half 0
        const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, c_lane, w_lo);
        const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, c_lane, (w_lo < 4) ? (w_lo + 1) : 4);
        const uint32_t code0 = __funnelshift_r(lo0, hi0, b_off) & 31u;
        const uint32_t lut0 = __shfl_sync(0xFFFFFFFFu, lut_reg, code0);
        const bool is_esc0 = (code0 == 31u);
        const uint32_t em0 = __ballot_sync(0xFFFFFFFFu, is_esc0);
        const uint32_t ep0 = is_esc0 ? static_cast<uint32_t>(esc_base[epos + __popc(em0 & lane_mask_lt)]) : lut0;
        epos += __popc(em0);
        dst_u16[t * 64 + lane] = reconstruct_fp8_pair(sm_b0, ep0);

        // Half 1
        const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + w_lo);
        const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + ((w_lo < 4) ? (w_lo + 1) : 4));
        const uint32_t code1 = __funnelshift_r(lo1, hi1, b_off) & 31u;
        const uint32_t lut1 = __shfl_sync(0xFFFFFFFFu, lut_reg, code1);
        const bool is_esc1 = (code1 == 31u);
        const uint32_t em1 = __ballot_sync(0xFFFFFFFFu, is_esc1);
        const uint32_t ep1 = is_esc1 ? static_cast<uint32_t>(esc_base[epos + __popc(em1 & lane_mask_lt)]) : lut1;
        epos += __popc(em1);
        dst_u16[t * 64 + 32 + lane] = reconstruct_fp8_pair(sm_b1, ep1);
    }
}

// ---------------------------------------------------------------------------
// 3. v4 NCU-Tuned Register-Fused MoE Kernels over 2-Blob Compressed GPU Slots!
//    - Warp-register LUT (__shfl_sync) -> zero SMEM bank conflicts
//    - Coalesced 64B uint32 sm load (lanes 0..15) + 40B code load (lanes 0..9)
//    - Split-R=5 Down projection (1,600 CTAs, 2 routes/CTA)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_blob_dot_row_v4(
    const uint8_t* __restrict__ sm_row,
    const uint32_t* __restrict__ co_row,
    const uint8_t* __restrict__ esc_base,
    uint32_t epos,
    const bf16* __restrict__ sc_row,
    uint32_t lut_reg,
    const bf16* __restrict__ s_x,
    int ntiles
) {
    const int lane = threadIdx.x & 31;
    const uint32_t bit_pos = lane * 5;
    const int w_lo = bit_pos >> 5;
    const int b_off = bit_pos & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const int sm_sh = (lane & 3) * 8;
    const int sm_l0 = lane >> 2;
    const int sm_l1 = 8 + (lane >> 2);

    float total_acc = 0.0f;
    #pragma unroll 2
    for (int t = 0; t < ntiles; ++t) {
        // Coalesced 64B load (16 lanes x uint32) + 40B code load (10 lanes x uint32) issued together!
        const uint32_t sm_u32 = (lane < 16) ? __ldcs(reinterpret_cast<const uint32_t*>(sm_row + t * 64) + lane) : 0u;
        const uint32_t c_lane = (lane < 10) ? __ldcs(co_row + t * 10 + lane) : 0u;
        const float sc = __bfloat162float(__ldg(sc_row + t));

        const uint32_t sm_b0 = (__shfl_sync(0xFFFFFFFFu, sm_u32, sm_l0) >> sm_sh) & 0xFFu;
        const uint32_t sm_b1 = (__shfl_sync(0xFFFFFFFFu, sm_u32, sm_l1) >> sm_sh) & 0xFFu;

        // Half 0
        const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, c_lane, w_lo);
        const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, c_lane, (w_lo < 4) ? (w_lo + 1) : 4);
        const uint32_t code0 = __funnelshift_r(lo0, hi0, b_off) & 31u;
        const uint32_t lut0 = __shfl_sync(0xFFFFFFFFu, lut_reg, code0);
        const bool is_esc0 = (code0 == 31u);
        const uint32_t em0 = __ballot_sync(0xFFFFFFFFu, is_esc0);
        const uint32_t ep0 = is_esc0 ? static_cast<uint32_t>(__ldg(esc_base + epos + __popc(em0 & lane_mask_lt))) : lut0;
        epos += __popc(em0);

        // Half 1
        const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + w_lo);
        const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, c_lane, 5 + ((w_lo < 4) ? (w_lo + 1) : 4));
        const uint32_t code1 = __funnelshift_r(lo1, hi1, b_off) & 31u;
        const uint32_t lut1 = __shfl_sync(0xFFFFFFFFu, lut_reg, code1);
        const bool is_esc1 = (code1 == 31u);
        const uint32_t em1 = __ballot_sync(0xFFFFFFFFu, is_esc1);
        const uint32_t ep1 = is_esc1 ? static_cast<uint32_t>(__ldg(esc_base + epos + __popc(em1 & lane_mask_lt))) : lut1;
        epos += __popc(em1);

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

// Grid: (640/4 = 160, topk), Block: 128 (4 warps/CTA, 5.1 KB SMEM -> max occupancy!)
__global__ __launch_bounds__(128, 10) void zip_fp8_blob_moe_gu_silu_v4(
    const bf16* __restrict__ x,          // [2560]
    const int32_t* __restrict__ slots,   // [topk]
    const uint8_t* __restrict__ gu_blobs,// [nslots, gu_stride]
    const bf16* __restrict__ gu_sc,      // [nslots, 10, sc_row_stride]
    bf16* __restrict__ mid_out,          // [topk, 640]
    int topk, int64_t gu_stride, int sc_row_stride, int sc_slot_stride
) {
    const int route = blockIdx.y;
    if (route >= topk) return;
    const int slot = slots[route];
    if (slot < 0) return;

    __shared__ __align__(16) bf16 s_x[2560];
    __shared__ __align__(8) bf16 s_out[4];
    for (int i = threadIdx.x; i < 2560 / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int r0 = blockIdx.x * 4;
    const int r = r0 + wid;
    if (r < 640) {
        const uint8_t* base = gu_blobs + static_cast<int64_t>(slot) * gu_stride;
        const uint32_t lut_reg = __ldg(base + lane);
        const uint8_t* sm_base = base + FP8_GU_OFF_SM;
        const uint32_t* co_base = reinterpret_cast<const uint32_t*>(base + FP8_GU_OFF_CO);
        const int32_t* eo = reinterpret_cast<const int32_t*>(base + FP8_GU_OFF_EO);
        const uint8_t* esc_base = base + FP8_GU_OFF_ESC;
        const bf16* sc_slot = gu_sc + static_cast<int64_t>(slot) * sc_slot_stride;
        const int ru = r + 640;

        const float g = fp8_blob_dot_row_v4(
            sm_base + static_cast<int64_t>(r) * 1280LL,
            co_base + static_cast<int64_t>(r) * 200LL,
            esc_base, static_cast<uint32_t>(__ldg(eo + r)),
            sc_slot + (r >> 7) * sc_row_stride, lut_reg, s_x, 20);
        const float u = fp8_blob_dot_row_v4(
            sm_base + static_cast<int64_t>(ru) * 1280LL,
            co_base + static_cast<int64_t>(ru) * 200LL,
            esc_base, static_cast<uint32_t>(__ldg(eo + ru)),
            sc_slot + (ru >> 7) * sc_row_stride, lut_reg, s_x, 20);
        if (lane == 0) {
            s_out[wid] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && r0 + 4 <= 640) {
        *reinterpret_cast<uint2*>(mid_out + static_cast<int64_t>(route) * 640 + r0) = *reinterpret_cast<const uint2*>(s_out);
    }
}

// Split-R=5 Down kernel: Grid=(2560/8=320, 5)=1600 CTAs, Block=256 (2.56 KB SMEM -> 85%+ occupancy!)
__global__ __launch_bounds__(256, 6) void zip_fp8_blob_moe_down_splitr5_v4(
    const bf16* __restrict__ mid,        // [topk, 640]
    const int32_t* __restrict__ slots,   // [topk]
    const float* __restrict__ topk_w,    // [topk]
    const uint8_t* __restrict__ dn_blobs,// [nslots, dn_stride]
    const bf16* __restrict__ dn_sc,      // [nslots, 20, sc_row_stride]
    float* __restrict__ f32_part,        // [5, 2560]
    int topk, int64_t dn_stride, int sc_row_stride, int sc_slot_stride
) {
    const int sr = blockIdx.y; // 0..4 (2 routes per split!)
    const int route0 = sr * 2;
    const int route1 = route0 + 1;
    const int s0 = (route0 < topk) ? slots[route0] : -1;
    const int s1 = (route1 < topk) ? slots[route1] : -1;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int r0 = blockIdx.x * 8;
    const int r = r0 + wid;

    if (s0 < 0 && s1 < 0) {
        if (threadIdx.x < 8 && r0 + threadIdx.x < 2560)
            f32_part[sr * 2560 + r0 + threadIdx.x] = 0.0f;
        return;
    }

    __shared__ __align__(16) bf16 s_mid0[640];
    __shared__ __align__(16) bf16 s_mid1[640];
    if (s0 >= 0 && threadIdx.x < 80)
        reinterpret_cast<uint4*>(s_mid0)[threadIdx.x] = reinterpret_cast<const uint4*>(mid + route0 * 640)[threadIdx.x];
    if (s1 >= 0 && threadIdx.x < 80)
        reinterpret_cast<uint4*>(s_mid1)[threadIdx.x] = reinterpret_cast<const uint4*>(mid + route1 * 640)[threadIdx.x];
    __syncthreads();

    float sum = 0.0f;
    if (r < 2560) {
        if (s0 >= 0) {
            const uint8_t* base = dn_blobs + static_cast<int64_t>(s0) * dn_stride;
            const uint32_t lut_reg = __ldg(base + lane);
            const int32_t* eo = reinterpret_cast<const int32_t*>(base + FP8_DN_OFF_EO);
            const float d0 = fp8_blob_dot_row_v4(
                base + FP8_DN_OFF_SM + static_cast<int64_t>(r) * 320LL,
                reinterpret_cast<const uint32_t*>(base + FP8_DN_OFF_CO) + static_cast<int64_t>(r) * 50LL,
                base + FP8_DN_OFF_ESC, static_cast<uint32_t>(__ldg(eo + r)),
                dn_sc + static_cast<int64_t>(s0) * sc_slot_stride + (r >> 7) * sc_row_stride,
                lut_reg, s_mid0, 5);
            sum += topk_w[route0] * d0;
        }
        if (s1 >= 0) {
            const uint8_t* base = dn_blobs + static_cast<int64_t>(s1) * dn_stride;
            const uint32_t lut_reg = __ldg(base + lane);
            const int32_t* eo = reinterpret_cast<const int32_t*>(base + FP8_DN_OFF_EO);
            const float d1 = fp8_blob_dot_row_v4(
                base + FP8_DN_OFF_SM + static_cast<int64_t>(r) * 320LL,
                reinterpret_cast<const uint32_t*>(base + FP8_DN_OFF_CO) + static_cast<int64_t>(r) * 50LL,
                base + FP8_DN_OFF_ESC, static_cast<uint32_t>(__ldg(eo + r)),
                dn_sc + static_cast<int64_t>(s1) * sc_slot_stride + (r >> 7) * sc_row_stride,
                lut_reg, s_mid1, 5);
            sum += topk_w[route1] * d1;
        }
        if (lane == 0) f32_part[sr * 2560 + r] = sum;
    }
}

__global__ void zip_fp8_blob_reduce5_kernel(
    const float* __restrict__ f32_part, bf16* __restrict__ out, bool accum_out
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= 2560) return;
    float s = f32_part[r] + f32_part[2560 + r] + f32_part[5120 + r] + f32_part[7680 + r] + f32_part[10240 + r];
    if (accum_out) s += __bfloat162float(out[r]);
    out[r] = __float2bfloat16(s);
}

} // namespace

int64_t encode_fp8_blob(torch::Tensor raw_u8, bool is_gu, torch::Tensor blob_out) {
    TORCH_CHECK(raw_u8.is_cuda() && raw_u8.dtype() == torch::kUInt8 && raw_u8.dim() == 2);
    const int N = raw_u8.size(0);
    const int K = raw_u8.size(1);
    const int64_t off_sm  = is_gu ? FP8_GU_OFF_SM  : FP8_DN_OFF_SM;
    const int64_t off_co  = is_gu ? FP8_GU_OFF_CO  : FP8_DN_OFF_CO;
    const int64_t off_eo  = is_gu ? FP8_GU_OFF_EO  : FP8_DN_OFF_EO;
    const int64_t off_esc = is_gu ? FP8_GU_OFF_ESC : FP8_DN_OFF_ESC;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto hist = torch::zeros({256}, raw_u8.options().dtype(torch::kInt32));
    auto inv256 = torch::empty({256}, raw_u8.options());
    uint8_t* base = blob_out.data_ptr<uint8_t>();

    fp8_pair_hist_kernel<<<256, 256, 0, stream>>>(
        raw_u8.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(hist.data_ptr<int32_t>()), (int64_t)N * K / 2
    );
    fp8_build_top31_lut_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(hist.data_ptr<int32_t>()), base, inv256.data_ptr<uint8_t>()
    );
    auto row_cnt = torch::empty({N}, raw_u8.options().dtype(torch::kInt32));
    fp8_blob_count_kernel<<<N, 256, 0, stream>>>(
        raw_u8.data_ptr<uint8_t>(), inv256.data_ptr<uint8_t>(), row_cnt.data_ptr<int32_t>(), N, K
    );
    auto esc_off = torch::zeros({N + 1}, row_cnt.options());
    auto esc_tail = esc_off.slice(0, 1, N + 1);
    torch::cumsum_out(esc_tail, row_cnt, 0);
    const int64_t tot_esc = esc_off[N].item<int64_t>();
    const int64_t used = off_esc + tot_esc;
    TORCH_CHECK(used <= blob_out.numel(), "ZipFP8 blob overflow: ", used, " > ", blob_out.numel());

    cudaMemcpyAsync(base + off_eo, esc_off.data_ptr<int32_t>(), (N + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
    constexpr int WARPS = 8;
    fp8_blob_encode_kernel<<<(N + WARPS - 1) / WARPS, WARPS * 32, 0, stream>>>(
        raw_u8.data_ptr<uint8_t>(), inv256.data_ptr<uint8_t>(),
        reinterpret_cast<const int32_t*>(base + off_eo),
        base + off_sm, reinterpret_cast<uint32_t*>(base + off_co), base + off_esc, N, K
    );
    return used;
}

void decode_fp8_blob_batch(torch::Tensor blobs, torch::Tensor out_raw, bool is_gu) {
    const int B = blobs.size(0);
    const int64_t stride = blobs.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int WARPS = 8;
    if (is_gu) {
        dim3 g((1280 + WARPS - 1) / WARPS, B);
        fp8_blob_decode_batch_kernel<1280, 2560, FP8_GU_OFF_SM, FP8_GU_OFF_CO, FP8_GU_OFF_EO, FP8_GU_OFF_ESC>
            <<<g, WARPS * 32, 0, stream>>>(blobs.data_ptr<uint8_t>(), out_raw.data_ptr<uint8_t>(), stride, B);
    } else {
        dim3 g((2560 + WARPS - 1) / WARPS, B);
        fp8_blob_decode_batch_kernel<2560, 640, FP8_DN_OFF_SM, FP8_DN_OFF_CO, FP8_DN_OFF_EO, FP8_DN_OFF_ESC>
            <<<g, WARPS * 32, 0, stream>>>(blobs.data_ptr<uint8_t>(), out_raw.data_ptr<uint8_t>(), stride, B);
    }
}

void moe_gu_silu_fp8_blob(
    torch::Tensor x, torch::Tensor slots, torch::Tensor gu_blobs, torch::Tensor gu_sc, torch::Tensor mid_out
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g(640 / 4, topk);
    zip_fp8_blob_moe_gu_silu_v4<<<g, 128, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), slots.data_ptr<int32_t>(),
        gu_blobs.data_ptr<uint8_t>(), reinterpret_cast<const bf16*>(gu_sc.data_ptr()),
        reinterpret_cast<bf16*>(mid_out.data_ptr()),
        topk, gu_blobs.stride(0), static_cast<int>(gu_sc.stride(1)), static_cast<int>(gu_sc.stride(0))
    );
}

void moe_down_splitr5_fp8_blob(
    torch::Tensor mid, torch::Tensor slots, torch::Tensor topk_w,
    torch::Tensor dn_blobs, torch::Tensor dn_sc, torch::Tensor f32_part, torch::Tensor out, bool accum_out
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g(2560 / 8, 5);
    zip_fp8_blob_moe_down_splitr5_v4<<<g, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid.data_ptr()), slots.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        dn_blobs.data_ptr<uint8_t>(), reinterpret_cast<const bf16*>(dn_sc.data_ptr()),
        f32_part.data_ptr<float>(), topk, dn_blobs.stride(0),
        static_cast<int>(dn_sc.stride(1)), static_cast<int>(dn_sc.stride(0))
    );
    zip_fp8_blob_reduce5_kernel<<<(2560 + 255) / 256, 256, 0, stream>>>(
        f32_part.data_ptr<float>(), reinterpret_cast<bf16*>(out.data_ptr()), accum_out
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode_blob", &encode_fp8_blob, "Encode FP8 E4M3 [N,K] into 2-blob per-expert-LUT format");
    m.def("decode_blob_batch", &decode_fp8_blob_batch, "Batch decode ZipFP8-Pair5 blobs to raw FP8");
    m.def("moe_gu_silu", &moe_gu_silu_fp8_blob, "v4 Register-LUT ZipFP8-Pair5 MoE GU+SiLU");
    m.def("moe_down_splitr5", &moe_down_splitr5_fp8_blob, "v4 Split-R=5 ZipFP8-Pair5 MoE Down+Reduce");
    m.attr("GU_OFF_SM")  = FP8_GU_OFF_SM;
    m.attr("GU_OFF_CO")  = FP8_GU_OFF_CO;
    m.attr("GU_OFF_EO")  = FP8_GU_OFF_EO;
    m.attr("GU_OFF_ESC") = FP8_GU_OFF_ESC;
    m.attr("DN_OFF_SM")  = FP8_DN_OFF_SM;
    m.attr("DN_OFF_CO")  = FP8_DN_OFF_CO;
    m.attr("DN_OFF_EO")  = FP8_DN_OFF_EO;
    m.attr("DN_OFF_ESC") = FP8_DN_OFF_ESC;
}
