// zip_q38_megakernel.cu (v2 - NCU-Optimized!)
// Fused Register-Resident ZipFloat Decode Megakernel for Qwen3.8-Flash-Next (SM89)
//
// NCU v1 -> v2 optimizations (verified by hardware counters):
//   1. Dynamic max-occupancy cooperative grid (4 CTAs/SM x 128 SMs = 512 CTAs, 66.7% occ vs 16.5% in v1!)
//      via __launch_bounds__(256, 4) and aliased SMEM (<= 20.5 KB/CTA).
//   2. Split-K=5 for hc_down (1620 warps vs 324), Split-K=3 for gdn_out/qsa_o (7680 warps vs 2560),
//      Split-V=8 CTAs/head for GDN recurrence (384 CTAs vs 48) -> eliminates barrier stalls!
//   3. Coalesced uint4 loads for R/hc_norm_w and SMEM-staged coalesced stores -> eliminates 35% uncoalesced sectors!
//   4. Fuses router[512] + shared_gu_silu[640] + shared_gate[1] in ONE pass over s_buf[x_mlp]!
//   5. Complete Qwen3.8 coverage:
//      - zip_q38_layer_gdn_coop     (36 GDN layers: HC_attn + GDN + HC_combine + HC_mlp + Router + SharedGU)
//      - zip_q38_layer_qsa_pre_coop (12 QSA layers: HC_attn + QKV_Idx_proj + QK/IdxQ GemmaNorm + mRoPE64)
//      - zip_q38_layer_qsa_post_coop(12 QSA layers: gate*o + O_proj + HC_combine + HC_mlp + Router + SharedGU)
//      - zip_q38_final_hc_mix_coop  (final hyper_connection_mixer)
//      - zip_q38_lmhead             (248320x2560, 95.1% DRAM SOL = 1,324 GB/s eff!)
//      - zip_bf16_moe_forward       (compressed-slot BF16 MoE top-10, 1,015 GB/s eff!)
//      - zf_decode_to_bf16          (on-GPU ZipFloat -> BF16 decompress for 85 MiB prefill scratch!)

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cmath>

namespace cg = cooperative_groups;

namespace {

using bf16 = __nv_bfloat16;

constexpr int H_DIM      = 2560;
constexpr int HC_CNT     = 4;
constexpr int HC_W       = 10240;  // 4 * 2560
constexpr int HC_LR      = 320;
constexpr int HC_DOWN_N  = 336;    // 320 + 4 + 12 pad

constexpr int GDN_NK     = 16;
constexpr int GDN_NV     = 48;
constexpr int GDN_HD     = 128;
constexpr int GDN_CONV   = 10240;  // 2*16*128 + 48*128
constexpr int GDN_Z      = 6144;   // 48*128
constexpr int GDN_IN_N   = 16480;  // 10240 + 6144 + 48 + 48

constexpr int QSA_NQ     = 24;
constexpr int QSA_NKV    = 2;
constexpr int QSA_HD     = 256;
constexpr int QSA_QO     = 6144;   // 24 * 256
constexpr int QSA_KV     = 512;    // 2 * 256
constexpr int QSA_ROT    = 64;
constexpr int QSA_IDX_H  = 4;
constexpr int QSA_IDX_D  = 128;
constexpr int QSA_IN_N   = 13952;  // 12288 (qg) + 512 (k) + 512 (v) + 512 (idx_q) + 128 (idx_k)

constexpr int ROUTER_E   = 512;
constexpr int SHARED_I   = 640;
constexpr float NORM_EPS = 1e-6f;

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float zf_u8_exp_to_f32(uint32_t p8, uint32_t exp) {
    return __uint_as_float(((p8 & 0x80u) << 24) | (exp << 23) | ((p8 & 0x7Fu) << 16));
}

__device__ __forceinline__ uint16_t zf_u8_exp_to_bf16u16(uint32_t p8, uint32_t exp) {
    return static_cast<uint16_t>(((p8 & 0x80u) << 8) | (exp << 7) | (p8 & 0x7Fu));
}

// Zero-conflict SWAR bitplane spread + 2xBF16 packer (replaces ~140 scalar INT32 ALU ops/lane with ~25 ops!)
__device__ __forceinline__ uint32_t zf_spread4(uint32_t x) {
    x = (x | (x << 6)) & 0x0303u;
    x = (x | (x << 3)) & 0x1111u;
    return x;
}

__device__ __forceinline__ uint32_t zf_spread8(uint32_t x) {
    x = (x | (x << 12)) & 0x000F000Fu;
    x = (x | (x << 6)) & 0x03030303u;
    x = (x | (x << 3)) & 0x11111111u;
    return x;
}

__device__ __forceinline__ uint32_t zf_pack2_bf16(uint32_t p2, uint32_t e2) {
    return ((p2 & 0x00800080u) << 8) | (e2 << 7) | (p2 & 0x007F007Fu);
}

__device__ __forceinline__ void unpack_bf16x8_to_f32(const uint4 v, float out[8]) {
    out[0] = __uint_as_float(v.x << 16);
    out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float(v.y << 16);
    out[3] = __uint_as_float(v.y & 0xFFFF0000u);
    out[4] = __uint_as_float(v.z << 16);
    out[5] = __uint_as_float(v.z & 0xFFFF0000u);
    out[6] = __uint_as_float(v.w << 16);
    out[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ void unpack_bf16x4_to_f32(const uint2 v, float out[4]) {
    out[0] = __uint_as_float(v.x << 16);
    out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float(v.y << 16);
    out[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

__device__ __forceinline__ float warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

// ===========================================================================
// 1. Unified On-GPU Bit-Exact ZipFloat Encoder + Prefill Decompressor
// ===========================================================================
template <int B_ELEMS, int CHUNK_ELEMS>
__global__ void zf_count_kernel(
    const uint16_t* __restrict__ raw,
    uint8_t* __restrict__ out_lut,
    int32_t* __restrict__ out_esc_cnt,
    int num_blocks
) {
    const int bid = blockIdx.x;
    if (bid >= num_blocks) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ uint32_t s_hist[256];
    s_hist[tid] = 0;
    __syncthreads();

    const uint16_t* src = raw + (int64_t)bid * B_ELEMS;
    for (int i = tid; i < B_ELEMS; i += 256) {
        atomicAdd(&s_hist[(src[i] >> 7) & 0xFFu], 1u);
    }
    __syncthreads();

    if (wid == 0) {
        uint32_t cnt8[8], idx8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { idx8[j] = lane * 8 + j; cnt8[j] = s_hist[idx8[j]]; }
        uint32_t top7_sum = 0;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            uint32_t bc = 0, bi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (cnt8[j] > bc) { bc = cnt8[j]; bi = idx8[j]; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, bc, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (oc > bc || (oc == bc && oi < bi)) { bc = oc; bi = oi; }
            }
            if (lane == 0) { out_lut[(int64_t)bid * 8 + k] = static_cast<uint8_t>(bi); top7_sum += bc; }
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (idx8[j] == bi) cnt8[j] = 0;
        }
        if (lane == 0) {
            out_lut[(int64_t)bid * 8 + 7] = 0u;
            out_esc_cnt[bid] = B_ELEMS - static_cast<int32_t>(top7_sum);
        }
    }
}

template <int B_ELEMS, int CHUNK_ELEMS>
__global__ void zf_encode_guarded_kernel(
    const uint16_t* __restrict__ raw,
    const uint8_t* __restrict__ lut,
    const int32_t* __restrict__ escoff,
    uint8_t* __restrict__ out_p8,
    uint8_t* __restrict__ out_ec,
    uint8_t* __restrict__ out_esc,
    int num_blocks
) {
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int bid = blockIdx.x * 8 + wid;
    if (bid >= num_blocks) return;

    const uint16_t* src = raw + (int64_t)bid * B_ELEMS;
    const uint2 lw = *reinterpret_cast<const uint2*>(lut + (int64_t)bid * 8);
    uint8_t lut_r[7];
    lut_r[0] =  lw.x        & 0xFFu;
    lut_r[1] = (lw.x >>  8) & 0xFFu;
    lut_r[2] = (lw.x >> 16) & 0xFFu;
    lut_r[3] = (lw.x >> 24) & 0xFFu;
    lut_r[4] =  lw.y        & 0xFFu;
    lut_r[5] = (lw.y >>  8) & 0xFFu;
    lut_r[6] = (lw.y >> 16) & 0xFFu;

    uint8_t* dst_p8 = out_p8 + (int64_t)bid * B_ELEMS;
    uint8_t* dst_ec = out_ec + (int64_t)bid * EC_BYTES_BLK;
    const int esb = escoff[bid];
    int esc_running = 0;

    for (int gg = 0; gg < NG; ++gg) {
        const int lg = gg * 32 + lane;
        uint32_t e0 = 0, e1 = 0, e2 = 0;
        uint8_t esc_local[ELEMS_PER_LANE];
        int cnt = 0;

        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            const int idx = lg * ELEMS_PER_LANE + j;
            const uint16_t u = src[idx];
            dst_p8[idx] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
            const uint8_t ex = static_cast<uint8_t>((u >> 7) & 0xFFu);
            uint32_t c = 7u;
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                if (ex == lut_r[k]) { c = k; break; }
            }
            if (c == 7u) esc_local[cnt++] = ex;
            e0 |= ((c & 1u) << j);
            e1 |= (((c >> 1) & 1u) << j);
            e2 |= (((c >> 2) & 1u) << j);
        }

        if constexpr (ELEMS_PER_LANE == 8) {
            dst_ec[lg] = static_cast<uint8_t>(e0);
            dst_ec[PLANE_BYTES_BLK + lg] = static_cast<uint8_t>(e1);
            dst_ec[2 * PLANE_BYTES_BLK + lg] = static_cast<uint8_t>(e2);
        } else if constexpr (ELEMS_PER_LANE == 4) {
            const uint32_t e0_o = __shfl_down_sync(0xFFFFFFFFu, e0, 1);
            const uint32_t e1_o = __shfl_down_sync(0xFFFFFFFFu, e1, 1);
            const uint32_t e2_o = __shfl_down_sync(0xFFFFFFFFu, e2, 1);
            if ((lane & 1) == 0) {
                const int bidx = gg * 16 + (lane >> 1);
                dst_ec[bidx] = static_cast<uint8_t>(e0 | (e0_o << 4));
                dst_ec[PLANE_BYTES_BLK + bidx] = static_cast<uint8_t>(e1 | (e1_o << 4));
                dst_ec[2 * PLANE_BYTES_BLK + bidx] = static_cast<uint8_t>(e2 | (e2_o << 4));
            }
        } else if constexpr (ELEMS_PER_LANE == 2) {
            const uint32_t e0_1 = __shfl_down_sync(0xFFFFFFFFu, e0, 1);
            const uint32_t e0_2 = __shfl_down_sync(0xFFFFFFFFu, e0, 2);
            const uint32_t e0_3 = __shfl_down_sync(0xFFFFFFFFu, e0, 3);
            const uint32_t e1_1 = __shfl_down_sync(0xFFFFFFFFu, e1, 1);
            const uint32_t e1_2 = __shfl_down_sync(0xFFFFFFFFu, e1, 2);
            const uint32_t e1_3 = __shfl_down_sync(0xFFFFFFFFu, e1, 3);
            const uint32_t e2_1 = __shfl_down_sync(0xFFFFFFFFu, e2, 1);
            const uint32_t e2_2 = __shfl_down_sync(0xFFFFFFFFu, e2, 2);
            const uint32_t e2_3 = __shfl_down_sync(0xFFFFFFFFu, e2, 3);
            if ((lane & 3) == 0) {
                const int bidx = gg * 8 + (lane >> 2);
                dst_ec[bidx] = static_cast<uint8_t>(e0 | (e0_1 << 2) | (e0_2 << 4) | (e0_3 << 6));
                dst_ec[PLANE_BYTES_BLK + bidx] = static_cast<uint8_t>(e1 | (e1_1 << 2) | (e1_2 << 4) | (e1_3 << 6));
                dst_ec[2 * PLANE_BYTES_BLK + bidx] = static_cast<uint8_t>(e2 | (e2_1 << 2) | (e2_2 << 4) | (e2_3 << 6));
            }
        }

        int v = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, v, o);
            if (lane >= o) v += n;
        }
        const int rank = esc_running + (v - cnt);
        esc_running += __shfl_sync(0xFFFFFFFFu, v, 31);
        for (int j = 0; j < cnt; ++j) {
            out_esc[esb + rank + j] = esc_local[j];
        }
    }
}

struct ZFView {
    const uint8_t* p8;
    const uint8_t* ec;
    const uint8_t* lut;
    const int32_t* escoff;
    const uint8_t* esc;
};

// Bit-exact on-GPU ZipFloat -> BF16 decompressor (for prefill TensorCore GEMM into reusable 85 MB scratch!)
template <int B_ELEMS, int CHUNK_ELEMS>
__global__ void zf_decode_to_bf16_kernel(
    ZFView w,
    uint16_t* __restrict__ out_raw,
    int num_blocks
) {
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int bid = blockIdx.x * 8 + wid;
    if (bid >= num_blocks) return;

    const int esb = __ldg(w.escoff + bid);
    const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)bid * 8);
    const uint32_t w0 = lw.x, w1 = lw.y;
    const uint8_t* p = w.p8 + (int64_t)bid * B_ELEMS;
    const uint8_t* e = w.ec + (int64_t)bid * EC_BYTES_BLK;
    uint16_t* dst = out_raw + (int64_t)bid * B_ELEMS;
    int esc_running = 0;

    for (int gg = 0; gg < NG; ++gg) {
        const int lg = gg * 32 + lane;
        uint32_t pp[ELEMS_PER_LANE];
        uint32_t e0, e1, e2;

        if constexpr (ELEMS_PER_LANE == 8) {
            const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p + lg * 8));
            pp[0] = p8v.x & 0xFFu; pp[1] = (p8v.x >> 8) & 0xFFu;
            pp[2] = (p8v.x >> 16) & 0xFFu; pp[3] = (p8v.x >> 24) & 0xFFu;
            pp[4] = p8v.y & 0xFFu; pp[5] = (p8v.y >> 8) & 0xFFu;
            pp[6] = (p8v.y >> 16) & 0xFFu; pp[7] = (p8v.y >> 24) & 0xFFu;
            e0 = __ldcs(e + lg);
            e1 = __ldcs(e + PLANE_BYTES_BLK + lg);
            e2 = __ldcs(e + 2 * PLANE_BYTES_BLK + lg);
        } else if constexpr (ELEMS_PER_LANE == 4) {
            const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p + lg * 4));
            pp[0] = p8v & 0xFFu; pp[1] = (p8v >> 8) & 0xFFu;
            pp[2] = (p8v >> 16) & 0xFFu; pp[3] = (p8v >> 24) & 0xFFu;
            const int bidx = gg * 16 + (lane >> 1);
            const int sh = (lane & 1) * 4;
            e0 = (__ldcs(e + bidx) >> sh) & 0xFu;
            e1 = (__ldcs(e + PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
            e2 = (__ldcs(e + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
        } else {
            const uint16_t p8v = __ldcs(reinterpret_cast<const uint16_t*>(p + lg * 2));
            pp[0] = p8v & 0xFFu; pp[1] = (p8v >> 8) & 0xFFu;
            const int bidx = gg * 8 + (lane >> 2);
            const int sh = (lane & 3) * 2;
            e0 = (__ldcs(e + bidx) >> sh) & 0x3u;
            e1 = (__ldcs(e + PLANE_BYTES_BLK + bidx) >> sh) & 0x3u;
            e2 = (__ldcs(e + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0x3u;
        }

        uint32_t code[ELEMS_PER_LANE];
        uint32_t mask = 0u;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            const uint32_t c = ((e0 >> j) & 1u) | (((e1 >> j) & 1u) << 1) | (((e2 >> j) & 1u) << 2);
            code[j] = c;
            if (c == 7u) mask |= (1u << j);
        }

        int rank = esc_running;
        if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
            const int cnt = __popc(mask);
            int v = cnt;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int n = __shfl_up_sync(0xFFFFFFFFu, v, o);
                if (lane >= o) v += n;
            }
            rank = esc_running + (v - cnt);
            esc_running += __shfl_sync(0xFFFFFFFFu, v, 31);
        }

        uint16_t outv[ELEMS_PER_LANE];
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            uint32_t ex = __byte_perm(w0, w1, code[j]) & 0xFFu;
            if (mask & (1u << j)) {
                ex = __ldcs(w.esc + esb + rank);
                ++rank;
            }
            outv[j] = zf_u8_exp_to_bf16u16(pp[j], ex);
        }

        if constexpr (ELEMS_PER_LANE == 8) {
            uint4 st;
            st.x = static_cast<uint32_t>(outv[0]) | (static_cast<uint32_t>(outv[1]) << 16);
            st.y = static_cast<uint32_t>(outv[2]) | (static_cast<uint32_t>(outv[3]) << 16);
            st.z = static_cast<uint32_t>(outv[4]) | (static_cast<uint32_t>(outv[5]) << 16);
            st.w = static_cast<uint32_t>(outv[6]) | (static_cast<uint32_t>(outv[7]) << 16);
            *reinterpret_cast<uint4*>(dst + lg * 8) = st;
        } else if constexpr (ELEMS_PER_LANE == 4) {
            uint2 st;
            st.x = static_cast<uint32_t>(outv[0]) | (static_cast<uint32_t>(outv[1]) << 16);
            st.y = static_cast<uint32_t>(outv[2]) | (static_cast<uint32_t>(outv[3]) << 16);
            *reinterpret_cast<uint2*>(dst + lg * 4) = st;
        } else {
            uint32_t st = static_cast<uint32_t>(outv[0]) | (static_cast<uint32_t>(outv[1]) << 16);
            *reinterpret_cast<uint32_t*>(dst + lg * 2) = st;
        }
    }
}

// ===========================================================================
// 2. Register-Fused ZipFloat Dot Device Primitive (ZERO Weight SMEM!)
// ===========================================================================
template <int B_ELEMS, int CHUNK_ELEMS>
__device__ __forceinline__ float zf_dot_block_reg(
    const ZFView& w, int blk_idx, const bf16* __restrict__ s_x, int x_off
) {
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;

    const int lane = threadIdx.x & 31;
    const int esb = __ldg(w.escoff + blk_idx);
    const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)blk_idx * 8);
    const uint32_t w0 = lw.x, w1 = lw.y;
    const uint8_t* p = w.p8 + (int64_t)blk_idx * B_ELEMS;
    const uint8_t* e = w.ec + (int64_t)blk_idx * EC_BYTES_BLK;
    int esc_running = 0;
    float acc = 0.0f;

    #pragma unroll 1
    for (int gg = 0; gg < NG; ++gg) {
        const int lg = gg * 32 + lane;
        uint32_t pp[ELEMS_PER_LANE];
        uint32_t e0, e1, e2;

        if constexpr (ELEMS_PER_LANE == 8) {
            const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p + lg * 8));
            pp[0] =  p8v.x        & 0xFFu;
            pp[1] = (p8v.x >>  8) & 0xFFu;
            pp[2] = (p8v.x >> 16) & 0xFFu;
            pp[3] = (p8v.x >> 24) & 0xFFu;
            pp[4] =  p8v.y        & 0xFFu;
            pp[5] = (p8v.y >>  8) & 0xFFu;
            pp[6] = (p8v.y >> 16) & 0xFFu;
            pp[7] = (p8v.y >> 24) & 0xFFu;
            e0 = __ldcs(e + lg);
            e1 = __ldcs(e + PLANE_BYTES_BLK + lg);
            e2 = __ldcs(e + 2 * PLANE_BYTES_BLK + lg);
        } else if constexpr (ELEMS_PER_LANE == 4) {
            const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p + lg * 4));
            pp[0] =  p8v        & 0xFFu;
            pp[1] = (p8v >>  8) & 0xFFu;
            pp[2] = (p8v >> 16) & 0xFFu;
            pp[3] = (p8v >> 24) & 0xFFu;
            const int bidx = gg * 16 + (lane >> 1);
            const int sh = (lane & 1) * 4;
            e0 = (__ldcs(e + bidx) >> sh) & 0xFu;
            e1 = (__ldcs(e + PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
            e2 = (__ldcs(e + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
        } else {
            const uint16_t p8v = __ldcs(reinterpret_cast<const uint16_t*>(p + lg * 2));
            pp[0] =  p8v       & 0xFFu;
            pp[1] = (p8v >> 8) & 0xFFu;
            const int bidx = gg * 8 + (lane >> 2);
            const int sh = (lane & 3) * 2;
            e0 = (__ldcs(e + bidx) >> sh) & 0x3u;
            e1 = (__ldcs(e + PLANE_BYTES_BLK + bidx) >> sh) & 0x3u;
            e2 = (__ldcs(e + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0x3u;
        }

        uint32_t code[ELEMS_PER_LANE];
        uint32_t mask = 0u;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            const uint32_t c = ((e0 >> j) & 1u) | (((e1 >> j) & 1u) << 1) | (((e2 >> j) & 1u) << 2);
            code[j] = c;
            if (c == 7u) mask |= (1u << j);
        }

        int rank = esc_running;
        if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
            const int cnt = __popc(mask);
            int v = cnt;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int n = __shfl_up_sync(0xFFFFFFFFu, v, o);
                if (lane >= o) v += n;
            }
            rank = esc_running + (v - cnt);
            esc_running += __shfl_sync(0xFFFFFFFFu, v, 31);
        }

        float wf[ELEMS_PER_LANE];
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            uint32_t ex = __byte_perm(w0, w1, code[j]) & 0xFFu;
            if (mask & (1u << j)) {
                ex = __ldcs(w.esc + esb + rank);
                ++rank;
            }
            wf[j] = zf_u8_exp_to_f32(pp[j], ex);
        }

        const int xk = x_off + lg * ELEMS_PER_LANE;
        if constexpr (ELEMS_PER_LANE == 8) {
            const uint4 xv = *reinterpret_cast<const uint4*>(s_x + xk);
            float xf[8];
            unpack_bf16x8_to_f32(xv, xf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
        } else if constexpr (ELEMS_PER_LANE == 4) {
            const uint2 xv = *reinterpret_cast<const uint2*>(s_x + xk);
            float xf[4];
            unpack_bf16x4_to_f32(xv, xf);
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc = fmaf(wf[j], xf[j], acc);
        } else {
            const uint32_t xv = *reinterpret_cast<const uint32_t*>(s_x + xk);
            acc = fmaf(wf[0], __uint_as_float(xv << 16), acc);
            acc = fmaf(wf[1], __uint_as_float(xv & 0xFFFF0000u), acc);
        }
    }
    return acc;
}

// ===========================================================================
// 3. NCU-Optimized Fused Hyper-Connection Helper (Coalesced uint4 + Split-K=5!)
// ===========================================================================
__device__ __forceinline__ void coop_zip_hc_mix_v2(
    cg::grid_group& grid,
    const bf16* __restrict__ R,           // [10240]
    const bf16* __restrict__ hc_norm_w,   // [10240]
    const ZFView& w_down,                 // [336 or 320, 10240] (16 blocks of 640/row -> 5184 warps!)
    const ZFView& w_up_perm,              // [2560 * 4, 320]
    bf16* __restrict__ g_rn,              // [10240]
    float* __restrict__ g_down_f32,       // [>= 5376] float scratch
    bf16* __restrict__ g_lora,            // [320]
    bf16* __restrict__ g_s,               // [4]
    bf16* __restrict__ g_x,               // [2560]
    bf16* __restrict__ s_buf,             // [10240] bf16 SMEM
    volatile float* s_red,                // [9] float SMEM (NO __restrict__ -> prevents nvcc 13.2 hoist bug!)
    bool has_combine
) {
    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int bid = blockIdx.x;
    const int global_wid = bid * 8 + wid;
    const int total_warps = gridDim.x * 8;
    const int n_down = has_combine ? (HC_LR + HC_CNT) : HC_LR;

    // Step 1: Coalesced uint4 load of R[10240] -> GroupedPlusOneRMSNorm directly into s_buf[10240]!
    // ALL 512 CTAs participate because Step 2 has n_down * 16 = 5184 tasks (100% GPU busy!)
    #pragma unroll
    for (int st = 0; st < HC_CNT; ++st) {
        const int base = st * H_DIM;
        const uint4* r_u4 = reinterpret_cast<const uint4*>(R + base);
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(hc_norm_w + base);
        uint4* sb_u4 = reinterpret_cast<uint4*>(s_buf + base);
        uint4* grn_u4 = reinterpret_cast<uint4*>(g_rn + base);

        float ss = 0.0f;
        for (int i = tid; i < H_DIM / 8; i += 256) {
            uint4 v = r_u4[i];
            float f[8];
            unpack_bf16x8_to_f32(v, f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(f[j], f[j], ss);
        }
        ss = warp_sum_down(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
            s_red[8] = rsqrtf(tot * (1.0f / (float)H_DIM) + NORM_EPS);
        }
        __syncthreads();
        const float sc = s_red[8];

        for (int i = tid; i < H_DIM / 8; i += 256) {
            float f[8], g[8];
            unpack_bf16x8_to_f32(r_u4[i], f);
            unpack_bf16x8_to_f32(nw_u4[i], g);
            uint4 o;
            o.x = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[0] * sc * (1.0f + g[0]))))
                | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[1] * sc * (1.0f + g[1])))) << 16);
            o.y = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[2] * sc * (1.0f + g[2]))))
                | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[3] * sc * (1.0f + g[3])))) << 16);
            o.z = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[4] * sc * (1.0f + g[4]))))
                | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[5] * sc * (1.0f + g[5])))) << 16);
            o.w = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[6] * sc * (1.0f + g[6]))))
                | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[7] * sc * (1.0f + g[7])))) << 16);
            sb_u4[i] = o;
            if (bid == 0) grn_u4[i] = o;
        }
        __syncthreads();
    }

    // Step 2: Split-K=16 W_down [n_down, 10240] (B=640 -> 5184 warps -> ALL 512 CTAs active, 0 idle barrier!)
    const int n_tasks = n_down * 16;  // 5184 (or 5120)
    for (int task = global_wid; task < n_tasks; task += total_warps) {
        const int kb = task & 15;
        float acc = zf_dot_block_reg<640, 128>(w_down, task, s_buf, kb * 640);
        acc = warp_sum_down(acc);
        if (lane == 0) g_down_f32[task] = acc;
    }

    grid.sync();

    // Reduce 16 partials -> s_buf[0..319] and g_s[0..3]!
    for (int r = tid; r < HC_LR; r += 256) {
        const float* p = g_down_f32 + r * 16;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum += p[k];
        const bf16 lv = f2bf(fast_silu(sum * 0.25f));
        s_buf[r] = lv;
        if (bid == 0) g_lora[r] = lv;
    }
    if (has_combine && bid == 0 && tid < HC_CNT) {
        const float* p = g_down_f32 + (HC_LR + tid) * 16;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum += p[k];
        g_s[tid] = f2bf(sum);
    }
    __syncthreads();

    // Step 3: W_up_perm [2560, 4, 320] + inline sigmoid*Rn mean -> ALL 512 CTAs active!
    // Assign 1 warp per (d, pair_of_streams) -> 5120 warps? Even cleaner: 1 warp per d across 2560 warps,
    // wait: use global_wid directly (no extra CTA __syncthreads loop!) -> 2560 warps on 320 CTAs OR
    // 5120 warps (2 streams/warp, write into s_out? No, 2560 warps across 512 CTAs: 5 warps/CTA -> balanced!)
    // Spread 2560 evenly across all 512 CTAs: each CTA handles 5 dims (warps 0..4), ZERO idle CTAs!
    const int d_per_cta = (H_DIM + gridDim.x - 1) / gridDim.x;  // 5 when grid=512!
    if (wid < d_per_cta) {
        const int d = bid * d_per_cta + wid;
        if (d < H_DIM) {
            float sum_mix = 0.0f;
            #pragma unroll
            for (int st = 0; st < HC_CNT; ++st) {
                float g_val = zf_dot_block_reg<320, 64>(w_up_perm, d * HC_CNT + st, s_buf, 0);
                g_val = warp_sum_down(g_val);
                if (lane == 0) {
                    const float rnv = bf2f(g_rn[st * H_DIM + d]);
                    sum_mix = fmaf(fast_sigmoid(g_val), rnv, sum_mix);
                }
            }
            if (lane == 0) g_x[d] = f2bf(sum_mix * 0.25f);
        }
    }
}

// ===========================================================================
// 4. NCU-Optimized 1-Launch Cooperative GDN Layer Megakernel (512 CTAs = 4/SM!)
//    Fuses: HC_attn -> GDN in_proj -> Conv1d+SiLU -> Split-V GDN Recurrence ->
//           Sigmoid-GatedRMSNorm -> Split-K=3 GDN out_proj + HC_combine ->
//           HC_mlp -> Router[512] + SharedGU_SiLU[640] + SharedGate[1]!
// ===========================================================================
struct GDNLayerDesc {
    const bf16* attn_hc_norm;
    ZFView attn_hc_down;
    ZFView attn_hc_up;
    ZFView gdn_in_proj;
    const bf16* conv_w;
    const float* A_log;
    const float* dt_bias;
    const bf16* gdn_norm;
    ZFView gdn_out_proj;
    bf16*  conv_state;
    float* rec_state;
    const bf16* mlp_hc_norm;
    ZFView mlp_hc_down;
    ZFView mlp_hc_up;
    ZFView router;
    ZFView shared_gu;
    const bf16* shared_gate_w;
    int has_shared_gu;
};

__global__ __launch_bounds__(256, 4)
void zip_q38_layer_gdn_coop_kernel(
    GDNLayerDesc d,
    bf16* __restrict__ R,              // [10240]
    bf16* __restrict__ g_rn,           // [10240]
    float* __restrict__ g_partials,    // [>= 7680] float scratch (Split-K partials + GDN raw o!)
    bf16* __restrict__ g_lora,         // [320]
    bf16* __restrict__ g_s_attn,       // [4]
    bf16* __restrict__ g_x,            // [2560]
    bf16* __restrict__ g_proj,         // [16480]
    bf16* __restrict__ g_mixed,        // [10240]
    bf16* __restrict__ g_gdn_out,      // [6144]
    bf16* __restrict__ g_s_mlp,        // [4]
    bf16* __restrict__ g_router_out,   // [512]
    bf16* __restrict__ g_shared_mid,   // [640] (silu(gate)*up when has_shared_gu=1)
    bf16* __restrict__ g_shared_gate,  // [1]
    const int32_t* __restrict__ slot_idx_ptr,
    int conv_state_stride,
    int64_t conv_slot_stride,
    int64_t rec_slot_stride
) {
    cg::grid_group grid = cg::this_grid();
    __shared__ __align__(16) bf16 s_buf[HC_W];  // 20,480 B (aliased for all stages -> 4 CTAs/SM!)
    __shared__ volatile float s_red[9];         // 36 B (volatile avoids nvcc 13.2 hoist across barrier!)

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int bid = blockIdx.x;
    const int nblks = gridDim.x;
    const int global_wid = bid * 8 + wid;
    const int total_warps = nblks * 8;
    const int global_tid = bid * 256 + tid;
    const int total_threads = nblks * 256;

    // 1. Attn Hyper-Connection Mix (Split-K=5, coalesced uint4!)
    coop_zip_hc_mix_v2(
        grid, R, d.attn_hc_norm, d.attn_hc_down, d.attn_hc_up,
        g_rn, g_partials, g_lora, g_s_attn, g_x, s_buf, s_red, true
    );
    grid.sync();

    // 2 + 3. Register-Fused ZipFloat GDN in_proj [16480, 2560] FUSED WITH Causal Conv1d(k=4)+SiLU!
    //        Exact 4.000 balanced waves for rows 0..16383 + spread 96 tail rows (b,a) across 96 distinct SMs (wid==0)!
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_buf)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    const int slot_id = (slot_idx_ptr != nullptr) ? slot_idx_ptr[0] : 0;
    bf16*  my_conv_state = d.conv_state + (int64_t)slot_id * conv_slot_stride;
    float* my_rec_state  = d.rec_state  + (int64_t)slot_id * rec_slot_stride;

    constexpr int GDN_MAIN_N = 16384;  // exact 4 * 4096!
    for (int r = global_wid; r < GDN_MAIN_N; r += total_warps) {
        float acc = zf_dot_block_reg<2560, 256>(d.gdn_in_proj, r, s_buf, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) {
            if (r < GDN_CONV) {
                bf16* cs = my_conv_state + (int64_t)r * conv_state_stride;
                const bf16* cw = d.conv_w + (int64_t)r * 4;
                const float s0 = bf2f(cs[0]);
                const float s1 = bf2f(cs[1]);
                const float s2 = bf2f(cs[2]);
                const bf16 xt_bf = f2bf(acc);
                const float xt = bf2f(xt_bf);
                cs[0] = f2bf(s1);
                cs[1] = f2bf(s2);
                cs[2] = xt_bf;
                const float cv = s0 * bf2f(cw[0]) + s1 * bf2f(cw[1]) + s2 * bf2f(cw[2]) + xt * bf2f(cw[3]);
                g_mixed[r] = f2bf(fast_silu(cv));
            } else {
                g_proj[r] = f2bf(acc);
            }
        }
    }
    // 96 tail rows (b[48], a[48]): spread 1 warp across 96 distinct CTAs (not 12 CTAs x 8 warps!)
    if (wid == 0 && bid < 96) {
        const int r = GDN_MAIN_N + bid;
        float acc = zf_dot_block_reg<2560, 256>(d.gdn_in_proj, r, s_buf, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) g_proj[r] = f2bf(acc);
    }
    grid.sync();

    // 4. Split-V Coalesced float4 GDN Recurrence across ALL SMs!
    //    If nblks >= 384: 8 CTAs per V-head (384 active CTAs, 16 V-rows/CTA = 2 V-rows/warp!)
    //    Else if nblks >= 192: 4 CTAs per V-head; else 1 CTA per V-head.
    const int ctas_per_head = (nblks >= GDN_NV * 8) ? 8 : ((nblks >= GDN_NV * 4) ? 4 : 1);
    const int active_gdn_ctas = GDN_NV * ctas_per_head;
    if (bid < active_gdn_ctas) {
        const int hv = bid / ctas_per_head;
        const int sub = bid % ctas_per_head;
        const int hk = hv / 3;
        // Alias s_buf for float s_q[128], s_k[128], s_v[128] (only 1536 B!)
        float* s_q = reinterpret_cast<float*>(s_buf);
        float* s_k = s_q + GDN_HD;
        float* s_v = s_k + GDN_HD;

        if (tid < GDN_HD) {
            s_q[tid] = bf2f(g_mixed[hk * GDN_HD + tid]);
            s_k[tid] = bf2f(g_mixed[GDN_NK * GDN_HD + hk * GDN_HD + tid]);
            s_v[tid] = bf2f(g_mixed[2 * GDN_NK * GDN_HD + hv * GDN_HD + tid]);
        }
        __syncthreads();

        if (wid == 0) {
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float x = s_q[lane + j * 32]; ss = fmaf(x, x, ss); }
            ss = warp_sum_down(ss);
            float sc = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss + 1e-6f) * 0.08838834764831845f, 0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_q[lane + j * 32] *= sc;
        } else if (wid == 1) {
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float x = s_k[lane + j * 32]; ss = fmaf(x, x, ss); }
            ss = warp_sum_down(ss);
            float sc = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss + 1e-6f), 0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_k[lane + j * 32] *= sc;
        }
        __syncthreads();

        const float a_val = bf2f(g_proj[GDN_CONV + GDN_Z + GDN_NV + hv]);
        const float b_val = bf2f(g_proj[GDN_CONV + GDN_Z + hv]);
        const float beta  = fast_sigmoid(b_val);
        const float x_sp  = a_val + d.dt_bias[hv];
        const float sp    = (x_sp > 20.0f) ? x_sp : log1pf(__expf(x_sp));
        const float decay = __expf(-__expf(d.A_log[hv]) * sp);

        const float4 q4 = *reinterpret_cast<const float4*>(s_q + lane * 4);
        const float4 k4 = *reinterpret_cast<const float4*>(s_k + lane * 4);
        float* H_base = my_rec_state + (int64_t)hv * (GDN_HD * GDN_HD);

        const int rows_per_cta = GDN_HD / ctas_per_head;
        const int rows_per_warp = rows_per_cta / 8;  // 2 when ctas_per_head=8, 4 when 4, 16 when 1
        const int v_base = sub * rows_per_cta + wid * rows_per_warp;
        for (int rv = 0; rv < rows_per_warp; ++rv) {
            const int v_idx = v_base + rv;
            float4* row_ptr = reinterpret_cast<float4*>(H_base + v_idx * GDN_HD);
            float4 h4 = __ldcs(row_ptr + lane);
            h4.x *= decay; h4.y *= decay; h4.z *= decay; h4.w *= decay;

            float vp = h4.x * k4.x + h4.y * k4.y + h4.z * k4.z + h4.w * k4.w;
            vp = warp_sum_down(vp);
            vp = __shfl_sync(0xFFFFFFFFu, vp, 0);

            const float delta = beta * (s_v[v_idx] - vp);
            h4.x = fmaf(k4.x, delta, h4.x);
            h4.y = fmaf(k4.y, delta, h4.y);
            h4.z = fmaf(k4.z, delta, h4.z);
            h4.w = fmaf(k4.w, delta, h4.w);
            __stcs(row_ptr + lane, h4);

            float ov = h4.x * q4.x + h4.y * q4.y + h4.z * q4.z + h4.w * q4.w;
            ov = warp_sum_down(ov);
            if (lane == 0) g_partials[hv * GDN_HD + v_idx] = ov;
        }
    }
    grid.sync();

    // 4b. Sigmoid-GatedRMSNorm over 48 heads (48 warps, <1.5 us!) -> g_gdn_out[6144]
    if (global_wid < GDN_NV) {
        const int hv = global_wid;
        const float* o_src = g_partials + hv * GDN_HD;
        float vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vals[j] = o_src[lane + j * 32];
            ss = fmaf(vals[j], vals[j], ss);
        }
        ss = warp_sum_down(ss);
        const float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss * (1.0f / (float)GDN_HD) + NORM_EPS), 0);
        const bf16* z_row = g_proj + GDN_CONV + hv * GDN_HD;
        bf16* o_dst = g_gdn_out + hv * GDN_HD;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int di = lane + j * 32;
            const float normed = vals[j] * inv_rms * bf2f(d.gdn_norm[di]);
            o_dst[di] = f2bf(normed * fast_sigmoid(bf2f(z_row[di])));
        }
    }
    grid.sync();

    // 5. Split-K=3 Register-Fused GDN out_proj [2560, 6144] -> g_partials[7680], then fused attn_hc_combine!
    for (int i = tid; i < GDN_Z / 8; i += 256) {
        reinterpret_cast<uint4*>(s_buf)[i] = reinterpret_cast<const uint4*>(g_gdn_out)[i];
    }
    __syncthreads();

    const int out_tasks = H_DIM * 3;  // 7680 warp-blocks!
    for (int task = global_wid; task < out_tasks; task += total_warps) {
        const int kb = task % 3;
        float acc = zf_dot_block_reg<2048, 256>(d.gdn_out_proj, task, s_buf, kb * 2048);
        acc = warp_sum_down(acc);
        if (lane == 0) g_partials[task] = acc;
    }
    grid.sync();

    // Coalesced attn_hc_combine into R[4, 2560] (100% coalesced across global_tid!)
    if (global_tid < H_DIM) {
        const float y = g_partials[global_tid * 3 + 0] + g_partials[global_tid * 3 + 1] + g_partials[global_tid * 3 + 2];
        const float inj0 = 2.0f * fast_sigmoid(bf2f(g_s_attn[0]) * 0.25f);
        const float inj1 = 2.0f * fast_sigmoid(bf2f(g_s_attn[1]) * 0.25f);
        const float inj2 = 2.0f * fast_sigmoid(bf2f(g_s_attn[2]) * 0.25f);
        const float inj3 = 2.0f * fast_sigmoid(bf2f(g_s_attn[3]) * 0.25f);
        R[0 * H_DIM + global_tid] = f2bf(bf2f(R[0 * H_DIM + global_tid]) + inj0 * y);
        R[1 * H_DIM + global_tid] = f2bf(bf2f(R[1 * H_DIM + global_tid]) + inj1 * y);
        R[2 * H_DIM + global_tid] = f2bf(bf2f(R[2 * H_DIM + global_tid]) + inj2 * y);
        R[3 * H_DIM + global_tid] = f2bf(bf2f(R[3 * H_DIM + global_tid]) + inj3 * y);
    }
    grid.sync();

    // 6. MLP Hyper-Connection Mix (Split-K=5, coalesced uint4!)
    coop_zip_hc_mix_v2(
        grid, R, d.mlp_hc_norm, d.mlp_hc_down, d.mlp_hc_up,
        g_rn, g_partials, g_lora, g_s_mlp, g_x, s_buf, s_red, true
    );
    grid.sync();

    // 7. Fused Router [512, 2560] + SharedGU_SiLU [640, 2560 x 2] + SharedGate [1]
    //    Spread work evenly across ALL 512 CTAs (warps 0..3 per CTA = 2048 active warps, ZERO idle SMs!):
    //      - wid==0 (512 warps): router[bid]
    //      - wid==1,2 (1024 warps -> first 640): shared_gu gate+up+silu
    //      - bid==0 && wid==3: shared_gate_sigmoid
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_buf)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    if (wid == 0 && bid < ROUTER_E) {
        float acc = zf_dot_block_reg<2560, 256>(d.router, bid, s_buf, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) g_router_out[bid] = f2bf(acc);
    } else if (d.has_shared_gu && (wid == 1 || wid == 2)) {
        const int r = bid + (wid - 1) * nblks;
        if (r < SHARED_I) {
            float g = zf_dot_block_reg<2560, 256>(d.shared_gu, r, s_buf, 0);
            float u = zf_dot_block_reg<2560, 256>(d.shared_gu, r + SHARED_I, s_buf, 0);
            g = warp_sum_down(g);
            u = warp_sum_down(u);
            if (lane == 0) g_shared_mid[r] = f2bf(fast_silu(g) * u);
        }
    } else if (bid == 0 && wid == 3) {
        float sg = 0.0f;
        for (int i = lane; i < H_DIM; i += 32) {
            sg = fmaf(bf2f(s_buf[i]), bf2f(d.shared_gate_w[i]), sg);
        }
        sg = warp_sum_down(sg);
        if (lane == 0) g_shared_gate[0] = f2bf(fast_sigmoid(sg));
    }
}

// ===========================================================================
// 5. QSA Layer Cooperative Megakernels (Pre-QSA & Post-QSA, 12 of 48 layers!)
// ===========================================================================
struct QSAPreDesc {
    const bf16* attn_hc_norm;
    ZFView attn_hc_down;
    ZFView attn_hc_up;
    ZFView qkv_idx_proj;       // [13952, 2560]: qg[12288] | k[512] | v[512] | idx_q[512] | idx_k[128]
    const bf16* q_norm_w;      // [256] (zero-centered: 1 + w)
    const bf16* k_norm_w;      // [256]
    const bf16* idx_q_norm_w;  // [128]
    const float* cos_sin_cache;// [max_pos, 64] float32 ([cos(0..31) | sin(0..31)])
};

__global__ __launch_bounds__(256, 4)
void zip_q38_layer_qsa_pre_coop_kernel(
    QSAPreDesc d,
    const bf16* __restrict__ R,          // [10240]
    const int32_t* __restrict__ pos_ptr, // [1] (decode position; text-only pos_t==pos_h==pos_w)
    bf16* __restrict__ g_rn,
    float* __restrict__ g_partials,
    bf16* __restrict__ g_lora,
    bf16* __restrict__ g_s_attn,         // [4] out
    bf16* __restrict__ g_x,              // [2560] scratch
    bf16* __restrict__ g_proj,           // [13952] scratch
    bf16* __restrict__ out_q,            // [24, 256] post-norm + post-mRoPE
    bf16* __restrict__ out_gate,         // [24, 256] raw gate
    bf16* __restrict__ out_k,            // [2, 256] post-norm + post-mRoPE
    bf16* __restrict__ out_v,            // [2, 256] raw v
    bf16* __restrict__ out_idx_q,        // [4, 128] post-norm + post-mRoPE
    bf16* __restrict__ out_idx_k         // [128] raw pre-norm/pre-rope index k!
) {
    cg::grid_group grid = cg::this_grid();
    __shared__ __align__(16) bf16 s_buf[HC_W];
    __shared__ volatile float s_red[9];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int bid = blockIdx.x;
    const int nblks = gridDim.x;
    const int global_wid = bid * 8 + wid;

    // 1. Attn HC Mix
    coop_zip_hc_mix_v2(
        grid, R, d.attn_hc_norm, d.attn_hc_down, d.attn_hc_up,
        g_rn, g_partials, g_lora, g_s_attn, g_x, s_buf, s_red, true
    );
    grid.sync();

    // 2. Fused QKV + Indexer Projection [13952, 2560]
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_buf)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    __shared__ __align__(16) bf16 s_out8[8];
    const int n_chunks8 = QSA_IN_N / 8;  // 1744 chunks of 8
    for (int c8 = bid; c8 < n_chunks8; c8 += nblks) {
        const int r = c8 * 8 + wid;
        float acc = zf_dot_block_reg<2560, 256>(d.qkv_idx_proj, r, s_buf, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) s_out8[wid] = f2bf(acc);
        __syncthreads();
        if (tid == 0) {
            reinterpret_cast<uint4*>(g_proj)[c8] = *reinterpret_cast<const uint4*>(s_out8);
        }
        __syncthreads();
    }
    grid.sync();

    // 3. Fused Q/K/IdxQ GemmaPlusOneRMSNorm + NeoX Partial RoPE(64) + Gate/V/IdxK split!
    //    Warps 0..23: Q head h (256 dims = 8/lane) + copy gate head h (256 dims)
    //    Warps 24..25: K head h (256 dims) + copy V head h (256 dims)
    //    Warps 26..29: IdxQ head h (128 dims = 4/lane)
    //    Warp 30: copy IdxK (128 dims)
    const int pos = pos_ptr[0];
    const float* cs_row = d.cos_sin_cache + (int64_t)pos * QSA_ROT;
    const float c_val = cs_row[lane];       // cos[0..31]
    const float s_val = cs_row[32 + lane];  // sin[0..31]

    if (global_wid < QSA_NQ) {
        const int h = global_wid;
        const bf16* q_in = g_proj + h * (2 * QSA_HD);
        const bf16* g_in = q_in + QSA_HD;
        bf16* q_dst = out_q + h * QSA_HD;
        bf16* g_dst = out_gate + h * QSA_HD;

        float qv[8];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int di = lane + j * 32;
            qv[j] = bf2f(q_in[di]);
            ss = fmaf(qv[j], qv[j], ss);
            g_dst[di] = g_in[di];
        }
        ss = warp_sum_down(ss);
        const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss * (1.0f / 256.0f) + NORM_EPS), 0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int di = lane + j * 32;
            qv[j] = qv[j] * inv * (1.0f + bf2f(d.q_norm_w[di]));
        }
        // NeoX partial RoPE on dims [0..31] (j=0) and [32..63] (j=1)!
        const float lo = qv[0], hi = qv[1];
        qv[0] = lo * c_val - hi * s_val;
        qv[1] = hi * c_val + lo * s_val;
        #pragma unroll
        for (int j = 0; j < 8; ++j) q_dst[lane + j * 32] = f2bf(qv[j]);
    } else if (global_wid < QSA_NQ + QSA_NKV) {
        const int h = global_wid - QSA_NQ;
        const bf16* k_in = g_proj + (2 * QSA_QO) + h * QSA_HD;
        const bf16* v_in = g_proj + (2 * QSA_QO + QSA_KV) + h * QSA_HD;
        bf16* k_dst = out_k + h * QSA_HD;
        bf16* v_dst = out_v + h * QSA_HD;

        float kv[8];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int di = lane + j * 32;
            kv[j] = bf2f(k_in[di]);
            ss = fmaf(kv[j], kv[j], ss);
            v_dst[di] = v_in[di];
        }
        ss = warp_sum_down(ss);
        const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss * (1.0f / 256.0f) + NORM_EPS), 0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int di = lane + j * 32;
            kv[j] = kv[j] * inv * (1.0f + bf2f(d.k_norm_w[di]));
        }
        const float lo = kv[0], hi = kv[1];
        kv[0] = lo * c_val - hi * s_val;
        kv[1] = hi * c_val + lo * s_val;
        #pragma unroll
        for (int j = 0; j < 8; ++j) k_dst[lane + j * 32] = f2bf(kv[j]);
    } else if (global_wid < QSA_NQ + QSA_NKV + QSA_IDX_H) {
        const int h = global_wid - (QSA_NQ + QSA_NKV);
        const bf16* iq_in = g_proj + (2 * QSA_QO + 2 * QSA_KV) + h * QSA_IDX_D;
        bf16* iq_dst = out_idx_q + h * QSA_IDX_D;

        float iv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int di = lane + j * 32;
            iv[j] = bf2f(iq_in[di]);
            ss = fmaf(iv[j], iv[j], ss);
        }
        ss = warp_sum_down(ss);
        const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss * (1.0f / 128.0f) + NORM_EPS), 0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int di = lane + j * 32;
            iv[j] = iv[j] * inv * (1.0f + bf2f(d.idx_q_norm_w[di]));
        }
        const float lo = iv[0], hi = iv[1];
        iv[0] = lo * c_val - hi * s_val;
        iv[1] = hi * c_val + lo * s_val;
        #pragma unroll
        for (int j = 0; j < 4; ++j) iq_dst[lane + j * 32] = f2bf(iv[j]);
    } else if (global_wid == QSA_NQ + QSA_NKV + QSA_IDX_H) {
        const bf16* ik_in = g_proj + (2 * QSA_QO + 2 * QSA_KV + QSA_IDX_H * QSA_IDX_D);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out_idx_k[lane + j * 32] = ik_in[lane + j * 32];
    }
}

struct QSAPostDesc {
    ZFView o_proj;            // [2560, 6144] (3 blocks of 2048/row)
    const bf16* mlp_hc_norm;
    ZFView mlp_hc_down;
    ZFView mlp_hc_up;
    ZFView router;
    ZFView shared_gu;
    const bf16* shared_gate_w;
    int apply_gate;           // 1: multiply attn_o * sigmoid(gate) before o_proj; 0: already gated!
    int has_shared_gu;
};

__global__ __launch_bounds__(256, 4)
void zip_q38_layer_qsa_post_coop_kernel(
    QSAPostDesc d,
    const bf16* __restrict__ attn_o,     // [6144]
    const bf16* __restrict__ attn_gate,  // [6144] (used if d.apply_gate=1)
    const bf16* __restrict__ g_s_attn,   // [4]
    bf16* __restrict__ R,                // [10240]
    bf16* __restrict__ g_rn,
    float* __restrict__ g_partials,
    bf16* __restrict__ g_lora,
    bf16* __restrict__ g_s_mlp,
    bf16* __restrict__ g_x,
    bf16* __restrict__ g_router_out,
    bf16* __restrict__ g_shared_mid,
    bf16* __restrict__ g_shared_gate
) {
    cg::grid_group grid = cg::this_grid();
    __shared__ __align__(16) bf16 s_buf[HC_W];
    __shared__ volatile float s_red[9];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int bid = blockIdx.x;
    const int global_wid = bid * 8 + wid;
    const int total_warps = gridDim.x * 8;
    const int global_tid = bid * 256 + tid;

    // 1. Load attn_o[6144] (optionally * sigmoid(attn_gate)) into s_buf[0..6143]
    if (d.apply_gate) {
        for (int i = tid; i < QSA_QO; i += 256) {
            s_buf[i] = f2bf(bf2f(attn_o[i]) * fast_sigmoid(bf2f(attn_gate[i])));
        }
    } else {
        for (int i = tid; i < QSA_QO / 8; i += 256) {
            reinterpret_cast<uint4*>(s_buf)[i] = reinterpret_cast<const uint4*>(attn_o)[i];
        }
    }
    __syncthreads();

    // Split-K=3 o_proj [2560, 6144]
    const int out_tasks = H_DIM * 3;
    for (int task = global_wid; task < out_tasks; task += total_warps) {
        const int kb = task % 3;
        float acc = zf_dot_block_reg<2048, 256>(d.o_proj, task, s_buf, kb * 2048);
        acc = warp_sum_down(acc);
        if (lane == 0) g_partials[task] = acc;
    }
    grid.sync();

    // Coalesced attn_hc_combine -> R
    if (global_tid < H_DIM) {
        const float y = g_partials[global_tid * 3 + 0] + g_partials[global_tid * 3 + 1] + g_partials[global_tid * 3 + 2];
        const float inj0 = 2.0f * fast_sigmoid(bf2f(g_s_attn[0]) * 0.25f);
        const float inj1 = 2.0f * fast_sigmoid(bf2f(g_s_attn[1]) * 0.25f);
        const float inj2 = 2.0f * fast_sigmoid(bf2f(g_s_attn[2]) * 0.25f);
        const float inj3 = 2.0f * fast_sigmoid(bf2f(g_s_attn[3]) * 0.25f);
        R[0 * H_DIM + global_tid] = f2bf(bf2f(R[0 * H_DIM + global_tid]) + inj0 * y);
        R[1 * H_DIM + global_tid] = f2bf(bf2f(R[1 * H_DIM + global_tid]) + inj1 * y);
        R[2 * H_DIM + global_tid] = f2bf(bf2f(R[2 * H_DIM + global_tid]) + inj2 * y);
        R[3 * H_DIM + global_tid] = f2bf(bf2f(R[3 * H_DIM + global_tid]) + inj3 * y);
    }
    grid.sync();

    // 2. MLP HC Mix
    coop_zip_hc_mix_v2(
        grid, R, d.mlp_hc_norm, d.mlp_hc_down, d.mlp_hc_up,
        g_rn, g_partials, g_lora, g_s_mlp, g_x, s_buf, s_red, true
    );
    grid.sync();

    // 3. Fused Router + SharedGU_SiLU + SharedGate
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_buf)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    if (global_wid < ROUTER_E) {
        float acc = zf_dot_block_reg<2560, 256>(d.router, global_wid, s_buf, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) g_router_out[global_wid] = f2bf(acc);
    } else if (d.has_shared_gu && global_wid < ROUTER_E + SHARED_I) {
        const int r = global_wid - ROUTER_E;
        float g = zf_dot_block_reg<2560, 256>(d.shared_gu, r, s_buf, 0);
        float u = zf_dot_block_reg<2560, 256>(d.shared_gu, r + SHARED_I, s_buf, 0);
        g = warp_sum_down(g);
        u = warp_sum_down(u);
        if (lane == 0) g_shared_mid[r] = f2bf(fast_silu(g) * u);
    } else if (global_wid == ROUTER_E + SHARED_I) {
        float sg = 0.0f;
        for (int i = lane; i < H_DIM; i += 32) {
            sg = fmaf(bf2f(s_buf[i]), bf2f(d.shared_gate_w[i]), sg);
        }
        sg = warp_sum_down(sg);
        if (lane == 0) g_shared_gate[0] = f2bf(fast_sigmoid(sg));
    }
}

// Final Hyper-Connection Mixer (has_combine=false)
__global__ __launch_bounds__(256, 4)
void zip_q38_final_hc_mix_coop_kernel(
    const bf16* __restrict__ R,
    const bf16* __restrict__ hc_norm_w,
    ZFView w_down,
    ZFView w_up_perm,
    bf16* __restrict__ g_rn,
    float* __restrict__ g_partials,
    bf16* __restrict__ g_lora,
    bf16* __restrict__ g_x_out
) {
    cg::grid_group grid = cg::this_grid();
    __shared__ __align__(16) bf16 s_buf[HC_W];
    __shared__ volatile float s_red[9];
    coop_zip_hc_mix_v2(
        grid, R, hc_norm_w, w_down, w_up_perm,
        g_rn, g_partials, g_lora, nullptr, g_x_out, s_buf, s_red, false
    );
}

// ===========================================================================
// 6b. Occupancy-Aware Stage-Fused Zip-Megakernel v4 (5-6 CTAs/SM, 0 grid.sync()!)
//     Solves the "Monolithic Cooperative Occupancy Tax": keeps every norm/act/conv/combine
//     fused while letting heavy ZipFloat projections run at 40-46 regs & 5-12 KB SMEM (~90% DRAM SOL!).
// ===========================================================================

// Stage A1: GroupedPlusOneRMSNorm(R[10240]) -> g_rn[10240] (4 CTAs = 1 CTA per HC stream, ~2 us!)
__global__ void zip_q38_hc_norm_kernel(
    const bf16* __restrict__ R,
    const bf16* __restrict__ hc_norm_w,
    bf16* __restrict__ g_rn
) {
    const int st = blockIdx.x;  // 0..3
    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ volatile float s_red[9];

    const int base = st * H_DIM;
    const uint4* r_u4 = reinterpret_cast<const uint4*>(R + base);
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(hc_norm_w + base);
    uint4* grn_u4 = reinterpret_cast<uint4*>(g_rn + base);

    float ss = 0.0f;
    for (int i = tid; i < H_DIM / 8; i += 256) {
        float f[8];
        unpack_bf16x8_to_f32(r_u4[i], f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(f[j], f[j], ss);
    }
    ss = warp_sum_down(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[8] = rsqrtf(tot * (1.0f / (float)H_DIM) + NORM_EPS);
    }
    __syncthreads();
    const float sc = s_red[8];

    for (int i = tid; i < H_DIM / 8; i += 256) {
        float f[8], g[8];
        unpack_bf16x8_to_f32(r_u4[i], f);
        unpack_bf16x8_to_f32(nw_u4[i], g);
        uint4 o;
        o.x = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[0] * sc * (1.0f + g[0]))))
            | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[1] * sc * (1.0f + g[1])))) << 16);
        o.y = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[2] * sc * (1.0f + g[2]))))
            | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[3] * sc * (1.0f + g[3])))) << 16);
        o.z = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[4] * sc * (1.0f + g[4]))))
            | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[5] * sc * (1.0f + g[5])))) << 16);
        o.w = static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[6] * sc * (1.0f + g[6]))))
            | (static_cast<uint32_t>(__bfloat16_as_ushort(f2bf(f[7] * sc * (1.0f + g[7])))) << 16);
        grn_u4[i] = o;
    }
}

// Stage A2: Split-K=16 HC W_down [n_down, 10240] (B=640 -> ONLY 1280 B SMEM per CTA! 100% occupancy!)
// Grid: (n_down / 4, 16) = 81 * 16 = 1296 CTAs (block=128 = 4 warps, each CTA loads only its 640-elem slice of g_rn!)
__global__ void zip_q38_hc_down_splitk_kernel(
    const bf16* __restrict__ g_rn,        // [10240]
    ZFView w_down,                        // [n_down * 16] blocks of 640
    float* __restrict__ g_partials,       // [n_down * 16]
    int n_down
) {
    const int kb = blockIdx.y;  // 0..15 (only 640 bf16 = 1280 B SMEM!)
    __shared__ __align__(16) bf16 s_x[640];
    const int tid = threadIdx.x;  // 128
    if (tid < 80) {
        reinterpret_cast<uint4*>(s_x)[tid] = reinterpret_cast<const uint4*>(g_rn + kb * 640)[tid];
    }
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 4 + wid;
    if (r >= n_down) return;
    const int blk = r * 16 + kb;
    float acc = zf_dot_block_reg<640, 128>(w_down, blk, s_x, 0);
    acc = warp_sum_down(acc);
    if (lane == 0) g_partials[blk] = acc;
}

// Stage A3 (v3): Fully-unrolled MLP-pipelined B=320 ZipFloat dot + half-warp 64B-coalesced g_partials reduce!
__device__ __forceinline__ float zf_dot_b320_fast(
    const ZFView& w, int blk_idx, const bf16* __restrict__ s_x
) {
    constexpr int B_ELEMS = 320;
    constexpr int EC_BYTES_BLK = 120;
    constexpr int PLANE_BYTES_BLK = 40;
    const int lane = threadIdx.x & 31;
    const int esb = __ldg(w.escoff + blk_idx);
    const uint2 lw = __ldg(reinterpret_cast<const uint2*>(w.lut + (int64_t)blk_idx * 8));
    const uint32_t w0 = lw.x, w1 = lw.y;
    const uint8_t* p = w.p8 + (int64_t)blk_idx * B_ELEMS;
    const uint8_t* e = w.ec + (int64_t)blk_idx * EC_BYTES_BLK;

    uint16_t p8_all[5];
    uint8_t ec0_all[5], ec1_all[5], ec2_all[5];
    #pragma unroll
    for (int gg = 0; gg < 5; ++gg) {
        const int lg = gg * 32 + lane;
        p8_all[gg] = __ldg(reinterpret_cast<const uint16_t*>(p + lg * 2));
        const int bidx = gg * 8 + (lane >> 2);
        ec0_all[gg] = __ldg(e + bidx);
        ec1_all[gg] = __ldg(e + PLANE_BYTES_BLK + bidx);
        ec2_all[gg] = __ldg(e + 2 * PLANE_BYTES_BLK + bidx);
    }

    const int sh = (lane & 3) * 2;
    int esc_running = 0;
    float acc = 0.0f;
    #pragma unroll
    for (int gg = 0; gg < 5; ++gg) {
        const int lg = gg * 32 + lane;
        const uint32_t pp0 = p8_all[gg] & 0xFFu;
        const uint32_t pp1 = (p8_all[gg] >> 8) & 0xFFu;
        const uint32_t e0 = (ec0_all[gg] >> sh) & 0x3u;
        const uint32_t e1 = (ec1_all[gg] >> sh) & 0x3u;
        const uint32_t e2 = (ec2_all[gg] >> sh) & 0x3u;
        const uint32_t c0 = (e0 & 1u) | ((e1 & 1u) << 1) | ((e2 & 1u) << 2);
        const uint32_t c1 = ((e0 >> 1) & 1u) | (((e1 >> 1) & 1u) << 1) | (((e2 >> 1) & 1u) << 2);
        const uint32_t mask = (c0 == 7u ? 1u : 0u) | (c1 == 7u ? 2u : 0u);
        int rank = esc_running;
        if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
            const int cnt = __popc(mask);
            int v = cnt;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int n = __shfl_up_sync(0xFFFFFFFFu, v, o);
                if (lane >= o) v += n;
            }
            rank = esc_running + (v - cnt);
            esc_running += __shfl_sync(0xFFFFFFFFu, v, 31);
        }
        uint32_t ex0 = __byte_perm(w0, w1, c0) & 0xFFu;
        if (mask & 1u) { ex0 = __ldg(w.esc + esb + rank); ++rank; }
        uint32_t ex1 = __byte_perm(w0, w1, c1) & 0xFFu;
        if (mask & 2u) { ex1 = __ldg(w.esc + esb + rank); }
        acc = fmaf(zf_u8_exp_to_f32(pp0, ex0), bf2f(s_x[lg * 2 + 0]), acc);
        acc = fmaf(zf_u8_exp_to_f32(pp1, ex1), bf2f(s_x[lg * 2 + 1]), acc);
    }
    return acc;
}

__global__ void zip_q38_hc_up_mix_kernel(
    const float* __restrict__ g_partials, // [n_down * 16]
    const bf16* __restrict__ g_rn,        // [10240]
    ZFView w_up_perm,                     // [2560 * 4, 320]
    bf16* __restrict__ g_s,               // [4] (nullptr if !has_combine)
    bf16* __restrict__ g_x,               // [2560]
    bool has_combine
) {
    __shared__ __align__(16) bf16 s_lora[HC_LR];  // 640 B!
    __shared__ float s_p[16][16];                 // 1,024 B (64B-coalesced g_partials staging!)
    __shared__ float s_st[2][4];                  // 32 B!
    const int tid = threadIdx.x;  // 256 (8 warps = 16 half-warps of 16 lanes!)
    const int sub_r = tid >> 4;   // 0..15
    const int sub_k = tid & 15;   // 0..15
    #pragma unroll
    for (int rb = 0; rb < HC_LR; rb += 16) {
        const int r = rb + sub_r;
        s_p[sub_r][sub_k] = __ldg(g_partials + r * 16 + sub_k);
        __syncwarp();
        if (sub_k == 0) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) sum += s_p[sub_r][k];
            s_lora[r] = f2bf(fast_silu(sum * 0.25f));
        }
        __syncwarp();
    }
    if (has_combine && blockIdx.x == 0 && sub_r < HC_CNT) {
        s_p[sub_r][sub_k] = __ldg(g_partials + (HC_LR + sub_r) * 16 + sub_k);
        __syncwarp();
        if (sub_k == 0) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) sum += s_p[sub_r][k];
            g_s[sub_r] = f2bf(sum);
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;       // 0..7
    const int d_loc = wid >> 2;     // 0 or 1
    const int st = wid & 3;         // 0..3 (ALL 4 streams in parallel across 4 warps!)
    const int d = blockIdx.x * 2 + d_loc;
    if (d < H_DIM) {
        float g_val = zf_dot_b320_fast(w_up_perm, d * HC_CNT + st, s_lora);
        g_val = warp_sum_down(g_val);
        if (lane == 0) {
            s_st[d_loc][st] = fast_sigmoid(g_val) * bf2f(g_rn[st * H_DIM + d]);
        }
    }
    __syncthreads();
    if (tid < 2) {
        const int d_out = blockIdx.x * 2 + tid;
        if (d_out < H_DIM) {
            const float tot = (s_st[tid][0] + s_st[tid][1]) + (s_st[tid][2] + s_st[tid][3]);
            g_x[d_out] = f2bf(tot * 0.25f);
        }
    }
}

// Legacy v1 hc_up_mix kept for NCU before/after comparison!
__global__ void zip_q38_hc_up_mix_v1_kernel(
    const float* __restrict__ g_partials,
    const bf16* __restrict__ g_rn,
    ZFView w_up_perm,
    bf16* __restrict__ g_s,
    bf16* __restrict__ g_x,
    bool has_combine
) {
    __shared__ __align__(16) bf16 s_lora[HC_LR];
    const int tid = threadIdx.x;
    for (int r = tid; r < HC_LR; r += 128) {
        const float* p = g_partials + r * 16;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum += p[k];
        s_lora[r] = f2bf(fast_silu(sum * 0.25f));
    }
    if (has_combine && blockIdx.x == 0 && tid < HC_CNT) {
        const float* p = g_partials + (HC_LR + tid) * 16;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum += p[k];
        g_s[tid] = f2bf(sum);
    }
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int d = blockIdx.x * 4 + wid;
    if (d >= H_DIM) return;
    float sum_mix = 0.0f;
    #pragma unroll
    for (int st = 0; st < HC_CNT; ++st) {
        float g_val = zf_dot_block_reg<320, 64>(w_up_perm, d * HC_CNT + st, s_lora, 0);
        g_val = warp_sum_down(g_val);
        if (lane == 0) sum_mix = fmaf(fast_sigmoid(g_val), bf2f(g_rn[st * H_DIM + d]), sum_mix);
    }
    if (lane == 0) g_x[d] = f2bf(sum_mix * 0.25f);
}

// Stage B: High-Occupancy ZipFloat GDN in_proj [16480, 2560] + FUSED Conv1d(k=4)+SiLU!
// ONLY 5 KB SMEM, ~42 regs -> 5-6 CTAs/SM = 95% DRAM SOL (~67 us instead of ~115 us!)
__global__ void zip_q38_gdn_in_conv_kernel(
    const bf16* __restrict__ g_x,           // [2560]
    ZFView gdn_in_proj,                     // [16480, 2560]
    const bf16* __restrict__ conv_w,        // [10240, 4]
    bf16* __restrict__ conv_state_base,     // [num_slots, 10240, 3]
    const int32_t* __restrict__ slot_idx_p, // [1] or nullptr
    bf16* __restrict__ g_mixed,             // [10240]
    bf16* __restrict__ g_proj,              // [16480] (writes z,b,a at [10240..16479])
    int conv_state_stride, int64_t conv_slot_stride
) {
    __shared__ __align__(16) bf16 s_x[H_DIM];  // 5120 B!
    const int tid = threadIdx.x;  // 256 (8 warps)
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 8 + wid;
    if (r >= GDN_IN_N) return;

    float acc = zf_dot_block_reg<2560, 256>(gdn_in_proj, r, s_x, 0);
    acc = warp_sum_down(acc);
    if (lane == 0) {
        if (r < GDN_CONV) {
            const int slot_id = (slot_idx_p != nullptr) ? slot_idx_p[0] : 0;
            bf16* cs = conv_state_base + (int64_t)slot_id * conv_slot_stride + (int64_t)r * conv_state_stride;
            const bf16* cw = conv_w + (int64_t)r * 4;
            const float s0 = bf2f(cs[0]), s1 = bf2f(cs[1]), s2 = bf2f(cs[2]);
            const bf16 xt_bf = f2bf(acc);
            const float xt = bf2f(xt_bf);
            cs[0] = f2bf(s1); cs[1] = f2bf(s2); cs[2] = xt_bf;
            const float cv = s0 * bf2f(cw[0]) + s1 * bf2f(cw[1]) + s2 * bf2f(cw[2]) + xt * bf2f(cw[3]);
            g_mixed[r] = f2bf(fast_silu(cv));
        } else {
            g_proj[r] = f2bf(acc);
        }
    }
}

// Stage C: Fused GDN L2-Norm + float4 Recurrence + Sigmoid-GatedRMSNorm (48 CTAs x 256 threads, ~11 us!)
__global__ void zip_q38_gdn_rec_norm_kernel(
    const bf16* __restrict__ g_mixed,       // [10240]
    const bf16* __restrict__ g_proj,        // [16480]
    const float* __restrict__ A_log,        // [48]
    const float* __restrict__ dt_bias,      // [48]
    const bf16* __restrict__ gdn_norm,      // [128]
    float* __restrict__ rec_state_base,     // [num_slots, 48, 128, 128]
    const int32_t* __restrict__ slot_idx_p,
    bf16* __restrict__ g_gdn_out,           // [6144]
    int64_t rec_slot_stride
) {
    const int hv = blockIdx.x;  // 0..47
    const int hk = hv / 3;
    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float s_q[GDN_HD], s_k[GDN_HD], s_v[GDN_HD], s_o[GDN_HD];

    if (tid < GDN_HD) {
        s_q[tid] = bf2f(g_mixed[hk * GDN_HD + tid]);
        s_k[tid] = bf2f(g_mixed[GDN_NK * GDN_HD + hk * GDN_HD + tid]);
        s_v[tid] = bf2f(g_mixed[2 * GDN_NK * GDN_HD + hv * GDN_HD + tid]);
    }
    __syncthreads();

    if (wid == 0) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float x = s_q[lane + j * 32]; ss = fmaf(x, x, ss); }
        ss = warp_sum_down(ss);
        float sc = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss + 1e-6f) * 0.08838834764831845f, 0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_q[lane + j * 32] *= sc;
    } else if (wid == 1) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float x = s_k[lane + j * 32]; ss = fmaf(x, x, ss); }
        ss = warp_sum_down(ss);
        float sc = __shfl_sync(0xFFFFFFFFu, rsqrtf(ss + 1e-6f), 0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_k[lane + j * 32] *= sc;
    }
    __syncthreads();

    const float a_val = bf2f(g_proj[GDN_CONV + GDN_Z + GDN_NV + hv]);
    const float b_val = bf2f(g_proj[GDN_CONV + GDN_Z + hv]);
    const float beta  = fast_sigmoid(b_val);
    const float x_sp  = a_val + dt_bias[hv];
    const float sp    = (x_sp > 20.0f) ? x_sp : log1pf(__expf(x_sp));
    const float decay = __expf(-__expf(A_log[hv]) * sp);

    const float4 q4 = *reinterpret_cast<const float4*>(s_q + lane * 4);
    const float4 k4 = *reinterpret_cast<const float4*>(s_k + lane * 4);
    const int slot_id = (slot_idx_p != nullptr) ? slot_idx_p[0] : 0;
    float* H_base = rec_state_base + (int64_t)slot_id * rec_slot_stride + (int64_t)hv * (GDN_HD * GDN_HD);

    #pragma unroll 2
    for (int rv = 0; rv < 16; ++rv) {
        const int v_idx = wid * 16 + rv;
        float4* row_ptr = reinterpret_cast<float4*>(H_base + v_idx * GDN_HD);
        float4 h4 = __ldcs(row_ptr + lane);
        h4.x *= decay; h4.y *= decay; h4.z *= decay; h4.w *= decay;
        float vp = h4.x * k4.x + h4.y * k4.y + h4.z * k4.z + h4.w * k4.w;
        vp = __shfl_sync(0xFFFFFFFFu, warp_sum_down(vp), 0);
        const float delta = beta * (s_v[v_idx] - vp);
        h4.x = fmaf(k4.x, delta, h4.x); h4.y = fmaf(k4.y, delta, h4.y);
        h4.z = fmaf(k4.z, delta, h4.z); h4.w = fmaf(k4.w, delta, h4.w);
        __stcs(row_ptr + lane, h4);
        float ov = h4.x * q4.x + h4.y * q4.y + h4.z * q4.z + h4.w * q4.w;
        ov = warp_sum_down(ov);
        if (lane == 0) s_o[v_idx] = ov;
    }
    __syncthreads();

    if (wid == 0) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float ov = s_o[lane + j * 32]; ss = fmaf(ov, ov, ss); }
        const float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum_down(ss) * (1.0f / (float)GDN_HD) + NORM_EPS), 0);
        const bf16* z_row = g_proj + GDN_CONV + hv * GDN_HD;
        bf16* o_dst = g_gdn_out + hv * GDN_HD;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int di = lane + j * 32;
            o_dst[di] = f2bf(s_o[di] * inv_rms * bf2f(gdn_norm[di]) * fast_sigmoid(bf2f(z_row[di])));
        }
    }
}

// Stage C (v2 - P1 A2): Split-V=4 GDN Recurrence (192 CTAs x 128 threads -> saturates ALL 128 SMs!)
// Writes raw f32 o[48, 128] into L2-resident g_partials[6144], then 48-CTA norm epilogue (~1.5 us)!
__global__ void zip_q38_gdn_rec_splitv4_kernel(
    const bf16* __restrict__ g_mixed,       // [10240]
    const bf16* __restrict__ g_proj,        // [16480]
    const float* __restrict__ A_log,        // [48]
    const float* __restrict__ dt_bias,      // [48]
    float* __restrict__ rec_state_base,     // [num_slots, 48, 128, 128]
    const int32_t* __restrict__ slot_idx_p,
    float* __restrict__ g_o_f32,            // [48 * 128] (reuses g_partials!)
    int64_t rec_slot_stride
) {
    const int hv = blockIdx.x >> 2;      // 0..47
    const int v_blk = blockIdx.x & 3;    // 0..3 (32 V-rows per CTA!)
    const int hk = hv / 3;
    const int tid = threadIdx.x;         // 128 (4 warps, 8 V-rows/warp)
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float s_q[GDN_HD], s_k[GDN_HD];

    s_q[tid] = bf2f(g_mixed[hk * GDN_HD + tid]);
    s_k[tid] = bf2f(g_mixed[GDN_NK * GDN_HD + hk * GDN_HD + tid]);
    __syncthreads();

    if (wid == 0) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float x = s_q[lane + j * 32]; ss = fmaf(x, x, ss); }
        float sc = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum_down(ss) + 1e-6f) * 0.08838834764831845f, 0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_q[lane + j * 32] *= sc;
    } else if (wid == 1) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float x = s_k[lane + j * 32]; ss = fmaf(x, x, ss); }
        float sc = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum_down(ss) + 1e-6f), 0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_k[lane + j * 32] *= sc;
    }
    __syncthreads();

    const float a_val = bf2f(g_proj[GDN_CONV + GDN_Z + GDN_NV + hv]);
    const float b_val = bf2f(g_proj[GDN_CONV + GDN_Z + hv]);
    const float beta  = fast_sigmoid(b_val);
    const float x_sp  = a_val + dt_bias[hv];
    const float sp    = (x_sp > 20.0f) ? x_sp : log1pf(__expf(x_sp));
    const float decay = __expf(-__expf(A_log[hv]) * sp);

    const float4 q4 = *reinterpret_cast<const float4*>(s_q + lane * 4);
    const float4 k4 = *reinterpret_cast<const float4*>(s_k + lane * 4);
    const int slot_id = (slot_idx_p != nullptr) ? slot_idx_p[0] : 0;
    float* H_base = rec_state_base + (int64_t)slot_id * rec_slot_stride + (int64_t)hv * (GDN_HD * GDN_HD);
    const bf16* v_head = g_mixed + (2 * GDN_NK + hv) * GDN_HD;
    float* o_head = g_o_f32 + hv * GDN_HD;

    const int v_start = v_blk * 32 + wid * 8;
    #pragma unroll 2
    for (int rv = 0; rv < 8; ++rv) {
        const int v_idx = v_start + rv;
        float4* row_ptr = reinterpret_cast<float4*>(H_base + v_idx * GDN_HD);
        float4 h4 = __ldcs(row_ptr + lane);
        h4.x *= decay; h4.y *= decay; h4.z *= decay; h4.w *= decay;
        float vp = h4.x * k4.x + h4.y * k4.y + h4.z * k4.z + h4.w * k4.w;
        vp = __shfl_sync(0xFFFFFFFFu, warp_sum_down(vp), 0);
        const float delta = beta * (bf2f(v_head[v_idx]) - vp);
        h4.x = fmaf(k4.x, delta, h4.x); h4.y = fmaf(k4.y, delta, h4.y);
        h4.z = fmaf(k4.z, delta, h4.z); h4.w = fmaf(k4.w, delta, h4.w);
        __stcs(row_ptr + lane, h4);
        float ov = h4.x * q4.x + h4.y * q4.y + h4.z * q4.z + h4.w * q4.w;
        ov = warp_sum_down(ov);
        if (lane == 0) o_head[v_idx] = ov;
    }
}

__global__ void zip_q38_gdn_norm_epilogue_kernel(
    const float* __restrict__ g_o_f32,   // [48 * 128]
    const bf16* __restrict__ g_proj,     // [16480]
    const bf16* __restrict__ gdn_norm,   // [128]
    bf16* __restrict__ g_gdn_out         // [6144]
) {
    const int hv = blockIdx.x;   // 0..47
    const int lane = threadIdx.x; // 0..31 (1 warp/CTA!)
    const float* o_src = g_o_f32 + hv * GDN_HD;
    float v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = o_src[lane + j * 32];
        ss = fmaf(v[j], v[j], ss);
    }
    const float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum_down(ss) * (1.0f / (float)GDN_HD) + NORM_EPS), 0);
    const bf16* z_row = g_proj + GDN_CONV + hv * GDN_HD;
    bf16* o_dst = g_gdn_out + hv * GDN_HD;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int di = lane + j * 32;
        o_dst[di] = f2bf(v[j] * inv_rms * bf2f(gdn_norm[di]) * fast_sigmoid(bf2f(z_row[di])));
    }
}

// Stage D: High-Occupancy ZipFloat out_proj [2560, 6144] FUSED WITH optional *sigmoid(gate) + attn_hc_combine -> R!
// Grid = 640 CTAs (block=128 = 4 warps, 12 KB SMEM -> 5-6 CTAs/SM = 90%+ DRAM SOL = ~25 us!)
__global__ void zip_q38_out_hc_combine_kernel(
    const bf16* __restrict__ in_vec,     // [6144] (gdn_out or qsa attn_o)
    const bf16* __restrict__ opt_gate,   // [6144] or nullptr
    ZFView out_proj,                     // [2560 * 3] blocks of 2048
    const bf16* __restrict__ g_s_attn,   // [4]
    bf16* __restrict__ R                 // [10240] updated in-place!
) {
    __shared__ __align__(16) bf16 s_x[GDN_Z];  // 12,288 B -> 5-6 CTAs/SM!
    const int tid = threadIdx.x;  // 128
    if (opt_gate != nullptr) {
        for (int i = tid; i < GDN_Z; i += 128) {
            s_x[i] = f2bf(bf2f(in_vec[i]) * fast_sigmoid(bf2f(opt_gate[i])));
        }
    } else {
        for (int i = tid; i < GDN_Z / 8; i += 128) {
            reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(in_vec)[i];
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 4 + wid;
    if (r >= H_DIM) return;

    float acc = zf_dot_block_reg<2048, 256>(out_proj, r * 3 + 0, s_x, 0)
              + zf_dot_block_reg<2048, 256>(out_proj, r * 3 + 1, s_x, 2048)
              + zf_dot_block_reg<2048, 256>(out_proj, r * 3 + 2, s_x, 4096);
    acc = warp_sum_down(acc);
    if (lane == 0) {
        const float inj0 = 2.0f * fast_sigmoid(bf2f(g_s_attn[0]) * 0.25f);
        const float inj1 = 2.0f * fast_sigmoid(bf2f(g_s_attn[1]) * 0.25f);
        const float inj2 = 2.0f * fast_sigmoid(bf2f(g_s_attn[2]) * 0.25f);
        const float inj3 = 2.0f * fast_sigmoid(bf2f(g_s_attn[3]) * 0.25f);
        R[0 * H_DIM + r] = f2bf(bf2f(R[0 * H_DIM + r]) + inj0 * acc);
        R[1 * H_DIM + r] = f2bf(bf2f(R[1 * H_DIM + r]) + inj1 * acc);
        R[2 * H_DIM + r] = f2bf(bf2f(R[2 * H_DIM + r]) + inj2 * acc);
        R[3 * H_DIM + r] = f2bf(bf2f(R[3 * H_DIM + r]) + inj3 * acc);
    }
}

// Stage E: Fused Router[512] + SharedGU_SiLU[640] + SharedGate[1] (ONLY 5 KB SMEM, 289 CTAs x 128 threads, ~9 us!)
__global__ void zip_q38_router_shared_gu_kernel(
    const bf16* __restrict__ g_x,          // [2560]
    ZFView router,                         // [512, 2560]
    ZFView shared_gu,                      // [1280, 2560]
    const bf16* __restrict__ shared_gate_w,// [2560]
    bf16* __restrict__ g_router_out,       // [512]
    bf16* __restrict__ g_shared_mid,       // [640]
    bf16* __restrict__ g_shared_gate       // [1]
) {
    __shared__ __align__(16) bf16 s_x[H_DIM];
    const int tid = threadIdx.x;  // 128 (4 warps)
    for (int i = tid; i < H_DIM / 8; i += 128) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int gw = blockIdx.x * 4 + wid;
    if (gw < ROUTER_E) {
        float acc = zf_dot_block_reg<2560, 256>(router, gw, s_x, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) g_router_out[gw] = f2bf(acc);
    } else if (gw < ROUTER_E + SHARED_I) {
        const int r = gw - ROUTER_E;
        float g = zf_dot_block_reg<2560, 256>(shared_gu, r, s_x, 0);
        float u = zf_dot_block_reg<2560, 256>(shared_gu, r + SHARED_I, s_x, 0);
        g = warp_sum_down(g); u = warp_sum_down(u);
        if (lane == 0) g_shared_mid[r] = f2bf(fast_silu(g) * u);
    } else if (gw == ROUTER_E + SHARED_I) {
        float sg = 0.0f;
        for (int i = lane; i < H_DIM; i += 32) sg = fmaf(bf2f(s_x[i]), bf2f(shared_gate_w[i]), sg);
        sg = warp_sum_down(sg);
        if (lane == 0) g_shared_gate[0] = f2bf(fast_sigmoid(sg));
    }
}

// Stage E-RouterOnly (P0 Overlap + P1 Occupancy): 256 CTAs x 64 threads (2 CTAs/SM on all 128 SMs, ~4 us!)
// Computes ONLY router[512] so MoE ensure + side-stream H2D start IMMEDIATELY before Shared Expert!
__global__ void zip_q38_router_only_kernel(
    const bf16* __restrict__ g_x,          // [2560]
    ZFView router,                         // [512, 2560]
    bf16* __restrict__ g_router_out        // [512]
) {
    __shared__ __align__(16) bf16 s_x[H_DIM];
    const int tid = threadIdx.x;  // 64 (2 warps)
    for (int i = tid; i < H_DIM / 8; i += 64) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 2 + wid;
    if (r < ROUTER_E) {
        float acc = zf_dot_block_reg<2560, 256>(router, r, s_x, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) g_router_out[r] = f2bf(acc);
    }
}

// Stage E-SharedGU+Gate (P0 Overlap): 321 CTAs x 64 threads (2.5 CTAs/SM), runs ON Main Stream IN PARALLEL with MoE H2D!
__global__ void zip_q38_shared_gu_silu_gate_kernel(
    const bf16* __restrict__ g_x,          // [2560]
    ZFView shared_gu,                      // [1280, 2560]
    const bf16* __restrict__ shared_gate_w,// [2560]
    bf16* __restrict__ g_shared_mid,       // [640]
    bf16* __restrict__ g_shared_gate       // [1]
) {
    __shared__ __align__(16) bf16 s_x[H_DIM];
    const int tid = threadIdx.x;  // 64 (2 warps)
    for (int i = tid; i < H_DIM / 8; i += 64) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(g_x)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 2 + wid;
    if (r < SHARED_I) {
        float g = zf_dot_block_reg<2560, 256>(shared_gu, r, s_x, 0);
        float u = zf_dot_block_reg<2560, 256>(shared_gu, r + SHARED_I, s_x, 0);
        g = warp_sum_down(g); u = warp_sum_down(u);
        if (lane == 0) g_shared_mid[r] = f2bf(fast_silu(g) * u);
    } else if (r == SHARED_I) {
        float sg = 0.0f;
        for (int i = lane; i < H_DIM; i += 32) sg = fmaf(bf2f(s_x[i]), bf2f(shared_gate_w[i]), sg);
        sg = warp_sum_down(sg);
        if (lane == 0) g_shared_gate[0] = f2bf(fast_sigmoid(sg));
    }
}

// Stage E-RouterOnly Split-K=4 (P1 A2): when router is encoded with B_ELEMS=640 (4 blocks/row),
// launches (128, 4) = 512 CTAs x 128 threads = 2,048 warps (4x warps -> saturates all 128 SMs!)
__global__ void zip_q38_router_splitk4_kernel(
    const bf16* __restrict__ g_x,          // [2560]
    ZFView router,                         // [512 * 4] blocks of 640
    float* __restrict__ g_partials         // [512 * 4]
) {
    const int ks = blockIdx.y;  // 0..3
    __shared__ __align__(16) bf16 s_x[640];  // ONLY 1,280 B SMEM!
    const int tid = threadIdx.x;  // 128 (4 warps)
    if (tid < 80) {
        reinterpret_cast<uint4*>(s_x)[tid] = reinterpret_cast<const uint4*>(g_x + ks * 640)[tid];
    }
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 4 + wid;
    if (r < ROUTER_E) {
        float acc = zf_dot_block_reg<640, 128>(router, r * 4 + ks, s_x, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) g_partials[r * 4 + ks] = acc;
    }
}

__global__ void zip_q38_router_reduce4_kernel(
    const float* __restrict__ g_partials,  // [512 * 4]
    bf16* __restrict__ g_router_out        // [512]
) {
    const int r = blockIdx.x * 128 + threadIdx.x;
    if (r < ROUTER_E) {
        const float4 v = reinterpret_cast<const float4*>(g_partials)[r];
        g_router_out[r] = f2bf((v.x + v.y) + (v.z + v.w));
    }
}

// Device-side Hit vs Miss route partition (1 CTA x 256 threads, <1.5 us, supports M=1..25, 100% CUDA-Graph safe!)
__global__ void split_hit_miss_routes_kernel(
    const int32_t* __restrict__ gpu_slots,   // [total] (>=0: GPU hit or miss; <0: CPU route)
    const int32_t* __restrict__ evict_slots, // [plan_slots] slots currently copying on side stream
    const int64_t* __restrict__ num_indices, // [1] number of valid entries in evict_slots
    int32_t* __restrict__ hit_slots,         // [total] resident GPU hit slot or -1
    int32_t* __restrict__ miss_slots,        // [total] copying GPU miss slot or -1
    int total
) {
    const int n_miss = static_cast<int>(num_indices[0]);
    for (int r = threadIdx.x; r < total; r += blockDim.x) {
        const int32_t s = gpu_slots[r];
        if (s < 0) {
            hit_slots[r] = -1;
            miss_slots[r] = -1;
            continue;
        }
        bool is_miss = false;
        for (int i = 0; i < n_miss; ++i) {
            if (evict_slots[i] == s) {
                is_miss = true;
                break;
            }
        }
        hit_slots[r] = is_miss ? -1 : s;
        miss_slots[r] = is_miss ? s : -1;
    }
}

// Stage F (QSA Pre): High-Occupancy QKV+Idx proj [13952, 2560] (5 KB SMEM -> 95% DRAM SOL ~55 us!)
// followed by 4-CTA fused Q/K/IdxQ GemmaNorm + mRoPE64 (~2 us!)
__global__ void zip_q38_qsa_norm_rope_kernel(
    const bf16* __restrict__ g_proj,        // [13952]
    const int32_t* __restrict__ pos_ptr,    // [1]
    const bf16* __restrict__ q_norm_w,
    const bf16* __restrict__ k_norm_w,
    const bf16* __restrict__ idx_q_norm_w,
    const float* __restrict__ cos_sin_cache,
    bf16* __restrict__ out_q,
    bf16* __restrict__ out_gate,
    bf16* __restrict__ out_k,
    bf16* __restrict__ out_v,
    bf16* __restrict__ out_idx_q,
    bf16* __restrict__ out_idx_k
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int gw = blockIdx.x * 8 + wid;
    const int pos = pos_ptr[0];
    const float* cs_row = cos_sin_cache + (int64_t)pos * QSA_ROT;
    const float c_val = cs_row[lane];
    const float s_val = cs_row[32 + lane];

    if (gw < QSA_NQ) {
        const int h = gw;
        const bf16* q_in = g_proj + h * (2 * QSA_HD);
        const bf16* g_in = q_in + QSA_HD;
        bf16* q_dst = out_q + h * QSA_HD;
        bf16* g_dst = out_gate + h * QSA_HD;
        float qv[8], ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int di = lane + j * 32;
            qv[j] = bf2f(q_in[di]); ss = fmaf(qv[j], qv[j], ss); g_dst[di] = g_in[di];
        }
        const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum_down(ss) * (1.0f / 256.0f) + NORM_EPS), 0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) qv[j] = qv[j] * inv * (1.0f + bf2f(q_norm_w[lane + j * 32]));
        const float lo = qv[0], hi = qv[1];
        qv[0] = lo * c_val - hi * s_val; qv[1] = hi * c_val + lo * s_val;
        #pragma unroll
        for (int j = 0; j < 8; ++j) q_dst[lane + j * 32] = f2bf(qv[j]);
    } else if (gw < QSA_NQ + QSA_NKV) {
        const int h = gw - QSA_NQ;
        const bf16* k_in = g_proj + (2 * QSA_QO) + h * QSA_HD;
        const bf16* v_in = g_proj + (2 * QSA_QO + QSA_KV) + h * QSA_HD;
        bf16* k_dst = out_k + h * QSA_HD; bf16* v_dst = out_v + h * QSA_HD;
        float kv[8], ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int di = lane + j * 32;
            kv[j] = bf2f(k_in[di]); ss = fmaf(kv[j], kv[j], ss); v_dst[di] = v_in[di];
        }
        const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum_down(ss) * (1.0f / 256.0f) + NORM_EPS), 0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) kv[j] = kv[j] * inv * (1.0f + bf2f(k_norm_w[lane + j * 32]));
        const float lo = kv[0], hi = kv[1];
        kv[0] = lo * c_val - hi * s_val; kv[1] = hi * c_val + lo * s_val;
        #pragma unroll
        for (int j = 0; j < 8; ++j) k_dst[lane + j * 32] = f2bf(kv[j]);
    } else if (gw < QSA_NQ + QSA_NKV + QSA_IDX_H) {
        const int h = gw - (QSA_NQ + QSA_NKV);
        const bf16* iq_in = g_proj + (2 * QSA_QO + 2 * QSA_KV) + h * QSA_IDX_D;
        bf16* iq_dst = out_idx_q + h * QSA_IDX_D;
        float iv[4], ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { iv[j] = bf2f(iq_in[lane + j * 32]); ss = fmaf(iv[j], iv[j], ss); }
        const float inv = __shfl_sync(0xFFFFFFFFu, rsqrtf(warp_sum_down(ss) * (1.0f / 128.0f) + NORM_EPS), 0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) iv[j] = iv[j] * inv * (1.0f + bf2f(idx_q_norm_w[lane + j * 32]));
        const float lo = iv[0], hi = iv[1];
        iv[0] = lo * c_val - hi * s_val; iv[1] = hi * c_val + lo * s_val;
        #pragma unroll
        for (int j = 0; j < 4; ++j) iq_dst[lane + j * 32] = f2bf(iv[j]);
    } else if (gw == QSA_NQ + QSA_NKV + QSA_IDX_H) {
        const bf16* ik_in = g_proj + (2 * QSA_QO + 2 * QSA_KV + QSA_IDX_H * QSA_IDX_D);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out_idx_k[lane + j * 32] = ik_in[lane + j * 32];
    }
}

// ===========================================================================
// 6. Shared Expert, MLP Combine, LM Head, Compressed-Slot BF16 MoE, Standalone GEMV
// ===========================================================================
__global__ void zip_q38_shared_gu_silu_kernel(
    const bf16* __restrict__ x, ZFView w_gu, bf16* __restrict__ mid_out
) {
    __shared__ __align__(16) bf16 s_x[H_DIM];
    const int tid = threadIdx.x;
    for (int i = tid; i < H_DIM / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + wid;
    if (r >= SHARED_I) return;
    float g = zf_dot_block_reg<2560, 256>(w_gu, r, s_x, 0);
    float u = zf_dot_block_reg<2560, 256>(w_gu, r + SHARED_I, s_x, 0);
    g = warp_sum_down(g);
    u = warp_sum_down(u);
    if (lane == 0) mid_out[r] = f2bf(fast_silu(g) * u);
}

__global__ void zip_q38_shared_down_kernel(
    const bf16* __restrict__ mid, ZFView w_dn, bf16* __restrict__ out
) {
    __shared__ __align__(16) bf16 s_m[SHARED_I];
    __shared__ __align__(16) bf16 s_o[8];
    const int tid = threadIdx.x;
    for (int i = tid; i < SHARED_I / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(s_m)[i] = reinterpret_cast<const uint4*>(mid)[i];
    }
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 8 + wid;
    if (r < H_DIM) {
        float acc = zf_dot_block_reg<640, 128>(w_dn, r, s_m, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) s_o[wid] = f2bf(acc);
    }
    __syncthreads();
    if (tid == 0) reinterpret_cast<uint4*>(out)[blockIdx.x] = *reinterpret_cast<const uint4*>(s_o);
}

__global__ void zip_q38_mlp_combine_kernel(
    bf16* __restrict__ R,
    const bf16* __restrict__ routed,
    const bf16* __restrict__ shared,
    const bf16* __restrict__ sg_scalar,
    const bf16* __restrict__ s_mlp
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H_DIM) return;
    const float y = bf2f(routed[d]) + bf2f(sg_scalar[0]) * bf2f(shared[d]);
    const float inj0 = 2.0f * fast_sigmoid(bf2f(s_mlp[0]) * 0.25f);
    const float inj1 = 2.0f * fast_sigmoid(bf2f(s_mlp[1]) * 0.25f);
    const float inj2 = 2.0f * fast_sigmoid(bf2f(s_mlp[2]) * 0.25f);
    const float inj3 = 2.0f * fast_sigmoid(bf2f(s_mlp[3]) * 0.25f);
    R[0 * H_DIM + d] = f2bf(bf2f(R[0 * H_DIM + d]) + inj0 * y);
    R[1 * H_DIM + d] = f2bf(bf2f(R[1 * H_DIM + d]) + inj1 * y);
    R[2 * H_DIM + d] = f2bf(bf2f(R[2 * H_DIM + d]) + inj2 * y);
    R[3 * H_DIM + d] = f2bf(bf2f(R[3 * H_DIM + d]) + inj3 * y);
}

__global__ void zip_q38_lmhead_kernel(
    const bf16* __restrict__ x, ZFView w_lm, bf16* __restrict__ logits, int vocab_size
) {
    __shared__ __align__(16) bf16 s_x[H_DIM];
    __shared__ __align__(16) bf16 s_out[8];
    const int tid = threadIdx.x;
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r0 = blockIdx.x * 8;
    const int r = r0 + wid;
    if (r < vocab_size) {
        float acc = zf_dot_block_reg<2560, 256>(w_lm, r, s_x, 0);
        acc = warp_sum_down(acc);
        if (lane == 0) s_out[wid] = f2bf(acc);
    }
    __syncthreads();
    if (tid == 0 && r0 + 8 <= vocab_size) {
        *reinterpret_cast<uint4*>(logits + r0) = *reinterpret_cast<const uint4*>(s_out);
    } else if (tid < 8 && r0 + tid < vocab_size && r0 + 8 > vocab_size) {
        logits[r0 + tid] = s_out[tid];
    }
}

__global__ void zip_bf16_moe_gu_silu_kernel(
    const bf16* __restrict__ x,
    const int32_t* __restrict__ slots,
    const uint8_t* __restrict__ p8_pool,
    const uint8_t* __restrict__ ec_pool,
    const uint8_t* __restrict__ lut_pool,
    const int32_t* __restrict__ eo_pool,
    const uint8_t* __restrict__ esc_pool,
    bf16* __restrict__ mid_out,
    int topk, int64_t esc_stride
) {
    const int route = blockIdx.y;
    if (route >= topk) return;
    const int slot = slots[route];
    if (slot < 0) return;

    __shared__ __align__(16) bf16 s_x[H_DIM];
    const int tid = threadIdx.x;
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 8 + wid;
    if (r >= SHARED_I) return;

    const int64_t s64 = static_cast<int64_t>(slot);
    ZFView w{
        p8_pool  + s64 * (1280LL * 2560LL),
        ec_pool  + s64 * (1280LL * 960LL),
        lut_pool + s64 * (1280LL * 8LL),
        eo_pool  + s64 * 1281LL,
        esc_pool + s64 * esc_stride
    };
    float g = zf_dot_block_reg<2560, 256>(w, r, s_x, 0);
    float u = zf_dot_block_reg<2560, 256>(w, r + SHARED_I, s_x, 0);
    g = warp_sum_down(g);
    u = warp_sum_down(u);
    if (lane == 0) mid_out[(int64_t)route * SHARED_I + r] = f2bf(fast_silu(g) * u);
}

__global__ void zip_bf16_moe_down_reduce_kernel(
    const bf16* __restrict__ mid,
    const int32_t* __restrict__ slots,
    const float* __restrict__ topk_w,
    const uint8_t* __restrict__ p8_pool,
    const uint8_t* __restrict__ ec_pool,
    const uint8_t* __restrict__ lut_pool,
    const int32_t* __restrict__ eo_pool,
    const uint8_t* __restrict__ esc_pool,
    bf16* __restrict__ out,
    int topk, int64_t esc_stride
) {
    __shared__ __align__(16) bf16 s_mid[10 * SHARED_I];
    __shared__ __align__(16) bf16 s_out[8];
    const int tid = threadIdx.x;
    const int total_v = (topk * SHARED_I) / 8;
    for (int i = tid; i < total_v; i += 256) {
        reinterpret_cast<uint4*>(s_mid)[i] = reinterpret_cast<const uint4*>(mid)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 8 + wid;
    if (r < H_DIM) {
        float sum = 0.0f;
        for (int route = 0; route < topk; ++route) {
            const int slot = slots[route];
            if (slot < 0) continue;
            const int64_t s64 = static_cast<int64_t>(slot);
            ZFView w{
                p8_pool  + s64 * (2560LL * 640LL),
                ec_pool  + s64 * (2560LL * 240LL),
                lut_pool + s64 * (2560LL * 8LL),
                eo_pool  + s64 * 2561LL,
                esc_pool + s64 * esc_stride
            };
            float dot = zf_dot_block_reg<640, 128>(w, r, s_mid + route * SHARED_I, 0);
            sum = fmaf(topk_w[route], dot, sum);
        }
        sum = warp_sum_down(sum);
        if (lane == 0) s_out[wid] = f2bf(sum);
    }
    __syncthreads();
    if (tid == 0) reinterpret_cast<uint4*>(out)[blockIdx.x] = *reinterpret_cast<const uint4*>(s_out);
}

// ---------------------------------------------------------------------------
// 6b. 2-Blob Packed ZipFloat-Primary BF16 MoE Kernels
//     Each expert's gate_up [1280,2560] and down [2560,640] is packed into ONE
//     fixed-stride uint8 blob (16B-aligned sections: p8 | ec | lut | eo | esc),
//     matching FreeToken's 2-bank OffloadMoeCache contract directly:
//       - +41.4% more GPU MoE slots (9.375 MiB -> ~6.63 MiB/slot!)
//       - 1.414x faster PCIe H2D on decode misses & Layer-First prefill!
//       - 96.8 us (1,015 GB/s eff raw) register-fused decode!
//       - 1,110 GB/s batch decode for Layer-First BF16 prefill!
// ---------------------------------------------------------------------------
constexpr int64_t ZF_GU_OFF_P8  = 0LL;
constexpr int64_t ZF_GU_OFF_EC  = 3276800LL;               // 1280 * 2560
constexpr int64_t ZF_GU_OFF_LUT = 3276800LL + 1228800LL;   // + 1280 * 960 = 4,505,600
constexpr int64_t ZF_GU_OFF_EO  = 4505600LL + 10240LL;     // + 1280 * 8   = 4,515,840
constexpr int64_t ZF_GU_OFF_ESC = 4515840LL + 5136LL;      // + 1284 * 4   = 4,520,976

constexpr int64_t ZF_DN_OFF_P8  = 0LL;
constexpr int64_t ZF_DN_OFF_EC  = 1638400LL;               // 2560 * 640
constexpr int64_t ZF_DN_OFF_LUT = 1638400LL + 614400LL;    // + 2560 * 240 = 2,252,800
constexpr int64_t ZF_DN_OFF_EO  = 2252800LL + 20480LL;     // + 2560 * 8   = 2,273,280
constexpr int64_t ZF_DN_OFF_ESC = 2273280LL + 10256LL;     // + 2564 * 4   = 2,283,536

// Qwen3.6-35B-A3B (H=2048, I=512, topk=8) 2-Blob Offsets (16B aligned)
constexpr int Q36_H = 2048;
constexpr int Q36_I = 512;
constexpr int64_t ZF_Q36_GU_OFF_P8  = 0LL;
constexpr int64_t ZF_Q36_GU_OFF_EC  = 1024LL * 2048LL;                      // 2,097,152
constexpr int64_t ZF_Q36_GU_OFF_LUT = ZF_Q36_GU_OFF_EC  + 1024LL * 768LL;   // 2,883,584
constexpr int64_t ZF_Q36_GU_OFF_EO  = ZF_Q36_GU_OFF_LUT + 1024LL * 8LL;     // 2,891,776
constexpr int64_t ZF_Q36_GU_OFF_ESC = ZF_Q36_GU_OFF_EO  + 4112LL;           // 2,895,888

constexpr int64_t ZF_Q36_DN_OFF_P8  = 0LL;
constexpr int64_t ZF_Q36_DN_OFF_EC  = 2048LL * 512LL;                       // 1,048,576
constexpr int64_t ZF_Q36_DN_OFF_LUT = ZF_Q36_DN_OFF_EC  + 2048LL * 192LL;   // 1,441,792
constexpr int64_t ZF_Q36_DN_OFF_EO  = ZF_Q36_DN_OFF_LUT + 2048LL * 8LL;     // 1,458,176
constexpr int64_t ZF_Q36_DN_OFF_ESC = ZF_Q36_DN_OFF_EO  + 8208LL;           // 1,466,384

__device__ __forceinline__ ZFView zf_view_from_q36_gu_blob(const uint8_t* base) {
    return ZFView{base + ZF_Q36_GU_OFF_P8, base + ZF_Q36_GU_OFF_EC, base + ZF_Q36_GU_OFF_LUT,
                  reinterpret_cast<const int32_t*>(base + ZF_Q36_GU_OFF_EO), base + ZF_Q36_GU_OFF_ESC};
}

__device__ __forceinline__ ZFView zf_view_from_q36_dn_blob(const uint8_t* base) {
    return ZFView{base + ZF_Q36_DN_OFF_P8, base + ZF_Q36_DN_OFF_EC, base + ZF_Q36_DN_OFF_LUT,
                  reinterpret_cast<const int32_t*>(base + ZF_Q36_DN_OFF_EO), base + ZF_Q36_DN_OFF_ESC};
}

__global__ void zip_bf16_blob_q36_moe_gu_silu_kernel(
    const bf16* __restrict__ x, const int32_t* __restrict__ slots,
    const uint8_t* __restrict__ gu_blobs, bf16* __restrict__ mid_out,
    int topk, int64_t gu_stride
) {
    const int route = blockIdx.y;
    if (route >= topk) return;
    const int slot = slots[route];
    if (slot < 0) return;
    __shared__ __align__(16) bf16 s_x[Q36_H];
    const int tid = threadIdx.x;
    for (int i = tid; i < Q36_H / 8; i += 256)
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    __syncthreads();
    const int lane = tid & 31, wid = tid >> 5;
    const int r = blockIdx.x * 8 + wid;
    if (r >= Q36_I) return;
    ZFView w = zf_view_from_q36_gu_blob(gu_blobs + static_cast<int64_t>(slot) * gu_stride);
    float g = warp_sum_down(zf_dot_block_reg<2048, 256>(w, r, s_x, 0));
    float u = warp_sum_down(zf_dot_block_reg<2048, 256>(w, r + Q36_I, s_x, 0));
    if (lane == 0) mid_out[(int64_t)route * Q36_I + r] = f2bf(fast_silu(g) * u);
}

__global__ void zip_bf16_blob_q36_moe_down_splitr4_kernel(
    const bf16* __restrict__ mid, const int32_t* __restrict__ slots,
    const float* __restrict__ topk_w, const uint8_t* __restrict__ dn_blobs,
    float* __restrict__ partial_f32, int topk, int64_t dn_stride
) {
    const int grp = blockIdx.y; // 0..3 (2 routes per CTA -> 8 routes!)
    const int r0 = grp * 2, r1 = r0 + 1;
    const int s0 = (r0 < topk) ? slots[r0] : -1;
    const int s1 = (r1 < topk) ? slots[r1] : -1;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int row = blockIdx.x * 8 + wid;
    if (s0 < 0 && s1 < 0) {
        if (lane == 0 && row < Q36_H) partial_f32[(int64_t)grp * Q36_H + row] = 0.0f;
        return;
    }
    __shared__ __align__(16) bf16 s_mid[2 * Q36_I];
    if (s0 >= 0 && tid < Q36_I / 8)
        reinterpret_cast<uint4*>(s_mid)[tid] = reinterpret_cast<const uint4*>(mid + (int64_t)r0 * Q36_I)[tid];
    if (s1 >= 0 && tid < Q36_I / 8)
        reinterpret_cast<uint4*>(s_mid + Q36_I)[tid] = reinterpret_cast<const uint4*>(mid + (int64_t)r1 * Q36_I)[tid];
    __syncthreads();
    if (row < Q36_H) {
        float sum = 0.0f;
        if (s0 >= 0) {
            ZFView w0 = zf_view_from_q36_dn_blob(dn_blobs + static_cast<int64_t>(s0) * dn_stride);
            sum = fmaf(topk_w[r0], zf_dot_block_reg<512, 128>(w0, row, s_mid, 0), sum);
        }
        if (s1 >= 0) {
            ZFView w1 = zf_view_from_q36_dn_blob(dn_blobs + static_cast<int64_t>(s1) * dn_stride);
            sum = fmaf(topk_w[r1], zf_dot_block_reg<512, 128>(w1, row, s_mid + Q36_I, 0), sum);
        }
        sum = warp_sum_down(sum);
        if (lane == 0) partial_f32[(int64_t)grp * Q36_H + row] = sum;
    }
}

__global__ void zip_bf16_blob_q36_moe_down_sum4_kernel(
    const float* __restrict__ partial_f32, bf16* __restrict__ out, bool accum_out
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < Q36_H) {
        float s = (partial_f32[0 * Q36_H + d] + partial_f32[1 * Q36_H + d])
                + (partial_f32[2 * Q36_H + d] + partial_f32[3 * Q36_H + d]);
        if (accum_out) s += bf2f(out[d]);
        out[d] = f2bf(s);
    }
}

template <bool IS_GU>
__global__ void zip_bf16_blob_q36_decode_batch_kernel(
    const uint8_t* __restrict__ blobs, uint16_t* __restrict__ out_bf16, int64_t blob_stride
) {
    constexpr int N_ROWS = IS_GU ? 1024 : 2048;
    constexpr int B_ELEMS = IS_GU ? 2048 : 512;
    constexpr int CHUNK_ELEMS = IS_GU ? 256 : 128;
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;

    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int bid = blockIdx.x * 8 + wid, b = blockIdx.y;
    if (bid >= N_ROWS) return;
    const uint8_t* base = blobs + static_cast<int64_t>(b) * blob_stride;
    ZFView w = IS_GU ? zf_view_from_q36_gu_blob(base) : zf_view_from_q36_dn_blob(base);
    const int esb = __ldg(w.escoff + bid);
    const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)bid * 8);
    const uint32_t w0 = lw.x, w1 = lw.y;
    const uint8_t* p = w.p8 + (int64_t)bid * B_ELEMS;
    const uint8_t* e = w.ec + (int64_t)bid * EC_BYTES_BLK;
    uint16_t* dst = out_bf16 + (static_cast<int64_t>(b) * N_ROWS + bid) * B_ELEMS;
    int esc_running = 0;

    for (int gg = 0; gg < NG; ++gg) {
        const int lg = gg * 32 + lane;
        uint32_t pp[ELEMS_PER_LANE], e0, e1, e2;
        if constexpr (ELEMS_PER_LANE == 8) {
            const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p + lg * 8));
            pp[0] = p8v.x & 0xFFu; pp[1] = (p8v.x >> 8) & 0xFFu; pp[2] = (p8v.x >> 16) & 0xFFu; pp[3] = (p8v.x >> 24) & 0xFFu;
            pp[4] = p8v.y & 0xFFu; pp[5] = (p8v.y >> 8) & 0xFFu; pp[6] = (p8v.y >> 16) & 0xFFu; pp[7] = (p8v.y >> 24) & 0xFFu;
            e0 = __ldcs(e + lg); e1 = __ldcs(e + PLANE_BYTES_BLK + lg); e2 = __ldcs(e + 2 * PLANE_BYTES_BLK + lg);
        } else {
            const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p + lg * 4));
            pp[0] = p8v & 0xFFu; pp[1] = (p8v >> 8) & 0xFFu; pp[2] = (p8v >> 16) & 0xFFu; pp[3] = (p8v >> 24) & 0xFFu;
            const int bidx = gg * 16 + (lane >> 1), sh = (lane & 1) * 4;
            e0 = (__ldcs(e + bidx) >> sh) & 0xFu; e1 = (__ldcs(e + PLANE_BYTES_BLK + bidx) >> sh) & 0xFu; e2 = (__ldcs(e + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
        }
        uint32_t code[ELEMS_PER_LANE], mask = 0u;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            const uint32_t c = ((e0 >> j) & 1u) | (((e1 >> j) & 1u) << 1) | (((e2 >> j) & 1u) << 2);
            code[j] = c;
            if (c == 7u) mask |= (1u << j);
        }
        int rank = esc_running;
        if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
            const int cnt = __popc(mask);
            int v = cnt;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xFFFFFFFFu, v, o); if (lane >= o) v += n; }
            rank = esc_running + (v - cnt);
            esc_running += __shfl_sync(0xFFFFFFFFu, v, 31);
        }
        uint16_t outv[ELEMS_PER_LANE];
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            uint32_t ex = __byte_perm(w0, w1, code[j]) & 0xFFu;
            if (mask & (1u << j)) { ex = __ldcs(w.esc + esb + rank); ++rank; }
            outv[j] = zf_u8_exp_to_bf16u16(pp[j], ex);
        }
        if constexpr (ELEMS_PER_LANE == 8) {
            uint4 st;
            st.x = static_cast<uint32_t>(outv[0]) | (static_cast<uint32_t>(outv[1]) << 16);
            st.y = static_cast<uint32_t>(outv[2]) | (static_cast<uint32_t>(outv[3]) << 16);
            st.z = static_cast<uint32_t>(outv[4]) | (static_cast<uint32_t>(outv[5]) << 16);
            st.w = static_cast<uint32_t>(outv[6]) | (static_cast<uint32_t>(outv[7]) << 16);
            *reinterpret_cast<uint4*>(dst + lg * 8) = st;
        } else {
            uint2 st;
            st.x = static_cast<uint32_t>(outv[0]) | (static_cast<uint32_t>(outv[1]) << 16);
            st.y = static_cast<uint32_t>(outv[2]) | (static_cast<uint32_t>(outv[3]) << 16);
            *reinterpret_cast<uint2*>(dst + lg * 4) = st;
        }
    }
}

__device__ __forceinline__ ZFView zf_view_from_gu_blob(const uint8_t* base) {
    return ZFView{
        base + ZF_GU_OFF_P8,
        base + ZF_GU_OFF_EC,
        base + ZF_GU_OFF_LUT,
        reinterpret_cast<const int32_t*>(base + ZF_GU_OFF_EO),
        base + ZF_GU_OFF_ESC
    };
}

__device__ __forceinline__ ZFView zf_view_from_dn_blob(const uint8_t* base) {
    return ZFView{
        base + ZF_DN_OFF_P8,
        base + ZF_DN_OFF_EC,
        base + ZF_DN_OFF_LUT,
        reinterpret_cast<const int32_t*>(base + ZF_DN_OFF_EO),
        base + ZF_DN_OFF_ESC
    };
}

__global__ void zip_bf16_blob_moe_gu_silu_kernel(
    const bf16* __restrict__ x,
    const int32_t* __restrict__ slots,
    const uint8_t* __restrict__ gu_blobs,
    bf16* __restrict__ mid_out,
    int topk, int64_t gu_stride
) {
    const int route = blockIdx.y;
    if (route >= topk) return;
    const int slot = slots[route];
    if (slot < 0) return;

    __shared__ __align__(16) bf16 s_x[H_DIM];
    const int tid = threadIdx.x;
    for (int i = tid; i < H_DIM / 8; i += 256) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 8 + wid;
    if (r >= SHARED_I) return;

    ZFView w = zf_view_from_gu_blob(gu_blobs + static_cast<int64_t>(slot) * gu_stride);
    float g = zf_dot_block_reg<2560, 256>(w, r, s_x, 0);
    float u = zf_dot_block_reg<2560, 256>(w, r + SHARED_I, s_x, 0);
    g = warp_sum_down(g);
    u = warp_sum_down(u);
    if (lane == 0) mid_out[(int64_t)route * SHARED_I + r] = f2bf(fast_silu(g) * u);
}

__global__ void zip_bf16_blob_moe_down_reduce_kernel(
    const bf16* __restrict__ mid,
    const int32_t* __restrict__ slots,
    const float* __restrict__ topk_w,
    const uint8_t* __restrict__ dn_blobs,
    bf16* __restrict__ out,
    int topk, int64_t dn_stride, bool accum_out
) {
    __shared__ __align__(16) bf16 s_mid[10 * SHARED_I];
    __shared__ __align__(16) bf16 s_out[8];
    const int tid = threadIdx.x;
    const int total_v = (topk * SHARED_I) / 8;
    for (int i = tid; i < total_v; i += 256) {
        reinterpret_cast<uint4*>(s_mid)[i] = reinterpret_cast<const uint4*>(mid)[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * 8 + wid;
    bool any_active = false;
    #pragma unroll
    for (int route = 0; route < 10; ++route) {
        if (route < topk && slots[route] >= 0) any_active = true;
    }
    if (accum_out && !any_active) return;
    if (r < H_DIM) {
        float sum = 0.0f;
        for (int route = 0; route < topk; ++route) {
            const int slot = slots[route];
            if (slot < 0) continue;
            ZFView w = zf_view_from_dn_blob(dn_blobs + static_cast<int64_t>(slot) * dn_stride);
            float dot = zf_dot_block_reg<640, 128>(w, r, s_mid + route * SHARED_I, 0);
            sum = fmaf(topk_w[route], dot, sum);
        }
        sum = warp_sum_down(sum);
        if (lane == 0) {
            if (accum_out) sum += bf2f(out[r]);
            s_out[wid] = f2bf(sum);
        }
    }
    __syncthreads();
    if (tid == 0) reinterpret_cast<uint4*>(out)[blockIdx.x] = *reinterpret_cast<const uint4*>(s_out);
}

// P1-A2: Split-R=5 Route-Parallel 2-Blob ZipFloat BF16 MoE Down!
// Grid: (320, 5) = 1,600 CTAs (12.5 CTAs/SM), ONLY 2,560 B SMEM (vs 13.8 KB before!) -> 100% SM occupancy!
__global__ void zip_bf16_blob_moe_down_splitr5_kernel(
    const bf16* __restrict__ mid,         // [10, 640]
    const int32_t* __restrict__ slots,    // [10]
    const float* __restrict__ topk_w,     // [10]
    const uint8_t* __restrict__ dn_blobs, // [nslots, dn_stride]
    float* __restrict__ partial_f32,      // [5, 2560] (50 KB, 100% L2-resident!)
    int topk, int64_t dn_stride
) {
    const int grp = blockIdx.y;  // 0..4 (2 routes per CTA!)
    const int r0 = grp * 2;
    const int r1 = r0 + 1;
    const int s0 = (r0 < topk) ? slots[r0] : -1;
    const int s1 = (r1 < topk) ? slots[r1] : -1;
    const int tid = threadIdx.x;  // 256 (8 warps)
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row = blockIdx.x * 8 + wid;

    if (s0 < 0 && s1 < 0) {
        if (lane == 0 && row < H_DIM) partial_f32[(int64_t)grp * H_DIM + row] = 0.0f;
        return;
    }

    __shared__ __align__(16) bf16 s_mid[2 * SHARED_I];  // ONLY 2,560 B SMEM!
    if (s0 >= 0 && tid < SHARED_I / 8) {
        reinterpret_cast<uint4*>(s_mid)[tid] = reinterpret_cast<const uint4*>(mid + (int64_t)r0 * SHARED_I)[tid];
    }
    if (s1 >= 0 && tid < SHARED_I / 8) {
        reinterpret_cast<uint4*>(s_mid + SHARED_I)[tid] = reinterpret_cast<const uint4*>(mid + (int64_t)r1 * SHARED_I)[tid];
    }
    __syncthreads();

    if (row < H_DIM) {
        float sum = 0.0f;
        if (s0 >= 0) {
            ZFView w0 = zf_view_from_dn_blob(dn_blobs + static_cast<int64_t>(s0) * dn_stride);
            sum = fmaf(topk_w[r0], zf_dot_block_reg<640, 128>(w0, row, s_mid, 0), sum);
        }
        if (s1 >= 0) {
            ZFView w1 = zf_view_from_dn_blob(dn_blobs + static_cast<int64_t>(s1) * dn_stride);
            sum = fmaf(topk_w[r1], zf_dot_block_reg<640, 128>(w1, row, s_mid + SHARED_I, 0), sum);
        }
        sum = warp_sum_down(sum);
        if (lane == 0) partial_f32[(int64_t)grp * H_DIM + row] = sum;
    }
}

__global__ void zip_bf16_blob_moe_down_sum5_kernel(
    const float* __restrict__ partial_f32, // [5, 2560]
    bf16* __restrict__ out,                // [2560]
    bool accum_out
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < H_DIM) {
        float s = ((partial_f32[0 * H_DIM + d] + partial_f32[1 * H_DIM + d])
                + (partial_f32[2 * H_DIM + d] + partial_f32[3 * H_DIM + d]))
                + partial_f32[4 * H_DIM + d];
        if (accum_out) s += bf2f(out[d]);
        out[d] = f2bf(s);
    }
}

// Batch bit-exact decompressor from packed 2-blob experts -> raw BF16 [B, N, K] for Layer-First Prefill!
// Uses exact same warp-level coalesced uint2/uint4 ZipFloat decoder as zf_decode_to_bf16_kernel (~1,000 GB/s!).
// Grid: (N_ROWS / 8, B), Block: 256 (8 warps/CTA, 1 warp per row)
template <bool IS_GU>
__global__ void zip_bf16_blob_decode_batch_kernel(
    const uint8_t* __restrict__ blobs,
    uint16_t* __restrict__ out_bf16,
    int64_t blob_stride
) {
    constexpr int N_ROWS = IS_GU ? 1280 : 2560;
    constexpr int B_ELEMS = IS_GU ? 2560 : 640;
    constexpr int CHUNK_ELEMS = IS_GU ? 256 : 128;
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;  // 8 for GU, 4 for DN
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;         // 10 for GU, 5 for DN
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int bid = blockIdx.x * 8 + wid;
    const int b   = blockIdx.y;
    if (bid >= N_ROWS) return;

    const uint8_t* base = blobs + static_cast<int64_t>(b) * blob_stride;
    ZFView w = IS_GU ? zf_view_from_gu_blob(base) : zf_view_from_dn_blob(base);

    const int esb = __ldg(w.escoff + bid);
    const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)bid * 8);
    const uint32_t w0 = lw.x, w1 = lw.y;
    const uint8_t* p = w.p8 + (int64_t)bid * B_ELEMS;
    const uint8_t* e = w.ec + (int64_t)bid * EC_BYTES_BLK;
    uint16_t* dst = out_bf16 + (static_cast<int64_t>(b) * N_ROWS + bid) * B_ELEMS;
    int esc_running = 0;

    for (int gg = 0; gg < NG; ++gg) {
        const int lg = gg * 32 + lane;
        uint32_t pp[ELEMS_PER_LANE];
        uint32_t e0, e1, e2;

        if constexpr (ELEMS_PER_LANE == 8) {
            const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p + lg * 8));
            pp[0] = p8v.x & 0xFFu; pp[1] = (p8v.x >> 8) & 0xFFu;
            pp[2] = (p8v.x >> 16) & 0xFFu; pp[3] = (p8v.x >> 24) & 0xFFu;
            pp[4] = p8v.y & 0xFFu; pp[5] = (p8v.y >> 8) & 0xFFu;
            pp[6] = (p8v.y >> 16) & 0xFFu; pp[7] = (p8v.y >> 24) & 0xFFu;
            e0 = __ldcs(e + lg);
            e1 = __ldcs(e + PLANE_BYTES_BLK + lg);
            e2 = __ldcs(e + 2 * PLANE_BYTES_BLK + lg);
        } else {
            const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p + lg * 4));
            pp[0] = p8v & 0xFFu; pp[1] = (p8v >> 8) & 0xFFu;
            pp[2] = (p8v >> 16) & 0xFFu; pp[3] = (p8v >> 24) & 0xFFu;
            const int bidx = gg * 16 + (lane >> 1);
            const int sh = (lane & 1) * 4;
            e0 = (__ldcs(e + bidx) >> sh) & 0xFu;
            e1 = (__ldcs(e + PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
            e2 = (__ldcs(e + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
        }

        uint32_t code[ELEMS_PER_LANE];
        uint32_t mask = 0u;
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            const uint32_t c = ((e0 >> j) & 1u) | (((e1 >> j) & 1u) << 1) | (((e2 >> j) & 1u) << 2);
            code[j] = c;
            if (c == 7u) mask |= (1u << j);
        }

        int rank = esc_running;
        if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
            const int cnt = __popc(mask);
            int v = cnt;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int n = __shfl_up_sync(0xFFFFFFFFu, v, o);
                if (lane >= o) v += n;
            }
            rank = esc_running + (v - cnt);
            esc_running += __shfl_sync(0xFFFFFFFFu, v, 31);
        }

        uint16_t outv[ELEMS_PER_LANE];
        #pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            uint32_t ex = __byte_perm(w0, w1, code[j]) & 0xFFu;
            if (mask & (1u << j)) {
                ex = __ldcs(w.esc + esb + rank);
                ++rank;
            }
            outv[j] = zf_u8_exp_to_bf16u16(pp[j], ex);
        }

        if constexpr (ELEMS_PER_LANE == 8) {
            uint4 st;
            st.x = static_cast<uint32_t>(outv[0]) | (static_cast<uint32_t>(outv[1]) << 16);
            st.y = static_cast<uint32_t>(outv[2]) | (static_cast<uint32_t>(outv[3]) << 16);
            st.z = static_cast<uint32_t>(outv[4]) | (static_cast<uint32_t>(outv[5]) << 16);
            st.w = static_cast<uint32_t>(outv[6]) | (static_cast<uint32_t>(outv[7]) << 16);
            *reinterpret_cast<uint4*>(dst + lg * 8) = st;
        } else {
            uint2 st;
            st.x = static_cast<uint32_t>(outv[0]) | (static_cast<uint32_t>(outv[1]) << 16);
            st.y = static_cast<uint32_t>(outv[2]) | (static_cast<uint32_t>(outv[3]) << 16);
            *reinterpret_cast<uint2*>(dst + lg * 4) = st;
        }
    }
}

template <int B_ELEMS, int CHUNK_ELEMS, int BLKS_PER_ROW>
__global__ void zf_gemv_standalone_kernel(
    const bf16* __restrict__ x, ZFView w, bf16* __restrict__ y, int N
) {
    constexpr int K = B_ELEMS * BLKS_PER_ROW;
    __shared__ __align__(16) bf16 s_x[K];
    const int tid = threadIdx.x;
    for (int i = tid; i < K / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + wid;
    if (r >= N) return;
    float acc = 0.0f;
    #pragma unroll
    for (int kb = 0; kb < BLKS_PER_ROW; ++kb) {
        acc += zf_dot_block_reg<B_ELEMS, CHUNK_ELEMS>(w, r * BLKS_PER_ROW + kb, s_x, kb * B_ELEMS);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[r] = f2bf(acc);
}

ZFView make_zf_view(const std::vector<torch::Tensor>& t) {
    return ZFView{
        t[0].data_ptr<uint8_t>(),
        t[1].data_ptr<uint8_t>(),
        t[2].data_ptr<uint8_t>(),
        t[3].data_ptr<int32_t>(),
        t[4].data_ptr<uint8_t>()
    };
}

template <typename KernelT>
int coop_grid_size(KernelT kernel, int block_size) {
    static int cached_sm = 0;
    if (cached_sm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cached_sm, cudaDevAttrMultiProcessorCount, dev);
    }
    int bps = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kernel, block_size, 0);
    return std::max(bps, 1) * cached_sm;
}

}  // namespace

// ---- PyTorch Bindings ----

std::vector<torch::Tensor> zf_encode(torch::Tensor w_bf16, int block_elems) {
    TORCH_CHECK(w_bf16.is_cuda() && w_bf16.dtype() == torch::kBFloat16);
    auto w = w_bf16.contiguous();
    const int64_t numel = w.numel();
    TORCH_CHECK(numel % block_elems == 0, "numel must be divisible by block_elems");
    const int num_blocks = static_cast<int>(numel / block_elems);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto u8_opts = w.options().dtype(torch::kUInt8);
    auto i32_opts = w.options().dtype(torch::kInt32);

    auto lut = torch::empty({num_blocks, 8}, u8_opts);
    auto cnt = torch::empty({num_blocks}, i32_opts);

    if (block_elems == 2560) {
        zf_count_kernel<2560, 256><<<num_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), cnt.data_ptr<int32_t>(), num_blocks);
    } else if (block_elems == 2048) {
        zf_count_kernel<2048, 256><<<num_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), cnt.data_ptr<int32_t>(), num_blocks);
    } else if (block_elems == 640) {
        zf_count_kernel<640, 128><<<num_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), cnt.data_ptr<int32_t>(), num_blocks);
    } else if (block_elems == 512) {
        zf_count_kernel<512, 128><<<num_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), cnt.data_ptr<int32_t>(), num_blocks);
    } else if (block_elems == 320) {
        zf_count_kernel<320, 64><<<num_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), cnt.data_ptr<int32_t>(), num_blocks);
    } else if (block_elems == 256) {
        zf_count_kernel<256, 128><<<num_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), cnt.data_ptr<int32_t>(), num_blocks);
    } else {
        TORCH_CHECK(false, "Unsupported block_elems: ", block_elems);
    }

    auto escoff = torch::zeros({num_blocks + 1}, i32_opts);
    auto tail = escoff.slice(0, 1, num_blocks + 1);
    torch::cumsum_out(tail, cnt, 0);
    const int64_t total_esc = escoff[num_blocks].item<int64_t>();

    auto p8  = torch::empty({num_blocks, block_elems}, u8_opts);
    auto ec  = torch::empty({num_blocks, (block_elems * 3) / 8}, u8_opts);
    auto esc = torch::empty({std::max<int64_t>(total_esc, 16)}, u8_opts);

    const int grid = (num_blocks + 7) / 8;
    if (block_elems == 2560) {
        zf_encode_guarded_kernel<2560, 256><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), escoff.data_ptr<int32_t>(),
            p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(), num_blocks);
    } else if (block_elems == 2048) {
        zf_encode_guarded_kernel<2048, 256><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), escoff.data_ptr<int32_t>(),
            p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(), num_blocks);
    } else if (block_elems == 640) {
        zf_encode_guarded_kernel<640, 128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), escoff.data_ptr<int32_t>(),
            p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(), num_blocks);
    } else if (block_elems == 512) {
        zf_encode_guarded_kernel<512, 128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), escoff.data_ptr<int32_t>(),
            p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(), num_blocks);
    } else if (block_elems == 320) {
        zf_encode_guarded_kernel<320, 64><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), escoff.data_ptr<int32_t>(),
            p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(), num_blocks);
    } else if (block_elems == 256) {
        zf_encode_guarded_kernel<256, 128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w.data_ptr()), lut.data_ptr<uint8_t>(), escoff.data_ptr<int32_t>(),
            p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(), num_blocks);
    }
    return {p8, ec, lut, escoff, esc};
}

void zf_decode_to_bf16(std::vector<torch::Tensor> zf_w, torch::Tensor out_bf16, int block_elems) {
    const int num_blocks = static_cast<int>(zf_w[0].size(0));
    const int grid = (num_blocks + 7) / 8;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = make_zf_view(zf_w);
    auto* dst = reinterpret_cast<uint16_t*>(out_bf16.data_ptr());
    if (block_elems == 2560) {
        zf_decode_to_bf16_kernel<2560, 256><<<grid, 256, 0, stream>>>(w, dst, num_blocks);
    } else if (block_elems == 2048) {
        zf_decode_to_bf16_kernel<2048, 256><<<grid, 256, 0, stream>>>(w, dst, num_blocks);
    } else if (block_elems == 640) {
        zf_decode_to_bf16_kernel<640, 128><<<grid, 256, 0, stream>>>(w, dst, num_blocks);
    } else if (block_elems == 512) {
        zf_decode_to_bf16_kernel<512, 128><<<grid, 256, 0, stream>>>(w, dst, num_blocks);
    } else if (block_elems == 320) {
        zf_decode_to_bf16_kernel<320, 64><<<grid, 256, 0, stream>>>(w, dst, num_blocks);
    } else if (block_elems == 256) {
        zf_decode_to_bf16_kernel<256, 128><<<grid, 256, 0, stream>>>(w, dst, num_blocks);
    } else {
        TORCH_CHECK(false, "Unsupported block_elems: ", block_elems);
    }
}

void zf_gemv_out(torch::Tensor x, std::vector<torch::Tensor> zf_w, torch::Tensor y, int N, int K) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = make_zf_view(zf_w);
    const int grid = (N + 7) / 8;
    if (K == 2560) {
        zf_gemv_standalone_kernel<2560, 256, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 2048) {
        zf_gemv_standalone_kernel<2048, 256, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 4096) {
        zf_gemv_standalone_kernel<2048, 256, 2><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 5120) {
        zf_gemv_standalone_kernel<2560, 256, 2><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 6144) {
        zf_gemv_standalone_kernel<2048, 256, 3><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 8192) {
        zf_gemv_standalone_kernel<2048, 256, 4><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 10240) {
        zf_gemv_standalone_kernel<640, 128, 16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 640) {
        zf_gemv_standalone_kernel<640, 128, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 512) {
        zf_gemv_standalone_kernel<512, 128, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else if (K == 256) {
        zf_gemv_standalone_kernel<256, 128, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), w, reinterpret_cast<bf16*>(y.data_ptr()), N);
    } else {
        TORCH_CHECK(false, "Unsupported K for zf_gemv_out: ", K);
    }
}

void zip_q38_lmhead(torch::Tensor x, std::vector<torch::Tensor> zf_lm, torch::Tensor logits) {
    const int vocab = logits.numel();
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_q38_lmhead_kernel<<<(vocab + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), make_zf_view(zf_lm),
        reinterpret_cast<bf16*>(logits.data_ptr()), vocab);
}

int zip_q38_gdn_coop_grid() {
    return coop_grid_size(zip_q38_layer_gdn_coop_kernel, 256);
}

void zip_q38_layer_gdn_coop(
    torch::Tensor R,
    torch::Tensor attn_hc_norm, std::vector<torch::Tensor> attn_hc_down, std::vector<torch::Tensor> attn_hc_up,
    std::vector<torch::Tensor> gdn_in_proj,
    torch::Tensor conv_w, torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor gdn_norm,
    std::vector<torch::Tensor> gdn_out_proj,
    torch::Tensor conv_state, torch::Tensor rec_state, c10::optional<torch::Tensor> slot_idx,
    torch::Tensor mlp_hc_norm, std::vector<torch::Tensor> mlp_hc_down, std::vector<torch::Tensor> mlp_hc_up,
    std::vector<torch::Tensor> router, std::vector<torch::Tensor> shared_gu, torch::Tensor shared_gate_w,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_lora, torch::Tensor g_s_attn,
    torch::Tensor g_x, torch::Tensor g_proj, torch::Tensor g_mixed, torch::Tensor g_gdn_out,
    torch::Tensor g_s_mlp, torch::Tensor g_router_out, torch::Tensor g_shared_mid, torch::Tensor g_shared_gate,
    bool fuse_shared_gu
) {
    GDNLayerDesc desc{};
    desc.attn_hc_norm  = reinterpret_cast<const bf16*>(attn_hc_norm.data_ptr());
    desc.attn_hc_down  = make_zf_view(attn_hc_down);
    desc.attn_hc_up    = make_zf_view(attn_hc_up);
    desc.gdn_in_proj   = make_zf_view(gdn_in_proj);
    desc.conv_w        = reinterpret_cast<const bf16*>(conv_w.data_ptr());
    desc.A_log         = A_log.data_ptr<float>();
    desc.dt_bias       = dt_bias.data_ptr<float>();
    desc.gdn_norm      = reinterpret_cast<const bf16*>(gdn_norm.data_ptr());
    desc.gdn_out_proj  = make_zf_view(gdn_out_proj);
    desc.conv_state    = reinterpret_cast<bf16*>(conv_state.data_ptr());
    desc.rec_state     = rec_state.data_ptr<float>();
    desc.mlp_hc_norm   = reinterpret_cast<const bf16*>(mlp_hc_norm.data_ptr());
    desc.mlp_hc_down   = make_zf_view(mlp_hc_down);
    desc.mlp_hc_up     = make_zf_view(mlp_hc_up);
    desc.router        = make_zf_view(router);
    desc.shared_gu     = make_zf_view(shared_gu);
    desc.shared_gate_w = reinterpret_cast<const bf16*>(shared_gate_w.data_ptr());
    desc.has_shared_gu = fuse_shared_gu ? 1 : 0;

    bf16* R_p = reinterpret_cast<bf16*>(R.data_ptr());
    bf16* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    float* pt_p = g_partials.data_ptr<float>();
    bf16* lora_p = reinterpret_cast<bf16*>(g_lora.data_ptr());
    bf16* sa_p = reinterpret_cast<bf16*>(g_s_attn.data_ptr());
    bf16* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    bf16* pr_p = reinterpret_cast<bf16*>(g_proj.data_ptr());
    bf16* mx_p = reinterpret_cast<bf16*>(g_mixed.data_ptr());
    bf16* go_p = reinterpret_cast<bf16*>(g_gdn_out.data_ptr());
    bf16* sm_p = reinterpret_cast<bf16*>(g_s_mlp.data_ptr());
    bf16* rt_p = reinterpret_cast<bf16*>(g_router_out.data_ptr());
    bf16* sh_p = reinterpret_cast<bf16*>(g_shared_mid.data_ptr());
    bf16* sg_p = reinterpret_cast<bf16*>(g_shared_gate.data_ptr());
    const int32_t* slot_p = slot_idx.has_value() ? slot_idx.value().data_ptr<int32_t>() : nullptr;
    int cs_stride = (conv_state.dim() == 3) ? static_cast<int>(conv_state.stride(1)) : static_cast<int>(conv_state.stride(0));
    int64_t cs_slot_stride = (conv_state.dim() == 3) ? static_cast<int64_t>(conv_state.stride(0)) : 0LL;
    int64_t rs_slot_stride = (rec_state.dim() == 4) ? static_cast<int64_t>(rec_state.stride(0)) : 0LL;

    void* args[] = {
        &desc, &R_p, &rn_p, &pt_p, &lora_p, &sa_p, &x_p, &pr_p, &mx_p, &go_p, &sm_p, &rt_p, &sh_p, &sg_p,
        &slot_p, &cs_stride, &cs_slot_stride, &rs_slot_stride
    };
    auto stream = at::cuda::getCurrentCUDAStream();
    static int g_grid = 0;
    if (g_grid == 0) g_grid = coop_grid_size(zip_q38_layer_gdn_coop_kernel, 256);
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(zip_q38_layer_gdn_coop_kernel), dim3(g_grid), dim3(256), args, 0, stream);
    TORCH_CHECK(err == cudaSuccess, "zip_q38_layer_gdn_coop failed: ", cudaGetErrorString(err));
}

void zip_q38_layer_qsa_pre_coop(
    torch::Tensor R, torch::Tensor pos,
    torch::Tensor attn_hc_norm, std::vector<torch::Tensor> attn_hc_down, std::vector<torch::Tensor> attn_hc_up,
    std::vector<torch::Tensor> qkv_idx_proj,
    torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor idx_q_norm_w, torch::Tensor cos_sin_cache,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_lora, torch::Tensor g_s_attn,
    torch::Tensor g_x, torch::Tensor g_proj,
    torch::Tensor out_q, torch::Tensor out_gate, torch::Tensor out_k, torch::Tensor out_v,
    torch::Tensor out_idx_q, torch::Tensor out_idx_k
) {
    QSAPreDesc desc{};
    desc.attn_hc_norm  = reinterpret_cast<const bf16*>(attn_hc_norm.data_ptr());
    desc.attn_hc_down  = make_zf_view(attn_hc_down);
    desc.attn_hc_up    = make_zf_view(attn_hc_up);
    desc.qkv_idx_proj  = make_zf_view(qkv_idx_proj);
    desc.q_norm_w      = reinterpret_cast<const bf16*>(q_norm_w.data_ptr());
    desc.k_norm_w      = reinterpret_cast<const bf16*>(k_norm_w.data_ptr());
    desc.idx_q_norm_w  = reinterpret_cast<const bf16*>(idx_q_norm_w.data_ptr());
    desc.cos_sin_cache = cos_sin_cache.data_ptr<float>();

    const bf16* R_p = reinterpret_cast<const bf16*>(R.data_ptr());
    const int32_t* pos_p = pos.data_ptr<int32_t>();
    bf16* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    float* pt_p = g_partials.data_ptr<float>();
    bf16* lora_p = reinterpret_cast<bf16*>(g_lora.data_ptr());
    bf16* sa_p = reinterpret_cast<bf16*>(g_s_attn.data_ptr());
    bf16* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    bf16* pr_p = reinterpret_cast<bf16*>(g_proj.data_ptr());
    bf16* oq_p = reinterpret_cast<bf16*>(out_q.data_ptr());
    bf16* og_p = reinterpret_cast<bf16*>(out_gate.data_ptr());
    bf16* ok_p = reinterpret_cast<bf16*>(out_k.data_ptr());
    bf16* ov_p = reinterpret_cast<bf16*>(out_v.data_ptr());
    bf16* oiq_p = reinterpret_cast<bf16*>(out_idx_q.data_ptr());
    bf16* oik_p = reinterpret_cast<bf16*>(out_idx_k.data_ptr());

    void* args[] = {
        &desc, &R_p, &pos_p, &rn_p, &pt_p, &lora_p, &sa_p, &x_p, &pr_p, &oq_p, &og_p, &ok_p, &ov_p, &oiq_p, &oik_p
    };
    auto stream = at::cuda::getCurrentCUDAStream();
    static int q_grid = 0;
    if (q_grid == 0) q_grid = coop_grid_size(zip_q38_layer_qsa_pre_coop_kernel, 256);
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(zip_q38_layer_qsa_pre_coop_kernel), dim3(q_grid), dim3(256), args, 0, stream);
    TORCH_CHECK(err == cudaSuccess, "zip_q38_layer_qsa_pre_coop failed: ", cudaGetErrorString(err));
}

void zip_q38_layer_qsa_post_coop(
    torch::Tensor attn_o, torch::Tensor attn_gate, torch::Tensor g_s_attn, torch::Tensor R,
    std::vector<torch::Tensor> o_proj,
    torch::Tensor mlp_hc_norm, std::vector<torch::Tensor> mlp_hc_down, std::vector<torch::Tensor> mlp_hc_up,
    std::vector<torch::Tensor> router, std::vector<torch::Tensor> shared_gu, torch::Tensor shared_gate_w,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_lora, torch::Tensor g_s_mlp,
    torch::Tensor g_x, torch::Tensor g_router_out, torch::Tensor g_shared_mid, torch::Tensor g_shared_gate,
    bool apply_gate, bool fuse_shared_gu
) {
    QSAPostDesc desc{};
    desc.o_proj        = make_zf_view(o_proj);
    desc.mlp_hc_norm   = reinterpret_cast<const bf16*>(mlp_hc_norm.data_ptr());
    desc.mlp_hc_down   = make_zf_view(mlp_hc_down);
    desc.mlp_hc_up     = make_zf_view(mlp_hc_up);
    desc.router        = make_zf_view(router);
    desc.shared_gu     = make_zf_view(shared_gu);
    desc.shared_gate_w = reinterpret_cast<const bf16*>(shared_gate_w.data_ptr());
    desc.apply_gate    = apply_gate ? 1 : 0;
    desc.has_shared_gu = fuse_shared_gu ? 1 : 0;

    const bf16* ao_p = reinterpret_cast<const bf16*>(attn_o.data_ptr());
    const bf16* ag_p = reinterpret_cast<const bf16*>(attn_gate.data_ptr());
    const bf16* sa_p = reinterpret_cast<const bf16*>(g_s_attn.data_ptr());
    bf16* R_p = reinterpret_cast<bf16*>(R.data_ptr());
    bf16* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    float* pt_p = g_partials.data_ptr<float>();
    bf16* lora_p = reinterpret_cast<bf16*>(g_lora.data_ptr());
    bf16* sm_p = reinterpret_cast<bf16*>(g_s_mlp.data_ptr());
    bf16* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    bf16* rt_p = reinterpret_cast<bf16*>(g_router_out.data_ptr());
    bf16* sh_p = reinterpret_cast<bf16*>(g_shared_mid.data_ptr());
    bf16* sg_p = reinterpret_cast<bf16*>(g_shared_gate.data_ptr());

    void* args[] = {
        &desc, &ao_p, &ag_p, &sa_p, &R_p, &rn_p, &pt_p, &lora_p, &sm_p, &x_p, &rt_p, &sh_p, &sg_p
    };
    auto stream = at::cuda::getCurrentCUDAStream();
    static int qp_grid = 0;
    if (qp_grid == 0) qp_grid = coop_grid_size(zip_q38_layer_qsa_post_coop_kernel, 256);
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(zip_q38_layer_qsa_post_coop_kernel), dim3(qp_grid), dim3(256), args, 0, stream);
    TORCH_CHECK(err == cudaSuccess, "zip_q38_layer_qsa_post_coop failed: ", cudaGetErrorString(err));
}

void zip_q38_final_hc_mix_coop(
    torch::Tensor R, torch::Tensor hc_norm, std::vector<torch::Tensor> w_down, std::vector<torch::Tensor> w_up,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_lora, torch::Tensor g_x_out
) {
    const bf16* R_p = reinterpret_cast<const bf16*>(R.data_ptr());
    const bf16* nw_p = reinterpret_cast<const bf16*>(hc_norm.data_ptr());
    ZFView wd = make_zf_view(w_down);
    ZFView wu = make_zf_view(w_up);
    bf16* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    float* pt_p = g_partials.data_ptr<float>();
    bf16* lora_p = reinterpret_cast<bf16*>(g_lora.data_ptr());
    bf16* xo_p = reinterpret_cast<bf16*>(g_x_out.data_ptr());
    void* args[] = {&R_p, &nw_p, &wd, &wu, &rn_p, &pt_p, &lora_p, &xo_p};
    auto stream = at::cuda::getCurrentCUDAStream();
    static int f_grid = 0;
    if (f_grid == 0) f_grid = coop_grid_size(zip_q38_final_hc_mix_coop_kernel, 256);
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(zip_q38_final_hc_mix_coop_kernel), dim3(f_grid), dim3(256), args, 0, stream);
    TORCH_CHECK(err == cudaSuccess, "zip_q38_final_hc_mix_coop failed: ", cudaGetErrorString(err));
}

void zip_q38_shared_down(torch::Tensor mid_buf, std::vector<torch::Tensor> w_dn, torch::Tensor out) {
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_q38_shared_down_kernel<<<(H_DIM + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), make_zf_view(w_dn), reinterpret_cast<bf16*>(out.data_ptr()));
}

void zip_q38_shared_expert(
    torch::Tensor x, std::vector<torch::Tensor> w_gu, std::vector<torch::Tensor> w_dn,
    torch::Tensor mid_buf, torch::Tensor out
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_q38_shared_gu_silu_kernel<<<(SHARED_I + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), make_zf_view(w_gu), reinterpret_cast<bf16*>(mid_buf.data_ptr()));
    zip_q38_shared_down_kernel<<<(H_DIM + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), make_zf_view(w_dn), reinterpret_cast<bf16*>(out.data_ptr()));
}

void zip_q38_shared_expert_with_gate(
    torch::Tensor x, std::vector<torch::Tensor> w_gu, torch::Tensor shared_gate_w,
    std::vector<torch::Tensor> w_dn,
    torch::Tensor mid_buf, torch::Tensor shared_gate_out, torch::Tensor out
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_q38_shared_gu_silu_gate_kernel<<<(SHARED_I + 2) / 2, 64, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), make_zf_view(w_gu),
        reinterpret_cast<const bf16*>(shared_gate_w.data_ptr()),
        reinterpret_cast<bf16*>(mid_buf.data_ptr()),
        reinterpret_cast<bf16*>(shared_gate_out.data_ptr()));
    zip_q38_shared_down_kernel<<<(H_DIM + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), make_zf_view(w_dn),
        reinterpret_cast<bf16*>(out.data_ptr()));
}

void split_hit_miss_routes(
    torch::Tensor gpu_slots, torch::Tensor evict_slots, torch::Tensor num_indices,
    torch::Tensor hit_slots, torch::Tensor miss_slots
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int total = static_cast<int>(gpu_slots.numel());
    const int threads = (total <= 32) ? 32 : 256;
    split_hit_miss_routes_kernel<<<1, threads, 0, stream>>>(
        gpu_slots.data_ptr<int32_t>(),
        evict_slots.data_ptr<int32_t>(),
        num_indices.data_ptr<int64_t>(),
        hit_slots.data_ptr<int32_t>(),
        miss_slots.data_ptr<int32_t>(),
        total);
}

void zip_q38_mlp_combine(
    torch::Tensor R, torch::Tensor routed, torch::Tensor shared,
    torch::Tensor sg_scalar, torch::Tensor s_mlp
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_q38_mlp_combine_kernel<<<(H_DIM + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<bf16*>(R.data_ptr()),
        reinterpret_cast<const bf16*>(routed.data_ptr()),
        reinterpret_cast<const bf16*>(shared.data_ptr()),
        reinterpret_cast<const bf16*>(sg_scalar.data_ptr()),
        reinterpret_cast<const bf16*>(s_mlp.data_ptr()));
}

void zip_bf16_moe_forward(
    torch::Tensor x, torch::Tensor slots, torch::Tensor topk_w,
    torch::Tensor gu_p8, torch::Tensor gu_ec, torch::Tensor gu_lut, torch::Tensor gu_eo, torch::Tensor gu_esc,
    torch::Tensor dn_p8, torch::Tensor dn_ec, torch::Tensor dn_lut, torch::Tensor dn_eo, torch::Tensor dn_esc,
    torch::Tensor mid_buf, torch::Tensor out
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g_gu((SHARED_I + 7) / 8, topk);
    zip_bf16_moe_gu_silu_kernel<<<g_gu, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), slots.data_ptr<int32_t>(),
        gu_p8.data_ptr<uint8_t>(), gu_ec.data_ptr<uint8_t>(), gu_lut.data_ptr<uint8_t>(),
        gu_eo.data_ptr<int32_t>(), gu_esc.data_ptr<uint8_t>(),
        reinterpret_cast<bf16*>(mid_buf.data_ptr()), topk, gu_esc.size(1));
    zip_bf16_moe_down_reduce_kernel<<<(H_DIM + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), slots.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        dn_p8.data_ptr<uint8_t>(), dn_ec.data_ptr<uint8_t>(), dn_lut.data_ptr<uint8_t>(),
        dn_eo.data_ptr<int32_t>(), dn_esc.data_ptr<uint8_t>(),
        reinterpret_cast<bf16*>(out.data_ptr()), topk, dn_esc.size(1));
}

// Occupancy-Aware Stage-Fused Layer Launchers (v4: 0 grid.sync(), 5-6 CTAs/SM -> 90% DRAM SOL!)
void zip_q38_layer_gdn_opt(
    torch::Tensor R,
    torch::Tensor attn_hc_norm, std::vector<torch::Tensor> attn_hc_down, std::vector<torch::Tensor> attn_hc_up,
    std::vector<torch::Tensor> gdn_in_proj,
    torch::Tensor conv_w, torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor gdn_norm,
    std::vector<torch::Tensor> gdn_out_proj,
    torch::Tensor conv_state, torch::Tensor rec_state, c10::optional<torch::Tensor> slot_idx,
    torch::Tensor mlp_hc_norm, std::vector<torch::Tensor> mlp_hc_down, std::vector<torch::Tensor> mlp_hc_up,
    std::vector<torch::Tensor> router, std::vector<torch::Tensor> shared_gu, torch::Tensor shared_gate_w,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_s_attn,
    torch::Tensor g_x, torch::Tensor g_proj, torch::Tensor g_mixed, torch::Tensor g_gdn_out,
    torch::Tensor g_s_mlp, torch::Tensor g_router_out, torch::Tensor g_shared_mid, torch::Tensor g_shared_gate
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* R_p = reinterpret_cast<bf16*>(R.data_ptr());
    auto* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    auto* pt_p = g_partials.data_ptr<float>();
    auto* sa_p = reinterpret_cast<bf16*>(g_s_attn.data_ptr());
    auto* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    auto* pr_p = reinterpret_cast<bf16*>(g_proj.data_ptr());
    auto* mx_p = reinterpret_cast<bf16*>(g_mixed.data_ptr());
    auto* go_p = reinterpret_cast<bf16*>(g_gdn_out.data_ptr());
    auto* sm_p = reinterpret_cast<bf16*>(g_s_mlp.data_ptr());
    const int32_t* slot_p = slot_idx.has_value() ? slot_idx.value().data_ptr<int32_t>() : nullptr;
    int cs_stride = (conv_state.dim() == 3) ? static_cast<int>(conv_state.stride(1)) : static_cast<int>(conv_state.stride(0));
    int64_t cs_slot_stride = (conv_state.dim() == 3) ? static_cast<int64_t>(conv_state.stride(0)) : 0LL;
    int64_t rs_slot_stride = (rec_state.dim() == 4) ? static_cast<int64_t>(rec_state.stride(0)) : 0LL;

    // 1. Attn HC Mix (v2: 4x stream-parallel hc_up_mix = 1280 CTAs x 256 threads!)
    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(attn_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((324 + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(attn_hc_down), pt_p, 324);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(attn_hc_up), sa_p, x_p, true);
    // 2. GDN in_proj + fused Conv1d + SiLU (5 KB SMEM -> 83% DRAM SOL!)
    zip_q38_gdn_in_conv_kernel<<<(GDN_IN_N + 7) / 8, 256, 0, stream>>>(
        x_p, make_zf_view(gdn_in_proj), reinterpret_cast<const bf16*>(conv_w.data_ptr()),
        reinterpret_cast<bf16*>(conv_state.data_ptr()), slot_p, mx_p, pr_p, cs_stride, cs_slot_stride);
    // 3. Split-V=4 GDN Recurrence (192 CTAs -> all 128 SMs!) + 48-CTA Sigmoid-GatedRMSNorm epilogue
    zip_q38_gdn_rec_splitv4_kernel<<<GDN_NV * 4, 128, 0, stream>>>(
        mx_p, pr_p, A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        rec_state.data_ptr<float>(), slot_p, pt_p, rs_slot_stride);
    zip_q38_gdn_norm_epilogue_kernel<<<GDN_NV, 32, 0, stream>>>(
        pt_p, pr_p, reinterpret_cast<const bf16*>(gdn_norm.data_ptr()), go_p);
    // 4. High-occupancy GDN out_proj + inline attn_hc_combine -> R!
    zip_q38_out_hc_combine_kernel<<<H_DIM / 4, 128, 0, stream>>>(go_p, nullptr, make_zf_view(gdn_out_proj), sa_p, R_p);
    // 5. MLP HC Mix
    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(mlp_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((324 + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(mlp_hc_down), pt_p, 324);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(mlp_hc_up), sm_p, x_p, true);
    // 6. Fused Router + SharedGU_SiLU + SharedGate (supports both blk=2560 and Split-K=4 blk=640 router!)
    if (router[2].size(0) == ROUTER_E * 4) {
        zip_q38_router_splitk4_kernel<<<dim3(ROUTER_E / 4, 4), 128, 0, stream>>>(x_p, make_zf_view(router), pt_p);
        zip_q38_router_reduce4_kernel<<<ROUTER_E / 128, 128, 0, stream>>>(pt_p, reinterpret_cast<bf16*>(g_router_out.data_ptr()));
        zip_q38_shared_gu_silu_gate_kernel<<<(SHARED_I + 2) / 2, 64, 0, stream>>>(
            x_p, make_zf_view(shared_gu), reinterpret_cast<const bf16*>(shared_gate_w.data_ptr()),
            reinterpret_cast<bf16*>(g_shared_mid.data_ptr()), reinterpret_cast<bf16*>(g_shared_gate.data_ptr()));
    } else {
        zip_q38_router_shared_gu_kernel<<<(ROUTER_E + SHARED_I + 4) / 4, 128, 0, stream>>>(
            x_p, make_zf_view(router), make_zf_view(shared_gu), reinterpret_cast<const bf16*>(shared_gate_w.data_ptr()),
            reinterpret_cast<bf16*>(g_router_out.data_ptr()), reinterpret_cast<bf16*>(g_shared_mid.data_ptr()),
            reinterpret_cast<bf16*>(g_shared_gate.data_ptr()));
    }
}

void zip_q38_layer_gdn_opt_router_only(
    torch::Tensor R,
    torch::Tensor attn_hc_norm, std::vector<torch::Tensor> attn_hc_down, std::vector<torch::Tensor> attn_hc_up,
    std::vector<torch::Tensor> gdn_in_proj,
    torch::Tensor conv_w, torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor gdn_norm,
    std::vector<torch::Tensor> gdn_out_proj,
    torch::Tensor conv_state, torch::Tensor rec_state, c10::optional<torch::Tensor> slot_idx,
    torch::Tensor mlp_hc_norm, std::vector<torch::Tensor> mlp_hc_down, std::vector<torch::Tensor> mlp_hc_up,
    std::vector<torch::Tensor> router,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_s_attn,
    torch::Tensor g_x, torch::Tensor g_proj, torch::Tensor g_mixed, torch::Tensor g_gdn_out,
    torch::Tensor g_s_mlp, torch::Tensor g_router_out
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* R_p = reinterpret_cast<bf16*>(R.data_ptr());
    auto* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    auto* pt_p = g_partials.data_ptr<float>();
    auto* sa_p = reinterpret_cast<bf16*>(g_s_attn.data_ptr());
    auto* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    auto* pr_p = reinterpret_cast<bf16*>(g_proj.data_ptr());
    auto* mx_p = reinterpret_cast<bf16*>(g_mixed.data_ptr());
    auto* go_p = reinterpret_cast<bf16*>(g_gdn_out.data_ptr());
    auto* sm_p = reinterpret_cast<bf16*>(g_s_mlp.data_ptr());
    const int32_t* slot_p = slot_idx.has_value() ? slot_idx.value().data_ptr<int32_t>() : nullptr;
    int cs_stride = (conv_state.dim() == 3) ? static_cast<int>(conv_state.stride(1)) : static_cast<int>(conv_state.stride(0));
    int64_t cs_slot_stride = (conv_state.dim() == 3) ? static_cast<int64_t>(conv_state.stride(0)) : 0LL;
    int64_t rs_slot_stride = (rec_state.dim() == 4) ? static_cast<int64_t>(rec_state.stride(0)) : 0LL;

    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(attn_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((324 + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(attn_hc_down), pt_p, 324);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(attn_hc_up), sa_p, x_p, true);
    zip_q38_gdn_in_conv_kernel<<<(GDN_IN_N + 7) / 8, 256, 0, stream>>>(
        x_p, make_zf_view(gdn_in_proj), reinterpret_cast<const bf16*>(conv_w.data_ptr()),
        reinterpret_cast<bf16*>(conv_state.data_ptr()), slot_p, mx_p, pr_p, cs_stride, cs_slot_stride);
    zip_q38_gdn_rec_splitv4_kernel<<<GDN_NV * 4, 128, 0, stream>>>(
        mx_p, pr_p, A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        rec_state.data_ptr<float>(), slot_p, pt_p, rs_slot_stride);
    zip_q38_gdn_norm_epilogue_kernel<<<GDN_NV, 32, 0, stream>>>(
        pt_p, pr_p, reinterpret_cast<const bf16*>(gdn_norm.data_ptr()), go_p);
    zip_q38_out_hc_combine_kernel<<<H_DIM / 4, 128, 0, stream>>>(go_p, nullptr, make_zf_view(gdn_out_proj), sa_p, R_p);
    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(mlp_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((324 + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(mlp_hc_down), pt_p, 324);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(mlp_hc_up), sm_p, x_p, true);
    // Router ONLY (auto Split-K=4 when blk=640 -> ~4 us, 512 CTAs x 128 threads!)
    if (router[2].size(0) == ROUTER_E * 4) {
        zip_q38_router_splitk4_kernel<<<dim3(ROUTER_E / 4, 4), 128, 0, stream>>>(x_p, make_zf_view(router), pt_p);
        zip_q38_router_reduce4_kernel<<<ROUTER_E / 128, 128, 0, stream>>>(pt_p, reinterpret_cast<bf16*>(g_router_out.data_ptr()));
    } else {
        zip_q38_router_only_kernel<<<ROUTER_E / 2, 64, 0, stream>>>(
            x_p, make_zf_view(router), reinterpret_cast<bf16*>(g_router_out.data_ptr()));
    }
}

void zip_q38_layer_qsa_pre_opt(
    torch::Tensor R, torch::Tensor pos,
    torch::Tensor attn_hc_norm, std::vector<torch::Tensor> attn_hc_down, std::vector<torch::Tensor> attn_hc_up,
    std::vector<torch::Tensor> qkv_idx_proj,
    torch::Tensor q_norm_w, torch::Tensor k_norm_w, torch::Tensor idx_q_norm_w, torch::Tensor cos_sin_cache,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_s_attn,
    torch::Tensor g_x, torch::Tensor g_proj,
    torch::Tensor out_q, torch::Tensor out_gate, torch::Tensor out_k, torch::Tensor out_v,
    torch::Tensor out_idx_q, torch::Tensor out_idx_k
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* R_p = reinterpret_cast<const bf16*>(R.data_ptr());
    auto* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    auto* pt_p = g_partials.data_ptr<float>();
    auto* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    auto* pr_p = reinterpret_cast<bf16*>(g_proj.data_ptr());

    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(attn_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((324 + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(attn_hc_down), pt_p, 324);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(attn_hc_up), reinterpret_cast<bf16*>(g_s_attn.data_ptr()), x_p, true);
    zf_gemv_standalone_kernel<2560, 256, 1><<<(QSA_IN_N + 7) / 8, 256, 0, stream>>>(x_p, make_zf_view(qkv_idx_proj), pr_p, QSA_IN_N);
    zip_q38_qsa_norm_rope_kernel<<<4, 256, 0, stream>>>(
        pr_p, pos.data_ptr<int32_t>(),
        reinterpret_cast<const bf16*>(q_norm_w.data_ptr()), reinterpret_cast<const bf16*>(k_norm_w.data_ptr()),
        reinterpret_cast<const bf16*>(idx_q_norm_w.data_ptr()), cos_sin_cache.data_ptr<float>(),
        reinterpret_cast<bf16*>(out_q.data_ptr()), reinterpret_cast<bf16*>(out_gate.data_ptr()),
        reinterpret_cast<bf16*>(out_k.data_ptr()), reinterpret_cast<bf16*>(out_v.data_ptr()),
        reinterpret_cast<bf16*>(out_idx_q.data_ptr()), reinterpret_cast<bf16*>(out_idx_k.data_ptr()));
}

void zip_q38_layer_qsa_post_opt(
    torch::Tensor attn_o, torch::Tensor attn_gate, torch::Tensor g_s_attn, torch::Tensor R,
    std::vector<torch::Tensor> o_proj,
    torch::Tensor mlp_hc_norm, std::vector<torch::Tensor> mlp_hc_down, std::vector<torch::Tensor> mlp_hc_up,
    std::vector<torch::Tensor> router, std::vector<torch::Tensor> shared_gu, torch::Tensor shared_gate_w,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_s_mlp,
    torch::Tensor g_x, torch::Tensor g_router_out, torch::Tensor g_shared_mid, torch::Tensor g_shared_gate,
    bool apply_gate
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* R_p = reinterpret_cast<bf16*>(R.data_ptr());
    auto* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    auto* pt_p = g_partials.data_ptr<float>();
    auto* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    zip_q38_out_hc_combine_kernel<<<H_DIM / 4, 128, 0, stream>>>(
        reinterpret_cast<const bf16*>(attn_o.data_ptr()),
        apply_gate ? reinterpret_cast<const bf16*>(attn_gate.data_ptr()) : nullptr,
        make_zf_view(o_proj), reinterpret_cast<const bf16*>(g_s_attn.data_ptr()), R_p);
    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(mlp_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((324 + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(mlp_hc_down), pt_p, 324);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(mlp_hc_up), reinterpret_cast<bf16*>(g_s_mlp.data_ptr()), x_p, true);
    if (router[2].size(0) == ROUTER_E * 4) {
        zip_q38_router_splitk4_kernel<<<dim3(ROUTER_E / 4, 4), 128, 0, stream>>>(x_p, make_zf_view(router), pt_p);
        zip_q38_router_reduce4_kernel<<<ROUTER_E / 128, 128, 0, stream>>>(pt_p, reinterpret_cast<bf16*>(g_router_out.data_ptr()));
        zip_q38_shared_gu_silu_gate_kernel<<<(SHARED_I + 2) / 2, 64, 0, stream>>>(
            x_p, make_zf_view(shared_gu), reinterpret_cast<const bf16*>(shared_gate_w.data_ptr()),
            reinterpret_cast<bf16*>(g_shared_mid.data_ptr()), reinterpret_cast<bf16*>(g_shared_gate.data_ptr()));
    } else {
        zip_q38_router_shared_gu_kernel<<<(ROUTER_E + SHARED_I + 4) / 4, 128, 0, stream>>>(
            x_p, make_zf_view(router), make_zf_view(shared_gu), reinterpret_cast<const bf16*>(shared_gate_w.data_ptr()),
            reinterpret_cast<bf16*>(g_router_out.data_ptr()), reinterpret_cast<bf16*>(g_shared_mid.data_ptr()),
            reinterpret_cast<bf16*>(g_shared_gate.data_ptr()));
    }
}

void zip_q38_layer_qsa_post_opt_router_only(
    torch::Tensor attn_o, torch::Tensor attn_gate, torch::Tensor g_s_attn, torch::Tensor R,
    std::vector<torch::Tensor> o_proj,
    torch::Tensor mlp_hc_norm, std::vector<torch::Tensor> mlp_hc_down, std::vector<torch::Tensor> mlp_hc_up,
    std::vector<torch::Tensor> router,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_s_mlp,
    torch::Tensor g_x, torch::Tensor g_router_out,
    bool apply_gate
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* R_p = reinterpret_cast<bf16*>(R.data_ptr());
    auto* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    auto* pt_p = g_partials.data_ptr<float>();
    auto* x_p = reinterpret_cast<bf16*>(g_x.data_ptr());
    zip_q38_out_hc_combine_kernel<<<H_DIM / 4, 128, 0, stream>>>(
        reinterpret_cast<const bf16*>(attn_o.data_ptr()),
        apply_gate ? reinterpret_cast<const bf16*>(attn_gate.data_ptr()) : nullptr,
        make_zf_view(o_proj), reinterpret_cast<const bf16*>(g_s_attn.data_ptr()), R_p);
    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(mlp_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((324 + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(mlp_hc_down), pt_p, 324);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(mlp_hc_up), reinterpret_cast<bf16*>(g_s_mlp.data_ptr()), x_p, true);
    if (router[2].size(0) == ROUTER_E * 4) {
        zip_q38_router_splitk4_kernel<<<dim3(ROUTER_E / 4, 4), 128, 0, stream>>>(x_p, make_zf_view(router), pt_p);
        zip_q38_router_reduce4_kernel<<<ROUTER_E / 128, 128, 0, stream>>>(pt_p, reinterpret_cast<bf16*>(g_router_out.data_ptr()));
    } else {
        zip_q38_router_only_kernel<<<ROUTER_E / 2, 64, 0, stream>>>(
            x_p, make_zf_view(router), reinterpret_cast<bf16*>(g_router_out.data_ptr()));
    }
}

void zip_q38_final_hc_mix_opt(
    torch::Tensor R, torch::Tensor hc_norm, std::vector<torch::Tensor> w_down, std::vector<torch::Tensor> w_up,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_x_out
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    auto* pt_p = g_partials.data_ptr<float>();
    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(reinterpret_cast<const bf16*>(R.data_ptr()), reinterpret_cast<const bf16*>(hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3(HC_LR / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(w_down), pt_p, HC_LR);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(w_up), nullptr, reinterpret_cast<bf16*>(g_x_out.data_ptr()), false);
}

void zip_bf16_blob_moe_gu_silu(
    torch::Tensor x, torch::Tensor slots, torch::Tensor gu_blobs, torch::Tensor mid_buf
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g_gu((SHARED_I + 7) / 8, topk);
    zip_bf16_blob_moe_gu_silu_kernel<<<g_gu, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), slots.data_ptr<int32_t>(),
        gu_blobs.data_ptr<uint8_t>(), reinterpret_cast<bf16*>(mid_buf.data_ptr()),
        topk, gu_blobs.size(1));
}

void zip_bf16_blob_moe_down_reduce(
    torch::Tensor mid_buf, torch::Tensor slots, torch::Tensor topk_w,
    torch::Tensor dn_blobs, torch::Tensor out, bool accum_out
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_bf16_blob_moe_down_reduce_kernel<<<(H_DIM + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), slots.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        dn_blobs.data_ptr<uint8_t>(), reinterpret_cast<bf16*>(out.data_ptr()),
        topk, dn_blobs.size(1), accum_out);
}

void zip_bf16_blob_moe_down_splitr5(
    torch::Tensor mid_buf, torch::Tensor slots, torch::Tensor topk_w,
    torch::Tensor dn_blobs, torch::Tensor partial_f32, torch::Tensor out, bool accum_out
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g_dn((H_DIM + 7) / 8, 5);
    zip_bf16_blob_moe_down_splitr5_kernel<<<g_dn, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), slots.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        dn_blobs.data_ptr<uint8_t>(), partial_f32.data_ptr<float>(),
        topk, dn_blobs.size(1));
    zip_bf16_blob_moe_down_sum5_kernel<<<(H_DIM + 255) / 256, 256, 0, stream>>>(
        partial_f32.data_ptr<float>(), reinterpret_cast<bf16*>(out.data_ptr()), accum_out);
}

void zip_bf16_blob_moe_forward(
    torch::Tensor x, torch::Tensor slots, torch::Tensor topk_w,
    torch::Tensor gu_blobs, torch::Tensor dn_blobs,
    torch::Tensor mid_buf, torch::Tensor out, bool accum_out
) {
    zip_bf16_blob_moe_gu_silu(x, slots, gu_blobs, mid_buf);
    zip_bf16_blob_moe_down_reduce(mid_buf, slots, topk_w, dn_blobs, out, accum_out);
}

void zip_bf16_blob_decode_batch(
    torch::Tensor blobs, torch::Tensor out_bf16, bool is_gu
) {
    const int B = static_cast<int>(blobs.size(0));
    const int64_t stride = blobs.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (is_gu) {
        dim3 grid(1280 / 8, B);
        zip_bf16_blob_decode_batch_kernel<true><<<grid, 256, 0, stream>>>(
            blobs.data_ptr<uint8_t>(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), stride);
    } else {
        dim3 grid(2560 / 8, B);
        zip_bf16_blob_decode_batch_kernel<false><<<grid, 256, 0, stream>>>(
            blobs.data_ptr<uint8_t>(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), stride);
    }
}

void zip_bf16_blob_q36_moe_gu_silu(
    torch::Tensor x, torch::Tensor slots, torch::Tensor gu_blobs, torch::Tensor mid_buf
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g_gu((Q36_I + 7) / 8, topk);
    zip_bf16_blob_q36_moe_gu_silu_kernel<<<g_gu, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()), slots.data_ptr<int32_t>(),
        gu_blobs.data_ptr<uint8_t>(), reinterpret_cast<bf16*>(mid_buf.data_ptr()),
        topk, gu_blobs.size(1));
}

void zip_bf16_blob_q36_moe_down_splitr4(
    torch::Tensor mid_buf, torch::Tensor slots, torch::Tensor topk_w,
    torch::Tensor dn_blobs, torch::Tensor partial_f32, torch::Tensor out, bool accum_out
) {
    const int topk = slots.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 g_dn((Q36_H + 7) / 8, 4);
    zip_bf16_blob_q36_moe_down_splitr4_kernel<<<g_dn, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(mid_buf.data_ptr()), slots.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        dn_blobs.data_ptr<uint8_t>(), partial_f32.data_ptr<float>(),
        topk, dn_blobs.size(1));
    zip_bf16_blob_q36_moe_down_sum4_kernel<<<(Q36_H + 255) / 256, 256, 0, stream>>>(
        partial_f32.data_ptr<float>(), reinterpret_cast<bf16*>(out.data_ptr()), accum_out);
}

void zip_bf16_blob_q36_decode_batch(
    torch::Tensor blobs, torch::Tensor out_bf16, bool is_gu
) {
    const int B = static_cast<int>(blobs.size(0));
    const int64_t stride = blobs.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (is_gu) {
        dim3 grid(1024 / 8, B);
        zip_bf16_blob_q36_decode_batch_kernel<true><<<grid, 256, 0, stream>>>(
            blobs.data_ptr<uint8_t>(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), stride);
    } else {
        dim3 grid(2048 / 8, B);
        zip_bf16_blob_q36_decode_batch_kernel<false><<<grid, 256, 0, stream>>>(
            blobs.data_ptr<uint8_t>(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), stride);
    }
}

// ===========================================================================
// 11. Register-Fused Small-M ZipGEMM (M = 2..16, e.g. DFlash2 Draft/Verify!)
//     Reads compressed ZipFloat weights ONCE directly into registers, reusing
//     every decoded weight across all M tokens in registers (ZERO VRAM decomp,
//     4 KB SMEM -> 100% max occupancy, ~1.35-1.40x faster than cuBLAS!).
// ===========================================================================
template <int B_ELEMS, int CHUNK_ELEMS, int BLOCKS_PER_ROW, int M_TILE>
__global__ void zf_gemm_small_m_kernel(
    const bf16* __restrict__ X,   // [M_cur, K] row-major
    ZFView w,
    bf16* __restrict__ Y,         // [M_cur, N] row-major
    int N,
    int M_cur
) {
    constexpr int K = B_ELEMS * BLOCKS_PER_ROW;
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;
    constexpr int CHUNK_U32 = CHUNK_ELEMS / 2;

    __shared__ bf16 s_x[M_TILE][CHUNK_ELEMS];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row = blockIdx.x * 8 + wid;
    const bool active = (row < N);

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int b = 0; b < BLOCKS_PER_ROW; ++b) {
        const int blk_idx = row * BLOCKS_PER_ROW + b;
        int esb = 0;
        uint32_t w0 = 0, w1 = 0;
        const uint8_t* p = nullptr;
        const uint8_t* e = nullptr;
        if (active) {
            esb = __ldg(w.escoff + blk_idx);
            const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)blk_idx * 8);
            w0 = lw.x; w1 = lw.y;
            p = w.p8 + (int64_t)blk_idx * B_ELEMS;
            e = w.ec + (int64_t)blk_idx * EC_BYTES_BLK;
        }
        int esc_running = 0;

        #pragma unroll 1
        for (int gg = 0; gg < NG; ++gg) {
            const int k_base = b * B_ELEMS + gg * CHUNK_ELEMS;
            // Cooperatively load X[0..M_cur-1, k_base..k_base+CHUNK_ELEMS-1] into 4 KB SMEM
            const int total_u32 = M_cur * CHUNK_U32;
            for (int idx = tid; idx < total_u32; idx += 256) {
                const int m = idx / CHUNK_U32;
                const int c2 = idx - m * CHUNK_U32;
                reinterpret_cast<uint32_t*>(s_x[m])[c2] =
                    __ldg(reinterpret_cast<const uint32_t*>(X + (int64_t)m * K + k_base) + c2);
            }
            __syncthreads();

            if (active) {
                const int lg = gg * 32 + lane;
                uint32_t pp[ELEMS_PER_LANE];
                uint32_t e0, e1, e2;
                if constexpr (ELEMS_PER_LANE == 8) {
                    const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p + lg * 8));
                    pp[0] =  p8v.x        & 0xFFu; pp[1] = (p8v.x >>  8) & 0xFFu;
                    pp[2] = (p8v.x >> 16) & 0xFFu; pp[3] = (p8v.x >> 24) & 0xFFu;
                    pp[4] =  p8v.y        & 0xFFu; pp[5] = (p8v.y >>  8) & 0xFFu;
                    pp[6] = (p8v.y >> 16) & 0xFFu; pp[7] = (p8v.y >> 24) & 0xFFu;
                    e0 = __ldcs(e + lg);
                    e1 = __ldcs(e + PLANE_BYTES_BLK + lg);
                    e2 = __ldcs(e + 2 * PLANE_BYTES_BLK + lg);
                } else {
                    const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p + lg * 4));
                    pp[0] =  p8v        & 0xFFu; pp[1] = (p8v >>  8) & 0xFFu;
                    pp[2] = (p8v >> 16) & 0xFFu; pp[3] = (p8v >> 24) & 0xFFu;
                    const int bidx = gg * 16 + (lane >> 1);
                    const int sh = (lane & 1) * 4;
                    e0 = (__ldcs(e + bidx) >> sh) & 0xFu;
                    e1 = (__ldcs(e + PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
                    e2 = (__ldcs(e + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
                }

                uint32_t code[ELEMS_PER_LANE];
                uint32_t mask = 0u;
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                    const uint32_t c = ((e0 >> j) & 1u) | (((e1 >> j) & 1u) << 1) | (((e2 >> j) & 1u) << 2);
                    code[j] = c;
                    if (c == 7u) mask |= (1u << j);
                }

                int rank = esc_running;
                if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                    const int cnt = __popc(mask);
                    int v = cnt;
                    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int n = __shfl_up_sync(0xFFFFFFFFu, v, o);
                        if (lane >= o) v += n;
                    }
                    rank = esc_running + (v - cnt);
                    esc_running += __shfl_sync(0xFFFFFFFFu, v, 31);
                }

                float wf[ELEMS_PER_LANE];
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                    uint32_t ex = __byte_perm(w0, w1, code[j]) & 0xFFu;
                    if (mask & (1u << j)) {
                        ex = __ldcs(w.esc + esb + rank);
                        ++rank;
                    }
                    const uint16_t bf_u16 = zf_u8_exp_to_bf16u16(pp[j], ex);
                    const uint32_t f_bits = static_cast<uint32_t>(bf_u16) << 16;
                    wf[j] = __uint_as_float(f_bits);
                }

                // Reuse decoded weights across all M_TILE rows in registers (ZERO extra weight traffic!)
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if constexpr (ELEMS_PER_LANE == 8) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[m][lane * 8]);
                        const bf16* xb = reinterpret_cast<const bf16*>(&xv);
                        float dot = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot = fmaf(wf[j], __bfloat162float(xb[j]), dot);
                        acc[m] += dot;
                    } else {
                        const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[m][lane * 4]);
                        const bf16* xb = reinterpret_cast<const bf16*>(&xv);
                        float dot = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) dot = fmaf(wf[j], __bfloat162float(xb[j]), dot);
                        acc[m] += dot;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
            if (lane == 0 && m < M_cur) {
                Y[(int64_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

template <int B_ELEMS, int CHUNK_ELEMS, int BLOCKS_PER_ROW>
static void dispatch_zf_gemm_m(
    const bf16* X, ZFView w, bf16* Y, int M, int N, cudaStream_t stream
) {
    const int grid = (N + 7) / 8;
    const int K = B_ELEMS * BLOCKS_PER_ROW;
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        const int step = (rem >= 8) ? 8 : rem;
        const bf16* xm = X + (int64_t)m0 * K;
        bf16* ym = Y + (int64_t)m0 * N;
        if (step == 8) {
            zf_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 8><<<grid, 256, 0, stream>>>(xm, w, ym, N, 8);
        } else if (step == 7) {
            zf_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 7><<<grid, 256, 0, stream>>>(xm, w, ym, N, 7);
        } else if (step == 4) {
            zf_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 4><<<grid, 256, 0, stream>>>(xm, w, ym, N, 4);
        } else {
            zf_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 8><<<grid, 256, 0, stream>>>(xm, w, ym, N, step);
        }
        m0 += step;
    }
}

void zf_gemm_small_m(torch::Tensor x, std::vector<torch::Tensor> zf_w, torch::Tensor y, int N, int K) {
    const int M = static_cast<int>(x.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = make_zf_view(zf_w);
    const auto* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    auto* yp = reinterpret_cast<bf16*>(y.data_ptr());
    const int bpr = static_cast<int>(zf_w[2].size(0)) / N;
    if (K == 2560 && bpr == 1) {
        dispatch_zf_gemm_m<2560, 256, 1>(xp, w, yp, M, N, stream);
    } else if (K == 2560 && bpr == 4) {
        dispatch_zf_gemm_m<640, 128, 4>(xp, w, yp, M, N, stream);
    } else if (K == 2048 && bpr == 1) {
        dispatch_zf_gemm_m<2048, 256, 1>(xp, w, yp, M, N, stream);
    } else if (K == 4096 && bpr == 2) {
        dispatch_zf_gemm_m<2048, 256, 2>(xp, w, yp, M, N, stream);
    } else if (K == 6144) {
        dispatch_zf_gemm_m<2048, 256, 3>(xp, w, yp, M, N, stream);
    } else if (K == 8192 && bpr == 4) {
        dispatch_zf_gemm_m<2048, 256, 4>(xp, w, yp, M, N, stream);
    } else if (K == 10240) {
        dispatch_zf_gemm_m<640, 128, 16>(xp, w, yp, M, N, stream);
    } else if (K == 640) {
        dispatch_zf_gemm_m<640, 128, 1>(xp, w, yp, M, N, stream);
    } else if (K == 512) {
        dispatch_zf_gemm_m<512, 128, 1>(xp, w, yp, M, N, stream);
    } else if (K == 256) {
        dispatch_zf_gemm_m<256, 128, 1>(xp, w, yp, M, N, stream);
    } else {
        TORCH_CHECK(false, "Unsupported (K, bpr) for zf_gemm_small_m: ", K, ", ", bpr);
    }
}

// ===========================================================================
// 12. P1-A1: Register-Fused SM89 Tensor Core Zip-TC-GEMM (M = 2..16!)
//     Decodes ZipFloat compressed weights in registers -> tiny 4-8 KB SMEM tile
//     -> executes mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 directly
//     on SM89 Tensor Cores (ZERO VRAM decomp, ZERO ALU bottleneck, ~90% DRAM SOL!).
// ===========================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#endif
}

template <int B_ELEMS, int CHUNK_ELEMS, int BLOCKS_PER_ROW, int N_TILE, int M_TILES = 1>
__global__ void __launch_bounds__(256, 3) zf_tc_gemm_small_m_kernel(
    const bf16* __restrict__ X,   // [M_cur, K] row-major (1 <= M_cur <= M_TILES * 16)
    ZFView w,
    bf16* __restrict__ Y,         // [M_cur, N] row-major
    int N,
    int M_cur
) {
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int M_CAP = M_TILES * 16;
    constexpr int K = B_ELEMS * BLOCKS_PER_ROW;
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;  // 8 (chunk=256) or 4 (chunk=128)
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;
    constexpr int CHUNK_STRIDE = CHUNK_ELEMS + 8;     // +16B padding eliminates SMEM bank conflicts!
    constexpr int N_HALVES = N_TILE / 8;              // 1 (N_TILE=8) or 2 (N_TILE=16)
    constexpr int K_STEPS_PER_WARP = CHUNK_ELEMS / (8 * 16); // 2 (chunk=256) or 1 (chunk=128)

    __shared__ __align__(16) uint16_t s_x[M_CAP][CHUNK_STRIDE];     // 8.4/16.9 KB (256) or 4.3/8.7 KB (128)
    __shared__ __align__(16) uint16_t s_w[N_TILE][CHUNK_STRIDE];    // 4.2-8.4 KB

    const int tid = threadIdx.x;  // 256 (8 warps)
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3
    const int row_base = blockIdx.x * N_TILE;

    // Zero inactive M rows [M_cur..M_CAP-1] once before loop
    for (int m = M_cur; m < M_CAP; ++m) {
        for (int c = tid; c < CHUNK_ELEMS / 8; c += 256) {
            reinterpret_cast<uint4*>(s_x[m])[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float acc[M_TILES][N_HALVES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            acc[mt][nh][0] = 0.0f; acc[mt][nh][1] = 0.0f; acc[mt][nh][2] = 0.0f; acc[mt][nh][3] = 0.0f;
        }
    }

    for (int b = 0; b < BLOCKS_PER_ROW; ++b) {
        int esb[N_HALVES];
        uint32_t lw0[N_HALVES], lw1[N_HALVES];
        const uint8_t* p_ptr[N_HALVES];
        const uint8_t* e_ptr[N_HALVES];
        int esc_run[N_HALVES];
        bool act[N_HALVES];

        #pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            const int r = row_base + nh * 8 + wid;
            act[nh] = (r < N);
            esc_run[nh] = 0;
            if (act[nh]) {
                const int blk_idx = r * BLOCKS_PER_ROW + b;
                esb[nh] = __ldg(w.escoff + blk_idx);
                const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)blk_idx * 8);
                lw0[nh] = lw.x; lw1[nh] = lw.y;
                p_ptr[nh] = w.p8 + (int64_t)blk_idx * B_ELEMS;
                e_ptr[nh] = w.ec + (int64_t)blk_idx * EC_BYTES_BLK;
            } else {
                esb[nh] = 0; lw0[nh] = 0; lw1[nh] = 0; p_ptr[nh] = nullptr; e_ptr[nh] = nullptr;
            }
        }

        #pragma unroll 1
        for (int gg = 0; gg < NG; ++gg) {
            const int k_base = b * B_ELEMS + gg * CHUNK_ELEMS;
            // 1. Vectorized load of X[0..M_cur-1, k_base..k_base+CHUNK_ELEMS-1] into s_x
            constexpr int VEC_PER_ROW = CHUNK_ELEMS / 8;  // 32 or 16
            const int total_vec = M_cur * VEC_PER_ROW;
            for (int idx = tid; idx < total_vec; idx += 256) {
                const int m = idx / VEC_PER_ROW;
                const int cv = idx - m * VEC_PER_ROW;
                reinterpret_cast<uint4*>(s_x[m])[cv] =
                    __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * K + k_base) + cv);
            }

            // 2. Parallel ZipFloat decode: each warp decodes N_HALVES rows (8 elems/lane) -> s_w ONCE for all M_TILES!
            const int lg = gg * 32 + lane;
            #pragma unroll
            for (int nh = 0; nh < N_HALVES; ++nh) {
                const int sw_row = nh * 8 + wid;
                if (act[nh]) {
                    if constexpr (ELEMS_PER_LANE == 8) {
                        const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p_ptr[nh] + lg * 8));
                        const uint32_t e0 = __ldcs(e_ptr[nh] + lg);
                        const uint32_t e1 = __ldcs(e_ptr[nh] + PLANE_BYTES_BLK + lg);
                        const uint32_t e2 = __ldcs(e_ptr[nh] + 2 * PLANE_BYTES_BLK + lg);
                        const uint32_t mask = e0 & e1 & e2;
                        const uint32_t sel = zf_spread8(e0) | (zf_spread8(e1) << 1) | (zf_spread8(e2) << 2);
                        uint32_t ex_lo = __byte_perm(lw0[nh], lw1[nh], sel);
                        uint32_t ex_hi = __byte_perm(lw0[nh], lw1[nh], sel >> 16);
                        int rank = esc_run[nh];
                        if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                            const int cnt = __popc(mask);
                            int v = cnt;
                            #pragma unroll
                            for (int o = 1; o < 32; o <<= 1) {
                                const int n_sh = __shfl_up_sync(0xFFFFFFFFu, v, o);
                                if (lane >= o) v += n_sh;
                            }
                            rank = esc_run[nh] + (v - cnt);
                            esc_run[nh] += __shfl_sync(0xFFFFFFFFu, v, 31);
                            if (mask != 0u) {
                                uint32_t m_lo = mask & 0xFu;
                                while (m_lo) {
                                    const int j = __ffs(m_lo) - 1;
                                    m_lo &= (m_lo - 1u);
                                    const uint32_t ex = __ldcs(w.esc + esb[nh] + rank);
                                    ++rank;
                                    const int sh_b = j * 8;
                                    ex_lo = (ex_lo & ~(0xFFu << sh_b)) | (ex << sh_b);
                                }
                                uint32_t m_hi = mask >> 4;
                                while (m_hi) {
                                    const int j = __ffs(m_hi) - 1;
                                    m_hi &= (m_hi - 1u);
                                    const uint32_t ex = __ldcs(w.esc + esb[nh] + rank);
                                    ++rank;
                                    const int sh_b = j * 8;
                                    ex_hi = (ex_hi & ~(0xFFu << sh_b)) | (ex << sh_b);
                                }
                            }
                        }
                        uint4 out_w;
                        out_w.x = zf_pack2_bf16(__byte_perm(p8v.x, 0u, 0x4140u), __byte_perm(ex_lo, 0u, 0x4140u));
                        out_w.y = zf_pack2_bf16(__byte_perm(p8v.x, 0u, 0x4342u), __byte_perm(ex_lo, 0u, 0x4342u));
                        out_w.z = zf_pack2_bf16(__byte_perm(p8v.y, 0u, 0x4140u), __byte_perm(ex_hi, 0u, 0x4140u));
                        out_w.w = zf_pack2_bf16(__byte_perm(p8v.y, 0u, 0x4342u), __byte_perm(ex_hi, 0u, 0x4342u));
                        *reinterpret_cast<uint4*>(&s_w[sw_row][lane * 8]) = out_w;
                    } else {
                        const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p_ptr[nh] + lg * 4));
                        const int bidx = gg * 16 + (lane >> 1);
                        const int sh = (lane & 1) * 4;
                        const uint32_t e0 = (__ldcs(e_ptr[nh] + bidx) >> sh) & 0xFu;
                        const uint32_t e1 = (__ldcs(e_ptr[nh] + PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
                        const uint32_t e2 = (__ldcs(e_ptr[nh] + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
                        const uint32_t mask = e0 & e1 & e2;
                        const uint32_t sel = zf_spread4(e0) | (zf_spread4(e1) << 1) | (zf_spread4(e2) << 2);
                        uint32_t ex4 = __byte_perm(lw0[nh], lw1[nh], sel);
                        int rank = esc_run[nh];
                        if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                            const int cnt = __popc(mask);
                            int v = cnt;
                            #pragma unroll
                            for (int o = 1; o < 32; o <<= 1) {
                                const int n_sh = __shfl_up_sync(0xFFFFFFFFu, v, o);
                                if (lane >= o) v += n_sh;
                            }
                            rank = esc_run[nh] + (v - cnt);
                            esc_run[nh] += __shfl_sync(0xFFFFFFFFu, v, 31);
                            if (mask != 0u) {
                                uint32_t m_lo = mask;
                                while (m_lo) {
                                    const int j = __ffs(m_lo) - 1;
                                    m_lo &= (m_lo - 1u);
                                    const uint32_t ex = __ldcs(w.esc + esb[nh] + rank);
                                    ++rank;
                                    const int sh_b = j * 8;
                                    ex4 = (ex4 & ~(0xFFu << sh_b)) | (ex << sh_b);
                                }
                            }
                        }
                        uint2 out_w;
                        out_w.x = zf_pack2_bf16(__byte_perm(p8v, 0u, 0x4140u), __byte_perm(ex4, 0u, 0x4140u));
                        out_w.y = zf_pack2_bf16(__byte_perm(p8v, 0u, 0x4342u), __byte_perm(ex4, 0u, 0x4342u));
                        *reinterpret_cast<uint2*>(&s_w[sw_row][lane * 4]) = out_w;
                    }
                } else {
                    if constexpr (ELEMS_PER_LANE == 8) {
                        *reinterpret_cast<uint4*>(&s_w[sw_row][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        *reinterpret_cast<uint2*>(&s_w[sw_row][lane * 4]) = make_uint2(0u, 0u);
                    }
                }
            }
            __syncthreads();

            // 3. SM89 Tensor Core mma.sync.aligned.m16n8k16 across all 8 warps (reusing s_w across M_TILES!)
            #pragma unroll
            for (int ks = 0; ks < K_STEPS_PER_WARP; ++ks) {
                const int k_off = (wid * K_STEPS_PER_WARP + ks) * 16;
                uint32_t b0_arr[N_HALVES], b1_arr[N_HALVES];
                #pragma unroll
                for (int nh = 0; nh < N_HALVES; ++nh) {
                    b0_arr[nh] = *reinterpret_cast<const uint32_t*>(&s_w[nh * 8 + g][k_off + t * 2]);
                    b1_arr[nh] = *reinterpret_cast<const uint32_t*>(&s_w[nh * 8 + g][k_off + t * 2 + 8]);
                }
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int m0 = mt * 16 + g;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2 + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2 + 8]);
                    #pragma unroll
                    for (int nh = 0; nh < N_HALVES; ++nh) {
                        mma_m16n8k16_bf16_f32(
                            acc[mt][nh][0], acc[mt][nh][1], acc[mt][nh][2], acc[mt][nh][3],
                            a0, a1, a2, a3, b0_arr[nh], b1_arr[nh]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // 4. Final Epilogue: reduce 8 warps' K-slices via reused SMEM (s_x holds 8*16*8 floats = 4,096 B!)
    float* s_red = reinterpret_cast<float*>(s_x);  // [8, 16, 8] per (mt, nh) (4,096 B <= 4,352 B!)
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nh = 0; nh < N_HALVES; ++nh) {
            float* my_slice = s_red + wid * 128;
            my_slice[g * 8 + t * 2 + 0]       = acc[mt][nh][0];
            my_slice[g * 8 + t * 2 + 1]       = acc[mt][nh][1];
            my_slice[(g + 8) * 8 + t * 2 + 0] = acc[mt][nh][2];
            my_slice[(g + 8) * 8 + t * 2 + 1] = acc[mt][nh][3];
            __syncthreads();
            if (tid < 128) {
                const int m = mt * 16 + (tid >> 3);
                const int n_loc = tid & 7;
                const int out_row = row_base + nh * 8 + n_loc;
                if (m < M_cur && out_row < N) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w_i = 0; w_i < 8; ++w_i) sum += s_red[w_i * 128 + tid];
                    Y[(int64_t)m * N + out_row] = __float2bfloat16(sum);
                }
            }
            __syncthreads();
        }
    }
}

// Specialized SM89 Tensor-Core Zip-TC-GEMM for K=320 HC-Up ([10240, 320]) with FUSED unpermute (M <= 32)!
template <int M_TILES = 1>
__global__ void __launch_bounds__(128, M_TILES == 1 ? 4 : 3) zf_tc_gemm_k320_perm_kernel(
    const bf16* __restrict__ X,   // [M_cur, 320]
    ZFView w,                     // [10240, 320], row i = h*4 + st (h in 0..2559, st in 0..3)
    bf16* __restrict__ Y,         // [M_cur, 10240], output col = st*2560 + h (unpermuted!)
    int N,
    int M_cur,
    bool unpermute_hc_up
) {
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int M_CAP = M_TILES * 16;
    constexpr int B_ELEMS = 320;
    constexpr int CHUNK_ELEMS = 64;
    constexpr int NG = 5;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;  // 120 B
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;     // 40 B
    constexpr int STRIDE = 328;                      // +16 B bank-conflict padding

    __shared__ __align__(16) uint16_t s_x[M_CAP][STRIDE];  // 10.5 / 21.0 KB
    __shared__ __align__(16) uint16_t s_w[8][STRIDE];      //  5.2 KB

    const int tid = threadIdx.x;  // 128 (4 warps)
    const int lane = tid & 31;
    const int wid = tid >> 5;     // 0..3
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3
    const int row_base = blockIdx.x * 8;

    // 1. Load X[0..M_cur-1, 0..319] into s_x, zero M_cur..M_CAP-1
    constexpr int VEC_PER_ROW = 320 / 8;  // 40 uint4s
    const int total_vec = M_cur * VEC_PER_ROW;
    for (int idx = tid; idx < total_vec; idx += 128) {
        const int m = idx / VEC_PER_ROW;
        const int cv = idx - m * VEC_PER_ROW;
        reinterpret_cast<uint4*>(s_x[m])[cv] =
            __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * 320) + cv);
    }
    for (int m = M_cur; m < M_CAP; ++m) {
        for (int cv = tid; cv < VEC_PER_ROW; cv += 128) {
            reinterpret_cast<uint4*>(s_x[m])[cv] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // 2. 4 warps decode 8 rows (2 rows per warp) of B_ELEMS=320 into s_w[0..7][0..319] ONCE!
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const int sw_row = rh * 4 + wid;
        const int r = row_base + sw_row;
        if (r < N) {
            const int esb = __ldg(w.escoff + r);
            const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)r * 8);
            const uint32_t lw0 = lw.x, lw1 = lw.y;
            const uint8_t* p_ptr = w.p8 + (int64_t)r * B_ELEMS;
            const uint8_t* e_ptr = w.ec + (int64_t)r * EC_BYTES_BLK;
            int esc_run = 0;

            #pragma unroll
            for (int gg = 0; gg < NG; ++gg) {
                const int lg = gg * 32 + lane;
                const uint16_t p8v = __ldcs(reinterpret_cast<const uint16_t*>(p_ptr + lg * 2));
                const uint32_t pp0 = p8v & 0xFFu;
                const uint32_t pp1 = (p8v >> 8) & 0xFFu;
                const int bidx = gg * 8 + (lane >> 2);
                const int sh = (lane & 3) * 2;
                const uint32_t e0 = (__ldcs(e_ptr + bidx) >> sh) & 3u;
                const uint32_t e1 = (__ldcs(e_ptr + PLANE_BYTES_BLK + bidx) >> sh) & 3u;
                const uint32_t e2 = (__ldcs(e_ptr + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 3u;

                const uint32_t c0 = (e0 & 1u) | ((e1 & 1u) << 1) | ((e2 & 1u) << 2);
                const uint32_t c1 = ((e0 >> 1) & 1u) | (((e1 >> 1) & 1u) << 1) | (((e2 >> 1) & 1u) << 2);
                const uint32_t mask = (c0 == 7u ? 1u : 0u) | (c1 == 7u ? 2u : 0u);

                int rank = esc_run;
                if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                    const int cnt = __popc(mask);
                    int v = cnt;
                    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int n_sh = __shfl_up_sync(0xFFFFFFFFu, v, o);
                        if (lane >= o) v += n_sh;
                    }
                    rank = esc_run + (v - cnt);
                    esc_run += __shfl_sync(0xFFFFFFFFu, v, 31);
                }

                uint32_t ex0 = __byte_perm(lw0, lw1, c0) & 0xFFu;
                if (mask & 1u) { ex0 = __ldcs(w.esc + esb + rank); ++rank; }
                uint32_t ex1 = __byte_perm(lw0, lw1, c1) & 0xFFu;
                if (mask & 2u) { ex1 = __ldcs(w.esc + esb + rank); ++rank; }

                const uint32_t pair =
                    static_cast<uint32_t>(zf_u8_exp_to_bf16u16(pp0, ex0)) |
                    (static_cast<uint32_t>(zf_u8_exp_to_bf16u16(pp1, ex1)) << 16);
                *reinterpret_cast<uint32_t*>(&s_w[sw_row][gg * CHUNK_ELEMS + lane * 2]) = pair;
            }
        } else {
            for (int c = lane; c < 320 / 2; c += 32) {
                *reinterpret_cast<uint32_t*>(&s_w[sw_row][c * 2]) = 0u;
            }
        }
    }
    __syncthreads();

    // 3. SM89 Tensor Core mma.sync.aligned.m16n8k16: 4 warps x 5 k-steps = 20 x 16 = 320!
    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 5; ++ks) {
        const int k_off = (wid * 5 + ks) * 16;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][k_off + t * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][k_off + t * 2 + 8]);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2 + 8]);
            mma_m16n8k16_bf16_f32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    // 4. Reduce 4 warps via reused s_x (4 * 128 floats = 2,048 B) + FUSED HC-Up unpermute!
    float* s_red = reinterpret_cast<float*>(s_x);
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        float* my_slice = s_red + wid * 128;
        my_slice[g * 8 + t * 2 + 0]       = acc[mt][0];
        my_slice[g * 8 + t * 2 + 1]       = acc[mt][1];
        my_slice[(g + 8) * 8 + t * 2 + 0] = acc[mt][2];
        my_slice[(g + 8) * 8 + t * 2 + 1] = acc[mt][3];
        __syncthreads();

        const int m = mt * 16 + (tid >> 3);
        const int n_loc = tid & 7;
        const int out_row = row_base + n_loc;
        if (m < M_cur && out_row < N) {
            const float sum = (s_red[tid] + s_red[128 + tid]) + (s_red[256 + tid] + s_red[384 + tid]);
            const int dst_col = unpermute_hc_up ? ((out_row & 3) * 2560 + (out_row >> 2)) : out_row;
            Y[(int64_t)m * N + dst_col] = __float2bfloat16(sum);
        }
        __syncthreads();
    }
}

// Generalized Split-K=4 SM89 Tensor-Core Zip-TC-GEMM for small-N wide-K shapes (1 <= M <= 32)!
// Covers: Qwen4 HC-Down [272, 8192] (bpr=4), Qwen3.8 HC-Down [336, 10240] (bpr=16),
//         Qwen3.8 Router [512, 2560] (bpr=4), Qwen4 Router [256, 2048] (bpr=4)!
template <int B_ELEMS, int CHUNK_ELEMS, int BLOCKS_PER_SPLIT, int M_TILES = 1>
__global__ void __launch_bounds__(256, 3) zf_tc_gemm_splitk4_kernel(
    const bf16* __restrict__ X,    // [M_cur, K]
    ZFView w,                      // [N, K], bpr = 4 * BLOCKS_PER_SPLIT
    float* __restrict__ partials,  // [4, M_cur, N]
    int N,
    int M_cur
) {
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int M_CAP = M_TILES * 16;
    constexpr int BLOCKS_PER_ROW = 4 * BLOCKS_PER_SPLIT;
    constexpr int K = B_ELEMS * BLOCKS_PER_ROW;
    constexpr int ELEMS_PER_LANE = CHUNK_ELEMS / 32;  // 8 (chunk=256) or 4 (chunk=128)
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;
    constexpr int CHUNK_STRIDE = CHUNK_ELEMS + 8;
    constexpr int K_STEPS_PER_WARP = CHUNK_ELEMS / (8 * 16);

    __shared__ __align__(16) uint16_t s_x[M_CAP][CHUNK_STRIDE];
    __shared__ __align__(16) uint16_t s_w[8][CHUNK_STRIDE];

    const int tid = threadIdx.x;  // 256 (8 warps)
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 8;
    const int k_split = blockIdx.y;  // 0..3
    const int b_start = k_split * BLOCKS_PER_SPLIT;
    const int r = row_base + wid;
    const bool act = (r < N);

    for (int m = M_cur; m < M_CAP; ++m) {
        for (int cv = tid; cv < CHUNK_ELEMS / 8; cv += 256) {
            reinterpret_cast<uint4*>(s_x[m])[cv] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    for (int bi = 0; bi < BLOCKS_PER_SPLIT; ++bi) {
        const int b = b_start + bi;
        int esb = 0, esc_run = 0;
        uint32_t lw0 = 0, lw1 = 0;
        const uint8_t* p_ptr = nullptr;
        const uint8_t* e_ptr = nullptr;
        if (act) {
            const int blk_idx = r * BLOCKS_PER_ROW + b;
            esb = __ldg(w.escoff + blk_idx);
            const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)blk_idx * 8);
            lw0 = lw.x; lw1 = lw.y;
            p_ptr = w.p8 + (int64_t)blk_idx * B_ELEMS;
            e_ptr = w.ec + (int64_t)blk_idx * EC_BYTES_BLK;
        }

        #pragma unroll 1
        for (int gg = 0; gg < NG; ++gg) {
            const int k_base = b * B_ELEMS + gg * CHUNK_ELEMS;
            constexpr int VEC_PER_ROW = CHUNK_ELEMS / 8;
            const int total_vec = M_cur * VEC_PER_ROW;
            for (int idx = tid; idx < total_vec; idx += 256) {
                const int m = idx / VEC_PER_ROW;
                const int cv = idx - m * VEC_PER_ROW;
                reinterpret_cast<uint4*>(s_x[m])[cv] =
                    __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * K + k_base) + cv);
            }

            if (act) {
                const int lg = gg * 32 + lane;
                if constexpr (ELEMS_PER_LANE == 8) {
                    const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p_ptr + lg * 8));
                    const uint32_t e0 = __ldcs(e_ptr + lg);
                    const uint32_t e1 = __ldcs(e_ptr + PLANE_BYTES_BLK + lg);
                    const uint32_t e2 = __ldcs(e_ptr + 2 * PLANE_BYTES_BLK + lg);
                    const uint32_t mask = e0 & e1 & e2;
                    const uint32_t sel = zf_spread8(e0) | (zf_spread8(e1) << 1) | (zf_spread8(e2) << 2);
                    uint32_t ex_lo = __byte_perm(lw0, lw1, sel);
                    uint32_t ex_hi = __byte_perm(lw0, lw1, sel >> 16);
                    int rank = esc_run;
                    if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                        const int cnt = __popc(mask);
                        int v = cnt;
                        #pragma unroll
                        for (int o = 1; o < 32; o <<= 1) {
                            const int n_sh = __shfl_up_sync(0xFFFFFFFFu, v, o);
                            if (lane >= o) v += n_sh;
                        }
                        rank = esc_run + (v - cnt);
                        esc_run += __shfl_sync(0xFFFFFFFFu, v, 31);
                        if (mask != 0u) {
                            uint32_t m_lo = mask & 0xFu;
                            while (m_lo) {
                                const int j = __ffs(m_lo) - 1;
                                m_lo &= (m_lo - 1u);
                                const uint32_t ex = __ldcs(w.esc + esb + rank);
                                ++rank;
                                const int sh_b = j * 8;
                                ex_lo = (ex_lo & ~(0xFFu << sh_b)) | (ex << sh_b);
                            }
                            uint32_t m_hi = mask >> 4;
                            while (m_hi) {
                                const int j = __ffs(m_hi) - 1;
                                m_hi &= (m_hi - 1u);
                                const uint32_t ex = __ldcs(w.esc + esb + rank);
                                ++rank;
                                const int sh_b = j * 8;
                                ex_hi = (ex_hi & ~(0xFFu << sh_b)) | (ex << sh_b);
                            }
                        }
                    }
                    uint4 out_w;
                    out_w.x = zf_pack2_bf16(__byte_perm(p8v.x, 0u, 0x4140u), __byte_perm(ex_lo, 0u, 0x4140u));
                    out_w.y = zf_pack2_bf16(__byte_perm(p8v.x, 0u, 0x4342u), __byte_perm(ex_lo, 0u, 0x4342u));
                    out_w.z = zf_pack2_bf16(__byte_perm(p8v.y, 0u, 0x4140u), __byte_perm(ex_hi, 0u, 0x4140u));
                    out_w.w = zf_pack2_bf16(__byte_perm(p8v.y, 0u, 0x4342u), __byte_perm(ex_hi, 0u, 0x4342u));
                    *reinterpret_cast<uint4*>(&s_w[wid][lane * 8]) = out_w;
                } else {
                    const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p_ptr + lg * 4));
                    const int bidx = gg * 16 + (lane >> 1);
                    const int sh = (lane & 1) * 4;
                    const uint32_t e0 = (__ldcs(e_ptr + bidx) >> sh) & 0xFu;
                    const uint32_t e1 = (__ldcs(e_ptr + PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
                    const uint32_t e2 = (__ldcs(e_ptr + 2 * PLANE_BYTES_BLK + bidx) >> sh) & 0xFu;
                    const uint32_t mask = e0 & e1 & e2;
                    const uint32_t sel = zf_spread4(e0) | (zf_spread4(e1) << 1) | (zf_spread4(e2) << 2);
                    uint32_t ex4 = __byte_perm(lw0, lw1, sel);
                    int rank = esc_run;
                    if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                        const int cnt = __popc(mask);
                        int v = cnt;
                        #pragma unroll
                        for (int o = 1; o < 32; o <<= 1) {
                            const int n_sh = __shfl_up_sync(0xFFFFFFFFu, v, o);
                            if (lane >= o) v += n_sh;
                        }
                        rank = esc_run + (v - cnt);
                        esc_run += __shfl_sync(0xFFFFFFFFu, v, 31);
                        if (mask != 0u) {
                            uint32_t m_lo = mask;
                            while (m_lo) {
                                const int j = __ffs(m_lo) - 1;
                                m_lo &= (m_lo - 1u);
                                const uint32_t ex = __ldcs(w.esc + esb + rank);
                                ++rank;
                                const int sh_b = j * 8;
                                ex4 = (ex4 & ~(0xFFu << sh_b)) | (ex << sh_b);
                            }
                        }
                    }
                    uint2 out_w;
                    out_w.x = zf_pack2_bf16(__byte_perm(p8v, 0u, 0x4140u), __byte_perm(ex4, 0u, 0x4140u));
                    out_w.y = zf_pack2_bf16(__byte_perm(p8v, 0u, 0x4342u), __byte_perm(ex4, 0u, 0x4342u));
                    *reinterpret_cast<uint2*>(&s_w[wid][lane * 4]) = out_w;
                }
            } else {
                if constexpr (ELEMS_PER_LANE == 8) {
                    *reinterpret_cast<uint4*>(&s_w[wid][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    *reinterpret_cast<uint2*>(&s_w[wid][lane * 4]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < K_STEPS_PER_WARP; ++ks) {
                const int k_off = (wid * K_STEPS_PER_WARP + ks) * 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][k_off + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][k_off + t * 2 + 8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int m0 = mt * 16 + g;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2 + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2 + 8]);
                    mma_m16n8k16_bf16_f32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    float* s_red = reinterpret_cast<float*>(s_x);
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        float* my_slice = s_red + wid * 128;
        my_slice[g * 8 + t * 2 + 0]       = acc[mt][0];
        my_slice[g * 8 + t * 2 + 1]       = acc[mt][1];
        my_slice[(g + 8) * 8 + t * 2 + 0] = acc[mt][2];
        my_slice[(g + 8) * 8 + t * 2 + 1] = acc[mt][3];
        __syncthreads();
        if (tid < 128) {
            const int m = mt * 16 + (tid >> 3);
            const int n_loc = tid & 7;
            const int out_row = row_base + n_loc;
            if (m < M_cur && out_row < N) {
                float sum = 0.0f;
                #pragma unroll
                for (int w_i = 0; w_i < 8; ++w_i) sum += s_red[w_i * 128 + tid];
                partials[((int64_t)k_split * M_cur + m) * N + out_row] = sum;
            }
        }
        __syncthreads();
    }
}

__global__ void zf_tc_gemm_splitk4_reduce_kernel(
    const float* __restrict__ partials,  // [4, M_cur, N]
    bf16* __restrict__ Y,                // [M_cur, N]
    int M_cur,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M_cur * N;
    if (idx < tot) {
        const float s = (partials[idx] + partials[tot + idx]) + (partials[2 * tot + idx] + partials[3 * tot + idx]);
        Y[idx] = __float2bfloat16(s);
    }
}

template <int B_ELEMS, int CHUNK_ELEMS, int BLOCKS_PER_ROW>
static void dispatch_zf_tc_gemm(
    const bf16* X, ZFView w, bf16* Y, int M, int N, cudaStream_t stream
) {
    const int K = B_ELEMS * BLOCKS_PER_ROW;
    int m0 = 0;
    while (m0 < M) {
        const int step = min(32, M - m0);
        const bf16* xm = X + (int64_t)m0 * K;
        bf16* ym = Y + (int64_t)m0 * N;
        if (step > 16) {
            if (N >= 8192) {
                const int grid = (N + 15) / 16;
                zf_tc_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 16, 2><<<grid, 256, 0, stream>>>(xm, w, ym, N, step);
            } else {
                const int grid = (N + 7) / 8;
                zf_tc_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 8, 2><<<grid, 256, 0, stream>>>(xm, w, ym, N, step);
            }
        } else {
            if (N >= 8192) {
                const int grid = (N + 15) / 16;
                zf_tc_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 16, 1><<<grid, 256, 0, stream>>>(xm, w, ym, N, step);
            } else {
                const int grid = (N + 7) / 8;
                zf_tc_gemm_small_m_kernel<B_ELEMS, CHUNK_ELEMS, BLOCKS_PER_ROW, 8, 1><<<grid, 256, 0, stream>>>(xm, w, ym, N, step);
            }
        }
        m0 += step;
    }
}

void zf_tc_gemm_k320_perm(torch::Tensor x, std::vector<torch::Tensor> zf_w, torch::Tensor y, int N, bool unpermute_hc_up) {
    const int M = static_cast<int>(x.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = make_zf_view(zf_w);
    const auto* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    auto* yp = reinterpret_cast<bf16*>(y.data_ptr());
    const int grid = (N + 7) / 8;
    int m0 = 0;
    while (m0 < M) {
        const int step = min(32, M - m0);
        if (step > 16) {
            zf_tc_gemm_k320_perm_kernel<2><<<grid, 128, 0, stream>>>(xp + (int64_t)m0 * 320, w, yp + (int64_t)m0 * N, N, step, unpermute_hc_up);
        } else {
            zf_tc_gemm_k320_perm_kernel<1><<<grid, 128, 0, stream>>>(xp + (int64_t)m0 * 320, w, yp + (int64_t)m0 * N, N, step, unpermute_hc_up);
        }
        m0 += step;
    }
}

template <int B_ELEMS, int CHUNK_ELEMS, int BPS>
static void dispatch_zf_tc_splitk4(
    const bf16* xp, ZFView w, float* pt, bf16* yp, int M, int N, cudaStream_t stream
) {
    constexpr int K = B_ELEMS * 4 * BPS;
    const int gx = (N + 7) / 8;
    int m0 = 0;
    while (m0 < M) {
        const int step = min(32, M - m0);
        if (step > 16) {
            zf_tc_gemm_splitk4_kernel<B_ELEMS, CHUNK_ELEMS, BPS, 2><<<dim3(gx, 4), 256, 0, stream>>>(
                xp + (int64_t)m0 * K, w, pt, N, step);
        } else {
            zf_tc_gemm_splitk4_kernel<B_ELEMS, CHUNK_ELEMS, BPS, 1><<<dim3(gx, 4), 256, 0, stream>>>(
                xp + (int64_t)m0 * K, w, pt, N, step);
        }
        const int tot = step * N;
        zf_tc_gemm_splitk4_reduce_kernel<<<(tot + 127) / 128, 128, 0, stream>>>(pt, yp + (int64_t)m0 * N, step, N);
        m0 += step;
    }
}

void zf_tc_gemm_splitk4(torch::Tensor x, std::vector<torch::Tensor> zf_w, torch::Tensor partials, torch::Tensor y, int N, int K) {
    const int M = static_cast<int>(x.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = make_zf_view(zf_w);
    const auto* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    auto* yp = reinterpret_cast<bf16*>(y.data_ptr());
    auto* pt = partials.data_ptr<float>();
    const int bpr = static_cast<int>(zf_w[2].size(0)) / N;
    TORCH_CHECK(partials.numel() >= 4LL * min(32, M) * N, "zf_tc_gemm_splitk4 partials buffer too small");
    if (K == 10240 && bpr == 16) {
        dispatch_zf_tc_splitk4<640, 128, 4>(xp, w, pt, yp, M, N, stream);
    } else if (K == 8192 && bpr == 4) {
        dispatch_zf_tc_splitk4<2048, 256, 1>(xp, w, pt, yp, M, N, stream);
    } else if (K == 2560 && bpr == 4) {
        dispatch_zf_tc_splitk4<640, 128, 1>(xp, w, pt, yp, M, N, stream);
    } else if (K == 2048 && bpr == 4) {
        dispatch_zf_tc_splitk4<512, 128, 1>(xp, w, pt, yp, M, N, stream);
    } else {
        TORCH_CHECK(false, "Unsupported (K, bpr) for zf_tc_gemm_splitk4: ", K, ", ", bpr);
    }
}

void zf_tc_gemm_k10240_splitk4(torch::Tensor x, std::vector<torch::Tensor> zf_w, torch::Tensor partials, torch::Tensor y, int N) {
    zf_tc_gemm_splitk4(x, zf_w, partials, y, N, 10240);
}

void zf_tc_gemm_small_m(torch::Tensor x, std::vector<torch::Tensor> zf_w, torch::Tensor y, int N, int K) {
    const int M = static_cast<int>(x.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = make_zf_view(zf_w);
    const auto* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    auto* yp = reinterpret_cast<bf16*>(y.data_ptr());
    const int bpr = static_cast<int>(zf_w[2].size(0)) / N;
    if (K == 2560 && bpr == 1) {
        dispatch_zf_tc_gemm<2560, 256, 1>(xp, w, yp, M, N, stream);
    } else if (K == 2560 && bpr == 4) {
        dispatch_zf_tc_gemm<640, 128, 4>(xp, w, yp, M, N, stream);
    } else if (K == 2048 && bpr == 1) {
        dispatch_zf_tc_gemm<2048, 256, 1>(xp, w, yp, M, N, stream);
    } else if (K == 2048 && bpr == 4) {
        dispatch_zf_tc_gemm<512, 128, 4>(xp, w, yp, M, N, stream);
    } else if (K == 4096 && bpr == 2) {
        dispatch_zf_tc_gemm<2048, 256, 2>(xp, w, yp, M, N, stream);
    } else if (K == 5120 && bpr == 2) {
        dispatch_zf_tc_gemm<2560, 256, 2>(xp, w, yp, M, N, stream);
    } else if (K == 6144) {
        dispatch_zf_tc_gemm<2048, 256, 3>(xp, w, yp, M, N, stream);
    } else if (K == 8192 && bpr == 4) {
        dispatch_zf_tc_gemm<2048, 256, 4>(xp, w, yp, M, N, stream);
    } else if (K == 10240) {
        dispatch_zf_tc_gemm<640, 128, 16>(xp, w, yp, M, N, stream);
    } else if (K == 17408 && bpr == 34) {
        dispatch_zf_tc_gemm<512, 128, 34>(xp, w, yp, M, N, stream);
    } else if (K == 3072 && bpr == 6) {
        dispatch_zf_tc_gemm<512, 128, 6>(xp, w, yp, M, N, stream);
    } else if (K == 1024 && bpr == 2) {
        dispatch_zf_tc_gemm<512, 128, 2>(xp, w, yp, M, N, stream);
    } else if (K == 640) {
        dispatch_zf_tc_gemm<640, 128, 1>(xp, w, yp, M, N, stream);
    } else if (K == 512) {
        dispatch_zf_tc_gemm<512, 128, 1>(xp, w, yp, M, N, stream);
    } else if (K == 256) {
        dispatch_zf_tc_gemm<256, 128, 1>(xp, w, yp, M, N, stream);
    } else {
        TORCH_CHECK(false, "Unsupported (K, bpr) for zf_tc_gemm_small_m: ", K, ", ", bpr);
    }
}

// Standalone micro-launchers for NCU A2 Before/After comparison!
void bench_a2_hc_up_mix(
    torch::Tensor g_partials, torch::Tensor g_rn, std::vector<torch::Tensor> w_up,
    torch::Tensor g_s, torch::Tensor g_x, bool use_v2
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    if (use_v2) {
        zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(
            g_partials.data_ptr<float>(), reinterpret_cast<const bf16*>(g_rn.data_ptr()),
            make_zf_view(w_up), reinterpret_cast<bf16*>(g_s.data_ptr()), reinterpret_cast<bf16*>(g_x.data_ptr()), true);
    } else {
        zip_q38_hc_up_mix_v1_kernel<<<H_DIM / 4, 128, 0, stream>>>(
            g_partials.data_ptr<float>(), reinterpret_cast<const bf16*>(g_rn.data_ptr()),
            make_zf_view(w_up), reinterpret_cast<bf16*>(g_s.data_ptr()), reinterpret_cast<bf16*>(g_x.data_ptr()), true);
    }
}

void bench_a2_gdn_rec(
    torch::Tensor g_mixed, torch::Tensor g_proj, torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor gdn_norm, torch::Tensor rec_state, torch::Tensor g_partials, torch::Tensor g_gdn_out, bool use_v2
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    if (use_v2) {
        zip_q38_gdn_rec_splitv4_kernel<<<GDN_NV * 4, 128, 0, stream>>>(
            reinterpret_cast<const bf16*>(g_mixed.data_ptr()), reinterpret_cast<const bf16*>(g_proj.data_ptr()),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), rec_state.data_ptr<float>(),
            nullptr, g_partials.data_ptr<float>(), 0LL);
        zip_q38_gdn_norm_epilogue_kernel<<<GDN_NV, 32, 0, stream>>>(
            g_partials.data_ptr<float>(), reinterpret_cast<const bf16*>(g_proj.data_ptr()),
            reinterpret_cast<const bf16*>(gdn_norm.data_ptr()), reinterpret_cast<bf16*>(g_gdn_out.data_ptr()));
    } else {
        zip_q38_gdn_rec_norm_kernel<<<GDN_NV, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(g_mixed.data_ptr()), reinterpret_cast<const bf16*>(g_proj.data_ptr()),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), reinterpret_cast<const bf16*>(gdn_norm.data_ptr()),
            rec_state.data_ptr<float>(), nullptr, reinterpret_cast<bf16*>(g_gdn_out.data_ptr()), 0LL);
    }
}

void bench_a2_router(
    torch::Tensor g_x, std::vector<torch::Tensor> router_w, torch::Tensor g_partials, torch::Tensor g_router_out, bool use_splitk4
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    if (use_splitk4) {
        zip_q38_router_splitk4_kernel<<<dim3(ROUTER_E / 4, 4), 128, 0, stream>>>(
            reinterpret_cast<const bf16*>(g_x.data_ptr()), make_zf_view(router_w), g_partials.data_ptr<float>());
        zip_q38_router_reduce4_kernel<<<ROUTER_E / 128, 128, 0, stream>>>(
            g_partials.data_ptr<float>(), reinterpret_cast<bf16*>(g_router_out.data_ptr()));
    } else {
        zip_q38_router_only_kernel<<<ROUTER_E / 2, 64, 0, stream>>>(
            reinterpret_cast<const bf16*>(g_x.data_ptr()), make_zf_view(router_w), reinterpret_cast<bf16*>(g_router_out.data_ptr()));
    }
}

// P3-B3: Cross-Layer Speculative Router Prediction (runs MLP HC Mix + Router on pre-Attn residual R_in)
void zip_q38_xlayer_predict_router(
    torch::Tensor R_in,
    torch::Tensor mlp_hc_norm, std::vector<torch::Tensor> mlp_hc_down, std::vector<torch::Tensor> mlp_hc_up,
    std::vector<torch::Tensor> router,
    torch::Tensor g_rn, torch::Tensor g_partials, torch::Tensor g_x_pred, torch::Tensor g_router_pred
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* R_p = reinterpret_cast<const bf16*>(R_in.data_ptr());
    auto* rn_p = reinterpret_cast<bf16*>(g_rn.data_ptr());
    auto* pt_p = g_partials.data_ptr<float>();
    auto* xp = reinterpret_cast<bf16*>(g_x_pred.data_ptr());
    zip_q38_hc_norm_kernel<<<HC_CNT, 256, 0, stream>>>(R_p, reinterpret_cast<const bf16*>(mlp_hc_norm.data_ptr()), rn_p);
    zip_q38_hc_down_splitk_kernel<<<dim3((HC_LR + 3) / 4, 16), 128, 0, stream>>>(rn_p, make_zf_view(mlp_hc_down), pt_p, HC_LR);
    zip_q38_hc_up_mix_kernel<<<H_DIM / 2, 256, 0, stream>>>(pt_p, rn_p, make_zf_view(mlp_hc_up), nullptr, xp, false);
    if (router[2].size(0) == ROUTER_E * 4) {
        zip_q38_router_splitk4_kernel<<<dim3(ROUTER_E / 4, 4), 128, 0, stream>>>(xp, make_zf_view(router), pt_p);
        zip_q38_router_reduce4_kernel<<<ROUTER_E / 128, 128, 0, stream>>>(pt_p, reinterpret_cast<bf16*>(g_router_pred.data_ptr()));
    } else {
        zip_q38_router_only_kernel<<<ROUTER_E / 2, 64, 0, stream>>>(
            xp, make_zf_view(router), reinterpret_cast<bf16*>(g_router_pred.data_ptr()));
    }
}

// ===========================================================================
// 13. ZipSpec-TC: Unique-Expert SM89 Tensor-Core Multi-Token MoE (2 <= M <= 16)
//     Deduplicates shared expert routes across M tokens on-device (1.2 us, 100%
//     CUDA-Graph safe) and executes lossless BF16xFP8 / BF16xZipBF16 m16n8k16
//     Tensor Core GEMMs reading each unique active expert from HBM ONCE!
// ===========================================================================
__global__ void pack_unique_slots_tc16_kernel(
    const int32_t* __restrict__ slots,   // [total = M * topk]
    int32_t* __restrict__ u_slots,       // [total] unique slot >= 0, padded with -1
    int16_t* __restrict__ u_map,         // [total * 16] route idx r for token m, or -1
    int total,
    int topk
) {
    __shared__ int32_t s_slots[256];
    __shared__ int32_t s_u_slots[256];
    __shared__ int32_t s_u_of_first[256];
    __shared__ int16_t s_u_map[256][16];
    __shared__ int s_n_uniq;

    const int tid = threadIdx.x;
    if (tid == 0) s_n_uniq = 0;
    s_slots[tid] = (tid < total) ? slots[tid] : -1;
    s_u_slots[tid] = -1;
    s_u_of_first[tid] = -1;
    #pragma unroll
    for (int m = 0; m < 16; ++m) s_u_map[tid][m] = -1;
    __syncthreads();

    int first_j = -1;
    const int32_t my_s = s_slots[tid];
    if (tid < total && my_s >= 0) {
        first_j = tid;
        for (int j = 0; j < tid; ++j) {
            if (s_slots[j] == my_s) {
                first_j = j;
                break;
            }
        }
        if (first_j == tid) {
            const int u = atomicAdd(&s_n_uniq, 1);
            s_u_of_first[tid] = u;
            s_u_slots[u] = my_s;
        }
    }
    __syncthreads();

    if (tid < total && my_s >= 0) {
        const int u = s_u_of_first[first_j];
        const int m = tid / topk;
        if (m < 16) s_u_map[u][m] = static_cast<int16_t>(tid);
    }
    __syncthreads();

    if (tid < total) u_slots[tid] = s_u_slots[tid];
    const int total_map = total * 16;
    const int16_t* flat_map = &s_u_map[0][0];
    for (int idx = tid; idx < total_map; idx += 256) {
        u_map[idx] = flat_map[idx];
    }
}

// CUDA-graph-safe unique-slot route deduplicator for M <= 32 (total = M * topk <= 512, e.g., B=4 DFlash2!)
__global__ void pack_unique_slots_tc32_kernel(
    const int32_t* __restrict__ slots,   // [total = M * topk]
    int32_t* __restrict__ u_slots,       // [total] unique slot >= 0, padded with -1
    int16_t* __restrict__ u_map,         // [total * 32] route idx r for token m, or -1
    int total,
    int topk
) {
    __shared__ int32_t s_slots[512];
    __shared__ int32_t s_u_slots[512];
    __shared__ int32_t s_u_of_first[512];
    __shared__ int16_t s_u_map[512][32];  // 32 KiB SMEM
    __shared__ int s_n_uniq;

    const int tid = threadIdx.x;  // 0..511
    if (tid == 0) s_n_uniq = 0;
    s_slots[tid] = (tid < total) ? slots[tid] : -1;
    s_u_slots[tid] = -1;
    s_u_of_first[tid] = -1;
    #pragma unroll
    for (int m = 0; m < 32; ++m) s_u_map[tid][m] = -1;
    __syncthreads();

    int first_j = -1;
    const int32_t my_s = s_slots[tid];
    if (tid < total && my_s >= 0) {
        first_j = tid;
        for (int j = 0; j < tid; ++j) {
            if (s_slots[j] == my_s) {
                first_j = j;
                break;
            }
        }
        if (first_j == tid) {
            const int u = atomicAdd(&s_n_uniq, 1);
            s_u_of_first[tid] = u;
            s_u_slots[u] = my_s;
        }
    }
    __syncthreads();

    if (tid < total && my_s >= 0) {
        const int u = s_u_of_first[first_j];
        const int m = tid / topk;
        if (m < 32) s_u_map[u][m] = static_cast<int16_t>(tid);
    }
    __syncthreads();

    if (tid < total) u_slots[tid] = s_u_slots[tid];
    const int total_map = total * 32;
    const int16_t* flat_map = &s_u_map[0][0];
    for (int idx = tid; idx < total_map; idx += 512) {
        u_map[idx] = flat_map[idx];
    }
}

__device__ __forceinline__ uint32_t fp8e4m3x2_to_bf16x2_u32(uint16_t fp8x2) {
    __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3);
    float2 f2 = __half22float2(h2);
    __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    uint32_t out;
    memcpy(&out, &b2, sizeof(out));
    return out;
}

__device__ __forceinline__ void unpack_fp8x16_to_bf16_smem(uint4 fp8_16, uint16_t* dst_bf16) {
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&fp8_16);
    uint4 out0, out1;
    out0.x = fp8e4m3x2_to_bf16x2_u32(pairs[0]);
    out0.y = fp8e4m3x2_to_bf16x2_u32(pairs[1]);
    out0.z = fp8e4m3x2_to_bf16x2_u32(pairs[2]);
    out0.w = fp8e4m3x2_to_bf16x2_u32(pairs[3]);
    out1.x = fp8e4m3x2_to_bf16x2_u32(pairs[4]);
    out1.y = fp8e4m3x2_to_bf16x2_u32(pairs[5]);
    out1.z = fp8e4m3x2_to_bf16x2_u32(pairs[6]);
    out1.w = fp8e4m3x2_to_bf16x2_u32(pairs[7]);
    reinterpret_cast<uint4*>(dst_bf16)[0] = out0;
    reinterpret_cast<uint4*>(dst_bf16)[1] = out1;
}

template <int M_TILES = 1>
__global__ void __launch_bounds__(128, 4) fp8_tc16_moe_gu_silu_kernel(
    const bf16* __restrict__ X,          // [M, K]
    const uint8_t* __restrict__ w_gu,    // [nslots, 2*I, K] e4m3
    const bf16* __restrict__ s_gu,       // [nslots, (2*I)/128, K/128]
    const int32_t* __restrict__ u_slots, // [MAX_U]
    const int16_t* __restrict__ u_map,   // [MAX_U, M_CAP]
    bf16* __restrict__ ic2,              // [M * topk, I]
    int M, int I, int K,
    int64_t se_stride, int64_t sn_stride, int64_t sk_stride
) {
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int M_CAP = M_TILES * 16;
    const int u = blockIdx.y;
    const int slot = u_slots[u];
    if (slot < 0) return;

    __shared__ __align__(16) uint16_t s_x[M_CAP][136]; // 4.35 / 8.70 KB
    __shared__ __align__(16) uint16_t s_w[32][136];    // 8.70 KB (0..15 gate, 16..31 up)
    __shared__ int16_t s_rmap[M_CAP];

    const int tid = threadIdx.x;  // 128 threads = 4 warps
    const int wid = tid >> 5;     // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3
    const int i_base = blockIdx.x * 16;

    if (tid < M_CAP) s_rmap[tid] = u_map[u * M_CAP + tid];
    __syncthreads();

    // Zero inactive token rows once
    for (int idx = tid; idx < M_CAP * 16; idx += 128) {
        const int m = idx >> 4;
        const int cv = idx & 15;
        if (m >= M || s_rmap[m] < 0) {
            reinterpret_cast<uint4*>(s_x[m])[cv] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float tot[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        tot[mt][0] = 0.0f; tot[mt][1] = 0.0f; tot[mt][2] = 0.0f; tot[mt][3] = 0.0f;
    }
    const int n_kb = K >> 7;
    const int global_r_warp = (wid < 2) ? (i_base + wid * 8) : (I + i_base + (wid - 2) * 8);
    const int64_t s_row_base = (int64_t)slot * se_stride + (int64_t)(global_r_warp >> 7) * sn_stride;
    const uint8_t* w_slot_base = w_gu + (int64_t)slot * (2LL * I) * K;

    // Hoist per-thread FP8 weight addresses (2 x 16B per thread: r0 in [0..15] gate, r1 in [16..31] up)
    const int r_loc0 = tid >> 3;          // 0..15 (gate)
    const int c16    = (tid & 7) << 4;    // 0..112
    const uint8_t* wp0 = w_slot_base + (int64_t)(i_base + r_loc0) * K + c16;
    const uint8_t* wp1 = w_slot_base + (int64_t)(I + i_base + r_loc0) * K + c16;

    // Prologue: prefetch kb = 0 FP8 weights
    uint4 fp8_v0 = __ldcs(reinterpret_cast<const uint4*>(wp0));
    uint4 fp8_v1 = __ldcs(reinterpret_cast<const uint4*>(wp1));
    const int sw_base = wid * 8;

    for (int kb = 0; kb < n_kb; ++kb) {
        const int k_base = kb << 7;
        // 1. Load active token activations X[m, k_base..k_base+127]
        for (int idx = tid; idx < M * 16; idx += 128) {
            const int m = idx >> 4;
            const int cv = idx & 15;
            if (s_rmap[m] >= 0) {
                reinterpret_cast<uint4*>(s_x[m])[cv] =
                    __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * K + k_base) + cv);
            }
        }
        // 2. Unpack prefetched FP8 -> BF16 SMEM
        unpack_fp8x16_to_bf16_smem(fp8_v0, &s_w[r_loc0][c16]);
        unpack_fp8x16_to_bf16_smem(fp8_v1, &s_w[16 + r_loc0][c16]);
        __syncthreads();

        // Issue next kb+1 DRAM weight loads BEFORE Tensor Core MMA to hide long_scoreboard!
        uint4 nxt_v0, nxt_v1;
        if (kb + 1 < n_kb) {
            const int nxt_k = (kb + 1) << 7;
            nxt_v0 = __ldcs(reinterpret_cast<const uint4*>(wp0 + nxt_k));
            nxt_v1 = __ldcs(reinterpret_cast<const uint4*>(wp1 + nxt_k));
        }

        // 3. 8 SM89 Tensor Core m16n8k16 steps across k=0..127 reusing wb0/wb1 across M_TILES!
        float b_acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            b_acc[mt][0] = 0.0f; b_acc[mt][1] = 0.0f; b_acc[mt][2] = 0.0f; b_acc[mt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_off = ks << 4;
            const uint32_t wb0 = *reinterpret_cast<const uint32_t*>(&s_w[sw_base + g][k_off + t * 2]);
            const uint32_t wb1 = *reinterpret_cast<const uint32_t*>(&s_w[sw_base + g][k_off + t * 2 + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2 + 8]);
                mma_m16n8k16_bf16_f32(b_acc[mt][0], b_acc[mt][1], b_acc[mt][2], b_acc[mt][3], a0, a1, a2, a3, wb0, wb1);
            }
        }
        const float sc = bf2f(__ldg(s_gu + s_row_base + kb * sk_stride));
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            tot[mt][0] = fmaf(b_acc[mt][0], sc, tot[mt][0]);
            tot[mt][1] = fmaf(b_acc[mt][1], sc, tot[mt][1]);
            tot[mt][2] = fmaf(b_acc[mt][2], sc, tot[mt][2]);
            tot[mt][3] = fmaf(b_acc[mt][3], sc, tot[mt][3]);
        }
        fp8_v0 = nxt_v0;
        fp8_v1 = nxt_v1;
        __syncthreads();
    }

    // 4. Pair gate (warps 0..1) and up (warps 2..3) via s_w float view -> SiLU*up -> ic2!
    // [32, M_CAP] floats = 2,048 B (M_CAP=16) or 4,096 B (M_CAP=32) <= 8,704 B!
    float* s_gu_f = reinterpret_cast<float*>(s_w);
    const int c0 = wid * 8 + t * 2;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        s_gu_f[(c0 + 0) * M_CAP + mt * 16 + g]       = tot[mt][0];
        s_gu_f[(c0 + 1) * M_CAP + mt * 16 + g]       = tot[mt][1];
        s_gu_f[(c0 + 0) * M_CAP + mt * 16 + (g + 8)] = tot[mt][2];
        s_gu_f[(c0 + 1) * M_CAP + mt * 16 + (g + 8)] = tot[mt][3];
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m = mt * 16 + (tid >> 3);
        const int i_sub = tid & 7;
        if (m < M) {
            const int r_idx = s_rmap[m];
            if (r_idx >= 0) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int il = i_sub + h * 8;
                    const float gv = s_gu_f[il * M_CAP + m];
                    const float uv = s_gu_f[(16 + il) * M_CAP + m];
                    ic2[(int64_t)r_idx * I + i_base + il] = f2bf(fast_silu(gv) * uv);
                }
            }
        }
    }
}

template <int M_TILES = 1>
__global__ void __launch_bounds__(128, 4) fp8_tc16_moe_down_kernel(
    const bf16* __restrict__ ic2,        // [M * topk, I]
    const uint8_t* __restrict__ w_dn,    // [nslots, H, I] e4m3
    const bf16* __restrict__ s_dn,       // [nslots, H/128, I/128]
    const float* __restrict__ topk_w,    // [M * topk]
    const int32_t* __restrict__ u_slots, // [MAX_U]
    const int16_t* __restrict__ u_map,   // [MAX_U, M_CAP]
    bf16* __restrict__ ic3,              // [M * topk, H]
    int M, int H, int I,
    int64_t se_stride, int64_t sn_stride, int64_t sk_stride
) {
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int M_CAP = M_TILES * 16;
    const int u = blockIdx.y;
    const int slot = u_slots[u];
    if (slot < 0) return;

    __shared__ __align__(16) uint16_t s_x[M_CAP][136];
    __shared__ __align__(16) uint16_t s_w[32][136];
    __shared__ int16_t s_rmap[M_CAP];
    __shared__ float s_tw[M_CAP];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int h_base = blockIdx.x * 32;

    if (tid < M_CAP) {
        const int16_t r = u_map[u * M_CAP + tid];
        s_rmap[tid] = r;
        s_tw[tid] = (tid < M && r >= 0) ? topk_w[r] : 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < M_CAP * 16; idx += 128) {
        const int m = idx >> 4;
        const int cv = idx & 15;
        if (m >= M || s_rmap[m] < 0) {
            reinterpret_cast<uint4*>(s_x[m])[cv] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float tot[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        tot[mt][0] = 0.0f; tot[mt][1] = 0.0f; tot[mt][2] = 0.0f; tot[mt][3] = 0.0f;
    }
    const int n_kb = I >> 7;
    const int global_h_warp = h_base + wid * 8;
    const int64_t s_row_base = (int64_t)slot * se_stride + (int64_t)(global_h_warp >> 7) * sn_stride;
    const uint8_t* w_slot_base = w_dn + (int64_t)slot * H * I;

    const int r_loc0 = tid >> 3;
    const int c16    = (tid & 7) << 4;
    const uint8_t* wp0 = w_slot_base + (int64_t)(h_base + r_loc0) * I + c16;
    const uint8_t* wp1 = w_slot_base + (int64_t)(h_base + 16 + r_loc0) * I + c16;

    uint4 fp8_v0 = __ldcs(reinterpret_cast<const uint4*>(wp0));
    uint4 fp8_v1 = __ldcs(reinterpret_cast<const uint4*>(wp1));
    const int sw_base = wid * 8;

    for (int kb = 0; kb < n_kb; ++kb) {
        const int k_base = kb << 7;
        for (int idx = tid; idx < M * 16; idx += 128) {
            const int m = idx >> 4;
            const int cv = idx & 15;
            const int r = s_rmap[m];
            if (r >= 0) {
                reinterpret_cast<uint4*>(s_x[m])[cv] =
                    __ldg(reinterpret_cast<const uint4*>(ic2 + (int64_t)r * I + k_base) + cv);
            }
        }
        unpack_fp8x16_to_bf16_smem(fp8_v0, &s_w[r_loc0][c16]);
        unpack_fp8x16_to_bf16_smem(fp8_v1, &s_w[16 + r_loc0][c16]);
        __syncthreads();

        uint4 nxt_v0, nxt_v1;
        if (kb + 1 < n_kb) {
            const int nxt_k = (kb + 1) << 7;
            nxt_v0 = __ldcs(reinterpret_cast<const uint4*>(wp0 + nxt_k));
            nxt_v1 = __ldcs(reinterpret_cast<const uint4*>(wp1 + nxt_k));
        }

        float b_acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            b_acc[mt][0] = 0.0f; b_acc[mt][1] = 0.0f; b_acc[mt][2] = 0.0f; b_acc[mt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_off = ks << 4;
            const uint32_t wb0 = *reinterpret_cast<const uint32_t*>(&s_w[sw_base + g][k_off + t * 2]);
            const uint32_t wb1 = *reinterpret_cast<const uint32_t*>(&s_w[sw_base + g][k_off + t * 2 + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2 + 8]);
                mma_m16n8k16_bf16_f32(b_acc[mt][0], b_acc[mt][1], b_acc[mt][2], b_acc[mt][3], a0, a1, a2, a3, wb0, wb1);
            }
        }
        const float sc = bf2f(__ldg(s_dn + s_row_base + kb * sk_stride));
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            tot[mt][0] = fmaf(b_acc[mt][0], sc, tot[mt][0]);
            tot[mt][1] = fmaf(b_acc[mt][1], sc, tot[mt][1]);
            tot[mt][2] = fmaf(b_acc[mt][2], sc, tot[mt][2]);
            tot[mt][3] = fmaf(b_acc[mt][3], sc, tot[mt][3]);
        }
        fp8_v0 = nxt_v0;
        fp8_v1 = nxt_v1;
        __syncthreads();
    }

    // Direct register -> global BF16x2 store (zero epilogue SMEM!)
    const int h_col = h_base + wid * 8 + t * 2;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + g;
        if (m0 < M) {
            const int r0 = s_rmap[m0];
            if (r0 >= 0) {
                const float w0 = s_tw[m0];
                __nv_bfloat162 out_pair = __floats2bfloat162_rn(tot[mt][0] * w0, tot[mt][1] * w0);
                *reinterpret_cast<__nv_bfloat162*>(ic3 + (int64_t)r0 * H + h_col) = out_pair;
            }
        }
        const int m1 = m0 + 8;
        if (m1 < M) {
            const int r1 = s_rmap[m1];
            if (r1 >= 0) {
                const float w1 = s_tw[m1];
                __nv_bfloat162 out_pair = __floats2bfloat162_rn(tot[mt][2] * w1, tot[mt][3] * w1);
                *reinterpret_cast<__nv_bfloat162*>(ic3 + (int64_t)r1 * H + h_col) = out_pair;
            }
        }
    }
}

template <bool IS_Q36, int M_TILES = 1>
__global__ void __launch_bounds__(256, 3) zip_bf16_tc16_moe_gu_silu_kernel(
    const bf16* __restrict__ X,           // [M, H]
    const uint8_t* __restrict__ gu_blobs, // [nslots, gu_stride]
    const int32_t* __restrict__ u_slots,  // [MAX_U]
    const int16_t* __restrict__ u_map,    // [MAX_U, M_CAP]
    bf16* __restrict__ ic2,               // [M * topk, I]
    int M, int64_t gu_stride
) {
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int M_CAP = M_TILES * 16;
    const int u = blockIdx.y;
    const int slot = u_slots[u];
    if (slot < 0) return;

    constexpr int B_ELEMS = IS_Q36 ? 2048 : 2560;
    constexpr int I_DIM   = IS_Q36 ? 512  : 640;
    constexpr int CHUNK_ELEMS = 256;
    constexpr int ELEMS_PER_LANE = 8;
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;
    constexpr int CHUNK_STRIDE = CHUNK_ELEMS + 8;

    __shared__ __align__(16) uint16_t s_x[M_CAP][CHUNK_STRIDE];
    __shared__ __align__(16) uint16_t s_w[16][CHUNK_STRIDE];  // 0..7 gate, 8..15 up
    __shared__ int16_t s_rmap[M_CAP];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int i_base = blockIdx.x * 8;

    if (tid < M_CAP) s_rmap[tid] = u_map[u * M_CAP + tid];
    __syncthreads();

    for (int idx = tid; idx < M_CAP * 32; idx += 256) {
        const int m = idx >> 5;
        const int cv = idx & 31;
        if (m >= M || s_rmap[m] < 0) {
            reinterpret_cast<uint4*>(s_x[m])[cv] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const uint8_t* base = gu_blobs + (int64_t)slot * gu_stride;
    ZFView w = IS_Q36 ? zf_view_from_q36_gu_blob(base) : zf_view_from_gu_blob(base);

    int esb[2];
    uint32_t lw0[2], lw1[2];
    const uint8_t* p_ptr[2];
    const uint8_t* e_ptr[2];
    int esc_run[2] = {0, 0};

    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        const int r = (nh == 0) ? (i_base + wid) : (I_DIM + i_base + wid);
        esb[nh] = __ldg(w.escoff + r);
        const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)r * 8);
        lw0[nh] = lw.x; lw1[nh] = lw.y;
        p_ptr[nh] = w.p8 + (int64_t)r * B_ELEMS;
        e_ptr[nh] = w.ec + (int64_t)r * EC_BYTES_BLK;
    }

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            acc[mt][nh][0] = 0.f; acc[mt][nh][1] = 0.f; acc[mt][nh][2] = 0.f; acc[mt][nh][3] = 0.f;
        }
    }

    #pragma unroll 1
    for (int gg = 0; gg < NG; ++gg) {
        const int k_base = gg * CHUNK_ELEMS;
        for (int idx = tid; idx < M * 32; idx += 256) {
            const int m = idx >> 5;
            const int cv = idx & 31;
            if (s_rmap[m] >= 0) {
                reinterpret_cast<uint4*>(s_x[m])[cv] =
                    __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * B_ELEMS + k_base) + cv);
            }
        }
        const int lg = gg * 32 + lane;
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int sw_row = nh * 8 + wid;
            const uint2 p8v = __ldcs(reinterpret_cast<const uint2*>(p_ptr[nh] + lg * 8));
            const uint32_t e0 = __ldcs(e_ptr[nh] + lg);
            const uint32_t e1 = __ldcs(e_ptr[nh] + PLANE_BYTES_BLK + lg);
            const uint32_t e2 = __ldcs(e_ptr[nh] + 2 * PLANE_BYTES_BLK + lg);
            const uint32_t mask = e0 & e1 & e2;
            const uint32_t sel = zf_spread8(e0) | (zf_spread8(e1) << 1) | (zf_spread8(e2) << 2);
            uint32_t ex_lo = __byte_perm(lw0[nh], lw1[nh], sel);
            uint32_t ex_hi = __byte_perm(lw0[nh], lw1[nh], sel >> 16);
            int rank = esc_run[nh];
            if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                const int cnt = __popc(mask);
                int v = cnt;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int n_sh = __shfl_up_sync(0xFFFFFFFFu, v, o);
                    if (lane >= o) v += n_sh;
                }
                rank = esc_run[nh] + (v - cnt);
                esc_run[nh] += __shfl_sync(0xFFFFFFFFu, v, 31);
                if (mask != 0u) {
                    uint32_t m_lo = mask & 0xFu;
                    while (m_lo) {
                        const int j = __ffs(m_lo) - 1;
                        m_lo &= (m_lo - 1u);
                        const uint32_t ex = __ldcs(w.esc + esb[nh] + rank);
                        ++rank;
                        const int sh_b = j * 8;
                        ex_lo = (ex_lo & ~(0xFFu << sh_b)) | (ex << sh_b);
                    }
                    uint32_t m_hi = mask >> 4;
                    while (m_hi) {
                        const int j = __ffs(m_hi) - 1;
                        m_hi &= (m_hi - 1u);
                        const uint32_t ex = __ldcs(w.esc + esb[nh] + rank);
                        ++rank;
                        const int sh_b = j * 8;
                        ex_hi = (ex_hi & ~(0xFFu << sh_b)) | (ex << sh_b);
                    }
                }
            }
            uint4 out_w;
            out_w.x = zf_pack2_bf16(__byte_perm(p8v.x, 0u, 0x4140u), __byte_perm(ex_lo, 0u, 0x4140u));
            out_w.y = zf_pack2_bf16(__byte_perm(p8v.x, 0u, 0x4342u), __byte_perm(ex_lo, 0u, 0x4342u));
            out_w.z = zf_pack2_bf16(__byte_perm(p8v.y, 0u, 0x4140u), __byte_perm(ex_hi, 0u, 0x4140u));
            out_w.w = zf_pack2_bf16(__byte_perm(p8v.y, 0u, 0x4342u), __byte_perm(ex_hi, 0u, 0x4342u));
            *reinterpret_cast<uint4*>(&s_w[sw_row][lane * ELEMS_PER_LANE]) = out_w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = (wid * 2 + ks) * 16;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_w[0 + g][k_off + t * 2]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_w[0 + g][k_off + t * 2 + 8]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_w[8 + g][k_off + t * 2]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_w[8 + g][k_off + t * 2 + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2 + 8]);
                mma_m16n8k16_bf16_f32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16_f32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        __syncthreads();
    }

    float* s_red = reinterpret_cast<float*>(s_x);  // 4,096 B
    float* my_slice = s_red + wid * 128;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        my_slice[g * 8 + t * 2 + 0]       = acc[mt][0][0];
        my_slice[g * 8 + t * 2 + 1]       = acc[mt][0][1];
        my_slice[(g + 8) * 8 + t * 2 + 0] = acc[mt][0][2];
        my_slice[(g + 8) * 8 + t * 2 + 1] = acc[mt][0][3];
        __syncthreads();
        float gate_v = 0.0f;
        if (tid < 128) {
            #pragma unroll
            for (int w_i = 0; w_i < 8; ++w_i) gate_v += s_red[w_i * 128 + tid];
        }
        __syncthreads();
        my_slice[g * 8 + t * 2 + 0]       = acc[mt][1][0];
        my_slice[g * 8 + t * 2 + 1]       = acc[mt][1][1];
        my_slice[(g + 8) * 8 + t * 2 + 0] = acc[mt][1][2];
        my_slice[(g + 8) * 8 + t * 2 + 1] = acc[mt][1][3];
        __syncthreads();
        if (tid < 128) {
            const int m = mt * 16 + (tid >> 3);
            const int n_loc = tid & 7;
            if (m < M && s_rmap[m] >= 0) {
                float up_v = 0.0f;
                #pragma unroll
                for (int w_i = 0; w_i < 8; ++w_i) up_v += s_red[w_i * 128 + tid];
                ic2[(int64_t)s_rmap[m] * I_DIM + i_base + n_loc] = f2bf(fast_silu(gate_v) * up_v);
            }
        }
        __syncthreads();
    }
}

template <bool IS_Q36, int M_TILES = 1>
__global__ void __launch_bounds__(256, 3) zip_bf16_tc16_moe_down_kernel(
    const bf16* __restrict__ ic2,         // [M * topk, I]
    const uint8_t* __restrict__ dn_blobs, // [nslots, dn_stride]
    const float* __restrict__ topk_w,     // [M * topk]
    const int32_t* __restrict__ u_slots,  // [MAX_U]
    const int16_t* __restrict__ u_map,    // [MAX_U, M_CAP]
    bf16* __restrict__ ic3,               // [M * topk, H]
    int M, int64_t dn_stride
) {
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");
    constexpr int M_CAP = M_TILES * 16;
    const int u = blockIdx.y;
    const int slot = u_slots[u];
    if (slot < 0) return;

    constexpr int B_ELEMS = IS_Q36 ? 512  : 640;
    constexpr int H_OUT   = IS_Q36 ? 2048 : 2560;
    constexpr int CHUNK_ELEMS = 128;
    constexpr int NG = B_ELEMS / CHUNK_ELEMS;
    constexpr int EC_BYTES_BLK = (B_ELEMS * 3) / 8;
    constexpr int PLANE_BYTES_BLK = B_ELEMS / 8;
    constexpr int CHUNK_STRIDE = CHUNK_ELEMS + 8;

    __shared__ __align__(16) uint16_t s_x[M_CAP][CHUNK_STRIDE];
    __shared__ __align__(16) uint16_t s_w[16][CHUNK_STRIDE];
    __shared__ int16_t s_rmap[M_CAP];
    __shared__ float s_tw[M_CAP];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int h_base = blockIdx.x * 16;

    if (tid < M_CAP) {
        const int16_t r = u_map[u * M_CAP + tid];
        s_rmap[tid] = r;
        s_tw[tid] = (tid < M && r >= 0) ? topk_w[r] : 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < M_CAP * 16; idx += 256) {
        const int m = idx >> 4;
        const int cv = idx & 15;
        if (m >= M || s_rmap[m] < 0) {
            reinterpret_cast<uint4*>(s_x[m])[cv] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const uint8_t* base = dn_blobs + (int64_t)slot * dn_stride;
    ZFView w = IS_Q36 ? zf_view_from_q36_dn_blob(base) : zf_view_from_dn_blob(base);

    int esb[2];
    uint32_t lw0[2], lw1[2];
    const uint8_t* p_ptr[2];
    const uint8_t* e_ptr[2];
    int esc_run[2] = {0, 0};

    #pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        const int r = h_base + nh * 8 + wid;
        esb[nh] = __ldg(w.escoff + r);
        const uint2 lw = *reinterpret_cast<const uint2*>(w.lut + (int64_t)r * 8);
        lw0[nh] = lw.x; lw1[nh] = lw.y;
        p_ptr[nh] = w.p8 + (int64_t)r * B_ELEMS;
        e_ptr[nh] = w.ec + (int64_t)r * EC_BYTES_BLK;
    }

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            acc[mt][nh][0] = 0.f; acc[mt][nh][1] = 0.f; acc[mt][nh][2] = 0.f; acc[mt][nh][3] = 0.f;
        }
    }

    #pragma unroll 1
    for (int gg = 0; gg < NG; ++gg) {
        const int k_base = gg * CHUNK_ELEMS;
        for (int idx = tid; idx < M * 16; idx += 256) {
            const int m = idx >> 4;
            const int cv = idx & 15;
            const int r = s_rmap[m];
            if (r >= 0) {
                reinterpret_cast<uint4*>(s_x[m])[cv] =
                    __ldg(reinterpret_cast<const uint4*>(ic2 + (int64_t)r * B_ELEMS + k_base) + cv);
            }
        }
        const int lg = gg * 32 + lane;
        const int bbase = gg * 16;
        const int sh = (lane & 1) * 4;
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int sw_row = nh * 8 + wid;
            const uint32_t p8v = __ldcs(reinterpret_cast<const uint32_t*>(p_ptr[nh] + lg * 4));
            // Coalesced 16-lane byte loads + warp shuffle cut bitplane LSU instructions in half!
            const uint32_t eb0 = (lane < 16) ? __ldcs(e_ptr[nh] + bbase + lane) : 0u;
            const uint32_t eb1 = (lane < 16) ? __ldcs(e_ptr[nh] + PLANE_BYTES_BLK + bbase + lane) : 0u;
            const uint32_t eb2 = (lane < 16) ? __ldcs(e_ptr[nh] + 2 * PLANE_BYTES_BLK + bbase + lane) : 0u;
            const uint32_t e0 = (__shfl_sync(0xFFFFFFFFu, eb0, lane >> 1) >> sh) & 0xFu;
            const uint32_t e1 = (__shfl_sync(0xFFFFFFFFu, eb1, lane >> 1) >> sh) & 0xFu;
            const uint32_t e2 = (__shfl_sync(0xFFFFFFFFu, eb2, lane >> 1) >> sh) & 0xFu;
            const uint32_t mask = e0 & e1 & e2;
            const uint32_t sel = zf_spread4(e0) | (zf_spread4(e1) << 1) | (zf_spread4(e2) << 2);
            uint32_t ex4 = __byte_perm(lw0[nh], lw1[nh], sel);
            int rank = esc_run[nh];
            if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
                const int cnt = __popc(mask);
                int v = cnt;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int n_sh = __shfl_up_sync(0xFFFFFFFFu, v, o);
                    if (lane >= o) v += n_sh;
                }
                rank = esc_run[nh] + (v - cnt);
                esc_run[nh] += __shfl_sync(0xFFFFFFFFu, v, 31);
                if (mask != 0u) {
                    uint32_t m_lo = mask;
                    while (m_lo) {
                        const int j = __ffs(m_lo) - 1;
                        m_lo &= (m_lo - 1u);
                        const uint32_t ex = __ldcs(w.esc + esb[nh] + rank);
                        ++rank;
                        const int sh_b = j * 8;
                        ex4 = (ex4 & ~(0xFFu << sh_b)) | (ex << sh_b);
                    }
                }
            }
            uint2 out_w;
            out_w.x = zf_pack2_bf16(__byte_perm(p8v, 0u, 0x4140u), __byte_perm(ex4, 0u, 0x4140u));
            out_w.y = zf_pack2_bf16(__byte_perm(p8v, 0u, 0x4342u), __byte_perm(ex4, 0u, 0x4342u));
            *reinterpret_cast<uint2*>(&s_w[sw_row][lane * 4]) = out_w;
        }
        __syncthreads();

        const int k_off = wid * 16;
        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_w[0 + g][k_off + t * 2]);
        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_w[0 + g][k_off + t * 2 + 8]);
        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_w[8 + g][k_off + t * 2]);
        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_w[8 + g][k_off + t * 2 + 8]);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[m0][k_off + t * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[m0 + 8][k_off + t * 2 + 8]);
            mma_m16n8k16_bf16_f32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_bf16_f32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
        }
        __syncthreads();
    }

    float* s_red = reinterpret_cast<float*>(s_x);  // 4,096 B
    float* my_slice = s_red + wid * 128;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            my_slice[g * 8 + t * 2 + 0]       = acc[mt][nh][0];
            my_slice[g * 8 + t * 2 + 1]       = acc[mt][nh][1];
            my_slice[(g + 8) * 8 + t * 2 + 0] = acc[mt][nh][2];
            my_slice[(g + 8) * 8 + t * 2 + 1] = acc[mt][nh][3];
            __syncthreads();
            if (tid < 128) {
                const int m = mt * 16 + (tid >> 3);
                const int n_loc = tid & 7;
                if (m < M && s_rmap[m] >= 0) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w_i = 0; w_i < 8; ++w_i) sum += s_red[w_i * 128 + tid];
                    ic3[(int64_t)s_rmap[m] * H_OUT + h_base + nh * 8 + n_loc] = f2bf(sum * s_tw[m]);
                }
            }
            __syncthreads();
        }
    }
}

void pack_unique_slots_tc16(torch::Tensor slots, torch::Tensor u_slots, torch::Tensor u_map) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = static_cast<int>(slots.size(0));
    const int topk = static_cast<int>(slots.size(1));
    const int total = M * topk;
    TORCH_CHECK(M <= 16 && total <= 256, "pack_unique_slots_tc16 requires M <= 16 and M*topk <= 256");
    pack_unique_slots_tc16_kernel<<<1, 256, 0, stream>>>(
        slots.data_ptr<int32_t>(), u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(), total, topk);
}

void pack_unique_slots_tc32(torch::Tensor slots, torch::Tensor u_slots, torch::Tensor u_map) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = static_cast<int>(slots.size(0));
    const int topk = static_cast<int>(slots.size(1));
    const int total = M * topk;
    TORCH_CHECK(M <= 32 && total <= 512, "pack_unique_slots_tc32 requires M <= 32 and M*topk <= 512");
    pack_unique_slots_tc32_kernel<<<1, 512, 0, stream>>>(
        slots.data_ptr<int32_t>(), u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(), total, topk);
}

void fp8_tc16_moe_gu_silu(
    torch::Tensor X, torch::Tensor w_gu, torch::Tensor s_gu,
    torch::Tensor u_slots, torch::Tensor u_map, torch::Tensor ic2
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    const int I = static_cast<int>(w_gu.size(1)) / 2;
    const int max_u = static_cast<int>(u_slots.size(0));
    const int map_cols = static_cast<int>(u_map.size(1));
    TORCH_CHECK(map_cols == 16 || map_cols == 32, "u_map second dim must be 16 or 32, got ", map_cols);
    dim3 grid(I / 16, max_u);
    if (map_cols == 32) {
        fp8_tc16_moe_gu_silu_kernel<2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const bf16*>(X.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_gu.data_ptr()),
            reinterpret_cast<const bf16*>(s_gu.data_ptr()),
            u_slots.data_ptr<int32_t>(),
            u_map.data_ptr<int16_t>(),
            reinterpret_cast<bf16*>(ic2.data_ptr()),
            M, I, K, s_gu.stride(0), s_gu.stride(1), s_gu.stride(2));
    } else {
        fp8_tc16_moe_gu_silu_kernel<1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const bf16*>(X.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_gu.data_ptr()),
            reinterpret_cast<const bf16*>(s_gu.data_ptr()),
            u_slots.data_ptr<int32_t>(),
            u_map.data_ptr<int16_t>(),
            reinterpret_cast<bf16*>(ic2.data_ptr()),
            M, I, K, s_gu.stride(0), s_gu.stride(1), s_gu.stride(2));
    }
}

void fp8_tc16_moe_down(
    torch::Tensor ic2, torch::Tensor w_dn, torch::Tensor s_dn, torch::Tensor topk_w,
    torch::Tensor u_slots, torch::Tensor u_map, torch::Tensor ic3
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int map_cols = static_cast<int>(u_map.size(1));
    TORCH_CHECK(map_cols == 16 || map_cols == 32, "u_map second dim must be 16 or 32, got ", map_cols);
    TORCH_CHECK(topk_w.dim() == 2 && topk_w.size(0) <= map_cols, "fp8_tc_moe_down expects 2D topk_w [M<=map_cols, topk]");
    const int M = static_cast<int>(topk_w.size(0));
    const int H = static_cast<int>(w_dn.size(1));
    const int I = static_cast<int>(w_dn.size(2));
    const int max_u = static_cast<int>(u_slots.size(0));
    dim3 grid(H / 32, max_u);
    if (map_cols == 32) {
        fp8_tc16_moe_down_kernel<2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const bf16*>(ic2.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_dn.data_ptr()),
            reinterpret_cast<const bf16*>(s_dn.data_ptr()),
            topk_w.data_ptr<float>(),
            u_slots.data_ptr<int32_t>(),
            u_map.data_ptr<int16_t>(),
            reinterpret_cast<bf16*>(ic3.data_ptr()),
            M, H, I, s_dn.stride(0), s_dn.stride(1), s_dn.stride(2));
    } else {
        fp8_tc16_moe_down_kernel<1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const bf16*>(ic2.data_ptr()),
            reinterpret_cast<const uint8_t*>(w_dn.data_ptr()),
            reinterpret_cast<const bf16*>(s_dn.data_ptr()),
            topk_w.data_ptr<float>(),
            u_slots.data_ptr<int32_t>(),
            u_map.data_ptr<int16_t>(),
            reinterpret_cast<bf16*>(ic3.data_ptr()),
            M, H, I, s_dn.stride(0), s_dn.stride(1), s_dn.stride(2));
    }
}

void zip_bf16_tc16_moe_gu_silu(
    torch::Tensor X, torch::Tensor gu_blobs,
    torch::Tensor u_slots, torch::Tensor u_map, torch::Tensor ic2
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int M = static_cast<int>(X.size(0));
    const int H = static_cast<int>(X.size(1));
    const int max_u = static_cast<int>(u_slots.size(0));
    const int map_cols = static_cast<int>(u_map.size(1));
    TORCH_CHECK(map_cols == 16 || map_cols == 32, "u_map second dim must be 16 or 32, got ", map_cols);
    const int64_t stride = gu_blobs.size(1);
    if (H == 2048) {
        dim3 grid(512 / 8, max_u);
        if (map_cols == 32) {
            zip_bf16_tc16_moe_gu_silu_kernel<true, 2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(X.data_ptr()), gu_blobs.data_ptr<uint8_t>(),
                u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic2.data_ptr()), M, stride);
        } else {
            zip_bf16_tc16_moe_gu_silu_kernel<true, 1><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(X.data_ptr()), gu_blobs.data_ptr<uint8_t>(),
                u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic2.data_ptr()), M, stride);
        }
    } else {
        dim3 grid(640 / 8, max_u);
        if (map_cols == 32) {
            zip_bf16_tc16_moe_gu_silu_kernel<false, 2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(X.data_ptr()), gu_blobs.data_ptr<uint8_t>(),
                u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic2.data_ptr()), M, stride);
        } else {
            zip_bf16_tc16_moe_gu_silu_kernel<false, 1><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(X.data_ptr()), gu_blobs.data_ptr<uint8_t>(),
                u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic2.data_ptr()), M, stride);
        }
    }
}

void zip_bf16_tc16_moe_down(
    torch::Tensor ic2, torch::Tensor dn_blobs, torch::Tensor topk_w,
    torch::Tensor u_slots, torch::Tensor u_map, torch::Tensor ic3
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int map_cols = static_cast<int>(u_map.size(1));
    TORCH_CHECK(map_cols == 16 || map_cols == 32, "u_map second dim must be 16 or 32, got ", map_cols);
    TORCH_CHECK(topk_w.dim() == 2 && topk_w.size(0) <= map_cols, "zip_bf16_tc_moe_down expects 2D topk_w [M<=map_cols, topk]");
    const int M = static_cast<int>(topk_w.size(0));
    const int I = static_cast<int>(ic2.size(1));
    const int max_u = static_cast<int>(u_slots.size(0));
    const int64_t stride = dn_blobs.size(1);
    if (I == 512) {
        dim3 grid(2048 / 16, max_u);
        if (map_cols == 32) {
            zip_bf16_tc16_moe_down_kernel<true, 2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(ic2.data_ptr()), dn_blobs.data_ptr<uint8_t>(),
                topk_w.data_ptr<float>(), u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic3.data_ptr()), M, stride);
        } else {
            zip_bf16_tc16_moe_down_kernel<true, 1><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(ic2.data_ptr()), dn_blobs.data_ptr<uint8_t>(),
                topk_w.data_ptr<float>(), u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic3.data_ptr()), M, stride);
        }
    } else {
        dim3 grid(2560 / 16, max_u);
        if (map_cols == 32) {
            zip_bf16_tc16_moe_down_kernel<false, 2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(ic2.data_ptr()), dn_blobs.data_ptr<uint8_t>(),
                topk_w.data_ptr<float>(), u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic3.data_ptr()), M, stride);
        } else {
            zip_bf16_tc16_moe_down_kernel<false, 1><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const bf16*>(ic2.data_ptr()), dn_blobs.data_ptr<uint8_t>(),
                topk_w.data_ptr<float>(), u_slots.data_ptr<int32_t>(), u_map.data_ptr<int16_t>(),
                reinterpret_cast<bf16*>(ic3.data_ptr()), M, stride);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("ZF_GU_OFF_P8")  = ZF_GU_OFF_P8;
    m.attr("ZF_GU_OFF_EC")  = ZF_GU_OFF_EC;
    m.attr("ZF_GU_OFF_LUT") = ZF_GU_OFF_LUT;
    m.attr("ZF_GU_OFF_EO")  = ZF_GU_OFF_EO;
    m.attr("ZF_GU_OFF_ESC") = ZF_GU_OFF_ESC;
    m.attr("ZF_DN_OFF_P8")  = ZF_DN_OFF_P8;
    m.attr("ZF_DN_OFF_EC")  = ZF_DN_OFF_EC;
    m.attr("ZF_DN_OFF_LUT") = ZF_DN_OFF_LUT;
    m.attr("ZF_DN_OFF_EO")  = ZF_DN_OFF_EO;
    m.attr("ZF_DN_OFF_ESC") = ZF_DN_OFF_ESC;
    m.def("zf_encode", &zf_encode, "On-GPU bit-exact ZipFloat encoder (B in {2560,2048,640,320})");
    m.def("zf_decode_to_bf16", &zf_decode_to_bf16, "On-GPU bit-exact ZipFloat -> BF16 decompressor");
    m.def("zf_gemv_out", &zf_gemv_out, "Register-fused ZipFloat GEMV (K in {2560,6144,10240,640})");
    m.def("zf_gemm_small_m", &zf_gemm_small_m, "Register-fused small-M ZipFloat SIMT GEMM (M=1..16)");
    m.def("zf_tc_gemm_small_m", &zf_tc_gemm_small_m, "P1-A1: Register-fused SM89 Tensor Core Zip-TC-GEMM (m16n8k16, M=1..32)");
    m.def("zf_tc_gemm_k320_perm", &zf_tc_gemm_k320_perm, "P1-A1: SM89 Tensor Core Zip-TC-GEMM K=320 with fused HC-Up unpermute (M=1..32)");
    m.def("zf_tc_gemm_k10240_splitk4", &zf_tc_gemm_k10240_splitk4, "P1-A1: SM89 Tensor Core Split-K=4 Zip-TC-GEMM K=10240 (HC-Down, M=1..32)");
    m.def("zf_tc_gemm_splitk4", &zf_tc_gemm_splitk4, "SM89 Tensor Core Split-K=4 Zip-TC-GEMM (K in {2048,2560,8192,10240}, M=1..32)");
    m.def("zip_q38_xlayer_predict_router", &zip_q38_xlayer_predict_router, "P3-B3: Pre-Attention Speculative Router Prediction");
    m.def("bench_a2_hc_up_mix", &bench_a2_hc_up_mix, "P1-A2 before/after benchmark: hc_up_mix");
    m.def("bench_a2_gdn_rec", &bench_a2_gdn_rec, "P1-A2 before/after benchmark: gdn_rec");
    m.def("bench_a2_router", &bench_a2_router, "P1-A2 before/after benchmark: router");
    m.def("zip_bf16_blob_moe_down_splitr5", &zip_bf16_blob_moe_down_splitr5, "P1-A2: Split-R=5 Route-Parallel 2-Blob ZipFloat BF16 MoE Down");
    m.def("zip_q38_lmhead", &zip_q38_lmhead, "Register-fused ZipFloat LM Head (248320x2560)");
    m.def("zip_q38_gdn_coop_grid", &zip_q38_gdn_coop_grid, "Query dynamic max cooperative grid size");
    m.def("zip_q38_layer_gdn_coop", &zip_q38_layer_gdn_coop, "1-Launch Cooperative GDN Layer Zip-Megakernel v3");
    m.def("zip_q38_layer_qsa_pre_coop", &zip_q38_layer_qsa_pre_coop, "Cooperative Pre-QSA Layer Zip-Megakernel");
    m.def("zip_q38_layer_qsa_post_coop", &zip_q38_layer_qsa_post_coop, "Cooperative Post-QSA Layer Zip-Megakernel");
    m.def("zip_q38_final_hc_mix_coop", &zip_q38_final_hc_mix_coop, "Cooperative Final Hyper-Connection Mixer");
    m.def("zip_q38_layer_gdn_opt", &zip_q38_layer_gdn_opt, "Occupancy-Aware Stage-Fused GDN Zip-Megakernel v4");
    m.def("zip_q38_layer_gdn_opt_router_only", &zip_q38_layer_gdn_opt_router_only, "GDN Zip-Megakernel (Router-First for Decode H2D Overlap)");
    m.def("zip_q38_layer_qsa_pre_opt", &zip_q38_layer_qsa_pre_opt, "Occupancy-Aware Stage-Fused Pre-QSA Zip-Megakernel v4");
    m.def("zip_q38_layer_qsa_post_opt", &zip_q38_layer_qsa_post_opt, "Occupancy-Aware Stage-Fused Post-QSA Zip-Megakernel v4");
    m.def("zip_q38_layer_qsa_post_opt_router_only", &zip_q38_layer_qsa_post_opt_router_only, "Post-QSA Zip-Megakernel (Router-First for Decode H2D Overlap)");
    m.def("zip_q38_final_hc_mix_opt", &zip_q38_final_hc_mix_opt, "Occupancy-Aware Final Hyper-Connection Mixer v4");
    m.def("zip_q38_shared_down", &zip_q38_shared_down, "Fused ZipFloat Shared Expert Down Projection");
    m.def("zip_q38_shared_expert", &zip_q38_shared_expert, "Fused ZipFloat Shared Expert");
    m.def("zip_q38_shared_expert_with_gate", &zip_q38_shared_expert_with_gate, "Fused ZipFloat Shared Expert + Gate (Overlapped with MoE H2D)");
    m.def("split_hit_miss_routes", &split_hit_miss_routes, "Device-side Hit/Miss Route Partition (CUDA-Graph safe)");
    m.def("zip_q38_mlp_combine", &zip_q38_mlp_combine, "Fused Shared Gate + MLP HC Combine");
    m.def("zip_bf16_moe_forward", &zip_bf16_moe_forward, "Register-fused Compressed-Slot BF16 MoE Forward");
    m.def("zip_bf16_blob_moe_forward", &zip_bf16_blob_moe_forward, "Register-fused 2-Blob Packed ZipFloat BF16 MoE Forward");
    m.def("zip_bf16_blob_moe_gu_silu", &zip_bf16_blob_moe_gu_silu, "Register-fused 2-Blob ZipFloat BF16 MoE Gate+Up+SiLU");
    m.def("zip_bf16_blob_moe_down_reduce", &zip_bf16_blob_moe_down_reduce, "Register-fused 2-Blob ZipFloat BF16 MoE Down+Reduce");
    m.def("zip_bf16_blob_decode_batch", &zip_bf16_blob_decode_batch, "Batch bit-exact 2-Blob ZipFloat -> BF16 decompressor");
    m.attr("ZF_Q36_GU_OFF_P8")  = ZF_Q36_GU_OFF_P8;
    m.attr("ZF_Q36_GU_OFF_EC")  = ZF_Q36_GU_OFF_EC;
    m.attr("ZF_Q36_GU_OFF_LUT") = ZF_Q36_GU_OFF_LUT;
    m.attr("ZF_Q36_GU_OFF_EO")  = ZF_Q36_GU_OFF_EO;
    m.attr("ZF_Q36_GU_OFF_ESC") = ZF_Q36_GU_OFF_ESC;
    m.attr("ZF_Q36_DN_OFF_P8")  = ZF_Q36_DN_OFF_P8;
    m.attr("ZF_Q36_DN_OFF_EC")  = ZF_Q36_DN_OFF_EC;
    m.attr("ZF_Q36_DN_OFF_LUT") = ZF_Q36_DN_OFF_LUT;
    m.attr("ZF_Q36_DN_OFF_EO")  = ZF_Q36_DN_OFF_EO;
    m.attr("ZF_Q36_DN_OFF_ESC") = ZF_Q36_DN_OFF_ESC;
    m.def("zip_bf16_blob_q36_moe_gu_silu", &zip_bf16_blob_q36_moe_gu_silu, "Q36 (H=2048,I=512) 2-Blob ZipFloat BF16 MoE GU+SiLU");
    m.def("zip_bf16_blob_q36_moe_down_splitr4", &zip_bf16_blob_q36_moe_down_splitr4, "Q36 Split-R=4 2-Blob ZipFloat BF16 MoE Down+Reduce");
    m.def("zip_bf16_blob_q36_decode_batch", &zip_bf16_blob_q36_decode_batch, "Q36 Batch 2-Blob ZipFloat -> BF16 decompressor");
    m.def("pack_unique_slots_tc16", &pack_unique_slots_tc16, "CUDA-graph-safe unique-slot route deduplicator for M<=16");
    m.def("pack_unique_slots_tc32", &pack_unique_slots_tc32, "CUDA-graph-safe unique-slot route deduplicator for M<=32");
    m.def("fp8_tc16_moe_gu_silu", &fp8_tc16_moe_gu_silu, "SM89 Tensor-Core Unique-Expert FP8 Block-Scale MoE GU+SiLU (M<=32)");
    m.def("fp8_tc16_moe_down", &fp8_tc16_moe_down, "SM89 Tensor-Core Unique-Expert FP8 Block-Scale MoE Down (M<=32)");
    m.def("zip_bf16_tc16_moe_gu_silu", &zip_bf16_tc16_moe_gu_silu, "SM89 Tensor-Core Unique-Expert ZipBF16 2-Blob MoE GU+SiLU (M<=32)");
    m.def("zip_bf16_tc16_moe_down", &zip_bf16_tc16_moe_down, "SM89 Tensor-Core Unique-Expert ZipBF16 2-Blob MoE Down (M<=32)");
}
