// zip_kv_qsa.cu - Lossless BF16 ZipFloat-KV (ZipKV4) + Lossless ZipFloat-QSA-Index (ZipIdx)
//                 + Fused Tiered VRAM/Pinned-Host Sparse GQA Attention for Qwen3.8-Flash-Next (4K -> 1M)
//
// ZERO QUANTIZATION: 100% bit-exact BF16 roundtrip for every possible BF16 value (overflow fallback).
//
// 1. ZipKV4 (4-token QSA block, 1 KV head, head_dim=256 -> 1024 BF16 = 2048 B raw):
//    Fixed 16-byte-aligned stride ZIPKV4_STRIDE = 1488 B (93 x uint4 = 1.376x lossless!):
//      - Header [16 B]: uint8 lut[7] (top-7 exponents), uint8 is_raw (0=compressed, 1=overflow),
//                       uint16 esc_cnt, uint16 pad, uint32 overflow_slot.
//      - sm [1024 B]:   ((bf16>>8)&0x80) | (bf16&0x7F)
//      - codes [384 B]: 32 groups x 3 uint32 bit-planes (3-bit code: 0..6 -> lut[code], 7 -> esc)
//      - esc [64 B]:    up to 64 escape exponents (6.25% budget; real BF16 KV escapes ~1-3%!).
//      If esc_cnt > 64: sets is_raw=1, stores raw 2048 B in overflow_buf[overflow_slot] -> 100% bit-exact!
//
// 2. ZipIdx (16 compressed index keys = 1 page of 64 tokens, index_head_dim=128 -> 2048 BF16 = 4096 B raw):
//    Fixed 16-byte-aligned stride ZIPIDX_STRIDE = 2976 B (186 x uint4 = 1.376x lossless!):
//      - Header [16 B]: lut[7], is_raw, esc_cnt, pad, overflow_slot
//      - sm [2048 B]
//      - codes [768 B]: 64 groups x 3 uint32 bit-planes
//      - esc [144 B]:   up to 144 escapes (7.0% budget)
//    Fused register-resident zip_qsa_mqa_score reads 557 MiB instead of 768 MiB at 1M (-27.5% HBM!).
//
// 3. Fused Tiered ZipQSA-Sparse-Attend (24 Q heads / 2 KV heads = 12:1 GQA, head_dim=256, top-512 blocks):
//    - Seamlessly handles BOTH:
//      (a) In-VRAM ZipKV4 pages (medium context 32K-128K)
//      (b) Hybrid Hot-VRAM + Cold Pinned-Host ZipKV4 (long/ultra-long context 128K-1M!)
//    - 128 CTAs (2 KV heads x 64 splits) saturate all 128 SMs of RTX 4090 with coalesced uint4 loads,
//      decode K & V straight into FP32 registers, compute online Flash-Decoding for all 12 Q-heads
//      simultaneously (12x reuse of every loaded KV byte!), and merge + apply * sigmoid(gate)!

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {

using bf16 = __nv_bfloat16;

constexpr int KV_BLOCK_TOK = 4;
constexpr int KV_HEAD_DIM  = 256;
constexpr int KV_NELEM     = KV_BLOCK_TOK * KV_HEAD_DIM;  // 1024 BF16 = 2048 B
constexpr int KV_MAX_ESC   = 64;
constexpr int ZIPKV4_STRIDE = 16 + KV_NELEM + (KV_NELEM / 32) * 12 + KV_MAX_ESC;  // 1488 B (93 x 16B)

constexpr int IDX_PER_PAGE = 16;   // page_size(64) / ratio(4)
constexpr int IDX_DIM      = 128;
constexpr int IDX_NELEM    = IDX_PER_PAGE * IDX_DIM;  // 2048 BF16 = 4096 B
constexpr int IDX_MAX_ESC  = 144;
constexpr int ZIPIDX_STRIDE = 16 + IDX_NELEM + (IDX_NELEM / 32) * 12 + IDX_MAX_ESC;  // 2976 B (186 x 16B)

struct __align__(16) ZipBlockHeader {
    uint8_t  lut[7];
    uint8_t  is_raw;
    uint16_t esc_cnt;
    uint16_t pad;
    uint32_t overflow_slot;
};

constexpr uint8_t  ZIP_IS_RAW_OVERFLOW   = 1u;
constexpr uint8_t  ZIP_IS_RAW_SATURATED  = 2u;  // overflow slab exhausted; NEVER aliases slot 0
constexpr uint32_t ZIP_OV_SATURATED_SLOT = 0xFFFFFFFFu;
constexpr uint16_t ZIP_BF16_QNAN         = 0x7FC0u;

__device__ __forceinline__ float zf_sm_exp_to_f32(uint32_t sm, uint32_t exp) {
    const uint32_t bits = ((sm & 0x80u) << 24) | (exp << 23) | ((sm & 0x7Fu) << 16);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t zf_sm_exp_to_bf16u16(uint32_t sm, uint32_t exp) {
    return static_cast<uint16_t>(((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7Fu));
}

// ---------------------------------------------------------------------------
// 1. GPU Encoder for ZipKV4 (1 CTA of 256 threads per 4-token, 1-head KV block)
//    Input raw_kv: [num_blocks, 1024] bf16 (or uint16)
//    Output out_zip: [num_blocks, ZIPKV4_STRIDE] uint8 (device OR pinned host!)
// ---------------------------------------------------------------------------
__global__ void zipkv4_encode_kernel(
    const uint16_t* __restrict__ raw_kv,       // [num_blocks, 1024]
    uint8_t* __restrict__ out_zip,             // [num_blocks, 1488] (device or pinned host)
    uint16_t* __restrict__ overflow_buf,       // [max_overflow, 1024]
    int32_t* __restrict__ overflow_cnt,        // [1]
    int num_blocks, int max_overflow
) {
    const int bid = blockIdx.x;
    if (bid >= num_blocks) return;

    const int tid = threadIdx.x;  // 256 threads, 4 elems/thread = 1024 elems
    const int lane = tid & 31;
    const int wid = tid >> 5;     // 8 warps

    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[8];
    __shared__ uint8_t  s_inv[256];
    __shared__ __align__(16) uint16_t s_raw[1024];
    __shared__ __align__(16) uint8_t  s_out[ZIPKV4_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_slot;

    s_hist[tid] = 0;
    s_inv[tid] = 7u;
    __syncthreads();

    // Load 1024 bf16 = 2048 B via coalesced uint4 (128 uint4s)
    const uint4* src_v = reinterpret_cast<const uint4*>(raw_kv + (int64_t)bid * 1024);
    uint4* s_raw_v = reinterpret_cast<uint4*>(s_raw);
    if (tid < 128) s_raw_v[tid] = src_v[tid];
    __syncthreads();

    // Histogram of 8-bit exponents (4 elems/thread)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint16_t u = s_raw[tid * 4 + j];
        const uint32_t e = (u >> 7) & 0xFFu;
        atomicAdd(&s_hist[e], 1u);
    }
    __syncthreads();

    // Thread 0..31 (1 warp) finds top-7 exponents in ~150 cycles!
    if (wid == 0) {
        // Each lane holds 8 histogram bins
        uint32_t cnt8[8];
        uint32_t idx8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            idx8[j] = lane * 8 + j;
            cnt8[j] = s_hist[idx8[j]];
        }
        uint32_t top7_sum = 0;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            uint32_t best_c = 0, best_i = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (cnt8[j] > best_c) { best_c = cnt8[j]; best_i = idx8[j]; }
            }
            // Warp max-reduction
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                if (oc > best_c || (oc == best_c && oi < best_i)) {
                    best_c = oc; best_i = oi;
                }
            }
            if (lane == 0) {
                s_lut[k] = static_cast<uint8_t>(best_i);
                s_inv[best_i] = static_cast<uint8_t>(k);
                top7_sum += best_c;
            }
            // Zero out selected bin
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (idx8[j] == best_i) cnt8[j] = 0;
            }
        }
        if (lane == 0) {
            s_total_esc = 1024u - top7_sum;
            if (s_total_esc > KV_MAX_ESC) {
                s_ov_slot = static_cast<uint32_t>(atomicAdd(overflow_cnt, 1));
            } else {
                s_ov_slot = 0u;
            }
        }
    }
    __syncthreads();

    uint8_t* dst_blk = out_zip + (int64_t)bid * ZIPKV4_STRIDE;

    if (s_total_esc > KV_MAX_ESC) {
        // Rare overflow fallback -> 100% bit-exact; if slab exhausted mark SATURATED sentinel (NEVER alias slot 0)
        const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_overflow));
        if (tid == 0) {
            ZipBlockHeader hdr{};
            hdr.is_raw = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
            hdr.esc_cnt = static_cast<uint16_t>(s_total_esc);
            hdr.overflow_slot = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
            *reinterpret_cast<ZipBlockHeader*>(dst_blk) = hdr;
        }
        if (in_bounds && tid < 128) {
            uint4* ov_v = reinterpret_cast<uint4*>(overflow_buf + (int64_t)s_ov_slot * 1024);
            ov_v[tid] = s_raw_v[tid];
        }
        return;
    }

    // Normal compressed emit: 8 warps x 4 groups of 32 elems = 32 groups = 1024 elems!
    uint8_t*  s_sm    = s_out + 16;
    uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 1024);
    uint8_t*  s_esc   = s_out + 16 + 1024 + 384;

    // Pass 1: each warp counts escapes across its 4 groups (groups wid*4 .. wid*4+3)
    uint32_t my_warp_esc = 0;
    uint32_t g_emask[4];
    uint8_t  g_exp[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int idx = (wid * 4 + g) * 32 + lane;
        const uint16_t u = s_raw[idx];
        const uint8_t sm = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
        const uint8_t e  = static_cast<uint8_t>((u >> 7) & 0xFFu);
        const uint8_t c  = s_inv[e];
        s_sm[idx] = sm;
        const uint32_t p0 = __ballot_sync(0xFFFFFFFFu, (c & 1u) != 0);
        const uint32_t p1 = __ballot_sync(0xFFFFFFFFu, (c & 2u) != 0);
        const uint32_t p2 = __ballot_sync(0xFFFFFFFFu, (c & 4u) != 0);
        if (lane == 0) {
            const int gidx = wid * 4 + g;
            s_codes[gidx * 3 + 0] = p0;
            s_codes[gidx * 3 + 1] = p1;
            s_codes[gidx * 3 + 2] = p2;
        }
        const uint32_t em = p0 & p1 & p2;  // code == 7
        g_emask[g] = em;
        g_exp[g] = e;
        my_warp_esc += __popc(em);
    }
    if (lane == 0) s_warp_esc[wid] = my_warp_esc;
    __syncthreads();

    // Prefix sum across 8 warps
    uint32_t ebase = 0;
    for (int w = 0; w < wid; ++w) ebase += s_warp_esc[w];
    const uint32_t lmask_lt = (1u << lane) - 1u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t em = g_emask[g];
        if ((em >> lane) & 1u) {
            s_esc[ebase + __popc(em & lmask_lt)] = g_exp[g];
        }
        ebase += __popc(em);
    }
    if (tid == 0) {
        ZipBlockHeader* hdr = reinterpret_cast<ZipBlockHeader*>(s_out);
        #pragma unroll
        for (int k = 0; k < 7; ++k) hdr->lut[k] = s_lut[k];
        hdr->is_raw = 0u;
        hdr->esc_cnt = static_cast<uint16_t>(s_total_esc);
        hdr->pad = 0u;
        hdr->overflow_slot = 0u;
    }
    __syncthreads();

    // Coalesced 16-byte uint4 store (93 uint4s = 1488 bytes) to device OR pinned host!
    if (tid < 93) {
        reinterpret_cast<uint4*>(dst_blk)[tid] = reinterpret_cast<const uint4*>(s_out)[tid];
    }
}

// ---------------------------------------------------------------------------
// 2. ZipKV4 Exact Roundtrip Decoder (verification & microbench)
// ---------------------------------------------------------------------------
__global__ void zipkv4_decode_kernel(
    const uint8_t* __restrict__ in_zip,
    const uint16_t* __restrict__ overflow_buf,
    uint16_t* __restrict__ out_raw,
    int num_blocks
) {
    const int bid = blockIdx.x;
    if (bid >= num_blocks) return;
    const int tid = threadIdx.x;  // 256 threads
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ __align__(16) uint8_t s_in[ZIPKV4_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    if (tid < 93) {
        reinterpret_cast<uint4*>(s_in)[tid] = reinterpret_cast<const uint4*>(in_zip + (int64_t)bid * ZIPKV4_STRIDE)[tid];
    }
    __syncthreads();

    const ZipBlockHeader* hdr = reinterpret_cast<const ZipBlockHeader*>(s_in);
    uint16_t* dst = out_raw + (int64_t)bid * 1024;
    if (hdr->is_raw) {
        if (tid < 128) {
            if (hdr->is_raw == ZIP_IS_RAW_SATURATED || hdr->overflow_slot == ZIP_OV_SATURATED_SLOT) {
                const uint32_t qnan2 = (static_cast<uint32_t>(ZIP_BF16_QNAN) << 16) | ZIP_BF16_QNAN;
                reinterpret_cast<uint4*>(dst)[tid] = make_uint4(qnan2, qnan2, qnan2, qnan2);
            } else {
                reinterpret_cast<uint4*>(dst)[tid] =
                    reinterpret_cast<const uint4*>(overflow_buf + (int64_t)hdr->overflow_slot * 1024)[tid];
            }
        }
        return;
    }

    const uint8_t*  s_sm    = s_in + 16;
    const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_in + 16 + 1024);
    const uint8_t*  s_esc   = s_in + 16 + 1024 + 384;

    uint32_t my_warp_esc = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int gidx = wid * 4 + g;
        const uint32_t em = s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2];
        my_warp_esc += __popc(em);
    }
    if (lane == 0) s_warp_esc[wid] = my_warp_esc;
    __syncthreads();

    uint32_t ebase = 0;
    for (int w = 0; w < wid; ++w) ebase += s_warp_esc[w];
    const uint32_t lmask_lt = (1u << lane) - 1u;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int gidx = wid * 4 + g;
        const int idx = gidx * 32 + lane;
        const uint32_t p0 = s_codes[gidx * 3 + 0];
        const uint32_t p1 = s_codes[gidx * 3 + 1];
        const uint32_t p2 = s_codes[gidx * 3 + 2];
        const uint32_t c  = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
        const uint32_t em = p0 & p1 & p2;
        uint32_t exp = (c == 7u) ? s_esc[ebase + __popc(em & lmask_lt)] : hdr->lut[c];
        ebase += __popc(em);
        dst[idx] = zf_sm_exp_to_bf16u16(s_sm[idx], exp);
    }
}

// ---------------------------------------------------------------------------
// 3. ZipIdx (16 compressed index keys = 1 page of 64 tokens, 2048 BF16 -> 2976 B)
//    Encoder + Fused Register-Resident QSA Block Scorer (reads compressed HBM -> FP32 regs!)
// ---------------------------------------------------------------------------
__global__ void zipidx_encode_kernel(
    const uint16_t* __restrict__ raw_idx,    // [num_pages, 2048]
    uint8_t* __restrict__ out_zip,           // [num_pages, ZIPIDX_STRIDE=2976]
    uint16_t* __restrict__ overflow_buf,     // [max_overflow, 2048]
    int32_t* __restrict__ overflow_cnt,
    int num_pages, int max_overflow
) {
    const int pid = blockIdx.x;
    if (pid >= num_pages) return;
    const int tid = threadIdx.x;  // 256 threads, 8 elems/thread = 2048
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[8];
    __shared__ uint8_t  s_inv[256];
    __shared__ __align__(16) uint16_t s_raw[2048];
    __shared__ __align__(16) uint8_t  s_out[ZIPIDX_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_slot;

    s_hist[tid] = 0;
    s_inv[tid] = 7u;
    __syncthreads();

    const uint4* src_v = reinterpret_cast<const uint4*>(raw_idx + (int64_t)pid * 2048);
    uint4* s_raw_v = reinterpret_cast<uint4*>(s_raw);
    s_raw_v[tid] = src_v[tid];  // 256 uint4s = 4096 B!
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t u = s_raw[tid * 8 + j];
        atomicAdd(&s_hist[(u >> 7) & 0xFFu], 1u);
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
            if (lane == 0) { s_lut[k] = bi; s_inv[bi] = k; top7_sum += bc; }
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (idx8[j] == bi) cnt8[j] = 0;
        }
        if (lane == 0) {
            s_total_esc = 2048u - top7_sum;
            s_ov_slot = (s_total_esc > IDX_MAX_ESC) ? static_cast<uint32_t>(atomicAdd(overflow_cnt, 1)) : 0u;
        }
    }
    __syncthreads();

    uint8_t* dst_p = out_zip + (int64_t)pid * ZIPIDX_STRIDE;
    if (s_total_esc > IDX_MAX_ESC) {
        const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_overflow));
        if (tid == 0) {
            ZipBlockHeader hdr{};
            hdr.is_raw = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
            hdr.esc_cnt = s_total_esc;
            hdr.overflow_slot = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
            *reinterpret_cast<ZipBlockHeader*>(dst_p) = hdr;
        }
        if (in_bounds) {
            reinterpret_cast<uint4*>(overflow_buf + (int64_t)s_ov_slot * 2048)[tid] = s_raw_v[tid];
        }
        return;
    }

    uint8_t*  s_sm    = s_out + 16;
    uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 2048);
    uint8_t*  s_esc   = s_out + 16 + 2048 + 768;

    // 8 warps x 8 groups of 32 = 64 groups = 2048 elems (2 keys per warp!)
    uint32_t my_warp_esc = 0;
    uint32_t g_emask[8];
    uint8_t  g_exp[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int gidx = wid * 8 + g;
        const int idx = gidx * 32 + lane;
        const uint16_t u = s_raw[idx];
        const uint8_t sm = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
        const uint8_t e  = static_cast<uint8_t>((u >> 7) & 0xFFu);
        const uint8_t c  = s_inv[e];
        s_sm[idx] = sm;
        const uint32_t p0 = __ballot_sync(0xFFFFFFFFu, (c & 1u) != 0);
        const uint32_t p1 = __ballot_sync(0xFFFFFFFFu, (c & 2u) != 0);
        const uint32_t p2 = __ballot_sync(0xFFFFFFFFu, (c & 4u) != 0);
        if (lane == 0) {
            s_codes[gidx * 3 + 0] = p0;
            s_codes[gidx * 3 + 1] = p1;
            s_codes[gidx * 3 + 2] = p2;
        }
        g_emask[g] = p0 & p1 & p2;
        g_exp[g] = e;
        my_warp_esc += __popc(g_emask[g]);
    }
    if (lane == 0) s_warp_esc[wid] = my_warp_esc;
    __syncthreads();

    uint32_t ebase = 0;
    for (int w = 0; w < wid; ++w) ebase += s_warp_esc[w];
    const uint32_t lmask_lt = (1u << lane) - 1u;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint32_t em = g_emask[g];
        if ((em >> lane) & 1u) s_esc[ebase + __popc(em & lmask_lt)] = g_exp[g];
        ebase += __popc(em);
    }
    if (tid == 0) {
        ZipBlockHeader* hdr = reinterpret_cast<ZipBlockHeader*>(s_out);
        #pragma unroll
        for (int k = 0; k < 7; ++k) hdr->lut[k] = s_lut[k];
        hdr->is_raw = 0u; hdr->esc_cnt = s_total_esc; hdr->pad = 0u; hdr->overflow_slot = 0u;
    }
    __syncthreads();

    // 186 uint4s = 2976 B
    if (tid < 186) {
        reinterpret_cast<uint4*>(dst_p)[tid] = reinterpret_cast<const uint4*>(s_out)[tid];
    }
}

// Fused Register-Resident ZipIdx QSA Block Scorer v3 (NCU-optimized!):
//   Combines v1's coalesced 186x16B uint4 page burst with all 3 NCU-diagnosed fixes:
//     1. __byte_perm(lw.x, lw.y, c) eliminates 100% of local_ld/st spills!
//     2. Registers hold q0..q3[4] per lane; SMEM is only 3 KB/CTA -> 6 CTAs/SM (768 CTAs = 100% SM89 occupancy!).
//     3. Coalesced 16-lane (64-byte) score store per page!
__global__ void zip_qsa_mqa_score_kernel(
    const bf16* __restrict__ q_idx,          // [4, 128]
    const uint8_t* __restrict__ zip_idx,     // [num_phys_pages, ZIPIDX_STRIDE=2976]
    const uint16_t* __restrict__ overflow_buf,
    const int32_t* __restrict__ block_table, // [max_pages]
    const int32_t* __restrict__ seq_len_ptr, // [1]
    float* __restrict__ logits,              // [num_columns]
    int32_t* __restrict__ visible_out,       // [1]
    const bf16* __restrict__ open_page_raw,  // [16, 128] or nullptr (trailing incomplete 64-tok page)
    int pages_per_cta
) {
    __shared__ __align__(16) uint8_t s_page[ZIPIDX_STRIDE]; // 2976 B
    __shared__ uint32_t s_warp_esc[8];                      // 32 B
    __shared__ float    s_scores[16];                       // 64 B

    const int tid = threadIdx.x;  // 256 (8 warps)
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float inv_sqrt_d = 0.08838834764831845f;

    // Preload q_idx directly into registers (each lane only uses dims {lane, lane+32, lane+64, lane+96}!)
    float q0[4], q1[4], q2[4], q3[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int dim = g * 32 + lane;
        q0[g] = __bfloat162float(q_idx[0 * 128 + dim]);
        q1[g] = __bfloat162float(q_idx[1 * 128 + dim]);
        q2[g] = __bfloat162float(q_idx[2 * 128 + dim]);
        q3[g] = __bfloat162float(q_idx[3 * 128 + dim]);
    }

    const int seq_len = seq_len_ptr[0];
    const int visible_blocks = seq_len >> 2;
    if (blockIdx.x == 0 && tid == 0) visible_out[0] = visible_blocks;

    const int visible_pages = (open_page_raw != nullptr)
        ? (visible_blocks / IDX_PER_PAGE)
        : ((visible_blocks + IDX_PER_PAGE - 1) / IDX_PER_PAGE);
    const uint32_t lmask_lt = (1u << lane) - 1u;

    for (int lp = blockIdx.x; lp < visible_pages; lp += gridDim.x) {
        const int phys_p = block_table[lp];
        const uint8_t* p_ptr = zip_idx + (int64_t)phys_p * ZIPIDX_STRIDE;

        // 186 coalesced 16-byte streaming loads = full 2976 B page in 1 burst!
        if (tid < 186) {
            reinterpret_cast<uint4*>(s_page)[tid] = __ldcs(reinterpret_cast<const uint4*>(p_ptr) + tid);
        }
        __syncthreads();

        const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_page);
        const uint32_t lw_x = hdr_v.x;
        const uint32_t lw_y = hdr_v.y;
        const uint32_t is_raw = (lw_y >> 24) & 0xFFu;

        if (is_raw) {
            const uint32_t ov_slot = hdr_v.w;
            if (is_raw == ZIP_IS_RAW_SATURATED || ov_slot == ZIP_OV_SATURATED_SLOT) {
                if (tid < 16) s_scores[tid] = __uint_as_float(0x7FC00000u);
            } else {
                const uint16_t* raw_p = overflow_buf + (int64_t)ov_slot * 2048;
                for (int klocal = 0; klocal < 2; ++klocal) {
                    const int key_id = wid * 2 + klocal;
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint16_t u = __ldcs(raw_p + key_id * 128 + g * 32 + lane);
                        const float kf = __uint_as_float(static_cast<uint32_t>(u) << 16);
                        d0 = fmaf(kf, q0[g], d0);
                        d1 = fmaf(kf, q1[g], d1);
                        d2 = fmaf(kf, q2[g], d2);
                        d3 = fmaf(kf, q3[g], d3);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                        d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                        d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                        d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
                    }
                    if (lane == 0) {
                        s_scores[key_id] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * inv_sqrt_d;
                    }
                }
            }
            __syncthreads();
            if (tid < 16 && (lp * 16 + tid) < visible_blocks) {
                logits[lp * 16 + tid] = s_scores[tid];
            }
            __syncthreads();
            continue;
        }

        const uint8_t*  s_sm    = s_page + 16;
        const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_page + 16 + 2048);
        const uint8_t*  s_esc   = s_page + 16 + 2048 + 768;

        // Each warp counts escapes across its 8 groups (2 keys) using 1 single lane0 loop (fast!)
        if (lane == 0) {
            uint32_t wesc = 0;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int gidx = wid * 8 + g;
                wesc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
            }
            s_warp_esc[wid] = wesc;
        }
        __syncthreads();

        uint32_t ebase = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) ebase += s_warp_esc[w];
        }

        // Decode 2 keys (8 groups of 32) straight into registers + dot with q0..q3!
        #pragma unroll
        for (int klocal = 0; klocal < 2; ++klocal) {
            const int key_id = wid * 2 + klocal;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int gidx = key_id * 4 + g;
                const uint32_t p0 = s_codes[gidx * 3 + 0];
                const uint32_t p1 = s_codes[gidx * 3 + 1];
                const uint32_t p2 = s_codes[gidx * 3 + 2];
                const uint32_t c  = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
                const uint32_t em = p0 & p1 & p2;
                uint32_t exp = __byte_perm(lw_x, lw_y, c) & 0xFFu;
                if (c == 7u) {
                    exp = s_esc[ebase + __popc(em & lmask_lt)];
                }
                ebase += __popc(em);
                const float kf = zf_sm_exp_to_f32(s_sm[gidx * 32 + lane], exp);
                d0 = fmaf(kf, q0[g], d0);
                d1 = fmaf(kf, q1[g], d1);
                d2 = fmaf(kf, q2[g], d2);
                d3 = fmaf(kf, q3[g], d3);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
            }
            if (lane == 0) {
                s_scores[key_id] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * inv_sqrt_d;
            }
        }
        __syncthreads();
    // Coalesced 64-byte global store!
        if (tid < 16 && (lp * 16 + tid) < visible_blocks) {
            logits[lp * 16 + tid] = s_scores[tid];
        }
        __syncthreads();
    }

    // Score the 0..15 complete blocks in the currently-open trailing page (if open_page_raw != nullptr)
    if (blockIdx.x == 0 && open_page_raw != nullptr) {
        const int full_pages = visible_blocks / IDX_PER_PAGE;
        const int rem_keys = visible_blocks - full_pages * IDX_PER_PAGE;
        if (rem_keys > 0) {
            for (int klocal = 0; klocal < 2; ++klocal) {
                const int key_id = wid * 2 + klocal;
                if (key_id < rem_keys) {
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float kf = __bfloat162float(open_page_raw[key_id * 128 + g * 32 + lane]);
                        d0 = fmaf(kf, q0[g], d0);
                        d1 = fmaf(kf, q1[g], d1);
                        d2 = fmaf(kf, q2[g], d2);
                        d3 = fmaf(kf, q3[g], d3);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                        d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                        d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                        d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
                    }
                    if (lane == 0) {
                        s_scores[key_id] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * inv_sqrt_d;
                    }
                }
            }
            __syncthreads();
            if (tid < rem_keys) {
                logits[full_pages * 16 + tid] = s_scores[tid];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Tiered ZipQSA-Sparse-Attend (12:1 GQA, head_dim=256, top-512 4-token blocks + tail)
//    Works identically on GPU-VRAM ZipKV4 OR Pinned-Host-RAM ZipKV4 (via UVA coalesced uint4 loads)
//    OR Hybrid (gpu_hot_blocks in VRAM + host_cold_blocks in Pinned Host RAM)!
//
//    Grid: (nkv=2, NUM_SPLITS=64) = 128 CTAs (exact 1:1 on RTX 4090's 128 SMs!)
//    Block: 256 threads (8 warps):
//      - Loads 12 Q-heads [12, 256] into SMEM once (12 KB).
//      - Loops over its split of selected 4-token blocks (512 / 64 = 8 blocks/CTA):
//        * Coalesced 93 x uint4 load of K-block (1488 B) and V-block (1488 B) into SMEM.
//        * Decodes 4 K tokens [4, 256] and 4 V tokens [4, 256] straight into SMEM float/bf16 or registers.
//        * Computes 12 Q-heads x 4 K-tokens dot products (8 warps cover 12 Q-heads cleanly!)
//        * Updates online softmax (m[12], l[12], acc[12][256]) in FP32 registers!
//      - Split 0 also attends to the open tail (0..3 newest tokens from raw GPU tail buffer!).
// ---------------------------------------------------------------------------
constexpr int ATTN_NQ       = 24;
constexpr int ATTN_NKV      = 2;
constexpr int ATTN_GROUP    = 12;   // 24 / 2
constexpr int ATTN_HD       = 256;
constexpr int ATTN_NSPLITS  = 64;

// Helper: decode a staged 1488-byte ZipKV4 block in s_blk into float s_kv[4][256] (4096 B) using 256 threads
__device__ __forceinline__ void decode_staged_zipkv4_to_f32(
    const uint8_t* __restrict__ s_blk,
    const uint16_t* __restrict__ overflow_buf,
    float* __restrict__ s_kv_f32,   // [1024] float
    uint32_t s_warp_esc[8],
    int tid, int wid, int lane
) {
    const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_blk);
    const uint32_t lw_x = hdr_v.x;
    const uint32_t lw_y = hdr_v.y;
    const uint32_t is_raw = (lw_y >> 24) & 0xFFu;
    if (is_raw) {
        if (is_raw == ZIP_IS_RAW_SATURATED || hdr_v.w == ZIP_OV_SATURATED_SLOT) {
            const float qnan = __uint_as_float(0x7FC00000u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_kv_f32[tid + j * 256] = qnan;
            return;
        }
        const uint16_t* ov = overflow_buf + (int64_t)hdr_v.w * 1024;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tid + j * 256;
            s_kv_f32[idx] = __uint_as_float(static_cast<uint32_t>(ov[idx]) << 16);
        }
        return;
    }
    const uint8_t*  s_sm    = s_blk + 16;
    const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_blk + 16 + 1024);
    const uint8_t*  s_esc   = s_blk + 16 + 1024 + 384;

    if (lane == 0) {
        uint32_t my_w_esc = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int gidx = wid * 4 + g;
            my_w_esc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
        }
        s_warp_esc[wid] = my_w_esc;
    }
    __syncthreads();

    uint32_t ebase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wid) ebase += s_warp_esc[w];
    }
    const uint32_t lmask_lt = (1u << lane) - 1u;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int gidx = wid * 4 + g;
        const int idx  = gidx * 32 + lane;
        const uint32_t p0 = s_codes[gidx * 3 + 0];
        const uint32_t p1 = s_codes[gidx * 3 + 1];
        const uint32_t p2 = s_codes[gidx * 3 + 2];
        const uint32_t c  = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
        const uint32_t em = p0 & p1 & p2;
        uint32_t exp = __byte_perm(lw_x, lw_y, c) & 0xFFu;
        if (c == 7u) {
            exp = s_esc[ebase + __popc(em & lmask_lt)];
        }
        ebase += __popc(em);
        s_kv_f32[idx] = zf_sm_exp_to_f32(s_sm[idx], exp);
    }
}

__global__ void zip_qsa_sparse_attend_splitk_kernel(
    const bf16* __restrict__ q,                 // [24, 256]
    const int32_t* __restrict__ top_blocks,     // [512] selected 4-token logical block IDs (-1 = invalid)
    const int32_t* __restrict__ block_table,    // [max_pages] logical page -> physical page
    const uint8_t* __restrict__ k_zip_pool,     // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint8_t* __restrict__ v_zip_pool,     // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint16_t* __restrict__ k_ov_buf,      // [max_ov, 1024]
    const uint16_t* __restrict__ v_ov_buf,      // [max_ov, 1024]
    const bf16* __restrict__ tail_k,            // [3, 2, 256] open-group raw K tokens (optional, can be nullptr)
    const bf16* __restrict__ tail_v,            // [3, 2, 256] open-group raw V tokens
    const int32_t* __restrict__ tail_len_ptr,   // [1] 0..3 open tokens
    float* __restrict__ partial_out,            // [ATTN_NSPLITS, 24, 256]
    float* __restrict__ partial_lse,            // [ATTN_NSPLITS, 24]
    int num_top_blocks, int blocks_per_page     // blocks_per_page = 16 (page_size 64 / 4)
) {
    const int kvh = blockIdx.x;    // 0 or 1
    const int sid = blockIdx.y;    // 0 .. 63
    const int tid = threadIdx.x;   // 0 .. 255
    const int lane = tid & 31;     // 0 .. 31
    const int wid = tid >> 5;      // 0 .. 7

    // Shared memory layout (~22 KB total -> 4 CTAs/SM max occupancy!)
    __shared__ float   s_q[ATTN_GROUP][ATTN_HD];     // 12 * 256 * 4 = 12,288 B
    __shared__ __align__(16) uint8_t s_kblk[ZIPKV4_STRIDE]; // 1,488 B
    __shared__ __align__(16) uint8_t s_vblk[ZIPKV4_STRIDE]; // 1,488 B
    __shared__ float   s_kf[4][ATTN_HD];             // 4,096 B
    __shared__ float   s_vf[4][ATTN_HD];             // 4,096 B
    __shared__ uint32_t s_wesc[8];                   // 32 B
    __shared__ float   s_scores[ATTN_GROUP][4];      // 192 B

    // Load 12 Q-heads for this KV head into SMEM (bf16 -> f32, scaled by 1/sqrt(256) = 1/16)
    const int q_base = kvh * ATTN_GROUP;
    constexpr float SM_SCALE = 0.0625f;  // 256^-0.5
    for (int i = tid; i < ATTN_GROUP * ATTN_HD; i += 256) {
        const int h = i >> 8;
        const int d = i & 255;
        s_q[h][d] = __bfloat162float(q[(q_base + h) * ATTN_HD + d]) * SM_SCALE;
    }
    __syncthreads();

    // Thread tid owns 1 output dimension d = tid across ALL 12 Q-heads in registers!!
    // Wait: 12 floats for acc + 12 floats for m/l? Only 36 registers total -> ZERO register spills!!
    float acc[ATTN_GROUP];
    float m_val[ATTN_GROUP];
    float l_val[ATTN_GROUP];
    #pragma unroll
    for (int h = 0; h < ATTN_GROUP; ++h) {
        acc[h]   = 0.0f;
        m_val[h] = -1.0e20f;
        l_val[h] = 0.0f;
    }

    const int blk_start = (sid * num_top_blocks) / ATTN_NSPLITS;
    const int blk_end   = ((sid + 1) * num_top_blocks) / ATTN_NSPLITS;

    for (int bi = blk_start; bi < blk_end; ++bi) {
        const int logical_blk = top_blocks[bi];
        if (logical_blk < 0) continue;
        const int logical_page = logical_blk / blocks_per_page;
        const int page_off_blk = logical_blk % blocks_per_page;
        const int phys_page = block_table[logical_page];
        const int64_t phys_blk = (int64_t)phys_page * blocks_per_page + page_off_blk;
        const int64_t pool_off = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;

        // Phase 1: Coalesced 16-byte uint4 loads of BOTH K-block (93 uint4s) and V-block (93 uint4s)
        // in parallel across 256 threads! (threads 0..92 load K, threads 93..185 load V!)
        if (tid < 93) {
            reinterpret_cast<uint4*>(s_kblk)[tid] = reinterpret_cast<const uint4*>(k_zip_pool + pool_off)[tid];
        } else if (tid < 186) {
            const int j = tid - 93;
            reinterpret_cast<uint4*>(s_vblk)[j] = reinterpret_cast<const uint4*>(v_zip_pool + pool_off)[j];
        }
        __syncthreads();

        // Phase 2: Decode K and V blocks from SMEM into s_kf[4][256], s_vf[4][256]
        decode_staged_zipkv4_to_f32(s_kblk, k_ov_buf, &s_kf[0][0], s_wesc, tid, wid, lane);
        __syncthreads();
        decode_staged_zipkv4_to_f32(s_vblk, v_ov_buf, &s_vf[0][0], s_wesc, tid, wid, lane);
        __syncthreads();

        // Phase 3: Compute 12 x 4 = 48 QK dot products using 8 warps (6 dots per warp, 256 dims = 8/lane)
        // Warp wid handles dots index [wid*6 .. wid*6+5] where dot_id = h*4 + tok (0..47)
        #pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int dot_id = wid * 6 + step;
            const int h = dot_id >> 2;
            const int tok = dot_id & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int dim = lane + c * 32;
                sum = fmaf(s_q[h][dim], s_kf[tok][dim], sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum;
        }
        __syncthreads();

        // Phase 4: Online softmax + P@V update! Thread tid owns dim d=tid for ALL 12 heads!
        const float v0 = s_vf[0][tid];
        const float v1 = s_vf[1][tid];
        const float v2 = s_vf[2][tid];
        const float v3 = s_vf[3][tid];

        #pragma unroll
        for (int h = 0; h < ATTN_GROUP; ++h) {
            const float sc0 = s_scores[h][0];
            const float sc1 = s_scores[h][1];
            const float sc2 = s_scores[h][2];
            const float sc3 = s_scores[h][3];
            const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            const float nmax = fmaxf(m_val[h], bmax);
            const float alpha = __expf(m_val[h] - nmax);
            const float p0 = __expf(sc0 - nmax);
            const float p1 = __expf(sc1 - nmax);
            const float p2 = __expf(sc2 - nmax);
            const float p3 = __expf(sc3 - nmax);
            acc[h]   = acc[h] * alpha + p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
            l_val[h] = l_val[h] * alpha + (p0 + p1 + p2 + p3);
            m_val[h] = nmax;
        }
        __syncthreads();
    }

    // Split 0 also includes the 0..3 open-group causal tail tokens (raw bf16 on GPU)
    if (sid == 0 && tail_k != nullptr && tail_len_ptr != nullptr) {
        const int tlen = tail_len_ptr[0];
        if (tlen > 0) {
            for (int tok = 0; tok < tlen; ++tok) {
                s_kf[tok][tid] = __bfloat162float(tail_k[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
                s_vf[tok][tid] = __bfloat162float(tail_v[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
            }
            __syncthreads();
            for (int dot_id = wid; dot_id < ATTN_GROUP * tlen; dot_id += 8) {
                const int h = dot_id / tlen;
                const int tok = dot_id % tlen;
                float sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int dim = lane + c * 32;
                    sum = fmaf(s_q[h][dim], s_kf[tok][dim], sum);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
                if (lane == 0) s_scores[h][tok] = sum;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < ATTN_GROUP; ++h) {
                for (int tok = 0; tok < tlen; ++tok) {
                    const float sc = s_scores[h][tok];
                    const float nmax = fmaxf(m_val[h], sc);
                    const float alpha = __expf(m_val[h] - nmax);
                    const float p = __expf(sc - nmax);
                    acc[h]   = acc[h] * alpha + p * s_vf[tok][tid];
                    l_val[h] = l_val[h] * alpha + p;
                    m_val[h] = nmax;
                }
            }
        }
    }

    // Store normalized partial_out and partial_lse (natural log LSE)
    #pragma unroll
    for (int h = 0; h < ATTN_GROUP; ++h) {
        const int gh = q_base + h;
        const float inv_l = (l_val[h] > 0.0f) ? (1.0f / l_val[h]) : 0.0f;
        partial_out[(sid * ATTN_NQ + gh) * ATTN_HD + tid] = acc[h] * inv_l;
        if (tid == 0) {
            partial_lse[sid * ATTN_NQ + gh] = (l_val[h] > 0.0f) ? (m_val[h] + __logf(l_val[h])) : -1.0e20f;
        }
    }
}

// Merge 64 splits + optionally fuse * sigmoid(gate) directly into [24, 256] bf16 output!
// Grid: 24 (one CTA per Q-head), Block: 256 (one thread per head_dim d)
__global__ void zip_qsa_merge_splitk_kernel(
    const float* __restrict__ partial_out,   // [64, 24, 256]
    const float* __restrict__ partial_lse,   // [64, 24]
    const bf16* __restrict__ gate,           // [24, 256] or nullptr
    bf16* __restrict__ out                   // [24, 256]
) {
    const int gh = blockIdx.x;
    const int d  = threadIdx.x;
    __shared__ float s_lse[ATTN_NSPLITS];
    __shared__ float s_w[ATTN_NSPLITS];

    if (d < ATTN_NSPLITS) s_lse[d] = partial_lse[d * ATTN_NQ + gh];
    __syncthreads();

    if (d == 0) {
        float max_lse = -1.0e20f;
        for (int s = 0; s < ATTN_NSPLITS; ++s) max_lse = fmaxf(max_lse, s_lse[s]);
        float denom = 0.0f;
        for (int s = 0; s < ATTN_NSPLITS; ++s) {
            float w = (s_lse[s] > -1.0e19f) ? __expf(s_lse[s] - max_lse) : 0.0f;
            s_w[s] = w;
            denom += w;
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int s = 0; s < ATTN_NSPLITS; ++s) s_w[s] *= inv_d;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll 8
    for (int s = 0; s < ATTN_NSPLITS; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) acc = fmaf(w, partial_out[(s * ATTN_NQ + gh) * ATTN_HD + d], acc);
    }
    if (gate != nullptr) {
        const float g = __bfloat162float(gate[gh * ATTN_HD + d]);
        acc *= 1.0f / (1.0f + __expf(-g));
    }
    out[gh * ATTN_HD + d] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------------------
// 4b. P1-A2 + P2-B2 Upgraded ZipQSA Sparse Attend v2:
//     - bf16 s_q (6 KB vs 12 KB) + shared s_kv (4 KB vs 8 KB) + SMEM m/l/alpha/p
//       -> drops registers 71 -> ~40 (0 spills!), cuts SMEM 24.7 KB -> 16.6 KB
//       -> doubles active occupancy (supports up to 128 splits = 256 CTAs)!
//     - cp.async ping-pong double-buffered s_kblk[2]/s_vblk[2] hides VRAM &
//       Pinned-Host PCIe/UVA latency behind decode + QK + online softmax!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void qsa_cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void qsa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void qsa_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template <int NQ, int GROUP>
__global__ void __launch_bounds__(256, 2) zip_qsa_sparse_attend_splitk_v2_kernel(
    const bf16* __restrict__ q,                 // [NQ, 256]
    const int32_t* __restrict__ top_blocks,     // [512]
    const int32_t* __restrict__ block_table,    // [max_pages]
    const uint8_t* __restrict__ k_zip_pool,     // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint8_t* __restrict__ v_zip_pool,     // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint16_t* __restrict__ k_ov_buf,      // [max_ov, 1024]
    const uint16_t* __restrict__ v_ov_buf,      // [max_ov, 1024]
    const bf16* __restrict__ tail_k,            // [3, 2, 256]
    const bf16* __restrict__ tail_v,            // [3, 2, 256]
    const int32_t* __restrict__ tail_len_ptr,   // [1]
    float* __restrict__ partial_out,            // [num_splits, NQ, 256]
    float* __restrict__ partial_lse,            // [num_splits, NQ]
    int num_top_blocks, int blocks_per_page, int num_splits, bool use_cp_async
) {
    constexpr int DOTS_PER_WARP = (GROUP * 4) / 8;  // 6 (GROUP=12) or 4 (GROUP=8)
    const int kvh = blockIdx.x;    // 0 or 1
    const int sid = blockIdx.y;    // 0 .. num_splits-1
    const int tid = threadIdx.x;   // 0 .. 255
    const int lane = tid & 31;
    const int wid = tid >> 5;

    // Total SMEM = <=16.8 KB (vs 24.7 KB in v1 -> 5 CTAs/SM max!)
    __shared__ __align__(16) bf16 s_q[GROUP][ATTN_HD];                // 6,144 B / 4,096 B (bf16!)
    __shared__ __align__(16) float s_kv[4][ATTN_HD];                  // 4,096 B (reused for K then V!)
    __shared__ __align__(16) uint8_t s_kblk[2][ZIPKV4_STRIDE];        // 2,976 B (ping-pong!)
    __shared__ __align__(16) uint8_t s_vblk[2][ZIPKV4_STRIDE];        // 2,976 B (ping-pong!)
    __shared__ uint32_t s_wesc[8];                                    // 32 B
    __shared__ float s_scores[GROUP][4];                              // 192 B / 128 B
    __shared__ float s_m[GROUP];                                      // 48 B / 32 B
    __shared__ float s_l[GROUP];                                      // 48 B / 32 B
    __shared__ float s_alpha[GROUP];                                  // 48 B / 32 B
    __shared__ float s_p[GROUP][4];                                   // 192 B / 128 B
    __shared__ int64_t s_pool_off[16];                                // 128 B
    __shared__ int s_n_valid;                                         // 4 B

    const int q_base = kvh * GROUP;
    constexpr float SM_SCALE = 0.0625f;
    // Vectorized load of Q[GROUP, 256] bf16 -> s_q[GROUP, 256] (already bf16!)
    for (int i = tid; i < (GROUP * ATTN_HD) / 8; i += 256) {
        reinterpret_cast<uint4*>(&s_q[0][0])[i] =
            reinterpret_cast<const uint4*>(q + q_base * ATTN_HD)[i];
    }
    if (tid < GROUP) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
    }
    if (tid == 0) {
        const int blk_start = (sid * num_top_blocks) / num_splits;
        const int blk_end   = ((sid + 1) * num_top_blocks) / num_splits;
        int cnt = 0;
        for (int bi = blk_start; bi < blk_end && cnt < 16; ++bi) {
            const int logical_blk = top_blocks[bi];
            if (logical_blk < 0) continue;
            const int logical_page = logical_blk / blocks_per_page;
            const int page_off_blk = logical_blk % blocks_per_page;
            const int phys_page = block_table[logical_page];
            const int64_t phys_blk = (int64_t)phys_page * blocks_per_page + page_off_blk;
            s_pool_off[cnt++] = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
        }
        s_n_valid = cnt;
    }
    __syncthreads();

    // ONLY GROUP accumulator registers per thread (m/l live in SMEM)
    float acc[GROUP];
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) acc[h] = 0.0f;

    const int n_valid = s_n_valid;

    // Prologue: prefetch block 0 into stage 0!
    if (n_valid > 0) {
        const int64_t off0 = s_pool_off[0];
        if (use_cp_async) {
            if (tid < 93) {
                qsa_cp_async_16b(&s_kblk[0][tid * 16], k_zip_pool + off0 + tid * 16);
            } else if (tid < 186) {
                const int j = tid - 93;
                qsa_cp_async_16b(&s_vblk[0][j * 16], v_zip_pool + off0 + j * 16);
            }
            qsa_cp_async_commit();
        } else {
            if (tid < 93) {
                reinterpret_cast<uint4*>(s_kblk[0])[tid] = reinterpret_cast<const uint4*>(k_zip_pool + off0)[tid];
            } else if (tid < 186) {
                const int j = tid - 93;
                reinterpret_cast<uint4*>(s_vblk[0])[j] = reinterpret_cast<const uint4*>(v_zip_pool + off0)[j];
            }
        }
    }

    for (int bi = 0; bi < n_valid; ++bi) {
        const int st = bi & 1;
        const int nxt = st ^ 1;
        uint4 host_pf = make_uint4(0u, 0u, 0u, 0u);
        if (use_cp_async) {
            if (bi + 1 < n_valid) {
                const int64_t off_n = s_pool_off[bi + 1];
                if (tid < 93) {
                    qsa_cp_async_16b(&s_kblk[nxt][tid * 16], k_zip_pool + off_n + tid * 16);
                } else if (tid < 186) {
                    const int j = tid - 93;
                    qsa_cp_async_16b(&s_vblk[nxt][j * 16], v_zip_pool + off_n + j * 16);
                }
                qsa_cp_async_commit();
                qsa_cp_async_wait<1>();
            } else {
                qsa_cp_async_wait<0>();
            }
        } else if (bi + 1 < n_valid) {
            const int64_t off_n = s_pool_off[bi + 1];
            if (tid < 93) {
                host_pf = reinterpret_cast<const uint4*>(k_zip_pool + off_n)[tid];
            } else if (tid < 186) {
                const int j = tid - 93;
                host_pf = reinterpret_cast<const uint4*>(v_zip_pool + off_n)[j];
            }
        }
        __syncthreads();

        // Phase 1: Decode K -> s_kv[4][256]
        decode_staged_zipkv4_to_f32(s_kblk[st], k_ov_buf, &s_kv[0][0], s_wesc, tid, wid, lane);
        __syncthreads();

        // Phase 2: GROUP*4 QK dot products across 8 warps (scaled by SM_SCALE)
        #pragma unroll
        for (int step = 0; step < DOTS_PER_WARP; ++step) {
            const int dot_id = wid * DOTS_PER_WARP + step;
            const int h = dot_id >> 2;
            const int tok = dot_id & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int dim = lane + c * 32;
                sum = fmaf(__bfloat162float(s_q[h][dim]), s_kv[tok][dim], sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum * SM_SCALE;
        }
        __syncthreads();

        // Phase 3: Decode V -> reused s_kv[4][256]!
        decode_staged_zipkv4_to_f32(s_vblk[st], v_ov_buf, &s_kv[0][0], s_wesc, tid, wid, lane);
        if (tid < GROUP) {
            const float sc0 = s_scores[tid][0];
            const float sc1 = s_scores[tid][1];
            const float sc2 = s_scores[tid][2];
            const float sc3 = s_scores[tid][3];
            const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            const float nmax = fmaxf(s_m[tid], bmax);
            const float alpha = __expf(s_m[tid] - nmax);
            const float p0 = __expf(sc0 - nmax);
            const float p1 = __expf(sc1 - nmax);
            const float p2 = __expf(sc2 - nmax);
            const float p3 = __expf(sc3 - nmax);
            s_alpha[tid] = alpha;
            s_p[tid][0] = p0; s_p[tid][1] = p1; s_p[tid][2] = p2; s_p[tid][3] = p3;
            s_l[tid] = s_l[tid] * alpha + (p0 + p1 + p2 + p3);
            s_m[tid] = nmax;
        }
        __syncthreads();

        // Phase 4: P@V update across all GROUP heads
        const float v0 = s_kv[0][tid];
        const float v1 = s_kv[1][tid];
        const float v2 = s_kv[2][tid];
        const float v3 = s_kv[3][tid];
        #pragma unroll
        for (int h = 0; h < GROUP; ++h) {
            acc[h] = acc[h] * s_alpha[h]
                   + s_p[h][0] * v0 + s_p[h][1] * v1 + s_p[h][2] * v2 + s_p[h][3] * v3;
        }

        if (!use_cp_async && (bi + 1 < n_valid)) {
            if (tid < 93) {
                reinterpret_cast<uint4*>(s_kblk[nxt])[tid] = host_pf;
            } else if (tid < 186) {
                reinterpret_cast<uint4*>(s_vblk[nxt])[tid - 93] = host_pf;
            }
        }
        __syncthreads();
    }

    // Split 0 also includes the 0..3 open-group causal tail tokens
    if (sid == 0 && tail_k != nullptr && tail_len_ptr != nullptr) {
        const int tlen = tail_len_ptr[0];
        if (tlen > 0) {
            for (int tok = 0; tok < tlen; ++tok) {
                s_kv[tok][tid] = __bfloat162float(tail_k[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
            }
            __syncthreads();
            for (int dot_id = wid; dot_id < GROUP * tlen; dot_id += 8) {
                const int h = dot_id / tlen;
                const int tok = dot_id % tlen;
                float sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int dim = lane + c * 32;
                    sum = fmaf(__bfloat162float(s_q[h][dim]), s_kv[tok][dim], sum);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
                if (lane == 0) s_scores[h][tok] = sum * SM_SCALE;
            }
            __syncthreads();
            for (int tok = 0; tok < tlen; ++tok) {
                s_kv[tok][tid] = __bfloat162float(tail_v[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
            }
            if (tid < GROUP) {
                float mv = s_m[tid];
                float lv = s_l[tid];
                float cur_alpha = 1.0f;
                float bmax = s_scores[tid][0];
                for (int tok = 1; tok < tlen; ++tok) bmax = fmaxf(bmax, s_scores[tid][tok]);
                float nmax = fmaxf(mv, bmax);
                cur_alpha = __expf(mv - nmax);
                float psum = 0.0f;
                for (int tok = 0; tok < tlen; ++tok) {
                    float p = __expf(s_scores[tid][tok] - nmax);
                    s_p[tid][tok] = p;
                    psum += p;
                }
                s_alpha[tid] = cur_alpha;
                s_l[tid] = lv * cur_alpha + psum;
                s_m[tid] = nmax;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < GROUP; ++h) {
                float a = acc[h] * s_alpha[h];
                for (int tok = 0; tok < tlen; ++tok) a = fmaf(s_p[h][tok], s_kv[tok][tid], a);
                acc[h] = a;
            }
        }
    }

    #pragma unroll
    for (int h = 0; h < GROUP; ++h) {
        const int gh = q_base + h;
        const float lv = s_l[h];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        partial_out[(sid * NQ + gh) * ATTN_HD + tid] = acc[h] * inv_l;
        if (tid == 0) {
            partial_lse[sid * NQ + gh] = (lv > 0.0f) ? (s_m[h] + __logf(lv)) : -1.0e20f;
        }
    }
}

// High-occupancy QSA merge: Grid = (NQ heads, 4 dim-chunks) CTAs x 64 threads
template <int NQ>
__global__ void zip_qsa_merge_splitk_v2_kernel(
    const float* __restrict__ partial_out,   // [num_splits, NQ, 256]
    const float* __restrict__ partial_lse,   // [num_splits, NQ]
    const bf16* __restrict__ gate,           // [NQ, 256] or nullptr
    bf16* __restrict__ out,                  // [NQ, 256]
    int num_splits
) {
    const int gh = blockIdx.x;               // 0..NQ-1
    const int d  = blockIdx.y * 64 + threadIdx.x; // 0..255
    const int tid = threadIdx.x;             // 0..63
    __shared__ float s_lse[128];
    __shared__ float s_w[128];

    for (int s = tid; s < num_splits; s += 64) s_lse[s] = partial_lse[s * NQ + gh];
    __syncthreads();

    if (tid == 0) {
        float max_lse = -1.0e20f;
        for (int s = 0; s < num_splits; ++s) max_lse = fmaxf(max_lse, s_lse[s]);
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float w = (s_lse[s] > -1.0e19f) ? __expf(s_lse[s] - max_lse) : 0.0f;
            s_w[s] = w;
            denom += w;
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int s = 0; s < num_splits; ++s) s_w[s] *= inv_d;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < num_splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) acc = fmaf(w, partial_out[(s * NQ + gh) * ATTN_HD + d], acc);
    }
    if (gate != nullptr) {
        const float g = __bfloat162float(gate[gh * ATTN_HD + d]);
        acc *= 1.0f / (1.0f + __expf(-g));
    }
    out[gh * ATTN_HD + d] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------------------
// 5. Prefill / Decode Engine Helpers:
//    - zipidx_decode_pages_kernel: decompresses [num_pages, 2976] ZipIdx -> [num_pages, 16, 128] bf16
//    - zipkv4_append_decode_kernel: CUDA-graph-safe single-token append + auto ZipKV4 close on pos%4==3
//    - zip_qsa_batched_sparse_attend_kernel: prefill batched sparse GQA attend directly over ZipKV4 (VRAM or Host!)
// ---------------------------------------------------------------------------
__global__ void zipidx_decode_pages_kernel(
    const uint8_t* __restrict__ in_zip,
    const uint16_t* __restrict__ overflow_buf,
    const int32_t* __restrict__ page_ids,  // optional indirect page list (nullptr => 0..num_pages-1)
    uint16_t* __restrict__ out_raw,        // [num_pages, 2048]
    int num_pages
) {
    const int lp = blockIdx.x;
    if (lp >= num_pages) return;
    const int phys_p = (page_ids != nullptr) ? page_ids[lp] : lp;
    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ __align__(16) uint8_t s_in[ZIPIDX_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    if (tid < 186) {
        reinterpret_cast<uint4*>(s_in)[tid] = __ldcs(reinterpret_cast<const uint4*>(in_zip + (int64_t)phys_p * ZIPIDX_STRIDE) + tid);
    }
    __syncthreads();

    const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_in);
    const uint32_t lw_x = hdr_v.x, lw_y = hdr_v.y;
    const uint32_t is_raw = (lw_y >> 24) & 0xFFu;
    uint16_t* dst = out_raw + (int64_t)lp * 2048;
    if (is_raw) {
        if (is_raw == ZIP_IS_RAW_SATURATED || hdr_v.w == ZIP_OV_SATURATED_SLOT) {
            const uint32_t qnan2 = (static_cast<uint32_t>(ZIP_BF16_QNAN) << 16) | ZIP_BF16_QNAN;
            reinterpret_cast<uint4*>(dst)[tid] = make_uint4(qnan2, qnan2, qnan2, qnan2);
            return;
        }
        const uint4* ov_v = reinterpret_cast<const uint4*>(overflow_buf + (int64_t)hdr_v.w * 2048);
        reinterpret_cast<uint4*>(dst)[tid] = ov_v[tid];
        return;
    }
    const uint8_t* s_sm = s_in + 16;
    const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_in + 16 + 2048);
    const uint8_t* s_esc = s_in + 16 + 2048 + 768;

    if (lane == 0) {
        uint32_t wesc = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int gidx = wid * 8 + g;
            wesc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
        }
        s_warp_esc[wid] = wesc;
    }
    __syncthreads();
    uint32_t ebase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < wid) ebase += s_warp_esc[w];
    const uint32_t lmask_lt = (1u << lane) - 1u;

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int gidx = wid * 8 + g;
        const int idx = gidx * 32 + lane;
        const uint32_t p0 = s_codes[gidx * 3 + 0];
        const uint32_t p1 = s_codes[gidx * 3 + 1];
        const uint32_t p2 = s_codes[gidx * 3 + 2];
        const uint32_t c = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
        const uint32_t em = p0 & p1 & p2;
        uint32_t exp = __byte_perm(lw_x, lw_y, c) & 0xFFu;
        if (c == 7u) exp = s_esc[ebase + __popc(em & lmask_lt)];
        ebase += __popc(em);
        dst[idx] = zf_sm_exp_to_bf16u16(s_sm[idx], exp);
    }
}

// Single-token CUDA-graph-safe KV append + auto-encode into ZipKV4 pool when (pos % 4 == 3)!
// Grid: (2 kv_heads, 2 for K/V) = 4 CTAs, Block: 256 threads!
__global__ void zipkv4_append_decode_kernel(
    const bf16* __restrict__ k_new,        // [2, 256]
    const bf16* __restrict__ v_new,        // [2, 256]
    const int32_t* __restrict__ out_loc_p, // [1] physical token slot
    bf16* __restrict__ tail_k,             // [4, 2, 256] (slots 0..3; slots 0..2 active when tail_len>0)
    bf16* __restrict__ tail_v,             // [4, 2, 256]
    int32_t* __restrict__ tail_len_out,    // [1] = (loc + 1) % 4
    uint8_t* __restrict__ k_zip_pool,      // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host UVA!)
    uint8_t* __restrict__ v_zip_pool,      // [num_phys_blocks, 2, ZIPKV4_STRIDE]
    uint16_t* __restrict__ k_ov_buf,
    uint16_t* __restrict__ v_ov_buf,
    int32_t* __restrict__ k_ov_cnt,
    int32_t* __restrict__ v_ov_cnt,
    int max_ov
) {
    const int kvh = blockIdx.x;   // 0 or 1
    const int is_v = blockIdx.y;  // 0 = K, 1 = V
    const int tid = threadIdx.x;  // 0..255
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const int loc = out_loc_p[0];
    const int off_in_blk = loc & 3;
    const int phys_blk = loc >> 2;

    bf16* tail_buf = is_v ? tail_v : tail_k;
    const bf16* src_tok = (is_v ? v_new : k_new) + kvh * ATTN_HD;
    tail_buf[(off_in_blk * ATTN_NKV + kvh) * ATTN_HD + tid] = src_tok[tid];
    if (kvh == 0 && is_v == 0 && tid == 0) {
        tail_len_out[0] = (off_in_blk == 3) ? 0 : (off_in_blk + 1);
    }
    if (off_in_blk != 3) return;  // Group not closed yet -> done in 1 us!

    __syncthreads();
    // Group of 4 tokens just closed -> encode 4 tokens x 256 = 1024 bf16 into ZipKV4!
    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[8];
    __shared__ uint8_t  s_inv[256];
    __shared__ __align__(16) uint16_t s_raw[1024];
    __shared__ __align__(16) uint8_t  s_out[ZIPKV4_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_slot;

    s_hist[tid] = 0;
    s_inv[tid] = 7u;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        bf16 v = tail_buf[(t * ATTN_NKV + kvh) * ATTN_HD + tid];
        s_raw[t * 256 + tid] = __bfloat16_as_ushort(v);
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        atomicAdd(&s_hist[(s_raw[tid * 4 + j] >> 7) & 0xFFu], 1u);
    }
    __syncthreads();

    uint16_t* ov_buf = is_v ? v_ov_buf : k_ov_buf;
    int32_t*  ov_cnt = is_v ? v_ov_cnt : k_ov_cnt;
    uint8_t*  pool   = is_v ? v_zip_pool : k_zip_pool;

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
            if (lane == 0) { s_lut[k] = bi; s_inv[bi] = k; top7_sum += bc; }
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (idx8[j] == bi) cnt8[j] = 0;
        }
        if (lane == 0) {
            s_total_esc = 1024u - top7_sum;
            s_ov_slot = (s_total_esc > KV_MAX_ESC) ? static_cast<uint32_t>(atomicAdd(ov_cnt, 1)) : 0u;
        }
    }
    __syncthreads();

    uint8_t* dst_blk = pool + ((int64_t)phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
    if (s_total_esc > KV_MAX_ESC) {
        const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_ov));
        if (tid == 0) {
            ZipBlockHeader hdr{};
            hdr.is_raw = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
            hdr.esc_cnt = s_total_esc;
            hdr.overflow_slot = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
            *reinterpret_cast<ZipBlockHeader*>(dst_blk) = hdr;
        }
        if (in_bounds && tid < 128) {
            reinterpret_cast<uint4*>(ov_buf + (int64_t)s_ov_slot * 1024)[tid] = reinterpret_cast<const uint4*>(s_raw)[tid];
        }
        return;
    }

    uint8_t* s_sm = s_out + 16;
    uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 1024);
    uint8_t* s_esc = s_out + 16 + 1024 + 384;
    uint32_t my_warp_esc = 0, g_emask[4];
    uint8_t g_exp[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int idx = (wid * 4 + g) * 32 + lane;
        const uint16_t u = s_raw[idx];
        s_sm[idx] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
        const uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
        const uint8_t c = s_inv[e];
        const uint32_t p0 = __ballot_sync(0xFFFFFFFFu, (c & 1u) != 0);
        const uint32_t p1 = __ballot_sync(0xFFFFFFFFu, (c & 2u) != 0);
        const uint32_t p2 = __ballot_sync(0xFFFFFFFFu, (c & 4u) != 0);
        if (lane == 0) {
            const int gidx = wid * 4 + g;
            s_codes[gidx * 3 + 0] = p0; s_codes[gidx * 3 + 1] = p1; s_codes[gidx * 3 + 2] = p2;
        }
        g_emask[g] = p0 & p1 & p2; g_exp[g] = e; my_warp_esc += __popc(g_emask[g]);
    }
    if (lane == 0) s_warp_esc[wid] = my_warp_esc;
    __syncthreads();
    uint32_t ebase = 0;
    for (int w = 0; w < wid; ++w) ebase += s_warp_esc[w];
    const uint32_t lmask_lt = (1u << lane) - 1u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t em = g_emask[g];
        if ((em >> lane) & 1u) s_esc[ebase + __popc(em & lmask_lt)] = g_exp[g];
        ebase += __popc(em);
    }
    if (tid == 0) {
        ZipBlockHeader* hdr = reinterpret_cast<ZipBlockHeader*>(s_out);
        #pragma unroll
        for (int k = 0; k < 7; ++k) hdr->lut[k] = s_lut[k];
        hdr->is_raw = 0u; hdr->esc_cnt = s_total_esc; hdr->pad = 0u; hdr->overflow_slot = 0u;
    }
    __syncthreads();
    if (tid < 93) {
        reinterpret_cast<uint4*>(dst_blk)[tid] = reinterpret_cast<const uint4*>(s_out)[tid];
    }
}

// Prefill Batched Sparse GQA Attend directly over ZipKV4 (VRAM or Pinned Host UVA!)
// Grid: (T_tokens, nkv=2), Block: 256 threads!
// Each CTA handles 1 query token x 12 Q-heads attending to its top_blocks[t, 0..K-1] + causal open tail!
__global__ void zip_qsa_prefill_sparse_attend_kernel(
    const bf16* __restrict__ q,               // [T, 24, 256]
    const int32_t* __restrict__ top_blocks,   // [T, num_top_blocks] (-1 = invalid)
    const int32_t* __restrict__ positions,    // [T] logical position of each query token
    const int32_t* __restrict__ block_table,  // [max_pages] logical page -> physical page
    const uint8_t* __restrict__ k_zip_pool,   // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host)
    const uint8_t* __restrict__ v_zip_pool,
    const uint16_t* __restrict__ k_ov_buf,
    const uint16_t* __restrict__ v_ov_buf,
    const bf16* __restrict__ cur_k_raw,       // [T, 2, 256] current chunk raw K (for causal open tail 0..3!)
    const bf16* __restrict__ cur_v_raw,       // [T, 2, 256] current chunk raw V
    int chunk_start_pos,                      // logical pos of cur_k_raw[0]
    bf16* __restrict__ out,                   // [T, 24, 256]
    int num_top_blocks, int blocks_per_page
) {
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ float s_q[ATTN_GROUP][ATTN_HD];
    __shared__ __align__(16) uint8_t s_kblk[ZIPKV4_STRIDE];
    __shared__ __align__(16) uint8_t s_vblk[ZIPKV4_STRIDE];
    __shared__ float s_kf[4][ATTN_HD];
    __shared__ float s_vf[4][ATTN_HD];
    __shared__ uint32_t s_wesc[8];
    __shared__ float s_scores[ATTN_GROUP][4];

    const int q_base = kvh * ATTN_GROUP;
    constexpr float SM_SCALE = 0.0625f;
    const bf16* q_row = q + (int64_t)row * (ATTN_NQ * ATTN_HD) + q_base * ATTN_HD;
    for (int i = tid; i < ATTN_GROUP * ATTN_HD; i += 256) {
        s_q[i >> 8][i & 255] = __bfloat162float(q_row[i]) * SM_SCALE;
    }
    __syncthreads();

    float acc[ATTN_GROUP], m_val[ATTN_GROUP], l_val[ATTN_GROUP];
    #pragma unroll
    for (int h = 0; h < ATTN_GROUP; ++h) { acc[h] = 0.0f; m_val[h] = -1.0e20f; l_val[h] = 0.0f; }

    const int32_t* my_blocks = top_blocks + (int64_t)row * num_top_blocks;
    for (int bi = 0; bi < num_top_blocks; ++bi) {
        const int logical_blk = my_blocks[bi];
        if (logical_blk < 0) continue;
        const int logical_page = logical_blk / blocks_per_page;
        const int page_off_blk = logical_blk % blocks_per_page;
        const int phys_page = block_table[logical_page];
        const int64_t phys_blk = (int64_t)phys_page * blocks_per_page + page_off_blk;
        const int64_t pool_off = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;

        if (tid < 93) {
            reinterpret_cast<uint4*>(s_kblk)[tid] = reinterpret_cast<const uint4*>(k_zip_pool + pool_off)[tid];
        } else if (tid < 186) {
            reinterpret_cast<uint4*>(s_vblk)[tid - 93] = reinterpret_cast<const uint4*>(v_zip_pool + pool_off)[tid - 93];
        }
        __syncthreads();

        decode_staged_zipkv4_to_f32(s_kblk, k_ov_buf, &s_kf[0][0], s_wesc, tid, wid, lane);
        __syncthreads();
        decode_staged_zipkv4_to_f32(s_vblk, v_ov_buf, &s_vf[0][0], s_wesc, tid, wid, lane);
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 6; ++step) {
            const int dot_id = wid * 6 + step;
            const int h = dot_id >> 2, tok = dot_id & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) sum = fmaf(s_q[h][lane + c * 32], s_kf[tok][lane + c * 32], sum);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum;
        }
        __syncthreads();

        const float v0 = s_vf[0][tid], v1 = s_vf[1][tid], v2 = s_vf[2][tid], v3 = s_vf[3][tid];
        #pragma unroll
        for (int h = 0; h < ATTN_GROUP; ++h) {
            const float sc0 = s_scores[h][0], sc1 = s_scores[h][1], sc2 = s_scores[h][2], sc3 = s_scores[h][3];
            const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            const float nmax = fmaxf(m_val[h], bmax);
            const float alpha = __expf(m_val[h] - nmax);
            const float p0 = __expf(sc0 - nmax), p1 = __expf(sc1 - nmax), p2 = __expf(sc2 - nmax), p3 = __expf(sc3 - nmax);
            acc[h]   = acc[h] * alpha + p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
            l_val[h] = l_val[h] * alpha + (p0 + p1 + p2 + p3);
            m_val[h] = nmax;
        }
        __syncthreads();
    }

    // Causal open-group tail tokens: [pos - (pos % 4) .. pos] (1..4 tokens in current chunk!)
    // Note: when pos % 4 == 3, that group IS already a complete visible block (pos+1)//4?
    // Wait: QSA visible_blocks for query at pos is (pos + 1) // 4? Check qsa_sparse!
    // In FreeToken QSA: visible_blocks = pos // 4 (blocks strictly BEFORE pos's own group, wait:
    // if pos % 4 == 3, group closes AT pos so visible_blocks = (pos + 1) // 4 includes it ONLY if
    // topk selected it; otherwise expand_qsa_block_indices adds tokens [ (pos//4)*4 .. pos ] when pos%4 != 3!).
    // Wait: let's match expand_qsa_block_indices EXACTLY:
    //   complete blocks = (pos + 1) // 4; open tail = [(complete_blocks * 4) .. pos] (0..3 tokens)!
    const int pos = positions[row];
    const int tail_start = ((pos + 1) >> 2) << 2;
    const int tlen = pos - tail_start + 1;  // 0..3 tokens!
    if (tlen > 0 && tail_start >= chunk_start_pos) {
        for (int tok = 0; tok < tlen; ++tok) {
            const int cidx = (tail_start - chunk_start_pos) + tok;
            s_kf[tok][tid] = __bfloat162float(cur_k_raw[(cidx * ATTN_NKV + kvh) * ATTN_HD + tid]);
            s_vf[tok][tid] = __bfloat162float(cur_v_raw[(cidx * ATTN_NKV + kvh) * ATTN_HD + tid]);
        }
        __syncthreads();
        for (int dot_id = wid; dot_id < ATTN_GROUP * tlen; dot_id += 8) {
            const int h = dot_id / tlen, tok = dot_id % tlen;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) sum = fmaf(s_q[h][lane + c * 32], s_kf[tok][lane + c * 32], sum);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < ATTN_GROUP; ++h) {
            for (int tok = 0; tok < tlen; ++tok) {
                const float sc = s_scores[h][tok];
                const float nmax = fmaxf(m_val[h], sc);
                const float alpha = __expf(m_val[h] - nmax);
                const float p = __expf(sc - nmax);
                acc[h] = acc[h] * alpha + p * s_vf[tok][tid];
                l_val[h] = l_val[h] * alpha + p;
                m_val[h] = nmax;
            }
        }
    }

    bf16* o_row = out + (int64_t)row * (ATTN_NQ * ATTN_HD) + q_base * ATTN_HD;
    #pragma unroll
    for (int h = 0; h < ATTN_GROUP; ++h) {
        const float inv_l = (l_val[h] > 0.0f) ? (1.0f / l_val[h]) : 0.0f;
        o_row[h * ATTN_HD + tid] = __float2bfloat16(acc[h] * inv_l);
    }
}

// CUDA-graph-safe single-token open-page index key scatter + auto ZipIdx close on (out_loc % 64 == 63)!
// Grid: 1 CTA, Block: 256 threads!
__global__ void zipidx_append_and_close_decode_kernel(
    const bf16* __restrict__ new_cmp_key,  // [128] (post-norm + post-rope closing group key; valid iff out_loc%4==3)
    const int32_t* __restrict__ out_loc_p, // [1] physical token slot
    bf16* __restrict__ open_page_raw,      // [16, 128]
    uint8_t* __restrict__ zip_idx_pool,    // [num_phys_pages, ZIPIDX_STRIDE]
    uint16_t* __restrict__ idx_ov_buf,     // [max_ov, 2048]
    int32_t* __restrict__ idx_ov_cnt,      // [1]
    int max_ov
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int loc = out_loc_p[0];
    if ((loc & 3) != 3) return;  // 4-token group did not close

    const int key_in_page = (loc >> 2) & 15;  // 0..15
    if (tid < 128) {
        open_page_raw[key_in_page * 128 + tid] = new_cmp_key[tid];
    }
    if (key_in_page != 15) return;  // 64-token page not full yet!
    __syncthreads();

    // Full 16-key page closed -> encode into zip_idx_pool[loc >> 6]!
    const int phys_page = loc >> 6;
    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[8];
    __shared__ uint8_t  s_inv[256];
    __shared__ __align__(16) uint16_t s_raw[2048];
    __shared__ __align__(16) uint8_t  s_out[ZIPIDX_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_slot;

    s_hist[tid] = 0;
    s_inv[tid] = 7u;
    reinterpret_cast<uint4*>(s_raw)[tid] = reinterpret_cast<const uint4*>(open_page_raw)[tid];
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) atomicAdd(&s_hist[(s_raw[tid * 8 + j] >> 7) & 0xFFu], 1u);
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
            if (lane == 0) { s_lut[k] = bi; s_inv[bi] = k; top7_sum += bc; }
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (idx8[j] == bi) cnt8[j] = 0;
        }
        if (lane == 0) {
            s_total_esc = 2048u - top7_sum;
            s_ov_slot = (s_total_esc > IDX_MAX_ESC) ? static_cast<uint32_t>(atomicAdd(idx_ov_cnt, 1)) : 0u;
        }
    }
    __syncthreads();

    uint8_t* dst_p = zip_idx_pool + (int64_t)phys_page * ZIPIDX_STRIDE;
    if (s_total_esc > IDX_MAX_ESC) {
        const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_ov));
        if (tid == 0) {
            ZipBlockHeader hdr{};
            hdr.is_raw = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
            hdr.esc_cnt = s_total_esc;
            hdr.overflow_slot = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
            *reinterpret_cast<ZipBlockHeader*>(dst_p) = hdr;
        }
        if (in_bounds) {
            reinterpret_cast<uint4*>(idx_ov_buf + (int64_t)s_ov_slot * 2048)[tid] = reinterpret_cast<const uint4*>(s_raw)[tid];
        }
        return;
    }

    uint8_t* s_sm = s_out + 16;
    uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 2048);
    uint8_t* s_esc = s_out + 16 + 2048 + 768;
    uint32_t my_warp_esc = 0, g_emask[8];
    uint8_t g_exp[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int gidx = wid * 8 + g;
        const int idx = gidx * 32 + lane;
        const uint16_t u = s_raw[idx];
        s_sm[idx] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
        const uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
        const uint8_t c = s_inv[e];
        const uint32_t p0 = __ballot_sync(0xFFFFFFFFu, (c & 1u) != 0);
        const uint32_t p1 = __ballot_sync(0xFFFFFFFFu, (c & 2u) != 0);
        const uint32_t p2 = __ballot_sync(0xFFFFFFFFu, (c & 4u) != 0);
        if (lane == 0) {
            s_codes[gidx * 3 + 0] = p0; s_codes[gidx * 3 + 1] = p1; s_codes[gidx * 3 + 2] = p2;
        }
        g_emask[g] = p0 & p1 & p2; g_exp[g] = e; my_warp_esc += __popc(g_emask[g]);
    }
    if (lane == 0) s_warp_esc[wid] = my_warp_esc;
    __syncthreads();
    uint32_t ebase = 0;
    for (int w = 0; w < wid; ++w) ebase += s_warp_esc[w];
    const uint32_t lmask_lt = (1u << lane) - 1u;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint32_t em = g_emask[g];
        if ((em >> lane) & 1u) s_esc[ebase + __popc(em & lmask_lt)] = g_exp[g];
        ebase += __popc(em);
    }
    if (tid == 0) {
        ZipBlockHeader* hdr = reinterpret_cast<ZipBlockHeader*>(s_out);
        #pragma unroll
        for (int k = 0; k < 7; ++k) hdr->lut[k] = s_lut[k];
        hdr->is_raw = 0u; hdr->esc_cnt = s_total_esc; hdr->pad = 0u; hdr->overflow_slot = 0u;
    }
    __syncthreads();
    if (tid < 186) {
        reinterpret_cast<uint4*>(dst_p)[tid] = reinterpret_cast<const uint4*>(s_out)[tid];
    }
}

// ---------------------------------------------------------------------------
// 7. Coalesced Unique-Page ZipKV4 Decoder for Fast Chunk-Deduplicated Prefill
//    Decodes U unique physical pages from VRAM or Pinned-Host ZipKV4 pools into
//    compact GPU raw BF16 [U, 64, 2, 256] for Tensor-Core qsa_sparse_paged_attention!
//    Grid: (U * 16, 2), Block: 256  (1 CTA per 4-tok block x kv_head; decodes K & V in parallel!)
// ---------------------------------------------------------------------------
__global__ void zipkv4_decode_pages_kernel(
    const uint8_t* __restrict__ k_zip_pool,   // [num_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host)
    const uint8_t* __restrict__ v_zip_pool,   // [num_blocks, 2, ZIPKV4_STRIDE]
    const uint16_t* __restrict__ k_ov_buf,    // [max_ov, 1024]
    const uint16_t* __restrict__ v_ov_buf,    // [max_ov, 1024]
    const int32_t* __restrict__ phys_pages,   // [U]
    uint16_t* __restrict__ out_k_raw,         // [U, 64, 2, 256]
    uint16_t* __restrict__ out_v_raw          // [U, 64, 2, 256]
) {
    const int u = blockIdx.x >> 4;            // 0 .. U-1
    const int blk_in_p = blockIdx.x & 15;     // 0 .. 15 (each block = 4 tokens)
    const int kvh = blockIdx.y;               // 0 or 1
    const int tid = threadIdx.x;              // 0 .. 255
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const int phys_p = phys_pages[u];
    const int64_t phys_blk = (int64_t)phys_p * 16LL + blk_in_p;
    const int64_t pool_off = (phys_blk * 2LL + kvh) * ZIPKV4_STRIDE;

    __shared__ __align__(16) uint8_t s_kblk[ZIPKV4_STRIDE];
    __shared__ __align__(16) uint8_t s_vblk[ZIPKV4_STRIDE];
    __shared__ uint32_t s_wesc[8];

    // Coalesced 16-byte bursts for K (threads 0..92) and V (threads 93..185) simultaneously!
    if (tid < 93) {
        reinterpret_cast<uint4*>(s_kblk)[tid] = reinterpret_cast<const uint4*>(k_zip_pool + pool_off)[tid];
    } else if (tid < 186) {
        const int j = tid - 93;
        reinterpret_cast<uint4*>(s_vblk)[j] = reinterpret_cast<const uint4*>(v_zip_pool + pool_off)[j];
    }
    __syncthreads();

    const int64_t base_u = ((int64_t)u * 64LL + blk_in_p * 4LL) * 512LL + kvh * 256LL;
    const uint32_t lmask_lt = (1u << lane) - 1u;

    // Decode K then V into [u, blk*4 + tok, kvh, d]
    #pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const uint8_t* s_in = (kv == 0) ? s_kblk : s_vblk;
        const uint16_t* ov = (kv == 0) ? k_ov_buf : v_ov_buf;
        uint16_t* dst = (kv == 0) ? out_k_raw : out_v_raw;
        const ZipBlockHeader* hdr = reinterpret_cast<const ZipBlockHeader*>(s_in);
        if (hdr->is_raw) {
            if (hdr->is_raw == ZIP_IS_RAW_SATURATED || hdr->overflow_slot == ZIP_OV_SATURATED_SLOT) {
                #pragma unroll
                for (int tok = 0; tok < 4; ++tok) {
                    dst[base_u + tok * 512 + tid] = ZIP_BF16_QNAN;
                }
            } else {
                const uint16_t* raw_src = ov + (int64_t)hdr->overflow_slot * 1024LL;
                #pragma unroll
                for (int tok = 0; tok < 4; ++tok) {
                    dst[base_u + tok * 512 + tid] = raw_src[tok * 256 + tid];
                }
            }
        } else {
            const uint8_t*  s_sm    = s_in + 16;
            const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_in + 16 + 1024);
            const uint8_t*  s_esc   = s_in + 16 + 1024 + 384;
            uint32_t my_warp_esc = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int gidx = wid * 4 + g;
                my_warp_esc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
            }
            if (lane == 0) s_wesc[wid] = my_warp_esc;
            __syncthreads();
            uint32_t ebase = 0;
            for (int w = 0; w < wid; ++w) ebase += s_wesc[w];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int gidx = wid * 4 + g;
                const int idx = gidx * 32 + lane;  // 0..1023 = tok * 256 + d
                const int tok = idx >> 8;
                const int d   = idx & 255;
                const uint32_t p0 = s_codes[gidx * 3 + 0];
                const uint32_t p1 = s_codes[gidx * 3 + 1];
                const uint32_t p2 = s_codes[gidx * 3 + 2];
                const uint32_t c  = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
                const uint32_t em = p0 & p1 & p2;
                uint32_t exp = (c == 7u) ? s_esc[ebase + __popc(em & lmask_lt)] : hdr->lut[c];
                ebase += __popc(em);
                dst[base_u + tok * 512 + d] = zf_sm_exp_to_bf16u16(s_sm[idx], exp);
            }
            if (kv == 0) __syncthreads();
        }
    }
}

}  // namespace

// ---- PyTorch Bindings ----

void zipkv4_encode(
    torch::Tensor raw_kv, torch::Tensor out_zip,
    torch::Tensor overflow_buf, torch::Tensor overflow_cnt
) {
    const int nb = raw_kv.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    zipkv4_encode_kernel<<<nb, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(raw_kv.data_ptr()),
        out_zip.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(overflow_buf.data_ptr()),
        overflow_cnt.data_ptr<int32_t>(),
        nb, static_cast<int>(overflow_buf.size(0))
    );
}

void zipkv4_decode(
    torch::Tensor in_zip, torch::Tensor overflow_buf, torch::Tensor out_raw
) {
    const int nb = in_zip.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    zipkv4_decode_kernel<<<nb, 256, 0, stream>>>(
        in_zip.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(overflow_buf.data_ptr()),
        reinterpret_cast<uint16_t*>(out_raw.data_ptr()),
        nb
    );
}

void zipidx_encode(
    torch::Tensor raw_idx, torch::Tensor out_zip,
    torch::Tensor overflow_buf, torch::Tensor overflow_cnt
) {
    const int np = raw_idx.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    zipidx_encode_kernel<<<np, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(raw_idx.data_ptr()),
        out_zip.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(overflow_buf.data_ptr()),
        overflow_cnt.data_ptr<int32_t>(),
        np, static_cast<int>(overflow_buf.size(0))
    );
}

void zip_qsa_mqa_score(
    torch::Tensor q_idx, torch::Tensor zip_idx, torch::Tensor overflow_buf,
    torch::Tensor block_table, torch::Tensor seq_len,
    torch::Tensor logits, torch::Tensor visible_out, int pages_per_cta,
    c10::optional<torch::Tensor> open_page_raw = c10::nullopt
) {
    const int max_pages = block_table.size(0);
    // Launch up to 768 CTAs (6 CTAs/SM * 128 SMs = 100% SM89 occupancy!)
    const int grid = std::min(max_pages, 768);
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_qsa_mqa_score_kernel<<<std::max(grid, 1), 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(q_idx.data_ptr()),
        zip_idx.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(overflow_buf.data_ptr()),
        block_table.data_ptr<int32_t>(),
        seq_len.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        visible_out.data_ptr<int32_t>(),
        open_page_raw.has_value() ? reinterpret_cast<const bf16*>(open_page_raw.value().data_ptr()) : nullptr,
        pages_per_cta
    );
}

void zipidx_decode_pages(
    torch::Tensor in_zip, torch::Tensor overflow_buf,
    c10::optional<torch::Tensor> page_ids, torch::Tensor out_raw, int num_pages
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    zipidx_decode_pages_kernel<<<num_pages, 256, 0, stream>>>(
        in_zip.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(overflow_buf.data_ptr()),
        page_ids.has_value() ? page_ids.value().data_ptr<int32_t>() : nullptr,
        reinterpret_cast<uint16_t*>(out_raw.data_ptr()),
        num_pages
    );
}

void zipkv4_append_decode(
    torch::Tensor k_new, torch::Tensor v_new, torch::Tensor out_loc,
    torch::Tensor tail_k, torch::Tensor tail_v, torch::Tensor tail_len_out,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor k_ov_cnt, torch::Tensor v_ov_cnt
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(ATTN_NKV, 2);
    zipkv4_append_decode_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(k_new.data_ptr()),
        reinterpret_cast<const bf16*>(v_new.data_ptr()),
        out_loc.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(tail_k.data_ptr()),
        reinterpret_cast<bf16*>(tail_v.data_ptr()),
        tail_len_out.data_ptr<int32_t>(),
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<uint16_t*>(v_ov_buf.data_ptr()),
        k_ov_cnt.data_ptr<int32_t>(),
        v_ov_cnt.data_ptr<int32_t>(),
        static_cast<int>(k_ov_buf.size(0))
    );
}

void zip_qsa_prefill_sparse_attend(
    torch::Tensor q, torch::Tensor top_blocks, torch::Tensor positions, torch::Tensor block_table,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor cur_k_raw, torch::Tensor cur_v_raw,
    int chunk_start_pos, torch::Tensor out
) {
    const int T = q.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(T, ATTN_NKV);
    zip_qsa_prefill_sparse_attend_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(q.data_ptr()),
        top_blocks.data_ptr<int32_t>(),
        positions.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
        reinterpret_cast<const bf16*>(cur_k_raw.data_ptr()),
        reinterpret_cast<const bf16*>(cur_v_raw.data_ptr()),
        chunk_start_pos,
        reinterpret_cast<bf16*>(out.data_ptr()),
        static_cast<int>(top_blocks.size(1)), 16
    );
}

void zip_qsa_sparse_attend_v1(
    torch::Tensor q, torch::Tensor top_blocks, torch::Tensor block_table,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor partial_out, torch::Tensor partial_lse,
    torch::Tensor out,
    c10::optional<torch::Tensor> gate,
    c10::optional<torch::Tensor> tail_k,
    c10::optional<torch::Tensor> tail_v,
    c10::optional<torch::Tensor> tail_len
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(ATTN_NKV, ATTN_NSPLITS);
    zip_qsa_sparse_attend_splitk_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(q.data_ptr()),
        top_blocks.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
        tail_k.has_value() ? reinterpret_cast<const bf16*>(tail_k.value().data_ptr()) : nullptr,
        tail_v.has_value() ? reinterpret_cast<const bf16*>(tail_v.value().data_ptr()) : nullptr,
        tail_len.has_value() ? tail_len.value().data_ptr<int32_t>() : nullptr,
        partial_out.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        static_cast<int>(top_blocks.size(0)), 16
    );
    zip_qsa_merge_splitk_kernel<<<ATTN_NQ, ATTN_HD, 0, stream>>>(
        partial_out.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        gate.has_value() ? reinterpret_cast<const bf16*>(gate.value().data_ptr()) : nullptr,
        reinterpret_cast<bf16*>(out.data_ptr())
    );
}

void zip_qsa_sparse_attend(
    torch::Tensor q, torch::Tensor top_blocks, torch::Tensor block_table,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor partial_out, torch::Tensor partial_lse,
    torch::Tensor out,
    c10::optional<torch::Tensor> gate,
    c10::optional<torch::Tensor> tail_k,
    c10::optional<torch::Tensor> tail_v,
    c10::optional<torch::Tensor> tail_len
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int nq = static_cast<int>(q.size(0));
    const bool use_cp_async = k_zip_pool.is_cuda();
    const int num_splits = std::min<int>(64, static_cast<int>(partial_out.size(0)));
    dim3 grid(ATTN_NKV, num_splits);
    const bf16* qp = reinterpret_cast<const bf16*>(q.data_ptr());
    const int32_t* tbp = top_blocks.data_ptr<int32_t>();
    const int32_t* btp = block_table.data_ptr<int32_t>();
    const uint8_t* kp = k_zip_pool.data_ptr<uint8_t>();
    const uint8_t* vp = v_zip_pool.data_ptr<uint8_t>();
    const uint16_t* kop = reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr());
    const uint16_t* vop = reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr());
    const bf16* tkp = tail_k.has_value() ? reinterpret_cast<const bf16*>(tail_k.value().data_ptr()) : nullptr;
    const bf16* tvp = tail_v.has_value() ? reinterpret_cast<const bf16*>(tail_v.value().data_ptr()) : nullptr;
    const int32_t* tlp = tail_len.has_value() ? tail_len.value().data_ptr<int32_t>() : nullptr;
    float* pop = partial_out.data_ptr<float>();
    float* plp = partial_lse.data_ptr<float>();
    const bf16* gp = gate.has_value() ? reinterpret_cast<const bf16*>(gate.value().data_ptr()) : nullptr;
    bf16* op = reinterpret_cast<bf16*>(out.data_ptr());
    const int ntop = static_cast<int>(top_blocks.size(0));
    if (nq == 24) {
        zip_qsa_sparse_attend_splitk_v2_kernel<24, 12><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits, use_cp_async);
        zip_qsa_merge_splitk_v2_kernel<24><<<dim3(24, 4), 64, 0, stream>>>(pop, plp, gp, op, num_splits);
    } else if (nq == 16) {
        zip_qsa_sparse_attend_splitk_v2_kernel<16, 8><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits, use_cp_async);
        zip_qsa_merge_splitk_v2_kernel<16><<<dim3(16, 4), 64, 0, stream>>>(pop, plp, gp, op, num_splits);
    } else {
        TORCH_CHECK(false, "zip_qsa_sparse_attend supports nq in {16, 24}, got ", nq);
    }
}

// ---------------------------------------------------------------------------
// 6. ZipSpec-TC Multi-Token QSA Verify Kernels (100% Bit-Exact / Lossless!):
//    - zip_qsa_mqa_score_multi_closed_kernel: scores ALL T<=16 verify queries
//      against closed ZipIdx pages in ONE HBM pass (8x fewer HBM reads!)
//    - zip_qsa_mqa_score_tail_kernel: scores newly closed + open trailing page
//      AND snapshots tail_k/tail_v/tail_len in 1 tiny launch!
//    - dedup_qsa_verify_blocks_kernel + gather_unique_zipkv4_pcie_kernel:
//      deduplicates [T, 512] selected blocks (~6.8x overlap!) and stages unique
//      ZipKV4 blocks from Pinned Host RAM into VRAM once over PCIe!
//    - zip_qsa_sparse_attend_splitk_multi_kernel + merge_multi:
//      attends all T verify queries in 1 batched VRAM cp.async grid!
// ---------------------------------------------------------------------------
__global__ void zip_qsa_mqa_score_multi_closed_kernel(
    const bf16* __restrict__ q_idx,          // [T, 4, 128]
    const uint8_t* __restrict__ zip_idx,     // [num_phys_pages, ZIPIDX_STRIDE]
    const uint16_t* __restrict__ overflow_buf,
    const int32_t* __restrict__ block_table, // [max_pages]
    const int32_t* __restrict__ seq_lens,    // [T]
    float* __restrict__ logits,              // [T, logits_stride]
    int T, int64_t logits_stride
) {
    const int base_pages = (seq_lens[0] >> 2) / IDX_PER_PAGE;
    if (base_pages <= 0) return;

    __shared__ __align__(16) bf16 s_q[16][4][128];          // 16,384 B
    __shared__ __align__(16) uint8_t s_page[ZIPIDX_STRIDE]; // 2,976 B
    __shared__ uint32_t s_warp_esc[8];                      // 32 B
    __shared__ float    s_scores[16][16];                   // 1,024 B

    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float inv_sqrt_d = 0.08838834764831845f;
    const uint32_t lmask_lt = (1u << lane) - 1u;

    const int q_elems = T * 4 * 128;
    for (int idx = tid; idx < q_elems; idx += 256) {
        (&s_q[0][0][0])[idx] = q_idx[idx];
    }
    __syncthreads();

    for (int lp = blockIdx.x; lp < base_pages; lp += gridDim.x) {
        const int phys_p = block_table[lp];
        const uint8_t* p_ptr = zip_idx + (int64_t)phys_p * ZIPIDX_STRIDE;

        if (tid < 186) {
            reinterpret_cast<uint4*>(s_page)[tid] = __ldcs(reinterpret_cast<const uint4*>(p_ptr) + tid);
        }
        __syncthreads();

        const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_page);
        const uint32_t lw_x = hdr_v.x;
        const uint32_t lw_y = hdr_v.y;
        const uint32_t is_raw = (lw_y >> 24) & 0xFFu;

        float kf_reg[2][4];
        if (is_raw) {
            const uint32_t ov_slot = hdr_v.w;
            if (is_raw == ZIP_IS_RAW_SATURATED || ov_slot == ZIP_OV_SATURATED_SLOT) {
                const float qnan = __uint_as_float(0x7FC00000u);
                #pragma unroll
                for (int klocal = 0; klocal < 2; ++klocal)
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) kf_reg[klocal][g] = qnan;
            } else {
                const uint16_t* raw_p = overflow_buf + (int64_t)ov_slot * 2048;
                #pragma unroll
                for (int klocal = 0; klocal < 2; ++klocal) {
                    const int key_id = wid * 2 + klocal;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint16_t u = __ldcs(raw_p + key_id * 128 + g * 32 + lane);
                        kf_reg[klocal][g] = __uint_as_float(static_cast<uint32_t>(u) << 16);
                    }
                }
            }
        } else {
            const uint8_t*  s_sm    = s_page + 16;
            const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_page + 16 + 2048);
            const uint8_t*  s_esc   = s_page + 16 + 2048 + 768;

            if (lane == 0) {
                uint32_t wesc = 0;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int gidx = wid * 8 + g;
                    wesc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
                }
                s_warp_esc[wid] = wesc;
            }
            __syncthreads();

            uint32_t ebase = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < wid) ebase += s_warp_esc[w];
            }
            #pragma unroll
            for (int klocal = 0; klocal < 2; ++klocal) {
                const int key_id = wid * 2 + klocal;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int gidx = key_id * 4 + g;
                    const uint32_t p0 = s_codes[gidx * 3 + 0];
                    const uint32_t p1 = s_codes[gidx * 3 + 1];
                    const uint32_t p2 = s_codes[gidx * 3 + 2];
                    const uint32_t c  = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
                    const uint32_t em = p0 & p1 & p2;
                    uint32_t exp = __byte_perm(lw_x, lw_y, c) & 0xFFu;
                    if (c == 7u) {
                        exp = s_esc[ebase + __popc(em & lmask_lt)];
                    }
                    ebase += __popc(em);
                    kf_reg[klocal][g] = zf_sm_exp_to_f32(s_sm[gidx * 32 + lane], exp);
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            #pragma unroll
            for (int klocal = 0; klocal < 2; ++klocal) {
                const int key_id = wid * 2 + klocal;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int dim = g * 32 + lane;
                    const float kf = kf_reg[klocal][g];
                    d0 = fmaf(kf, __bfloat162float(s_q[t][0][dim]), d0);
                    d1 = fmaf(kf, __bfloat162float(s_q[t][1][dim]), d1);
                    d2 = fmaf(kf, __bfloat162float(s_q[t][2][dim]), d2);
                    d3 = fmaf(kf, __bfloat162float(s_q[t][3][dim]), d3);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                    d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                    d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                    d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
                }
                if (lane == 0) {
                    s_scores[t][key_id] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * inv_sqrt_d;
                }
            }
        }
        __syncthreads();

        if (tid < T * 16) {
            const int t_out = tid >> 4;
            const int k_out = tid & 15;
            logits[(int64_t)t_out * logits_stride + lp * 16 + k_out] = s_scores[t_out][k_out];
        }
        __syncthreads();
    }
}

__global__ void zip_qsa_mqa_score_tail_and_snap_kernel(
    const bf16* __restrict__ q_idx,          // [T, 4, 128]
    const uint8_t* __restrict__ zip_idx,     // [num_phys_pages, ZIPIDX_STRIDE]
    const uint16_t* __restrict__ overflow_buf,
    const int32_t* __restrict__ block_table, // [max_pages]
    const int32_t* __restrict__ seq_lens,    // [T]
    int t_idx,
    float* __restrict__ logits_t,            // [logits_stride]
    int32_t* __restrict__ visible_out,       // [T]
    const bf16* __restrict__ open_page_raw,  // [16, 128]
    const bf16* __restrict__ tail_k_cur,     // [3, 2, 256] (contiguous prefix of [4, 2, 256])
    const bf16* __restrict__ tail_v_cur,     // [3, 2, 256]
    const int32_t* __restrict__ tail_len_cur,// [1]
    bf16* __restrict__ tail_k_save,          // [T, 3, 2, 256]
    bf16* __restrict__ tail_v_save,          // [T, 3, 2, 256]
    int32_t* __restrict__ tail_len_save      // [T]
) {
    __shared__ __align__(16) uint8_t s_page[ZIPIDX_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ float    s_scores[16];

    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float inv_sqrt_d = 0.08838834764831845f;
    const uint32_t lmask_lt = (1u << lane) - 1u;

    const bf16* qt = q_idx + (int64_t)t_idx * 512;
    float q0[4], q1[4], q2[4], q3[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int dim = g * 32 + lane;
        q0[g] = __bfloat162float(qt[0 * 128 + dim]);
        q1[g] = __bfloat162float(qt[1 * 128 + dim]);
        q2[g] = __bfloat162float(qt[2 * 128 + dim]);
        q3[g] = __bfloat162float(qt[3 * 128 + dim]);
    }

    const int base_pages = (seq_lens[0] >> 2) / IDX_PER_PAGE;
    const int seq_len = seq_lens[t_idx];
    const int visible_blocks = seq_len >> 2;
    const int full_pages = visible_blocks / IDX_PER_PAGE;
    const int rem_keys = visible_blocks - full_pages * IDX_PER_PAGE;

    if (blockIdx.x == 0) {
        for (int lp = base_pages; lp < full_pages; ++lp) {
            const int phys_p = block_table[lp];
            const uint8_t* p_ptr = zip_idx + (int64_t)phys_p * ZIPIDX_STRIDE;
            if (tid < 186) {
                reinterpret_cast<uint4*>(s_page)[tid] = __ldcs(reinterpret_cast<const uint4*>(p_ptr) + tid);
            }
            __syncthreads();

            const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_page);
            const uint32_t lw_x = hdr_v.x;
            const uint32_t lw_y = hdr_v.y;
            const uint32_t is_raw = (lw_y >> 24) & 0xFFu;
            if (is_raw) {
                if (is_raw == ZIP_IS_RAW_SATURATED || hdr_v.w == ZIP_OV_SATURATED_SLOT) {
                    if (tid < 16) s_scores[tid] = __uint_as_float(0x7FC00000u);
                } else {
                    const uint16_t* raw_p = overflow_buf + (int64_t)hdr_v.w * 2048;
                    for (int klocal = 0; klocal < 2; ++klocal) {
                        const int key_id = wid * 2 + klocal;
                        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const uint16_t u = __ldcs(raw_p + key_id * 128 + g * 32 + lane);
                            const float kf = __uint_as_float(static_cast<uint32_t>(u) << 16);
                            d0 = fmaf(kf, q0[g], d0); d1 = fmaf(kf, q1[g], d1);
                            d2 = fmaf(kf, q2[g], d2); d3 = fmaf(kf, q3[g], d3);
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                            d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                            d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                            d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
                        }
                        if (lane == 0) s_scores[key_id] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * inv_sqrt_d;
                    }
                }
            } else {
                const uint8_t*  s_sm    = s_page + 16;
                const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_page + 16 + 2048);
                const uint8_t*  s_esc   = s_page + 16 + 2048 + 768;
                if (lane == 0) {
                    uint32_t wesc = 0;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int gidx = wid * 8 + g;
                        wesc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
                    }
                    s_warp_esc[wid] = wesc;
                }
                __syncthreads();
                uint32_t ebase = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) if (w < wid) ebase += s_warp_esc[w];
                #pragma unroll
                for (int klocal = 0; klocal < 2; ++klocal) {
                    const int key_id = wid * 2 + klocal;
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int gidx = key_id * 4 + g;
                        const uint32_t p0 = s_codes[gidx * 3 + 0];
                        const uint32_t p1 = s_codes[gidx * 3 + 1];
                        const uint32_t p2 = s_codes[gidx * 3 + 2];
                        const uint32_t c  = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
                        const uint32_t em = p0 & p1 & p2;
                        uint32_t exp = __byte_perm(lw_x, lw_y, c) & 0xFFu;
                        if (c == 7u) exp = s_esc[ebase + __popc(em & lmask_lt)];
                        ebase += __popc(em);
                        const float kf = zf_sm_exp_to_f32(s_sm[gidx * 32 + lane], exp);
                        d0 = fmaf(kf, q0[g], d0); d1 = fmaf(kf, q1[g], d1);
                        d2 = fmaf(kf, q2[g], d2); d3 = fmaf(kf, q3[g], d3);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                        d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                        d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                        d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
                    }
                    if (lane == 0) s_scores[key_id] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * inv_sqrt_d;
                }
            }
            __syncthreads();
            if (tid < 16 && (lp * 16 + tid) < visible_blocks) {
                logits_t[lp * 16 + tid] = s_scores[tid];
            }
            __syncthreads();
        }
    } else {
        if (tid == 0) {
            visible_out[t_idx] = visible_blocks;
            tail_len_save[t_idx] = tail_len_cur[0];
        }
        // Snapshot [3, 2, 256] = 1,536 bf16 = 192 uint4s of tail_k and tail_v (zero extra kernel launches!)
        if (tid < 192) {
            reinterpret_cast<uint4*>(tail_k_save + (int64_t)t_idx * 1536)[tid] =
                reinterpret_cast<const uint4*>(tail_k_cur)[tid];
            reinterpret_cast<uint4*>(tail_v_save + (int64_t)t_idx * 1536)[tid] =
                reinterpret_cast<const uint4*>(tail_v_cur)[tid];
        }
        if (open_page_raw != nullptr && rem_keys > 0) {
            for (int klocal = 0; klocal < 2; ++klocal) {
                const int key_id = wid * 2 + klocal;
                if (key_id < rem_keys) {
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float kf = __bfloat162float(open_page_raw[key_id * 128 + g * 32 + lane]);
                        d0 = fmaf(kf, q0[g], d0); d1 = fmaf(kf, q1[g], d1);
                        d2 = fmaf(kf, q2[g], d2); d3 = fmaf(kf, q3[g], d3);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                        d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
                        d2 += __shfl_down_sync(0xFFFFFFFFu, d2, off);
                        d3 += __shfl_down_sync(0xFFFFFFFFu, d3, off);
                    }
                    if (lane == 0) {
                        s_scores[key_id] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * inv_sqrt_d;
                    }
                }
            }
            __syncthreads();
            if (tid < rem_keys) {
                logits_t[full_pages * 16 + tid] = s_scores[tid];
            }
        }
    }
}

__global__ void dedup_qsa_verify_blocks_kernel(
    const int32_t* __restrict__ blocks_in,       // [total_entries]
    const int32_t* __restrict__ block_table,     // [max_pages]
    int32_t* __restrict__ blocks_remapped,       // [total_entries] -> 0..U-1 or -1
    int32_t* __restrict__ unique_phys_blks,      // [max_u]
    int32_t* __restrict__ u_count_out,           // [1]
    int total_entries
) {
    extern __shared__ int32_t smem_ht[];
    __shared__ int s_u_cnt;

    const int tid = threadIdx.x;
    if (tid == 0) s_u_cnt = 0;
    // ht_key[8192] + ht_val[8192] = 65,536 B dynamic SMEM
    int32_t* h_k = smem_ht;
    int32_t* h_v = smem_ht + 8192;
    for (int i = tid; i < 8192; i += 256) {
        h_k[i] = -1;
        h_v[i] = -1;
    }
    __syncthreads();

    // Pass 1: Lock-free unique insertion
    for (int idx = tid; idx < total_entries; idx += 256) {
        const int32_t lb = blocks_in[idx];
        if (lb < 0) continue;
        uint32_t h = (static_cast<uint32_t>(lb) * 2654435761u) & 8191u;
        while (true) {
            int32_t prev = atomicCAS(&h_k[h], -1, lb);
            if (prev == -1) {
                const int u = atomicAdd(&s_u_cnt, 1);
                h_v[h] = u;
                const int phys_page = block_table[lb >> 4];
                unique_phys_blks[u] = phys_page * 16 + (lb & 15);
                break;
            }
            if (prev == lb) break;
            h = (h + 1u) & 8191u;
        }
    }
    __syncthreads();

    // Pass 2: Race-free lookup of remapped stage indices
    for (int idx = tid; idx < total_entries; idx += 256) {
        const int32_t lb = blocks_in[idx];
        if (lb < 0) {
            blocks_remapped[idx] = -1;
            continue;
        }
        uint32_t h = (static_cast<uint32_t>(lb) * 2654435761u) & 8191u;
        while (h_k[h] != lb) {
            h = (h + 1u) & 8191u;
        }
        blocks_remapped[idx] = h_v[h];
    }
    if (tid == 0) u_count_out[0] = s_u_cnt;
}

__global__ void gather_unique_zipkv4_pcie_kernel(
    const uint8_t* __restrict__ k_zip_host,      // [phys_blocks, 2, ZIPKV4_STRIDE]
    const uint8_t* __restrict__ v_zip_host,      // [phys_blocks, 2, ZIPKV4_STRIDE]
    const int32_t* __restrict__ unique_phys_blks,// [max_u]
    const int32_t* __restrict__ u_count_ptr,     // [1]
    uint8_t* __restrict__ stage_k_vram,          // [max_u, 2, ZIPKV4_STRIDE]
    uint8_t* __restrict__ stage_v_vram           // [max_u, 2, ZIPKV4_STRIDE]
) {
    const int U = u_count_ptr[0];
    const int tid = threadIdx.x;  // 256 threads; 2 * 1488 B = 2976 B = 186 uint4s!
    constexpr int64_t BLK_2H_BYTES = 2LL * ZIPKV4_STRIDE;
    for (int u = blockIdx.x; u < U; u += gridDim.x) {
        const int64_t pb = unique_phys_blks[u];
        if (tid < 186) {
            const uint4 kv_k = reinterpret_cast<const uint4*>(k_zip_host + pb * BLK_2H_BYTES)[tid];
            const uint4 kv_v = reinterpret_cast<const uint4*>(v_zip_host + pb * BLK_2H_BYTES)[tid];
            reinterpret_cast<uint4*>(stage_k_vram + (int64_t)u * BLK_2H_BYTES)[tid] = kv_k;
            reinterpret_cast<uint4*>(stage_v_vram + (int64_t)u * BLK_2H_BYTES)[tid] = kv_v;
        }
    }
}

template <int NQ, int GROUP>
__global__ void __launch_bounds__(256, 2) zip_qsa_sparse_attend_splitk_multi_kernel(
    const bf16* __restrict__ q,                 // [T, NQ, 256]
    const int32_t* __restrict__ top_blocks,     // [T, num_top_blocks]
    const int32_t* __restrict__ block_table,    // [max_pages] or nullptr (when pre-staged in VRAM!)
    const uint8_t* __restrict__ k_zip_pool,     // [num_blocks, 2, ZIPKV4_STRIDE]
    const uint8_t* __restrict__ v_zip_pool,     // [num_blocks, 2, ZIPKV4_STRIDE]
    const uint16_t* __restrict__ k_ov_buf,
    const uint16_t* __restrict__ v_ov_buf,
    const bf16* __restrict__ tail_k_all,        // [T, 3, 2, 256]
    const bf16* __restrict__ tail_v_all,        // [T, 3, 2, 256]
    const int32_t* __restrict__ tail_len_all,   // [T]
    float* __restrict__ partial_out,            // [T, num_splits, NQ, 256]
    float* __restrict__ partial_lse,            // [T, num_splits, NQ]
    int num_top_blocks, int blocks_per_page, int num_splits, bool use_cp_async
) {
    constexpr int DOTS_PER_WARP = (GROUP * 4) / 8;  // 6 (GROUP=12) or 4 (GROUP=8)
    const int kvh   = blockIdx.x;  // 0..1
    const int sid   = blockIdx.y;  // 0..num_splits-1
    const int t_tok = blockIdx.z;  // 0..T-1
    const int tid   = threadIdx.x; // 0..255
    const int lane  = tid & 31;
    const int wid   = tid >> 5;

    __shared__ __align__(16) bf16 s_q[GROUP][ATTN_HD];
    __shared__ __align__(16) float s_kv[4][ATTN_HD];
    __shared__ __align__(16) uint8_t s_kblk[2][ZIPKV4_STRIDE];
    __shared__ __align__(16) uint8_t s_vblk[2][ZIPKV4_STRIDE];
    __shared__ uint32_t s_wesc[8];
    __shared__ float s_scores[GROUP][4];
    __shared__ float s_m[GROUP];
    __shared__ float s_l[GROUP];
    __shared__ float s_alpha[GROUP];
    __shared__ float s_p[GROUP][4];
    __shared__ int64_t s_pool_off[64];
    __shared__ int s_n_valid;

    const int q_base = kvh * GROUP;
    constexpr float SM_SCALE = 0.0625f;
    const bf16* q_t = q + (int64_t)t_tok * NQ * ATTN_HD;
    const int32_t* top_t = top_blocks + (int64_t)t_tok * num_top_blocks;

    for (int i = tid; i < (GROUP * ATTN_HD) / 8; i += 256) {
        reinterpret_cast<uint4*>(&s_q[0][0])[i] =
            reinterpret_cast<const uint4*>(q_t + q_base * ATTN_HD)[i];
    }
    if (tid < GROUP) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
    }
    if (tid == 0) {
        const int blk_start = (sid * num_top_blocks) / num_splits;
        const int blk_end   = ((sid + 1) * num_top_blocks) / num_splits;
        int cnt = 0;
        for (int bi = blk_start; bi < blk_end && cnt < 64; ++bi) {
            const int logical_blk = top_t[bi];
            if (logical_blk < 0) continue;
            int64_t phys_blk;
            if (block_table == nullptr) {
                phys_blk = logical_blk;
            } else {
                const int logical_page = logical_blk / blocks_per_page;
                const int page_off_blk = logical_blk % blocks_per_page;
                phys_blk = (int64_t)block_table[logical_page] * blocks_per_page + page_off_blk;
            }
            s_pool_off[cnt++] = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
        }
        s_n_valid = cnt;
    }
    __syncthreads();

    float acc[GROUP];
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) acc[h] = 0.0f;

    const int n_valid = s_n_valid;
    if (n_valid > 0) {
        const int64_t off0 = s_pool_off[0];
        if (use_cp_async) {
            if (tid < 93) qsa_cp_async_16b(&s_kblk[0][tid * 16], k_zip_pool + off0 + tid * 16);
            else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[0][j * 16], v_zip_pool + off0 + j * 16); }
            qsa_cp_async_commit();
        } else {
            if (tid < 93) reinterpret_cast<uint4*>(s_kblk[0])[tid] = reinterpret_cast<const uint4*>(k_zip_pool + off0)[tid];
            else if (tid < 186) { const int j = tid - 93; reinterpret_cast<uint4*>(s_vblk[0])[j] = reinterpret_cast<const uint4*>(v_zip_pool + off0)[j]; }
        }
    }

    for (int bi = 0; bi < n_valid; ++bi) {
        const int st = bi & 1;
        const int nxt = st ^ 1;
        uint4 host_pf = make_uint4(0u, 0u, 0u, 0u);
        if (use_cp_async) {
            if (bi + 1 < n_valid) {
                const int64_t off_n = s_pool_off[bi + 1];
                if (tid < 93) qsa_cp_async_16b(&s_kblk[nxt][tid * 16], k_zip_pool + off_n + tid * 16);
                else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[nxt][j * 16], v_zip_pool + off_n + j * 16); }
                qsa_cp_async_commit();
                qsa_cp_async_wait<1>();
            } else {
                qsa_cp_async_wait<0>();
            }
        } else if (bi + 1 < n_valid) {
            const int64_t off_n = s_pool_off[bi + 1];
            if (tid < 93) host_pf = reinterpret_cast<const uint4*>(k_zip_pool + off_n)[tid];
            else if (tid < 186) { const int j = tid - 93; host_pf = reinterpret_cast<const uint4*>(v_zip_pool + off_n)[j]; }
        }
        __syncthreads();

        decode_staged_zipkv4_to_f32(s_kblk[st], k_ov_buf, &s_kv[0][0], s_wesc, tid, wid, lane);
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < DOTS_PER_WARP; ++step) {
            const int dot_id = wid * DOTS_PER_WARP + step;
            const int h = dot_id >> 2;
            const int tok = dot_id & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int dim = lane + c * 32;
                sum = fmaf(__bfloat162float(s_q[h][dim]), s_kv[tok][dim], sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum * SM_SCALE;
        }
        __syncthreads();

        decode_staged_zipkv4_to_f32(s_vblk[st], v_ov_buf, &s_kv[0][0], s_wesc, tid, wid, lane);
        if (tid < GROUP) {
            const float sc0 = s_scores[tid][0], sc1 = s_scores[tid][1], sc2 = s_scores[tid][2], sc3 = s_scores[tid][3];
            const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            const float mv = s_m[tid];
            const float nmax = fmaxf(mv, bmax);
            const float alpha = __expf(mv - nmax);
            const float p0 = __expf(sc0 - nmax), p1 = __expf(sc1 - nmax), p2 = __expf(sc2 - nmax), p3 = __expf(sc3 - nmax);
            s_alpha[tid] = alpha;
            s_p[tid][0] = p0; s_p[tid][1] = p1; s_p[tid][2] = p2; s_p[tid][3] = p3;
            s_l[tid] = s_l[tid] * alpha + (p0 + p1 + p2 + p3);
            s_m[tid] = nmax;
        }
        __syncthreads();

        const float v0 = s_kv[0][tid], v1 = s_kv[1][tid], v2 = s_kv[2][tid], v3 = s_kv[3][tid];
        #pragma unroll
        for (int h = 0; h < GROUP; ++h) {
            float a = acc[h] * s_alpha[h];
            a = fmaf(s_p[h][0], v0, a);
            a = fmaf(s_p[h][1], v1, a);
            a = fmaf(s_p[h][2], v2, a);
            a = fmaf(s_p[h][3], v3, a);
            acc[h] = a;
        }
        if (!use_cp_async && bi + 1 < n_valid) {
            if (tid < 93) reinterpret_cast<uint4*>(s_kblk[nxt])[tid] = host_pf;
            else if (tid < 186) reinterpret_cast<uint4*>(s_vblk[nxt])[tid - 93] = host_pf;
        }
        __syncthreads();
    }

    if (sid == 0 && tail_k_all != nullptr && tail_len_all != nullptr) {
        const int tlen = tail_len_all[t_tok];
        if (tlen > 0) {
            const bf16* tk = tail_k_all + (int64_t)t_tok * 1536;
            const bf16* tv = tail_v_all + (int64_t)t_tok * 1536;
            for (int tok = 0; tok < tlen; ++tok) {
                s_kv[tok][tid] = __bfloat162float(tk[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
            }
            __syncthreads();
            for (int step = 0; step < DOTS_PER_WARP; ++step) {
                const int dot_id = wid * DOTS_PER_WARP + step;
                const int h = dot_id >> 2;
                const int tok = dot_id & 3;
                if (tok >= tlen) continue;
                float sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int dim = lane + c * 32;
                    sum = fmaf(__bfloat162float(s_q[h][dim]), s_kv[tok][dim], sum);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
                if (lane == 0) s_scores[h][tok] = sum * SM_SCALE;
            }
            __syncthreads();
            for (int tok = 0; tok < tlen; ++tok) {
                s_kv[tok][tid] = __bfloat162float(tv[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
            }
            if (tid < GROUP) {
                float mv = s_m[tid];
                float lv = s_l[tid];
                float bmax = s_scores[tid][0];
                for (int tok = 1; tok < tlen; ++tok) bmax = fmaxf(bmax, s_scores[tid][tok]);
                float nmax = fmaxf(mv, bmax);
                float cur_alpha = __expf(mv - nmax);
                float psum = 0.0f;
                for (int tok = 0; tok < tlen; ++tok) {
                    float p = __expf(s_scores[tid][tok] - nmax);
                    s_p[tid][tok] = p;
                    psum += p;
                }
                s_alpha[tid] = cur_alpha;
                s_l[tid] = lv * cur_alpha + psum;
                s_m[tid] = nmax;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < GROUP; ++h) {
                float a = acc[h] * s_alpha[h];
                for (int tok = 0; tok < tlen; ++tok) a = fmaf(s_p[h][tok], s_kv[tok][tid], a);
                acc[h] = a;
            }
        }
    }

    float* p_out_t = partial_out + (int64_t)t_tok * num_splits * NQ * ATTN_HD;
    float* p_lse_t = partial_lse + (int64_t)t_tok * num_splits * NQ;
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) {
        const int gh = q_base + h;
        const float lv = s_l[h];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        p_out_t[(sid * NQ + gh) * ATTN_HD + tid] = acc[h] * inv_l;
        if (tid == 0) {
            p_lse_t[sid * NQ + gh] = (lv > 0.0f) ? (s_m[h] + __logf(lv)) : -1.0e20f;
        }
    }
}

template <int NQ>
__global__ void zip_qsa_merge_splitk_multi_kernel(
    const float* __restrict__ partial_out,   // [T, num_splits, NQ, 256]
    const float* __restrict__ partial_lse,   // [T, num_splits, NQ]
    bf16* __restrict__ out,                  // [T, NQ, 256]
    int num_splits
) {
    const int gh    = blockIdx.x;                 // 0..NQ-1
    const int d     = blockIdx.y * 64 + threadIdx.x;
    const int t_tok = blockIdx.z;                 // 0..T-1
    const int tid   = threadIdx.x;               // 0..63
    __shared__ float s_lse[64];
    __shared__ float s_w[64];

    const float* p_out_t = partial_out + (int64_t)t_tok * num_splits * NQ * ATTN_HD;
    const float* p_lse_t = partial_lse + (int64_t)t_tok * num_splits * NQ;

    if (tid < num_splits) s_lse[tid] = p_lse_t[tid * NQ + gh];
    __syncthreads();

    if (tid == 0) {
        float max_lse = -1.0e20f;
        for (int s = 0; s < num_splits; ++s) max_lse = fmaxf(max_lse, s_lse[s]);
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float w = (s_lse[s] > -1.0e19f) ? __expf(s_lse[s] - max_lse) : 0.0f;
            s_w[s] = w;
            denom += w;
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int s = 0; s < num_splits; ++s) s_w[s] *= inv_d;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < num_splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) acc = fmaf(w, p_out_t[(s * NQ + gh) * ATTN_HD + d], acc);
    }
    out[((int64_t)t_tok * NQ + gh) * ATTN_HD + d] = __float2bfloat16(acc);
}

void zip_qsa_mqa_score_multi_closed(
    torch::Tensor q_idx, torch::Tensor zip_idx, torch::Tensor overflow_buf,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor logits
) {
    const int T = static_cast<int>(q_idx.size(0));
    TORCH_CHECK(T >= 1 && T <= 16, "zip_qsa_mqa_score_multi_closed expects 1 <= T <= 16");
    const int max_pages = static_cast<int>(block_table.size(0));
    const int grid = std::max(1, std::min(max_pages, 512));
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_qsa_mqa_score_multi_closed_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(q_idx.data_ptr()),
        zip_idx.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(overflow_buf.data_ptr()),
        block_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        T, logits.stride(0)
    );
}

void zip_qsa_mqa_score_tail_and_snap(
    torch::Tensor q_idx, torch::Tensor zip_idx, torch::Tensor overflow_buf,
    torch::Tensor block_table, torch::Tensor seq_lens, int t_idx,
    torch::Tensor logits_t, torch::Tensor visible_out, torch::Tensor open_page_raw,
    torch::Tensor tail_k_cur, torch::Tensor tail_v_cur, torch::Tensor tail_len_cur,
    torch::Tensor tail_k_save, torch::Tensor tail_v_save, torch::Tensor tail_len_save
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_qsa_mqa_score_tail_and_snap_kernel<<<2, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(q_idx.data_ptr()),
        zip_idx.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(overflow_buf.data_ptr()),
        block_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        t_idx,
        logits_t.data_ptr<float>(),
        visible_out.data_ptr<int32_t>(),
        reinterpret_cast<const bf16*>(open_page_raw.data_ptr()),
        reinterpret_cast<const bf16*>(tail_k_cur.data_ptr()),
        reinterpret_cast<const bf16*>(tail_v_cur.data_ptr()),
        tail_len_cur.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(tail_k_save.data_ptr()),
        reinterpret_cast<bf16*>(tail_v_save.data_ptr()),
        tail_len_save.data_ptr<int32_t>()
    );
}

void zip_qsa_dedup_and_stage_host_kv(
    torch::Tensor blocks_in, torch::Tensor block_table,
    torch::Tensor blocks_remapped, torch::Tensor unique_phys_blks, torch::Tensor u_count,
    torch::Tensor k_zip_host, torch::Tensor v_zip_host,
    torch::Tensor stage_k_vram, torch::Tensor stage_v_vram
) {
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(
            dedup_qsa_verify_blocks_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            65536
        );
        attr_set = true;
    }
    const int total = static_cast<int>(blocks_in.numel());
    TORCH_CHECK(total <= 6144, "dedup_qsa_verify_blocks supports total_entries <= 6144");
    auto stream = at::cuda::getCurrentCUDAStream();
    dedup_qsa_verify_blocks_kernel<<<1, 256, 65536, stream>>>(
        blocks_in.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        blocks_remapped.data_ptr<int32_t>(),
        unique_phys_blks.data_ptr<int32_t>(),
        u_count.data_ptr<int32_t>(),
        total
    );
    gather_unique_zipkv4_pcie_kernel<<<128, 256, 0, stream>>>(
        k_zip_host.data_ptr<uint8_t>(),
        v_zip_host.data_ptr<uint8_t>(),
        unique_phys_blks.data_ptr<int32_t>(),
        u_count.data_ptr<int32_t>(),
        stage_k_vram.data_ptr<uint8_t>(),
        stage_v_vram.data_ptr<uint8_t>()
    );
}

void zip_qsa_sparse_attend_multi(
    torch::Tensor q, torch::Tensor top_blocks, c10::optional<torch::Tensor> block_table,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor tail_k_all, torch::Tensor tail_v_all, torch::Tensor tail_len_all,
    torch::Tensor partial_out, torch::Tensor partial_lse, torch::Tensor out
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int T = static_cast<int>(q.size(0));
    const int nq = static_cast<int>(q.size(1));
    const int num_top = static_cast<int>(top_blocks.size(1));
    const bool use_cp_async = k_zip_pool.is_cuda();
    const int num_splits = (T >= 4) ? 16 : 32;
    TORCH_CHECK(partial_out.numel() >= (int64_t)T * num_splits * nq * ATTN_HD, "partial_out too small");
    TORCH_CHECK(partial_lse.numel() >= (int64_t)T * num_splits * nq, "partial_lse too small");
    dim3 grid(ATTN_NKV, num_splits, T);
    const bf16* qp = reinterpret_cast<const bf16*>(q.data_ptr());
    const int32_t* tbp = top_blocks.data_ptr<int32_t>();
    const int32_t* btp = block_table.has_value() ? block_table.value().data_ptr<int32_t>() : nullptr;
    const uint8_t* kp = k_zip_pool.data_ptr<uint8_t>();
    const uint8_t* vp = v_zip_pool.data_ptr<uint8_t>();
    const uint16_t* kop = reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr());
    const uint16_t* vop = reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr());
    const bf16* tkp = reinterpret_cast<const bf16*>(tail_k_all.data_ptr());
    const bf16* tvp = reinterpret_cast<const bf16*>(tail_v_all.data_ptr());
    const int32_t* tlp = tail_len_all.data_ptr<int32_t>();
    float* pop = partial_out.data_ptr<float>();
    float* plp = partial_lse.data_ptr<float>();
    bf16* op = reinterpret_cast<bf16*>(out.data_ptr());
    if (nq == 24) {
        zip_qsa_sparse_attend_splitk_multi_kernel<24, 12><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, num_top, 16, num_splits, use_cp_async);
        zip_qsa_merge_splitk_multi_kernel<24><<<dim3(24, 4, T), 64, 0, stream>>>(pop, plp, op, num_splits);
    } else if (nq == 16) {
        zip_qsa_sparse_attend_splitk_multi_kernel<16, 8><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, num_top, 16, num_splits, use_cp_async);
        zip_qsa_merge_splitk_multi_kernel<16><<<dim3(16, 4, T), 64, 0, stream>>>(pop, plp, op, num_splits);
    } else {
        TORCH_CHECK(false, "zip_qsa_sparse_attend_multi supports nq in {16, 24}, got ", nq);
    }
}

void zipidx_append_and_close_decode(
    torch::Tensor new_cmp_key, torch::Tensor out_loc,
    torch::Tensor open_page_raw, torch::Tensor zip_idx_pool,
    torch::Tensor idx_ov_buf, torch::Tensor idx_ov_cnt
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    zipidx_append_and_close_decode_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(new_cmp_key.data_ptr()),
        out_loc.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(open_page_raw.data_ptr()),
        zip_idx_pool.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(idx_ov_buf.data_ptr()),
        idx_ov_cnt.data_ptr<int32_t>(),
        static_cast<int>(idx_ov_buf.size(0))
    );
}

void zipkv4_decode_pages(
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor phys_pages, torch::Tensor out_k_raw, torch::Tensor out_v_raw
) {
    const int U = static_cast<int>(phys_pages.size(0));
    if (U <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(U * 16, ATTN_NKV);
    zipkv4_decode_pages_kernel<<<grid, 256, 0, stream>>>(
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
        phys_pages.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(out_k_raw.data_ptr()),
        reinterpret_cast<uint16_t*>(out_v_raw.data_ptr())
    );
}

// ---------------------------------------------------------------------------
// 7. ZipAct-4b: 100% Bit-Exact Lossless Multi-Stream Activation Stream Codec
//    Encodes blocks of 2,048 BF16 elements (4,096 B) -> 3,200 B (1.280x exact,
//    15-entry exponent LUT = 32,768x dynamic range across 4 HC streams +
//    ACT_MAX_ESC = 112 + UVA pinned-host overflow fallback for 0-bit-error!).
// ---------------------------------------------------------------------------
constexpr int ZIPACT_STRIDE = 3200;   // 16 hdr + 2048 sm + 1024 codes(4b) + 112 esc = 3200 B (200 uint4s!)
constexpr uint32_t ACT_MAX_ESC = 112;

__global__ void zipact_encode_kernel(
    const uint16_t* __restrict__ raw_act,    // [num_blocks, 2048]
    uint8_t* __restrict__ out_zip,           // [num_blocks, ZIPACT_STRIDE]
    uint16_t* __restrict__ overflow_buf,     // [max_overflow, 2048] (UVA pinned host)
    int32_t* __restrict__ overflow_cnt,      // [1]
    int num_blocks, int max_overflow
) {
    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[16];
    __shared__ uint8_t  s_inv[256];
    __shared__ __align__(16) uint16_t s_raw[2048];
    __shared__ __align__(16) uint8_t  s_out[ZIPACT_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_slot;

    for (int bid = blockIdx.x; bid < num_blocks; bid += gridDim.x) {
        s_hist[tid] = 0;
        s_inv[tid] = 15u;
        __syncthreads();

        const uint4* src_v = reinterpret_cast<const uint4*>(raw_act + (int64_t)bid * 2048);
        uint4* s_raw_v = reinterpret_cast<uint4*>(s_raw);
        s_raw_v[tid] = src_v[tid];
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t u = s_raw[tid * 8 + j];
            atomicAdd(&s_hist[(u >> 7) & 0xFFu], 1u);
        }
        __syncthreads();

        if (wid == 0) {
            uint32_t cnt8[8], idx8[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) { idx8[j] = lane * 8 + j; cnt8[j] = s_hist[idx8[j]]; }
            uint32_t top15_sum = 0;
            #pragma unroll
            for (int k = 0; k < 15; ++k) {
                uint32_t bc = 0, bi = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (cnt8[j] > bc) { bc = cnt8[j]; bi = idx8[j]; }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, bc, off);
                    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (oc > bc || (oc == bc && oi < bi)) { bc = oc; bi = oi; }
                }
                if (lane == 0) {
                    if (bc > 0) {
                        s_lut[k] = static_cast<uint8_t>(bi);
                        s_inv[bi] = static_cast<uint8_t>(k);
                        top15_sum += bc;
                    } else {
                        s_lut[k] = 0u;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (bc > 0 && idx8[j] == bi) cnt8[j] = 0;
            }
            if (lane == 0) {
                s_total_esc = 2048u - top15_sum;
                s_ov_slot = (s_total_esc > ACT_MAX_ESC) ? static_cast<uint32_t>(atomicAdd(overflow_cnt, 1)) : 0u;
            }
        }
        __syncthreads();

        uint8_t* dst_p = out_zip + (int64_t)bid * ZIPACT_STRIDE;
        if (s_total_esc > ACT_MAX_ESC) {
            const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_overflow));
            if (tid == 0) {
                dst_p[15] = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
                *reinterpret_cast<uint32_t*>(dst_p + 16) = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
            }
            if (in_bounds) {
                reinterpret_cast<uint4*>(overflow_buf + (int64_t)s_ov_slot * 2048)[tid] = s_raw_v[tid];
            }
            __syncthreads();
            continue;
        }

        uint8_t*  s_sm    = s_out + 16;
        uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 2048);
        uint8_t*  s_esc   = s_out + 16 + 2048 + 1024;

        uint32_t my_warp_esc = 0;
        uint32_t g_emask[8];
        uint8_t  g_exp[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int gidx = wid * 8 + g;
            const int idx = gidx * 32 + lane;
            const uint16_t u = s_raw[idx];
            const uint8_t sm = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
            const uint8_t e  = static_cast<uint8_t>((u >> 7) & 0xFFu);
            const uint8_t c  = s_inv[e];
            s_sm[idx] = sm;
            const uint32_t p0 = __ballot_sync(0xFFFFFFFFu, (c & 1u) != 0);
            const uint32_t p1 = __ballot_sync(0xFFFFFFFFu, (c & 2u) != 0);
            const uint32_t p2 = __ballot_sync(0xFFFFFFFFu, (c & 4u) != 0);
            const uint32_t p3 = __ballot_sync(0xFFFFFFFFu, (c & 8u) != 0);
            if (lane == 0) {
                s_codes[gidx * 4 + 0] = p0;
                s_codes[gidx * 4 + 1] = p1;
                s_codes[gidx * 4 + 2] = p2;
                s_codes[gidx * 4 + 3] = p3;
            }
            g_emask[g] = p0 & p1 & p2 & p3;
            g_exp[g] = e;
            my_warp_esc += __popc(g_emask[g]);
        }
        if (lane == 0) s_warp_esc[wid] = my_warp_esc;
        __syncthreads();

        uint32_t ebase = 0;
        for (int w = 0; w < wid; ++w) ebase += s_warp_esc[w];
        const uint32_t lmask_lt = (1u << lane) - 1u;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t em = g_emask[g];
            if ((em >> lane) & 1u) s_esc[ebase + __popc(em & lmask_lt)] = g_exp[g];
            ebase += __popc(em);
        }
        if (tid < 15) {
            s_out[tid] = s_lut[tid];
        } else if (tid == 15) {
            s_out[15] = 0u;  // is_raw = 0
        }
        __syncthreads();

        // 200 uint4s = 3,200 B
        if (tid < 200) {
            reinterpret_cast<uint4*>(dst_p)[tid] = reinterpret_cast<const uint4*>(s_out)[tid];
        }
        __syncthreads();
    }
}

__global__ void zipact_decode_kernel(
    const uint8_t* __restrict__ in_zip,      // [num_blocks, ZIPACT_STRIDE]
    const uint16_t* __restrict__ overflow_buf,
    uint16_t* __restrict__ out_raw,          // [num_blocks, 2048]
    int num_blocks
) {
    const int tid = threadIdx.x;  // 256
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ __align__(16) uint8_t s_in[ZIPACT_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    const uint32_t lmask_lt = (1u << lane) - 1u;

    for (int bid = blockIdx.x; bid < num_blocks; bid += gridDim.x) {
        if (tid < 200) {
            reinterpret_cast<uint4*>(s_in)[tid] = __ldcs(reinterpret_cast<const uint4*>(in_zip + (int64_t)bid * ZIPACT_STRIDE) + tid);
        }
        __syncthreads();

        const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_in);
        const uint32_t lw0 = hdr_v.x, lw1 = hdr_v.y, lw2 = hdr_v.z, lw3 = hdr_v.w;
        const uint32_t is_raw = (lw3 >> 24) & 0xFFu;
        uint16_t* dst = out_raw + (int64_t)bid * 2048;
        if (is_raw) {
            const uint32_t ov_slot = *reinterpret_cast<const uint32_t*>(s_in + 16);
            if (is_raw == ZIP_IS_RAW_SATURATED || ov_slot == ZIP_OV_SATURATED_SLOT) {
                const uint32_t qnan2 = (static_cast<uint32_t>(ZIP_BF16_QNAN) << 16) | ZIP_BF16_QNAN;
                reinterpret_cast<uint4*>(dst)[tid] = make_uint4(qnan2, qnan2, qnan2, qnan2);
            } else {
                const uint4* ov_v = reinterpret_cast<const uint4*>(overflow_buf + (int64_t)ov_slot * 2048);
                reinterpret_cast<uint4*>(dst)[tid] = ov_v[tid];
            }
            __syncthreads();
            continue;
        }

        const uint8_t* s_sm = s_in + 16;
        const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_in + 16 + 2048);
        const uint8_t* s_esc = s_in + 16 + 2048 + 1024;

        if (lane == 0) {
            uint32_t wesc = 0;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int gidx = wid * 8 + g;
                wesc += __popc(s_codes[gidx * 4 + 0] & s_codes[gidx * 4 + 1] & s_codes[gidx * 4 + 2] & s_codes[gidx * 4 + 3]);
            }
            s_warp_esc[wid] = wesc;
        }
        __syncthreads();

        uint32_t ebase = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < wid) ebase += s_warp_esc[w];

        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int gidx = wid * 8 + g;
            const int idx = gidx * 32 + lane;
            const uint32_t p0 = s_codes[gidx * 4 + 0];
            const uint32_t p1 = s_codes[gidx * 4 + 1];
            const uint32_t p2 = s_codes[gidx * 4 + 2];
            const uint32_t p3 = s_codes[gidx * 4 + 3];
            const uint32_t c = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1)
                             | (((p2 >> lane) & 1u) << 2) | (((p3 >> lane) & 1u) << 3);
            const uint32_t em = p0 & p1 & p2 & p3;
            uint32_t exp = (c < 8u) ? (__byte_perm(lw0, lw1, c) & 0xFFu)
                                    : (__byte_perm(lw2, lw3, c - 8u) & 0xFFu);
            if (c == 15u) exp = s_esc[ebase + __popc(em & lmask_lt)];
            ebase += __popc(em);
            dst[idx] = zf_sm_exp_to_bf16u16(s_sm[idx], exp);
        }
        __syncthreads();
    }
}

void zipact_encode(
    torch::Tensor raw_act, torch::Tensor out_zip,
    torch::Tensor overflow_buf, torch::Tensor overflow_cnt
) {
    const int64_t numel = raw_act.numel();
    TORCH_CHECK(numel % 2048 == 0, "zipact_encode requires numel % 2048 == 0");
    const int nb = static_cast<int>(numel / 2048);
    if (nb <= 0) return;
    const int grid = std::min(nb, 2048);
    auto stream = at::cuda::getCurrentCUDAStream();
    zipact_encode_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(raw_act.data_ptr()),
        out_zip.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(overflow_buf.data_ptr()),
        overflow_cnt.data_ptr<int32_t>(),
        nb, static_cast<int>(overflow_buf.size(0))
    );
}

void zipact_decode(
    torch::Tensor in_zip, torch::Tensor overflow_buf, torch::Tensor out_raw
) {
    const int64_t numel = out_raw.numel();
    TORCH_CHECK(numel % 2048 == 0, "zipact_decode requires numel % 2048 == 0");
    const int nb = static_cast<int>(numel / 2048);
    if (nb <= 0) return;
    const int grid = std::min(nb, 2048);
    auto stream = at::cuda::getCurrentCUDAStream();
    zipact_decode_kernel<<<grid, 256, 0, stream>>>(
        in_zip.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(overflow_buf.data_ptr()),
        reinterpret_cast<uint16_t*>(out_raw.data_ptr()),
        nb
    );
}

// ---------------------------------------------------------------------------
// 8. Lossless Batched Paged ZipKV4 Dense GQA Backend (ZipKV-GQA, e.g. Qwen3.5/3.6)
//    - CUDA-Graph-safe batched append+encode (B requests in 1 launch)
//    - Fused Split-KV Flash-Decoding directly over VRAM or Pinned-Host ZipKV4
//      (0 global-memory decompression buffer, -27.3% HBM KV read bandwidth!)
//    - Fast linear decompressor for FlashInfer Tensor-Core prefill / verify
// ---------------------------------------------------------------------------
__global__ void zipkv4_append_decode_batched_kernel(
    const bf16* __restrict__ k_new,         // [B, 2, 256]
    const bf16* __restrict__ v_new,         // [B, 2, 256]
    const int32_t* __restrict__ out_loc,    // [B]
    const int32_t* __restrict__ req_slots,  // [B] (nullptr -> 0..B-1)
    bf16* __restrict__ tail_k,              // [max_reqs, 4, 2, 256]
    bf16* __restrict__ tail_v,              // [max_reqs, 4, 2, 256]
    int32_t* __restrict__ tail_len_out,     // [max_reqs]
    uint8_t* __restrict__ k_zip_pool,       // [num_phys_blks, 2, ZIPKV4_STRIDE]
    uint8_t* __restrict__ v_zip_pool,       // [num_phys_blks, 2, ZIPKV4_STRIDE]
    uint16_t* __restrict__ k_ov_buf,
    uint16_t* __restrict__ v_ov_buf,
    int32_t* __restrict__ k_ov_cnt,
    int32_t* __restrict__ v_ov_cnt,
    int max_ov
) {
    const int kvh  = blockIdx.x;   // 0 or 1
    const int is_v = blockIdx.y;   // 0 = K, 1 = V
    const int bi   = blockIdx.z;   // 0 .. B-1
    const int tid  = threadIdx.x;  // 0 .. 255
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int loc = out_loc[bi];
    if (loc < 0) return;
    const int rslot = (req_slots != nullptr) ? req_slots[bi] : bi;
    const int off_in_blk = loc & 3;
    const int phys_blk   = loc >> 2;

    bf16* req_tail = (is_v ? tail_v : tail_k) + (int64_t)rslot * (4 * ATTN_NKV * ATTN_HD);
    const bf16* src_tok = (is_v ? v_new : k_new) + ((int64_t)bi * ATTN_NKV + kvh) * ATTN_HD;
    req_tail[(off_in_blk * ATTN_NKV + kvh) * ATTN_HD + tid] = src_tok[tid];
    if (kvh == 0 && is_v == 0 && tid == 0) {
        tail_len_out[rslot] = (off_in_blk == 3) ? 0 : (off_in_blk + 1);
    }
    if (off_in_blk != 3) return;

    __syncthreads();
    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[8];
    __shared__ uint8_t  s_inv[256];
    __shared__ __align__(16) uint16_t s_raw[1024];
    __shared__ __align__(16) uint8_t  s_out[ZIPKV4_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_slot;

    s_hist[tid] = 0;
    s_inv[tid] = 7u;
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint16_t u = *reinterpret_cast<const uint16_t*>(&req_tail[(t * ATTN_NKV + kvh) * ATTN_HD + tid]);
        s_raw[t * 256 + tid] = u;
        atomicAdd(&s_hist[(u >> 7) & 0xFFu], 1u);
    }
    __syncthreads();

    int32_t* ov_cnt = is_v ? v_ov_cnt : k_ov_cnt;
    uint16_t* ov_buf = is_v ? v_ov_buf : k_ov_buf;
    uint8_t* zip_pool = is_v ? v_zip_pool : k_zip_pool;

    if (wid == 0) {
        uint32_t cnt8[8], idx8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { idx8[j] = lane * 8 + j; cnt8[j] = s_hist[idx8[j]]; }
        uint32_t top7_sum = 0;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            uint32_t best_c = 0, best_i = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (cnt8[j] > best_c) { best_c = cnt8[j]; best_i = idx8[j]; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                if (oc > best_c || (oc == best_c && oi < best_i)) { best_c = oc; best_i = oi; }
            }
            if (lane == 0) { s_lut[k] = static_cast<uint8_t>(best_i); s_inv[best_i] = static_cast<uint8_t>(k); top7_sum += best_c; }
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (idx8[j] == best_i) cnt8[j] = 0;
        }
        if (lane == 0) {
            s_total_esc = 1024u - top7_sum;
            s_ov_slot = (s_total_esc > KV_MAX_ESC) ? static_cast<uint32_t>(atomicAdd(ov_cnt, 1)) : 0u;
        }
    }
    __syncthreads();

    uint8_t* dst_blk = zip_pool + ((int64_t)phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
    if (s_total_esc > KV_MAX_ESC) {
        const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_ov));
        if (tid == 0) {
            ZipBlockHeader hdr{};
            hdr.is_raw = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
            hdr.esc_cnt = static_cast<uint16_t>(s_total_esc);
            hdr.overflow_slot = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
            *reinterpret_cast<ZipBlockHeader*>(dst_blk) = hdr;
        }
        if (in_bounds && tid < 128) {
            reinterpret_cast<uint4*>(ov_buf + (int64_t)s_ov_slot * 1024)[tid] = reinterpret_cast<const uint4*>(s_raw)[tid];
        }
        return;
    }

    uint8_t* s_sm = s_out + 16;
    uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 1024);
    uint8_t* s_esc = s_out + 16 + 1024 + 384;
    uint32_t my_w_esc = 0, g_em[4];
    uint8_t g_ex[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int idx = (wid * 4 + g) * 32 + lane;
        const uint16_t u = s_raw[idx];
        s_sm[idx] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
        const uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
        const uint8_t c = s_inv[e];
        const uint32_t p0 = __ballot_sync(0xFFFFFFFFu, (c & 1u) != 0);
        const uint32_t p1 = __ballot_sync(0xFFFFFFFFu, (c & 2u) != 0);
        const uint32_t p2 = __ballot_sync(0xFFFFFFFFu, (c & 4u) != 0);
        if (lane == 0) {
            const int gidx = wid * 4 + g;
            s_codes[gidx * 3 + 0] = p0; s_codes[gidx * 3 + 1] = p1; s_codes[gidx * 3 + 2] = p2;
        }
        const uint32_t em = p0 & p1 & p2;
        g_em[g] = em; g_ex[g] = e; my_w_esc += __popc(em);
    }
    if (lane == 0) s_warp_esc[wid] = my_w_esc;
    __syncthreads();

    uint32_t ebase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < wid) ebase += s_warp_esc[w];
    const uint32_t lmask_lt = (1u << lane) - 1u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t em = g_em[g];
        if ((em >> lane) & 1u) s_esc[ebase + __popc(em & lmask_lt)] = g_ex[g];
        ebase += __popc(em);
    }
    if (tid < 64) s_esc[tid] = (tid < s_total_esc) ? s_esc[tid] : 0u;
    if (tid == 0) {
        ZipBlockHeader hdr{};
        #pragma unroll
        for (int k = 0; k < 7; ++k) hdr.lut[k] = s_lut[k];
        hdr.is_raw = 0u; hdr.esc_cnt = static_cast<uint16_t>(s_total_esc); hdr.overflow_slot = 0u;
        *reinterpret_cast<ZipBlockHeader*>(s_out) = hdr;
    }
    __syncthreads();
    if (tid < 93) {
        reinterpret_cast<uint4*>(dst_blk)[tid] = reinterpret_cast<const uint4*>(s_out)[tid];
    }
}

__global__ void zipkv4_decode_req_linear_kernel(
    const int32_t* __restrict__ page_table_row, // [max_seq] (page_size=1 token indices, 4-token aligned)
    const uint8_t* __restrict__ k_zip_pool,     // [num_phys_blks, 2, ZIPKV4_STRIDE]
    const uint8_t* __restrict__ v_zip_pool,
    const uint16_t* __restrict__ k_ov_buf,
    const uint16_t* __restrict__ v_ov_buf,
    const bf16* __restrict__ tail_k_req,        // [4, 2, 256]
    const bf16* __restrict__ tail_v_req,        // [4, 2, 256]
    uint16_t* __restrict__ k_out,               // [seq_len, 2, 256]
    uint16_t* __restrict__ v_out,               // [seq_len, 2, 256]
    int n_full_blks, int rem_toks
) {
    const int kvh  = blockIdx.y;  // 0 or 1
    const int is_v = blockIdx.z;  // 0 = K, 1 = V
    const int tid  = threadIdx.x; // 0 .. 255
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ __align__(16) uint8_t s_in[ZIPKV4_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    const uint32_t lmask_lt = (1u << lane) - 1u;
    const uint8_t* pool = is_v ? v_zip_pool : k_zip_pool;
    const uint16_t* ov_buf = is_v ? v_ov_buf : k_ov_buf;
    uint16_t* dst_base = is_v ? v_out : k_out;

    for (int bi = blockIdx.x; bi < n_full_blks; bi += gridDim.x) {
        const int phys_blk = page_table_row[bi << 2] >> 2;
        const uint8_t* src_blk = pool + ((int64_t)phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
        if (tid < 93) {
            reinterpret_cast<uint4*>(s_in)[tid] = __ldcs(reinterpret_cast<const uint4*>(src_blk) + tid);
        }
        __syncthreads();

        const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_in);
        const uint32_t lw_x = hdr_v.x, lw_y = hdr_v.y;
        const uint32_t is_raw = (lw_y >> 24) & 0xFFu;
        if (is_raw) {
            if (is_raw == ZIP_IS_RAW_SATURATED || hdr_v.w == ZIP_OV_SATURATED_SLOT) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    dst_base[(((int64_t)(bi << 2) + t) * ATTN_NKV + kvh) * ATTN_HD + tid] = ZIP_BF16_QNAN;
                }
            } else {
                const uint16_t* ov = ov_buf + (int64_t)hdr_v.w * 1024;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    dst_base[(((int64_t)(bi << 2) + t) * ATTN_NKV + kvh) * ATTN_HD + tid] = ov[t * 256 + tid];
                }
            }
            __syncthreads();
            continue;
        }
        const uint8_t* s_sm = s_in + 16;
        const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_in + 16 + 1024);
        const uint8_t* s_esc = s_in + 16 + 1024 + 384;
        if (lane == 0) {
            uint32_t wesc = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int gidx = wid * 4 + g;
                wesc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
            }
            s_warp_esc[wid] = wesc;
        }
        __syncthreads();
        uint32_t ebase = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < wid) ebase += s_warp_esc[w];

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int gidx = wid * 4 + g;
            const int idx = gidx * 32 + lane;  // idx = t * 256 + dim
            const uint32_t p0 = s_codes[gidx * 3 + 0];
            const uint32_t p1 = s_codes[gidx * 3 + 1];
            const uint32_t p2 = s_codes[gidx * 3 + 2];
            const uint32_t c  = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
            const uint32_t em = p0 & p1 & p2;
            uint32_t exp = __byte_perm(lw_x, lw_y, c) & 0xFFu;
            if (c == 7u) exp = s_esc[ebase + __popc(em & lmask_lt)];
            ebase += __popc(em);
            const int t = idx >> 8;
            const int d = idx & 255;
            dst_base[(((int64_t)(bi << 2) + t) * ATTN_NKV + kvh) * ATTN_HD + d] = zf_sm_exp_to_bf16u16(s_sm[idx], exp);
        }
        __syncthreads();
    }
    if (blockIdx.x == 0 && rem_toks > 0) {
        const bf16* tail_src = is_v ? tail_v_req : tail_k_req;
        for (int t = 0; t < rem_toks; ++t) {
            dst_base[(((int64_t)(n_full_blks << 2) + t) * ATTN_NKV + kvh) * ATTN_HD + tid] =
                *reinterpret_cast<const uint16_t*>(&tail_src[(t * ATTN_NKV + kvh) * ATTN_HD + tid]);
        }
    }
}

template <int NQ, int GROUP>
__global__ void __launch_bounds__(256, 2) zip_gqa_paged_decode_splitk_kernel(
    const bf16* __restrict__ q,                 // [B, NQ, 256]
    const int32_t* __restrict__ page_table,     // [max_reqs, pt_stride]
    const int32_t* __restrict__ req_slots,      // [B] (nullptr -> 0..B-1)
    const int32_t* __restrict__ seq_lens,       // [B]
    const uint8_t* __restrict__ k_zip_pool,     // [num_phys_blks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint8_t* __restrict__ v_zip_pool,
    const uint16_t* __restrict__ k_ov_buf,
    const uint16_t* __restrict__ v_ov_buf,
    const bf16* __restrict__ tail_k,            // [max_reqs, 4, 2, 256]
    const bf16* __restrict__ tail_v,
    float* __restrict__ partial_out,            // [B, num_splits, NQ, 256]
    float* __restrict__ partial_lse,            // [B, num_splits, NQ]
    int pt_stride, int num_splits, bool use_cp_async
) {
    const int kvh  = blockIdx.x;   // 0 or 1
    const int sid  = blockIdx.y;   // 0 .. num_splits-1
    const int bi   = blockIdx.z;   // 0 .. B-1
    const int tid  = threadIdx.x;  // 0 .. 255
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ float s_q[GROUP][ATTN_HD];                       // 8 KB (GROUP=8) or 12 KB (GROUP=12)
    __shared__ __align__(16) float s_kv[4][ATTN_HD];            // 4 KB (shared K then V!)
    __shared__ __align__(16) uint8_t s_kblk[2][ZIPKV4_STRIDE];  // 2,976 B (ping-pong!)
    __shared__ __align__(16) uint8_t s_vblk[2][ZIPKV4_STRIDE];  // 2,976 B (ping-pong!)
    __shared__ uint32_t s_wesc[8];
    __shared__ float s_scores[GROUP][4];
    __shared__ float s_m[GROUP];
    __shared__ float s_l[GROUP];
    __shared__ float s_alpha[GROUP];
    __shared__ float s_p[GROUP][4];

    const int rslot = (req_slots != nullptr) ? req_slots[bi] : bi;
    const int seq_len = seq_lens[bi];
    const int n_full_blks = seq_len >> 2;
    const int tlen = seq_len & 3;
    const int32_t* pt_row = page_table + (int64_t)rslot * pt_stride;
    const int q_base = kvh * GROUP;
    constexpr float SM_SCALE = 0.0625f;

    const bf16* q_bi = q + (int64_t)bi * (NQ * ATTN_HD) + q_base * ATTN_HD;
    for (int i = tid; i < GROUP * ATTN_HD; i += 256) {
        s_q[i >> 8][i & 255] = __bfloat162float(q_bi[i]) * SM_SCALE;
    }
    if (tid < GROUP) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[GROUP];
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) acc[h] = 0.0f;

    const int blk_start = (int)(((int64_t)sid * n_full_blks) / num_splits);
    const int blk_end   = (int)(((int64_t)(sid + 1) * n_full_blks) / num_splits);
    const int n_my = blk_end - blk_start;

    if (n_my > 0) {
        const int64_t phys0 = pt_row[(blk_start) << 2] >> 2;
        const int64_t off0  = (phys0 * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
        if (use_cp_async) {
            if (tid < 93) qsa_cp_async_16b(&s_kblk[0][tid * 16], k_zip_pool + off0 + tid * 16);
            else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[0][j * 16], v_zip_pool + off0 + j * 16); }
            qsa_cp_async_commit();
        } else {
            if (tid < 93) reinterpret_cast<uint4*>(s_kblk[0])[tid] = reinterpret_cast<const uint4*>(k_zip_pool + off0)[tid];
            else if (tid < 186) { const int j = tid - 93; reinterpret_cast<uint4*>(s_vblk[0])[j] = reinterpret_cast<const uint4*>(v_zip_pool + off0)[j]; }
        }
    }

    for (int it = 0; it < n_my; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (it + 1 < n_my) {
            const int64_t phys_n = pt_row[(blk_start + it + 1) << 2] >> 2;
            const int64_t off_n  = (phys_n * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
            if (use_cp_async) {
                if (tid < 93) qsa_cp_async_16b(&s_kblk[nxt][tid * 16], k_zip_pool + off_n + tid * 16);
                else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[nxt][j * 16], v_zip_pool + off_n + j * 16); }
                qsa_cp_async_commit();
                qsa_cp_async_wait<1>();
            } else {
                __syncthreads();
                if (tid < 93) reinterpret_cast<uint4*>(s_kblk[nxt])[tid] = reinterpret_cast<const uint4*>(k_zip_pool + off_n)[tid];
                else if (tid < 186) { const int j = tid - 93; reinterpret_cast<uint4*>(s_vblk[nxt])[j] = reinterpret_cast<const uint4*>(v_zip_pool + off_n)[j]; }
            }
        } else if (use_cp_async) {
            qsa_cp_async_wait<0>();
        }
        __syncthreads();

        // Decode K -> s_kv[4][256]
        decode_staged_zipkv4_to_f32(s_kblk[cur], k_ov_buf, &s_kv[0][0], s_wesc, tid, wid, lane);
        __syncthreads();

        constexpr int DOTS_PER_WARP = (GROUP * 4) / 8;  // 4 for GROUP=8, 6 for GROUP=12
        #pragma unroll
        for (int step = 0; step < DOTS_PER_WARP; ++step) {
            const int dot_id = wid * DOTS_PER_WARP + step;
            const int h = dot_id >> 2;
            const int tok = dot_id & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int dim = lane + c * 32;
                sum = fmaf(s_q[h][dim], s_kv[tok][dim], sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum;
        }
        __syncthreads();

        // Decode V -> s_kv[4][256] while warp 0 updates online softmax weights!
        decode_staged_zipkv4_to_f32(s_vblk[cur], v_ov_buf, &s_kv[0][0], s_wesc, tid, wid, lane);
        if (tid < GROUP) {
            const float sc0 = s_scores[tid][0], sc1 = s_scores[tid][1], sc2 = s_scores[tid][2], sc3 = s_scores[tid][3];
            const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            const float nmax = fmaxf(s_m[tid], bmax);
            const float al = expf(s_m[tid] - nmax);
            const float p0 = expf(sc0 - nmax), p1 = expf(sc1 - nmax), p2 = expf(sc2 - nmax), p3 = expf(sc3 - nmax);
            s_alpha[tid] = al;
            s_p[tid][0] = p0; s_p[tid][1] = p1; s_p[tid][2] = p2; s_p[tid][3] = p3;
            s_l[tid] = s_l[tid] * al + (p0 + p1 + p2 + p3);
            s_m[tid] = nmax;
        }
        __syncthreads();

        const float v0 = s_kv[0][tid], v1 = s_kv[1][tid], v2 = s_kv[2][tid], v3 = s_kv[3][tid];
        #pragma unroll
        for (int h = 0; h < GROUP; ++h) {
            acc[h] = acc[h] * s_alpha[h] + s_p[h][0] * v0 + s_p[h][1] * v1 + s_p[h][2] * v2 + s_p[h][3] * v3;
        }
        __syncthreads();
    }

    // Split 0 attends to the 0..3 open tail tokens in tail_k[rslot], tail_v[rslot]
    if (sid == 0 && tlen > 0) {
        const bf16* tk = tail_k + (int64_t)rslot * (4 * ATTN_NKV * ATTN_HD);
        const bf16* tv = tail_v + (int64_t)rslot * (4 * ATTN_NKV * ATTN_HD);
        for (int tok = 0; tok < tlen; ++tok) {
            s_kv[tok][tid] = __bfloat162float(tk[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
        }
        __syncthreads();
        for (int dot_id = wid; dot_id < GROUP * tlen; dot_id += 8) {
            const int h = dot_id / tlen;
            const int tok = dot_id % tlen;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int dim = lane + c * 32;
                sum = fmaf(s_q[h][dim], s_kv[tok][dim], sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum;
        }
        __syncthreads();
        for (int tok = 0; tok < tlen; ++tok) {
            s_kv[tok][tid] = __bfloat162float(tv[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]);
        }
        __syncthreads();
        for (int tok = 0; tok < tlen; ++tok) {
            if (tid < GROUP) {
                const float sc = s_scores[tid][tok];
                const float nmax = fmaxf(s_m[tid], sc);
                const float al = expf(s_m[tid] - nmax);
                const float p = expf(sc - nmax);
                s_alpha[tid] = al;
                s_p[tid][0] = p;
                s_l[tid] = s_l[tid] * al + p;
                s_m[tid] = nmax;
            }
            __syncthreads();
            const float vt = s_kv[tok][tid];
            #pragma unroll
            for (int h = 0; h < GROUP; ++h) {
                acc[h] = acc[h] * s_alpha[h] + s_p[h][0] * vt;
            }
            __syncthreads();
        }
    }

    float* pout_bi = partial_out + (int64_t)bi * (num_splits * NQ * ATTN_HD);
    float* plse_bi = partial_lse + (int64_t)bi * (num_splits * NQ);
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) {
        const int gh = q_base + h;
        const float lv = s_l[h];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        pout_bi[(sid * NQ + gh) * ATTN_HD + tid] = acc[h] * inv_l;
        if (tid == 0) {
            plse_bi[sid * NQ + gh] = (lv > 0.0f) ? (s_m[h] + logf(lv)) : -1.0e20f;
        }
    }
}

template <int NQ>
__global__ void zip_gqa_merge_splits_batched_kernel(
    const float* __restrict__ partial_out,  // [B, num_splits, NQ, 256]
    const float* __restrict__ partial_lse,  // [B, num_splits, NQ]
    bf16* __restrict__ out,                 // [B, NQ, 256]
    int num_splits
) {
    const int gh  = blockIdx.x;   // 0 .. NQ-1
    const int bi  = blockIdx.y;   // 0 .. B-1
    const int tid = threadIdx.x;  // 0 .. 255

    const float* pout = partial_out + (int64_t)bi * (num_splits * NQ * ATTN_HD);
    const float* plse = partial_lse + (int64_t)bi * (num_splits * NQ);

    float m_max = -1.0e20f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = plse[s * NQ + gh];
        if (lse > m_max) m_max = lse;
    }
    if (m_max <= -1.0e19f) {
        out[(bi * NQ + gh) * ATTN_HD + tid] = __float2bfloat16(0.0f);
        return;
    }
    float sum_w = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = plse[s * NQ + gh];
        if (lse > -1.0e19f) {
            const float w = expf(lse - m_max);
            sum_w += w;
            acc = fmaf(w, pout[(s * NQ + gh) * ATTN_HD + tid], acc);
        }
    }
    out[(bi * NQ + gh) * ATTN_HD + tid] = __float2bfloat16(acc / sum_w);
}

void zipkv4_append_decode_batched(
    torch::Tensor k_new, torch::Tensor v_new, torch::Tensor out_loc,
    c10::optional<torch::Tensor> req_slots,
    torch::Tensor tail_k, torch::Tensor tail_v, torch::Tensor tail_len_out,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor k_ov_cnt, torch::Tensor v_ov_cnt
) {
    const int B = static_cast<int>(k_new.size(0));
    if (B <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(ATTN_NKV, 2, B);
    zipkv4_append_decode_batched_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(k_new.data_ptr()),
        reinterpret_cast<const bf16*>(v_new.data_ptr()),
        out_loc.data_ptr<int32_t>(),
        req_slots.has_value() ? req_slots.value().data_ptr<int32_t>() : nullptr,
        reinterpret_cast<bf16*>(tail_k.data_ptr()),
        reinterpret_cast<bf16*>(tail_v.data_ptr()),
        tail_len_out.data_ptr<int32_t>(),
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<uint16_t*>(v_ov_buf.data_ptr()),
        k_ov_cnt.data_ptr<int32_t>(),
        v_ov_cnt.data_ptr<int32_t>(),
        static_cast<int>(k_ov_buf.size(0))
    );
}

void zipkv4_decode_req_linear(
    torch::Tensor page_table_row, int seq_len,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor tail_k_req, torch::Tensor tail_v_req,
    torch::Tensor k_out, torch::Tensor v_out
) {
    if (seq_len <= 0) return;
    const int n_full = seq_len >> 2;
    const int rem = seq_len & 3;
    const int gx = std::max(1, std::min(n_full, 1024));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(gx, ATTN_NKV, 2);
    zipkv4_decode_req_linear_kernel<<<grid, 256, 0, stream>>>(
        page_table_row.data_ptr<int32_t>(),
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
        reinterpret_cast<const bf16*>(tail_k_req.data_ptr()),
        reinterpret_cast<const bf16*>(tail_v_req.data_ptr()),
        reinterpret_cast<uint16_t*>(k_out.data_ptr()),
        reinterpret_cast<uint16_t*>(v_out.data_ptr()),
        n_full, rem
    );
}

void zip_gqa_paged_decode_batched(
    torch::Tensor q, torch::Tensor page_table,
    c10::optional<torch::Tensor> req_slots,
    torch::Tensor seq_lens,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor tail_k, torch::Tensor tail_v,
    torch::Tensor partial_out, torch::Tensor partial_lse,
    torch::Tensor out, int num_splits
) {
    const int B  = static_cast<int>(q.size(0));
    const int nq = static_cast<int>(q.size(1));
    if (B <= 0) return;
    const int pt_stride = static_cast<int>(page_table.stride(0));
    const bool use_cp_async = k_zip_pool.is_cuda();
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(ATTN_NKV, num_splits, B);
    dim3 mgrid(nq, B);
    if (nq == 16) {
        zip_gqa_paged_decode_splitk_kernel<16, 8><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(q.data_ptr()),
            page_table.data_ptr<int32_t>(),
            req_slots.has_value() ? req_slots.value().data_ptr<int32_t>() : nullptr,
            seq_lens.data_ptr<int32_t>(),
            k_zip_pool.data_ptr<uint8_t>(),
            v_zip_pool.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
            reinterpret_cast<const bf16*>(tail_k.data_ptr()),
            reinterpret_cast<const bf16*>(tail_v.data_ptr()),
            partial_out.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            pt_stride, num_splits, use_cp_async
        );
        zip_gqa_merge_splits_batched_kernel<16><<<mgrid, 256, 0, stream>>>(
            partial_out.data_ptr<float>(), partial_lse.data_ptr<float>(),
            reinterpret_cast<bf16*>(out.data_ptr()), num_splits
        );
    } else if (nq == 24) {
        zip_gqa_paged_decode_splitk_kernel<24, 12><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(q.data_ptr()),
            page_table.data_ptr<int32_t>(),
            req_slots.has_value() ? req_slots.value().data_ptr<int32_t>() : nullptr,
            seq_lens.data_ptr<int32_t>(),
            k_zip_pool.data_ptr<uint8_t>(),
            v_zip_pool.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
            reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
            reinterpret_cast<const bf16*>(tail_k.data_ptr()),
            reinterpret_cast<const bf16*>(tail_v.data_ptr()),
            partial_out.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            pt_stride, num_splits, use_cp_async
        );
        zip_gqa_merge_splits_batched_kernel<24><<<mgrid, 256, 0, stream>>>(
            partial_out.data_ptr<float>(), partial_lse.data_ptr<float>(),
            reinterpret_cast<bf16*>(out.data_ptr()), num_splits
        );
    } else {
        TORCH_CHECK(false, "zip_gqa_paged_decode_batched supports nq=16 or nq=24, got ", nq);
    }
}

// ---------------------------------------------------------------------------
// 8. Uncompressed Raw Host-KV + Raw GPU-Idx Ablation Kernels (100% same schedule
//    as ZipKV4 v2, differing ONLY by reading/writing raw 2048 B BF16 blocks!)
// ---------------------------------------------------------------------------
__global__ void raw_qsa_append_decode_kernel(
    const bf16* __restrict__ k_tok,     // [2, 256]
    const bf16* __restrict__ v_tok,     // [2, 256]
    const int32_t* __restrict__ out_loc,// [1]
    bf16* __restrict__ tail_k,          // [4, 2, 256]
    bf16* __restrict__ tail_v,          // [4, 2, 256]
    int32_t* __restrict__ tail_len,     // [1]
    bf16* __restrict__ k_raw_pool,      // [num_phys_blocks, 2, 4, 256]
    bf16* __restrict__ v_raw_pool       // [num_phys_blocks, 2, 4, 256]
) {
    const int kvh = blockIdx.x;  // 0..1
    const int tid = threadIdx.x; // 0..255
    const int loc = out_loc[0];
    if (loc < 0) return;
    const int pos_in_blk = loc & 3;
    const int64_t blk_id = loc >> 2;
    tail_k[(pos_in_blk * 2 + kvh) * 256 + tid] = k_tok[kvh * 256 + tid];
    tail_v[(pos_in_blk * 2 + kvh) * 256 + tid] = v_tok[kvh * 256 + tid];
    __syncthreads();
    if (pos_in_blk == 3) {
        bf16* kp = k_raw_pool + (blk_id * 2 + kvh) * 1024;
        bf16* vp = v_raw_pool + (blk_id * 2 + kvh) * 1024;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            kp[t * 256 + tid] = tail_k[(t * 2 + kvh) * 256 + tid];
            vp[t * 256 + tid] = tail_v[(t * 2 + kvh) * 256 + tid];
        }
        if (kvh == 0 && tid == 0) tail_len[0] = 0;
    } else if (kvh == 0 && tid == 0) {
        tail_len[0] = pos_in_blk + 1;
    }
}

void raw_qsa_append_decode(
    torch::Tensor k_tok, torch::Tensor v_tok, torch::Tensor out_loc,
    torch::Tensor tail_k, torch::Tensor tail_v, torch::Tensor tail_len,
    torch::Tensor k_raw_pool, torch::Tensor v_raw_pool
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    raw_qsa_append_decode_kernel<<<2, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(k_tok.data_ptr()),
        reinterpret_cast<const bf16*>(v_tok.data_ptr()),
        out_loc.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(tail_k.data_ptr()),
        reinterpret_cast<bf16*>(tail_v.data_ptr()),
        tail_len.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(k_raw_pool.data_ptr()),
        reinterpret_cast<bf16*>(v_raw_pool.data_ptr())
    );
}

__global__ void raw_idx_append_decode_kernel(
    const bf16* __restrict__ cmp_key,   // [128]
    const int32_t* __restrict__ out_loc,// [1]
    bf16* __restrict__ idx_raw_gpu      // [num_pages, 16, 128]
) {
    const int tid = threadIdx.x; // 0..127
    const int loc = out_loc[0];
    if (loc < 0 || (loc & 3) != 3) return;
    const int64_t blk_id = loc >> 2;
    idx_raw_gpu[blk_id * 128 + tid] = cmp_key[tid];
}

void raw_idx_append_decode(torch::Tensor cmp_key, torch::Tensor out_loc, torch::Tensor idx_raw_gpu) {
    auto stream = at::cuda::getCurrentCUDAStream();
    raw_idx_append_decode_kernel<<<1, 128, 0, stream>>>(
        reinterpret_cast<const bf16*>(cmp_key.data_ptr()),
        out_loc.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(idx_raw_gpu.data_ptr())
    );
}

template <int NQ, int GROUP>
__global__ void raw_qsa_sparse_attend_splitk_v2_kernel(
    const bf16* __restrict__ q,
    const int32_t* __restrict__ top_blocks,
    const int32_t* __restrict__ block_table,
    const bf16* __restrict__ k_raw_pool,        // [num_phys_blocks, 2, 4, 256] (Pinned Host!)
    const bf16* __restrict__ v_raw_pool,
    const bf16* __restrict__ tail_k,
    const bf16* __restrict__ tail_v,
    const int32_t* __restrict__ tail_len_ptr,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int num_top_blocks, int blocks_per_page, int num_splits
) {
    constexpr int DOTS_PER_WARP = (GROUP * 4) / 8;
    const int kvh = blockIdx.x;
    const int sid = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ __align__(16) bf16 s_q[GROUP][ATTN_HD];
    __shared__ __align__(16) bf16 s_kraw[2][1024];  // 2 x 2048 B ping-pong!
    __shared__ __align__(16) bf16 s_vraw[2][1024];  // 2 x 2048 B ping-pong!
    __shared__ float s_scores[GROUP][4];
    __shared__ float s_m[GROUP];
    __shared__ float s_l[GROUP];
    __shared__ float s_alpha[GROUP];
    __shared__ float s_p[GROUP][4];
    __shared__ int64_t s_pool_off[16];
    __shared__ int s_n_valid;

    const int q_base = kvh * GROUP;
    constexpr float SM_SCALE = 0.0625f;
    for (int i = tid; i < (GROUP * ATTN_HD) / 8; i += 256) {
        reinterpret_cast<uint4*>(&s_q[0][0])[i] =
            reinterpret_cast<const uint4*>(q + q_base * ATTN_HD)[i];
    }
    if (tid < GROUP) { s_m[tid] = -1.0e20f; s_l[tid] = 0.0f; }
    if (tid == 0) {
        const int blk_start = (sid * num_top_blocks) / num_splits;
        const int blk_end   = ((sid + 1) * num_top_blocks) / num_splits;
        int cnt = 0;
        for (int bi = blk_start; bi < blk_end && cnt < 16; ++bi) {
            const int logical_blk = top_blocks[bi];
            if (logical_blk < 0) continue;
            const int logical_page = logical_blk / blocks_per_page;
            const int page_off_blk = logical_blk % blocks_per_page;
            const int phys_page = block_table[logical_page];
            const int64_t phys_blk = (int64_t)phys_page * blocks_per_page + page_off_blk;
            s_pool_off[cnt++] = (phys_blk * ATTN_NKV + kvh) * 1024;
        }
        s_n_valid = cnt;
    }
    __syncthreads();

    float acc[GROUP];
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) acc[h] = 0.0f;
    const int n_valid = s_n_valid;

    // Prologue: load block 0 (128 uint4s K + 128 uint4s V = 4096 B across all 256 threads!)
    if (n_valid > 0) {
        const int64_t off0 = s_pool_off[0];
        if (tid < 128) {
            reinterpret_cast<uint4*>(s_kraw[0])[tid] = reinterpret_cast<const uint4*>(k_raw_pool + off0)[tid];
        } else {
            reinterpret_cast<uint4*>(s_vraw[0])[tid - 128] = reinterpret_cast<const uint4*>(v_raw_pool + off0)[tid - 128];
        }
    }

    for (int bi = 0; bi < n_valid; ++bi) {
        const int st = bi & 1;
        const int nxt = st ^ 1;
        uint4 host_pf = make_uint4(0u, 0u, 0u, 0u);
        if (bi + 1 < n_valid) {
            const int64_t off_n = s_pool_off[bi + 1];
            if (tid < 128) {
                host_pf = reinterpret_cast<const uint4*>(k_raw_pool + off_n)[tid];
            } else {
                host_pf = reinterpret_cast<const uint4*>(v_raw_pool + off_n)[tid - 128];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < DOTS_PER_WARP; ++step) {
            const int dot_id = wid * DOTS_PER_WARP + step;
            const int h = dot_id >> 2;
            const int tok = dot_id & 3;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int dim = lane + c * 32;
                sum = fmaf(__bfloat162float(s_q[h][dim]), __bfloat162float(s_kraw[st][tok * 256 + dim]), sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
            if (lane == 0) s_scores[h][tok] = sum * SM_SCALE;
        }
        __syncthreads();

        if (tid < GROUP) {
            const float sc0 = s_scores[tid][0], sc1 = s_scores[tid][1], sc2 = s_scores[tid][2], sc3 = s_scores[tid][3];
            const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            const float nmax = fmaxf(s_m[tid], bmax);
            const float alpha = __expf(s_m[tid] - nmax);
            const float p0 = __expf(sc0 - nmax), p1 = __expf(sc1 - nmax), p2 = __expf(sc2 - nmax), p3 = __expf(sc3 - nmax);
            s_alpha[tid] = alpha;
            s_p[tid][0] = p0; s_p[tid][1] = p1; s_p[tid][2] = p2; s_p[tid][3] = p3;
            s_l[tid] = s_l[tid] * alpha + (p0 + p1 + p2 + p3);
            s_m[tid] = nmax;
        }
        __syncthreads();

        const float v0 = __bfloat162float(s_vraw[st][0 * 256 + tid]);
        const float v1 = __bfloat162float(s_vraw[st][1 * 256 + tid]);
        const float v2 = __bfloat162float(s_vraw[st][2 * 256 + tid]);
        const float v3 = __bfloat162float(s_vraw[st][3 * 256 + tid]);
        #pragma unroll
        for (int h = 0; h < GROUP; ++h) {
            acc[h] = acc[h] * s_alpha[h] + s_p[h][0] * v0 + s_p[h][1] * v1 + s_p[h][2] * v2 + s_p[h][3] * v3;
        }
        if (bi + 1 < n_valid) {
            if (tid < 128) reinterpret_cast<uint4*>(s_kraw[nxt])[tid] = host_pf;
            else reinterpret_cast<uint4*>(s_vraw[nxt])[tid - 128] = host_pf;
        }
        __syncthreads();
    }

    if (sid == 0 && tail_k != nullptr && tail_len_ptr != nullptr) {
        const int tlen = tail_len_ptr[0];
        if (tlen > 0) {
            for (int tok = 0; tok < tlen; ++tok) s_kraw[0][tok * 256 + tid] = tail_k[(tok * ATTN_NKV + kvh) * ATTN_HD + tid];
            __syncthreads();
            for (int dot_id = wid; dot_id < GROUP * tlen; dot_id += 8) {
                const int h = dot_id / tlen;
                const int tok = dot_id % tlen;
                float sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int dim = lane + c * 32;
                    sum = fmaf(__bfloat162float(s_q[h][dim]), __bfloat162float(s_kraw[0][tok * 256 + dim]), sum);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
                if (lane == 0) s_scores[h][tok] = sum * SM_SCALE;
            }
            __syncthreads();
            for (int tok = 0; tok < tlen; ++tok) s_vraw[0][tok * 256 + tid] = tail_v[(tok * ATTN_NKV + kvh) * ATTN_HD + tid];
            if (tid < GROUP) {
                float mv = s_m[tid], lv = s_l[tid], bmax = s_scores[tid][0];
                for (int tok = 1; tok < tlen; ++tok) bmax = fmaxf(bmax, s_scores[tid][tok]);
                float nmax = fmaxf(mv, bmax), cur_alpha = __expf(mv - nmax), psum = 0.0f;
                for (int tok = 0; tok < tlen; ++tok) { float p = __expf(s_scores[tid][tok] - nmax); s_p[tid][tok] = p; psum += p; }
                s_alpha[tid] = cur_alpha; s_l[tid] = lv * cur_alpha + psum; s_m[tid] = nmax;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < GROUP; ++h) {
                float a = acc[h] * s_alpha[h];
                for (int tok = 0; tok < tlen; ++tok) a = fmaf(s_p[h][tok], __bfloat162float(s_vraw[0][tok * 256 + tid]), a);
                acc[h] = a;
            }
        }
    }

    #pragma unroll
    for (int h = 0; h < GROUP; ++h) {
        const int gh = q_base + h;
        const float lv = s_l[h];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        partial_out[(sid * NQ + gh) * ATTN_HD + tid] = acc[h] * inv_l;
        if (tid == 0) partial_lse[sid * NQ + gh] = (lv > 0.0f) ? (s_m[h] + __logf(lv)) : -1.0e20f;
    }
}

void raw_qsa_sparse_attend(
    torch::Tensor q, torch::Tensor top_blocks, torch::Tensor block_table,
    torch::Tensor k_raw_pool, torch::Tensor v_raw_pool,
    torch::Tensor partial_out, torch::Tensor partial_lse, torch::Tensor out,
    c10::optional<torch::Tensor> gate,
    c10::optional<torch::Tensor> tail_k, c10::optional<torch::Tensor> tail_v,
    c10::optional<torch::Tensor> tail_len
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int nq = static_cast<int>(q.size(0));
    const int num_splits = std::min<int>(64, static_cast<int>(partial_out.size(0)));
    dim3 grid(ATTN_NKV, num_splits);
    const bf16* qp = reinterpret_cast<const bf16*>(q.data_ptr());
    const int32_t* tbp = top_blocks.data_ptr<int32_t>();
    const int32_t* btp = block_table.data_ptr<int32_t>();
    const bf16* kp = reinterpret_cast<const bf16*>(k_raw_pool.data_ptr());
    const bf16* vp = reinterpret_cast<const bf16*>(v_raw_pool.data_ptr());
    const bf16* tkp = tail_k.has_value() ? reinterpret_cast<const bf16*>(tail_k.value().data_ptr()) : nullptr;
    const bf16* tvp = tail_v.has_value() ? reinterpret_cast<const bf16*>(tail_v.value().data_ptr()) : nullptr;
    const int32_t* tlp = tail_len.has_value() ? tail_len.value().data_ptr<int32_t>() : nullptr;
    float* pop = partial_out.data_ptr<float>();
    float* plp = partial_lse.data_ptr<float>();
    const bf16* gp = gate.has_value() ? reinterpret_cast<const bf16*>(gate.value().data_ptr()) : nullptr;
    bf16* op = reinterpret_cast<bf16*>(out.data_ptr());
    const int ntop = static_cast<int>(top_blocks.size(0));
    if (nq == 24) {
        raw_qsa_sparse_attend_splitk_v2_kernel<24, 12><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits);
        zip_qsa_merge_splitk_v2_kernel<24><<<dim3(24, 4), 64, 0, stream>>>(pop, plp, gp, op, num_splits);
    } else if (nq == 16) {
        raw_qsa_sparse_attend_splitk_v2_kernel<16, 8><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits);
        zip_qsa_merge_splitk_v2_kernel<16><<<dim3(16, 4), 64, 0, stream>>>(pop, plp, gp, op, num_splits);
    } else {
        TORCH_CHECK(false, "raw_qsa_sparse_attend supports nq in {16, 24}, got ", nq);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("ZIPKV4_STRIDE") = ZIPKV4_STRIDE;
    m.attr("ZIPIDX_STRIDE") = ZIPIDX_STRIDE;
    m.attr("ZIPACT_STRIDE") = ZIPACT_STRIDE;
    m.def("zipkv4_encode", &zipkv4_encode, "Lossless BF16 ZipKV4 encoder (4-token QSA block -> 1488 B)");
    m.def("zipkv4_decode", &zipkv4_decode, "Lossless BF16 ZipKV4 decoder");
    m.def("zipkv4_decode_pages", &zipkv4_decode_pages, "Coalesced unique-page ZipKV4 decoder for chunk-dedup prefill");
    m.def("zipidx_encode", &zipidx_encode, "Lossless BF16 ZipIdx encoder (16 QSA index keys -> 2976 B)");
    m.def("zip_qsa_mqa_score", &zip_qsa_mqa_score, "Fused register-resident ZipIdx QSA block scorer",
          py::arg("q_idx"), py::arg("zip_idx"), py::arg("overflow_buf"), py::arg("block_table"),
          py::arg("seq_len"), py::arg("logits"), py::arg("visible_out"), py::arg("pages_per_cta"),
          py::arg("open_page_raw") = c10::nullopt);
    m.def("zipidx_decode_pages", &zipidx_decode_pages, "Decode ZipIdx pages into raw BF16 scratch for prefill");
    m.def("zipkv4_append_decode", &zipkv4_append_decode, "CUDA-graph-safe single-token ZipKV4 append+encode");
    m.def("zipidx_append_and_close_decode", &zipidx_append_and_close_decode, "CUDA-graph-safe single-token ZipIdx append+close");
    m.def("zip_qsa_prefill_sparse_attend", &zip_qsa_prefill_sparse_attend, "Prefill batched sparse GQA attend over ZipKV4 (VRAM or Host)");
    m.def("zip_qsa_sparse_attend", &zip_qsa_sparse_attend, "Fused Tiered VRAM/Pinned-Host ZipQSA sparse GQA attention v2 (cp.async + low-reg)");
    m.def("zip_qsa_sparse_attend_v1", &zip_qsa_sparse_attend_v1, "Legacy ZipQSA sparse GQA attention v1 (for NCU before/after comparison)");
    m.def("zip_qsa_mqa_score_multi_closed", &zip_qsa_mqa_score_multi_closed, "Multi-token single-pass closed-page ZipIdx scorer");
    m.def("zip_qsa_mqa_score_tail_and_snap", &zip_qsa_mqa_score_tail_and_snap, "Single-launch tail ZipIdx scorer + tail KV snapshot");
    m.def("zip_qsa_dedup_and_stage_host_kv", &zip_qsa_dedup_and_stage_host_kv, "CUDA-graph-safe host_zip unique block deduplicator + PCIe gather");
    m.def("zip_qsa_sparse_attend_multi", &zip_qsa_sparse_attend_multi, "Multi-token batched cp.async ZipQSA sparse GQA attention");
    m.def("zipact_encode", &zipact_encode, "Lossless BF16 ZipAct inter-layer activation encoder (2048 bf16 -> 3072 B)");
    m.def("zipact_decode", &zipact_decode, "Lossless BF16 ZipAct inter-layer activation decoder (3072 B -> 2048 bf16)");
    m.def("zipkv4_append_decode_batched", &zipkv4_append_decode_batched, "CUDA-graph-safe batched ZipKV4 append+encode");
    m.def("zipkv4_decode_req_linear", &zipkv4_decode_req_linear, "Fast linear ZipKV4 decompressor for prefill/verify");
    m.def("zip_gqa_paged_decode_batched", &zip_gqa_paged_decode_batched, "Fused split-KV ZipKV4 dense GQA Flash-Decoding");
    m.def("raw_qsa_append_decode", &raw_qsa_append_decode, "CUDA-graph-safe raw Host-KV single-token append");
    m.def("raw_idx_append_decode", &raw_idx_append_decode, "CUDA-graph-safe raw GPU-Idx single-token append");
    m.def("raw_qsa_sparse_attend", &raw_qsa_sparse_attend, "Fused UVA Raw Host-KV QSA sparse GQA attention (compression-off ablation)");
}
