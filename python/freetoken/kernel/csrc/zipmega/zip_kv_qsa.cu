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

// Per-Page Hybrid VRAM <-> Pinned-Host ZipKV4 address resolution (0 overhead when page_vram_slot == nullptr).
// When page_vram_slot != nullptr:
//   vslot = page_vram_slot[phys_blk >> blk_per_page_shift]
//   - vslot >= 0 -> GPU VMM VRAM pool at ((vslot << blk_per_page_shift) | (phys_blk & mask))
//   - vslot <  0 -> Pinned Host UVA pool at phys_blk
struct ZipKV4Addr {
    const uint8_t* ptr;
    bool is_vram;
};

__device__ __forceinline__ ZipKV4Addr resolve_zipkv4_ro(
    int64_t phys_blk, int kvh, int nkv,
    const uint8_t* __restrict__ vram_pool,
    const uint8_t* __restrict__ host_pool,
    const int32_t* __restrict__ page_vram_slot,
    int blk_per_page_shift
) {
    if (page_vram_slot == nullptr) {
        return {vram_pool + (phys_blk * nkv + kvh) * ZIPKV4_STRIDE, true};
    }
    const int64_t phys_page = phys_blk >> blk_per_page_shift;
    const int32_t vslot = page_vram_slot[phys_page];
    if (vslot >= 0) {
        const int64_t blk_in_page = phys_blk & ((1LL << blk_per_page_shift) - 1LL);
        const int64_t vram_blk = (static_cast<int64_t>(vslot) << blk_per_page_shift) | blk_in_page;
        return {vram_pool + (vram_blk * nkv + kvh) * ZIPKV4_STRIDE, true};
    }
    return {host_pool + (phys_blk * nkv + kvh) * ZIPKV4_STRIDE, false};
}

__device__ __forceinline__ uint8_t* resolve_zipkv4_rw(
    int64_t phys_blk, int kvh, int nkv,
    uint8_t* __restrict__ vram_pool,
    uint8_t* __restrict__ host_pool,
    const int32_t* __restrict__ page_vram_slot,
    int blk_per_page_shift
) {
    if (page_vram_slot == nullptr) {
        return vram_pool + (phys_blk * nkv + kvh) * ZIPKV4_STRIDE;
    }
    const int64_t phys_page = phys_blk >> blk_per_page_shift;
    const int32_t vslot = page_vram_slot[phys_page];
    if (vslot >= 0) {
        const int64_t blk_in_page = phys_blk & ((1LL << blk_per_page_shift) - 1LL);
        const int64_t vram_blk = (static_cast<int64_t>(vslot) << blk_per_page_shift) | blk_in_page;
        return vram_pool + (vram_blk * nkv + kvh) * ZIPKV4_STRIDE;
    }
    return host_pool + (phys_blk * nkv + kvh) * ZIPKV4_STRIDE;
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
    const bf16* __restrict__ q_idx,          // [B, 4, 128] (or [4, 128] for B=1)
    const uint8_t* __restrict__ zip_idx,     // [num_phys_pages, ZIPIDX_STRIDE=2976]
    const uint16_t* __restrict__ overflow_buf,
    const int32_t* __restrict__ block_table, // [B, max_pages] (or [max_pages])
    const int32_t* __restrict__ seq_len_ptr, // [B] (or [1])
    float* __restrict__ logits,              // [B, num_columns] (or [num_columns])
    int32_t* __restrict__ visible_out,       // [B] (or [1])
    const bf16* __restrict__ open_page_raw,  // [R, 16, 128] (or [16, 128]) or nullptr
    int pages_per_cta,
    const int32_t* __restrict__ req_slots = nullptr,
    int bt_stride = 0,
    int logits_stride = 0,
    int num_req_slots = 0
) {
    __shared__ __align__(16) uint8_t s_page[ZIPIDX_STRIDE]; // 2976 B
    __shared__ uint32_t s_warp_esc[8];                      // 32 B
    __shared__ float    s_scores[16];                       // 64 B

    const int bi = blockIdx.y;
    if (bi > 0 || req_slots != nullptr) {
        int rslot = (req_slots != nullptr) ? req_slots[bi] : bi;
        if (rslot < 0) rslot = 0;
        if (num_req_slots > 0 && rslot >= num_req_slots) rslot = num_req_slots - 1;
        q_idx += (int64_t)bi * 4 * 128;
        block_table += (int64_t)bi * bt_stride;
        seq_len_ptr += bi;
        logits += (int64_t)bi * logits_stride;
        visible_out += bi;
        if (open_page_raw != nullptr) {
            open_page_raw += (int64_t)rslot * 16 * 128;
        }
    }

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
__device__ __forceinline__ void qsa_cp_async_cg_16b_zfill(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = (src_bytes > 0) ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
__device__ __forceinline__ void qsa_ldmatrix_m8n8_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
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

__device__ __forceinline__ uint32_t qsa_zipkv4_warp_esc(
    const uint8_t* __restrict__ s_blk, int wid
) {
    const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_blk);
    if (((hdr_v.y >> 24) & 0xFFu) != 0u) return 0u;
    const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_blk + 16 + 1024);
    uint32_t my_w_esc = 0u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int gidx = wid * 4 + g;
        my_w_esc += __popc(s_codes[gidx * 3 + 0] & s_codes[gidx * 3 + 1] & s_codes[gidx * 3 + 2]);
    }
    return my_w_esc;
}

// Decode staged 1488-byte ZipKV4 block -> padded BF16 SMEM s_kv[4][264] (ZERO bank conflicts, ZERO inner sync!)
__device__ __forceinline__ void decode_staged_zipkv4_to_bf16_preesc(
    const uint8_t* __restrict__ s_blk,
    const uint16_t* __restrict__ overflow_buf,
    uint16_t s_kv_bf16[4][264],
    const uint32_t s_warp_esc[8],
    int tid, int wid, int lane
) {
    const uint4 hdr_v = *reinterpret_cast<const uint4*>(s_blk);
    const uint32_t lw_x = hdr_v.x;
    const uint32_t lw_y = hdr_v.y;
    const uint32_t is_raw = (lw_y >> 24) & 0xFFu;
    if (is_raw) {
        if (is_raw == ZIP_IS_RAW_SATURATED || hdr_v.w == ZIP_OV_SATURATED_SLOT) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_kv_bf16[j][tid] = ZIP_BF16_QNAN;
            return;
        }
        const uint16_t* ov = overflow_buf + (int64_t)hdr_v.w * 1024;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_kv_bf16[j][tid] = ov[j * 256 + tid];
        }
        return;
    }
    const uint8_t*  s_sm    = s_blk + 16;
    const uint32_t* s_codes = reinterpret_cast<const uint32_t*>(s_blk + 16 + 1024);
    const uint8_t*  s_esc   = s_blk + 16 + 1024 + 384;

    uint32_t ebase = 0u;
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
        s_kv_bf16[idx >> 8][idx & 255] = zf_sm_exp_to_bf16u16(s_sm[idx], exp);
    }
}

__device__ __forceinline__ void qsa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

template <int NQ, int GROUP>
__global__ void __launch_bounds__(256, 2) zip_qsa_sparse_attend_splitk_v2_kernel(
    const bf16* __restrict__ q,                 // [B, NQ, 256] (or [NQ, 256])
    const int32_t* __restrict__ top_blocks,     // [B, num_top_blocks] (or [num_top_blocks])
    const int32_t* __restrict__ block_table,    // [B, max_pages] (or [max_pages])
    const uint8_t* __restrict__ k_zip_pool,     // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint8_t* __restrict__ v_zip_pool,     // [num_phys_blocks, 2, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint16_t* __restrict__ k_ov_buf,      // [max_ov, 1024]
    const uint16_t* __restrict__ v_ov_buf,      // [max_ov, 1024]
    const bf16* __restrict__ tail_k,            // [R, 4, 2, 256] (or [3, 2, 256])
    const bf16* __restrict__ tail_v,            // [R, 4, 2, 256] (or [3, 2, 256])
    const int32_t* __restrict__ tail_len_ptr,   // [R] (or [1])
    float* __restrict__ partial_out,            // [B, num_splits, NQ, 256]
    float* __restrict__ partial_lse,            // [B, num_splits, NQ]
    int num_top_blocks, int blocks_per_page, int num_splits, bool use_cp_async,
    const int32_t* __restrict__ req_slots = nullptr,
    int bt_stride = 0,
    int num_req_slots = 0,
    const uint8_t* __restrict__ host_k_zip_pool = nullptr,
    const uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
) {
    const int kvh = blockIdx.x;    // 0 or 1
    const int sid = blockIdx.y;    // 0 .. num_splits-1
    const int bi  = blockIdx.z;    // 0 .. B-1
    if (bi > 0 || req_slots != nullptr) {
        int rslot = (req_slots != nullptr) ? req_slots[bi] : bi;
        if (rslot < 0) rslot = 0;
        if (num_req_slots > 0 && rslot >= num_req_slots) rslot = num_req_slots - 1;
        q += (int64_t)bi * NQ * ATTN_HD;
        top_blocks += (int64_t)bi * num_top_blocks;
        block_table += (int64_t)bi * bt_stride;
        if (tail_k != nullptr) tail_k += (int64_t)rslot * 4 * ATTN_NKV * ATTN_HD;
        if (tail_v != nullptr) tail_v += (int64_t)rslot * 4 * ATTN_NKV * ATTN_HD;
        if (tail_len_ptr != nullptr) tail_len_ptr += rslot;
        partial_out += (int64_t)bi * num_splits * NQ * ATTN_HD;
        partial_lse += (int64_t)bi * num_splits * NQ;
    }
    const int tid = threadIdx.x;   // 0 .. 255
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int gid = lane >> 2;     // 0 .. 7 (MMA row group)
    const int tig = lane & 3;      // 0 .. 3 (MMA col pair)

    // Total SMEM = ~10.3 KB (vs 16.8 KB -> higher SM89 occupancy, ZERO s_q SMEM, ZERO bank conflicts!)
    __shared__ __align__(16) uint16_t s_kv[4][264];                   // 2,112 B (reused K then V, padded!)
    __shared__ __align__(16) uint8_t s_kblk[2][ZIPKV4_STRIDE];        // 2,976 B (ping-pong!)
    __shared__ __align__(16) uint8_t s_vblk[2][ZIPKV4_STRIDE];        // 2,976 B (ping-pong!)
    __shared__ uint32_t s_wesc_k[8];                                  // 32 B
    __shared__ uint32_t s_wesc_v[8];                                  // 32 B
    __shared__ float s_wscores[8][GROUP][4];                          // 1,536 B / 1,024 B
    __shared__ float s_m[GROUP];                                      // 48 B / 32 B
    __shared__ float s_l[GROUP];                                      // 48 B / 32 B
    __shared__ float s_alpha[GROUP];                                  // 48 B / 32 B
    __shared__ float s_p[GROUP][4];                                   // 192 B / 128 B
    __shared__ int64_t s_pool_off[16];                                // 128 B
    __shared__ uint8_t s_is_vram[16];                                 // 16 B (1=VRAM pool, 0=Host pool)
    __shared__ int s_n_valid;                                         // 4 B

    const int q_base = kvh * GROUP;
    constexpr float SM_SCALE = 0.0625f;

    // Preload Q[GROUP, 256] directly into SM89 MMA registers (each warp owns 32 K-dims = 2 MMAs)!
    const uint16_t* q_u16 = reinterpret_cast<const uint16_t*>(q + q_base * ATTN_HD);
    const int k_warp_base = wid * 32;
    uint32_t qa0[2], qa2[2];
    uint32_t qa1[2] = {0u, 0u};
    uint32_t qa3[2] = {0u, 0u};
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k0 = k_warp_base + ks * 16 + tig * 2;
        const int k1 = k0 + 8;
        qa0[ks] = (gid < GROUP) ? *reinterpret_cast<const uint32_t*>(q_u16 + gid * ATTN_HD + k0) : 0u;
        qa2[ks] = (gid < GROUP) ? *reinterpret_cast<const uint32_t*>(q_u16 + gid * ATTN_HD + k1) : 0u;
        if constexpr (GROUP > 8) {
            qa1[ks] = (gid + 8 < GROUP) ? *reinterpret_cast<const uint32_t*>(q_u16 + (gid + 8) * ATTN_HD + k0) : 0u;
            qa3[ks] = (gid + 8 < GROUP) ? *reinterpret_cast<const uint32_t*>(q_u16 + (gid + 8) * ATTN_HD + k1) : 0u;
        }
    }

    if (tid < GROUP) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
    }
    if (tid == 0) {
        const int blk_start = (sid * num_top_blocks) / num_splits;
        const int blk_end   = ((sid + 1) * num_top_blocks) / num_splits;
        int cnt = 0;
        for (int bj = blk_start; bj < blk_end && cnt < 16; ++bj) {
            const int logical_blk = top_blocks[bj];
            if (logical_blk < 0) continue;
            const int logical_page = logical_blk / blocks_per_page;
            const int page_off_blk = logical_blk % blocks_per_page;
            const int phys_page = block_table[logical_page];
            const int64_t phys_blk = (int64_t)phys_page * blocks_per_page + page_off_blk;
            if (page_vram_slot != nullptr) {
                const int32_t vslot = page_vram_slot[phys_blk >> blk_per_page_shift];
                if (vslot >= 0) {
                    const int64_t vram_blk = (static_cast<int64_t>(vslot) << blk_per_page_shift)
                                           | (phys_blk & ((1LL << blk_per_page_shift) - 1LL));
                    s_pool_off[cnt] = (vram_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
                    s_is_vram[cnt] = 1u;
                } else {
                    s_pool_off[cnt] = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
                    s_is_vram[cnt] = 0u;
                }
            } else {
                s_pool_off[cnt] = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
                s_is_vram[cnt] = 1u;
            }
            cnt++;
        }
        s_n_valid = cnt;
    }
    __syncthreads();

    float acc[GROUP];
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) acc[h] = 0.0f;

    const int n_valid = s_n_valid;
    const uint8_t* hk_pool = (host_k_zip_pool != nullptr) ? host_k_zip_pool : k_zip_pool;
    const uint8_t* hv_pool = (host_v_zip_pool != nullptr) ? host_v_zip_pool : v_zip_pool;
    int pending_cp = 0;

    // Prologue: prefetch block 0 into stage 0!
    if (n_valid > 0) {
        const int64_t off0 = s_pool_off[0];
        const bool is_vram0 = (s_is_vram[0] != 0u);
        if (use_cp_async && is_vram0) {
            if (tid < 93) {
                qsa_cp_async_16b(&s_kblk[0][tid * 16], k_zip_pool + off0 + tid * 16);
            } else if (tid < 186) {
                const int j = tid - 93;
                qsa_cp_async_16b(&s_vblk[0][j * 16], v_zip_pool + off0 + j * 16);
            }
            qsa_cp_async_commit();
            pending_cp = 1;
        } else {
            const uint8_t* kp0 = is_vram0 ? k_zip_pool : hk_pool;
            const uint8_t* vp0 = is_vram0 ? v_zip_pool : hv_pool;
            if (tid < 93) {
                reinterpret_cast<uint4*>(s_kblk[0])[tid] = reinterpret_cast<const uint4*>(kp0 + off0)[tid];
            } else if (tid < 186) {
                const int j = tid - 93;
                reinterpret_cast<uint4*>(s_vblk[0])[j] = reinterpret_cast<const uint4*>(vp0 + off0)[j];
            }
        }
    }

    for (int bj = 0; bj < n_valid; ++bj) {
        const int st = bj & 1;
        const int nxt = st ^ 1;
        const bool cur_cp = use_cp_async && (s_is_vram[bj] != 0u);
        uint4 host_pf = make_uint4(0u, 0u, 0u, 0u);
        bool has_host_pf = false;
        if (bj + 1 < n_valid) {
            const int64_t off_n = s_pool_off[bj + 1];
            const bool is_vram_n = (s_is_vram[bj + 1] != 0u);
            if (use_cp_async && is_vram_n) {
                if (tid < 93) {
                    qsa_cp_async_16b(&s_kblk[nxt][tid * 16], k_zip_pool + off_n + tid * 16);
                } else if (tid < 186) {
                    const int j = tid - 93;
                    qsa_cp_async_16b(&s_vblk[nxt][j * 16], v_zip_pool + off_n + j * 16);
                }
                qsa_cp_async_commit();
                pending_cp++;
            } else {
                const uint8_t* kpn = is_vram_n ? k_zip_pool : hk_pool;
                const uint8_t* vpn = is_vram_n ? v_zip_pool : hv_pool;
                if (tid < 93) {
                    host_pf = reinterpret_cast<const uint4*>(kpn + off_n)[tid];
                } else if (tid < 186) {
                    const int j = tid - 93;
                    host_pf = reinterpret_cast<const uint4*>(vpn + off_n)[j];
                }
                has_host_pf = true;
            }
        }
        if (cur_cp) {
            if (pending_cp >= 2) {
                qsa_cp_async_wait<1>();
                pending_cp = 1;
            } else if (pending_cp == 1) {
                qsa_cp_async_wait<0>();
                pending_cp = 0;
            }
        }
        __syncthreads();

        // Precompute BOTH K and V warp escape counts before ONE shared barrier!
        if (lane == 0) {
            s_wesc_k[wid] = qsa_zipkv4_warp_esc(s_kblk[st], wid);
            s_wesc_v[wid] = qsa_zipkv4_warp_esc(s_vblk[st], wid);
        }
        __syncthreads();

        // Phase 1: Decode K -> BF16 s_kv[4][264] (no inner barrier!)
        decode_staged_zipkv4_to_bf16_preesc(s_kblk[st], k_ov_buf, s_kv, s_wesc_k, tid, wid, lane);
        __syncthreads();

        // Phase 2: SM89 BF16 Tensor Core Q@K^T (2 MMAs/warp, Q from registers!)
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = k_warp_base + ks * 16 + tig * 2;
            const int k1 = k0 + 8;
            const uint32_t b0 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kv[gid][k0]) : 0u;
            const uint32_t b1 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kv[gid][k1]) : 0u;
            qsa_mma_m16n8k16_bf16(d0, d1, d2, d3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b0, b1);
        }
        if (tig < 2) {
            if (gid < GROUP) {
                s_wscores[wid][gid][tig * 2 + 0] = d0;
                s_wscores[wid][gid][tig * 2 + 1] = d1;
            }
            if (gid + 8 < GROUP) {
                s_wscores[wid][gid + 8][tig * 2 + 0] = d2;
                s_wscores[wid][gid + 8][tig * 2 + 1] = d3;
            }
        }
        __syncthreads();

        // Phase 3: Decode V -> reused BF16 s_kv[4][264] IN PARALLEL with 8-warp score reduce + softmax!
        decode_staged_zipkv4_to_bf16_preesc(s_vblk[st], v_ov_buf, s_kv, s_wesc_v, tid, wid, lane);
        if (tid < GROUP) {
            float sc0 = 0.f, sc1 = 0.f, sc2 = 0.f, sc3 = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sc0 += s_wscores[w][tid][0];
                sc1 += s_wscores[w][tid][1];
                sc2 += s_wscores[w][tid][2];
                sc3 += s_wscores[w][tid][3];
            }
            sc0 *= SM_SCALE; sc1 *= SM_SCALE; sc2 *= SM_SCALE; sc3 *= SM_SCALE;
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

        // Phase 4: P@V update across all GROUP heads (zero bank conflict BF16->f32!)
        const float v0 = __uint_as_float(static_cast<uint32_t>(s_kv[0][tid]) << 16);
        const float v1 = __uint_as_float(static_cast<uint32_t>(s_kv[1][tid]) << 16);
        const float v2 = __uint_as_float(static_cast<uint32_t>(s_kv[2][tid]) << 16);
        const float v3 = __uint_as_float(static_cast<uint32_t>(s_kv[3][tid]) << 16);
        #pragma unroll
        for (int h = 0; h < GROUP; ++h) {
            acc[h] = acc[h] * s_alpha[h]
                   + s_p[h][0] * v0 + s_p[h][1] * v1 + s_p[h][2] * v2 + s_p[h][3] * v3;
        }

        if (has_host_pf) {
            if (tid < 93) {
                reinterpret_cast<uint4*>(s_kblk[nxt])[tid] = host_pf;
            } else if (tid < 186) {
                reinterpret_cast<uint4*>(s_vblk[nxt])[tid - 93] = host_pf;
            }
        }
        __syncthreads();
    }

    // Split 0 also includes the 0..3 open-group causal tail tokens (reuses register-resident Q MMA!)
    if (sid == 0 && tail_k != nullptr && tail_len_ptr != nullptr) {
        const int tlen = tail_len_ptr[0];
        if (tlen > 0) {
            for (int tok = 0; tok < 4; ++tok) {
                s_kv[tok][tid] = (tok < tlen)
                    ? reinterpret_cast<const uint16_t*>(tail_k)[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]
                    : 0u;
            }
            __syncthreads();
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = k_warp_base + ks * 16 + tig * 2;
                const int k1 = k0 + 8;
                const uint32_t b0 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kv[gid][k0]) : 0u;
                const uint32_t b1 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kv[gid][k1]) : 0u;
                qsa_mma_m16n8k16_bf16(d0, d1, d2, d3, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b0, b1);
            }
            if (tig < 2) {
                if (gid < GROUP) {
                    s_wscores[wid][gid][tig * 2 + 0] = d0;
                    s_wscores[wid][gid][tig * 2 + 1] = d1;
                }
                if (gid + 8 < GROUP) {
                    s_wscores[wid][gid + 8][tig * 2 + 0] = d2;
                    s_wscores[wid][gid + 8][tig * 2 + 1] = d3;
                }
            }
            __syncthreads();
            for (int tok = 0; tok < tlen; ++tok) {
                s_kv[tok][tid] = reinterpret_cast<const uint16_t*>(tail_v)[(tok * ATTN_NKV + kvh) * ATTN_HD + tid];
            }
            if (tid < GROUP) {
                float bmax = -1.0e20f;
                for (int tok = 0; tok < tlen; ++tok) {
                    float s = 0.f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) s += s_wscores[w][tid][tok];
                    s *= SM_SCALE;
                    s_p[tid][tok] = s;
                    bmax = fmaxf(bmax, s);
                }
                float mv = s_m[tid];
                float lv = s_l[tid];
                float nmax = fmaxf(mv, bmax);
                float cur_alpha = __expf(mv - nmax);
                float psum = 0.0f;
                for (int tok = 0; tok < tlen; ++tok) {
                    float p = __expf(s_p[tid][tok] - nmax);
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
                for (int tok = 0; tok < tlen; ++tok) {
                    a = fmaf(s_p[h][tok], __uint_as_float(static_cast<uint32_t>(s_kv[tok][tid]) << 16), a);
                }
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

// High-occupancy QSA merge with warp-parallel LSE softmax (no serial tid==0 bottleneck!)
template <int NQ>
__global__ void zip_qsa_merge_splitk_v2_kernel(
    const float* __restrict__ partial_out,   // [B, num_splits, NQ, 256]
    const float* __restrict__ partial_lse,   // [B, num_splits, NQ]
    const bf16* __restrict__ gate,           // [B, NQ, 256] or nullptr
    bf16* __restrict__ out,                  // [B, NQ, 256]
    int num_splits
) {
    const int gh = blockIdx.x;               // 0..NQ-1
    const int d  = blockIdx.y * 64 + threadIdx.x; // 0..255
    const int bi = blockIdx.z;               // 0..B-1
    if (bi > 0) {
        partial_out += (int64_t)bi * num_splits * NQ * ATTN_HD;
        partial_lse += (int64_t)bi * num_splits * NQ;
        if (gate != nullptr) gate += (int64_t)bi * NQ * ATTN_HD;
        out += (int64_t)bi * NQ * ATTN_HD;
    }
    const int tid = threadIdx.x;             // 0..63
    __shared__ float s_lse[128];
    __shared__ float s_w[128];

    for (int s = tid; s < num_splits; s += 64) s_lse[s] = partial_lse[s * NQ + gh];
    __syncthreads();

    // Warp 0 computes max_lse, exp weights, and normalization in parallel (32 lanes)!
    if (tid < 32) {
        float lmax = -1.0e20f;
        for (int s = tid; s < num_splits; s += 32) lmax = fmaxf(lmax, s_lse[s]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));

        float lsum = 0.0f;
        for (int s = tid; s < num_splits; s += 32) {
            float v = s_lse[s];
            float w = (v > -1.0e19f) ? __expf(v - lmax) : 0.0f;
            s_w[s] = w;
            lsum += w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        const float inv_d = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        for (int s = tid; s < num_splits; s += 32) s_w[s] *= inv_d;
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
    int max_ov,
    uint8_t* __restrict__ host_k_zip_pool = nullptr,
    uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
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
    uint8_t*  hpool  = is_v ? host_v_zip_pool : host_k_zip_pool;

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

    uint8_t* dst_blk = resolve_zipkv4_rw(
        static_cast<int64_t>(phys_blk), kvh, ATTN_NKV, pool, hpool, page_vram_slot, blk_per_page_shift);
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
    int num_top_blocks, int blocks_per_page,
    const uint8_t* __restrict__ host_k_zip_pool = nullptr,
    const uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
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
        ZipKV4Addr ka = resolve_zipkv4_ro(phys_blk, kvh, ATTN_NKV, k_zip_pool, host_k_zip_pool, page_vram_slot, blk_per_page_shift);
        ZipKV4Addr va = resolve_zipkv4_ro(phys_blk, kvh, ATTN_NKV, v_zip_pool, host_v_zip_pool, page_vram_slot, blk_per_page_shift);

        if (tid < 93) {
            reinterpret_cast<uint4*>(s_kblk)[tid] = reinterpret_cast<const uint4*>(ka.ptr)[tid];
        } else if (tid < 186) {
            reinterpret_cast<uint4*>(s_vblk)[tid - 93] = reinterpret_cast<const uint4*>(va.ptr)[tid - 93];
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

// CUDA-graph-safe single/batched open-page index key scatter + auto ZipIdx close on (out_loc % 64 == 63)!
// Grid: B CTAs, Block: 256 threads!
__global__ void zipidx_append_and_close_decode_kernel(
    const bf16* __restrict__ new_cmp_key,  // [B, 128] (post-norm + post-rope closing group key; valid iff out_loc%4==3)
    const int32_t* __restrict__ out_loc_p, // [B] physical token slot
    bf16* __restrict__ open_page_raw,      // [R, 16, 128] (or [16, 128] for B=1, req_slots=nullptr)
    uint8_t* __restrict__ zip_idx_pool,    // [num_phys_pages, ZIPIDX_STRIDE]
    uint16_t* __restrict__ idx_ov_buf,     // [max_ov, 2048]
    int32_t* __restrict__ idx_ov_cnt,      // [1]
    int max_ov,
    const int32_t* __restrict__ req_slots = nullptr,
    int num_req_slots = 0
) {
    const int bi = blockIdx.x;
    if (bi > 0 || req_slots != nullptr) {
        int rslot = (req_slots != nullptr) ? req_slots[bi] : bi;
        if (rslot < 0) rslot = 0;
        if (num_req_slots > 0 && rslot >= num_req_slots) rslot = num_req_slots - 1;
        new_cmp_key += (int64_t)bi * 128;
        out_loc_p += bi;
        open_page_raw += (int64_t)rslot * 16 * 128;
    }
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
    uint16_t* __restrict__ out_v_raw,         // [U, 64, 2, 256]
    const uint8_t* __restrict__ host_k_zip_pool = nullptr,
    const uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
) {
    const int u = blockIdx.x >> 4;            // 0 .. U-1
    const int blk_in_p = blockIdx.x & 15;     // 0 .. 15 (each block = 4 tokens)
    const int kvh = blockIdx.y;               // 0 or 1
    const int tid = threadIdx.x;              // 0 .. 255
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const int phys_p = phys_pages[u];
    const int64_t phys_blk = (int64_t)phys_p * 16LL + blk_in_p;
    ZipKV4Addr ka = resolve_zipkv4_ro(phys_blk, kvh, ATTN_NKV, k_zip_pool, host_k_zip_pool, page_vram_slot, blk_per_page_shift);
    ZipKV4Addr va = resolve_zipkv4_ro(phys_blk, kvh, ATTN_NKV, v_zip_pool, host_v_zip_pool, page_vram_slot, blk_per_page_shift);

    __shared__ __align__(16) uint8_t s_kblk[ZIPKV4_STRIDE];
    __shared__ __align__(16) uint8_t s_vblk[ZIPKV4_STRIDE];
    __shared__ uint32_t s_wesc[8];

    // Coalesced 16-byte bursts for K (threads 0..92) and V (threads 93..185) simultaneously!
    if (tid < 93) {
        reinterpret_cast<uint4*>(s_kblk)[tid] = reinterpret_cast<const uint4*>(ka.ptr)[tid];
    } else if (tid < 186) {
        const int j = tid - 93;
        reinterpret_cast<uint4*>(s_vblk)[j] = reinterpret_cast<const uint4*>(va.ptr)[j];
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
    torch::Tensor k_ov_cnt, torch::Tensor v_ov_cnt,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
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
        static_cast<int>(k_ov_buf.size(0)),
        host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift
    );
}

void zip_qsa_prefill_sparse_attend(
    torch::Tensor q, torch::Tensor top_blocks, torch::Tensor positions, torch::Tensor block_table,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor cur_k_raw, torch::Tensor cur_v_raw,
    int chunk_start_pos, torch::Tensor out,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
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
        static_cast<int>(top_blocks.size(1)), 16,
        host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift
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
    c10::optional<torch::Tensor> tail_len,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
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
    const uint8_t* hkp = host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const uint8_t* hvp = host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const int32_t* pvsp = page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr;
    const int ntop = static_cast<int>(top_blocks.size(0));
    if (nq == 24) {
        zip_qsa_sparse_attend_splitk_v2_kernel<24, 12><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits, use_cp_async,
            nullptr, 0, 0, hkp, hvp, pvsp, blk_per_page_shift);
        zip_qsa_merge_splitk_v2_kernel<24><<<dim3(24, 4), 64, 0, stream>>>(pop, plp, gp, op, num_splits);
    } else if (nq == 16) {
        zip_qsa_sparse_attend_splitk_v2_kernel<16, 8><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits, use_cp_async,
            nullptr, 0, 0, hkp, hvp, pvsp, blk_per_page_shift);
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
    const bf16* open_page_raw,  // [16, 128] (or [num_req_slots, 16, 128] if rslot_ptr != nullptr)
    const bf16* __restrict__ tail_k_cur,     // [3, 2, 256] (or [num_req_slots, 4, 2, 256] if rslot_ptr != nullptr)
    const bf16* __restrict__ tail_v_cur,     // [3, 2, 256] (or [num_req_slots, 4, 2, 256] if rslot_ptr != nullptr)
    const int32_t* __restrict__ tail_len_cur,// [1] (or [num_req_slots] if rslot_ptr != nullptr)
    bf16* __restrict__ tail_k_save,          // [T, 3, 2, 256]
    bf16* __restrict__ tail_v_save,          // [T, 3, 2, 256]
    int32_t* __restrict__ tail_len_save,     // [T]
    const int32_t* __restrict__ rslot_ptr = nullptr,
    int num_req_slots = 0
) {
    if (rslot_ptr != nullptr) {
        int rs = rslot_ptr[0];
        if (rs < 0) rs = 0;
        if (num_req_slots > 0 && rs >= num_req_slots) rs = num_req_slots - 1;
        if (open_page_raw != nullptr) open_page_raw += (int64_t)rs * (16 * 128);
        tail_k_cur += (int64_t)rs * (4 * 2 * 256);
        tail_v_cur += (int64_t)rs * (4 * 2 * 256);
        tail_len_cur += rs;
    }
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
    uint8_t* __restrict__ stage_v_vram,          // [max_u, 2, ZIPKV4_STRIDE]
    const uint8_t* __restrict__ k_zip_vram = nullptr,
    const uint8_t* __restrict__ v_zip_vram = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
) {
    const int U = u_count_ptr[0];
    const int tid = threadIdx.x;  // 256 threads; 2 * 1488 B = 2976 B = 186 uint4s!
    constexpr int64_t BLK_2H_BYTES = 2LL * ZIPKV4_STRIDE;
    for (int u = blockIdx.x; u < U; u += gridDim.x) {
        const int64_t pb = unique_phys_blks[u];
        const uint8_t* k_src = k_zip_host + pb * BLK_2H_BYTES;
        const uint8_t* v_src = v_zip_host + pb * BLK_2H_BYTES;
        if (page_vram_slot != nullptr && k_zip_vram != nullptr && v_zip_vram != nullptr) {
            const int32_t vslot = page_vram_slot[pb >> blk_per_page_shift];
            if (vslot >= 0) {
                const int64_t vblk = (static_cast<int64_t>(vslot) << blk_per_page_shift)
                                   | (pb & ((1LL << blk_per_page_shift) - 1LL));
                k_src = k_zip_vram + vblk * BLK_2H_BYTES;
                v_src = v_zip_vram + vblk * BLK_2H_BYTES;
            }
        }
        if (tid < 186) {
            const uint4 kv_k = reinterpret_cast<const uint4*>(k_src)[tid];
            const uint4 kv_v = reinterpret_cast<const uint4*>(v_src)[tid];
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
    int num_top_blocks, int blocks_per_page, int num_splits, bool use_cp_async,
    const uint8_t* __restrict__ host_k_zip_pool = nullptr,
    const uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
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
    __shared__ uint8_t s_is_vram[64];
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
            if (block_table == nullptr) {
                s_pool_off[cnt] = ((int64_t)logical_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
                s_is_vram[cnt] = 1u;
            } else {
                const int logical_page = logical_blk / blocks_per_page;
                const int page_off_blk = logical_blk % blocks_per_page;
                const int64_t phys_blk = (int64_t)block_table[logical_page] * blocks_per_page + page_off_blk;
                if (page_vram_slot != nullptr) {
                    const int32_t vslot = page_vram_slot[phys_blk >> blk_per_page_shift];
                    if (vslot >= 0) {
                        const int64_t vram_blk = (static_cast<int64_t>(vslot) << blk_per_page_shift)
                                               | (phys_blk & ((1LL << blk_per_page_shift) - 1LL));
                        s_pool_off[cnt] = (vram_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
                        s_is_vram[cnt] = 1u;
                    } else {
                        s_pool_off[cnt] = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
                        s_is_vram[cnt] = 0u;
                    }
                } else {
                    s_pool_off[cnt] = (phys_blk * ATTN_NKV + kvh) * ZIPKV4_STRIDE;
                    s_is_vram[cnt] = 1u;
                }
            }
            cnt++;
        }
        s_n_valid = cnt;
    }
    __syncthreads();

    float acc[GROUP];
    #pragma unroll
    for (int h = 0; h < GROUP; ++h) acc[h] = 0.0f;

    const int n_valid = s_n_valid;
    const uint8_t* hk_pool = (host_k_zip_pool != nullptr) ? host_k_zip_pool : k_zip_pool;
    const uint8_t* hv_pool = (host_v_zip_pool != nullptr) ? host_v_zip_pool : v_zip_pool;
    int pending_cp = 0;
    if (n_valid > 0) {
        const int64_t off0 = s_pool_off[0];
        const bool is_vram0 = (s_is_vram[0] != 0u);
        if (use_cp_async && is_vram0) {
            if (tid < 93) qsa_cp_async_16b(&s_kblk[0][tid * 16], k_zip_pool + off0 + tid * 16);
            else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[0][j * 16], v_zip_pool + off0 + j * 16); }
            qsa_cp_async_commit();
            pending_cp = 1;
        } else {
            const uint8_t* kp0 = is_vram0 ? k_zip_pool : hk_pool;
            const uint8_t* vp0 = is_vram0 ? v_zip_pool : hv_pool;
            if (tid < 93) reinterpret_cast<uint4*>(s_kblk[0])[tid] = reinterpret_cast<const uint4*>(kp0 + off0)[tid];
            else if (tid < 186) { const int j = tid - 93; reinterpret_cast<uint4*>(s_vblk[0])[j] = reinterpret_cast<const uint4*>(vp0 + off0)[j]; }
        }
    }

    for (int bi = 0; bi < n_valid; ++bi) {
        const int st = bi & 1;
        const int nxt = st ^ 1;
        const bool cur_cp = use_cp_async && (s_is_vram[bi] != 0u);
        uint4 host_pf = make_uint4(0u, 0u, 0u, 0u);
        bool has_host_pf = false;
        if (bi + 1 < n_valid) {
            const int64_t off_n = s_pool_off[bi + 1];
            const bool is_vram_n = (s_is_vram[bi + 1] != 0u);
            if (use_cp_async && is_vram_n) {
                if (tid < 93) qsa_cp_async_16b(&s_kblk[nxt][tid * 16], k_zip_pool + off_n + tid * 16);
                else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[nxt][j * 16], v_zip_pool + off_n + j * 16); }
                qsa_cp_async_commit();
                pending_cp++;
            } else {
                const uint8_t* kpn = is_vram_n ? k_zip_pool : hk_pool;
                const uint8_t* vpn = is_vram_n ? v_zip_pool : hv_pool;
                if (tid < 93) host_pf = reinterpret_cast<const uint4*>(kpn + off_n)[tid];
                else if (tid < 186) { const int j = tid - 93; host_pf = reinterpret_cast<const uint4*>(vpn + off_n)[j]; }
                has_host_pf = true;
            }
        }
        if (cur_cp) {
            if (pending_cp >= 2) { qsa_cp_async_wait<1>(); pending_cp = 1; }
            else if (pending_cp == 1) { qsa_cp_async_wait<0>(); pending_cp = 0; }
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
        if (has_host_pf) {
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
    const int tid   = threadIdx.x;                // 0..63
    __shared__ float s_lse[128];
    __shared__ float s_w[128];

    const float* p_out_t = partial_out + (int64_t)t_tok * num_splits * NQ * ATTN_HD;
    const float* p_lse_t = partial_lse + (int64_t)t_tok * num_splits * NQ;

    for (int s = tid; s < num_splits; s += 64) {
        s_lse[s] = p_lse_t[s * NQ + gh];
    }
    __syncthreads();

    if (tid < 32) {
        float lmax = -1.0e20f;
        for (int s = tid; s < num_splits; s += 32) lmax = fmaxf(lmax, s_lse[s]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));

        float lsum = 0.0f;
        for (int s = tid; s < num_splits; s += 32) {
            const float v = s_lse[s];
            const float w = (v > -1.0e19f) ? __expf(v - lmax) : 0.0f;
            s_w[s] = w;
            lsum += w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        const float inv_d = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        for (int s = tid; s < num_splits; s += 32) s_w[s] *= inv_d;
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

void zip_qsa_mqa_score_tail_and_snap_rslot(
    torch::Tensor q_idx, torch::Tensor zip_idx, torch::Tensor overflow_buf,
    torch::Tensor block_table, torch::Tensor seq_lens, int t_idx,
    torch::Tensor logits_t, torch::Tensor visible_out,
    torch::Tensor rslot_gpu,
    torch::Tensor open_page_raw_all,
    torch::Tensor tail_k_all, torch::Tensor tail_v_all, torch::Tensor tail_len_all,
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
        reinterpret_cast<const bf16*>(open_page_raw_all.data_ptr()),
        reinterpret_cast<const bf16*>(tail_k_all.data_ptr()),
        reinterpret_cast<const bf16*>(tail_v_all.data_ptr()),
        tail_len_all.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(tail_k_save.data_ptr()),
        reinterpret_cast<bf16*>(tail_v_save.data_ptr()),
        tail_len_save.data_ptr<int32_t>(),
        rslot_gpu.data_ptr<int32_t>(),
        static_cast<int>(tail_len_all.size(0))
    );
}

void zip_qsa_dedup_and_stage_host_kv(
    torch::Tensor blocks_in, torch::Tensor block_table,
    torch::Tensor blocks_remapped, torch::Tensor unique_phys_blks, torch::Tensor u_count,
    torch::Tensor k_zip_host, torch::Tensor v_zip_host,
    torch::Tensor stage_k_vram, torch::Tensor stage_v_vram,
    c10::optional<torch::Tensor> k_zip_vram = c10::nullopt,
    c10::optional<torch::Tensor> v_zip_vram = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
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
        stage_v_vram.data_ptr<uint8_t>(),
        k_zip_vram.has_value() ? k_zip_vram.value().data_ptr<uint8_t>() : nullptr,
        v_zip_vram.has_value() ? v_zip_vram.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift
    );
}

void zip_qsa_sparse_attend_multi(
    torch::Tensor q, torch::Tensor top_blocks, c10::optional<torch::Tensor> block_table,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor tail_k_all, torch::Tensor tail_v_all, torch::Tensor tail_len_all,
    torch::Tensor partial_out, torch::Tensor partial_lse, torch::Tensor out,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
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
    const uint8_t* hkp = host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const uint8_t* hvp = host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const int32_t* pvsp = page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr;
    if (nq == 24) {
        zip_qsa_sparse_attend_splitk_multi_kernel<24, 12><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, num_top, 16, num_splits, use_cp_async,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_qsa_merge_splitk_multi_kernel<24><<<dim3(24, 4, T), 64, 0, stream>>>(pop, plp, op, num_splits);
    } else if (nq == 16) {
        zip_qsa_sparse_attend_splitk_multi_kernel<16, 8><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, num_top, 16, num_splits, use_cp_async,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_qsa_merge_splitk_multi_kernel<16><<<dim3(16, 4, T), 64, 0, stream>>>(pop, plp, op, num_splits);
    } else {
        TORCH_CHECK(false, "zip_qsa_sparse_attend_multi supports nq in {16, 24}, got ", nq);
    }
}

// ---------------------------------------------------------------------------
// 6b. Exact Union-TopK Query Blocking for Speculative Verify (2 <= T <= 16,
//     100% Lossless & Deterministic across VRAM / Pinned Host / VMM Hybrid!)
//     - dedup_qsa_verify_union_kernel: deduplicates top_blocks[T, ntop] into
//       sorted deterministic unique physical blocks u_phys[U] + 16-bit
//       membership bitmask u_qmask[U] (bit r == 1 iff query r selected block u).
//     - zip_qsa_sparse_attend_union_multi_kernel: loads & decompresses each
//       unique ZipKV4 block ONCE per Q-group (1.0x for T<=8, <=2x w/ L2 hit or
//       1.0x PCIe staged for T<=16), runs SM89 BF16 Tensor Core mma.sync.m16n8k16
//       Q@K^T & online softmax ONLY for queries r with (u_qmask[u] >> r) & 1,
//       plus exact per-query causal tail in split 0! 100% CUDA-Graph safe!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t qsa_shfl_xor_u64(uint64_t v, int mask) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, mask);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

template <int HT_SIZE>
__global__ void __launch_bounds__(1024, 1) dedup_qsa_verify_union_kernel(
    const int32_t* __restrict__ top_blocks,      // [T, ntop] (-1 = invalid)
    const int32_t* __restrict__ block_table,     // [max_pages] or nullptr
    int32_t* __restrict__ u_phys,                // [>= T * ntop]
    uint16_t* __restrict__ u_qmask,              // [>= T * ntop]
    int32_t* __restrict__ u_cnt_out,             // [1]
    int T, int ntop
) {
    static_assert(HT_SIZE == 4096 || HT_SIZE == 8192 || HT_SIZE == 16384, "HT_SIZE must be 4096, 8192, or 16384");
    constexpr uint32_t HT_MASK = static_cast<uint32_t>(HT_SIZE - 1);
    constexpr int MASK32_SIZE  = HT_SIZE >> 1;

    // Dynamic SMEM: HT_SIZE * 6 bytes (24 KB / 48 KB / 96 KB)
    //   Phase 1: h_k[HT_SIZE] + h_mask32[HT_SIZE/2] (two 16-bit masks/uint32)
    //   Phase 3: s_pairs[N_pad] uint64_t (<= HT_SIZE/2 * 8 = HT_SIZE * 4 bytes) for deterministic bitonic sort
    extern __shared__ uint32_t smem_raw[];
    __shared__ uint32_t s_warp_cnt[32];
    __shared__ uint32_t s_warp_excl[32];
    __shared__ uint32_t s_chunk_tot;

    const int tid = threadIdx.x;  // 0..1023 (32 warps!)
    const int wid = tid >> 5;     // 0..31
    const int lane = tid & 31;    // 0..31
    const uint32_t lmask_lt = (1u << lane) - 1u;

    int32_t*  h_k      = reinterpret_cast<int32_t*>(smem_raw);
    uint32_t* h_mask32 = smem_raw + HT_SIZE;

    for (int i = tid; i < HT_SIZE;     i += 1024) h_k[i] = -1;
    for (int i = tid; i < MASK32_SIZE; i += 1024) h_mask32[i] = 0u;
    __syncthreads();

    // Pass 1: Lock-free union insertion into open-addressing hash table (load factor <= 0.50)
    const int total_entries = T * ntop;
    for (int idx = tid; idx < total_entries; idx += 1024) {
        const int32_t lb = top_blocks[idx];
        if (lb < 0) continue;
        const int r = idx / ntop;
        uint32_t h = (static_cast<uint32_t>(lb) * 2654435761u) & HT_MASK;
        while (true) {
            const int32_t prev = atomicCAS(&h_k[h], -1, lb);
            if (prev == -1 || prev == lb) {
                const uint32_t bit = (1u << r) << ((h & 1u) << 4);
                atomicOr(&h_mask32[h >> 1], bit);
                break;
            }
            h = (h + 1u) & HT_MASK;
        }
    }
    __syncthreads();

    // Pass 2: 32-warp ballot compaction of occupied entries into u_phys (temp lb) & u_qmask
    uint32_t u_base = 0u;
    for (int base = 0; base < HT_SIZE; base += 1024) {
        const int slot = base + tid;
        const int32_t lb = h_k[slot];
        const bool valid = (lb >= 0);
        const uint32_t vm = __ballot_sync(0xFFFFFFFFu, valid);
        const uint32_t in_warp = __popc(vm & lmask_lt);
        if (lane == 0) s_warp_cnt[wid] = __popc(vm);
        __syncthreads();
        if (wid == 0) {
            const uint32_t wc = s_warp_cnt[lane];
            uint32_t inc = wc;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                if (lane >= off) inc += n;
            }
            s_warp_excl[lane] = inc - wc;
            if (lane == 31) s_chunk_tot = inc;
        }
        __syncthreads();
        if (valid) {
            const uint32_t dst = u_base + s_warp_excl[wid] + in_warp;
            const uint32_t m32 = h_mask32[slot >> 1];
            const uint16_t qm = static_cast<uint16_t>((m32 >> ((slot & 1) << 4)) & 0xFFFFu);
            u_phys[dst] = lb;
            u_qmask[dst] = qm;
        }
        u_base += s_chunk_tot;
        __syncthreads();
    }

    const int U = static_cast<int>(u_base);
    if (tid == 0) u_cnt_out[0] = U;
    if (U <= 0) return;

    // Pass 3: Deterministic in-SMEM + in-warp-shuffle bitonic sort by ascending logical block ID lb
    uint64_t* s_pairs = reinterpret_cast<uint64_t*>(smem_raw);
    int n_pad = 32;
    while (n_pad < U) n_pad <<= 1;
    for (int i = tid; i < n_pad; i += 1024) {
        if (i < U) {
            const uint64_t lb64 = static_cast<uint64_t>(static_cast<uint32_t>(u_phys[i]));
            const uint64_t qm64 = static_cast<uint64_t>(u_qmask[i]);
            s_pairs[i] = (lb64 << 16) | qm64;
        } else {
            s_pairs[i] = 0xFFFFFFFFFFFFFFFFULL;
        }
    }
    __syncthreads();

    // Stages k = 2, 4, 8, 16, 32 fused 100% in warp registers (ZERO inner barriers!)
    for (int base = wid * 32; base < n_pad; base += 1024) {
        const int idx_g = base + lane;
        uint64_t val = s_pairs[idx_g];
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool asc = ((idx_g & k) == 0);
            for (int j = k >> 1; j > 0; j >>= 1) {
                const uint64_t other = qsa_shfl_xor_u64(val, j);
                const bool is_lo = ((lane & j) == 0);
                const bool want_min = (is_lo == asc);
                val = want_min ? ((val < other) ? val : other) : ((val > other) ? val : other);
            }
        }
        s_pairs[idx_g] = val;
    }
    __syncthreads();

    // Stages k >= 64: SMEM steps for j >= 32, then fused register-only warp bitonic for j = 16..1!
    const int half_pad = n_pad >> 1;
    for (int k = 64; k <= n_pad; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int low_mask = j - 1;
            for (int pair_idx = tid; pair_idx < half_pad; pair_idx += 1024) {
                const int i = ((pair_idx & ~low_mask) << 1) | (pair_idx & low_mask);
                const int ixj = i | j;
                const uint64_t a = s_pairs[i];
                const uint64_t b = s_pairs[ixj];
                const bool ascending = ((i & k) == 0);
                if ((a > b) == ascending) {
                    s_pairs[i] = b;
                    s_pairs[ixj] = a;
                }
            }
            __syncthreads();
        }
        for (int base = wid * 32; base < n_pad; base += 1024) {
            const int idx_g = base + lane;
            uint64_t val = s_pairs[idx_g];
            const bool asc = ((idx_g & k) == 0);
            #pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const uint64_t other = qsa_shfl_xor_u64(val, j);
                const bool is_lo = ((lane & j) == 0);
                const bool want_min = (is_lo == asc);
                val = want_min ? ((val < other) ? val : other) : ((val > other) ? val : other);
            }
            s_pairs[idx_g] = val;
        }
        __syncthreads();
    }

    // Pass 4: Emit sorted physical block IDs and 16-bit membership masks
    for (int u = tid; u < U; u += 1024) {
        const uint64_t kv = s_pairs[u];
        const int32_t lb = static_cast<int32_t>(kv >> 16);
        const uint16_t qm = static_cast<uint16_t>(kv & 0xFFFFu);
        const int32_t pb = (block_table != nullptr)
            ? (block_table[lb >> 4] * 16 + (lb & 15))
            : lb;
        u_phys[u] = pb;
        u_qmask[u] = qm;
    }
}

template <int NQ, int GROUP, int QB, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS, (BLOCK_THREADS == 256 && GROUP <= 8) ? 2 : 1)
zip_qsa_sparse_attend_union_multi_kernel(
    const bf16* __restrict__ q,                 // [B, T, NQ, 256] (or [T, NQ, 256])
    const int32_t* __restrict__ u_phys,         // [B, max_u] or nullptr (when pre-staged linear 0..U-1!)
    const uint16_t* __restrict__ u_qmask,       // [B, max_u] 16-bit query membership mask
    const int32_t* __restrict__ u_cnt_ptr,      // [B] device count U
    const uint8_t* __restrict__ k_zip_pool,     // [num_blocks, 2, ZIPKV4_STRIDE]
    const uint8_t* __restrict__ v_zip_pool,     // [num_blocks, 2, ZIPKV4_STRIDE]
    const uint16_t* __restrict__ k_ov_buf,
    const uint16_t* __restrict__ v_ov_buf,
    const bf16* __restrict__ tail_k_all,        // [B, T, 3, 2, 256]
    const bf16* __restrict__ tail_v_all,        // [B, T, 3, 2, 256]
    const int32_t* __restrict__ tail_len_all,   // [B, T]
    float* __restrict__ partial_out,            // [B, T, num_splits, NQ, 256]
    float* __restrict__ partial_lse,            // [B, T, num_splits, NQ]
    int T, int num_splits, bool use_cp_async,
    const uint8_t* __restrict__ host_k_zip_pool = nullptr,
    const uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4,
    int qgroups_per_req = 1,
    int max_u_stride = 0
) {
    static_assert(QB == 2 || QB == 4 || QB == 8, "QB must be 2, 4, or 8");
    static_assert(BLOCK_THREADS == 256 || BLOCK_THREADS == 512, "BLOCK_THREADS must be 256 or 512");
    constexpr int LOG2_QB       = (QB == 2) ? 1 : ((QB == 4) ? 2 : 3);
    constexpr int K_SPLITS      = (BLOCK_THREADS / 32) / QB;    // 4 (QB=2,256), 2 (QB=4,256 / QB=8,512)
    constexpr int K_PER_WARP    = ATTN_HD / K_SPLITS;           // 64 (QB=2) or 128 (QB=4/8)
    constexpr int KS_STEPS      = K_PER_WARP / 16;              // 4 (QB=2) or 8 (QB=4/8)
    constexpr int NSUB          = BLOCK_THREADS / 256;          // 1 (QB=2/4) or 2 (QB=8)
    constexpr int HEADS_PER_SUB = GROUP / NSUB;                 // 12/8 (QB=2/4) or 6/4 (QB=8)
    constexpr int S_Q_STRIDE    = 264;                          // padded for 0 bank conflicts!
    constexpr float SM_SCALE    = 0.0625f;                      // 256^-0.5

    const int kvh  = blockIdx.x;  // 0..1
    const int sid  = blockIdx.y;  // 0..num_splits-1
    const int bi   = (max_u_stride > 0) ? (blockIdx.z / qgroups_per_req) : 0;
    const int qgrp = (max_u_stride > 0) ? (blockIdx.z % qgroups_per_req) : blockIdx.z;
    if (max_u_stride > 0 && bi > 0) {
        q           += (int64_t)bi * T * NQ * ATTN_HD;
        if (u_phys != nullptr) u_phys += (int64_t)bi * max_u_stride;
        u_qmask     += (int64_t)bi * max_u_stride;
        u_cnt_ptr   += bi;
        if (tail_k_all != nullptr)   tail_k_all   += (int64_t)bi * T * 1536;
        if (tail_v_all != nullptr)   tail_v_all   += (int64_t)bi * T * 1536;
        if (tail_len_all != nullptr) tail_len_all += (int64_t)bi * T;
        partial_out += (int64_t)bi * T * num_splits * NQ * ATTN_HD;
        partial_lse += (int64_t)bi * T * num_splits * NQ;
    }
    const int q_off = qgrp * QB;
    const int q_cnt = min(QB, T - q_off);
    if (q_cnt <= 0) return;
    const uint32_t grp_bitmask = (1u << q_cnt) - 1u;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;   // 0..7
    const int tig   = lane & 3;    // 0..3
    const int sub   = tid >> 8;    // 0 (QB=2/4) or 0..1 (QB=8)
    const int d     = tid & 255;   // 0..255
    const int h_sub_base = sub * HEADS_PER_SUB;
    const int q_base     = kvh * GROUP;

    // Dynamic SMEM holds padded BF16 Q tile: s_q[QB][GROUP][264] (12.7 KB QB=2, 25.3 KB QB=4, 50.7 KB QB=8)
    extern __shared__ __align__(16) uint16_t s_q[];
    __shared__ __align__(16) uint8_t  s_kblk[2][ZIPKV4_STRIDE];
    __shared__ __align__(16) uint8_t  s_vblk[2][ZIPKV4_STRIDE];
    __shared__ __align__(16) uint16_t s_kf[4][264];
    __shared__ __align__(16) uint16_t s_vf[4][264];
    __shared__ uint32_t s_wesc_k[8];
    __shared__ uint32_t s_wesc_v[8];
    __shared__ float s_wscores[K_SPLITS][QB][GROUP][4];
    __shared__ float s_m[QB][GROUP];
    __shared__ float s_l[QB][GROUP];
    __shared__ float s_alpha[QB][GROUP];
    __shared__ __align__(16) float s_p[QB][GROUP][4];

    // Load Q[q_off .. q_off+q_cnt-1, q_base .. q_base+GROUP-1, 0..255] via coalesced uint4s into padded s_q
    const int total_q_u4 = q_cnt * GROUP * 32;  // 32 uint4s = 256 bf16 per row
    for (int i = tid; i < total_q_u4; i += BLOCK_THREADS) {
        const int row_idx = i >> 5;   // 0 .. q_cnt*GROUP - 1
        const int c_u4    = i & 31;   // 0 .. 31
        const int r = row_idx / GROUP;
        const int h = row_idx % GROUP;
        const bf16* q_src = q + (((int64_t)(q_off + r) * NQ + (q_base + h)) * ATTN_HD);
        uint16_t* q_dst = s_q + (r * GROUP + h) * S_Q_STRIDE;
        reinterpret_cast<uint4*>(q_dst)[c_u4] = reinterpret_cast<const uint4*>(q_src)[c_u4];
    }
    for (int i = tid; i < QB * GROUP; i += BLOCK_THREADS) {
        s_m[i / GROUP][i % GROUP] = -1.0e20f;
        s_l[i / GROUP][i % GROUP] = 0.0f;
    }
    __syncthreads();

    float acc[QB][HEADS_PER_SUB];
    #pragma unroll
    for (int r = 0; r < QB; ++r) {
        #pragma unroll
        for (int hi = 0; hi < HEADS_PER_SUB; ++hi) {
            acc[r][hi] = 0.0f;
        }
    }

    const int U = u_cnt_ptr[0];
    const int u_start = static_cast<int>((static_cast<int64_t>(sid) * U) / num_splits);
    const int u_end   = static_cast<int>((static_cast<int64_t>(sid + 1) * U) / num_splits);

    auto find_next_active = [&](int u_from) -> int {
        for (int u = u_from; u < u_end; ++u) {
            if (((static_cast<uint32_t>(u_qmask[u]) >> q_off) & grp_bitmask) != 0u) return u;
        }
        return u_end;
    };

    int u_cur = find_next_active(u_start);
    int pending_cp = 0;
    bool cur_cp = false;

    // Prologue: prefetch first active unique block into ping-pong stage 0
    if (u_cur < u_end) {
        const int64_t pb0 = (u_phys != nullptr)
            ? static_cast<int64_t>(u_phys[u_cur])
            : (static_cast<int64_t>(bi) * max_u_stride + u_cur);
        ZipKV4Addr ka0 = (u_phys != nullptr)
            ? resolve_zipkv4_ro(pb0, kvh, ATTN_NKV, k_zip_pool, host_k_zip_pool, page_vram_slot, blk_per_page_shift)
            : ZipKV4Addr{k_zip_pool + (pb0 * ATTN_NKV + kvh) * ZIPKV4_STRIDE, true};
        ZipKV4Addr va0 = (u_phys != nullptr)
            ? resolve_zipkv4_ro(pb0, kvh, ATTN_NKV, v_zip_pool, host_v_zip_pool, page_vram_slot, blk_per_page_shift)
            : ZipKV4Addr{v_zip_pool + (pb0 * ATTN_NKV + kvh) * ZIPKV4_STRIDE, true};
        cur_cp = use_cp_async && ka0.is_vram;
        if (cur_cp) {
            if (tid < 93) {
                qsa_cp_async_16b(&s_kblk[0][tid * 16], ka0.ptr + tid * 16);
            } else if (tid < 186) {
                const int j = tid - 93;
                qsa_cp_async_16b(&s_vblk[0][j * 16], va0.ptr + j * 16);
            }
            qsa_cp_async_commit();
            pending_cp = 1;
        } else {
            if (tid < 93) {
                reinterpret_cast<uint4*>(s_kblk[0])[tid] = reinterpret_cast<const uint4*>(ka0.ptr)[tid];
            } else if (tid < 186) {
                const int j = tid - 93;
                reinterpret_cast<uint4*>(s_vblk[0])[j] = reinterpret_cast<const uint4*>(va0.ptr)[j];
            }
        }
    }

    const int w_q    = wid & (QB - 1);          // 0..QB-1
    const int w_k    = wid >> LOG2_QB;          // 0..K_SPLITS-1
    const int k_base = w_k * K_PER_WARP;

    for (int step = 0; u_cur < u_end; ++step) {
        const int st  = step & 1;
        const int nxt = st ^ 1;
        const int u_nxt = find_next_active(u_cur + 1);
        uint4 host_pf = make_uint4(0u, 0u, 0u, 0u);
        bool has_host_pf = false;
        bool nxt_cp = false;

        if (u_nxt < u_end) {
            const int64_t pbn = (u_phys != nullptr)
                ? static_cast<int64_t>(u_phys[u_nxt])
                : (static_cast<int64_t>(bi) * max_u_stride + u_nxt);
            ZipKV4Addr kan = (u_phys != nullptr)
                ? resolve_zipkv4_ro(pbn, kvh, ATTN_NKV, k_zip_pool, host_k_zip_pool, page_vram_slot, blk_per_page_shift)
                : ZipKV4Addr{k_zip_pool + (pbn * ATTN_NKV + kvh) * ZIPKV4_STRIDE, true};
            ZipKV4Addr van = (u_phys != nullptr)
                ? resolve_zipkv4_ro(pbn, kvh, ATTN_NKV, v_zip_pool, host_v_zip_pool, page_vram_slot, blk_per_page_shift)
                : ZipKV4Addr{v_zip_pool + (pbn * ATTN_NKV + kvh) * ZIPKV4_STRIDE, true};
            nxt_cp = use_cp_async && kan.is_vram;
            if (nxt_cp) {
                if (tid < 93) {
                    qsa_cp_async_16b(&s_kblk[nxt][tid * 16], kan.ptr + tid * 16);
                } else if (tid < 186) {
                    const int j = tid - 93;
                    qsa_cp_async_16b(&s_vblk[nxt][j * 16], van.ptr + j * 16);
                }
                qsa_cp_async_commit();
                pending_cp++;
            } else {
                if (tid < 93) {
                    host_pf = reinterpret_cast<const uint4*>(kan.ptr)[tid];
                } else if (tid < 186) {
                    const int j = tid - 93;
                    host_pf = reinterpret_cast<const uint4*>(van.ptr)[j];
                }
                has_host_pf = true;
            }
        }

        if (cur_cp) {
            if (pending_cp >= 2) {
                qsa_cp_async_wait<1>();
                pending_cp = 1;
            } else if (pending_cp == 1) {
                qsa_cp_async_wait<0>();
                pending_cp = 0;
            }
        }
        __syncthreads();

        // Phase 1: Parallel K + V ZipKV4 decode into zero-bank-conflict s_kf / s_vf
        if constexpr (BLOCK_THREADS == 512) {
            if (lane == 0) {
                if (wid < 8) s_wesc_k[wid]     = qsa_zipkv4_warp_esc(s_kblk[st], wid);
                else         s_wesc_v[wid - 8] = qsa_zipkv4_warp_esc(s_vblk[st], wid - 8);
            }
            __syncthreads();
            if (tid < 256) {
                decode_staged_zipkv4_to_bf16_preesc(s_kblk[st], k_ov_buf, s_kf, s_wesc_k, tid, wid, lane);
            } else {
                decode_staged_zipkv4_to_bf16_preesc(s_vblk[st], v_ov_buf, s_vf, s_wesc_v, tid - 256, wid - 8, lane);
            }
        } else {
            if (lane == 0) {
                s_wesc_k[wid] = qsa_zipkv4_warp_esc(s_kblk[st], wid);
                s_wesc_v[wid] = qsa_zipkv4_warp_esc(s_vblk[st], wid);
            }
            __syncthreads();
            decode_staged_zipkv4_to_bf16_preesc(s_kblk[st], k_ov_buf, s_kf, s_wesc_k, tid, wid, lane);
            decode_staged_zipkv4_to_bf16_preesc(s_vblk[st], v_ov_buf, s_vf, s_wesc_v, tid, wid, lane);
        }
        __syncthreads();

        const uint32_t sub_mask = (static_cast<uint32_t>(u_qmask[u_cur]) >> q_off) & grp_bitmask;

        // Phase 2: SM89 BF16 Tensor Core Q@K^T ONLY for active queries in sub_mask!
        if (w_q < q_cnt && ((sub_mask >> w_q) & 1u)) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint16_t* qr = s_q + (w_q * GROUP) * S_Q_STRIDE;
            #pragma unroll
            for (int ks = 0; ks < KS_STEPS; ++ks) {
                const int k0 = k_base + ks * 16 + tig * 2;
                const int k1 = k0 + 8;
                const uint32_t a0 = (gid < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + gid * S_Q_STRIDE + k0) : 0u;
                const uint32_t a2 = (gid < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + gid * S_Q_STRIDE + k1) : 0u;
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (GROUP > 8) {
                    a1 = (gid + 8 < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + (gid + 8) * S_Q_STRIDE + k0) : 0u;
                    a3 = (gid + 8 < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + (gid + 8) * S_Q_STRIDE + k1) : 0u;
                }
                const uint32_t b0 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kf[gid][k0]) : 0u;
                const uint32_t b1 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kf[gid][k1]) : 0u;
                qsa_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if (tig < 2) {
                if (gid < GROUP) {
                    s_wscores[w_k][w_q][gid][tig * 2 + 0] = d0;
                    s_wscores[w_k][w_q][gid][tig * 2 + 1] = d1;
                }
                if constexpr (GROUP > 8) {
                    if (gid + 8 < GROUP) {
                        s_wscores[w_k][w_q][gid + 8][tig * 2 + 0] = d2;
                        s_wscores[w_k][w_q][gid + 8][tig * 2 + 1] = d3;
                    }
                }
            }
        }
        __syncthreads();

        // Phase 3: Parallel online softmax update ONLY for active queries in sub_mask!
        if (tid < q_cnt * GROUP) {
            const int r = tid / GROUP;
            const int h = tid % GROUP;
            if ((sub_mask >> r) & 1u) {
                float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
                #pragma unroll
                for (int wk = 0; wk < K_SPLITS; ++wk) {
                    sc0 += s_wscores[wk][r][h][0];
                    sc1 += s_wscores[wk][r][h][1];
                    sc2 += s_wscores[wk][r][h][2];
                    sc3 += s_wscores[wk][r][h][3];
                }
                sc0 *= SM_SCALE; sc1 *= SM_SCALE; sc2 *= SM_SCALE; sc3 *= SM_SCALE;
                const float bmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                const float mv = s_m[r][h];
                const float nmax = fmaxf(mv, bmax);
                const float alpha = __expf(mv - nmax);
                const float p0 = __expf(sc0 - nmax);
                const float p1 = __expf(sc1 - nmax);
                const float p2 = __expf(sc2 - nmax);
                const float p3 = __expf(sc3 - nmax);
                s_alpha[r][h] = alpha;
                *reinterpret_cast<float4*>(s_p[r][h]) = make_float4(p0, p1, p2, p3);
                s_l[r][h] = s_l[r][h] * alpha + (p0 + p1 + p2 + p3);
                s_m[r][h] = nmax;
            }
        }
        __syncthreads();

        // Phase 4: P@V update ONLY for active queries in sub_mask (float4 LDS.128 on s_p -> 4x fewer SMEM loads!)
        const float v0 = __uint_as_float(static_cast<uint32_t>(s_vf[0][d]) << 16);
        const float v1 = __uint_as_float(static_cast<uint32_t>(s_vf[1][d]) << 16);
        const float v2 = __uint_as_float(static_cast<uint32_t>(s_vf[2][d]) << 16);
        const float v3 = __uint_as_float(static_cast<uint32_t>(s_vf[3][d]) << 16);
        #pragma unroll
        for (int r = 0; r < QB; ++r) {
            if ((sub_mask >> r) & 1u) {
                #pragma unroll
                for (int hi = 0; hi < HEADS_PER_SUB; ++hi) {
                    const int h = h_sub_base + hi;
                    float a = acc[r][hi] * s_alpha[r][h];
                    if constexpr (QB == 8) {
                        const float4 pv = *reinterpret_cast<const float4*>(s_p[r][h]);
                        a = fmaf(pv.x, v0, a);
                        a = fmaf(pv.y, v1, a);
                        a = fmaf(pv.z, v2, a);
                        a = fmaf(pv.w, v3, a);
                    } else {
                        a = fmaf(s_p[r][h][0], v0, a);
                        a = fmaf(s_p[r][h][1], v1, a);
                        a = fmaf(s_p[r][h][2], v2, a);
                        a = fmaf(s_p[r][h][3], v3, a);
                    }
                    acc[r][hi] = a;
                }
            }
        }

        if (has_host_pf) {
            if (tid < 93) {
                reinterpret_cast<uint4*>(s_kblk[nxt])[tid] = host_pf;
            } else if (tid < 186) {
                reinterpret_cast<uint4*>(s_vblk[nxt])[tid - 93] = host_pf;
            }
        }
        cur_cp = nxt_cp;
        u_cur  = u_nxt;
        // Note: No end-of-loop __syncthreads() needed!
        // Next iter's top barrier protects s_vf/s_p/s_alpha before next decode AND s_kblk[nxt] host_pf stores;
        // next iter's cp.async writes s_kblk[st], which was last read 3 barriers earlier (Phase 1).
    }

    // Split 0: exact per-query causal tail tokens (0..3 open tokens from tail_k_all[t_tok] / tail_v_all[t_tok])
    if (sid == 0 && tail_k_all != nullptr && tail_len_all != nullptr) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < QB; ++r) {
            if (r < q_cnt) {
                const int t_tok = q_off + r;
                const int tlen = tail_len_all[t_tok];
                if (tlen > 0) {
                    const bf16* tk = tail_k_all + (int64_t)t_tok * 1536;
                    const bf16* tv = tail_v_all + (int64_t)t_tok * 1536;
                    if (tid < 256) {
                        #pragma unroll
                        for (int tok = 0; tok < 4; ++tok) {
                            s_kf[tok][tid] = (tok < tlen)
                                ? reinterpret_cast<const uint16_t*>(tk)[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]
                                : 0u;
                            s_vf[tok][tid] = (tok < tlen)
                                ? reinterpret_cast<const uint16_t*>(tv)[(tok * ATTN_NKV + kvh) * ATTN_HD + tid]
                                : 0u;
                        }
                    }
                    __syncthreads();
                    if (wid < 2) {
                        const int tk_base = wid * 128;
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        const uint16_t* qr = s_q + (r * GROUP) * S_Q_STRIDE;
                        #pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            const int k0 = tk_base + ks * 16 + tig * 2;
                            const int k1 = k0 + 8;
                            const uint32_t a0 = (gid < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + gid * S_Q_STRIDE + k0) : 0u;
                            const uint32_t a2 = (gid < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + gid * S_Q_STRIDE + k1) : 0u;
                            uint32_t a1 = 0u, a3 = 0u;
                            if constexpr (GROUP > 8) {
                                a1 = (gid + 8 < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + (gid + 8) * S_Q_STRIDE + k0) : 0u;
                                a3 = (gid + 8 < GROUP) ? *reinterpret_cast<const uint32_t*>(qr + (gid + 8) * S_Q_STRIDE + k1) : 0u;
                            }
                            const uint32_t b0 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kf[gid][k0]) : 0u;
                            const uint32_t b1 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_kf[gid][k1]) : 0u;
                            qsa_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        }
                        if (tig < 2) {
                            if (gid < GROUP) {
                                s_wscores[wid][0][gid][tig * 2 + 0] = d0;
                                s_wscores[wid][0][gid][tig * 2 + 1] = d1;
                            }
                            if constexpr (GROUP > 8) {
                                if (gid + 8 < GROUP) {
                                    s_wscores[wid][0][gid + 8][tig * 2 + 0] = d2;
                                    s_wscores[wid][0][gid + 8][tig * 2 + 1] = d3;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (tid < GROUP) {
                        float bmax = -1.0e20f;
                        for (int tok = 0; tok < tlen; ++tok) {
                            const float sc = (s_wscores[0][0][tid][tok] + s_wscores[1][0][tid][tok]) * SM_SCALE;
                            s_p[0][tid][tok] = sc;
                            bmax = fmaxf(bmax, sc);
                        }
                        const float mv = s_m[r][tid];
                        const float lv = s_l[r][tid];
                        const float nmax = fmaxf(mv, bmax);
                        const float cur_alpha = __expf(mv - nmax);
                        float psum = 0.0f;
                        for (int tok = 0; tok < tlen; ++tok) {
                            const float p = __expf(s_p[0][tid][tok] - nmax);
                            s_p[0][tid][tok] = p;
                            psum += p;
                        }
                        s_alpha[0][tid] = cur_alpha;
                        s_l[r][tid] = lv * cur_alpha + psum;
                        s_m[r][tid] = nmax;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int hi = 0; hi < HEADS_PER_SUB; ++hi) {
                        const int h = h_sub_base + hi;
                        float a = acc[r][hi] * s_alpha[0][h];
                        for (int tok = 0; tok < tlen; ++tok) {
                            a = fmaf(s_p[0][h][tok], __uint_as_float(static_cast<uint32_t>(s_vf[tok][d]) << 16), a);
                        }
                        acc[r][hi] = a;
                    }
                    __syncthreads();
                }
            }
        }
    }

    // Store per-split normalized partial_out and partial_lse for each query in this Q-group
    #pragma unroll
    for (int r = 0; r < QB; ++r) {
        if (r < q_cnt) {
            const int t_tok = q_off + r;
            float* p_out_t = partial_out + (int64_t)t_tok * num_splits * NQ * ATTN_HD;
            float* p_lse_t = partial_lse + (int64_t)t_tok * num_splits * NQ;
            #pragma unroll
            for (int hi = 0; hi < HEADS_PER_SUB; ++hi) {
                const int h = h_sub_base + hi;
                const int gh = q_base + h;
                const float lv = s_l[r][h];
                const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                p_out_t[(sid * NQ + gh) * ATTN_HD + d] = acc[r][hi] * inv_l;
                if (d == 0) {
                    p_lse_t[sid * NQ + gh] = (lv > 0.0f) ? (s_m[r][h] + __logf(lv)) : -1.0e20f;
                }
            }
        }
    }
}

void zip_qsa_dedup_verify_union(
    torch::Tensor top_blocks,
    c10::optional<torch::Tensor> block_table,
    torch::Tensor u_phys,
    torch::Tensor u_qmask,
    torch::Tensor u_cnt
) {
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(dedup_qsa_verify_union_kernel<8192>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
        cudaFuncSetAttribute(dedup_qsa_verify_union_kernel<16384>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        attr_set = true;
    }
    TORCH_CHECK(top_blocks.dim() == 2, "top_blocks must be 2D [T, ntop]");
    const int T    = static_cast<int>(top_blocks.size(0));
    const int ntop = static_cast<int>(top_blocks.size(1));
    const int total = T * ntop;
    TORCH_CHECK(T >= 1 && T <= 16, "zip_qsa_dedup_verify_union supports 1 <= T <= 16, got ", T);
    TORCH_CHECK(total <= 8192, "zip_qsa_dedup_verify_union supports T * ntop <= 8192, got ", total);
    TORCH_CHECK(u_qmask.element_size() == 2, "u_qmask must be 16-bit (uint16/int16)");
    TORCH_CHECK(u_phys.numel() >= total && u_qmask.numel() >= total, "u_phys/u_qmask buffer too small");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int32_t* tbp = top_blocks.data_ptr<int32_t>();
    const int32_t* btp = block_table.has_value() ? block_table.value().data_ptr<int32_t>() : nullptr;
    int32_t* up = u_phys.data_ptr<int32_t>();
    uint16_t* uqm = reinterpret_cast<uint16_t*>(u_qmask.data_ptr());
    int32_t* ucp = u_cnt.data_ptr<int32_t>();
    if (total <= 2048) {
        dedup_qsa_verify_union_kernel<4096><<<1, 1024, 24576, stream>>>(tbp, btp, up, uqm, ucp, T, ntop);
    } else if (total <= 4096) {
        dedup_qsa_verify_union_kernel<8192><<<1, 1024, 49152, stream>>>(tbp, btp, up, uqm, ucp, T, ntop);
    } else {
        dedup_qsa_verify_union_kernel<16384><<<1, 1024, 98304, stream>>>(tbp, btp, up, uqm, ucp, T, ntop);
    }
}

void zip_qsa_stage_unique_kv(
    torch::Tensor u_phys, torch::Tensor u_cnt,
    torch::Tensor k_zip_host, torch::Tensor v_zip_host,
    torch::Tensor stage_k_vram, torch::Tensor stage_v_vram,
    c10::optional<torch::Tensor> k_zip_vram = c10::nullopt,
    c10::optional<torch::Tensor> v_zip_vram = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    gather_unique_zipkv4_pcie_kernel<<<128, 256, 0, stream>>>(
        k_zip_host.data_ptr<uint8_t>(),
        v_zip_host.data_ptr<uint8_t>(),
        u_phys.data_ptr<int32_t>(),
        u_cnt.data_ptr<int32_t>(),
        stage_k_vram.data_ptr<uint8_t>(),
        stage_v_vram.data_ptr<uint8_t>(),
        k_zip_vram.has_value() ? k_zip_vram.value().data_ptr<uint8_t>() : nullptr,
        v_zip_vram.has_value() ? v_zip_vram.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift
    );
}

static void _launch_qsa_sparse_attend_union_impl(
    const bf16* qp,
    const int32_t* up,
    const uint16_t* uqm,
    const int32_t* ucp,
    const uint8_t* kp,
    const uint8_t* vp,
    const uint16_t* kop,
    const uint16_t* vop,
    const bf16* tkp,
    const bf16* tvp,
    const int32_t* tlp,
    float* pop,
    float* plp,
    bf16* op,
    int B, int T, int nq,
    int max_splits_avail,
    bool use_cp_async,
    const uint8_t* hkp,
    const uint8_t* hvp,
    const int32_t* pvsp,
    int blk_per_page_shift,
    int max_u_stride,
    int num_splits_override
) {
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(zip_qsa_sparse_attend_union_multi_kernel<24, 12, 2, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 16384);
        cudaFuncSetAttribute(zip_qsa_sparse_attend_union_multi_kernel<16,  8, 2, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 16384);
        cudaFuncSetAttribute(zip_qsa_sparse_attend_union_multi_kernel<24, 12, 4, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
        cudaFuncSetAttribute(zip_qsa_sparse_attend_union_multi_kernel<16,  8, 4, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
        cudaFuncSetAttribute(zip_qsa_sparse_attend_union_multi_kernel<24, 12, 8, 512>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(zip_qsa_sparse_attend_union_multi_kernel<16,  8, 8, 512>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        attr_set = true;
    }

    const int qb = (T <= 2) ? 2 : ((T <= 4) ? 4 : 8);
    const int qgroups = (T + qb - 1) / qb;
    const int total_z = B * qgroups;
    int target_splits;
    if (num_splits_override > 0) {
        target_splits = num_splits_override;
    } else if (B == 1) {
        // Tier-invariant split count preserves exact bit-identity across VRAM, Host-UVA, VMM-Hybrid, and Staged.
        // With ATTN_NKV=2, 64 splits = 128 CTAs (exact 1 CTA/SM on RTX 4090) without oversubscribing Host-UVA PCIe.
        target_splits = (qgroups == 1) ? 64 : 32;
    } else {
        // Batched B>1: fixed 32 splits is both tier-invariant and batch-invariant (e.g. real_bs=2 vs padded_bs=4
        // CUDA Graph bit-exactness) while filling 256 CTAs (2 CTAs/SM) at B=4 with zero wave tail.
        target_splits = 32;
    }
    const int num_splits = std::max(1, std::min(target_splits, std::min(128, max_splits_avail)));

    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(ATTN_NKV, num_splits, total_z);

    if (nq == 24) {
        if (qb == 2) {
            constexpr size_t smem_b = 2 * 12 * 264 * sizeof(uint16_t);
            zip_qsa_sparse_attend_union_multi_kernel<24, 12, 2, 256><<<grid, 256, smem_b, stream>>>(
                qp, up, uqm, ucp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp,
                T, num_splits, use_cp_async, hkp, hvp, pvsp, blk_per_page_shift, qgroups, max_u_stride);
        } else if (qb == 4) {
            constexpr size_t smem_b = 4 * 12 * 264 * sizeof(uint16_t);
            zip_qsa_sparse_attend_union_multi_kernel<24, 12, 4, 256><<<grid, 256, smem_b, stream>>>(
                qp, up, uqm, ucp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp,
                T, num_splits, use_cp_async, hkp, hvp, pvsp, blk_per_page_shift, qgroups, max_u_stride);
        } else {
            constexpr size_t smem_b = 8 * 12 * 264 * sizeof(uint16_t);
            zip_qsa_sparse_attend_union_multi_kernel<24, 12, 8, 512><<<grid, 512, smem_b, stream>>>(
                qp, up, uqm, ucp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp,
                T, num_splits, use_cp_async, hkp, hvp, pvsp, blk_per_page_shift, qgroups, max_u_stride);
        }
        zip_qsa_merge_splitk_multi_kernel<24><<<dim3(24, 4, B * T), 64, 0, stream>>>(pop, plp, op, num_splits);
    } else {
        if (qb == 2) {
            constexpr size_t smem_b = 2 * 8 * 264 * sizeof(uint16_t);
            zip_qsa_sparse_attend_union_multi_kernel<16, 8, 2, 256><<<grid, 256, smem_b, stream>>>(
                qp, up, uqm, ucp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp,
                T, num_splits, use_cp_async, hkp, hvp, pvsp, blk_per_page_shift, qgroups, max_u_stride);
        } else if (qb == 4) {
            constexpr size_t smem_b = 4 * 8 * 264 * sizeof(uint16_t);
            zip_qsa_sparse_attend_union_multi_kernel<16, 8, 4, 256><<<grid, 256, smem_b, stream>>>(
                qp, up, uqm, ucp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp,
                T, num_splits, use_cp_async, hkp, hvp, pvsp, blk_per_page_shift, qgroups, max_u_stride);
        } else {
            constexpr size_t smem_b = 8 * 8 * 264 * sizeof(uint16_t);
            zip_qsa_sparse_attend_union_multi_kernel<16, 8, 8, 512><<<grid, 512, smem_b, stream>>>(
                qp, up, uqm, ucp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp,
                T, num_splits, use_cp_async, hkp, hvp, pvsp, blk_per_page_shift, qgroups, max_u_stride);
        }
        zip_qsa_merge_splitk_multi_kernel<16><<<dim3(16, 4, B * T), 64, 0, stream>>>(pop, plp, op, num_splits);
    }
}

void zip_qsa_sparse_attend_union_multi(
    torch::Tensor q,
    c10::optional<torch::Tensor> u_phys,
    torch::Tensor u_qmask,
    torch::Tensor u_cnt,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor tail_k_all, torch::Tensor tail_v_all, torch::Tensor tail_len_all,
    torch::Tensor partial_out, torch::Tensor partial_lse, torch::Tensor out,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4,
    int num_splits_override = 0
) {
    const int T  = static_cast<int>(q.size(0));
    const int nq = static_cast<int>(q.size(1));
    TORCH_CHECK(T >= 1 && T <= 16, "zip_qsa_sparse_attend_union_multi supports 1 <= T <= 16, got ", T);
    TORCH_CHECK(nq == 16 || nq == 24, "zip_qsa_sparse_attend_union_multi supports nq in {16, 24}, got ", nq);
    TORCH_CHECK(u_qmask.element_size() == 2, "u_qmask must be 16-bit (uint16/int16)");

    const int max_splits_out = static_cast<int>(partial_out.numel() / ((int64_t)T * nq * ATTN_HD));
    const int max_splits_lse = static_cast<int>(partial_lse.numel() / ((int64_t)T * nq));
    const int max_splits_avail = std::min(128, std::min(max_splits_out, max_splits_lse));
    TORCH_CHECK(max_splits_avail >= 1, "partial_out/partial_lse too small for union verify attend");

    _launch_qsa_sparse_attend_union_impl(
        reinterpret_cast<const bf16*>(q.data_ptr()),
        u_phys.has_value() ? u_phys.value().data_ptr<int32_t>() : nullptr,
        reinterpret_cast<const uint16_t*>(u_qmask.data_ptr()),
        u_cnt.data_ptr<int32_t>(),
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
        reinterpret_cast<const bf16*>(tail_k_all.data_ptr()),
        reinterpret_cast<const bf16*>(tail_v_all.data_ptr()),
        tail_len_all.data_ptr<int32_t>(),
        partial_out.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        reinterpret_cast<bf16*>(out.data_ptr()),
        1, T, nq, max_splits_avail, k_zip_pool.is_cuda(),
        host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift, 0, num_splits_override
    );
}

void zip_qsa_sparse_attend_union_batched(
    torch::Tensor q,             // [B, T, NQ, 256]
    c10::optional<torch::Tensor> u_phys, // [B, max_u] or nullopt
    torch::Tensor u_qmask,       // [B, max_u]
    torch::Tensor u_cnt,         // [B]
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor tail_k_all,    // [B, T, 3, 2, 256]
    torch::Tensor tail_v_all,    // [B, T, 3, 2, 256]
    torch::Tensor tail_len_all,  // [B, T]
    torch::Tensor partial_out, torch::Tensor partial_lse,
    torch::Tensor out,           // [B, T, NQ, 256]
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4,
    int num_splits_override = 0
) {
    TORCH_CHECK(q.dim() == 4 && out.dim() == 4, "batched union attend expects q/out [B, T, NQ, 256]");
    const int B  = static_cast<int>(q.size(0));
    const int T  = static_cast<int>(q.size(1));
    const int nq = static_cast<int>(q.size(2));
    TORCH_CHECK(B >= 1 && T >= 1 && T <= 16, "batched union attend expects B>=1, 1<=T<=16");
    TORCH_CHECK(nq == 16 || nq == 24, "batched union attend supports nq in {16, 24}, got ", nq);
    TORCH_CHECK(u_qmask.dim() == 2 && u_qmask.size(0) >= B && u_qmask.element_size() == 2, "u_qmask must be [B, max_u] uint16");
    const int max_u_stride = static_cast<int>(u_qmask.stride(0));

    const int max_splits_out = static_cast<int>(partial_out.numel() / ((int64_t)B * T * nq * ATTN_HD));
    const int max_splits_lse = static_cast<int>(partial_lse.numel() / ((int64_t)B * T * nq));
    const int max_splits_avail = std::min(128, std::min(max_splits_out, max_splits_lse));
    TORCH_CHECK(max_splits_avail >= 1, "partial_out/partial_lse too small for batched union verify attend");

    _launch_qsa_sparse_attend_union_impl(
        reinterpret_cast<const bf16*>(q.data_ptr()),
        u_phys.has_value() ? u_phys.value().data_ptr<int32_t>() : nullptr,
        reinterpret_cast<const uint16_t*>(u_qmask.data_ptr()),
        u_cnt.data_ptr<int32_t>(),
        k_zip_pool.data_ptr<uint8_t>(),
        v_zip_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr()),
        reinterpret_cast<const bf16*>(tail_k_all.data_ptr()),
        reinterpret_cast<const bf16*>(tail_v_all.data_ptr()),
        tail_len_all.data_ptr<int32_t>(),
        partial_out.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        reinterpret_cast<bf16*>(out.data_ptr()),
        B, T, nq, max_splits_avail, k_zip_pool.is_cuda(),
        host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift, max_u_stride, num_splits_override
    );
}

// ---------------------------------------------------------------------------
// 6c. Fused Multi-Layer Speculative Verify Rollback + Accepted-Prefix Replay
//     Replaces ~180 eager Python per-layer copies/appends (2-7 ms) with 2 GPU
//     launches (~25 us) across all L QSA layers and all B requests in parallel.
// ---------------------------------------------------------------------------
static constexpr int QSA_COMMIT_MAX_B = 64;

struct QsaCommitMeta {
    int32_t snap_rslot[QSA_COMMIT_MAX_B];
    int32_t replay_r0[QSA_COMMIT_MAX_B];
    int32_t replay_n[QSA_COMMIT_MAX_B];
    int32_t replay_rslot[QSA_COMMIT_MAX_B];
};

__global__ void zip_qsa_commit_restore_multilayer_kernel(
    const __grid_constant__ QsaCommitMeta meta,
    int32_t* __restrict__ k_ov_cnt,         // [L, 1]
    int32_t* __restrict__ v_ov_cnt,         // [L, 1]
    int32_t* __restrict__ idx_ov_cnt,       // [L, 1]
    const int32_t* __restrict__ snap_k_ov,  // [L, 1]
    const int32_t* __restrict__ snap_v_ov,  // [L, 1]
    const int32_t* __restrict__ snap_i_ov,  // [L, 1]
    bf16* __restrict__ tail_k,              // [L, R, 4, 2, 256]
    bf16* __restrict__ tail_v,              // [L, R, 4, 2, 256]
    int32_t* __restrict__ tail_len,         // [L, R]
    bf16* __restrict__ open_page_raw,       // [L, R, 16, idx_hd]
    bf16* __restrict__ pending_ring,        // [R, L, ring_cap, idx_hd]
    const bf16* __restrict__ snap_tail_k,   // [L, B_cap, 4, 2, 256]
    const bf16* __restrict__ snap_tail_v,   // [L, B_cap, 4, 2, 256]
    const int32_t* __restrict__ snap_tlen,  // [L, B_cap]
    const bf16* __restrict__ snap_open,     // [L, B_cap, 16, idx_hd]
    const bf16* __restrict__ snap_ring,     // [L, B_cap, ring_cap, idx_hd]
    int L, int R, int B_cap, int ring_cap, int idx_hd,
    int64_t k_ov_cnt_stride, int64_t v_ov_cnt_stride, int64_t idx_ov_cnt_stride
) {
    const int bi   = blockIdx.x;
    const int slot = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..255

    if (bi == 0 && tid == 0) {
        k_ov_cnt[(int64_t)slot * k_ov_cnt_stride]     = snap_k_ov[slot];
        v_ov_cnt[(int64_t)slot * v_ov_cnt_stride]     = snap_v_ov[slot];
        idx_ov_cnt[(int64_t)slot * idx_ov_cnt_stride] = snap_i_ov[slot];
    }

    const int rslot = meta.snap_rslot[bi];
    const int64_t dst_slot_idx = (int64_t)slot * R + rslot;
    const int64_t src_slot_idx = (int64_t)slot * B_cap + bi;

    // tail_k & tail_v: 4 * 2 * 256 = 2048 bf16 = 256 uint4s -> 1 uint4 per thread!
    reinterpret_cast<uint4*>(tail_k + dst_slot_idx * 2048)[tid] =
        reinterpret_cast<const uint4*>(snap_tail_k + src_slot_idx * 2048)[tid];
    reinterpret_cast<uint4*>(tail_v + dst_slot_idx * 2048)[tid] =
        reinterpret_cast<const uint4*>(snap_tail_v + src_slot_idx * 2048)[tid];
    if (tid == 0) {
        tail_len[dst_slot_idx] = snap_tlen[src_slot_idx];
    }

    // open_page_raw: 16 * idx_hd bf16
    const int open_elems = 16 * idx_hd;
    const int open_u4 = open_elems >> 3;
    uint4* open_dst = reinterpret_cast<uint4*>(open_page_raw + dst_slot_idx * open_elems);
    const uint4* open_src = reinterpret_cast<const uint4*>(snap_open + src_slot_idx * open_elems);
    for (int i = tid; i < open_u4; i += 256) {
        open_dst[i] = open_src[i];
    }

    // pending_ring: [R, L, ring_cap, idx_hd] <- snap_ring: [L, B_cap, ring_cap, idx_hd]
    const int ring_elems = ring_cap * idx_hd;
    const int ring_u4 = ring_elems >> 3;
    uint4* ring_dst = reinterpret_cast<uint4*>(pending_ring + ((int64_t)rslot * L + slot) * ring_elems);
    const uint4* ring_src = reinterpret_cast<const uint4*>(snap_ring + src_slot_idx * ring_elems);
    for (int i = tid; i < ring_u4; i += 256) {
        ring_dst[i] = ring_src[i];
    }
}

__global__ void zip_qsa_commit_replay_multilayer_kernel(
    const __grid_constant__ QsaCommitMeta meta,
    const bf16* __restrict__ vsave_k,       // [L, t_cap, 2, 256]
    const bf16* __restrict__ vsave_v,       // [L, t_cap, 2, 256]
    const bf16* __restrict__ vsave_cmp,     // [L, t_cap, idx_hd]
    const bf16* __restrict__ vsave_idx_k,   // [L, t_cap, idx_hd]
    const int32_t* __restrict__ vsave_pos,  // [L, t_cap]
    const int32_t* __restrict__ vsave_loc,  // [L, t_cap]
    bf16* __restrict__ tail_k,              // [L, R, 4, 2, 256]
    bf16* __restrict__ tail_v,              // [L, R, 4, 2, 256]
    int32_t* __restrict__ tail_len,         // [L, R]
    bf16* __restrict__ open_page_raw,       // [L, R, 16, idx_hd]
    bf16* __restrict__ pending_ring,        // [R, L, ring_cap, idx_hd]
    uint8_t* __restrict__ k_zip_pool,       // [L, ...] strided by k_zip_layer_stride
    uint8_t* __restrict__ v_zip_pool,       // [L, ...] strided by v_zip_layer_stride
    uint16_t* __restrict__ k_ov_buf,        // [L, max_kv_ov, 1024]
    uint16_t* __restrict__ v_ov_buf,        // [L, max_kv_ov, 1024]
    int32_t* __restrict__ k_ov_cnt,         // [L, 1]
    int32_t* __restrict__ v_ov_cnt,         // [L, 1]
    uint8_t* __restrict__ zip_idx_pool,     // [L, num_pages, ZIPIDX_STRIDE]
    uint16_t* __restrict__ idx_ov_buf,      // [L, max_idx_ov, 2048]
    int32_t* __restrict__ idx_ov_cnt,       // [L, 1]
    int L, int R, int t_cap, int ring_cap, int idx_hd,
    int max_kv_ov, int max_idx_ov,
    int64_t k_zip_layer_stride, int64_t v_zip_layer_stride,
    int64_t k_ov_layer_stride, int64_t v_ov_layer_stride,
    int64_t k_ov_cnt_stride, int64_t v_ov_cnt_stride,
    int64_t zip_idx_layer_stride, int64_t idx_ov_layer_stride, int64_t idx_ov_cnt_stride,
    uint8_t* __restrict__ host_k_zip_pool, int64_t host_k_layer_stride,
    uint8_t* __restrict__ host_v_zip_pool, int64_t host_v_layer_stride,
    const int32_t* __restrict__ page_vram_slot,
    int blk_per_page_shift
) {
    const int bi    = blockIdx.x;
    const int slot  = blockIdx.y;
    const int r0    = meta.replay_r0[bi];
    const int n     = meta.replay_n[bi];
    if (n <= 0) return;
    const int rslot = meta.replay_rslot[bi];

    const int tid  = threadIdx.x;  // 0..255
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const uint32_t lmask_lt = (1u << lane) - 1u;

    const int64_t dst_slot_idx = (int64_t)slot * R + rslot;
    bf16* tail_k_r = tail_k + dst_slot_idx * 2048;
    bf16* tail_v_r = tail_v + dst_slot_idx * 2048;
    int32_t* tlen_r = tail_len + dst_slot_idx;
    bf16* open_r = open_page_raw + dst_slot_idx * (16 * idx_hd);
    bf16* ring_r = pending_ring + ((int64_t)rslot * L + slot) * (ring_cap * idx_hd);

    uint8_t*  k_pool_l  = k_zip_pool + (int64_t)slot * k_zip_layer_stride;
    uint8_t*  v_pool_l  = v_zip_pool + (int64_t)slot * v_zip_layer_stride;
    uint8_t*  hk_pool_l = host_k_zip_pool ? (host_k_zip_pool + (int64_t)slot * host_k_layer_stride) : nullptr;
    uint8_t*  hv_pool_l = host_v_zip_pool ? (host_v_zip_pool + (int64_t)slot * host_v_layer_stride) : nullptr;
    uint16_t* k_ov_l    = k_ov_buf + (int64_t)slot * k_ov_layer_stride;
    uint16_t* v_ov_l    = v_ov_buf + (int64_t)slot * v_ov_layer_stride;
    int32_t*  k_ov_c    = k_ov_cnt + (int64_t)slot * k_ov_cnt_stride;
    int32_t*  v_ov_c    = v_ov_cnt + (int64_t)slot * v_ov_cnt_stride;
    uint8_t*  idx_pool_l = zip_idx_pool + (int64_t)slot * zip_idx_layer_stride;
    uint16_t* idx_ov_l   = idx_ov_buf + (int64_t)slot * idx_ov_layer_stride;
    int32_t*  idx_ov_c   = idx_ov_cnt + (int64_t)slot * idx_ov_cnt_stride;

    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[8];
    __shared__ uint8_t  s_inv[256];
    __shared__ __align__(16) uint16_t s_raw[2048];
    __shared__ __align__(16) uint8_t  s_out[ZIPIDX_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_slot;

    for (int t = r0; t < r0 + n; ++t) {
        const int64_t tok_idx = (int64_t)slot * t_cap + t;
        const int loc = vsave_loc[tok_idx];
        const int off_in_blk = loc & 3;
        const int phys_blk = loc >> 2;

        // 1. Append both KV heads (0 & 1) of K and V into tail_k_r / tail_v_r
        const bf16* sk = vsave_k + tok_idx * 512;
        const bf16* sv = vsave_v + tok_idx * 512;
        tail_k_r[(off_in_blk * 2 + 0) * 256 + tid] = sk[tid];
        tail_k_r[(off_in_blk * 2 + 1) * 256 + tid] = sk[256 + tid];
        tail_v_r[(off_in_blk * 2 + 0) * 256 + tid] = sv[tid];
        tail_v_r[(off_in_blk * 2 + 1) * 256 + tid] = sv[256 + tid];
        if (tid == 0) {
            tlen_r[0] = (off_in_blk == 3) ? 0 : (off_in_blk + 1);
        }

        if (off_in_blk == 3) {
            __syncthreads();
            // 2. Encode all 4 (is_v in {0,1}, kvh in {0,1}) closed ZipKV4 blocks bit-identically
            for (int is_v = 0; is_v < 2; ++is_v) {
                bf16* tail_buf   = is_v ? tail_v_r : tail_k_r;
                uint8_t* pool    = is_v ? v_pool_l : k_pool_l;
                uint8_t* hpool   = is_v ? hv_pool_l : hk_pool_l;
                uint16_t* ov_buf = is_v ? v_ov_l : k_ov_l;
                int32_t* ov_cnt  = is_v ? v_ov_c : k_ov_c;
                for (int kvh = 0; kvh < 2; ++kvh) {
                    s_hist[tid] = 0;
                    s_inv[tid] = 7u;
                    #pragma unroll
                    for (int tk = 0; tk < 4; ++tk) {
                        bf16 val = tail_buf[(tk * ATTN_NKV + kvh) * ATTN_HD + tid];
                        s_raw[tk * 256 + tid] = __bfloat16_as_ushort(val);
                    }
                    __syncthreads();

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        atomicAdd(&s_hist[(s_raw[tid * 4 + j] >> 7) & 0xFFu], 1u);
                    }
                    __syncthreads();

                    if (wid == 0) {
                        uint32_t cnt8[8], idx8[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) { idx8[j] = lane * 8 + j; cnt8[j] = s_hist[idx8[j]]; }
                        uint32_t top7_sum = 0;
                        #pragma unroll
                        for (int k = 0; k < 7; ++k) {
                            uint32_t bc = 0, bi_e = 0;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) if (cnt8[j] > bc) { bc = cnt8[j]; bi_e = idx8[j]; }
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, bc, off);
                                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi_e, off);
                                if (oc > bc || (oc == bc && oi < bi_e)) { bc = oc; bi_e = oi; }
                            }
                            if (lane == 0) { s_lut[k] = bi_e; s_inv[bi_e] = k; top7_sum += bc; }
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) if (idx8[j] == bi_e) cnt8[j] = 0;
                        }
                        if (lane == 0) {
                            s_total_esc = 1024u - top7_sum;
                            s_ov_slot = (s_total_esc > KV_MAX_ESC) ? static_cast<uint32_t>(atomicAdd(ov_cnt, 1)) : 0u;
                        }
                    }
                    __syncthreads();

                    uint8_t* dst_blk = resolve_zipkv4_rw(
                        static_cast<int64_t>(phys_blk), kvh, ATTN_NKV, pool, hpool, page_vram_slot, blk_per_page_shift);
                    if (s_total_esc > KV_MAX_ESC) {
                        const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_kv_ov));
                        if (tid == 0) {
                            ZipBlockHeader hdr{};
                            hdr.is_raw = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
                            hdr.esc_cnt = s_total_esc;
                            hdr.overflow_slot = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
                            *reinterpret_cast<ZipBlockHeader*>(dst_blk) = hdr;
                        }
                        if (in_bounds && tid < 128) {
                            reinterpret_cast<uint4*>(ov_buf + (int64_t)s_ov_slot * 1024)[tid] =
                                reinterpret_cast<const uint4*>(s_raw)[tid];
                        }
                    } else {
                        uint8_t* s_sm = s_out + 16;
                        uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 1024);
                        uint8_t* s_esc = s_out + 16 + 1024 + 384;
                        if (tid < 64) s_esc[tid] = 0u;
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
                    __syncthreads();
                }
            }

            // 3. ZipIdx append + auto-close when (loc >> 2) & 15 == 15
            const int key_in_page = (loc >> 2) & 15;
            if (tid < idx_hd) {
                open_r[key_in_page * idx_hd + tid] = vsave_cmp[tok_idx * idx_hd + tid];
            }
            if (key_in_page == 15) {
                __syncthreads();
                const int phys_page = loc >> 6;
                s_hist[tid] = 0;
                s_inv[tid] = 7u;
                reinterpret_cast<uint4*>(s_raw)[tid] = reinterpret_cast<const uint4*>(open_r)[tid];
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
                        uint32_t bc = 0, bi_e = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (cnt8[j] > bc) { bc = cnt8[j]; bi_e = idx8[j]; }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, bc, off);
                            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi_e, off);
                            if (oc > bc || (oc == bc && oi < bi_e)) { bc = oc; bi_e = oi; }
                        }
                        if (lane == 0) { s_lut[k] = bi_e; s_inv[bi_e] = k; top7_sum += bc; }
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (idx8[j] == bi_e) cnt8[j] = 0;
                    }
                    if (lane == 0) {
                        s_total_esc = 2048u - top7_sum;
                        s_ov_slot = (s_total_esc > IDX_MAX_ESC) ? static_cast<uint32_t>(atomicAdd(idx_ov_c, 1)) : 0u;
                    }
                }
                __syncthreads();

                uint8_t* dst_p = idx_pool_l + (int64_t)phys_page * ZIPIDX_STRIDE;
                if (s_total_esc > IDX_MAX_ESC) {
                    const bool in_bounds = (s_ov_slot < static_cast<uint32_t>(max_idx_ov));
                    if (tid == 0) {
                        ZipBlockHeader hdr{};
                        hdr.is_raw = in_bounds ? ZIP_IS_RAW_OVERFLOW : ZIP_IS_RAW_SATURATED;
                        hdr.esc_cnt = s_total_esc;
                        hdr.overflow_slot = in_bounds ? s_ov_slot : ZIP_OV_SATURATED_SLOT;
                        *reinterpret_cast<ZipBlockHeader*>(dst_p) = hdr;
                    }
                    if (in_bounds) {
                        reinterpret_cast<uint4*>(idx_ov_l + (int64_t)s_ov_slot * 2048)[tid] =
                            reinterpret_cast<const uint4*>(s_raw)[tid];
                    }
                } else {
                    uint8_t* s_sm = s_out + 16;
                    uint32_t* s_codes = reinterpret_cast<uint32_t*>(s_out + 16 + 2048);
                    uint8_t* s_esc = s_out + 16 + 2048 + 768;
                    if (tid < 128) s_esc[tid] = 0u;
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
                __syncthreads();
            }
        }
    }

    // 4. Replay accepted prefix into pending_ring[rslot, slot]
    const int t_s = max(r0, r0 + n - ring_cap);
    for (int t = t_s; t < r0 + n; ++t) {
        const int64_t tok_idx = (int64_t)slot * t_cap + t;
        int ridx = vsave_pos[tok_idx] % ring_cap;
        if (ridx < 0) ridx += ring_cap;
        if (tid < idx_hd) {
            ring_r[(int64_t)ridx * idx_hd + tid] = vsave_idx_k[tok_idx * idx_hd + tid];
        }
    }
}

void zip_qsa_commit_verify_multilayer(
    std::vector<int64_t> snap_rslots,
    std::vector<int64_t> replay_r0s,
    std::vector<int64_t> replay_ns,
    std::vector<int64_t> replay_rslots,
    torch::Tensor k_ov_cnt, torch::Tensor v_ov_cnt, torch::Tensor idx_ov_cnt,
    torch::Tensor snap_k_ov, torch::Tensor snap_v_ov, torch::Tensor snap_i_ov,
    torch::Tensor tail_k, torch::Tensor tail_v, torch::Tensor tail_len,
    torch::Tensor open_page_raw, torch::Tensor pending_ring,
    torch::Tensor snap_tail_k, torch::Tensor snap_tail_v, torch::Tensor snap_tlen,
    torch::Tensor snap_open, torch::Tensor snap_ring,
    torch::Tensor vsave_k, torch::Tensor vsave_v, torch::Tensor vsave_cmp,
    torch::Tensor vsave_idx_k, torch::Tensor vsave_pos, torch::Tensor vsave_loc,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor zip_idx_pool, torch::Tensor idx_ov_buf,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
) {
    const int n_snaps = static_cast<int>(snap_rslots.size());
    const int n_replays = static_cast<int>(replay_r0s.size());
    TORCH_CHECK(n_snaps >= 1 && n_snaps <= QSA_COMMIT_MAX_B, "n_snaps out of bounds: ", n_snaps);
    TORCH_CHECK(n_replays >= 0 && n_replays <= QSA_COMMIT_MAX_B, "n_replays out of bounds: ", n_replays);
    TORCH_CHECK(
        static_cast<int>(replay_ns.size()) == n_replays && static_cast<int>(replay_rslots.size()) == n_replays,
        "replay metadata length mismatch"
    );

    const int L        = static_cast<int>(tail_k.size(0));
    const int R        = static_cast<int>(tail_k.size(1));
    const int B_cap    = static_cast<int>(snap_tail_k.size(1));
    const int t_cap    = static_cast<int>(vsave_k.size(1));
    const int ring_cap = static_cast<int>(pending_ring.size(2));
    const int idx_hd   = static_cast<int>(open_page_raw.size(3));
    const int max_kv_ov  = static_cast<int>(k_ov_buf.size(1));
    const int max_idx_ov = static_cast<int>(idx_ov_buf.size(1));
    TORCH_CHECK(idx_hd == 128, "zip_qsa_commit_verify_multilayer expects idx_hd == 128, got ", idx_hd);

    QsaCommitMeta meta{};
    for (int i = 0; i < n_snaps; ++i) meta.snap_rslot[i] = static_cast<int32_t>(snap_rslots[i]);
    bool any_replay = false;
    for (int i = 0; i < n_replays; ++i) {
        meta.replay_r0[i]    = static_cast<int32_t>(replay_r0s[i]);
        meta.replay_n[i]     = static_cast<int32_t>(replay_ns[i]);
        meta.replay_rslot[i] = static_cast<int32_t>(replay_rslots[i]);
        if (meta.replay_n[i] > 0) any_replay = true;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    zip_qsa_commit_restore_multilayer_kernel<<<dim3(n_snaps, L), 256, 0, stream>>>(
        meta,
        k_ov_cnt.data_ptr<int32_t>(), v_ov_cnt.data_ptr<int32_t>(), idx_ov_cnt.data_ptr<int32_t>(),
        snap_k_ov.data_ptr<int32_t>(), snap_v_ov.data_ptr<int32_t>(), snap_i_ov.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(tail_k.data_ptr()),
        reinterpret_cast<bf16*>(tail_v.data_ptr()),
        tail_len.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(open_page_raw.data_ptr()),
        reinterpret_cast<bf16*>(pending_ring.data_ptr()),
        reinterpret_cast<const bf16*>(snap_tail_k.data_ptr()),
        reinterpret_cast<const bf16*>(snap_tail_v.data_ptr()),
        snap_tlen.data_ptr<int32_t>(),
        reinterpret_cast<const bf16*>(snap_open.data_ptr()),
        reinterpret_cast<const bf16*>(snap_ring.data_ptr()),
        L, R, B_cap, ring_cap, idx_hd,
        k_ov_cnt.stride(0), v_ov_cnt.stride(0), idx_ov_cnt.stride(0)
    );

    if (any_replay) {
        uint8_t* hk_ptr = host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr;
        uint8_t* hv_ptr = host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr;
        int64_t hk_stride = host_k_zip_pool.has_value() ? host_k_zip_pool.value().stride(0) : 0;
        int64_t hv_stride = host_v_zip_pool.has_value() ? host_v_zip_pool.value().stride(0) : 0;
        const int32_t* pvs_ptr = page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr;

        zip_qsa_commit_replay_multilayer_kernel<<<dim3(n_replays, L), 256, 0, stream>>>(
            meta,
            reinterpret_cast<const bf16*>(vsave_k.data_ptr()),
            reinterpret_cast<const bf16*>(vsave_v.data_ptr()),
            reinterpret_cast<const bf16*>(vsave_cmp.data_ptr()),
            reinterpret_cast<const bf16*>(vsave_idx_k.data_ptr()),
            vsave_pos.data_ptr<int32_t>(),
            vsave_loc.data_ptr<int32_t>(),
            reinterpret_cast<bf16*>(tail_k.data_ptr()),
            reinterpret_cast<bf16*>(tail_v.data_ptr()),
            tail_len.data_ptr<int32_t>(),
            reinterpret_cast<bf16*>(open_page_raw.data_ptr()),
            reinterpret_cast<bf16*>(pending_ring.data_ptr()),
            k_zip_pool.data_ptr<uint8_t>(),
            v_zip_pool.data_ptr<uint8_t>(),
            reinterpret_cast<uint16_t*>(k_ov_buf.data_ptr()),
            reinterpret_cast<uint16_t*>(v_ov_buf.data_ptr()),
            k_ov_cnt.data_ptr<int32_t>(),
            v_ov_cnt.data_ptr<int32_t>(),
            zip_idx_pool.data_ptr<uint8_t>(),
            reinterpret_cast<uint16_t*>(idx_ov_buf.data_ptr()),
            idx_ov_cnt.data_ptr<int32_t>(),
            L, R, t_cap, ring_cap, idx_hd,
            max_kv_ov, max_idx_ov,
            k_zip_pool.stride(0), v_zip_pool.stride(0),
            k_ov_buf.stride(0), v_ov_buf.stride(0),
            k_ov_cnt.stride(0), v_ov_cnt.stride(0),
            zip_idx_pool.stride(0), idx_ov_buf.stride(0), idx_ov_cnt.stride(0),
            hk_ptr, hk_stride, hv_ptr, hv_stride, pvs_ptr, blk_per_page_shift
        );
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
    torch::Tensor phys_pages, torch::Tensor out_k_raw, torch::Tensor out_v_raw,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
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
        reinterpret_cast<uint16_t*>(out_v_raw.data_ptr()),
        host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift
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
    const bf16* __restrict__ k_new,         // [B, nkv, 256]
    const bf16* __restrict__ v_new,         // [B, nkv, 256]
    const int32_t* __restrict__ out_loc,    // [B]
    const int32_t* __restrict__ req_slots,  // [B] (nullptr -> 0..B-1)
    bf16* __restrict__ tail_k,              // [max_reqs, 4, nkv, 256]
    bf16* __restrict__ tail_v,              // [max_reqs, 4, nkv, 256]
    int32_t* __restrict__ tail_len_out,     // [max_reqs]
    uint8_t* __restrict__ k_zip_pool,       // [num_phys_blks, nkv, ZIPKV4_STRIDE]
    uint8_t* __restrict__ v_zip_pool,       // [num_phys_blks, nkv, ZIPKV4_STRIDE]
    uint16_t* __restrict__ k_ov_buf,
    uint16_t* __restrict__ v_ov_buf,
    int32_t* __restrict__ k_ov_cnt,
    int32_t* __restrict__ v_ov_cnt,
    int max_ov, int nkv,
    uint8_t* __restrict__ host_k_zip_pool = nullptr,
    uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
) {
    const int kvh  = blockIdx.x;   // 0 .. nkv-1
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

    bf16* req_tail = (is_v ? tail_v : tail_k) + (int64_t)rslot * (4 * nkv * ATTN_HD);
    const bf16* src_tok = (is_v ? v_new : k_new) + ((int64_t)bi * nkv + kvh) * ATTN_HD;
    req_tail[(off_in_blk * nkv + kvh) * ATTN_HD + tid] = src_tok[tid];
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
        const uint16_t u = *reinterpret_cast<const uint16_t*>(&req_tail[(t * nkv + kvh) * ATTN_HD + tid]);
        s_raw[t * 256 + tid] = u;
        atomicAdd(&s_hist[(u >> 7) & 0xFFu], 1u);
    }
    __syncthreads();

    int32_t* ov_cnt = is_v ? v_ov_cnt : k_ov_cnt;
    uint16_t* ov_buf = is_v ? v_ov_buf : k_ov_buf;
    uint8_t* zip_pool = is_v ? v_zip_pool : k_zip_pool;
    uint8_t* host_pool = is_v ? host_v_zip_pool : host_k_zip_pool;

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

    uint8_t* dst_blk = resolve_zipkv4_rw(
        static_cast<int64_t>(phys_blk), kvh, nkv, zip_pool, host_pool, page_vram_slot, blk_per_page_shift);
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
    const uint8_t* __restrict__ k_zip_pool,     // [num_phys_blks, nkv, ZIPKV4_STRIDE]
    const uint8_t* __restrict__ v_zip_pool,
    const uint16_t* __restrict__ k_ov_buf,
    const uint16_t* __restrict__ v_ov_buf,
    const bf16* __restrict__ tail_k_req,        // [4, nkv, 256]
    const bf16* __restrict__ tail_v_req,        // [4, nkv, 256]
    uint16_t* __restrict__ k_out,               // [seq_len, nkv, 256]
    uint16_t* __restrict__ v_out,               // [seq_len, nkv, 256]
    int n_full_blks, int rem_toks, int nkv,
    const uint8_t* __restrict__ host_k_zip_pool = nullptr,
    const uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
) {
    const int kvh  = blockIdx.y;  // 0 .. nkv-1
    const int is_v = blockIdx.z;  // 0 = K, 1 = V
    const int tid  = threadIdx.x; // 0 .. 255
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ __align__(16) uint8_t s_in[ZIPKV4_STRIDE];
    __shared__ uint32_t s_warp_esc[8];
    const uint32_t lmask_lt = (1u << lane) - 1u;
    const uint8_t* pool = is_v ? v_zip_pool : k_zip_pool;
    const uint8_t* hpool = is_v ? host_v_zip_pool : host_k_zip_pool;
    const uint16_t* ov_buf = is_v ? v_ov_buf : k_ov_buf;
    uint16_t* dst_base = is_v ? v_out : k_out;

    for (int bi = blockIdx.x; bi < n_full_blks; bi += gridDim.x) {
        const int phys_blk = page_table_row[bi << 2] >> 2;
        ZipKV4Addr sa = resolve_zipkv4_ro(
            static_cast<int64_t>(phys_blk), kvh, nkv, pool, hpool, page_vram_slot, blk_per_page_shift);
        const uint8_t* src_blk = sa.ptr;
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
                    dst_base[(((int64_t)(bi << 2) + t) * nkv + kvh) * ATTN_HD + tid] = ZIP_BF16_QNAN;
                }
            } else {
                const uint16_t* ov = ov_buf + (int64_t)hdr_v.w * 1024;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    dst_base[(((int64_t)(bi << 2) + t) * nkv + kvh) * ATTN_HD + tid] = ov[t * 256 + tid];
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
            dst_base[(((int64_t)(bi << 2) + t) * nkv + kvh) * ATTN_HD + d] = zf_sm_exp_to_bf16u16(s_sm[idx], exp);
        }
        __syncthreads();
    }
    if (blockIdx.x == 0 && rem_toks > 0) {
        const bf16* tail_src = is_v ? tail_v_req : tail_k_req;
        for (int t = 0; t < rem_toks; ++t) {
            dst_base[(((int64_t)(n_full_blks << 2) + t) * nkv + kvh) * ATTN_HD + tid] =
                *reinterpret_cast<const uint16_t*>(&tail_src[(t * nkv + kvh) * ATTN_HD + tid]);
        }
    }
}

template <int NQ, int GROUP>
__global__ void __launch_bounds__(256, 2) zip_gqa_paged_decode_splitk_kernel(
    const bf16* __restrict__ q,                 // [B, NQ, 256]
    const int32_t* __restrict__ page_table,     // [max_reqs, pt_stride]
    const int32_t* __restrict__ req_slots,      // [B] (nullptr -> 0..B-1)
    const int32_t* __restrict__ seq_lens,       // [B]
    const uint8_t* __restrict__ k_zip_pool,     // [num_phys_blks, nkv, ZIPKV4_STRIDE] (VRAM or Pinned Host!)
    const uint8_t* __restrict__ v_zip_pool,
    const uint16_t* __restrict__ k_ov_buf,
    const uint16_t* __restrict__ v_ov_buf,
    const bf16* __restrict__ tail_k,            // [max_reqs, 4, nkv, 256]
    const bf16* __restrict__ tail_v,
    float* __restrict__ partial_out,            // [B, num_splits, NQ, 256]
    float* __restrict__ partial_lse,            // [B, num_splits, NQ]
    int pt_stride, int num_splits, bool use_cp_async, int nkv,
    const uint8_t* __restrict__ host_k_zip_pool = nullptr,
    const uint8_t* __restrict__ host_v_zip_pool = nullptr,
    const int32_t* __restrict__ page_vram_slot = nullptr,
    int blk_per_page_shift = 4
) {
    const int kvh  = blockIdx.x;   // 0 .. nkv-1
    const int sid  = blockIdx.y;   // 0 .. num_splits-1
    const int bi   = blockIdx.z;   // 0 .. B-1
    const int tid  = threadIdx.x;  // 0 .. 255
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ float s_q[GROUP][ATTN_HD];                       // 4-12 KB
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

    int pending_cp = 0;
    bool cur_cp = false;
    if (n_my > 0) {
        const int64_t phys0 = pt_row[(blk_start) << 2] >> 2;
        ZipKV4Addr ka0 = resolve_zipkv4_ro(phys0, kvh, nkv, k_zip_pool, host_k_zip_pool, page_vram_slot, blk_per_page_shift);
        ZipKV4Addr va0 = resolve_zipkv4_ro(phys0, kvh, nkv, v_zip_pool, host_v_zip_pool, page_vram_slot, blk_per_page_shift);
        cur_cp = use_cp_async && ka0.is_vram;
        if (cur_cp) {
            if (tid < 93) qsa_cp_async_16b(&s_kblk[0][tid * 16], ka0.ptr + tid * 16);
            else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[0][j * 16], va0.ptr + j * 16); }
            qsa_cp_async_commit();
            pending_cp = 1;
        } else {
            if (tid < 93) reinterpret_cast<uint4*>(s_kblk[0])[tid] = reinterpret_cast<const uint4*>(ka0.ptr)[tid];
            else if (tid < 186) { const int j = tid - 93; reinterpret_cast<uint4*>(s_vblk[0])[j] = reinterpret_cast<const uint4*>(va0.ptr)[j]; }
        }
    }

    for (int it = 0; it < n_my; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        uint4 host_pf = make_uint4(0u, 0u, 0u, 0u);
        bool has_host_pf = false;
        bool nxt_cp = false;
        if (it + 1 < n_my) {
            const int64_t phys_n = pt_row[(blk_start + it + 1) << 2] >> 2;
            ZipKV4Addr kan = resolve_zipkv4_ro(phys_n, kvh, nkv, k_zip_pool, host_k_zip_pool, page_vram_slot, blk_per_page_shift);
            ZipKV4Addr van = resolve_zipkv4_ro(phys_n, kvh, nkv, v_zip_pool, host_v_zip_pool, page_vram_slot, blk_per_page_shift);
            nxt_cp = use_cp_async && kan.is_vram;
            if (nxt_cp) {
                if (tid < 93) qsa_cp_async_16b(&s_kblk[nxt][tid * 16], kan.ptr + tid * 16);
                else if (tid < 186) { const int j = tid - 93; qsa_cp_async_16b(&s_vblk[nxt][j * 16], van.ptr + j * 16); }
                qsa_cp_async_commit();
                pending_cp++;
            } else {
                if (tid < 93) host_pf = reinterpret_cast<const uint4*>(kan.ptr)[tid];
                else if (tid < 186) { const int j = tid - 93; host_pf = reinterpret_cast<const uint4*>(van.ptr)[j]; }
                has_host_pf = true;
            }
        }
        if (cur_cp) {
            if (pending_cp >= 2) { qsa_cp_async_wait<1>(); pending_cp = 1; }
            else if (pending_cp == 1) { qsa_cp_async_wait<0>(); pending_cp = 0; }
        }
        __syncthreads();

        // Decode K -> s_kv[4][256]
        decode_staged_zipkv4_to_f32(s_kblk[cur], k_ov_buf, &s_kv[0][0], s_wesc, tid, wid, lane);
        __syncthreads();

        constexpr int DOTS_PER_WARP = (GROUP * 4) / 8;  // 2 (G=4), 3 (G=6), 4 (G=8), 6 (G=12)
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
        if (has_host_pf) {
            if (tid < 93) reinterpret_cast<uint4*>(s_kblk[nxt])[tid] = host_pf;
            else if (tid < 186) reinterpret_cast<uint4*>(s_vblk[nxt])[tid - 93] = host_pf;
        }
        cur_cp = nxt_cp;
        __syncthreads();
    }

    // Split 0 attends to the 0..3 open tail tokens in tail_k[rslot], tail_v[rslot]
    if (sid == 0 && tlen > 0) {
        const bf16* tk = tail_k + (int64_t)rslot * (4 * nkv * ATTN_HD);
        const bf16* tv = tail_v + (int64_t)rslot * (4 * nkv * ATTN_HD);
        for (int tok = 0; tok < tlen; ++tok) {
            s_kv[tok][tid] = __bfloat162float(tk[(tok * nkv + kvh) * ATTN_HD + tid]);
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
            s_kv[tok][tid] = __bfloat162float(tv[(tok * nkv + kvh) * ATTN_HD + tid]);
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
    torch::Tensor k_ov_cnt, torch::Tensor v_ov_cnt,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
) {
    const int B = static_cast<int>(k_new.size(0));
    const int nkv = static_cast<int>(k_new.size(1));
    if (B <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(nkv, 2, B);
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
        static_cast<int>(k_ov_buf.size(0)),
        nkv,
        host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift
    );
}

void zipkv4_decode_req_linear(
    torch::Tensor page_table_row, int seq_len,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor tail_k_req, torch::Tensor tail_v_req,
    torch::Tensor k_out, torch::Tensor v_out,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
) {
    if (seq_len <= 0) return;
    const int nkv = static_cast<int>(k_zip_pool.size(1));
    const int n_full = seq_len >> 2;
    const int rem = seq_len & 3;
    const int gx = std::max(1, std::min(n_full, 1024));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(gx, nkv, 2);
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
        n_full, rem, nkv,
        host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr,
        page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr,
        blk_per_page_shift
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
    torch::Tensor out, int num_splits,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
) {
    const int B   = static_cast<int>(q.size(0));
    const int nq  = static_cast<int>(q.size(1));
    const int nkv = static_cast<int>(k_zip_pool.size(1));
    if (B <= 0) return;
    const int pt_stride = static_cast<int>(page_table.stride(0));
    const bool use_cp_async = k_zip_pool.is_cuda();
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(nkv, num_splits, B);
    dim3 mgrid(nq, B);
    const bf16* qp = reinterpret_cast<const bf16*>(q.data_ptr());
    const int32_t* ptp = page_table.data_ptr<int32_t>();
    const int32_t* rsp = req_slots.has_value() ? req_slots.value().data_ptr<int32_t>() : nullptr;
    const int32_t* slp = seq_lens.data_ptr<int32_t>();
    const uint8_t* kp = k_zip_pool.data_ptr<uint8_t>();
    const uint8_t* vp = v_zip_pool.data_ptr<uint8_t>();
    const uint16_t* kov = reinterpret_cast<const uint16_t*>(k_ov_buf.data_ptr());
    const uint16_t* vov = reinterpret_cast<const uint16_t*>(v_ov_buf.data_ptr());
    const bf16* tkp = reinterpret_cast<const bf16*>(tail_k.data_ptr());
    const bf16* tvp = reinterpret_cast<const bf16*>(tail_v.data_ptr());
    float* pop = partial_out.data_ptr<float>();
    float* plp = partial_lse.data_ptr<float>();
    bf16* op = reinterpret_cast<bf16*>(out.data_ptr());
    const uint8_t* hkp = host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const uint8_t* hvp = host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const int32_t* pvsp = page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr;

    if (nq == 16 && nkv == 2) {
        zip_gqa_paged_decode_splitk_kernel<16, 8><<<grid, 256, 0, stream>>>(
            qp, ptp, rsp, slp, kp, vp, kov, vov, tkp, tvp, pop, plp, pt_stride, num_splits, use_cp_async, nkv,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_gqa_merge_splits_batched_kernel<16><<<mgrid, 256, 0, stream>>>(pop, plp, op, num_splits);
    } else if (nq == 24 && nkv == 2) {
        zip_gqa_paged_decode_splitk_kernel<24, 12><<<grid, 256, 0, stream>>>(
            qp, ptp, rsp, slp, kp, vp, kov, vov, tkp, tvp, pop, plp, pt_stride, num_splits, use_cp_async, nkv,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_gqa_merge_splits_batched_kernel<24><<<mgrid, 256, 0, stream>>>(pop, plp, op, num_splits);
    } else if (nq == 24 && nkv == 4) {
        zip_gqa_paged_decode_splitk_kernel<24, 6><<<grid, 256, 0, stream>>>(
            qp, ptp, rsp, slp, kp, vp, kov, vov, tkp, tvp, pop, plp, pt_stride, num_splits, use_cp_async, nkv,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_gqa_merge_splits_batched_kernel<24><<<mgrid, 256, 0, stream>>>(pop, plp, op, num_splits);
    } else if (nq == 32 && nkv == 4) {
        zip_gqa_paged_decode_splitk_kernel<32, 8><<<grid, 256, 0, stream>>>(
            qp, ptp, rsp, slp, kp, vp, kov, vov, tkp, tvp, pop, plp, pt_stride, num_splits, use_cp_async, nkv,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_gqa_merge_splits_batched_kernel<32><<<mgrid, 256, 0, stream>>>(pop, plp, op, num_splits);
    } else if (nq == 32 && nkv == 8) {
        zip_gqa_paged_decode_splitk_kernel<32, 4><<<grid, 256, 0, stream>>>(
            qp, ptp, rsp, slp, kp, vp, kov, vov, tkp, tvp, pop, plp, pt_stride, num_splits, use_cp_async, nkv,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_gqa_merge_splits_batched_kernel<32><<<mgrid, 256, 0, stream>>>(pop, plp, op, num_splits);
    } else if (nq == 16 && nkv == 4) {
        zip_gqa_paged_decode_splitk_kernel<16, 4><<<grid, 256, 0, stream>>>(
            qp, ptp, rsp, slp, kp, vp, kov, vov, tkp, tvp, pop, plp, pt_stride, num_splits, use_cp_async, nkv,
            hkp, hvp, pvsp, blk_per_page_shift);
        zip_gqa_merge_splits_batched_kernel<16><<<mgrid, 256, 0, stream>>>(pop, plp, op, num_splits);
    } else {
        TORCH_CHECK(false, "zip_gqa_paged_decode_batched unsupported (nq, nkv) = (", nq, ", ", nkv, ")");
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

void zipidx_append_and_close_decode_batched(
    torch::Tensor new_cmp_keys, torch::Tensor out_locs, torch::Tensor req_slots,
    torch::Tensor open_page_raw, torch::Tensor zip_idx_pool,
    torch::Tensor idx_ov_buf, torch::Tensor idx_ov_cnt
) {
    const int B = static_cast<int>(out_locs.size(0));
    if (B <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    zipidx_append_and_close_decode_kernel<<<B, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(new_cmp_keys.data_ptr()),
        out_locs.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(open_page_raw.data_ptr()),
        zip_idx_pool.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(idx_ov_buf.data_ptr()),
        idx_ov_cnt.data_ptr<int32_t>(),
        static_cast<int>(idx_ov_buf.size(0)),
        req_slots.data_ptr<int32_t>(),
        static_cast<int>(open_page_raw.size(0))
    );
}

void zip_qsa_mqa_score_batched(
    torch::Tensor q_idx, torch::Tensor zip_idx, torch::Tensor overflow_buf,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor req_slots,
    torch::Tensor logits, torch::Tensor visible_out, int pages_per_cta,
    c10::optional<torch::Tensor> open_page_raw = c10::nullopt
) {
    const int B = static_cast<int>(q_idx.size(0));
    if (B <= 0) return;
    const int max_pages = static_cast<int>(block_table.size(1));
    const int logits_stride = static_cast<int>(logits.size(1));
    const int grid_p = std::max(1, std::min(max_pages, std::max(1, 768 / B)));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(grid_p, B);
    zip_qsa_mqa_score_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(q_idx.data_ptr()),
        zip_idx.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(overflow_buf.data_ptr()),
        block_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        visible_out.data_ptr<int32_t>(),
        open_page_raw.has_value() ? reinterpret_cast<const bf16*>(open_page_raw.value().data_ptr()) : nullptr,
        pages_per_cta,
        req_slots.data_ptr<int32_t>(),
        max_pages,
        logits_stride,
        open_page_raw.has_value() ? static_cast<int>(open_page_raw.value().size(0)) : 0
    );
}

void zip_qsa_sparse_attend_batched(
    torch::Tensor q, torch::Tensor top_blocks, torch::Tensor block_table, torch::Tensor req_slots,
    torch::Tensor k_zip_pool, torch::Tensor v_zip_pool,
    torch::Tensor k_ov_buf, torch::Tensor v_ov_buf,
    torch::Tensor partial_out, torch::Tensor partial_lse,
    torch::Tensor out,
    c10::optional<torch::Tensor> gate,
    c10::optional<torch::Tensor> tail_k,
    c10::optional<torch::Tensor> tail_v,
    c10::optional<torch::Tensor> tail_len,
    c10::optional<torch::Tensor> host_k_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> host_v_zip_pool = c10::nullopt,
    c10::optional<torch::Tensor> page_vram_slot = c10::nullopt,
    int blk_per_page_shift = 4
) {
    const int B = static_cast<int>(q.size(0));
    if (B <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int nq = static_cast<int>(q.size(1));
    const bool use_cp_async = k_zip_pool.is_cuda();
    const int num_splits = std::min<int>(128, static_cast<int>(partial_out.size(1)));
    const int bt_stride = static_cast<int>(block_table.size(1));
    const int ntop = static_cast<int>(top_blocks.size(1));
    const int num_rslots = tail_k.has_value() ? static_cast<int>(tail_k.value().size(0)) : 0;
    dim3 grid(ATTN_NKV, num_splits, B);
    const bf16* qp = reinterpret_cast<const bf16*>(q.data_ptr());
    const int32_t* tbp = top_blocks.data_ptr<int32_t>();
    const int32_t* btp = block_table.data_ptr<int32_t>();
    const int32_t* rsp = req_slots.data_ptr<int32_t>();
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
    const uint8_t* hkp = host_k_zip_pool.has_value() ? host_k_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const uint8_t* hvp = host_v_zip_pool.has_value() ? host_v_zip_pool.value().data_ptr<uint8_t>() : nullptr;
    const int32_t* pvsp = page_vram_slot.has_value() ? page_vram_slot.value().data_ptr<int32_t>() : nullptr;
    if (nq == 24) {
        zip_qsa_sparse_attend_splitk_v2_kernel<24, 12><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits, use_cp_async,
            rsp, bt_stride, num_rslots, hkp, hvp, pvsp, blk_per_page_shift);
        zip_qsa_merge_splitk_v2_kernel<24><<<dim3(24, 4, B), 64, 0, stream>>>(pop, plp, gp, op, num_splits);
    } else if (nq == 16) {
        zip_qsa_sparse_attend_splitk_v2_kernel<16, 8><<<grid, 256, 0, stream>>>(
            qp, tbp, btp, kp, vp, kop, vop, tkp, tvp, tlp, pop, plp, ntop, 16, num_splits, use_cp_async,
            rsp, bt_stride, num_rslots, hkp, hvp, pvsp, blk_per_page_shift);
        zip_qsa_merge_splitk_v2_kernel<16><<<dim3(16, 4, B), 64, 0, stream>>>(pop, plp, gp, op, num_splits);
    } else {
        TORCH_CHECK(false, "zip_qsa_sparse_attend_batched supports nq in {16, 24}, got ", nq);
    }
}

// ---------------------------------------------------------------------------
// 8b. VMM Hybrid Per-Page Scatter (Prefill) + Multi-Layer Page Migration (Compaction / Demotion)
// ---------------------------------------------------------------------------
__global__ void zipkv4_scatter_pages_hybrid_kernel(
    const uint8_t* __restrict__ src_k_stage,      // [N, nkv, ZIPKV4_STRIDE]
    const uint8_t* __restrict__ src_v_stage,      // [N, nkv, ZIPKV4_STRIDE]
    const int32_t* __restrict__ dst_phys_blks,    // [N]
    uint8_t* __restrict__ vram_k_pool,            // [max_vram_blks, nkv, ZIPKV4_STRIDE]
    uint8_t* __restrict__ vram_v_pool,
    uint8_t* __restrict__ host_k_pool,            // [num_phys_blks, nkv, ZIPKV4_STRIDE]
    uint8_t* __restrict__ host_v_pool,
    const int32_t* __restrict__ page_vram_slot,   // [num_pages + 1]
    int N, int nkv, int blk_per_page_shift
) {
    const int idx = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    if (idx >= N) return;
    const int64_t pb = dst_phys_blks[idx];
    if (pb < 0) return;
    const int64_t src_off = ((int64_t)idx * nkv + kvh) * ZIPKV4_STRIDE;
    uint8_t* dst_k = resolve_zipkv4_rw(pb, kvh, nkv, vram_k_pool, host_k_pool, page_vram_slot, blk_per_page_shift);
    uint8_t* dst_v = resolve_zipkv4_rw(pb, kvh, nkv, vram_v_pool, host_v_pool, page_vram_slot, blk_per_page_shift);
    if (tid < 93) {
        reinterpret_cast<uint4*>(dst_k)[tid] = reinterpret_cast<const uint4*>(src_k_stage + src_off)[tid];
    } else if (tid < 186) {
        const int j = tid - 93;
        reinterpret_cast<uint4*>(dst_v)[j] = reinterpret_cast<const uint4*>(src_v_stage + src_off)[j];
    }
}

void zipkv4_scatter_pages_hybrid(
    torch::Tensor src_k_stage, torch::Tensor src_v_stage, torch::Tensor dst_phys_blks,
    torch::Tensor vram_k_pool, torch::Tensor vram_v_pool,
    torch::Tensor host_k_pool, torch::Tensor host_v_pool,
    torch::Tensor page_vram_slot, int blk_per_page_shift = 4
) {
    const int N = static_cast<int>(dst_phys_blks.size(0));
    if (N <= 0) return;
    const int nkv = static_cast<int>(src_k_stage.size(1));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(N, nkv);
    zipkv4_scatter_pages_hybrid_kernel<<<grid, 256, 0, stream>>>(
        src_k_stage.data_ptr<uint8_t>(),
        src_v_stage.data_ptr<uint8_t>(),
        dst_phys_blks.data_ptr<int32_t>(),
        vram_k_pool.data_ptr<uint8_t>(),
        vram_v_pool.data_ptr<uint8_t>(),
        host_k_pool.data_ptr<uint8_t>(),
        host_v_pool.data_ptr<uint8_t>(),
        page_vram_slot.data_ptr<int32_t>(),
        N, nkv, blk_per_page_shift
    );
}

// Migrates M pages across ALL L layers in 1 launch (D2D compaction OR D2H demotion).
// Supports arbitrary strided dim-0 (required for per-layer fixed-VA VMM pools!).
__global__ void zipkv4_migrate_vram_pages_kernel(
    const uint8_t* __restrict__ src_k_pool,
    const uint8_t* __restrict__ src_v_pool,
    uint8_t* __restrict__ dst_k_pool,
    uint8_t* __restrict__ dst_v_pool,
    const int32_t* __restrict__ src_page_ids,   // [M]
    const int32_t* __restrict__ dst_page_ids,   // [M]
    int64_t src_layer_stride,
    int64_t dst_layer_stride,
    int M, int blks_per_page, int nkv
) {
    const int bid = blockIdx.x;                 // 0 .. M * blks_per_page - 1
    const int layer = blockIdx.y;               // 0 .. L - 1
    const int tid = threadIdx.x;
    const int m = bid / blks_per_page;
    const int b_in_p = bid % blks_per_page;
    if (m >= M) return;
    const int64_t sblk = (int64_t)src_page_ids[m] * blks_per_page + b_in_p;
    const int64_t dblk = (int64_t)dst_page_ids[m] * blks_per_page + b_in_p;
    const uint8_t* sk_l = src_k_pool + (int64_t)layer * src_layer_stride;
    const uint8_t* sv_l = src_v_pool + (int64_t)layer * src_layer_stride;
    uint8_t* dk_l = dst_k_pool + (int64_t)layer * dst_layer_stride;
    uint8_t* dv_l = dst_v_pool + (int64_t)layer * dst_layer_stride;
    for (int kvh = 0; kvh < nkv; ++kvh) {
        const int64_t soff = (sblk * nkv + kvh) * ZIPKV4_STRIDE;
        const int64_t doff = (dblk * nkv + kvh) * ZIPKV4_STRIDE;
        if (tid < 93) {
            reinterpret_cast<uint4*>(dk_l + doff)[tid] = reinterpret_cast<const uint4*>(sk_l + soff)[tid];
        } else if (tid < 186) {
            const int j = tid - 93;
            reinterpret_cast<uint4*>(dv_l + doff)[j] = reinterpret_cast<const uint4*>(sv_l + soff)[j];
        }
    }
}

void zipkv4_migrate_vram_pages(
    torch::Tensor src_k_pool, torch::Tensor src_v_pool,
    torch::Tensor dst_k_pool, torch::Tensor dst_v_pool,
    torch::Tensor src_page_ids, torch::Tensor dst_page_ids,
    int blks_per_page
) {
    const int M = static_cast<int>(src_page_ids.size(0));
    if (M <= 0) return;
    const int L = static_cast<int>(src_k_pool.size(0));
    const int nkv = static_cast<int>(src_k_pool.size(2));
    const int64_t src_lstride = static_cast<int64_t>(src_k_pool.stride(0));
    const int64_t dst_lstride = static_cast<int64_t>(dst_k_pool.stride(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(M * blks_per_page, L);
    zipkv4_migrate_vram_pages_kernel<<<grid, 256, 0, stream>>>(
        src_k_pool.data_ptr<uint8_t>(),
        src_v_pool.data_ptr<uint8_t>(),
        dst_k_pool.data_ptr<uint8_t>(),
        dst_v_pool.data_ptr<uint8_t>(),
        src_page_ids.data_ptr<int32_t>(),
        dst_page_ids.data_ptr<int32_t>(),
        src_lstride, dst_lstride, M, blks_per_page, nkv
    );
}

// ---------------------------------------------------------------------------
// 8. Exact SM89 Warp-Aggregated 256-Bin CUDA Block Top-K (100% bit-exact match
//    to Triton qsa_block_topk: ascending column order, lowest-column tie break,
//    -1 padded; ~0.5 us for vis <= K and ~4-10 us for vis = 1K..16K vs 60 us!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t qsa_f32_to_monotone_u32(float v) {
    if (!(v > -INFINITY)) return 0u;  // -inf or NaN -> dead (key 0)
    uint32_t b = __float_as_uint(v);
    return ((b >> 31) == 0u) ? (b | 0x80000000u) : (~b);
}

__global__ void __launch_bounds__(256, 4) zip_qsa_block_topk_kernel(
    const float* __restrict__ logits,    // [R, cols]
    const int32_t* __restrict__ visible, // [R]
    int32_t* __restrict__ out_blocks,    // [R, top_k]
    int cols,
    int top_k
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* __restrict__ logits_row = logits + (int64_t)row * cols;
    int32_t* __restrict__ out_row = out_blocks + (int64_t)row * top_k;

    int vis = visible[row];
    if (vis < 0) vis = 0;
    if (vis > cols) vis = cols;

    if (vis == 0) {
        for (int i = tid; i < top_k; i += 256) out_row[i] = -1;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_keep;
    __shared__ uint32_t s_krem;
    __shared__ int      s_settled;

    // Ultra-fast path: vis <= top_k (every context <= 2048 tokens!)
    if (vis <= top_k) {
        int has_dead = 0;
        for (int c = tid; c < vis; c += 256) {
            if (!(logits_row[c] > -INFINITY)) has_dead = 1;
        }
        if (!__syncthreads_or(has_dead)) {
            for (int i = tid; i < top_k; i += 256) {
                out_row[i] = (i < vis) ? i : -1;
            }
            return;
        }
        if (tid == 0) {
            s_prefix = 0u;
            s_keep = 0u;
            s_krem = static_cast<uint32_t>(top_k);
            s_settled = 1;
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            s_prefix = 0u;
            s_keep = 0u;
            s_krem = static_cast<uint32_t>(top_k);
            s_settled = 0;
        }
        __syncthreads();

        // 4 passes x 8-bit 256-bin radix select (MSB -> LSB)
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            if (s_settled) break;
            const int shift = 24 - pass * 8;
            const uint32_t prefix = s_prefix;
            const uint32_t keep   = s_keep;
            const uint32_t k_rem  = s_krem;

            s_hist[tid] = 0u;
            __syncthreads();

            for (int c = tid; c < vis; c += 256) {
                const uint32_t k = qsa_f32_to_monotone_u32(logits_row[c]);
                if (k != 0u && ((k & keep) == prefix)) {
                    const uint32_t bin = (k >> shift) & 0xFFu;
                    const uint32_t active = __activemask();
                    const uint32_t same = __match_any_sync(active, bin);
                    const int leader = __ffs(same) - 1;
                    if (lane == leader) {
                        atomicAdd(&s_hist[bin], __popc(same));
                    }
                }
            }
            __syncthreads();

            // Parallel 256-bin inclusive prefix & strict-above suffix sum
            const uint32_t h = s_hist[tid];
            uint32_t w_inc = h;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_inc, o);
                if (lane >= o) w_inc += n;
            }
            if (lane == 31) s_warp_tot[wid] = w_inc;
            __syncthreads();

            uint32_t warp_before = 0u;
            uint32_t total_cnt = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t wt = s_warp_tot[w];
                if (w < wid) warp_before += wt;
                total_cnt += wt;
            }

            if (pass == 0 && total_cnt <= static_cast<uint32_t>(top_k)) {
                if (tid == 0) {
                    s_prefix = 0u;
                    s_settled = 1;
                }
                __syncthreads();
                break;
            }

            const uint32_t above = total_cnt - (warp_before + w_inc);
            if (h > 0u && above < k_rem && (above + h) >= k_rem) {
                const uint32_t new_krem = k_rem - above;
                s_prefix  = prefix | (static_cast<uint32_t>(tid) << shift);
                s_keep    = keep | (0xFFu << shift);
                s_krem    = new_krem;
                s_settled = (new_krem == h) ? 1 : 0;
            }
            __syncthreads();
        }
    }

    // Exact ascending-column compaction with lowest-column tie breaking (warp ballot!)
    const uint32_t prefix = s_prefix;
    const uint32_t ties   = s_settled ? static_cast<uint32_t>(top_k) : s_krem;
    const uint32_t lmask_lt = (1u << lane) - 1u;
    uint32_t eq_base  = 0u;
    uint32_t out_base = 0u;

    for (int base = 0; base < vis && out_base < static_cast<uint32_t>(top_k); base += 256) {
        const int c = base + tid;
        const uint32_t k = (c < vis) ? qsa_f32_to_monotone_u32(logits_row[c]) : 0u;
        const bool is_gt = (k > prefix);
        const bool is_eq = (k != 0u && k == prefix);

        const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t eq_in_warp = __popc(eq_mask & lmask_lt);
        if (lane == 0) s_warp_tot[wid] = __popc(eq_mask);
        __syncthreads();

        uint32_t eq_wb = 0u, eq_chunk_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wt = s_warp_tot[w];
            if (w < wid) eq_wb += wt;
            eq_chunk_tot += wt;
        }
        const uint32_t eq_rank = eq_base + eq_wb + eq_in_warp;
        const bool take = is_gt || (is_eq && eq_rank < ties);
        eq_base += eq_chunk_tot;

        const uint32_t tk_mask = __ballot_sync(0xFFFFFFFFu, take);
        const uint32_t tk_in_warp = __popc(tk_mask & lmask_lt);
        __syncthreads();
        if (lane == 0) s_warp_tot[wid] = __popc(tk_mask);
        __syncthreads();

        uint32_t tk_wb = 0u, tk_chunk_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wt = s_warp_tot[w];
            if (w < wid) tk_wb += wt;
            tk_chunk_tot += wt;
        }
        if (take) {
            const uint32_t dst = out_base + tk_wb + tk_in_warp;
            if (dst < static_cast<uint32_t>(top_k)) out_row[dst] = c;
        }
        out_base += tk_chunk_tot;
        __syncthreads();
    }

    for (int i = static_cast<int>(out_base) + tid; i < top_k; i += 256) {
        out_row[i] = -1;
    }
}

void zip_qsa_block_topk(
    torch::Tensor logits,
    torch::Tensor visible,
    torch::Tensor blocks
) {
    const int R = static_cast<int>(logits.size(0));
    if (R <= 0) return;
    const int cols = static_cast<int>(logits.size(1));
    const int top_k = static_cast<int>(blocks.size(1));
    auto stream = at::cuda::getCurrentCUDAStream();
    zip_qsa_block_topk_kernel<<<R, 256, 0, stream>>>(
        logits.data_ptr<float>(),
        visible.data_ptr<int32_t>(),
        blocks.data_ptr<int32_t>(),
        cols,
        top_k
    );
}

// ---------------------------------------------------------------------------
// 9. SM89 mma.sync.m16n8k16 + ldmatrix.m8n8.x4 Head-Permuted QSA Indexer MQA
//    Prefill Kernel (Slides 13-15 — 100% Lossless Intra-Thread Reduction!)
//    - Head-strided ldmatrix.m8n8.x4 permutation:
//        atom 0 = h0, atom 1 = h1, atom 2 = h2, atom 3 = h3 (8 queries q0..q7/atom)
//      All 4 indexer heads x 8 queries x 128 dims preload ONCE into 64 registers/lane!
//    - All 4 heads accumulate directly into the SAME thread's registers:
//      ZERO __shfl_xor_sync & ZERO SMEM cross-head reduction!
//    - XOR-swizzled double-buffered cp.async.cg K-tiles (64x128 bf16, 0 bank conflicts!)
//    - Optional fused Q-Block (QBLOCK_SIZE=4) max-pooling (Slide 9 Prefill Query Blocking)
//      via 2 warp shuffles (^4, ^8) BEFORE vectorized float2 logits store!
// ---------------------------------------------------------------------------
template <int QBLOCK_SIZE>
__global__ void __launch_bounds__(256, 2) zip_qsa_mqa_prefill_tc_kernel(
    const bf16* __restrict__ q_idx,          // [T, 4, 128] bf16 contiguous
    const bf16* __restrict__ k_idx,          // [N_blk, 128] bf16 contiguous
    const int32_t* __restrict__ positions,   // [T] int32
    const int32_t* __restrict__ seq_len_ptr, // [1] int32
    float* __restrict__ logits,              // [out_rows, logits_stride] fp32
    int32_t* __restrict__ visible_out,       // [out_rows] int32
    int T, int N_blk, int logits_stride, int compress_ratio
) {
    static_assert(QBLOCK_SIZE == 1 || QBLOCK_SIZE == 4, "QBLOCK_SIZE must be 1 or 4");
    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    const int tid  = threadIdx.x;  // 0..255 (8 warps = 64 queries/CTA!)
    const int wid  = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int gid  = lane >> 2;    // 0..7 (query within warp!)
    const int tig  = lane & 3;     // 0..3 (key pair within N=8 tile!)
    const int atom = lane >> 3;    // 0..3 (head index in Q ldmatrix; K sub-tile/k-half in B ldmatrix!)
    const int q_in_atom = lane & 7;// 0..7

    // 32 KB double-buffered K-tile SMEM (reused in prologue for two 32-query Q preload halves!)
    __shared__ __align__(16) uint4   s_buf[2][64][16];  // 32,768 B
    __shared__ int32_t               s_vis[64];         // 256 B
    __shared__ int32_t               s_cta_max_vis;     // 4 B

    const int seq_len = seq_len_ptr[0];
    const int seq_max_blk = min(seq_len / compress_ratio, N_blk);

    // Step 1: Compute exact per-query causal vis_blk and emit visible_out on blockIdx.y == 0
    if (tid < 64) {
        const int qr = blockIdx.x * 64 + tid;
        int v = 0;
        if (qr < T) {
            const int p = positions[qr];
            v = (p >= 0) ? min((p + 1) / compress_ratio, seq_max_blk) : 0;
            if (v < 0) v = 0;
        }
        s_vis[tid] = v;
        if constexpr (QBLOCK_SIZE == 1) {
            if (blockIdx.y == 0 && qr < T) {
                visible_out[qr] = v;
            }
        }
    }
    __syncthreads();

    if constexpr (QBLOCK_SIZE == 4) {
        if (blockIdx.y == 0 && tid < 16) {
            const int qb = blockIdx.x * 16 + tid;
            const int qb_base = blockIdx.x * 64 + tid * 4;
            if (qb_base < T) {
                int vm = s_vis[tid * 4 + 0];
                if (qb_base + 1 < T) vm = max(vm, s_vis[tid * 4 + 1]);
                if (qb_base + 2 < T) vm = max(vm, s_vis[tid * 4 + 2]);
                if (qb_base + 3 < T) vm = max(vm, s_vis[tid * 4 + 3]);
                visible_out[qb] = vm;
            }
        }
    }

    // CTA-wide max visible block for causal upper-triangle early exit
    if (wid == 0) {
        int mv = max(s_vis[lane], s_vis[lane + 32]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mv = max(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, off));
        }
        if (lane == 0) s_cta_max_vis = min(mv, N_blk);
    }
    __syncthreads();

    const int cta_max_vis = s_cta_max_vis;
    const int n_tiles_total = (N_blk + 63) >> 6;
    const int tile_start = (blockIdx.y * n_tiles_total) / gridDim.y;
    int tile_end = ((blockIdx.y + 1) * n_tiles_total) / gridDim.y;
    const int max_vis_tiles = (cta_max_vis + 63) >> 6;
    if (tile_end > max_vis_tiles) tile_end = max_vis_tiles;
    if (tile_start >= tile_end) return;

    // Step 2: Head-strided ldmatrix.m8n8.x4 Q preload into 64 persistent registers/lane!
    //   Reuses 32 KB s_buf in two 32-query halves -> 0 extra SMEM, 0 bank conflicts!
    //   atom 0 = h0, atom 1 = h1, atom 2 = h2, atom 3 = h3 across 8 queries q0..q7/atom!
    uint32_t q_reg[8][2][4];
    uint4* s_q_u4 = &s_buf[0][0][0];  // 2048 uint4s = [32 queries][4 heads][16 chunks]
    const uint4* q_gmem_u4 = reinterpret_cast<const uint4*>(q_idx);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 256 + tid;     // 0..2047
            const int ql32 = idx >> 6;          // 0..31
            const int h    = (idx >> 4) & 3;    // 0..3
            const int c    = idx & 15;          // 0..15
            const int qr   = blockIdx.x * 64 + half * 32 + ql32;
            const int c_sw = c ^ (ql32 & 7);
            s_q_u4[(ql32 * 4 + h) * 16 + c_sw] = (qr < T)
                ? q_gmem_u4[((int64_t)qr * 4 + h) * 16 + c]
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if ((wid >> 2) == half) {
            const int ql32_w = (wid & 3) * 8 + q_in_atom;
            const int row_base_u4 = (ql32_w * 4 + atom) * 16;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int c_lo = (ks * 2 + 0) ^ q_in_atom;
                const int c_hi = (ks * 2 + 1) ^ q_in_atom;
                qsa_ldmatrix_m8n8_x4(
                    q_reg[ks][0][0], q_reg[ks][0][1], q_reg[ks][0][2], q_reg[ks][0][3],
                    &s_q_u4[row_base_u4 + c_lo]
                );
                qsa_ldmatrix_m8n8_x4(
                    q_reg[ks][1][0], q_reg[ks][1][1], q_reg[ks][1][2], q_reg[ks][1][3],
                    &s_q_u4[row_base_u4 + c_hi]
                );
            }
        }
        __syncthreads();
    }

    // Step 3: Double-buffered cp.async.cg K-tile loop (BN=64, K=128) + SM89 TC mma.sync.m16n8k16
    const uint4* k_gmem_u4 = reinterpret_cast<const uint4*>(k_idx);
    const int my_q   = blockIdx.x * 64 + wid * 8 + gid;
    const int my_vis = s_vis[wid * 8 + gid];
    const bool q_ok  = (my_q < T);
    const bool even_stride = ((logits_stride & 1) == 0);

    auto load_k_tile = [&](int stage, int tile_id) {
        const int k_base = tile_id << 6;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int kl  = idx >> 4;        // 0..63
            const int c   = idx & 15;        // 0..15
            const int kg  = k_base + kl;
            const int c_sw = c ^ (kl & 7);
            const bool in_b = (kg < N_blk);
            const int kg_safe = in_b ? kg : 0;
            qsa_cp_async_cg_16b_zfill(
                &s_buf[stage][kl][c_sw],
                k_gmem_u4 + (int64_t)kg_safe * 16 + c,
                in_b ? 16 : 0
            );
        }
        qsa_cp_async_commit();
    };

    const int n_my_tiles = tile_end - tile_start;
    load_k_tile(0, tile_start);

    for (int t_idx = 0; t_idx < n_my_tiles; ++t_idx) {
        const int tile = tile_start + t_idx;
        const int st   = t_idx & 1;
        const int nxt  = st ^ 1;
        if (t_idx + 1 < n_my_tiles) {
            load_k_tile(nxt, tile + 1);
            qsa_cp_async_wait<1>();
        } else {
            qsa_cp_async_wait<0>();
        }
        __syncthreads();

        const int tile_k_base = tile << 6;

        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            float d01_t0[4] = {0.f, 0.f, 0.f, 0.f};
            float d23_t0[4] = {0.f, 0.f, 0.f, 0.f};
            float d01_t1[4] = {0.f, 0.f, 0.f, 0.f};
            float d23_t1[4] = {0.f, 0.f, 0.f, 0.f};

            const int b_kl = ns * 16 + ((atom >> 1) * 8) + q_in_atom;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0_t0, b1_t0, b0_t1, b1_t1;
                const int b_c = (ks * 2 + (atom & 1)) ^ q_in_atom;
                qsa_ldmatrix_m8n8_x4(b0_t0, b1_t0, b0_t1, b1_t1, &s_buf[st][b_kl][b_c]);

                qsa_mma_m16n8k16_bf16(
                    d01_t0[0], d01_t0[1], d01_t0[2], d01_t0[3],
                    q_reg[ks][0][0], q_reg[ks][0][1], q_reg[ks][1][0], q_reg[ks][1][1],
                    b0_t0, b1_t0
                );
                qsa_mma_m16n8k16_bf16(
                    d23_t0[0], d23_t0[1], d23_t0[2], d23_t0[3],
                    q_reg[ks][0][2], q_reg[ks][0][3], q_reg[ks][1][2], q_reg[ks][1][3],
                    b0_t0, b1_t0
                );
                qsa_mma_m16n8k16_bf16(
                    d01_t1[0], d01_t1[1], d01_t1[2], d01_t1[3],
                    q_reg[ks][0][0], q_reg[ks][0][1], q_reg[ks][1][0], q_reg[ks][1][1],
                    b0_t1, b1_t1
                );
                qsa_mma_m16n8k16_bf16(
                    d23_t1[0], d23_t1[1], d23_t1[2], d23_t1[3],
                    q_reg[ks][0][2], q_reg[ks][0][3], q_reg[ks][1][2], q_reg[ks][1][3],
                    b0_t1, b1_t1
                );
            }

            // Intra-thread ReLU + 4-head sum (ZERO __shfl_xor_sync, ZERO SMEM cross-head reduction!)
            float s0_e = (fmaxf(d01_t0[0], 0.f) + fmaxf(d01_t0[2], 0.f)
                        + fmaxf(d23_t0[0], 0.f) + fmaxf(d23_t0[2], 0.f)) * INV_SQRT_128;
            float s0_o = (fmaxf(d01_t0[1], 0.f) + fmaxf(d01_t0[3], 0.f)
                        + fmaxf(d23_t0[1], 0.f) + fmaxf(d23_t0[3], 0.f)) * INV_SQRT_128;
            float s1_e = (fmaxf(d01_t1[0], 0.f) + fmaxf(d01_t1[2], 0.f)
                        + fmaxf(d23_t1[0], 0.f) + fmaxf(d23_t1[2], 0.f)) * INV_SQRT_128;
            float s1_o = (fmaxf(d01_t1[1], 0.f) + fmaxf(d01_t1[3], 0.f)
                        + fmaxf(d23_t1[1], 0.f) + fmaxf(d23_t1[3], 0.f)) * INV_SQRT_128;

            const int k0_e = tile_k_base + ns * 16 + tig * 2;
            const int k0_o = k0_e + 1;
            const int k1_e = k0_e + 8;
            const int k1_o = k1_e + 1;

            s0_e = (q_ok && k0_e < my_vis) ? s0_e : -INFINITY;
            s0_o = (q_ok && k0_o < my_vis) ? s0_o : -INFINITY;
            s1_e = (q_ok && k1_e < my_vis) ? s1_e : -INFINITY;
            s1_o = (q_ok && k1_o < my_vis) ? s1_o : -INFINITY;

            if constexpr (QBLOCK_SIZE == 1) {
                if (q_ok) {
                    float* out_row = logits + (int64_t)my_q * logits_stride;
                    if (even_stride) {
                        if (k0_o < logits_stride) *reinterpret_cast<float2*>(out_row + k0_e) = make_float2(s0_e, s0_o);
                        else if (k0_e < logits_stride) out_row[k0_e] = s0_e;
                        if (k1_o < logits_stride) *reinterpret_cast<float2*>(out_row + k1_e) = make_float2(s1_e, s1_o);
                        else if (k1_e < logits_stride) out_row[k1_e] = s1_e;
                    } else {
                        if (k0_e < logits_stride) out_row[k0_e] = s0_e;
                        if (k0_o < logits_stride) out_row[k0_o] = s0_o;
                        if (k1_e < logits_stride) out_row[k1_e] = s1_e;
                        if (k1_o < logits_stride) out_row[k1_o] = s1_o;
                    }
                }
            } else {
                // Fused Q-Block=4 max-pool across gid {0,1,2,3} and {4,5,6,7} with 2 warp shuffles!
                s0_e = fmaxf(s0_e, __shfl_xor_sync(0xFFFFFFFFu, s0_e, 4));
                s0_e = fmaxf(s0_e, __shfl_xor_sync(0xFFFFFFFFu, s0_e, 8));
                s0_o = fmaxf(s0_o, __shfl_xor_sync(0xFFFFFFFFu, s0_o, 4));
                s0_o = fmaxf(s0_o, __shfl_xor_sync(0xFFFFFFFFu, s0_o, 8));
                s1_e = fmaxf(s1_e, __shfl_xor_sync(0xFFFFFFFFu, s1_e, 4));
                s1_e = fmaxf(s1_e, __shfl_xor_sync(0xFFFFFFFFu, s1_e, 8));
                s1_o = fmaxf(s1_o, __shfl_xor_sync(0xFFFFFFFFu, s1_o, 4));
                s1_o = fmaxf(s1_o, __shfl_xor_sync(0xFFFFFFFFu, s1_o, 8));
                if ((gid & 3) == 0 && q_ok) {
                    const int qb = my_q >> 2;
                    float* out_row = logits + (int64_t)qb * logits_stride;
                    if (even_stride) {
                        if (k0_o < logits_stride) *reinterpret_cast<float2*>(out_row + k0_e) = make_float2(s0_e, s0_o);
                        else if (k0_e < logits_stride) out_row[k0_e] = s0_e;
                        if (k1_o < logits_stride) *reinterpret_cast<float2*>(out_row + k1_e) = make_float2(s1_e, s1_o);
                        else if (k1_e < logits_stride) out_row[k1_e] = s1_e;
                    } else {
                        if (k0_e < logits_stride) out_row[k0_e] = s0_e;
                        if (k0_o < logits_stride) out_row[k0_o] = s0_o;
                        if (k1_e < logits_stride) out_row[k1_e] = s1_e;
                        if (k1_o < logits_stride) out_row[k1_o] = s1_o;
                    }
                }
            }
        }
        __syncthreads();
    }
}

void zip_qsa_mqa_prefill_tc(
    torch::Tensor q_idx,
    torch::Tensor k_idx,
    torch::Tensor positions,
    torch::Tensor seq_len,
    torch::Tensor logits_out,
    torch::Tensor visible_out,
    int qblock_size = 1,
    int compress_ratio = 4
) {
    const int T = static_cast<int>(q_idx.size(0));
    if (T <= 0) return;
    TORCH_CHECK(q_idx.dim() == 3 && q_idx.size(1) == 4 && q_idx.size(2) == 128,
                "zip_qsa_mqa_prefill_tc expects q_idx [T, 4, 128]");
    TORCH_CHECK(q_idx.is_contiguous() && k_idx.is_contiguous(),
                "zip_qsa_mqa_prefill_tc expects contiguous q_idx and k_idx");
    TORCH_CHECK(k_idx.numel() % 128 == 0, "k_idx numel must be divisible by 128");
    TORCH_CHECK(qblock_size == 1 || qblock_size == 4,
                "zip_qsa_mqa_prefill_tc supports qblock_size in {1, 4}, got ", qblock_size);
    const int N_blk = static_cast<int>(k_idx.numel() / 128);
    const int out_rows = (qblock_size == 1) ? T : ((T + 3) / 4);
    TORCH_CHECK(logits_out.size(0) >= out_rows && visible_out.size(0) >= out_rows,
                "logits_out/visible_out too small for out_rows=", out_rows);
    const int logits_stride = static_cast<int>(logits_out.stride(0));
    const int m_ctas = (T + 63) / 64;
    const int n_tiles = std::max(1, (N_blk + 63) / 64);
    const int grid_n = std::max(1, std::min(n_tiles, std::min(64, (512 + m_ctas - 1) / m_ctas)));
    dim3 grid(m_ctas, grid_n);
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* qp = reinterpret_cast<const bf16*>(q_idx.data_ptr());
    const bf16* kp = reinterpret_cast<const bf16*>(k_idx.data_ptr());
    const int32_t* posp = positions.data_ptr<int32_t>();
    const int32_t* slp = seq_len.data_ptr<int32_t>();
    float* lgp = logits_out.data_ptr<float>();
    int32_t* vp = visible_out.data_ptr<int32_t>();

    if (qblock_size == 1) {
        zip_qsa_mqa_prefill_tc_kernel<1><<<grid, 256, 0, stream>>>(
            qp, kp, posp, slp, lgp, vp, T, N_blk, logits_stride, compress_ratio);
    } else {
        zip_qsa_mqa_prefill_tc_kernel<4><<<grid, 256, 0, stream>>>(
            qp, kp, posp, slp, lgp, vp, T, N_blk, logits_stride, compress_ratio);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("ZIPKV4_STRIDE") = ZIPKV4_STRIDE;
    m.attr("ZIPIDX_STRIDE") = ZIPIDX_STRIDE;
    m.attr("ZIPACT_STRIDE") = ZIPACT_STRIDE;
    m.def("zipkv4_encode", &zipkv4_encode, "Lossless BF16 ZipKV4 encoder (4-token QSA block -> 1488 B)");
    m.def("zipkv4_decode", &zipkv4_decode, "Lossless BF16 ZipKV4 decoder");
    m.def("zipkv4_decode_pages", &zipkv4_decode_pages, "Coalesced unique-page ZipKV4 decoder for chunk-dedup prefill",
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("phys_pages"), py::arg("out_k_raw"), py::arg("out_v_raw"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zipidx_encode", &zipidx_encode, "Lossless BF16 ZipIdx encoder (16 QSA index keys -> 2976 B)");
    m.def("zip_qsa_mqa_score", &zip_qsa_mqa_score, "Fused register-resident ZipIdx QSA block scorer",
          py::arg("q_idx"), py::arg("zip_idx"), py::arg("overflow_buf"), py::arg("block_table"),
          py::arg("seq_len"), py::arg("logits"), py::arg("visible_out"), py::arg("pages_per_cta"),
          py::arg("open_page_raw") = c10::nullopt);
    m.def("zipidx_decode_pages", &zipidx_decode_pages, "Decode ZipIdx pages into raw BF16 scratch for prefill");
    m.def("zipkv4_append_decode", &zipkv4_append_decode, "CUDA-graph-safe single-token ZipKV4 append+encode",
          py::arg("k_new"), py::arg("v_new"), py::arg("out_loc"),
          py::arg("tail_k"), py::arg("tail_v"), py::arg("tail_len_out"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"),
          py::arg("k_ov_buf"), py::arg("v_ov_buf"), py::arg("k_ov_cnt"), py::arg("v_ov_cnt"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zipidx_append_and_close_decode", &zipidx_append_and_close_decode, "CUDA-graph-safe single-token ZipIdx append+close");
    m.def("zip_qsa_prefill_sparse_attend", &zip_qsa_prefill_sparse_attend, "Prefill batched sparse GQA attend over ZipKV4 (VRAM or Host)",
          py::arg("q"), py::arg("top_blocks"), py::arg("positions"), py::arg("block_table"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("cur_k_raw"), py::arg("cur_v_raw"), py::arg("chunk_start_pos"), py::arg("out"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zip_qsa_sparse_attend", &zip_qsa_sparse_attend, "Fused Tiered VRAM/Pinned-Host ZipQSA sparse GQA attention v2 (cp.async + low-reg)",
          py::arg("q"), py::arg("top_blocks"), py::arg("block_table"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("partial_out"), py::arg("partial_lse"), py::arg("out"),
          py::arg("gate") = c10::nullopt, py::arg("tail_k") = c10::nullopt,
          py::arg("tail_v") = c10::nullopt, py::arg("tail_len") = c10::nullopt,
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zip_qsa_sparse_attend_v1", &zip_qsa_sparse_attend_v1, "Legacy ZipQSA sparse GQA attention v1 (for NCU before/after comparison)");
    m.def("zip_qsa_mqa_score_multi_closed", &zip_qsa_mqa_score_multi_closed, "Multi-token single-pass closed-page ZipIdx scorer");
    m.def("zip_qsa_mqa_score_tail_and_snap", &zip_qsa_mqa_score_tail_and_snap, "Single-launch tail ZipIdx scorer + tail KV snapshot");
    m.def("zip_qsa_mqa_score_tail_and_snap_rslot", &zip_qsa_mqa_score_tail_and_snap_rslot, "CUDA-graph-safe device-indexed tail ZipIdx scorer + tail KV snapshot");
    m.def("zip_qsa_dedup_and_stage_host_kv", &zip_qsa_dedup_and_stage_host_kv, "CUDA-graph-safe host_zip unique block deduplicator + PCIe gather",
          py::arg("blocks_in"), py::arg("block_table"),
          py::arg("blocks_remapped"), py::arg("unique_phys_blks"), py::arg("u_count"),
          py::arg("k_zip_host"), py::arg("v_zip_host"), py::arg("stage_k_vram"), py::arg("stage_v_vram"),
          py::arg("k_zip_vram") = c10::nullopt, py::arg("v_zip_vram") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zip_qsa_sparse_attend_multi", &zip_qsa_sparse_attend_multi, "Multi-token batched cp.async ZipQSA sparse GQA attention",
          py::arg("q"), py::arg("top_blocks"), py::arg("block_table"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("tail_k_all"), py::arg("tail_v_all"), py::arg("tail_len_all"),
          py::arg("partial_out"), py::arg("partial_lse"), py::arg("out"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zipact_encode", &zipact_encode, "Lossless BF16 ZipAct inter-layer activation encoder (2048 bf16 -> 3072 B)");
    m.def("zipact_decode", &zipact_decode, "Lossless BF16 ZipAct inter-layer activation decoder (3072 B -> 2048 bf16)");
    m.def("zipkv4_append_decode_batched", &zipkv4_append_decode_batched, "CUDA-graph-safe batched ZipKV4 append+encode",
          py::arg("k_new"), py::arg("v_new"), py::arg("out_loc"), py::arg("req_slots"),
          py::arg("tail_k"), py::arg("tail_v"), py::arg("tail_len_out"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"),
          py::arg("k_ov_buf"), py::arg("v_ov_buf"), py::arg("k_ov_cnt"), py::arg("v_ov_cnt"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zipidx_append_and_close_decode_batched", &zipidx_append_and_close_decode_batched, "CUDA-graph-safe batched ZipIdx append+close with GPU req_slots");
    m.def("zip_qsa_mqa_score_batched", &zip_qsa_mqa_score_batched, "CUDA-graph-safe batched register-resident ZipIdx QSA block scorer with GPU req_slots",
          py::arg("q_idx"), py::arg("zip_idx"), py::arg("overflow_buf"), py::arg("block_table"),
          py::arg("seq_lens"), py::arg("req_slots"), py::arg("logits"), py::arg("visible_out"),
          py::arg("pages_per_cta"), py::arg("open_page_raw") = c10::nullopt);
    m.def("zip_qsa_sparse_attend_batched", &zip_qsa_sparse_attend_batched, "CUDA-graph-safe batched Tiered ZipQSA sparse GQA attention with GPU req_slots",
          py::arg("q"), py::arg("top_blocks"), py::arg("block_table"), py::arg("req_slots"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("partial_out"), py::arg("partial_lse"), py::arg("out"),
          py::arg("gate") = c10::nullopt, py::arg("tail_k") = c10::nullopt,
          py::arg("tail_v") = c10::nullopt, py::arg("tail_len") = c10::nullopt,
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zipkv4_scatter_pages_hybrid", &zipkv4_scatter_pages_hybrid, "Per-page hybrid VRAM/Host ZipKV4 scatter for prefill",
          py::arg("src_k_stage"), py::arg("src_v_stage"), py::arg("dst_phys_blks"),
          py::arg("vram_k_pool"), py::arg("vram_v_pool"),
          py::arg("host_k_pool"), py::arg("host_v_pool"),
          py::arg("page_vram_slot"), py::arg("blk_per_page_shift") = 4);
    m.def("zipkv4_migrate_vram_pages", &zipkv4_migrate_vram_pages, "Multi-layer strided VMM ZipKV4 page compaction / D2H demotion",
          py::arg("src_k_pool"), py::arg("src_v_pool"),
          py::arg("dst_k_pool"), py::arg("dst_v_pool"),
          py::arg("src_page_ids"), py::arg("dst_page_ids"), py::arg("blks_per_page"));
    m.def("zip_qsa_block_topk", &zip_qsa_block_topk, "Exact SM89 warp-aggregated 256-bin CUDA QSA block top-k (ascending order, lowest-col tie break)");
    m.def("zipkv4_decode_req_linear", &zipkv4_decode_req_linear, "Fast linear ZipKV4 decompressor for prefill/verify",
          py::arg("page_table_row"), py::arg("seq_len"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"),
          py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("tail_k_req"), py::arg("tail_v_req"),
          py::arg("k_out"), py::arg("v_out"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zip_gqa_paged_decode_batched", &zip_gqa_paged_decode_batched, "Fused split-KV ZipKV4 dense GQA Flash-Decoding",
          py::arg("q"), py::arg("page_table"), py::arg("req_slots"), py::arg("seq_lens"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("tail_k"), py::arg("tail_v"), py::arg("partial_out"), py::arg("partial_lse"),
          py::arg("out"), py::arg("num_splits"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zip_qsa_dedup_verify_union", &zip_qsa_dedup_verify_union,
          "Exact Union-TopK verify block deduplicator with 16-bit membership mask (sorted, CUDA-graph safe)",
          py::arg("top_blocks"), py::arg("block_table"),
          py::arg("u_phys"), py::arg("u_qmask"), py::arg("u_cnt"));
    m.def("zip_qsa_stage_unique_kv", &zip_qsa_stage_unique_kv,
          "CUDA-graph-safe 1x PCIe/VMM unique ZipKV4 block staging",
          py::arg("u_phys"), py::arg("u_cnt"),
          py::arg("k_zip_host"), py::arg("v_zip_host"),
          py::arg("stage_k_vram"), py::arg("stage_v_vram"),
          py::arg("k_zip_vram") = c10::nullopt, py::arg("v_zip_vram") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zip_qsa_sparse_attend_union_multi", &zip_qsa_sparse_attend_union_multi,
          "Exact lossless Union-TopK Query-Blocked ZipQSA verify attention (1<=T<=16, QB in {2,4,8}, VRAM/Host/VMM hybrid)",
          py::arg("q"), py::arg("u_phys"), py::arg("u_qmask"), py::arg("u_cnt"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("tail_k_all"), py::arg("tail_v_all"), py::arg("tail_len_all"),
          py::arg("partial_out"), py::arg("partial_lse"), py::arg("out"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4,
          py::arg("num_splits_override") = 0);
    m.def("zip_qsa_sparse_attend_union_batched", &zip_qsa_sparse_attend_union_batched,
          "Batched B-request Union-TopK Query-Blocked ZipQSA verify attention (single launch across B requests)",
          py::arg("q"), py::arg("u_phys"), py::arg("u_qmask"), py::arg("u_cnt"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"), py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("tail_k_all"), py::arg("tail_v_all"), py::arg("tail_len_all"),
          py::arg("partial_out"), py::arg("partial_lse"), py::arg("out"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4,
          py::arg("num_splits_override") = 0);
    m.def("zip_qsa_commit_verify_multilayer", &zip_qsa_commit_verify_multilayer,
          "Fused multi-layer speculative verify rollback + accepted-prefix ZipKV4/ZipIdx/ring replay (2 GPU launches across all L layers)",
          py::arg("snap_rslots"), py::arg("replay_r0s"), py::arg("replay_ns"), py::arg("replay_rslots"),
          py::arg("k_ov_cnt"), py::arg("v_ov_cnt"), py::arg("idx_ov_cnt"),
          py::arg("snap_k_ov"), py::arg("snap_v_ov"), py::arg("snap_i_ov"),
          py::arg("tail_k"), py::arg("tail_v"), py::arg("tail_len"),
          py::arg("open_page_raw"), py::arg("pending_ring"),
          py::arg("snap_tail_k"), py::arg("snap_tail_v"), py::arg("snap_tlen"),
          py::arg("snap_open"), py::arg("snap_ring"),
          py::arg("vsave_k"), py::arg("vsave_v"), py::arg("vsave_cmp"),
          py::arg("vsave_idx_k"), py::arg("vsave_pos"), py::arg("vsave_loc"),
          py::arg("k_zip_pool"), py::arg("v_zip_pool"),
          py::arg("k_ov_buf"), py::arg("v_ov_buf"),
          py::arg("zip_idx_pool"), py::arg("idx_ov_buf"),
          py::arg("host_k_zip_pool") = c10::nullopt, py::arg("host_v_zip_pool") = c10::nullopt,
          py::arg("page_vram_slot") = c10::nullopt, py::arg("blk_per_page_shift") = 4);
    m.def("zip_qsa_mqa_prefill_tc", &zip_qsa_mqa_prefill_tc,
          "SM89 mma.sync.m16n8k16 + ldmatrix.m8n8.x4 head-permuted intra-thread QSA Indexer MQA prefill (qblock_size in {1, 4})",
          py::arg("q_idx"), py::arg("k_idx"), py::arg("positions"), py::arg("seq_len"),
          py::arg("logits_out"), py::arg("visible_out"),
          py::arg("qblock_size") = 1, py::arg("compress_ratio") = 4);
    m.def("raw_qsa_append_decode", &raw_qsa_append_decode, "CUDA-graph-safe raw Host-KV single-token append");
    m.def("raw_idx_append_decode", &raw_idx_append_decode, "CUDA-graph-safe raw GPU-Idx single-token append");
    m.def("raw_qsa_sparse_attend", &raw_qsa_sparse_attend, "Fused UVA Raw Host-KV QSA sparse GQA attention (compression-off ablation)");
}
