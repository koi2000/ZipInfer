// ZipMP v2: Production Zero-Spill SM89 Four-Pipe Heterogeneous Tensor Core Engine for FreeToken-Zip!
//   Pipe 1: IMMA.16832.S8       (667.2 TOPS)  — Bulk 8-bit Backbone (OneAcc-R15)
//   Pipe 2: IMMA.SP.168128.S4   (2,474 TOPS)  — Dual-Weight Pairwise 2:4 Sparse 4-bit Tails (Layout Mode 1)
//   Pipe 3: HMMA.16816.BF16     (162.8 TFLOPS)— Fused In-Register 1-2% Exact Column-Outlier Epilogue (0 extra HBM!)
//   Pipe 4: Coalesced SMEM Transpose Epilogue — Vectorized bfloat162 stores along N (zero sector amplification!)
//   + Direct `ZipFloat -> ZipMP` Zero-BF16-VRAM Transcoder (`STACK:0`)
//   + Live CUDA 13.2 Green Context Single-GPU PD Partitioner (`cuDevSmResourceSplitByCount`)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cmath>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace zipmp {
namespace {

constexpr float kHiMaxR15    = 112.0f;
constexpr float kInvHiMaxR15 = 1.0f / 112.0f;
constexpr float kRadix15     = 15.0f;
constexpr float kInvRadix15  = 1.0f / 15.0f;

// =========================================================================
// SM89 PTX Primitives & Bank-Conflict-Free SMEM Swizzles
// =========================================================================
__device__ __forceinline__ int swz4(int r, int c) { return c ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz2(int r, int c) { return c ^ ((r >> 2) & 1); }

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void swizzle_cta8(int grid_m, int grid_n, int& bm, int& bn) {
    constexpr int G = 8;
    int linear = blockIdx.y * grid_n + blockIdx.x;
    int group_sz = G * grid_n;
    int grp = linear / group_sz;
    int first_m = grp * G;
    int m_in_grp = min(G, grid_m - first_m);
    int rem = linear - grp * group_sz;
    bm = first_m + (rem % m_in_grp);
    bn = rem / m_in_grp;
}

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_s8(int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s4(int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_sp_s4(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t e) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0x0;\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(e));
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Scalarized pairwise 2:4 selector (ZERO local stack arrays!)
__device__ __forceinline__ uint32_t pack_pairwise_2_4_s(
    int v0, int v1, int v2, int v3, int v4, int v5, int v6, int v7, uint8_t& b0, uint8_t& b1) {
    int e0 = v0 * v0 + v1 * v1;
    int e1 = v2 * v2 + v3 * v3;
    int e2 = v4 * v4 + v5 * v5;
    int e3 = v6 * v6 + v7 * v7;
    int p0 = 0, m0 = e0;
    if (e1 > m0) { p0 = 1; m0 = e1; }
    if (e2 > m0) { p0 = 2; m0 = e2; }
    if (e3 > m0) { p0 = 3; m0 = e3; }
    int p1 = -1, m1 = -1;
    if (p0 != 0 && e0 > m1) { p1 = 0; m1 = e0; }
    if (p0 != 1 && e1 > m1) { p1 = 1; m1 = e1; }
    if (p0 != 2 && e2 > m1) { p1 = 2; m1 = e2; }
    if (p0 != 3 && e3 > m1) { p1 = 3; m1 = e3; }
    int i0 = min(p0, p1), i1 = max(p0, p1);
    auto get_pair = [&](int idx) -> uint8_t {
        if (idx == 0) return static_cast<uint8_t>((v0 & 0xF) | ((v1 & 0xF) << 4));
        if (idx == 1) return static_cast<uint8_t>((v2 & 0xF) | ((v3 & 0xF) << 4));
        if (idx == 2) return static_cast<uint8_t>((v4 & 0xF) | ((v5 & 0xF) << 4));
        return static_cast<uint8_t>((v6 & 0xF) | ((v7 & 0xF) << 4));
    };
    b0 = get_pair(i0);
    b1 = get_pair(i1);
    return static_cast<uint32_t>(i0 | (i1 << 2));
}

// =========================================================================
// Helper: Fused In-Register BF16 Outlier Epilogue (Pipe 3: HMMA.16816.BF16!)
//   Adds W_out[BM, K_out] @ X_out[BN, K_out]^T directly into `acc[MT][NT][4]` in registers!
//   Reuses `smem` after K-loop finishes (ZERO extra VRAM, ZERO extra HBM pass on Y!).
//   K_out MUST be a multiple of 16 (e.g., 16, 32, 48, 64, 80, 96).
// =========================================================================
template <int BM, int BN, int MT, int NT>
__device__ __forceinline__ void apply_bf16_outlier_epilogue(
    float acc[MT][NT][4], uint8_t* smem,
    const __nv_bfloat16* __restrict__ W_out, const __nv_bfloat16* __restrict__ X_out,
    int n0, int m0, int wm, int wn, int N, int M, int K_out) {
    if (K_out <= 0 || W_out == nullptr || X_out == nullptr) return;
    // Process in chunks of K=16 BF16 (= 32 bytes/row -> 2 chunks of 16B per row -> exact swz2!)
    // SMEM needed: BM * 32B (max 8 KB) + BN * 32B (max 4 KB) = ONLY 12 KB!
    int tid = threadIdx.x, lane = tid & 31;
    uint32_t sbase = smem_u32(smem);
    constexpr uint32_t A_BF_B = BM * 32;
    int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;

    int cr = tid >> 1, cc = tid & 1;  // 128 rows x 2 chunks of 16B (each chunk = 8 BF16)
    for (int k = 0; k < K_out; k += 16) {
        __syncthreads();
        // Load W_out [BM, 16 bf16]
        #pragma unroll
        for (int r_off = 0; r_off < BM; r_off += 128) {
            int r = cr + r_off;
            bool ok = (n0 + r) < N;
            cp_async16(sbase + r * 32 + (swz2(r, cc) << 4),
                       W_out + static_cast<size_t>(ok ? (n0 + r) : 0) * K_out + k + cc * 8, ok);
        }
        // Load X_out [BN, 16 bf16] (BN = 128 -> 1 iter)
        {
            int r = cr;
            bool ok = (m0 + r) < M;
            cp_async16(sbase + A_BF_B + r * 32 + (swz2(r, cc) << 4),
                       X_out + static_cast<size_t>(ok ? (m0 + r) : 0) * K_out + k + cc * 8, ok);
        }
        cp_commit(); cp_wait<0>(); __syncthreads();

        uint32_t af[MT][4], bf[NT][2];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wm + mt * 16 + a_rl;
            ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sbase + r * 32 + (swz2(r, a_cl) << 4));
        }
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            int r = wn + nt2 * 16 + b_rl;
            ldsm_x4(bf[2 * nt2][0], bf[2 * nt2][1], bf[2 * nt2 + 1][0], bf[2 * nt2 + 1][1],
                    sbase + A_BF_B + r * 32 + (swz2(r, b_cl) << 4));
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                mma_bf16(acc[mt][n], af[mt], bf[n][0], bf[n][1]);
            }
    }
}

// =========================================================================
// Helper: Coalesced SMEM Transpose Epilogue (Pipe 4: 100% coalesced bfloat162/uint4 along N!)
//   Writes transposed acc[MT][NT][4] (A=N [BM], B=M [BN]) into smem[BN][BM + 8] as BF16,
//   then all 256 threads stream out 100% coalesced 16-byte uint4 (8 BF16) stores along N!
//   SMEM: 128 * (256 + 8) * 2B = 67,584 B (for BM=256, BN=128) or 34,816 B (for BM=128, BN=128) <= 96 KB!
// =========================================================================
template <int BM, int BN, int MT, int NT>
__device__ __forceinline__ void store_coalesced_transpose_epilogue(
    float acc[MT][NT][4], uint8_t* smem,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int n0, int m0, int wm, int wn, int g, int t4, int M, int N) {
    __syncthreads();
    constexpr int LD = BM + 8;  // +8 BF16 pad eliminates bank conflicts!
    __nv_bfloat16* sY = reinterpret_cast<__nv_bfloat16*>(smem);

    // Phase 1: Write thread's tile into sY[m_local][n_local] (with fused bias!)
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int nl0 = wm + mt * 16 + g, nl1 = nl0 + 8;
        float b0 = (bias != nullptr && (n0 + nl0) < N) ? __bfloat162float(__ldg(&bias[n0 + nl0])) : 0.0f;
        float b1 = (bias != nullptr && (n0 + nl1) < N) ? __bfloat162float(__ldg(&bias[n0 + nl1])) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int ml0 = wn + nt * 8 + t4 * 2;
            sY[ml0 * LD + nl0]       = __float2bfloat16_rn(acc[mt][nt][0] + b0);
            sY[(ml0 + 1) * LD + nl0] = __float2bfloat16_rn(acc[mt][nt][1] + b0);
            sY[ml0 * LD + nl1]       = __float2bfloat16_rn(acc[mt][nt][2] + b1);
            sY[(ml0 + 1) * LD + nl1] = __float2bfloat16_rn(acc[mt][nt][3] + b1);
        }
    }
    __syncthreads();

    // Phase 2: Coalesced vectorized 16-byte (8 BF16) stores along N!
    // BM = 128 -> 16 chunks of 8 BF16 per row; BM = 256 -> 32 chunks of 8 BF16 per row!
    constexpr int CHUNKS_PER_ROW = BM / 8;  // 16 or 32
    int tid = threadIdx.x;
    if constexpr (CHUNKS_PER_ROW == 32) {
        // 256 threads = 8 rows per iter (each warp = 1 row of 256 BF16 = 512 bytes = 4 cache lines, 100% coalesced!)
        int r_in = tid >> 5, c_in = tid & 31;
        bool full_n = (n0 + BM <= N);
        #pragma unroll
        for (int r = r_in; r < BN; r += 8) {
            int gm = m0 + r;
            if (gm < M) {
                int gn = n0 + c_in * 8;
                if (full_n || (gn + 8 <= N)) {
                    *reinterpret_cast<uint4*>(Y + static_cast<size_t>(gm) * N + gn) =
                        *reinterpret_cast<const uint4*>(sY + r * LD + c_in * 8);
                } else {
                    for (int j = 0; j < 8 && gn + j < N; ++j)
                        Y[static_cast<size_t>(gm) * N + gn + j] = sY[r * LD + c_in * 8 + j];
                }
            }
        }
    } else {
        // BM = 128: 16 chunks/row -> 256 threads = 16 rows per iter (8 iters for BN=128!)
        int r_in = tid >> 4, c_in = tid & 15;
        bool full_n = (n0 + BM <= N);
        #pragma unroll
        for (int r = r_in; r < BN; r += 16) {
            int gm = m0 + r;
            if (gm < M) {
                int gn = n0 + c_in * 8;
                if (full_n || (gn + 8 <= N)) {
                    *reinterpret_cast<uint4*>(Y + static_cast<size_t>(gm) * N + gn) =
                        *reinterpret_cast<const uint4*>(sY + r * LD + c_in * 8);
                } else {
                    for (int j = 0; j < 8 && gn + j < N; ++j)
                        Y[static_cast<size_t>(gm) * N + gn + j] = sY[r * LD + c_in * 8 + j];
                }
            }
        }
    }
}

// =========================================================================
// KERNEL 1: Pack BF16 Weight W[N, K] -> Exact OneAcc-R15 + Pairwise 2:4 (Layout Mode 1)
// =========================================================================
template <int GROUP_SIZE>
__global__ void zipmp_pack_weight_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,
    int8_t* __restrict__ W_hi8,
    uint8_t* __restrict__ W_lo4_sp,
    uint32_t* __restrict__ W_lo4_meta,
    uint8_t* __restrict__ W_top4_sp,
    uint32_t* __restrict__ W_top4_meta,
    uint8_t* __restrict__ W_lo4_dense,
    uint8_t* __restrict__ W_top4_dense,
    float* __restrict__ sW,
    int N, int K) {
    int lane = threadIdx.x, wid = threadIdx.y;
    int KT128 = K >> 7;
    int num_groups = (GROUP_SIZE == 0) ? 1 : (K / GROUP_SIZE);

    auto quant8 = [&](uint4 u, float inv_s, int8_t* dst_h, uint8_t* dst_ld, uint8_t* dst_td,
                      uint8_t& lb0, uint8_t& lb1, uint8_t& tb0, uint8_t& tb1,
                      uint32_t& code_lo, uint32_t& code_top) {
        __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
        __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
        auto q1 = [&](__nv_bfloat16 bv, int& h, int& t, int& l) {
            float vn = __bfloat162float(bv) * inv_s;
            float hf = fminf(fmaxf(rintf(vn), -kHiMaxR15), kHiMaxR15);
            h = static_cast<int>(hf);
            t = max(-7, min(7, __float2int_rn(hf * kInvRadix15)));
            l = max(-7, min(7, __float2int_rn((vn - hf) * kRadix15)));
        };
        int h0,t0,l0, h1,t1,l1, h2,t2,l2, h3,t3,l3, h4,t4v,l4, h5,t5,l5, h6,t6,l6, h7,t7,l7;
        q1(p0.x, h0,t0,l0); q1(p0.y, h1,t1,l1); q1(p1.x, h2,t2,l2); q1(p1.y, h3,t3,l3);
        q1(p2.x, h4,t4v,l4); q1(p2.y, h5,t5,l5); q1(p3.x, h6,t6,l6); q1(p3.y, h7,t7,l7);
        uint32_t w0 = (static_cast<uint8_t>(static_cast<int8_t>(h0))) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h1))) << 8) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h2))) << 16) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h3))) << 24);
        uint32_t w1 = (static_cast<uint8_t>(static_cast<int8_t>(h4))) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h5))) << 8) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h6))) << 16) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h7))) << 24);
        *reinterpret_cast<uint2*>(dst_h) = make_uint2(w0, w1);
        if (dst_ld != nullptr) {
            uint32_t ld = ((l0 & 0xF) | ((l1 & 0xF) << 4)) |
                          (((l2 & 0xF) | ((l3 & 0xF) << 4)) << 8) |
                          (((l4 & 0xF) | ((l5 & 0xF) << 4)) << 16) |
                          (((l6 & 0xF) | ((l7 & 0xF) << 4)) << 24);
            uint32_t td = ((t0 & 0xF) | ((t1 & 0xF) << 4)) |
                          (((t2 & 0xF) | ((t3 & 0xF) << 4)) << 8) |
                          (((t4v & 0xF) | ((t5 & 0xF) << 4)) << 16) |
                          (((t6 & 0xF) | ((t7 & 0xF) << 4)) << 24);
            *reinterpret_cast<uint32_t*>(dst_ld) = ld;
            *reinterpret_cast<uint32_t*>(dst_td) = td;
        }
        code_lo  = pack_pairwise_2_4_s(l0, l1, l2, l3, l4, l5, l6, l7, lb0, lb1);
        code_top = pack_pairwise_2_4_s(t0, t1, t2, t3, t4v, t5, t6, t7, tb0, tb1);
    };

    if constexpr (GROUP_SIZE == 0) {
        int n = blockIdx.x * blockDim.y + wid;
        if (n >= N) return;
        const __nv_bfloat16* wrow = W + static_cast<size_t>(n) * K;
        float amax = 1e-12f;
        int n_vec8 = K >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(wrow);
        for (int i = lane; i < n_vec8; i += 32) {
            uint4 u = wv[i];
            __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
            __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
            __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
            __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
            amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(p0.x)), fabsf(__bfloat162float(p0.y))));
            amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(p1.x)), fabsf(__bfloat162float(p1.y))));
            amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(p2.x)), fabsf(__bfloat162float(p2.y))));
            amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(p3.x)), fabsf(__bfloat162float(p3.y))));
        }
        amax = warp_max_f(amax);
        float inv_s = kHiMaxR15 / amax;
        if (lane == 0) sW[n] = amax * kInvHiMaxR15;

        int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
        int8_t* dst_h8 = W_hi8 + static_cast<size_t>(n) * K;
        uint8_t* dst_l_sp = W_lo4_sp + static_cast<size_t>(n) * (K >> 2);
        uint8_t* dst_t_sp = W_top4_sp + static_cast<size_t>(n) * (K >> 2);
        uint8_t* dst_l_dn = W_lo4_dense ? (W_lo4_dense + static_cast<size_t>(n) * (K >> 1)) : nullptr;
        uint8_t* dst_t_dn = W_top4_dense ? (W_top4_dense + static_cast<size_t>(n) * (K >> 1)) : nullptr;

        for (int kt = 0; kt < KT128; kt += 2) {
            int sub_kt = kt + (lane >> 4), grp = lane & 15;
            uint32_t code_lo = 0, code_top = 0;
            if (sub_kt < KT128) {
                int k_base = sub_kt * 128 + grp * 8;
                uint4 u = *reinterpret_cast<const uint4*>(wrow + k_base);
                uint8_t lb0, lb1, tb0, tb1;
                quant8(u, inv_s, dst_h8 + k_base,
                       dst_l_dn ? (dst_l_dn + (k_base >> 1)) : nullptr,
                       dst_t_dn ? (dst_t_dn + (k_base >> 1)) : nullptr,
                       lb0, lb1, tb0, tb1, code_lo, code_top);
                int sp_off = sub_kt * 32 + grp * 2;
                dst_l_sp[sp_off] = lb0; dst_l_sp[sp_off + 1] = lb1;
                dst_t_sp[sp_off] = tb0; dst_t_sp[sp_off + 1] = tb1;
            }
            int grp8 = grp & 7;
            uint32_t s_lo = code_lo << (grp8 * 4), s_tp = code_top << (grp8 * 4);
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                s_lo |= __shfl_xor_sync(0xFFFFFFFFu, s_lo, off);
                s_tp |= __shfl_xor_sync(0xFFFFFFFFu, s_tp, off);
            }
            if (grp8 == 0 && sub_kt < KT128) {
                size_t m_idx = (static_cast<size_t>(tile_m) * KT128 + sub_kt) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row);
                W_lo4_meta[m_idx] = s_lo; W_top4_meta[m_idx] = s_tp;
            }
        }
    } else {
        int blk_id = blockIdx.x * blockDim.y + wid;
        if (blk_id >= N * num_groups) return;
        int n = blk_id / num_groups, gb = blk_id - n * num_groups;
        int k_base = gb * 256 + lane * 8;
        uint4 u = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K + k_base);
        __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
        __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
        float amax = fmaxf(1e-12f, fmaxf(fabsf(__bfloat162float(p0.x)), fabsf(__bfloat162float(p0.y))));
        amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(p1.x)), fabsf(__bfloat162float(p1.y))));
        amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(p2.x)), fabsf(__bfloat162float(p2.y))));
        amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(p3.x)), fabsf(__bfloat162float(p3.y))));
        amax = warp_max_f(amax);
        float inv_s = kHiMaxR15 / amax;
        if (lane == 0) sW[blk_id] = amax * kInvHiMaxR15;

        uint8_t lb0, lb1, tb0, tb1;
        uint32_t code_lo, code_top;
        quant8(u, inv_s, W_hi8 + static_cast<size_t>(n) * K + k_base,
               W_lo4_dense ? (W_lo4_dense + static_cast<size_t>(n) * (K >> 1) + (k_base >> 1)) : nullptr,
               W_top4_dense ? (W_top4_dense + static_cast<size_t>(n) * (K >> 1) + (k_base >> 1)) : nullptr,
               lb0, lb1, tb0, tb1, code_lo, code_top);
        int sub_kt = gb * 2 + (lane >> 4), grp = lane & 15;
        int sp_off = sub_kt * 32 + grp * 2;
        W_lo4_sp[static_cast<size_t>(n) * (K >> 2) + sp_off]     = lb0;
        W_lo4_sp[static_cast<size_t>(n) * (K >> 2) + sp_off + 1] = lb1;
        W_top4_sp[static_cast<size_t>(n) * (K >> 2) + sp_off]     = tb0;
        W_top4_sp[static_cast<size_t>(n) * (K >> 2) + sp_off + 1] = tb1;

        int grp8 = grp & 7;
        uint32_t s_lo = code_lo << (grp8 * 4), s_tp = code_top << (grp8 * 4);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            s_lo |= __shfl_xor_sync(0xFFFFFFFFu, s_lo, off);
            s_tp |= __shfl_xor_sync(0xFFFFFFFFu, s_tp, off);
        }
        if (grp8 == 0) {
            int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
            size_t m_idx = (static_cast<size_t>(tile_m) * KT128 + sub_kt) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row);
            W_lo4_meta[m_idx] = s_lo; W_top4_meta[m_idx] = s_tp;
        }
    }
}

// =========================================================================
// KERNEL 1B: Zero-Spill (`STACK:0`) Direct `ZipFloat -> ZipMP` Transcoder!
// =========================================================================
__global__ void zipmp_zf_to_zipmp_perrow_kernel(
    const uint8_t* __restrict__ p8, const uint8_t* __restrict__ ec, const uint8_t* __restrict__ lut,
    const int32_t* __restrict__ eo, const uint8_t* __restrict__ esc,
    int8_t* __restrict__ W_hi8,
    uint8_t* __restrict__ W_lo4_sp, uint32_t* __restrict__ W_lo4_meta,
    uint8_t* __restrict__ W_top4_sp, uint32_t* __restrict__ W_top4_meta,
    float* __restrict__ sW, int N, int K, int blk) {
    extern __shared__ __align__(16) uint16_t s_row[];
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;
    int nb_per_row = K / blk, plane = blk >> 3;

    __shared__ float s_wmax[8];
    float local_amax = 1e-12f;

    // Decode ZipFloat blocks straight into SMEM `s_row[K]` AND compute row amax in the SAME pass!
    for (int b = wid; b < nb_per_row; b += nwarps) {
        int bid = n * nb_per_row + b;
        const uint8_t* p8_b  = p8  + static_cast<size_t>(bid) * blk;
        const uint8_t* ec0_b = ec  + static_cast<size_t>(bid) * (3 * plane);
        const uint8_t* ec1_b = ec0_b + plane;
        const uint8_t* ec2_b = ec1_b + plane;
        const uint8_t* lut_b = lut + static_cast<size_t>(bid) * 8;
        const uint8_t* esc_b = esc + eo[bid];
        uint32_t lut0 = *reinterpret_cast<const uint32_t*>(lut_b);
        uint32_t lut1 = *reinterpret_cast<const uint32_t*>(lut_b + 4);
        int esc_run = 0;
        for (int p_base = 0; p_base < plane; p_base += 32) {
            int p = p_base + lane;
            uint8_t m0 = (p < plane) ? ec0_b[p] : 0;
            uint8_t m1 = (p < plane) ? ec1_b[p] : 0;
            uint8_t m2 = (p < plane) ? ec2_b[p] : 0;
            int ecnt = __popc(static_cast<uint32_t>(m0 & m1 & m2));
            int pref = ecnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                if (lane >= off) pref += v;
            }
            int my_esc_off = esc_run + (pref - ecnt);
            esc_run += __shfl_sync(0xFFFFFFFFu, pref, 31);
            if (p < plane) {
                int k0 = b * blk + (p << 3);
                uint2 p8v = *reinterpret_cast<const uint2*>(p8_b + (p << 3));
                auto dec1 = [&](uint32_t sm, int j) -> uint16_t {
                    uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                    uint32_t ex = (c == 7u) ? static_cast<uint32_t>(esc_b[my_esc_off++])
                                            : ((c < 4u) ? ((lut0 >> (c * 8)) & 0xFFu) : ((lut1 >> ((c - 4u) * 8)) & 0xFFu));
                    uint16_t u16 = static_cast<uint16_t>(((sm & 0x80u) << 8) | (ex << 7) | (sm & 0x7Fu));
                    float fv = __uint_as_float(static_cast<uint32_t>(u16) << 16);
                    local_amax = fmaxf(local_amax, fabsf(fv));
                    return u16;
                };
                uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
                uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
                uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
                uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
                uint4 pack4 = make_uint4(
                    static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
                    static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
                    static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
                    static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16));
                *reinterpret_cast<uint4*>(s_row + k0) = pack4;
            }
        }
    }
    local_amax = warp_max_f(local_amax);
    if (lane == 0) s_wmax[wid] = local_amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? s_wmax[lane] : 1e-12f;
        v = warp_max_f(v);
        if (lane == 0) { s_wmax[0] = v; sW[n] = v * kInvHiMaxR15; }
    }
    __syncthreads();
    float inv_s = kHiMaxR15 / s_wmax[0];

    // Scalarized Pack directly from SMEM (ZERO stack spill!)
    int KT128 = K >> 7;
    int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
    int8_t* dst_h8 = W_hi8 + static_cast<size_t>(n) * K;
    uint8_t* dst_l_sp = W_lo4_sp + static_cast<size_t>(n) * (K >> 2);
    uint8_t* dst_t_sp = W_top4_sp + static_cast<size_t>(n) * (K >> 2);

    for (int kt_base = wid * 2; kt_base < KT128; kt_base += nwarps * 2) {
        int sub_kt = kt_base + (lane >> 4), grp = lane & 15;
        uint32_t code_lo = 0, code_top = 0;
        if (sub_kt < KT128) {
            int k_base = sub_kt * 128 + grp * 8;
            uint4 u = *reinterpret_cast<const uint4*>(s_row + k_base);
            __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
            __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
            __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
            __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
            auto q1 = [&](__nv_bfloat16 bv, int& h, int& t, int& l) {
                float vn = __bfloat162float(bv) * inv_s;
                float hf = fminf(fmaxf(rintf(vn), -kHiMaxR15), kHiMaxR15);
                h = static_cast<int>(hf);
                t = max(-7, min(7, __float2int_rn(hf * kInvRadix15)));
                l = max(-7, min(7, __float2int_rn((vn - hf) * kRadix15)));
            };
            int h0,t0,l0, h1,t1,l1, h2,t2,l2, h3,t3,l3, h4,t4v,l4, h5,t5,l5, h6,t6,l6, h7,t7,l7;
            q1(p0.x, h0,t0,l0); q1(p0.y, h1,t1,l1); q1(p1.x, h2,t2,l2); q1(p1.y, h3,t3,l3);
            q1(p2.x, h4,t4v,l4); q1(p2.y, h5,t5,l5); q1(p3.x, h6,t6,l6); q1(p3.y, h7,t7,l7);
            uint32_t w0 = (static_cast<uint8_t>(static_cast<int8_t>(h0))) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h1))) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h2))) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h3))) << 24);
            uint32_t w1 = (static_cast<uint8_t>(static_cast<int8_t>(h4))) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h5))) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h6))) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h7))) << 24);
            *reinterpret_cast<uint2*>(dst_h8 + k_base) = make_uint2(w0, w1);
            uint8_t lb0, lb1, tb0, tb1;
            code_lo  = pack_pairwise_2_4_s(l0, l1, l2, l3, l4, l5, l6, l7, lb0, lb1);
            code_top = pack_pairwise_2_4_s(t0, t1, t2, t3, t4v, t5, t6, t7, tb0, tb1);
            int sp_off = sub_kt * 32 + grp * 2;
            dst_l_sp[sp_off] = lb0; dst_l_sp[sp_off + 1] = lb1;
            dst_t_sp[sp_off] = tb0; dst_t_sp[sp_off + 1] = tb1;
        }
        int grp8 = grp & 7;
        uint32_t s_lo = code_lo << (grp8 * 4), s_tp = code_top << (grp8 * 4);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            s_lo |= __shfl_xor_sync(0xFFFFFFFFu, s_lo, off);
            s_tp |= __shfl_xor_sync(0xFFFFFFFFu, s_tp, off);
        }
        if (grp8 == 0 && sub_kt < KT128) {
            size_t m_idx = (static_cast<size_t>(tile_m) * KT128 + sub_kt) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row);
            W_lo4_meta[m_idx] = s_lo; W_top4_meta[m_idx] = s_tp;
        }
    }
}

// =========================================================================
// KERNEL 2: Fused Online Activation Quantize + Outlier Column Masking (`OneAcc-R15`)
// =========================================================================
template <int GROUP_SIZE>
__global__ void zipmp_quantize_x_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ outlier_mask,
    int8_t* __restrict__ X_hi8,
    uint8_t* __restrict__ X_top4,
    uint8_t* __restrict__ X_lo4,
    float* __restrict__ sX,
    int M, int K) {
    int lane = threadIdx.x, wid = threadIdx.y;
    if constexpr (GROUP_SIZE == 0) {
        int m = blockIdx.x * blockDim.y + wid;
        if (m >= M) return;
        const __nv_bfloat16* xrow = X + static_cast<size_t>(m) * K;
        float amax = 1e-12f;
        int n_vec8 = K >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xrow);
        for (int i = lane; i < n_vec8; i += 32) {
            uint4 u = xv[i];
            int k0 = i * 8;
            __nv_bfloat162 p[4];
            p[0] = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
            p[1] = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
            p[2] = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
            p[3] = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = __bfloat162float(p[j].x), b = __bfloat162float(p[j].y);
                if (outlier_mask != nullptr) {
                    if (outlier_mask[k0 + 2 * j])     a = 0.0f;
                    if (outlier_mask[k0 + 2 * j + 1]) b = 0.0f;
                }
                amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
            }
        }
        amax = warp_max_f(amax);
        float inv_s = kHiMaxR15 / amax;
        if (lane == 0) sX[m] = amax * kInvHiMaxR15;

        int8_t* dst_h = X_hi8 + static_cast<size_t>(m) * K;
        uint8_t* dst_t = X_top4 + static_cast<size_t>(m) * (K >> 1);
        uint8_t* dst_l = X_lo4 + static_cast<size_t>(m) * (K >> 1);
        for (int i = lane; i < n_vec8; i += 32) {
            uint4 u = xv[i];
            int k0 = i * 8;
            __nv_bfloat162 p[4];
            p[0] = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
            p[1] = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
            p[2] = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
            p[3] = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
            uint8_t hb[8], tb[4], lb[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = __bfloat162float(p[j].x), b = __bfloat162float(p[j].y);
                if (outlier_mask != nullptr) {
                    if (outlier_mask[k0 + 2 * j])     a = 0.0f;
                    if (outlier_mask[k0 + 2 * j + 1]) b = 0.0f;
                }
                float va = a * inv_s, vb = b * inv_s;
                float ha = fminf(fmaxf(rintf(va), -kHiMaxR15), kHiMaxR15);
                float hb_f = fminf(fmaxf(rintf(vb), -kHiMaxR15), kHiMaxR15);
                hb[2 * j]     = static_cast<uint8_t>(static_cast<int8_t>(ha));
                hb[2 * j + 1] = static_cast<uint8_t>(static_cast<int8_t>(hb_f));
                int ta = max(-7, min(7, __float2int_rn(ha * kInvRadix15)));
                int tb_v = max(-7, min(7, __float2int_rn(hb_f * kInvRadix15)));
                int la = max(-7, min(7, __float2int_rn((va - ha) * kRadix15)));
                int lb_v = max(-7, min(7, __float2int_rn((vb - hb_f) * kRadix15)));
                tb[j] = static_cast<uint8_t>((ta & 0xF) | ((tb_v & 0xF) << 4));
                lb[j] = static_cast<uint8_t>((la & 0xF) | ((lb_v & 0xF) << 4));
            }
            *reinterpret_cast<uint2*>(dst_h + k0) = *reinterpret_cast<uint2*>(hb);
            *reinterpret_cast<uint32_t*>(dst_t + (k0 >> 1)) = *reinterpret_cast<uint32_t*>(tb);
            *reinterpret_cast<uint32_t*>(dst_l + (k0 >> 1)) = *reinterpret_cast<uint32_t*>(lb);
        }
    } else {
        int num_groups = K >> 8;
        int blk_id = blockIdx.x * blockDim.y + wid;
        if (blk_id >= M * num_groups) return;
        int m = blk_id / num_groups, gb = blk_id - m * num_groups;
        int k0 = gb * 256 + lane * 8;
        uint4 u = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k0);
        __nv_bfloat162 p[4];
        p[0] = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        p[1] = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        p[2] = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
        p[3] = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
        float fv[8], amax = 1e-12f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = __bfloat162float(p[j].x), b = __bfloat162float(p[j].y);
            if (outlier_mask != nullptr) {
                if (outlier_mask[k0 + 2 * j])     a = 0.0f;
                if (outlier_mask[k0 + 2 * j + 1]) b = 0.0f;
            }
            fv[2 * j] = a; fv[2 * j + 1] = b;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
        amax = warp_max_f(amax);
        float inv_s = kHiMaxR15 / amax;
        if (lane == 0) sX[blk_id] = amax * kInvHiMaxR15;

        uint8_t hb[8], tb[4], lb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float va = fv[2 * j] * inv_s, vb = fv[2 * j + 1] * inv_s;
            float ha = fminf(fmaxf(rintf(va), -kHiMaxR15), kHiMaxR15);
            float hb_f = fminf(fmaxf(rintf(vb), -kHiMaxR15), kHiMaxR15);
            hb[2 * j]     = static_cast<uint8_t>(static_cast<int8_t>(ha));
            hb[2 * j + 1] = static_cast<uint8_t>(static_cast<int8_t>(hb_f));
            int ta = max(-7, min(7, __float2int_rn(ha * kInvRadix15)));
            int tb_v = max(-7, min(7, __float2int_rn(hb_f * kInvRadix15)));
            int la = max(-7, min(7, __float2int_rn((va - ha) * kRadix15)));
            int lb_v = max(-7, min(7, __float2int_rn((vb - hb_f) * kRadix15)));
            tb[j] = static_cast<uint8_t>((ta & 0xF) | ((tb_v & 0xF) << 4));
            lb[j] = static_cast<uint8_t>((la & 0xF) | ((lb_v & 0xF) << 4));
        }
        *reinterpret_cast<uint2*>(X_hi8 + static_cast<size_t>(m) * K + k0) = *reinterpret_cast<uint2*>(hb);
        *reinterpret_cast<uint32_t*>(X_top4 + static_cast<size_t>(m) * (K >> 1) + (k0 >> 1)) = *reinterpret_cast<uint32_t*>(tb);
        *reinterpret_cast<uint32_t*>(X_lo4 + static_cast<size_t>(m) * (K >> 1) + (k0 >> 1)) = *reinterpret_cast<uint32_t*>(lb);
    }
}

// =========================================================================
// KERNEL 3A: Four-Pipe Zero-Spill 128x128 3-Stage SM89 ZipMP GEMM!
//   Includes: INT8 + (2x SpINT4 or 2x Dense INT4) + Fused In-Register BF16 Outlier Epilogue
//             + Coalesced SMEM Transpose Store!
// =========================================================================
template <int MODE, int GROUP_SIZE>
__global__ void __launch_bounds__(256, 1)
zipmp_128x128_3stage_kernel(
    const int8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const uint8_t* __restrict__ W_top4,
    const uint32_t* __restrict__ W_lo4_meta,
    const uint32_t* __restrict__ W_top4_meta,
    const float* __restrict__ sW,
    const int8_t* __restrict__ X_hi8,
    const uint8_t* __restrict__ X_lo4,
    const uint8_t* __restrict__ X_top4,
    const float* __restrict__ sX,
    const __nv_bfloat16* __restrict__ W_out,
    const __nv_bfloat16* __restrict__ X_out,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, int K_out) {
    constexpr int BM = 128, BN = 128, BK = 64, WM = 64, WN = 32, MT = 4, NT = 4, STAGES = 3;
    constexpr int A8_B = BM * BK, B8_B = BN * BK, A4_B = BM * (BK / 2), B4_B = BN * (BK / 2);
    constexpr int STAGE_BYTES = A8_B + B8_B + 2 * A4_B + 2 * B4_B;  // 32 KB * 3 = 96 KB
    constexpr uint32_t OFF_B8 = A8_B, OFF_A4L = A8_B + B8_B, OFF_A4T = OFF_A4L + A4_B;
    constexpr uint32_t OFF_B4L = OFF_A4T + A4_B, OFF_B4T = OFF_B4L + B4_B;
    extern __shared__ __align__(128) uint8_t smem[];

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t4 = lane & 3;
    int wm = (warp >> 2) * WM, wn = (warp & 3) * WN;
    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    int n0 = bm * BM, m0 = bn * BN;
    int KT = K >> 6, KT128 = K >> 7, KG256 = K >> 8;

    uint32_t sbase = smem_u32(smem), sEnd = sbase + STAGES * STAGE_BYTES;
    int cr8 = tid >> 2, cc8 = tid & 3;
    uint32_t cp8_0 = cr8 * BK + (swz4(cr8, cc8) << 4);
    uint32_t cp8_1 = (cr8 + 64) * BK + (swz4(cr8 + 64, cc8) << 4);
    int cr4 = tid >> 1, cc4 = tid & 1;
    uint32_t cp4 = cr4 * (BK / 2) + (swz2(cr4, cc4) << 4);

    bool ok_a0 = (n0 + cr8) < N, ok_a1 = (n0 + cr8 + 64) < N;
    bool ok_b0 = (m0 + cr8) < M, ok_b1 = (m0 + cr8 + 64) < M;
    bool ok_a4 = (n0 + cr4) < N, ok_b4 = (m0 + cr4) < M;

    size_t a8_r0 = static_cast<size_t>(ok_a0 ? (n0 + cr8) : 0) * K + cc8 * 16;
    size_t a8_r1 = static_cast<size_t>(ok_a1 ? (n0 + cr8 + 64) : 0) * K + cc8 * 16;
    size_t b8_r0 = static_cast<size_t>(ok_b0 ? (m0 + cr8) : 0) * K + cc8 * 16;
    size_t b8_r1 = static_cast<size_t>(ok_b1 ? (m0 + cr8 + 64) : 0) * K + cc8 * 16;
    size_t a4_stride = (MODE == 0) ? (K >> 2) : (K >> 1);
    size_t a4_r  = static_cast<size_t>(ok_a4 ? (n0 + cr4) : 0) * a4_stride + cc4 * 16;
    size_t b4_r  = static_cast<size_t>(ok_b4 ? (m0 + cr4) : 0) * (K >> 1) + cc4 * 16;

    int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;
    uint32_t a8_off[2][MT], b8_off[2][NT / 2], a4_off[MT], b4_off[NT / 2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = wm + mt * 16 + a_rl;
        a8_off[0][mt] = r * BK + (swz4(r, a_cl) << 4);
        a8_off[1][mt] = r * BK + (swz4(r, 2 + a_cl) << 4);
        a4_off[mt]    = r * (BK / 2) + (swz2(r, a_cl) << 4);
    }
    #pragma unroll
    for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
        int r = wn + nt2 * 16 + b_rl;
        b8_off[0][nt2] = r * BK + (swz4(r, b_cl) << 4);
        b8_off[1][nt2] = r * BK + (swz4(r, 2 + b_cl) << 4);
        b4_off[nt2]    = r * (BK / 2) + (swz2(r, b_cl) << 4);
    }

    auto load_stage = [&](uint32_t s, int kt) {
        int k8 = kt * BK, k4 = kt * (BK >> 1);
        cp_async16(s + cp8_0, W_hi8 + a8_r0 + k8, ok_a0);
        cp_async16(s + cp8_1, W_hi8 + a8_r1 + k8, ok_a1);
        cp_async16(s + OFF_B8 + cp8_0, X_hi8 + b8_r0 + k8, ok_b0);
        cp_async16(s + OFF_B8 + cp8_1, X_hi8 + b8_r1 + k8, ok_b1);
        if constexpr (MODE == 0) {
            if (kt & 1) {
                int k2 = (kt >> 1) * 32;
                cp_async16(s + OFF_A4L + cp4, W_lo4  + a4_r + k2, ok_a4);
                cp_async16(s + OFF_A4T + cp4, W_top4 + a4_r + k2, ok_a4);
            }
        } else {
            cp_async16(s + OFF_A4L + cp4, W_lo4  + a4_r + k4, ok_a4);
            cp_async16(s + OFF_A4T + cp4, W_top4 + a4_r + k4, ok_a4);
        }
        cp_async16(s + OFF_B4L + cp4, X_lo4  + b4_r + k4, ok_b4);
        cp_async16(s + OFF_B4T + cp4, X_top4 + b4_r + k4, ok_b4);
        cp_commit();
    };

    int32_t d[MT][NT][4];
    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            d[mt][nt][0] = d[mt][nt][1] = d[mt][nt][2] = d[mt][nt][3] = 0;
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }

    uint32_t af[2][MT][4], bf[2][NT][2];
    uint32_t xtop_save[NT][2], xlo_save[NT][2];

    auto ld_a8 = [&](uint32_t s, int buf, int kk) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[buf][mt][0], af[buf][mt][1], af[buf][mt][2], af[buf][mt][3], s + a8_off[kk][mt]);
    };
    auto ld_b8 = [&](uint32_t s, int buf, int kk) {
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2)
            ldsm_x4(bf[buf][2 * nt2][0], bf[buf][2 * nt2][1], bf[buf][2 * nt2 + 1][0], bf[buf][2 * nt2 + 1][1], s + OFF_B8 + b8_off[kk][nt2]);
    };
    auto ld_a4 = [&](uint32_t s, int buf, uint32_t base) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[buf][mt][0], af[buf][mt][1], af[buf][mt][2], af[buf][mt][3], s + base + a4_off[mt]);
    };
    auto ld_b4 = [&](uint32_t s, int buf, uint32_t base) {
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2)
            ldsm_x4(bf[buf][2 * nt2][0], bf[buf][2 * nt2][1], bf[buf][2 * nt2 + 1][0], bf[buf][2 * nt2 + 1][1], s + base + b4_off[nt2]);
    };

    load_stage(sbase, 0);
    if (KT > 1) { load_stage(sbase + STAGE_BYTES, 1); cp_wait<1>(); } else cp_wait<0>();
    __syncthreads();
    uint32_t sCur = sbase, sWr = sbase + 2 * STAGE_BYTES;
    ld_a8(sCur, 0, 0); ld_b8(sCur, 0, 0);

    for (int kt = 0; kt < KT; ++kt) {
        if (kt + 2 < KT) { load_stage(sWr, kt + 2); sWr += STAGE_BYTES; if (sWr == sEnd) sWr = sbase; }
        ld_a8(sCur, 1, 1); ld_b8(sCur, 1, 1);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s8(d[mt][n], af[0][mt], bf[0][n][0], bf[0][n][1]); }

        if constexpr (MODE == 0) {
            ld_b4(sCur, 0, OFF_B4T);
            if (kt & 1) ld_a4(sCur, 0, OFF_A4L);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s8(d[mt][n], af[1][mt], bf[1][n][0], bf[1][n][1]); }
            ld_b4(sCur, 1, OFF_B4L);
            if ((kt & 1) == 0) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    xtop_save[nt][0] = bf[0][nt][0]; xtop_save[nt][1] = bf[0][nt][1];
                    xlo_save[nt][0]  = bf[1][nt][0]; xlo_save[nt][1]  = bf[1][nt][1];
                }
            } else {
                int kt128 = kt >> 1;
                ld_a4(sCur, 1, OFF_A4T);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int tile_m = (n0 + wm + mt * 16) >> 4;
                    uint32_t e_lo = __ldg(&W_lo4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        int n = (mt & 1) ? (NT - 1 - nt) : nt;
                        mma_sp_s4(d[mt][n], af[0][mt], xtop_save[n][0], xtop_save[n][1], bf[0][n][0], bf[0][n][1], e_lo);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int tile_m = (n0 + wm + mt * 16) >> 4;
                    uint32_t e_top = __ldg(&W_top4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        int n = (mt & 1) ? (NT - 1 - nt) : nt;
                        mma_sp_s4(d[mt][n], af[1][mt], xlo_save[n][0], xlo_save[n][1], bf[1][n][0], bf[1][n][1], e_top);
                    }
                }
            }
        } else {
            ld_a4(sCur, 0, OFF_A4L); ld_b4(sCur, 0, OFF_B4T);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s8(d[mt][n], af[1][mt], bf[1][n][0], bf[1][n][1]); }
            ld_a4(sCur, 1, OFF_A4T); ld_b4(sCur, 1, OFF_B4L);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s4(d[mt][n], af[0][mt], bf[0][n][0], bf[0][n][1]); }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s4(d[mt][n], af[1][mt], bf[1][n][0], bf[1][n][1]); }
        }

        if constexpr (GROUP_SIZE == 256) {
            if ((kt & 3) == 3) {
                int gb = kt >> 2;
                float sx0[NT], sx1[NT];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int m_c0 = m0 + wn + nt * 8 + t4 * 2;
                    sx0[nt] = (m_c0 < M)     ? __ldg(&sX[static_cast<size_t>(m_c0) * KG256 + gb])     : 0.0f;
                    sx1[nt] = (m_c0 + 1 < M) ? __ldg(&sX[static_cast<size_t>(m_c0 + 1) * KG256 + gb]) : 0.0f;
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    int n_r0 = n0 + wm + mt * 16 + g, n_r1 = n_r0 + 8;
                    float sw0 = (n_r0 < N) ? __ldg(&sW[static_cast<size_t>(n_r0) * KG256 + gb]) : 0.0f;
                    float sw1 = (n_r1 < N) ? __ldg(&sW[static_cast<size_t>(n_r1) * KG256 + gb]) : 0.0f;
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        acc[mt][nt][0] = fmaf(sw0 * sx0[nt], static_cast<float>(d[mt][nt][0]), acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(sw0 * sx1[nt], static_cast<float>(d[mt][nt][1]), acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(sw1 * sx0[nt], static_cast<float>(d[mt][nt][2]), acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(sw1 * sx1[nt], static_cast<float>(d[mt][nt][3]), acc[mt][nt][3]);
                        d[mt][nt][0] = d[mt][nt][1] = d[mt][nt][2] = d[mt][nt][3] = 0;
                    }
                }
            }
        }

        if (kt + 1 < KT) {
            if (kt + 2 < KT) cp_wait<1>(); else cp_wait<0>();
            __syncthreads();
            sCur += STAGE_BYTES; if (sCur == sEnd) sCur = sbase;
            ld_a8(sCur, 0, 0); ld_b8(sCur, 0, 0);
        }
    }

    if constexpr (GROUP_SIZE == 0) {
        float sx0_r[NT], sx1_r[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int m_c0 = m0 + wn + nt * 8 + t4 * 2;
            sx0_r[nt] = (m_c0 < M)     ? __ldg(&sX[m_c0])     : 0.0f;
            sx1_r[nt] = (m_c0 + 1 < M) ? __ldg(&sX[m_c0 + 1]) : 0.0f;
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int n_r0 = n0 + wm + mt * 16 + g, n_r1 = n_r0 + 8;
            float sw0 = (n_r0 < N) ? __ldg(&sW[n_r0]) : 0.0f;
            float sw1 = (n_r1 < N) ? __ldg(&sW[n_r1]) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[mt][nt][0] = sw0 * sx0_r[nt] * static_cast<float>(d[mt][nt][0]);
                acc[mt][nt][1] = sw0 * sx1_r[nt] * static_cast<float>(d[mt][nt][1]);
                acc[mt][nt][2] = sw1 * sx0_r[nt] * static_cast<float>(d[mt][nt][2]);
                acc[mt][nt][3] = sw1 * sx1_r[nt] * static_cast<float>(d[mt][nt][3]);
            }
        }
    }

    // Pipe 3: Fused In-Register BF16 Outlier Epilogue (ZERO extra HBM traffic!)
    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc, smem, W_out, X_out, n0, m0, wm, wn, N, M, K_out);
    // Pipe 4: Coalesced SMEM Transpose Store (vectorized uint4 along N!)
    store_coalesced_transpose_epilogue<BM, BN, MT, NT>(acc, smem, bias, Y, n0, m0, wm, wn, g, t4, M, N);
}

// =========================================================================
// KERNEL 3B: ZERO-SPILL (`STACK:0`) 256x128 Asymmetric Sparse-Wide Four-Pipe ZipMP-DualSpW!
//   Key Register Breakthrough:
//     Stage 0 (even kt, 32 KB): W_hi8(16K) + X_hi8(8K) + X_lo4(4K) + X_top4(4K)
//     Stage 1 (odd  kt, 48 KB): W_hi8(16K) + X_hi8(8K) + W_lo4_sp(8K) + W_top4_sp(8K) + X_lo4(4K) + X_top4(4K)
//     Total SMEM = 32 + 48 = ONLY 80 KB!
//     During odd kt (Stage 1), Stage 0 is STILL UNTOUCHED in SMEM -> we read X_top4(even) & X_lo4(even)
//     directly from Stage 0 SMEM via ldmatrix! -> ELIMINATES xtop_save & xlo_save (-32 REGISTERS -> STACK:0!)!
// =========================================================================
__global__ void __launch_bounds__(256, 1)
zipmp_dualspw_256x128_perrow_kernel(
    const int8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4_sp,
    const uint8_t* __restrict__ W_top4_sp,
    const uint32_t* __restrict__ W_lo4_meta,
    const uint32_t* __restrict__ W_top4_meta,
    const float* __restrict__ sW,
    const int8_t* __restrict__ X_hi8,
    const uint8_t* __restrict__ X_lo4,
    const uint8_t* __restrict__ X_top4,
    const float* __restrict__ sX,
    const __nv_bfloat16* __restrict__ W_out,
    const __nv_bfloat16* __restrict__ X_out,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, int K_out) {
    constexpr int BM = 256, BN = 128, BK = 64, WM = 64, WN = 64, MT = 4, NT = 8;
    constexpr int A8_B = BM * BK;         // 16,384
    constexpr int B8_B = BN * BK;         //  8,192
    constexpr int A4_B = BM * (BK / 2);   //  8,192
    constexpr int B4_B = BN * (BK / 2);   //  4,096
    // Asymmetric 2-stage layout: Stage 0 = 32 KB (even kt), Stage 1 = 48 KB (odd kt) -> Total = 80 KB!
    constexpr uint32_t S0_A8  = 0;
    constexpr uint32_t S0_B8  = S0_A8 + A8_B;
    constexpr uint32_t S0_B4L = S0_B8 + B8_B;
    constexpr uint32_t S0_B4T = S0_B4L + B4_B;
    constexpr uint32_t S1_BASE = S0_B4T + B4_B;  // 32,768
    constexpr uint32_t S1_A8  = S1_BASE;
    constexpr uint32_t S1_B8  = S1_A8 + A8_B;
    constexpr uint32_t S1_A4L = S1_B8 + B8_B;
    constexpr uint32_t S1_A4T = S1_A4L + A4_B;
    constexpr uint32_t S1_B4L = S1_A4T + A4_B;
    constexpr uint32_t S1_B4T = S1_B4L + B4_B;   // ends at 81,920 (80 KB!)
    extern __shared__ __align__(128) uint8_t smem[];

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t4 = lane & 3;
    int wm = (warp >> 1) * WM, wn = (warp & 1) * WN;
    int bm = blockIdx.y, bn = blockIdx.x;
    swizzle_cta8(gridDim.y, gridDim.x, bm, bn);
    int n0 = bm * BM, m0 = bn * BN;
    int KT128 = K >> 7;  // Each outer iteration processes ONE full K=128 pair (even kt + odd kt)!

    uint32_t sbase = smem_u32(smem);
    int cr8 = tid >> 2, cc8 = tid & 3;
    int cr4 = tid >> 1, cc4 = tid & 1;
    uint32_t cp8_0 = cr8 * BK + (swz4(cr8, cc8) << 4);
    uint32_t cp8_1 = (cr8 + 64) * BK + (swz4(cr8 + 64, cc8) << 4);
    uint32_t cp8_2 = (cr8 + 128) * BK + (swz4(cr8 + 128, cc8) << 4);
    uint32_t cp8_3 = (cr8 + 192) * BK + (swz4(cr8 + 192, cc8) << 4);
    uint32_t cp4_0 = cr4 * (BK / 2) + (swz2(cr4, cc4) << 4);
    uint32_t cp4_1 = (cr4 + 128) * (BK / 2) + (swz2(cr4 + 128, cc4) << 4);

    bool ok_a0 = (n0 + cr8) < N, ok_a1 = (n0 + cr8 + 64) < N, ok_a2 = (n0 + cr8 + 128) < N, ok_a3 = (n0 + cr8 + 192) < N;
    bool ok_b0 = (m0 + cr8) < M, ok_b1 = (m0 + cr8 + 64) < M;
    bool ok_a40 = (n0 + cr4) < N, ok_a41 = (n0 + cr4 + 128) < N, ok_b4 = (m0 + cr4) < M;

    size_t a8_r0 = static_cast<size_t>(ok_a0 ? (n0 + cr8) : 0) * K + cc8 * 16;
    size_t a8_r1 = static_cast<size_t>(ok_a1 ? (n0 + cr8 + 64) : 0) * K + cc8 * 16;
    size_t a8_r2 = static_cast<size_t>(ok_a2 ? (n0 + cr8 + 128) : 0) * K + cc8 * 16;
    size_t a8_r3 = static_cast<size_t>(ok_a3 ? (n0 + cr8 + 192) : 0) * K + cc8 * 16;
    size_t b8_r0 = static_cast<size_t>(ok_b0 ? (m0 + cr8) : 0) * K + cc8 * 16;
    size_t b8_r1 = static_cast<size_t>(ok_b1 ? (m0 + cr8 + 64) : 0) * K + cc8 * 16;
    size_t a4_r0 = static_cast<size_t>(ok_a40 ? (n0 + cr4) : 0) * (K >> 2) + cc4 * 16;
    size_t a4_r1 = static_cast<size_t>(ok_a41 ? (n0 + cr4 + 128) : 0) * (K >> 2) + cc4 * 16;
    size_t b4_r  = static_cast<size_t>(ok_b4 ? (m0 + cr4) : 0) * (K >> 1) + cc4 * 16;

    int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;
    uint32_t a8_off[2][MT], b8_off[2][NT / 2], a4_off[MT], b4_off[NT / 2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = wm + mt * 16 + a_rl;
        a8_off[0][mt] = r * BK + (swz4(r, a_cl) << 4);
        a8_off[1][mt] = r * BK + (swz4(r, 2 + a_cl) << 4);
        a4_off[mt]    = r * (BK / 2) + (swz2(r, a_cl) << 4);
    }
    #pragma unroll
    for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
        int r = wn + nt2 * 16 + b_rl;
        b8_off[0][nt2] = r * BK + (swz4(r, b_cl) << 4);
        b8_off[1][nt2] = r * BK + (swz4(r, 2 + b_cl) << 4);
        b4_off[nt2]    = r * (BK / 2) + (swz2(r, b_cl) << 4);
    }

    auto load_even_i8 = [&](int kt128) {
        int k8 = (kt128 * 2) * BK;
        cp_async16(sbase + S0_A8 + cp8_0, W_hi8 + a8_r0 + k8, ok_a0);
        cp_async16(sbase + S0_A8 + cp8_1, W_hi8 + a8_r1 + k8, ok_a1);
        cp_async16(sbase + S0_A8 + cp8_2, W_hi8 + a8_r2 + k8, ok_a2);
        cp_async16(sbase + S0_A8 + cp8_3, W_hi8 + a8_r3 + k8, ok_a3);
        cp_async16(sbase + S0_B8 + cp8_0, X_hi8 + b8_r0 + k8, ok_b0);
        cp_async16(sbase + S0_B8 + cp8_1, X_hi8 + b8_r1 + k8, ok_b1);
        cp_commit();
    };
    auto load_even_b4_and_odd = [&](int kt128) {
        int k4e = (kt128 * 2) * (BK >> 1);
        int k8o = (kt128 * 2 + 1) * BK, k4o = (kt128 * 2 + 1) * (BK >> 1), k2 = kt128 * 32;
        cp_async16(sbase + S0_B4L + cp4_0, X_lo4     + b4_r + k4e, ok_b4);
        cp_async16(sbase + S0_B4T + cp4_0, X_top4    + b4_r + k4e, ok_b4);
        cp_async16(sbase + S1_A8  + cp8_0, W_hi8     + a8_r0 + k8o, ok_a0);
        cp_async16(sbase + S1_A8  + cp8_1, W_hi8     + a8_r1 + k8o, ok_a1);
        cp_async16(sbase + S1_A8  + cp8_2, W_hi8     + a8_r2 + k8o, ok_a2);
        cp_async16(sbase + S1_A8  + cp8_3, W_hi8     + a8_r3 + k8o, ok_a3);
        cp_async16(sbase + S1_B8  + cp8_0, X_hi8     + b8_r0 + k8o, ok_b0);
        cp_async16(sbase + S1_B8  + cp8_1, X_hi8     + b8_r1 + k8o, ok_b1);
        cp_async16(sbase + S1_A4L + cp4_0, W_lo4_sp  + a4_r0 + k2, ok_a40);
        cp_async16(sbase + S1_A4L + cp4_1, W_lo4_sp  + a4_r1 + k2, ok_a41);
        cp_async16(sbase + S1_A4T + cp4_0, W_top4_sp + a4_r0 + k2, ok_a40);
        cp_async16(sbase + S1_A4T + cp4_1, W_top4_sp + a4_r1 + k2, ok_a41);
        cp_async16(sbase + S1_B4L + cp4_0, X_lo4     + b4_r + k4o, ok_b4);
        cp_async16(sbase + S1_B4T + cp4_0, X_top4    + b4_r + k4o, ok_b4);
        cp_commit();
    };

    // Union aliases float acc on top of int32 d -> cuts 128 registers -> STACK:0!
    union {
        int32_t i[MT][NT][4];
        float f[MT][NT][4];
    } acc_u;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc_u.i[mt][nt][0] = acc_u.i[mt][nt][1] = acc_u.i[mt][nt][2] = acc_u.i[mt][nt][3] = 0;

    uint32_t af[MT][4], bf0[NT][2], bf1[NT][2];

    // Prologue: load S0_i8(0), wait, then enter 2-barrier overlapped loop!
    load_even_i8(0);
    cp_wait<0>();
    __syncthreads();

    for (int kt128 = 0; kt128 < KT128; ++kt128) {
        // Overlap loading S0_b4(kt128) + S1(kt128) behind EVEN INT8(kt128)!
        load_even_b4_and_odd(kt128);

        // --- 1. EVEN K=64 INT8 MMAs (from S0_A8, S0_B8) ---
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sbase + S0_A8 + a8_off[kk][mt]);
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2)
                ldsm_x4(bf0[2 * nt2][0], bf0[2 * nt2][1], bf0[2 * nt2 + 1][0], bf0[2 * nt2 + 1][1], sbase + S0_B8 + b8_off[kk][nt2]);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s8(acc_u.i[mt][n], af[mt], bf0[n][0], bf0[n][1]); }
        }
        cp_wait<0>();
        __syncthreads();

        // S0_A8/S0_B8 are 100% free -> immediately prefetch S0_i8(kt128+1) behind ODD INT8 + 2x SpINT4!
        if (kt128 + 1 < KT128) {
            load_even_i8(kt128 + 1);
        }

        // --- 2. ODD K=64 INT8 MMAs (from S1_A8, S1_B8) ---
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sbase + S1_A8 + a8_off[kk][mt]);
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2)
                ldsm_x4(bf0[2 * nt2][0], bf0[2 * nt2][1], bf0[2 * nt2 + 1][0], bf0[2 * nt2 + 1][1], sbase + S1_B8 + b8_off[kk][nt2]);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s8(acc_u.i[mt][n], af[mt], bf0[n][0], bf0[n][1]); }
        }

        // --- 3. SpINT4 Term 1: W_lo4_sp (S1) @ X_top4 (S0 + S1) ---
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sbase + S1_A4L + a4_off[mt]);
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            ldsm_x4(bf0[2 * nt2][0], bf0[2 * nt2][1], bf0[2 * nt2 + 1][0], bf0[2 * nt2 + 1][1], sbase + S0_B4T + b4_off[nt2]);
            ldsm_x4(bf1[2 * nt2][0], bf1[2 * nt2][1], bf1[2 * nt2 + 1][0], bf1[2 * nt2 + 1][1], sbase + S1_B4T + b4_off[nt2]);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int tile_m = (n0 + wm + mt * 16) >> 4;
            uint32_t e_lo = __ldg(&W_lo4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                mma_sp_s4(acc_u.i[mt][n], af[mt], bf0[n][0], bf0[n][1], bf1[n][0], bf1[n][1], e_lo);
            }
        }

        // --- 4. SpINT4 Term 2: W_top4_sp (S1) @ X_lo4 (S0 + S1) ---
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], sbase + S1_A4T + a4_off[mt]);
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
            ldsm_x4(bf0[2 * nt2][0], bf0[2 * nt2][1], bf0[2 * nt2 + 1][0], bf0[2 * nt2 + 1][1], sbase + S0_B4L + b4_off[nt2]);
            ldsm_x4(bf1[2 * nt2][0], bf1[2 * nt2][1], bf1[2 * nt2 + 1][0], bf1[2 * nt2 + 1][1], sbase + S1_B4L + b4_off[nt2]);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int tile_m = (n0 + wm + mt * 16) >> 4;
            uint32_t e_top = __ldg(&W_top4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int n = (mt & 1) ? (NT - 1 - nt) : nt;
                mma_sp_s4(acc_u.i[mt][n], af[mt], bf0[n][0], bf0[n][1], bf1[n][0], bf1[n][1], e_top);
            }
        }

        if (kt128 + 1 < KT128) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    // In-place int32 -> float rescale inside acc_u (ZERO extra registers!)
    float sx0_r[NT], sx1_r[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int m_c0 = m0 + wn + nt * 8 + t4 * 2;
        sx0_r[nt] = (m_c0 < M)     ? __ldg(&sX[m_c0])     : 0.0f;
        sx1_r[nt] = (m_c0 + 1 < M) ? __ldg(&sX[m_c0 + 1]) : 0.0f;
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int n_r0 = n0 + wm + mt * 16 + g, n_r1 = n_r0 + 8;
        float sw0 = (n_r0 < N) ? __ldg(&sW[n_r0]) : 0.0f;
        float sw1 = (n_r1 < N) ? __ldg(&sW[n_r1]) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int32_t v0 = acc_u.i[mt][nt][0], v1 = acc_u.i[mt][nt][1], v2 = acc_u.i[mt][nt][2], v3 = acc_u.i[mt][nt][3];
            acc_u.f[mt][nt][0] = sw0 * sx0_r[nt] * static_cast<float>(v0);
            acc_u.f[mt][nt][1] = sw0 * sx1_r[nt] * static_cast<float>(v1);
            acc_u.f[mt][nt][2] = sw1 * sx0_r[nt] * static_cast<float>(v2);
            acc_u.f[mt][nt][3] = sw1 * sx1_r[nt] * static_cast<float>(v3);
        }
    }

    // Pipe 3: Fused In-Register BF16 Outlier Epilogue (ZERO extra HBM traffic!)
    apply_bf16_outlier_epilogue<BM, BN, MT, NT>(acc_u.f, smem, W_out, X_out, n0, m0, wm, wn, N, M, K_out);
    // Pipe 4: Coalesced SMEM Transpose Store (100% coalesced uint4 along N!)
    store_coalesced_transpose_epilogue<BM, BN, MT, NT>(acc_u.f, smem, bias, Y, n0, m0, wm, wn, g, t4, M, N);
}

// =========================================================================
// KERNEL 4: Fused Low-Overhead Outlier Peel Prep + General ZipFloat Decode GEMV!
//   Eliminates PyTorch 32MB abs() allocation & 5 extra kernel launches!
// =========================================================================
__global__ void zipmp_col_amax_kernel(
    const __nv_bfloat16* __restrict__ X, float* __restrict__ col_amax, int M, int K) {
    int col2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (col2 >= K) return;
    float mx0 = 0.0f, mx1 = 0.0f;
    int m_start = blockIdx.y;
    int m_stride = gridDim.y;
    for (int m = m_start; m < M; m += m_stride) {
        __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(X + static_cast<size_t>(m) * K + col2);
        mx0 = fmaxf(mx0, fabsf(__bfloat162float(p.x)));
        mx1 = fmaxf(mx1, fabsf(__bfloat162float(p.y)));
    }
    atomicMax(reinterpret_cast<int*>(&col_amax[col2]),     __float_as_int(mx0));
    atomicMax(reinterpret_cast<int*>(&col_amax[col2 + 1]), __float_as_int(mx1));
}

__global__ void zipmp_scatter_mask_kernel(
    const int64_t* __restrict__ top_idx, uint8_t* __restrict__ mask, int k_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k_out) mask[top_idx[i]] = 1;
}

__global__ void zipmp_gather_x_out_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int64_t* __restrict__ top_idx,
    __nv_bfloat16* __restrict__ X_out,
    int M, int K, int k_out) {
    extern __shared__ int s_idx[];
    for (int i = threadIdx.x; i < k_out; i += blockDim.x) {
        s_idx[i] = static_cast<int>(top_idx[i]);
    }
    __syncthreads();
    int total = M * k_out;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int idx = gtid; idx < total; idx += stride) {
        int m = idx / k_out;
        int j = idx - m * k_out;
        X_out[idx] = __ldg(&X[static_cast<size_t>(m) * K + s_idx[j]]);
    }
}

__global__ void zipmp_gather_w_out_kernel(
    const __nv_bfloat16* __restrict__ W_raw,
    const int8_t* __restrict__ W_hi8,
    const float* __restrict__ sW,
    const int64_t* __restrict__ top_idx,
    __nv_bfloat16* __restrict__ W_out,
    int N, int K, int k_out, int group_size) {
    extern __shared__ int s_idx[];
    for (int i = threadIdx.x; i < k_out; i += blockDim.x) {
        s_idx[i] = static_cast<int>(top_idx[i]);
    }
    __syncthreads();
    int total = N * k_out;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int num_groups = (group_size > 0) ? (K / group_size) : 1;
    for (int idx = gtid; idx < total; idx += stride) {
        int n = idx / k_out;
        int j = idx - n * k_out;
        int c = s_idx[j];
        if (W_raw != nullptr) {
            W_out[idx] = __ldg(&W_raw[static_cast<size_t>(n) * K + c]);
        } else {
            int8_t q = __ldg(&W_hi8[static_cast<size_t>(n) * K + c]);
            float sc = (group_size == 0)
                ? __ldg(&sW[n])
                : __ldg(&sW[static_cast<size_t>(n) * num_groups + (c / group_size)]);
            W_out[idx] = __float2bfloat16(static_cast<float>(q) * sc);
        }
    }
}

// =========================================================================
// KERNEL 5: General Bit-Exact Register-Fused ZipFloat Decode GEMV (ANY K % blk == 0!)
//   Supports Qwen3.5-9B (K=4096,12288), Qwen3.6/4 (K=2048), Qwen3.8-27B (K=5120,17408)!
// =========================================================================
__global__ void zf_gemv_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ p8,
    const uint8_t* __restrict__ ec,
    const uint8_t* __restrict__ lut,
    const int32_t* __restrict__ eo,
    const uint8_t* __restrict__ esc,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int N, int K, int blk) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + wid;
    if (n >= N) return;
    int nb_per_row = K / blk;
    int plane = blk >> 3;
    float acc = 0.0f;
    for (int b = 0; b < nb_per_row; ++b) {
        int bid = n * nb_per_row + b;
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
                uint4 xv  = __ldg(reinterpret_cast<const uint4*>(x + k0));
                __nv_bfloat162 xp0 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                __nv_bfloat162 xp1 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                __nv_bfloat162 xp2 = *reinterpret_cast<const __nv_bfloat162*>(&xv.z);
                __nv_bfloat162 xp3 = *reinterpret_cast<const __nv_bfloat162*>(&xv.w);
                auto dec_f = [&](uint32_t sm, int j) -> float {
                    uint32_t c = ((m0 >> j) & 1u) | (((m1 >> j) & 1u) << 1) | (((m2 >> j) & 1u) << 2);
                    uint32_t ex = __byte_perm(lut0, lut1, c) & 0xFFu;
                    if (esc_mask & (1u << j)) {
                        ex = static_cast<uint32_t>(__ldcs(&esc_b[my_esc_off++]));
                    }
                    uint32_t u16 = ((sm & 0x80u) << 8) | (ex << 7) | (sm & 0x7Fu);
                    return __uint_as_float(u16 << 16);
                };
                acc = fmaf(dec_f((p8v.x >>  0) & 0xFFu, 0), __bfloat162float(xp0.x), acc);
                acc = fmaf(dec_f((p8v.x >>  8) & 0xFFu, 1), __bfloat162float(xp0.y), acc);
                acc = fmaf(dec_f((p8v.x >> 16) & 0xFFu, 2), __bfloat162float(xp1.x), acc);
                acc = fmaf(dec_f((p8v.x >> 24) & 0xFFu, 3), __bfloat162float(xp1.y), acc);
                acc = fmaf(dec_f((p8v.y >>  0) & 0xFFu, 4), __bfloat162float(xp2.x), acc);
                acc = fmaf(dec_f((p8v.y >>  8) & 0xFFu, 5), __bfloat162float(xp2.y), acc);
                acc = fmaf(dec_f((p8v.y >> 16) & 0xFFu, 6), __bfloat162float(xp3.x), acc);
                acc = fmaf(dec_f((p8v.y >> 24) & 0xFFu, 7), __bfloat162float(xp3.y), acc);
            }
        }
    }
    acc = warp_sum_f(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += __bfloat162float(__ldg(&bias[n]));
        y[n] = __float2bfloat16(acc);
    }
}

// =========================================================================
// KERNEL 6: Direct ZipFloat 2-Blob Batch -> ZipMP Transcoder (4 rows/CTA, 1 warp/row, ZERO idle warps!)
//   Reads ZipMega's exact fixed-stride 2-blob compressed experts (`gu_blobs` / `dn_blobs`)
//   for BOTH Qwen3.6/Qwen4 (H=2048,I=512) and Qwen3.8-Flash-Next (H=2560,I=640) in ONE launch!
//   Also extracts 100% BIT-EXACT BF16 outlier columns `W_out[B_e, N, k_out]` directly from SMEM!
// =========================================================================
__global__ void zipmp_zf_blob_batch_transcode_kernel(
    const uint8_t* __restrict__ blobs,
    int64_t blob_stride,
    int64_t off_p8, int64_t off_ec, int64_t off_lut, int64_t off_eo, int64_t off_esc,
    const int64_t* __restrict__ top_idx,
    int8_t* __restrict__ W_hi8,
    uint8_t* __restrict__ W_lo4_sp,
    uint32_t* __restrict__ W_lo4_meta,
    uint8_t* __restrict__ W_top4_sp,
    uint32_t* __restrict__ W_top4_meta,
    float* __restrict__ sW,
    __nv_bfloat16* __restrict__ W_out,
    int B_e, int N, int K, int blk, int k_out) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    size_t row_bytes = (static_cast<size_t>(K) * 2 + 15) & ~15ULL;
    __nv_bfloat16* s_row = reinterpret_cast<__nv_bfloat16*>(smem_raw + wid * row_bytes);
    int* s_idx = reinterpret_cast<int*>(smem_raw + 4 * row_bytes);

    if (top_idx != nullptr && k_out > 0) {
        for (int i = tid; i < k_out; i += blockDim.x) s_idx[i] = static_cast<int>(top_idx[i]);
        __syncthreads();
    }

    int n = blockIdx.x * 4 + wid;
    int e = blockIdx.y;
    if (n >= N || e >= B_e) return;

    const uint8_t* base = blobs + static_cast<int64_t>(e) * blob_stride;
    const uint8_t* p8  = base + off_p8;
    const uint8_t* ec  = base + off_ec;
    const uint8_t* lut = base + off_lut;
    const int32_t* eo  = reinterpret_cast<const int32_t*>(base + off_eo);
    const uint8_t* esc = base + off_esc;

    int nb_per_row = K / blk, plane = blk >> 3;
    float local_amax = 1e-12f;

    for (int b = 0; b < nb_per_row; ++b) {
        int bid = n * nb_per_row + b;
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
                    uint16_t u16 = static_cast<uint16_t>(((sm & 0x80u) << 8) | (ex << 7) | (sm & 0x7Fu));
                    float fv = __uint_as_float(static_cast<uint32_t>(u16) << 16);
                    local_amax = fmaxf(local_amax, fabsf(fv));
                    return u16;
                };
                uint16_t u0 = dec1((p8v.x >>  0) & 0xFFu, 0), u1 = dec1((p8v.x >>  8) & 0xFFu, 1);
                uint16_t u2 = dec1((p8v.x >> 16) & 0xFFu, 2), u3 = dec1((p8v.x >> 24) & 0xFFu, 3);
                uint16_t u4 = dec1((p8v.y >>  0) & 0xFFu, 4), u5 = dec1((p8v.y >>  8) & 0xFFu, 5);
                uint16_t u6 = dec1((p8v.y >> 16) & 0xFFu, 6), u7 = dec1((p8v.y >> 24) & 0xFFu, 7);
                *reinterpret_cast<uint4*>(s_row + k0) = make_uint4(
                    static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
                    static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16),
                    static_cast<uint32_t>(u4) | (static_cast<uint32_t>(u5) << 16),
                    static_cast<uint32_t>(u6) | (static_cast<uint32_t>(u7) << 16));
            }
        }
    }
    local_amax = warp_max_f(local_amax);
    if (lane == 0) sW[static_cast<size_t>(e) * N + n] = local_amax * kInvHiMaxR15;
    float inv_s = kHiMaxR15 / local_amax;
    __syncwarp();

    // Extract 100% bit-exact BF16 outlier columns straight from SMEM (0 extra HBM reads!)
    if (W_out != nullptr && k_out > 0) {
        __nv_bfloat16* wout_row = W_out + (static_cast<size_t>(e) * N + n) * k_out;
        for (int j = lane; j < k_out; j += 32) {
            wout_row[j] = s_row[s_idx[j]];
        }
    }

    // Scalarized pack from SMEM -> ZipMP OneAcc-R15 + Pairwise 2:4 Layout Mode 1 (ZERO syncthreads, STACK:0!)
    int KT128 = K >> 7;
    int N_tiles16 = (N + 15) >> 4;
    int tile_m = n >> 4, r16 = n & 15, g8 = r16 & 7, hi_row = r16 >> 3;
    int8_t* dst_h8 = W_hi8 + (static_cast<size_t>(e) * N + n) * K;
    uint8_t* dst_l_sp = W_lo4_sp + (static_cast<size_t>(e) * N + n) * (K >> 2);
    uint8_t* dst_t_sp = W_top4_sp + (static_cast<size_t>(e) * N + n) * (K >> 2);
    uint32_t* meta_l_e = W_lo4_meta + static_cast<size_t>(e) * N_tiles16 * KT128 * 32;
    uint32_t* meta_t_e = W_top4_meta + static_cast<size_t>(e) * N_tiles16 * KT128 * 32;

    for (int kt_base = 0; kt_base < KT128; kt_base += 2) {
        int sub_kt = kt_base + (lane >> 4), grp = lane & 15;
        uint32_t code_lo = 0, code_top = 0;
        if (sub_kt < KT128) {
            int k_base = sub_kt * 128 + grp * 8;
            uint4 u = *reinterpret_cast<const uint4*>(s_row + k_base);
            __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
            __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
            __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
            __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
            auto q1 = [&](__nv_bfloat16 bv, int& h, int& t, int& l) {
                float vn = __bfloat162float(bv) * inv_s;
                float hf = fminf(fmaxf(rintf(vn), -kHiMaxR15), kHiMaxR15);
                h = static_cast<int>(hf);
                t = max(-7, min(7, __float2int_rn(hf * kInvRadix15)));
                l = max(-7, min(7, __float2int_rn((vn - hf) * kRadix15)));
            };
            int h0,t0,l0, h1,t1,l1, h2,t2,l2, h3,t3,l3, h4,t4v,l4, h5,t5,l5, h6,t6,l6, h7,t7,l7;
            q1(p0.x, h0,t0,l0); q1(p0.y, h1,t1,l1); q1(p1.x, h2,t2,l2); q1(p1.y, h3,t3,l3);
            q1(p2.x, h4,t4v,l4); q1(p2.y, h5,t5,l5); q1(p3.x, h6,t6,l6); q1(p3.y, h7,t7,l7);
            uint32_t w0 = (static_cast<uint8_t>(static_cast<int8_t>(h0))) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h1))) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h2))) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h3))) << 24);
            uint32_t w1 = (static_cast<uint8_t>(static_cast<int8_t>(h4))) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h5))) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h6))) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(h7))) << 24);
            *reinterpret_cast<uint2*>(dst_h8 + k_base) = make_uint2(w0, w1);
            uint8_t lb0, lb1, tb0, tb1;
            code_lo  = pack_pairwise_2_4_s(l0, l1, l2, l3, l4, l5, l6, l7, lb0, lb1);
            code_top = pack_pairwise_2_4_s(t0, t1, t2, t3, t4v, t5, t6, t7, tb0, tb1);
            int sp_off = sub_kt * 32 + grp * 2;
            dst_l_sp[sp_off] = lb0; dst_l_sp[sp_off + 1] = lb1;
            dst_t_sp[sp_off] = tb0; dst_t_sp[sp_off + 1] = tb1;
        }
        int grp8 = grp & 7;
        uint32_t s_lo = code_lo << (grp8 * 4), s_tp = code_top << (grp8 * 4);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            s_lo |= __shfl_xor_sync(0xFFFFFFFFu, s_lo, off);
            s_tp |= __shfl_xor_sync(0xFFFFFFFFu, s_tp, off);
        }
        if (grp8 == 0 && sub_kt < KT128) {
            size_t m_idx = (static_cast<size_t>(tile_m) * KT128 + sub_kt) * 32 + g8 * 4 + ((grp >> 3) * 2 + hi_row);
            meta_l_e[m_idx] = s_lo;
            meta_t_e[m_idx] = s_tp;
        }
    }
}

// =========================================================================
// KERNEL 7: Single-Launch Zero-Spill Grouped Four-Pipe ZipMP MoE GEMM!
//   - BN = 64  (2 stages, 48 KB SMEM, 2 CTAs/SM!) for medium M_e <= 192
//   - BN = 128 (3 stages, 96 KB SMEM, 1 CTA/SM!)  for large  M_e >  192
//   - USE_GATHER_X: reads quantized X[sorted_tok[m]] directly in cp.async (ZERO X_sorted copy!)
//   - WRITE_SCATTER_F32: multiplies router weight sorted_w[m] + coalesced FP32 atomicAdd into out[T, N]!
// =========================================================================
template <int BN, bool USE_GATHER_X, bool WRITE_SCATTER_F32>
__global__ void __launch_bounds__(256, (BN == 64) ? 2 : 1)
zipmp_grouped_moe_kernel(
    const int32_t* __restrict__ tile_desc,  // [num_tiles, 4]: (e, n0, m0, m_end)
    const int32_t* __restrict__ tile_cnt_ptr,
    const int32_t* __restrict__ sorted_tok, // [total_m] token indices into X / Y_f32
    const float* __restrict__ sorted_w,     // [total_m] router weights (used when WRITE_SCATTER_F32)
    const int8_t* __restrict__ W_hi8_all,
    const uint8_t* __restrict__ W_lo4_all,
    const uint8_t* __restrict__ W_top4_all,
    const uint32_t* __restrict__ W_lo4_meta_all,
    const uint32_t* __restrict__ W_top4_meta_all,
    const float* __restrict__ sW_all,
    const __nv_bfloat16* __restrict__ W_out_all,
    const int8_t* __restrict__ X_hi8,
    const uint8_t* __restrict__ X_lo4,
    const uint8_t* __restrict__ X_top4,
    const float* __restrict__ sX,
    const __nv_bfloat16* __restrict__ X_out,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int N, int K, int K_out, int num_tiles) {
    int tile_id = blockIdx.x;
    int real_tiles = (tile_cnt_ptr != nullptr) ? __ldg(tile_cnt_ptr) : num_tiles;
    if (tile_id >= real_tiles) return;
    int e     = __ldg(&tile_desc[tile_id * 4 + 0]);
    int n0    = __ldg(&tile_desc[tile_id * 4 + 1]);
    int m0    = __ldg(&tile_desc[tile_id * 4 + 2]);
    int m_end = __ldg(&tile_desc[tile_id * 4 + 3]);

    constexpr int BM = 128, BK = 64, WM = 64, WN = BN / 4, MT = 4, NT = WN / 8;
    constexpr int STAGES = (BN == 64) ? 2 : 3;
    constexpr int A8_B = BM * BK, B8_B = BN * BK, A4_B = BM * (BK / 2), B4_B = BN * (BK / 2);
    constexpr int STAGE_BYTES = A8_B + B8_B + 2 * A4_B + 2 * B4_B;
    constexpr uint32_t OFF_B8 = A8_B, OFF_A4L = A8_B + B8_B, OFF_A4T = OFF_A4L + A4_B;
    constexpr uint32_t OFF_B4L = OFF_A4T + A4_B, OFF_B4T = OFF_B4L + B4_B;
    extern __shared__ __align__(128) uint8_t smem[];

    int KT = K >> 6, KT128 = K >> 7, N_tiles16 = (N + 15) >> 4;
    const int8_t*   W_hi8      = W_hi8_all      + static_cast<size_t>(e) * N * K;
    const uint8_t*  W_lo4      = W_lo4_all      + static_cast<size_t>(e) * N * (K >> 2);
    const uint8_t*  W_top4     = W_top4_all     + static_cast<size_t>(e) * N * (K >> 2);
    const uint32_t* W_lo4_meta = W_lo4_meta_all + static_cast<size_t>(e) * N_tiles16 * KT128 * 32;
    const uint32_t* W_top4_meta= W_top4_meta_all+ static_cast<size_t>(e) * N_tiles16 * KT128 * 32;
    const float*    sW         = sW_all         + static_cast<size_t>(e) * N;
    const __nv_bfloat16* W_out = (K_out > 0) ? (W_out_all + static_cast<size_t>(e) * N * K_out) : nullptr;

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t4 = lane & 3;
    int wm = (warp >> 2) * WM, wn = (warp & 3) * WN;

    uint32_t sbase = smem_u32(smem), sEnd = sbase + STAGES * STAGE_BYTES;
    int cr8 = tid >> 2, cc8 = tid & 3;
    uint32_t cp8_0 = cr8 * BK + (swz4(cr8, cc8) << 4);
    uint32_t cp8_1 = (cr8 + 64) * BK + (swz4(cr8 + 64, cc8) << 4);
    int cr4 = tid >> 1, cc4 = tid & 1;
    uint32_t cp4 = cr4 * (BK / 2) + (swz2(cr4, cc4) << 4);

    bool ok_a0 = (n0 + cr8) < N, ok_a1 = (n0 + cr8 + 64) < N, ok_a4 = (n0 + cr4) < N;
    bool ok_b0 = (m0 + cr8) < m_end;
    bool ok_b1 = (BN == 128) && ((m0 + cr8 + 64) < m_end);
    bool ok_b4 = (cr4 < BN) && ((m0 + cr4) < m_end);

    int row_b0 = ok_b0 ? (USE_GATHER_X ? __ldg(&sorted_tok[m0 + cr8])      : (m0 + cr8))      : 0;
    int row_b1 = ok_b1 ? (USE_GATHER_X ? __ldg(&sorted_tok[m0 + cr8 + 64]) : (m0 + cr8 + 64)) : 0;
    int row_b4 = ok_b4 ? (USE_GATHER_X ? __ldg(&sorted_tok[m0 + cr4])      : (m0 + cr4))      : 0;

    size_t a8_r0 = static_cast<size_t>(ok_a0 ? (n0 + cr8) : 0) * K + cc8 * 16;
    size_t a8_r1 = static_cast<size_t>(ok_a1 ? (n0 + cr8 + 64) : 0) * K + cc8 * 16;
    size_t b8_r0 = static_cast<size_t>(row_b0) * K + cc8 * 16;
    size_t b8_r1 = static_cast<size_t>(row_b1) * K + cc8 * 16;
    size_t a4_r  = static_cast<size_t>(ok_a4 ? (n0 + cr4) : 0) * (K >> 2) + cc4 * 16;
    size_t b4_r  = static_cast<size_t>(row_b4) * (K >> 1) + cc4 * 16;

    int a_rl = (lane & 7) + ((lane >> 3) & 1) * 8, a_cl = lane >> 4;
    int b_rl = (lane & 7) + (lane >> 4) * 8, b_cl = (lane >> 3) & 1;
    uint32_t a8_off[2][MT], b8_off[2][NT / 2], a4_off[MT], b4_off[NT / 2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = wm + mt * 16 + a_rl;
        a8_off[0][mt] = r * BK + (swz4(r, a_cl) << 4);
        a8_off[1][mt] = r * BK + (swz4(r, 2 + a_cl) << 4);
        a4_off[mt]    = r * (BK / 2) + (swz2(r, a_cl) << 4);
    }
    #pragma unroll
    for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
        int r = wn + nt2 * 16 + b_rl;
        b8_off[0][nt2] = r * BK + (swz4(r, b_cl) << 4);
        b8_off[1][nt2] = r * BK + (swz4(r, 2 + b_cl) << 4);
        b4_off[nt2]    = r * (BK / 2) + (swz2(r, b_cl) << 4);
    }

    auto load_stage = [&](uint32_t s, int kt) {
        int k8 = kt * BK, k4 = kt * (BK >> 1);
        cp_async16(s + cp8_0, W_hi8 + a8_r0 + k8, ok_a0);
        cp_async16(s + cp8_1, W_hi8 + a8_r1 + k8, ok_a1);
        cp_async16(s + OFF_B8 + cp8_0, X_hi8 + b8_r0 + k8, ok_b0);
        if constexpr (BN == 128) {
            cp_async16(s + OFF_B8 + cp8_1, X_hi8 + b8_r1 + k8, ok_b1);
        }
        if (kt & 1) {
            int k2 = (kt >> 1) * 32;
            cp_async16(s + OFF_A4L + cp4, W_lo4  + a4_r + k2, ok_a4);
            cp_async16(s + OFF_A4T + cp4, W_top4 + a4_r + k2, ok_a4);
        }
        if (cr4 < BN) {
            cp_async16(s + OFF_B4L + cp4, X_lo4  + b4_r + k4, ok_b4);
            cp_async16(s + OFF_B4T + cp4, X_top4 + b4_r + k4, ok_b4);
        }
        cp_commit();
    };

    union {
        int32_t i[MT][NT][4];
        float   f[MT][NT][4];
    } acc_u;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc_u.i[mt][nt][0] = acc_u.i[mt][nt][1] = acc_u.i[mt][nt][2] = acc_u.i[mt][nt][3] = 0;

    uint32_t af[2][MT][4], bf[2][NT][2];
    uint32_t xtop_save[NT][2], xlo_save[NT][2];

    auto ld_a8 = [&](uint32_t s, int buf, int kk) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[buf][mt][0], af[buf][mt][1], af[buf][mt][2], af[buf][mt][3], s + a8_off[kk][mt]);
    };
    auto ld_b8 = [&](uint32_t s, int buf, int kk) {
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2)
            ldsm_x4(bf[buf][2 * nt2][0], bf[buf][2 * nt2][1], bf[buf][2 * nt2 + 1][0], bf[buf][2 * nt2 + 1][1], s + OFF_B8 + b8_off[kk][nt2]);
    };
    auto ld_a4 = [&](uint32_t s, int buf, uint32_t base) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm_x4(af[buf][mt][0], af[buf][mt][1], af[buf][mt][2], af[buf][mt][3], s + base + a4_off[mt]);
    };
    auto ld_b4 = [&](uint32_t s, int buf, uint32_t base) {
        #pragma unroll
        for (int nt2 = 0; nt2 < NT / 2; ++nt2)
            ldsm_x4(bf[buf][2 * nt2][0], bf[buf][2 * nt2][1], bf[buf][2 * nt2 + 1][0], bf[buf][2 * nt2 + 1][1], s + base + b4_off[nt2]);
    };

    load_stage(sbase, 0);
    if constexpr (STAGES == 3) {
        if (KT > 1) { load_stage(sbase + STAGE_BYTES, 1); cp_wait<1>(); } else cp_wait<0>();
    } else {
        cp_wait<0>();
    }
    __syncthreads();
    uint32_t sCur = sbase;
    uint32_t sWr  = (STAGES == 3) ? (sbase + 2 * STAGE_BYTES) : (sbase + STAGE_BYTES);
    ld_a8(sCur, 0, 0); ld_b8(sCur, 0, 0);

    for (int kt = 0; kt < KT; ++kt) {
        int prefetch_kt = kt + (STAGES - 1);
        if (prefetch_kt < KT) {
            load_stage(sWr, prefetch_kt);
            sWr += STAGE_BYTES; if (sWr == sEnd) sWr = sbase;
        }
        ld_a8(sCur, 1, 1); ld_b8(sCur, 1, 1);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s8(acc_u.i[mt][n], af[0][mt], bf[0][n][0], bf[0][n][1]); }

        ld_b4(sCur, 0, OFF_B4T);
        if (kt & 1) ld_a4(sCur, 0, OFF_A4L);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) { int n = (mt & 1) ? (NT - 1 - nt) : nt; mma_s8(acc_u.i[mt][n], af[1][mt], bf[1][n][0], bf[1][n][1]); }
        ld_b4(sCur, 1, OFF_B4L);
        if ((kt & 1) == 0) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                xtop_save[nt][0] = bf[0][nt][0]; xtop_save[nt][1] = bf[0][nt][1];
                xlo_save[nt][0]  = bf[1][nt][0]; xlo_save[nt][1]  = bf[1][nt][1];
            }
        } else {
            int kt128 = kt >> 1;
            ld_a4(sCur, 1, OFF_A4T);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int tile_m = (n0 + wm + mt * 16) >> 4;
                uint32_t e_lo = __ldg(&W_lo4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int n = (mt & 1) ? (NT - 1 - nt) : nt;
                    mma_sp_s4(acc_u.i[mt][n], af[0][mt], xtop_save[n][0], xtop_save[n][1], bf[0][n][0], bf[0][n][1], e_lo);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int tile_m = (n0 + wm + mt * 16) >> 4;
                uint32_t e_top = __ldg(&W_top4_meta[(static_cast<size_t>(tile_m) * KT128 + kt128) * 32 + lane]);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int n = (mt & 1) ? (NT - 1 - nt) : nt;
                    mma_sp_s4(acc_u.i[mt][n], af[1][mt], xlo_save[n][0], xlo_save[n][1], bf[1][n][0], bf[1][n][1], e_top);
                }
            }
        }

        if (kt + 1 < KT) {
            if constexpr (STAGES == 3) {
                if (kt + 2 < KT) cp_wait<1>(); else cp_wait<0>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            sCur += STAGE_BYTES; if (sCur == sEnd) sCur = sbase;
            ld_a8(sCur, 0, 0); ld_b8(sCur, 0, 0);
        }
    }

    // In-place int32 -> float Per-Row rescale inside acc_u
    float sx0_r[NT], sx1_r[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int m_c0 = m0 + wn + nt * 8 + t4 * 2;
        int r0 = (m_c0 < m_end)     ? (USE_GATHER_X ? __ldg(&sorted_tok[m_c0])     : m_c0)     : -1;
        int r1 = (m_c0 + 1 < m_end) ? (USE_GATHER_X ? __ldg(&sorted_tok[m_c0 + 1]) : m_c0 + 1) : -1;
        sx0_r[nt] = (r0 >= 0) ? __ldg(&sX[r0]) : 0.0f;
        sx1_r[nt] = (r1 >= 0) ? __ldg(&sX[r1]) : 0.0f;
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int n_r0 = n0 + wm + mt * 16 + g, n_r1 = n_r0 + 8;
        float sw0 = (n_r0 < N) ? __ldg(&sW[n_r0]) : 0.0f;
        float sw1 = (n_r1 < N) ? __ldg(&sW[n_r1]) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int32_t v0 = acc_u.i[mt][nt][0], v1 = acc_u.i[mt][nt][1], v2 = acc_u.i[mt][nt][2], v3 = acc_u.i[mt][nt][3];
            acc_u.f[mt][nt][0] = sw0 * sx0_r[nt] * static_cast<float>(v0);
            acc_u.f[mt][nt][1] = sw0 * sx1_r[nt] * static_cast<float>(v1);
            acc_u.f[mt][nt][2] = sw1 * sx0_r[nt] * static_cast<float>(v2);
            acc_u.f[mt][nt][3] = sw1 * sx1_r[nt] * static_cast<float>(v3);
        }
    }

    // Pipe 3: Fused In-Register BF16 Outlier Epilogue (with direct sorted_tok gather!)
    if (K_out > 0 && W_out != nullptr && X_out != nullptr) {
        constexpr uint32_t A_BF_B = BM * 32;
        for (int k = 0; k < K_out; k += 16) {
            __syncthreads();
            cp_async16(sbase + cr4 * 32 + (swz2(cr4, cc4) << 4),
                       W_out + static_cast<size_t>(ok_a4 ? (n0 + cr4) : 0) * K_out + k + cc4 * 8, ok_a4);
            if (cr4 < BN) {
                cp_async16(sbase + A_BF_B + cr4 * 32 + (swz2(cr4, cc4) << 4),
                           X_out + static_cast<size_t>(row_b4) * K_out + k + cc4 * 8, ok_b4);
            }
            cp_commit(); cp_wait<0>(); __syncthreads();

            uint32_t af_o[MT][4], bf_o[NT][2];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r = wm + mt * 16 + a_rl;
                ldsm_x4(af_o[mt][0], af_o[mt][1], af_o[mt][2], af_o[mt][3], sbase + r * 32 + (swz2(r, a_cl) << 4));
            }
            #pragma unroll
            for (int nt2 = 0; nt2 < NT / 2; ++nt2) {
                int r = wn + nt2 * 16 + b_rl;
                ldsm_x4(bf_o[2 * nt2][0], bf_o[2 * nt2][1], bf_o[2 * nt2 + 1][0], bf_o[2 * nt2 + 1][1],
                        sbase + A_BF_B + r * 32 + (swz2(r, b_cl) << 4));
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int n = (mt & 1) ? (NT - 1 - nt) : nt;
                    mma_bf16(acc_u.f[mt][n], af_o[mt], bf_o[n][0], bf_o[n][1]);
                }
        }
    }

    // Pipe 4: Coalesced SMEM Transpose Store (contiguous BF16 for GateUp, fused router-weighted FP32 atomicAdd for Down!)
    __syncthreads();
    if constexpr (!WRITE_SCATTER_F32) {
        constexpr int LD = BM + 8;
        __nv_bfloat16* sY = reinterpret_cast<__nv_bfloat16*>(smem);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int nl0 = wm + mt * 16 + g, nl1 = nl0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int ml0 = wn + nt * 8 + t4 * 2;
                sY[ml0 * LD + nl0]       = __float2bfloat16_rn(acc_u.f[mt][nt][0]);
                sY[(ml0 + 1) * LD + nl0] = __float2bfloat16_rn(acc_u.f[mt][nt][1]);
                sY[ml0 * LD + nl1]       = __float2bfloat16_rn(acc_u.f[mt][nt][2]);
                sY[(ml0 + 1) * LD + nl1] = __float2bfloat16_rn(acc_u.f[mt][nt][3]);
            }
        }
        __syncthreads();
        int r_in = tid >> 4, c_in = tid & 15;
        bool full_n = (n0 + BM <= N);
        #pragma unroll
        for (int r = r_in; r < BN; r += 16) {
            int gm = m0 + r;
            if (gm < m_end) {
                int gn = n0 + c_in * 8;
                if (full_n || (gn + 8 <= N)) {
                    *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(gm) * N + gn) =
                        *reinterpret_cast<const uint4*>(sY + r * LD + c_in * 8);
                } else {
                    for (int j = 0; j < 8 && gn + j < N; ++j)
                        Y_bf16[static_cast<size_t>(gm) * N + gn + j] = sY[r * LD + c_in * 8 + j];
                }
            }
        }
    } else {
        constexpr int LD = BM + 4;
        float* sYf = reinterpret_cast<float*>(smem);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int nl0 = wm + mt * 16 + g, nl1 = nl0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int ml0 = wn + nt * 8 + t4 * 2;
                float rw0 = (m0 + ml0 < m_end)     ? __ldg(&sorted_w[m0 + ml0])     : 0.0f;
                float rw1 = (m0 + ml0 + 1 < m_end) ? __ldg(&sorted_w[m0 + ml0 + 1]) : 0.0f;
                sYf[ml0 * LD + nl0]       = acc_u.f[mt][nt][0] * rw0;
                sYf[(ml0 + 1) * LD + nl0] = acc_u.f[mt][nt][1] * rw1;
                sYf[ml0 * LD + nl1]       = acc_u.f[mt][nt][2] * rw0;
                sYf[(ml0 + 1) * LD + nl1] = acc_u.f[mt][nt][3] * rw1;
            }
        }
        __syncthreads();
        int r_in = tid >> 5, c_in = tid & 31;
        #pragma unroll
        for (int r = r_in; r < BN; r += 8) {
            int gm = m0 + r;
            if (gm < m_end) {
                int tok = __ldg(&sorted_tok[gm]);
                int gn = n0 + c_in * 4;
                if (gn + 4 <= N) {
                    float4 fv = *reinterpret_cast<const float4*>(sYf + r * LD + c_in * 4);
                    float* dst = Y_f32 + static_cast<size_t>(tok) * N + gn;
                    atomicAdd(dst + 0, fv.x);
                    atomicAdd(dst + 1, fv.y);
                    atomicAdd(dst + 2, fv.z);
                    atomicAdd(dst + 3, fv.w);
                } else {
                    for (int j = 0; j < 4 && gn + j < N; ++j)
                        atomicAdd(Y_f32 + static_cast<size_t>(tok) * N + gn + j, sYf[r * LD + c_in * 4 + j]);
                }
            }
        }
    }
}

__global__ void zipmp_gather_w_out_batched_kernel(
    const int8_t* __restrict__ W_hi8,
    const float* __restrict__ sW,
    const int64_t* __restrict__ top_idx,
    __nv_bfloat16* __restrict__ W_out,
    int B_e, int N, int K, int k_out) {
    extern __shared__ int s_idx[];
    for (int i = threadIdx.x; i < k_out; i += blockDim.x) s_idx[i] = static_cast<int>(top_idx[i]);
    __syncthreads();
    int e = blockIdx.y;
    if (e >= B_e) return;
    int total = N * k_out;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    const int8_t* w8_e = W_hi8 + static_cast<size_t>(e) * N * K;
    const float* sw_e  = sW + static_cast<size_t>(e) * N;
    __nv_bfloat16* wo_e = W_out + static_cast<size_t>(e) * N * k_out;
    for (int idx = gtid; idx < total; idx += stride) {
        int n = idx / k_out;
        int j = idx - n * k_out;
        int c = s_idx[j];
        wo_e[idx] = __float2bfloat16(static_cast<float>(__ldg(&w8_e[static_cast<size_t>(n) * K + c])) * __ldg(&sw_e[n]));
    }
}

__global__ void zipmp_build_moe_tiles_kernel(
    const int32_t* __restrict__ e_offs,  // [num_experts + 1]
    int32_t* __restrict__ tile_desc,     // [max_tiles, 4]
    int32_t* __restrict__ tile_cnt,      // [1] atomic counter
    int e0, int e1, int b0, int n_tiles, int bn) {
    int loc_e = blockIdx.x * blockDim.x + threadIdx.x;
    int e_global = e0 + loc_e;
    if (e_global >= e1) return;
    int s0 = e_offs[e_global] - b0;
    int s1 = e_offs[e_global + 1] - b0;
    int cnt_m = (s1 > s0) ? ((s1 - s0 + bn - 1) / bn) : 0;
    if (cnt_m == 0) return;
    int my_tiles = cnt_m * n_tiles;
    int base = atomicAdd(tile_cnt, my_tiles);
    int idx = base;
    for (int nt = 0; nt < n_tiles; ++nt) {
        int n0 = nt * 128;
        for (int m0 = s0; m0 < s1; m0 += bn) {
            tile_desc[idx * 4 + 0] = loc_e;
            tile_desc[idx * 4 + 1] = n0;
            tile_desc[idx * 4 + 2] = m0;
            tile_desc[idx * 4 + 3] = s1;
            ++idx;
        }
    }
}

__global__ void zipmp_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ mid,
    int M, int I) {
    int total = M * I;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < total; i += stride) {
        int m = i / I;
        int col = i - m * I;
        float g = __bfloat162float(gu[static_cast<size_t>(m) * (2 * I) + col]);
        float u = __bfloat162float(gu[static_cast<size_t>(m) * (2 * I) + I + col]);
        float s = g / (1.0f + __expf(-g));
        mid[i] = __float2bfloat16_rn(s * u);
    }
}

// =========================================================================
// CUDA 13.2 Green Context Single-GPU PD Manager
// =========================================================================
struct GreenPDHandle {
    CUgreenCtx gctx_prefill = nullptr;
    CUgreenCtx gctx_decode = nullptr;
    CUstream stream_prefill = nullptr;
    CUstream stream_decode = nullptr;
    int prefill_sms = 0;
    int decode_sms = 0;
};

std::mutex g_green_mu;
std::unordered_map<int, GreenPDHandle> g_green_map;
int g_next_green_id = 1;

}  // namespace

// =========================================================================
// PyTorch C++ Bindings
// =========================================================================
std::vector<torch::Tensor> pack_weight_bf16(torch::Tensor W, int group_size, bool include_dense) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.dim() == 2 && W.is_contiguous(),
                "W must be contiguous CUDA BF16 [N, K]");
    int N = static_cast<int>(W.size(0)), K = static_cast<int>(W.size(1));
    TORCH_CHECK(K % 128 == 0 && (group_size == 0 || (group_size == 256 && K % 256 == 0)), "Invalid K or group_size");
    const c10::cuda::CUDAGuard guard(W.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int N_tiles16 = (N + 15) / 16, KT128 = K / 128, num_groups = (group_size == 0) ? 1 : (K / 256);
    auto W_hi8       = torch::empty({N, K}, W.options().dtype(torch::kInt8));
    auto W_lo4_sp    = torch::empty({N, K / 4}, W.options().dtype(torch::kUInt8));
    auto W_lo4_meta  = torch::zeros({N_tiles16, KT128, 32}, W.options().dtype(torch::kInt32));
    auto W_top4_sp   = torch::empty({N, K / 4}, W.options().dtype(torch::kUInt8));
    auto W_top4_meta = torch::zeros({N_tiles16, KT128, 32}, W.options().dtype(torch::kInt32));
    auto sW          = torch::empty({N, num_groups}, W.options().dtype(torch::kFloat32));
    torch::Tensor W_lo4_dn, W_top4_dn;
    if (include_dense) {
        W_lo4_dn  = torch::empty({N, K / 2}, W.options().dtype(torch::kUInt8));
        W_top4_dn = torch::empty({N, K / 2}, W.options().dtype(torch::kUInt8));
    }

    dim3 blk(32, 8);
    if (group_size == 0) {
        zipmp_pack_weight_bf16_kernel<0><<<(N + 7) / 8, blk, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W.data_ptr<at::BFloat16>()),
            W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(),
            reinterpret_cast<uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            W_top4_sp.data_ptr<uint8_t>(),
            reinterpret_cast<uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
            include_dense ? W_lo4_dn.data_ptr<uint8_t>() : nullptr,
            include_dense ? W_top4_dn.data_ptr<uint8_t>() : nullptr,
            sW.data_ptr<float>(), N, K);
    } else {
        zipmp_pack_weight_bf16_kernel<256><<<(N * num_groups + 7) / 8, blk, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(W.data_ptr<at::BFloat16>()),
            W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(),
            reinterpret_cast<uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            W_top4_sp.data_ptr<uint8_t>(),
            reinterpret_cast<uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
            include_dense ? W_lo4_dn.data_ptr<uint8_t>() : nullptr,
            include_dense ? W_top4_dn.data_ptr<uint8_t>() : nullptr,
            sW.data_ptr<float>(), N, K);
    }
    if (include_dense) return {W_hi8, W_lo4_sp, W_lo4_meta, W_top4_sp, W_top4_meta, sW, W_lo4_dn, W_top4_dn};
    return {W_hi8, W_lo4_sp, W_lo4_meta, W_top4_sp, W_top4_meta, sW};
}

std::vector<torch::Tensor> zf_to_zipmp_perrow(std::vector<torch::Tensor> zf, int N, int K, int blk) {
    TORCH_CHECK(zf.size() == 5 && K % 128 == 0 && K % blk == 0, "Invalid ZipFloat inputs");
    auto p8 = zf[0], ec = zf[1], lut = zf[2], eo = zf[3], esc = zf[4];
    const c10::cuda::CUDAGuard guard(p8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int N_tiles16 = (N + 15) / 16, KT128 = K / 128;
    auto W_hi8       = torch::empty({N, K}, p8.options().dtype(torch::kInt8));
    auto W_lo4_sp    = torch::empty({N, K / 4}, p8.options().dtype(torch::kUInt8));
    auto W_lo4_meta  = torch::zeros({N_tiles16, KT128, 32}, p8.options().dtype(torch::kInt32));
    auto W_top4_sp   = torch::empty({N, K / 4}, p8.options().dtype(torch::kUInt8));
    auto W_top4_meta = torch::zeros({N_tiles16, KT128, 32}, p8.options().dtype(torch::kInt32));
    auto sW          = torch::empty({N, 1}, p8.options().dtype(torch::kFloat32));

    size_t smem_bytes = static_cast<size_t>(K) * 2;
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(zipmp_zf_to_zipmp_perrow_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
    zipmp_zf_to_zipmp_perrow_kernel<<<N, 128, smem_bytes, stream>>>(
        p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), lut.data_ptr<uint8_t>(),
        eo.data_ptr<int32_t>(), esc.data_ptr<uint8_t>(),
        W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
        W_top4_sp.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
        sW.data_ptr<float>(), N, K, blk);
    return {W_hi8, W_lo4_sp, W_lo4_meta, W_top4_sp, W_top4_meta, sW};
}

std::vector<torch::Tensor> quantize_x_bf16(
    torch::Tensor X, c10::optional<torch::Tensor> outlier_mask, int group_size) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2 && X.is_contiguous(), "Invalid X");
    int M = static_cast<int>(X.size(0)), K = static_cast<int>(X.size(1));
    const c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int num_groups = (group_size == 0) ? 1 : (K / 256);
    auto X_hi8  = torch::empty({M, K}, X.options().dtype(torch::kInt8));
    auto X_top4 = torch::empty({M, K / 2}, X.options().dtype(torch::kUInt8));
    auto X_lo4  = torch::empty({M, K / 2}, X.options().dtype(torch::kUInt8));
    auto sX     = torch::empty({M, num_groups}, X.options().dtype(torch::kFloat32));
    const uint8_t* mask_ptr = outlier_mask.has_value() ? outlier_mask->data_ptr<uint8_t>() : nullptr;

    dim3 blk(32, 8);
    if (group_size == 0) {
        zipmp_quantize_x_bf16_kernel<0><<<(M + 7) / 8, blk, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            mask_ptr, X_hi8.data_ptr<int8_t>(), X_top4.data_ptr<uint8_t>(),
            X_lo4.data_ptr<uint8_t>(), sX.data_ptr<float>(), M, K);
    } else {
        zipmp_quantize_x_bf16_kernel<256><<<(M * num_groups + 7) / 8, blk, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            mask_ptr, X_hi8.data_ptr<int8_t>(), X_top4.data_ptr<uint8_t>(),
            X_lo4.data_ptr<uint8_t>(), sX.data_ptr<float>(), M, K);
    }
    return {X_hi8, X_top4, X_lo4, sX};
}

std::vector<torch::Tensor> peel_and_quantize_x(
    torch::Tensor X,
    c10::optional<torch::Tensor> W_raw,
    torch::Tensor W_hi8,
    torch::Tensor sW,
    int group_size,
    int k_out) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2 && X.is_contiguous(), "Invalid X");
    int M = static_cast<int>(X.size(0)), K = static_cast<int>(X.size(1)), N = static_cast<int>(W_hi8.size(0));
    const c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int num_groups = (group_size == 0) ? 1 : (K / 256);
    auto X_hi8  = torch::empty({M, K}, X.options().dtype(torch::kInt8));
    auto X_top4 = torch::empty({M, K / 2}, X.options().dtype(torch::kUInt8));
    auto X_lo4  = torch::empty({M, K / 2}, X.options().dtype(torch::kUInt8));
    auto sX     = torch::empty({M, num_groups}, X.options().dtype(torch::kFloat32));

    torch::Tensor W_out, X_out;
    const uint8_t* mask_ptr = nullptr;
    torch::Tensor mask;
    if (k_out > 0 && k_out < K) {
        auto col_amax = torch::zeros({K}, X.options().dtype(torch::kFloat32));
        int gy = std::min(64, std::max(1, (M + 31) / 32));
        dim3 g_amax((K + 255) / 256, gy);
        zipmp_col_amax_kernel<<<g_amax, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            col_amax.data_ptr<float>(), M, K);
        auto top_res = torch::topk(col_amax, k_out, 0, true, false);
        auto top_idx = std::get<1>(top_res);

        mask = torch::zeros({K}, X.options().dtype(torch::kUInt8));
        zipmp_scatter_mask_kernel<<<(k_out + 127) / 128, 128, 0, stream>>>(
            top_idx.data_ptr<int64_t>(), mask.data_ptr<uint8_t>(), k_out);
        mask_ptr = mask.data_ptr<uint8_t>();

        X_out = torch::empty({M, k_out}, X.options().dtype(torch::kBFloat16));
        W_out = torch::empty({N, k_out}, X.options().dtype(torch::kBFloat16));
        size_t sm_idx = static_cast<size_t>(k_out) * sizeof(int);
        int bx = std::min(512, std::max(1, (M * k_out + 255) / 256));
        int bw = std::min(512, std::max(1, (N * k_out + 255) / 256));
        zipmp_gather_x_out_kernel<<<bx, 256, sm_idx, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            top_idx.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(X_out.data_ptr<at::BFloat16>()),
            M, K, k_out);
        const __nv_bfloat16* wraw_ptr = W_raw.has_value()
            ? reinterpret_cast<const __nv_bfloat16*>(W_raw->data_ptr<at::BFloat16>())
            : nullptr;
        zipmp_gather_w_out_kernel<<<bw, 256, sm_idx, stream>>>(
            wraw_ptr, W_hi8.data_ptr<int8_t>(), sW.data_ptr<float>(),
            top_idx.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(W_out.data_ptr<at::BFloat16>()),
            N, K, k_out, group_size);
    } else {
        W_out = torch::empty({0, 0}, X.options().dtype(torch::kBFloat16));
        X_out = torch::empty({0, 0}, X.options().dtype(torch::kBFloat16));
    }

    dim3 blk(32, 8);
    if (group_size == 0) {
        zipmp_quantize_x_bf16_kernel<0><<<(M + 7) / 8, blk, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            mask_ptr, X_hi8.data_ptr<int8_t>(), X_top4.data_ptr<uint8_t>(),
            X_lo4.data_ptr<uint8_t>(), sX.data_ptr<float>(), M, K);
    } else {
        zipmp_quantize_x_bf16_kernel<256><<<(M * num_groups + 7) / 8, blk, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            mask_ptr, X_hi8.data_ptr<int8_t>(), X_top4.data_ptr<uint8_t>(),
            X_lo4.data_ptr<uint8_t>(), sX.data_ptr<float>(), M, K);
    }
    return {X_hi8, X_top4, X_lo4, sX, W_out, X_out};
}

torch::Tensor zf_gemv_general(
    torch::Tensor x, std::vector<torch::Tensor> zf, int N, int K, int blk,
    c10::optional<torch::Tensor> bias) {
    TORCH_CHECK(zf.size() == 5 && K % blk == 0 && blk % 256 == 0, "Invalid ZipFloat GEMV args");
    auto p8 = zf[0], ec = zf[1], lut = zf[2], eo = zf[3], esc = zf[4];
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto y = torch::empty({1, N}, x.options().dtype(torch::kBFloat16));
    const __nv_bfloat16* b_ptr = bias.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>())
        : nullptr;
    zf_gemv_general_kernel<<<(N + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        p8.data_ptr<uint8_t>(), ec.data_ptr<uint8_t>(), lut.data_ptr<uint8_t>(),
        eo.data_ptr<int32_t>(), esc.data_ptr<uint8_t>(), b_ptr,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()), N, K, blk);
    return y;
}

std::vector<torch::Tensor> peel_quantize_x_only(torch::Tensor X, int k_out) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.dim() == 2 && X.is_contiguous(), "Invalid X");
    int M = static_cast<int>(X.size(0)), K = static_cast<int>(X.size(1));
    const c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto X_hi8  = torch::empty({M, K}, X.options().dtype(torch::kInt8));
    auto X_top4 = torch::empty({M, K / 2}, X.options().dtype(torch::kUInt8));
    auto X_lo4  = torch::empty({M, K / 2}, X.options().dtype(torch::kUInt8));
    auto sX     = torch::empty({M, 1}, X.options().dtype(torch::kFloat32));

    torch::Tensor X_out, top_idx, mask;
    const uint8_t* mask_ptr = nullptr;
    if (k_out > 0 && k_out < K) {
        auto col_amax = torch::zeros({K}, X.options().dtype(torch::kFloat32));
        int gy = std::min(64, std::max(1, (M + 31) / 32));
        dim3 g_amax((K + 255) / 256, gy);
        zipmp_col_amax_kernel<<<g_amax, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            col_amax.data_ptr<float>(), M, K);
        auto top_res = torch::topk(col_amax, k_out, 0, true, false);
        top_idx = std::get<1>(top_res).contiguous();

        mask = torch::zeros({K}, X.options().dtype(torch::kUInt8));
        zipmp_scatter_mask_kernel<<<(k_out + 127) / 128, 128, 0, stream>>>(
            top_idx.data_ptr<int64_t>(), mask.data_ptr<uint8_t>(), k_out);
        mask_ptr = mask.data_ptr<uint8_t>();

        X_out = torch::empty({M, k_out}, X.options().dtype(torch::kBFloat16));
        size_t sm_idx = static_cast<size_t>(k_out) * sizeof(int);
        int bx = std::min(512, std::max(1, (M * k_out + 255) / 256));
        zipmp_gather_x_out_kernel<<<bx, 256, sm_idx, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
            top_idx.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(X_out.data_ptr<at::BFloat16>()),
            M, K, k_out);
    } else {
        X_out   = torch::empty({0, 0}, X.options().dtype(torch::kBFloat16));
        top_idx = torch::empty({0}, X.options().dtype(torch::kInt64));
    }

    dim3 blk(32, 8);
    zipmp_quantize_x_bf16_kernel<0><<<(M + 7) / 8, blk, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
        mask_ptr, X_hi8.data_ptr<int8_t>(), X_top4.data_ptr<uint8_t>(),
        X_lo4.data_ptr<uint8_t>(), sX.data_ptr<float>(), M, K);
    return {X_hi8, X_top4, X_lo4, sX, X_out, top_idx};
}

void zf_blob_batch_to_zipmp_into(
    torch::Tensor blobs,
    c10::optional<torch::Tensor> top_idx,
    torch::Tensor W_hi8,
    torch::Tensor W_lo4_sp,
    torch::Tensor W_lo4_meta,
    torch::Tensor W_top4_sp,
    torch::Tensor W_top4_meta,
    torch::Tensor sW,
    c10::optional<torch::Tensor> W_out,
    int N, int K, int blk, bool is_q36, bool is_gu) {
    TORCH_CHECK(blobs.is_cuda() && blobs.dim() == 2 && blobs.is_contiguous(), "Invalid blobs");
    int B_e = static_cast<int>(blobs.size(0));
    int64_t stride = blobs.size(1);
    int k_out = (top_idx.has_value() && top_idx->numel() > 0 && W_out.has_value()) ? static_cast<int>(top_idx->numel()) : 0;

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

    const c10::cuda::CUDAGuard guard(blobs.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    size_t row_bytes = (static_cast<size_t>(K) * 2 + 15) & ~15ULL;
    size_t smem = 4 * row_bytes + static_cast<size_t>(k_out) * sizeof(int);
    const int64_t* idx_ptr = (k_out > 0) ? top_idx->data_ptr<int64_t>() : nullptr;
    __nv_bfloat16* wo_ptr  = (k_out > 0) ? reinterpret_cast<__nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;

    dim3 grid((N + 3) / 4, B_e);
    zipmp_zf_blob_batch_transcode_kernel<<<grid, 128, smem, stream>>>(
        blobs.data_ptr<uint8_t>(), stride, off_p8, off_ec, off_lut, off_eo, off_esc,
        idx_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
        W_top4_sp.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
        sW.data_ptr<float>(), wo_ptr, B_e, N, K, blk, k_out);
}

void grouped_moe_gemm(
    torch::Tensor tile_desc,
    torch::Tensor sorted_tok,
    c10::optional<torch::Tensor> sorted_w,
    torch::Tensor W_hi8, torch::Tensor W_lo4_sp, torch::Tensor W_top4_sp,
    torch::Tensor W_lo4_meta, torch::Tensor W_top4_meta, torch::Tensor sW,
    c10::optional<torch::Tensor> W_out,
    torch::Tensor X_hi8, torch::Tensor X_lo4, torch::Tensor X_top4, torch::Tensor sX,
    c10::optional<torch::Tensor> X_out,
    c10::optional<torch::Tensor> Y_bf16,
    c10::optional<torch::Tensor> Y_f32,
    int N, int K, int bn, bool use_gather_x, bool write_scatter_f32) {
    int num_tiles = static_cast<int>(tile_desc.size(0));
    if (num_tiles <= 0) return;
    int K_out = (W_out.has_value() && X_out.has_value() && X_out->numel() > 0) ? static_cast<int>(X_out->size(1)) : 0;
    const c10::cuda::CUDAGuard guard(X_hi8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    static bool moe_attr_init = false;
    constexpr size_t sm48 = 49152;
    constexpr size_t sm96 = 98304;
    if (!moe_attr_init) {
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<128, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<128, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<64,  true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm48);
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<64,  false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm48);
        moe_attr_init = true;
    }

    const int32_t* td_ptr = tile_desc.data_ptr<int32_t>();
    const int32_t* st_ptr = sorted_tok.data_ptr<int32_t>();
    const float*   sw_ptr = sorted_w.has_value() ? sorted_w->data_ptr<float>() : nullptr;
    const __nv_bfloat16* wo_ptr = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* xo_ptr = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    __nv_bfloat16* yb_ptr = Y_bf16.has_value() ? reinterpret_cast<__nv_bfloat16*>(Y_bf16->data_ptr<at::BFloat16>()) : nullptr;
    float* yf_ptr = Y_f32.has_value() ? Y_f32->data_ptr<float>() : nullptr;

    if (bn == 64) {
        if (use_gather_x && !write_scatter_f32) {
            zipmp_grouped_moe_kernel<64, true, false><<<num_tiles, 256, sm48, stream>>>(
                td_ptr, nullptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, num_tiles);
        } else {
            zipmp_grouped_moe_kernel<64, false, true><<<num_tiles, 256, sm48, stream>>>(
                td_ptr, nullptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, num_tiles);
        }
    } else {
        if (use_gather_x && !write_scatter_f32) {
            zipmp_grouped_moe_kernel<128, true, false><<<num_tiles, 256, sm96, stream>>>(
                td_ptr, nullptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, num_tiles);
        } else {
            zipmp_grouped_moe_kernel<128, false, true><<<num_tiles, 256, sm96, stream>>>(
                td_ptr, nullptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, num_tiles);
        }
    }
}

void grouped_moe_gemm_auto_tiles(
    torch::Tensor e_offs, int e0, int e1, int b0,
    torch::Tensor tile_desc_buf, torch::Tensor tile_cnt_buf,
    torch::Tensor sorted_tok,
    c10::optional<torch::Tensor> sorted_w,
    torch::Tensor W_hi8, torch::Tensor W_lo4_sp, torch::Tensor W_top4_sp,
    torch::Tensor W_lo4_meta, torch::Tensor W_top4_meta, torch::Tensor sW,
    c10::optional<torch::Tensor> W_out,
    torch::Tensor X_hi8, torch::Tensor X_lo4, torch::Tensor X_top4, torch::Tensor sX,
    c10::optional<torch::Tensor> X_out,
    c10::optional<torch::Tensor> Y_bf16,
    c10::optional<torch::Tensor> Y_f32,
    int N, int K, int m_grp, int bn, bool use_gather_x, bool write_scatter_f32) {
    int n_e = e1 - e0;
    if (n_e <= 0 || m_grp <= 0) return;
    const c10::cuda::CUDAGuard guard(X_hi8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int n_tiles = (N + 127) / 128;
    // Upper bound on tiles for this group = (m_grp / bn + n_e) * n_tiles (exact launch with early-exit on tile_id >= *tile_cnt!)
    int max_tiles = ((m_grp + bn - 1) / bn + n_e) * n_tiles;
    TORCH_CHECK(max_tiles <= static_cast<int>(tile_desc_buf.size(0)), "tile_desc_buf too small");
    tile_cnt_buf.zero_();
    zipmp_build_moe_tiles_kernel<<<(n_e + 63) / 64, 64, 0, stream>>>(
        e_offs.data_ptr<int32_t>(), tile_desc_buf.data_ptr<int32_t>(), tile_cnt_buf.data_ptr<int32_t>(),
        e0, e1, b0, n_tiles, bn);

    // Launch with max_tiles (excess CTAs exit on cycle 1 via tile_id >= tile_cnt[0] — ZERO D2H SYNC!)
    int K_out = (W_out.has_value() && X_out.has_value() && X_out->numel() > 0) ? static_cast<int>(X_out->size(1)) : 0;
    static bool moe_attr_init2 = false;
    constexpr size_t sm48 = 49152;
    constexpr size_t sm96 = 98304;
    if (!moe_attr_init2) {
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<128, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<128, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<64,  true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm48);
        cudaFuncSetAttribute(zipmp_grouped_moe_kernel<64,  false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm48);
        moe_attr_init2 = true;
    }
    const int32_t* td_ptr = tile_desc_buf.data_ptr<int32_t>();
    const int32_t* tc_ptr = tile_cnt_buf.data_ptr<int32_t>();
    const int32_t* st_ptr = sorted_tok.data_ptr<int32_t>();
    const float*   sw_ptr = sorted_w.has_value() ? sorted_w->data_ptr<float>() : nullptr;
    const __nv_bfloat16* wo_ptr = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* xo_ptr = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    __nv_bfloat16* yb_ptr = Y_bf16.has_value() ? reinterpret_cast<__nv_bfloat16*>(Y_bf16->data_ptr<at::BFloat16>()) : nullptr;
    float* yf_ptr = Y_f32.has_value() ? Y_f32->data_ptr<float>() : nullptr;
    // Pass tile_cnt_buf via tile_desc_buf? Let's pass num_tiles = -1 convention? Even cleaner: add tile_cnt_ptr param to kernel!
    (void)tc_ptr;
    if (bn == 64) {
        if (use_gather_x && !write_scatter_f32) {
            zipmp_grouped_moe_kernel<64, true, false><<<max_tiles, 256, sm48, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, max_tiles);
        } else {
            zipmp_grouped_moe_kernel<64, false, true><<<max_tiles, 256, sm48, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, max_tiles);
        }
    } else {
        if (use_gather_x && !write_scatter_f32) {
            zipmp_grouped_moe_kernel<128, true, false><<<max_tiles, 256, sm96, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, max_tiles);
        } else {
            zipmp_grouped_moe_kernel<128, false, true><<<max_tiles, 256, sm96, stream>>>(
                td_ptr, tc_ptr, st_ptr, sw_ptr, W_hi8.data_ptr<int8_t>(), W_lo4_sp.data_ptr<uint8_t>(), W_top4_sp.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), wo_ptr, X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), xo_ptr, yb_ptr, yf_ptr, N, K, K_out, max_tiles);
        }
    }
}

void gather_w_out_batched_into(
    torch::Tensor W_hi8, torch::Tensor sW, torch::Tensor top_idx, torch::Tensor W_out) {
    int B_e = static_cast<int>(W_hi8.size(0)), N = static_cast<int>(W_hi8.size(1)), K = static_cast<int>(W_hi8.size(2));
    int k_out = static_cast<int>(top_idx.numel());
    if (B_e <= 0 || k_out <= 0) return;
    const c10::cuda::CUDAGuard guard(W_hi8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int bx = std::min(128, std::max(1, (N * k_out + 255) / 256));
    dim3 grid(bx, B_e);
    zipmp_gather_w_out_batched_kernel<<<grid, 256, static_cast<size_t>(k_out) * sizeof(int), stream>>>(
        W_hi8.data_ptr<int8_t>(), sW.data_ptr<float>(), top_idx.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(W_out.data_ptr<at::BFloat16>()), B_e, N, K, k_out);
}

void silu_and_mul(torch::Tensor gu, torch::Tensor mid) {
    int M = static_cast<int>(mid.size(0)), I = static_cast<int>(mid.size(1));
    const c10::cuda::CUDAGuard guard(gu.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int blocks = std::min(1024, std::max(1, (M * I + 255) / 256));
    zipmp_silu_mul_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(mid.data_ptr<at::BFloat16>()), M, I);
}

torch::Tensor gemm_packed(
    torch::Tensor X_hi8, torch::Tensor X_top4, torch::Tensor X_lo4, torch::Tensor sX,
    torch::Tensor W_hi8, torch::Tensor W_lo4, torch::Tensor W_top4,
    torch::Tensor W_lo4_meta, torch::Tensor W_top4_meta, torch::Tensor sW,
    c10::optional<torch::Tensor> W_out,
    c10::optional<torch::Tensor> X_out,
    c10::optional<torch::Tensor> bias,
    int mode, int group_size) {
    int M = static_cast<int>(X_hi8.size(0)), K = static_cast<int>(X_hi8.size(1)), N = static_cast<int>(W_hi8.size(0));
    int K_out = (W_out.has_value() && X_out.has_value()) ? static_cast<int>(X_out->size(1)) : 0;
    const c10::cuda::CUDAGuard guard(X_hi8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto Y = torch::empty({M, N}, X_hi8.options().dtype(torch::kBFloat16));
    const __nv_bfloat16* wo_ptr = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(W_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* xo_ptr = (K_out > 0) ? reinterpret_cast<const __nv_bfloat16*>(X_out->data_ptr<at::BFloat16>()) : nullptr;
    const __nv_bfloat16* b_ptr  = bias.has_value() ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>()) : nullptr;

    static bool attr_init = false;
    constexpr size_t sm96 = 3 * 32768;
    constexpr size_t sm80 = 81920;
    if (!attr_init) {
        cudaFuncSetAttribute(zipmp_128x128_3stage_kernel<0, 0>,   cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_128x128_3stage_kernel<0, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_128x128_3stage_kernel<1, 0>,   cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_128x128_3stage_kernel<1, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm96);
        cudaFuncSetAttribute(zipmp_dualspw_256x128_perrow_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm80);
        attr_init = true;
    }

    if (mode == 2 && group_size == 0) {
        dim3 grid((M + 127) / 128, (N + 255) / 256);
        zipmp_dualspw_256x128_perrow_kernel<<<grid, 256, sm80, stream>>>(
            W_hi8.data_ptr<int8_t>(), W_lo4.data_ptr<uint8_t>(), W_top4.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
            sW.data_ptr<float>(), X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
            sX.data_ptr<float>(), wo_ptr, xo_ptr, b_ptr,
            reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), M, N, K, K_out);
    } else {
        dim3 grid((M + 127) / 128, (N + 127) / 128);
        if (mode == 0 && group_size == 0) {
            zipmp_128x128_3stage_kernel<0, 0><<<grid, 256, sm96, stream>>>(
                W_hi8.data_ptr<int8_t>(), W_lo4.data_ptr<uint8_t>(), W_top4.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), wo_ptr, xo_ptr, b_ptr,
                reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), M, N, K, K_out);
        } else if (mode == 0 && group_size == 256) {
            zipmp_128x128_3stage_kernel<0, 256><<<grid, 256, sm96, stream>>>(
                W_hi8.data_ptr<int8_t>(), W_lo4.data_ptr<uint8_t>(), W_top4.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t*>(W_lo4_meta.data_ptr<int32_t>()),
                reinterpret_cast<const uint32_t*>(W_top4_meta.data_ptr<int32_t>()),
                sW.data_ptr<float>(), X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), wo_ptr, xo_ptr, b_ptr,
                reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), M, N, K, K_out);
        } else if (mode == 1 && group_size == 0) {
            zipmp_128x128_3stage_kernel<1, 0><<<grid, 256, sm96, stream>>>(
                W_hi8.data_ptr<int8_t>(), W_lo4.data_ptr<uint8_t>(), W_top4.data_ptr<uint8_t>(),
                nullptr, nullptr, sW.data_ptr<float>(), X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), wo_ptr, xo_ptr, b_ptr,
                reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), M, N, K, K_out);
        } else {
            zipmp_128x128_3stage_kernel<1, 256><<<grid, 256, sm96, stream>>>(
                W_hi8.data_ptr<int8_t>(), W_lo4.data_ptr<uint8_t>(), W_top4.data_ptr<uint8_t>(),
                nullptr, nullptr, sW.data_ptr<float>(), X_hi8.data_ptr<int8_t>(), X_lo4.data_ptr<uint8_t>(), X_top4.data_ptr<uint8_t>(),
                sX.data_ptr<float>(), wo_ptr, xo_ptr, b_ptr,
                reinterpret_cast<__nv_bfloat16*>(Y.data_ptr<at::BFloat16>()), M, N, K, K_out);
        }
    }
    return Y;
}

std::vector<int64_t> green_pd_create(int device_id, int prefill_sms) {
    TORCH_CHECK(cuInit(0) == CUDA_SUCCESS, "cuInit failed");
    CUdevice dev;
    TORCH_CHECK(cuDeviceGet(&dev, device_id) == CUDA_SUCCESS, "cuDeviceGet failed");
    CUdevResource fullSm, pRes[2], dRes;
    TORCH_CHECK(cuDeviceGetDevResource(dev, &fullSm, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS, "GetDevResource failed");
    unsigned int nbG = 1;
    TORCH_CHECK(cuDevSmResourceSplitByCount(pRes, &nbG, &fullSm, &dRes, 0, static_cast<unsigned int>(prefill_sms)) == CUDA_SUCCESS,
                "cuDevSmResourceSplitByCount failed");
    CUdevResourceDesc descP, descD;
    TORCH_CHECK(cuDevResourceGenerateDesc(&descP, &pRes[0], 1) == CUDA_SUCCESS, "GenerateDesc P failed");
    TORCH_CHECK(cuDevResourceGenerateDesc(&descD, &dRes, 1) == CUDA_SUCCESS, "GenerateDesc D failed");
    GreenPDHandle h;
    TORCH_CHECK(cuGreenCtxCreate(&h.gctx_prefill, descP, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS, "GreenCtx P failed");
    TORCH_CHECK(cuGreenCtxCreate(&h.gctx_decode,  descD, dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS, "GreenCtx D failed");
    TORCH_CHECK(cuGreenCtxStreamCreate(&h.stream_prefill, h.gctx_prefill, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS, "Stream P failed");
    TORCH_CHECK(cuGreenCtxStreamCreate(&h.stream_decode,  h.gctx_decode,  CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS, "Stream D failed");
    h.prefill_sms = static_cast<int>(pRes[0].sm.smCount);
    h.decode_sms  = static_cast<int>(dRes.sm.smCount);

    std::lock_guard<std::mutex> lk(g_green_mu);
    int id = g_next_green_id++;
    g_green_map[id] = h;
    return {
        static_cast<int64_t>(id),
        reinterpret_cast<int64_t>(h.stream_prefill),
        reinterpret_cast<int64_t>(h.stream_decode),
        static_cast<int64_t>(h.prefill_sms),
        static_cast<int64_t>(h.decode_sms),
    };
}

void green_pd_destroy(int64_t handle_id) {
    std::lock_guard<std::mutex> lk(g_green_mu);
    auto it = g_green_map.find(static_cast<int>(handle_id));
    if (it == g_green_map.end()) return;
    auto& h = it->second;
    if (h.stream_prefill) cuStreamDestroy(h.stream_prefill);
    if (h.stream_decode)  cuStreamDestroy(h.stream_decode);
    if (h.gctx_prefill)   cuGreenCtxDestroy(h.gctx_prefill);
    if (h.gctx_decode)    cuGreenCtxDestroy(h.gctx_decode);
    g_green_map.erase(it);
}

}  // namespace zipmp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_weight_bf16",           &zipmp::pack_weight_bf16,           "Pack BF16 weight -> OneAcc-R15 + SM89 Pairwise 2:4 Layout Mode 1");
    m.def("zf_to_zipmp_perrow",         &zipmp::zf_to_zipmp_perrow,         "Direct ZipFloat -> ZipMP Per-Row Transcoder (ZERO BF16 VRAM!)");
    m.def("quantize_x_bf16",            &zipmp::quantize_x_bf16,            "Online BF16 activation quantize + outlier column mask");
    m.def("peel_and_quantize_x",        &zipmp::peel_and_quantize_x,        "Fused C++ outlier peel + W/X gather + activation quantize");
    m.def("peel_quantize_x_only",       &zipmp::peel_quantize_x_only,       "Once-per-layer outlier peel + X quantize for Grouped MoE");
    m.def("zf_blob_batch_to_zipmp_into",&zipmp::zf_blob_batch_to_zipmp_into,"Direct ZipFloat 2-Blob Batch -> ZipMP MoE Expert Transcoder");
    m.def("grouped_moe_gemm",           &zipmp::grouped_moe_gemm,           "Single-Launch Grouped Four-Pipe ZipMP MoE GEMM (BN=64/128)");
    m.def("grouped_moe_gemm_auto_tiles",&zipmp::grouped_moe_gemm_auto_tiles,"Zero-sync GPU tile-building Grouped Four-Pipe ZipMP MoE GEMM");
    m.def("gather_w_out_batched_into",  &zipmp::gather_w_out_batched_into,  "Batched W_out gather from packed W_hi8*sW for MoE down_proj");
    m.def("silu_and_mul",               &zipmp::silu_and_mul,               "Fused SiLU-and-mul for MoE gate_up output");
    m.def("zf_gemv_general",            &zipmp::zf_gemv_general,            "Bit-exact register-fused ZipFloat Decode GEMV for ANY K % blk == 0");
    m.def("gemm_packed",                &zipmp::gemm_packed,                "SM89 Four-Pipe ZipMP GEMM (INT8+SpINT4+BF16 Outlier+Coalesced Store)");
    m.def("green_pd_create",            &zipmp::green_pd_create,            "Create CUDA 13.2 Green Context Single-GPU PD");
    m.def("green_pd_destroy",           &zipmp::green_pd_destroy,           "Destroy CUDA 13.2 Green Context PD");
}
