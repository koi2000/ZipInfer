// sota_zipserv_tbe.cu - SM89 implementation of TCA-TBE (Triple Bitmap Encoding) codec & kernels
// for comparison against a fixed-stride 3-bit exponent-LUT codec on RTX 4090.
//
// TCA-TBE (Triple Bitmap Encoding, ASPLOS'26):
//   - Contiguous 7-exponent window [base_exp .. base_exp + 6]:
//       code 1..7 -> exp = base_exp + (code - 1)   (single integer add!)
//       code 0    -> escape outlier (stored verbatim as 8-bit exp or 16-bit raw in outlier stream)
//   - Stored as 3 bit-planes (triple bitmap, 3 bits/elem) + 8-bit sign|mantissa + compact outlier stream.
//   - Compares BOTH M=1 register-fused GEMV AND M=8/16 SM89 Tensor Core (mma.sync.aligned.m16n8k16) GEMM
//     with identical SMEM/warp/Split-K infrastructure to isolate the pure codec trade-off!

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float tbe_u8_exp_to_f32(uint32_t p8, uint32_t exp) {
    return __uint_as_float(((p8 & 0x80u) << 24) | (exp << 23) | ((p8 & 0x7Fu) << 16));
}

__device__ __forceinline__ uint16_t tbe_u8_exp_to_bf16u16(uint32_t p8, uint32_t exp) {
    return static_cast<uint16_t>(((p8 & 0x80u) << 8) | (exp << 7) | (p8 & 0x7Fu));
}

// Pass 1: count escapes per block (row) under global base_exp contiguous window [base..base+6]
__global__ void tbe_count_kernel(
    const uint16_t* __restrict__ raw, int32_t* __restrict__ esc_cnt,
    int num_blocks, int blk_elems, int base_exp
) {
    const int bid = blockIdx.x;
    if (bid >= num_blocks) return;
    const uint16_t* row = raw + static_cast<int64_t>(bid) * blk_elems;
    int local = 0;
    for (int i = threadIdx.x; i < blk_elems; i += blockDim.x) {
        const int e = (row[i] >> 7) & 0xFF;
        if (e < base_exp || e > base_exp + 6) local++;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xFFFFFFFFu, local, off);
    __shared__ int s_c[8];
    if ((threadIdx.x & 31) == 0) s_c[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_c[i];
        esc_cnt[bid] = tot;
    }
}

// Pass 2: encode triple bitmap (3 uint32/32 elems) + plane8 + escape stream (1 warp per block)
__global__ void tbe_encode_kernel(
    const uint16_t* __restrict__ raw, const int32_t* __restrict__ esc_off,
    uint8_t* __restrict__ out_p8, uint8_t* __restrict__ out_bm, uint16_t* __restrict__ out_esc,
    int num_blocks, int blk_elems, int base_exp
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int bid = blockIdx.x * (blockDim.x >> 5) + wid;
    if (bid >= num_blocks) return;

    const int plane_b = blk_elems >> 3;
    const uint16_t* row = raw + static_cast<int64_t>(bid) * blk_elems;
    uint8_t* p8 = out_p8 + static_cast<int64_t>(bid) * blk_elems;
    uint8_t* bm0 = out_bm + static_cast<int64_t>(bid) * (plane_b * 3);
    uint8_t* bm1 = bm0 + plane_b;
    uint8_t* bm2 = bm0 + plane_b * 2;
    uint32_t epos = static_cast<uint32_t>(esc_off[bid]);
    const uint32_t mask_lt = (1u << lane) - 1u;

    for (int g = 0; g < blk_elems; g += 32) {
        const uint16_t u = row[g + lane];
        const int e = (u >> 7) & 0xFF;
        const uint8_t sm = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
        p8[g + lane] = sm;
        const bool is_esc = (e < base_exp || e > base_exp + 6);
        const uint32_t code = is_esc ? 0u : static_cast<uint32_t>(e - base_exp + 1);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, (code & 1u) != 0u);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, (code & 2u) != 0u);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, (code & 4u) != 0u);
        if (lane == 0) {
            const int w = g >> 5;
            reinterpret_cast<uint32_t*>(bm0)[w] = m0;
            reinterpret_cast<uint32_t*>(bm1)[w] = m1;
            reinterpret_cast<uint32_t*>(bm2)[w] = m2;
        }
        const uint32_t em = __ballot_sync(0xFFFFFFFFu, is_esc);
        if (is_esc) out_esc[epos + __popc(em & mask_lt)] = u; // Full BF16 outlier as in TCA-TBE!
        epos += __popc(em);
    }
}

// Bit-exact roundtrip verification decoder
__global__ void tbe_decode_kernel(
    const uint8_t* __restrict__ in_p8, const uint8_t* __restrict__ in_bm,
    const int32_t* __restrict__ esc_off, const uint16_t* __restrict__ in_esc,
    uint16_t* __restrict__ out_raw, int num_blocks, int blk_elems, int base_exp
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int bid = blockIdx.x * (blockDim.x >> 5) + wid;
    if (bid >= num_blocks) return;

    const int plane_b = blk_elems >> 3;
    const uint8_t* p8 = in_p8 + static_cast<int64_t>(bid) * blk_elems;
    const uint8_t* bm0 = in_bm + static_cast<int64_t>(bid) * (plane_b * 3);
    const uint8_t* bm1 = bm0 + plane_b;
    const uint8_t* bm2 = bm0 + plane_b * 2;
    uint16_t* dst = out_raw + static_cast<int64_t>(bid) * blk_elems;
    uint32_t epos = static_cast<uint32_t>(esc_off[bid]);
    const uint32_t mask_lt = (1u << lane) - 1u;

    for (int g = 0; g < blk_elems; g += 32) {
        const int w = g >> 5;
        const uint32_t m0 = reinterpret_cast<const uint32_t*>(bm0)[w];
        const uint32_t m1 = reinterpret_cast<const uint32_t*>(bm1)[w];
        const uint32_t m2 = reinterpret_cast<const uint32_t*>(bm2)[w];
        const uint32_t code = ((m0 >> lane) & 1u) | (((m1 >> lane) & 1u) << 1) | (((m2 >> lane) & 1u) << 2);
        const bool is_esc = (code == 0u);
        const uint32_t em = __ballot_sync(0xFFFFFFFFu, is_esc);
        uint16_t val;
        if (is_esc) {
            val = in_esc[epos + __popc(em & mask_lt)];
        } else {
            val = tbe_u8_exp_to_bf16u16(p8[g + lane], static_cast<uint32_t>(base_exp) + code - 1u);
        }
        epos += __popc(em);
        dst[g + lane] = val;
    }
}

// M=1 Register-Fused TCA-TBE GEMV (8 warps/CTA, identical geometry to zip_q38_lmhead_kernel!)
template <int K_DIM>
__global__ void tbe_gemv_m1_kernel(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ in_p8, const uint8_t* __restrict__ in_bm,
    const int32_t* __restrict__ esc_off, const uint16_t* __restrict__ in_esc,
    bf16* __restrict__ y, int N, int base_exp
) {
    __shared__ __align__(16) bf16 s_x[K_DIM];
    for (int i = threadIdx.x; i < K_DIM / 8; i += blockDim.x)
        reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(x)[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + wid;
    if (r >= N) return;

    constexpr int PLANE_B = K_DIM >> 3;
    const uint8_t* p8 = in_p8 + static_cast<int64_t>(r) * K_DIM;
    const uint32_t* bm0 = reinterpret_cast<const uint32_t*>(in_bm + static_cast<int64_t>(r) * (PLANE_B * 3));
    const uint32_t* bm1 = reinterpret_cast<const uint32_t*>(in_bm + static_cast<int64_t>(r) * (PLANE_B * 3) + PLANE_B);
    const uint32_t* bm2 = reinterpret_cast<const uint32_t*>(in_bm + static_cast<int64_t>(r) * (PLANE_B * 3) + PLANE_B * 2);
    uint32_t epos = static_cast<uint32_t>(esc_off[r]);
    const uint32_t mask_lt = (1u << lane) - 1u;

    float acc = 0.0f;
    #pragma unroll 4
    for (int w = 0; w < (K_DIM >> 5); ++w) {
        const uint32_t m0 = __ldcs(bm0 + w);
        const uint32_t m1 = __ldcs(bm1 + w);
        const uint32_t m2 = __ldcs(bm2 + w);
        const uint32_t sm = __ldcs(p8 + (w << 5) + lane);
        const uint32_t code = ((m0 >> lane) & 1u) | (((m1 >> lane) & 1u) << 1) | (((m2 >> lane) & 1u) << 2);
        const bool is_esc = (code == 0u);
        const uint32_t em = __ballot_sync(0xFFFFFFFFu, is_esc);
        float wf;
        if (is_esc) {
            const uint16_t raw_u = __ldg(in_esc + epos + __popc(em & mask_lt));
            wf = __uint_as_float(static_cast<uint32_t>(raw_u) << 16);
        } else {
            wf = tbe_u8_exp_to_f32(sm, static_cast<uint32_t>(base_exp) + code - 1u);
        }
        epos += __popc(em);
        acc = fmaf(wf, __bfloat162float(s_x[(w << 5) + lane]), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[r] = __float2bfloat16(acc);
}

// SM89 Tensor Core ZipServ TCA-TBE GEMM for 2 <= M <= 16 (mma.sync.aligned.m16n8k16, identical tile/SMEM to zf_tc_gemm_small_m!)
template <int K_DIM>
__global__ __launch_bounds__(256, 2) void tbe_tc_gemm_small_m_kernel(
    const bf16* __restrict__ X,           // [M, K_DIM]
    const uint8_t* __restrict__ in_p8,
    const uint8_t* __restrict__ in_bm,
    const int32_t* __restrict__ esc_off,
    const uint16_t* __restrict__ in_esc,
    bf16* __restrict__ Y,                 // [M, N]
    int M, int N, int base_exp
) {
    constexpr int CHUNK_K = 64;
    constexpr int CHUNK_STRIDE = CHUNK_K + 8; // bank-conflict-free padding
    constexpr int PLANE_B = K_DIM >> 3;

    __shared__ __align__(16) uint16_t s_x[16][CHUNK_STRIDE];
    __shared__ __align__(16) uint16_t s_w[8][CHUNK_STRIDE];
    __shared__ float s_red[8][16][8]; // 8 warps reduce over K-chunks

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5; // 0..7 -> 1 warp decodes 1 of the 8 output rows in this CTA!
    const int n0 = blockIdx.x * 8;
    const int r = n0 + wid;

    const uint8_t* p8 = (r < N) ? (in_p8 + static_cast<int64_t>(r) * K_DIM) : nullptr;
    const uint32_t* bm0 = (r < N) ? reinterpret_cast<const uint32_t*>(in_bm + static_cast<int64_t>(r) * (PLANE_B * 3)) : nullptr;
    const uint32_t* bm1 = (r < N) ? reinterpret_cast<const uint32_t*>(in_bm + static_cast<int64_t>(r) * (PLANE_B * 3) + PLANE_B) : nullptr;
    const uint32_t* bm2 = (r < N) ? reinterpret_cast<const uint32_t*>(in_bm + static_cast<int64_t>(r) * (PLANE_B * 3) + PLANE_B * 2) : nullptr;
    uint32_t epos = (r < N) ? static_cast<uint32_t>(esc_off[r]) : 0u;
    const uint32_t mask_lt = (1u << lane) - 1u;

    // 4 FP32 accumulators per lane for m16n8k16 (each warp accumulates ALL K-chunks? No: 8 warps split K=64 -> 4 steps of k=16 across 4 warps or all 8 warps decode 8 rows then split k!)
    // Actually: each CTA computes 8 output rows across ALL K in chunks of 64 (4 m16n8k16 steps per chunk).
    // Warps 0..3 each compute 1 of the 4 k16 slices, or Warps 0..7 decode 1 row each, then warps 0..3 do HMMA!
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int g_row = lane >> 2;        // 0..7
    const int g_col = (lane & 3) * 2;   // 0,2,4,6

    for (int k0 = 0; k0 < K_DIM; k0 += CHUNK_K) {
        // Load X[0..M-1, k0..k0+63] into s_x
        for (int idx = threadIdx.x; idx < 16 * (CHUNK_K / 2); idx += 256) {
            const int m = idx >> 5;
            const int c = (idx & 31) * 2;
            uint32_t xv = 0u;
            if (m < M) xv = *reinterpret_cast<const uint32_t*>(X + static_cast<int64_t>(m) * K_DIM + k0 + c);
            *reinterpret_cast<uint32_t*>(&s_x[m][c]) = xv;
        }
        // Each warp wid (0..7) decodes 64 weights (2 x 32) of row n0+wid into s_w[wid][0..63]
        if (r < N) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int w_idx = (k0 >> 5) + h;
                const uint32_t m0 = __ldcs(bm0 + w_idx);
                const uint32_t m1 = __ldcs(bm1 + w_idx);
                const uint32_t m2 = __ldcs(bm2 + w_idx);
                const uint32_t sm = __ldcs(p8 + (w_idx << 5) + lane);
                const uint32_t code = ((m0 >> lane) & 1u) | (((m1 >> lane) & 1u) << 1) | (((m2 >> lane) & 1u) << 2);
                const bool is_esc = (code == 0u);
                const uint32_t em = __ballot_sync(0xFFFFFFFFu, is_esc);
                uint16_t val;
                if (is_esc) {
                    val = __ldg(in_esc + epos + __popc(em & mask_lt));
                } else {
                    val = tbe_u8_exp_to_bf16u16(sm, static_cast<uint32_t>(base_exp) + code - 1u);
                }
                epos += __popc(em);
                s_w[wid][h * 32 + lane] = val;
            }
        }
        __syncthreads();

        // Warps 0..3 each execute one k16 slice of m16n8k16!
        if (wid < 4) {
            const int ks = wid * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g_row    ][ks + g_col    ]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g_row + 8][ks + g_col    ]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g_row    ][ks + g_col + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g_row + 8][ks + g_col + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g_row    ][ks + g_col    ]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g_row    ][ks + g_col + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    if (wid < 4) {
        s_red[wid][g_row    ][g_col    ] = d0;
        s_red[wid][g_row    ][g_col + 1] = d1;
        s_red[wid][g_row + 8][g_col    ] = d2;
        s_red[wid][g_row + 8][g_col + 1] = d3;
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        const int m = threadIdx.x >> 3;
        const int c = threadIdx.x & 7;
        if (m < M && n0 + c < N) {
            const float sum = s_red[0][m][c] + s_red[1][m][c] + s_red[2][m][c] + s_red[3][m][c];
            Y[static_cast<int64_t>(m) * N + n0 + c] = __float2bfloat16(sum);
        }
    }
}

} // namespace

std::vector<torch::Tensor> tbe_encode(torch::Tensor raw_bf16, int base_exp) {
    TORCH_CHECK(raw_bf16.is_cuda() && raw_bf16.dtype() == torch::kBFloat16 && raw_bf16.dim() == 2);
    const int N = raw_bf16.size(0);
    const int K = raw_bf16.size(1);
    TORCH_CHECK(K % 64 == 0);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto raw_u16 = raw_bf16.view(torch::kUInt16);

    auto esc_cnt = torch::empty({N}, raw_bf16.options().dtype(torch::kInt32));
    tbe_count_kernel<<<N, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(raw_u16.data_ptr()), esc_cnt.data_ptr<int32_t>(), N, K, base_exp
    );
    auto esc_off = torch::zeros({N + 1}, esc_cnt.options());
    auto tail = esc_off.slice(0, 1, N + 1);
    torch::cumsum_out(tail, esc_cnt, 0);
    const int64_t tot_esc = esc_off[N].item<int64_t>();

    auto out_p8 = torch::empty({N, K}, raw_bf16.options().dtype(torch::kUInt8));
    auto out_bm = torch::empty({N, (K / 8) * 3}, raw_bf16.options().dtype(torch::kUInt8));
    auto out_esc = torch::empty({std::max<int64_t>(tot_esc, 16)}, raw_bf16.options().dtype(torch::kUInt16));

    constexpr int WARPS = 8;
    tbe_encode_kernel<<<(N + WARPS - 1) / WARPS, WARPS * 32, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(raw_u16.data_ptr()), esc_off.data_ptr<int32_t>(),
        out_p8.data_ptr<uint8_t>(), out_bm.data_ptr<uint8_t>(),
        reinterpret_cast<uint16_t*>(out_esc.data_ptr()), N, K, base_exp
    );
    return {out_p8, out_bm, esc_off, out_esc};
}

torch::Tensor tbe_decode(std::vector<torch::Tensor> tbe, int K, int base_exp) {
    const int N = tbe[0].size(0);
    auto out = torch::empty({N, K}, tbe[0].options().dtype(torch::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int WARPS = 8;
    tbe_decode_kernel<<<(N + WARPS - 1) / WARPS, WARPS * 32, 0, stream>>>(
        tbe[0].data_ptr<uint8_t>(), tbe[1].data_ptr<uint8_t>(), tbe[2].data_ptr<int32_t>(),
        reinterpret_cast<const uint16_t*>(tbe[3].data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()), N, K, base_exp
    );
    return out;
}

void tbe_gemv_m1(torch::Tensor x, std::vector<torch::Tensor> tbe, torch::Tensor y, int base_exp) {
    const int N = tbe[0].size(0);
    const int K = x.numel();
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int WARPS = 8;
    const int grid = (N + WARPS - 1) / WARPS;
    if (K == 2560) {
        tbe_gemv_m1_kernel<2560><<<grid, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), tbe[0].data_ptr<uint8_t>(), tbe[1].data_ptr<uint8_t>(),
            tbe[2].data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(tbe[3].data_ptr()),
            reinterpret_cast<bf16*>(y.data_ptr()), N, base_exp
        );
    } else if (K == 2048) {
        tbe_gemv_m1_kernel<2048><<<grid, WARPS * 32, 0, stream>>>(
            reinterpret_cast<const bf16*>(x.data_ptr()), tbe[0].data_ptr<uint8_t>(), tbe[1].data_ptr<uint8_t>(),
            tbe[2].data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(tbe[3].data_ptr()),
            reinterpret_cast<bf16*>(y.data_ptr()), N, base_exp
        );
    } else {
        TORCH_CHECK(false, "Unsupported K for tbe_gemv_m1: ", K);
    }
}

void tbe_tc_gemm_small_m(torch::Tensor X, std::vector<torch::Tensor> tbe, torch::Tensor Y, int base_exp) {
    const int M = X.size(0);
    const int K = X.size(1);
    const int N = tbe[0].size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int grid = (N + 7) / 8;
    if (K == 2560) {
        tbe_tc_gemm_small_m_kernel<2560><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(X.data_ptr()), tbe[0].data_ptr<uint8_t>(), tbe[1].data_ptr<uint8_t>(),
            tbe[2].data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(tbe[3].data_ptr()),
            reinterpret_cast<bf16*>(Y.data_ptr()), M, N, base_exp
        );
    } else if (K == 2048) {
        tbe_tc_gemm_small_m_kernel<2048><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(X.data_ptr()), tbe[0].data_ptr<uint8_t>(), tbe[1].data_ptr<uint8_t>(),
            tbe[2].data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(tbe[3].data_ptr()),
            reinterpret_cast<bf16*>(Y.data_ptr()), M, N, base_exp
        );
    } else {
        TORCH_CHECK(false, "Unsupported K for tbe_tc_gemm_small_m: ", K);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode", &tbe_encode, "ZipServ TCA-TBE encode");
    m.def("decode", &tbe_decode, "ZipServ TCA-TBE decode");
    m.def("gemv_m1", &tbe_gemv_m1, "ZipServ TCA-TBE M=1 GEMV");
    m.def("tc_gemm_small_m", &tbe_tc_gemm_small_m, "ZipServ TCA-TBE SM89 TC GEMM (2<=M<=16)");
}
