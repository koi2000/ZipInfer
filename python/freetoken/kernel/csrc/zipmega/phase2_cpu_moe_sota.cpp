// phase2_cpu_moe_sota.cpp - 40-Thread DRAM-Cold CPU MoE Codec Benchmark (Zen3 AVX2+FMA+F16C)
// Directly compares:
//   1. Raw BF16 AVX2 (225 GiB host RAM baseline)
//   2. ZipMoE-style LZ4 (ICML'26: parallel LZ4_decompress_safe -> scratch + Raw BF16 AVX2)
//   3. ZipMoE-style ZSTD-1 & ZSTD-3 (ICML'26: parallel ZSTD_decompress -> scratch + Raw BF16 AVX2)
//   4. Ours: Unified AVX2-32 ZipFloat-3b (in-loop register unpack + GPR escape patch, ZERO decode buffer!)
//   5. Raw FP8 E4M3 Block-Scale AVX2 vs Ours: Unified AVX2 ZipFP8-Pair5 (in-loop unpack, ZERO buffer!)
//
// Compile:
//   g++ -O3 -march=native -mavx2 -mfma -mf16c -fopenmp phase2_cpu_moe_sota.cpp -llz4 -lzstd -o phase2_cpu_moe_sota

#include <immintrin.h>
#include <lz4.h>
#include <zstd.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float dot_raw_bf16_avx2(const uint16_t* w, const float* x, int K) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int k = 0; k < K; k += 32) {
        _mm_prefetch(reinterpret_cast<const char*>(w + k) + 512, _MM_HINT_T0);
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + 0))), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + 8))), 16));
        __m256 w2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + 16))), 16));
        __m256 w3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + 24))), 16));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k + 0), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + k + 8), a1);
        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + k + 16), a2);
        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + k + 24), a3);
    }
    return hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static inline __m256 zf_bf16_8_to_f32(const uint8_t* p8_ptr, __m128i exp8, __m256i sign_m, __m256i mant_m) {
    const __m128i p8_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8_ptr));
    const __m256i p32 = _mm256_cvtepu8_epi32(p8_8);
    const __m256i e32 = _mm256_cvtepu8_epi32(exp8);
    const __m256i s_bits = _mm256_slli_epi32(_mm256_and_si256(p32, sign_m), 24);
    const __m256i e_bits = _mm256_slli_epi32(e32, 23);
    const __m256i m_bits = _mm256_slli_epi32(_mm256_and_si256(p32, mant_m), 16);
    return _mm256_castsi256_ps(_mm256_or_si256(_mm256_or_si256(s_bits, e_bits), m_bits));
}

static inline __m128i zf_patch_esc_gpr(__m128i exp8, uint32_t em, const uint8_t* esc, int& eidx) {
    uint64_t v = static_cast<uint64_t>(_mm_cvtsi128_si64(exp8));
    while (em) {
        const int sh = __builtin_ctz(em) << 3;
        v = (v & ~(0xFFULL << sh)) | (static_cast<uint64_t>(esc[eidx++]) << sh);
        em &= (em - 1u);
    }
    return _mm_cvtsi64_si128(static_cast<long long>(v));
}

static inline float dot_zf3b_avx2(const uint8_t* p8, const uint8_t* ec, const uint8_t* lut,
                                  const uint8_t* esc, const float* x, int K) {
    const int plane = K >> 3;
    const uint8_t* ec0 = ec;
    const uint8_t* ec1 = ec + plane;
    const uint8_t* ec2 = ec + 2 * plane;
    const __m128i lut128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i bit_mask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    const __m256i byte_sel = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i one_v = _mm256_set1_epi8(1), two_v = _mm256_set1_epi8(2), four_v = _mm256_set1_epi8(4);
    const __m256i sign_m = _mm256_set1_epi32(0x80), mant_m = _mm256_set1_epi32(0x7F);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int eidx = 0;
    for (int b = 0; b + 4 <= plane; b += 4) {
        _mm_prefetch(reinterpret_cast<const char*>(p8 + (b << 3)) + 512, _MM_HINT_T0);
        uint32_t u0, u1, u2;
        std::memcpy(&u0, ec0 + b, 4);
        std::memcpy(&u1, ec1 + b, 4);
        std::memcpy(&u2, ec2 + b, 4);
        const __m256i v0 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)u0), byte_sel);
        const __m256i v1 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)u1), byte_sel);
        const __m256i v2 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)u2), byte_sel);
        const __m256i c0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v0, bit_mask), bit_mask), one_v);
        const __m256i c1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v1, bit_mask), bit_mask), two_v);
        const __m256i c2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v2, bit_mask), bit_mask), four_v);
        const __m256i exp32 = _mm256_shuffle_epi8(lut256, _mm256_or_si256(_mm256_or_si256(c0, c1), c2));
        const __m128i elo = _mm256_castsi256_si128(exp32);
        const __m128i ehi = _mm256_extracti128_si256(exp32, 1);
        __m128i e_0 = elo, e_1 = _mm_srli_si128(elo, 8), e_2 = ehi, e_3 = _mm_srli_si128(ehi, 8);
        const uint32_t em32 = u0 & u1 & u2;
        if (__builtin_expect(em32 != 0u, 0)) {
            if (em32 & 0x000000FFu) e_0 = zf_patch_esc_gpr(e_0,  em32        & 0xFFu, esc, eidx);
            if (em32 & 0x0000FF00u) e_1 = zf_patch_esc_gpr(e_1, (em32 >>  8) & 0xFFu, esc, eidx);
            if (em32 & 0x00FF0000u) e_2 = zf_patch_esc_gpr(e_2, (em32 >> 16) & 0xFFu, esc, eidx);
            if (em32 & 0xFF000000u) e_3 = zf_patch_esc_gpr(e_3, (em32 >> 24) & 0xFFu, esc, eidx);
        }
        const uint8_t* pb = p8 + (b << 3);
        const float* xb = x + (b << 3);
        a0 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb +  0, e_0, sign_m, mant_m), _mm256_loadu_ps(xb +  0), a0);
        a1 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb +  8, e_1, sign_m, mant_m), _mm256_loadu_ps(xb +  8), a1);
        a2 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb + 16, e_2, sign_m, mant_m), _mm256_loadu_ps(xb + 16), a2);
        a3 = _mm256_fmadd_ps(zf_bf16_8_to_f32(pb + 24, e_3, sign_m, mant_m), _mm256_loadu_ps(xb + 24), a3);
    }
    return hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

// Raw FP8 Block-Scale AVX2+F16C (exact FreeToken dot_fp8_block_avx2!)
static inline float dot_raw_fp8_avx2(const uint8_t* w, const float* xe, const float* xo, const float* sc, int K) {
    const __m256i keep = _mm256_set1_epi16((short)0xBF80);
    __m256 total = _mm256_setzero_ps();
    for (int b = 0, k0 = 0; k0 + 128 <= K; k0 += 128, ++b) {
        _mm_prefetch(reinterpret_cast<const char*>(w + k0) + 512, _MM_HINT_T0);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int j = 0; j < 128; j += 32) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k0 + j));
            const __m256i odd = _mm256_and_si256(_mm256_srai_epi16(v, 1), keep);
            const __m256i even = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v, 8), 1), keep);
            const float* pe = xe + (k0 + j) / 2;
            const float* po = xo + (k0 + j) / 2;
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(even)), _mm256_loadu_ps(pe), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(even, 1)), _mm256_loadu_ps(pe + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(odd)), _mm256_loadu_ps(po), a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(odd, 1)), _mm256_loadu_ps(po + 8), a3);
        }
        const __m256 blk = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        total = _mm256_fmadd_ps(blk, _mm256_set1_ps(sc[b] * 256.0f), total);
    }
    return hsum256(total);
}

// Unified CPU AVX2+F16C ZipFP8-Pair5 inner-loop decoder + FMA (reconstructs 32 FP8 bytes in 16 pairs -> F16C FMA!)
static inline float dot_zipfp8_pair5_avx2(
    const uint8_t* sm_row, const uint32_t* co_row, const uint8_t* esc,
    const uint8_t* lut, const float* xe, const float* xo, const float* sc, int K
) {
    const __m256i keep = _mm256_set1_epi16((short)0xBF80);
    __m256 total = _mm256_setzero_ps();
    int eidx = 0;
    alignas(32) uint8_t wbuf[32];
    const int ntiles = K >> 7;
    for (int t = 0; t < ntiles; ++t) {
        _mm_prefetch(reinterpret_cast<const char*>(sm_row + t * 64) + 512, _MM_HINT_T0);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int h = 0; h < 2; ++h) {
            const uint32_t* cw = co_row + t * 10 + h * 5;
            // Decode 32 pairs = 64 FP8 bytes in two 32-byte F16C chunks!
            const uint64_t q0 = (uint64_t)cw[0] | ((uint64_t)cw[1] << 32);
            const uint64_t q1 = ((uint64_t)cw[1] >> 16) | ((uint64_t)cw[2] << 16) | ((uint64_t)cw[3] << 48);
            const uint64_t q2 = ((uint64_t)cw[3] >> 16) | ((uint64_t)cw[4] << 16);
            // Actually exact 160 bits = cw[0..4] (5 x 32b): extract 5b at bit_pos = p*5
            for (int sub = 0; sub < 2; ++sub) {
                const uint8_t* sm_p = sm_row + t * 64 + h * 32 + sub * 16;
                for (int p = 0; p < 16; ++p) {
                    const int bp = (sub * 16 + p) * 5;
                    const int wi = bp >> 5;
                    const int bo = bp & 31;
                    uint32_t code = (cw[wi] >> bo);
                    if (bo > 27) code |= (cw[wi + 1] << (32 - bo));
                    code &= 31u;
                    const uint8_t ep = (code == 31u) ? esc[eidx++] : lut[code];
                    const uint8_t sm_b = sm_p[p];
                    const uint8_t sm0 = sm_b & 0x0Fu;
                    const uint8_t sm1 = sm_b >> 4;
                    wbuf[2 * p]     = (uint8_t)(((sm0 & 8u) << 4) | ((ep >> 4) << 3) | (sm0 & 7u));
                    wbuf[2 * p + 1] = (uint8_t)(((sm1 & 8u) << 4) | ((ep & 0xFu) << 3) | (sm1 & 7u));
                }
                const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(wbuf));
                const __m256i odd = _mm256_and_si256(_mm256_srai_epi16(v, 1), keep);
                const __m256i even = _mm256_and_si256(_mm256_srai_epi16(_mm256_slli_epi16(v, 8), 1), keep);
                const int j = h * 64 + sub * 32;
                const float* pe = xe + (t * 128 + j) / 2;
                const float* po = xo + (t * 128 + j) / 2;
                a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(even)), _mm256_loadu_ps(pe), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(even, 1)), _mm256_loadu_ps(pe + 8), a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(odd)), _mm256_loadu_ps(po), a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(odd, 1)), _mm256_loadu_ps(po + 8), a3);
            }
            (void)q0; (void)q1; (void)q2;
        }
        const __m256 blk = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        total = _mm256_fmadd_ps(blk, _mm256_set1_ps(sc[t] * 256.0f), total);
    }
    return hsum256(total);
}

int main(int argc, char** argv) {
    // Inputs: <raw_bf16_bin> <zf_blob_bin> <raw_fp8_bin> <zfp8_blob_bin> <n_experts> <gu_stride_bf16> <gu_stride_fp8>
    if (argc < 8) {
        std::fprintf(stderr, "Usage: %s raw_bf16 zf_bf16 raw_fp8 zf_fp8 n_exp zf_stride zfp8_stride\n", argv[0]);
        return 1;
    }
    const int N_EXP = std::atoi(argv[5]);
    const size_t ZF_STRIDE = std::stoull(argv[6]);
    const size_t FP8_STRIDE = std::stoull(argv[7]);
    const int N = 1280, K = 2560; // Q38 gate_up shape (6.25 MiB raw BF16 / 3.125 MiB raw FP8 per expert!)
    const size_t RAW_BF16_BYTES = (size_t)N * K * 2;
    const size_t RAW_FP8_BYTES  = (size_t)N * K;

    auto read_all = [](const char* path, size_t nbytes) {
        std::vector<uint8_t> buf(nbytes);
        std::ifstream f(path, std::ios::binary);
        f.read(reinterpret_cast<char*>(buf.data()), nbytes);
        return buf;
    };

    auto raw_bf16 = read_all(argv[1], (size_t)N_EXP * RAW_BF16_BYTES);
    auto zf_bf16  = read_all(argv[2], (size_t)N_EXP * ZF_STRIDE);
    auto raw_fp8  = read_all(argv[3], (size_t)N_EXP * RAW_FP8_BYTES);
    auto zf_fp8   = read_all(argv[4], (size_t)N_EXP * FP8_STRIDE);

    // Build ZipMoE-style LZ4 and ZSTD (lvl 1 & lvl 3) compressed banks for each expert (split into 40 row-chunks for max 40T parallelism!)
    const int CHUNKS = 40; // 32 rows per chunk = 160 KB raw BF16 -> optimal 40-thread parallel decode!
    const size_t CHUNK_RAW = RAW_BF16_BYTES / CHUNKS;
    std::vector<std::vector<uint8_t>> lz4_chunks(N_EXP * CHUNKS);
    std::vector<std::vector<uint8_t>> zstd1_chunks(N_EXP * CHUNKS);
    std::vector<std::vector<uint8_t>> zstd3_chunks(N_EXP * CHUNKS);
    size_t tot_lz4 = 0, tot_zstd1 = 0, tot_zstd3 = 0;

    #pragma omp parallel for num_threads(40) reduction(+:tot_lz4,tot_zstd1,tot_zstd3)
    for (int idx = 0; idx < N_EXP * CHUNKS; ++idx) {
        const uint8_t* src = raw_bf16.data() + (size_t)idx * CHUNK_RAW;
        int max_lz4 = LZ4_compressBound((int)CHUNK_RAW);
        lz4_chunks[idx].resize(max_lz4);
        int clz4 = LZ4_compress_default(reinterpret_cast<const char*>(src), reinterpret_cast<char*>(lz4_chunks[idx].data()), (int)CHUNK_RAW, max_lz4);
        lz4_chunks[idx].resize(clz4);
        tot_lz4 += clz4;

        size_t max_z = ZSTD_compressBound(CHUNK_RAW);
        zstd1_chunks[idx].resize(max_z);
        size_t cz1 = ZSTD_compress(zstd1_chunks[idx].data(), max_z, src, CHUNK_RAW, 1);
        zstd1_chunks[idx].resize(cz1);
        tot_zstd1 += cz1;

        zstd3_chunks[idx].resize(max_z);
        size_t cz3 = ZSTD_compress(zstd3_chunks[idx].data(), max_z, src, CHUNK_RAW, 3);
        zstd3_chunks[idx].resize(cz3);
        tot_zstd3 += cz3;
    }

    // Inputs & outputs
    std::vector<float> x(K), xe(K / 2), xo(K / 2), sc(20, 0.01f);
    for (int i = 0; i < K; ++i) x[i] = 0.01f * std::sin((float)i * 0.13f);
    for (int i = 0; i < K / 2; ++i) { xe[i] = x[2 * i]; xo[i] = x[2 * i + 1]; }
    std::vector<float> y_raw(N), y_zf(N), y_fp8(N), y_zfp8(N);

    // Exactness checks on expert 0
    for (int r = 0; r < N; ++r) {
        y_raw[r] = dot_raw_bf16_avx2(reinterpret_cast<const uint16_t*>(raw_bf16.data()) + (size_t)r * K, x.data(), K);
        const uint8_t* b = zf_bf16.data();
        const int32_t* eo = reinterpret_cast<const int32_t*>(b + 4515840LL);
        y_zf[r] = dot_zf3b_avx2(b + (size_t)r * K, b + 3276800LL + (size_t)r * 960, b + 4505600LL + (size_t)r * 8, b + 4520976LL + eo[r], x.data(), K);
        y_fp8[r] = dot_raw_fp8_avx2(raw_fp8.data() + (size_t)r * K, xe.data(), xo.data(), sc.data(), K);
        const uint8_t* fb = zf_fp8.data();
        const int32_t* feo = reinterpret_cast<const int32_t*>(fb + 2662464LL);
        y_zfp8[r] = dot_zipfp8_pair5_avx2(fb + 64 + (size_t)r * 1280, reinterpret_cast<const uint32_t*>(fb + 1638464LL) + (size_t)r * 200,
                                          fb + 2667600LL + feo[r], fb, xe.data(), xo.data(), sc.data(), K);
    }
    float max_bf16_err = 0.0f, max_fp8_err = 0.0f;
    for (int r = 0; r < N; ++r) {
        max_bf16_err = std::max(max_bf16_err, std::fabs(y_raw[r] - y_zf[r]));
        max_fp8_err  = std::max(max_fp8_err, std::fabs(y_fp8[r] - y_zfp8[r]));
    }

    // Per-thread scratch for ZipMoE LZ4/ZSTD decoupled decode
    std::vector<std::vector<uint8_t>> tbuf(40, std::vector<uint8_t>(CHUNK_RAW));
    std::vector<float> y_out(4 * N);

    auto bench = [&](auto fn, int n_active, int reps) {
        int cur = 0;
        // Warmup
        for (int w = 0; w < 4; ++w) { fn(cur, n_active); cur = (cur + n_active) % (N_EXP - n_active); }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < reps; ++it) {
            fn(cur, n_active);
            cur += n_active;
            if (cur + n_active > N_EXP) cur = 0;
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
    };

    const int REPS = 40;
    const int ACTIVE = 3; // 3 experts = typical Q38 Hybrid CPU miss load!
    double t_raw_bf16 = bench([&](int e0, int ne) {
        #pragma omp parallel for num_threads(40) schedule(static)
        for (int idx = 0; idx < ne * N; ++idx) {
            int e = e0 + idx / N, r = idx % N;
            const uint16_t* row = reinterpret_cast<const uint16_t*>(raw_bf16.data() + (size_t)e * RAW_BF16_BYTES) + (size_t)r * K;
            y_out[idx] = dot_raw_bf16_avx2(row, x.data(), K);
        }
    }, ACTIVE, REPS);

    double t_zf_bf16 = bench([&](int e0, int ne) {
        #pragma omp parallel for num_threads(40) schedule(static)
        for (int idx = 0; idx < ne * N; ++idx) {
            int e = e0 + idx / N, r = idx % N;
            const uint8_t* b = zf_bf16.data() + (size_t)e * ZF_STRIDE;
            const int32_t* eo = reinterpret_cast<const int32_t*>(b + 4515840LL);
            y_out[idx] = dot_zf3b_avx2(b + (size_t)r * K, b + 3276800LL + (size_t)r * 960, b + 4505600LL + (size_t)r * 8, b + 4520976LL + eo[r], x.data(), K);
        }
    }, ACTIVE, REPS);

    double t_lz4_bf16 = bench([&](int e0, int ne) {
        #pragma omp parallel for num_threads(40) schedule(static)
        for (int c = 0; c < ne * CHUNKS; ++c) {
            int tid = omp_get_thread_num();
            int e = e0 + c / CHUNKS, ch = c % CHUNKS;
            const auto& comp = lz4_chunks[e * CHUNKS + ch];
            LZ4_decompress_safe(reinterpret_cast<const char*>(comp.data()), reinterpret_cast<char*>(tbuf[tid].data()), (int)comp.size(), (int)CHUNK_RAW);
            const uint16_t* wptr = reinterpret_cast<const uint16_t*>(tbuf[tid].data());
            int rows = N / CHUNKS;
            for (int r = 0; r < rows; ++r)
                y_out[(c / CHUNKS) * N + ch * rows + r] = dot_raw_bf16_avx2(wptr + (size_t)r * K, x.data(), K);
        }
    }, ACTIVE, REPS);

    double t_zstd1_bf16 = bench([&](int e0, int ne) {
        #pragma omp parallel for num_threads(40) schedule(static)
        for (int c = 0; c < ne * CHUNKS; ++c) {
            int tid = omp_get_thread_num();
            int e = e0 + c / CHUNKS, ch = c % CHUNKS;
            const auto& comp = zstd1_chunks[e * CHUNKS + ch];
            ZSTD_decompress(tbuf[tid].data(), CHUNK_RAW, comp.data(), comp.size());
            const uint16_t* wptr = reinterpret_cast<const uint16_t*>(tbuf[tid].data());
            int rows = N / CHUNKS;
            for (int r = 0; r < rows; ++r)
                y_out[(c / CHUNKS) * N + ch * rows + r] = dot_raw_bf16_avx2(wptr + (size_t)r * K, x.data(), K);
        }
    }, ACTIVE, REPS);

    double t_zstd3_bf16 = bench([&](int e0, int ne) {
        #pragma omp parallel for num_threads(40) schedule(static)
        for (int c = 0; c < ne * CHUNKS; ++c) {
            int tid = omp_get_thread_num();
            int e = e0 + c / CHUNKS, ch = c % CHUNKS;
            const auto& comp = zstd3_chunks[e * CHUNKS + ch];
            ZSTD_decompress(tbuf[tid].data(), CHUNK_RAW, comp.data(), comp.size());
            const uint16_t* wptr = reinterpret_cast<const uint16_t*>(tbuf[tid].data());
            int rows = N / CHUNKS;
            for (int r = 0; r < rows; ++r)
                y_out[(c / CHUNKS) * N + ch * rows + r] = dot_raw_bf16_avx2(wptr + (size_t)r * K, x.data(), K);
        }
    }, ACTIVE, REPS);

    double t_raw_fp8 = bench([&](int e0, int ne) {
        #pragma omp parallel for num_threads(40) schedule(static)
        for (int idx = 0; idx < ne * N; ++idx) {
            int e = e0 + idx / N, r = idx % N;
            const uint8_t* row = raw_fp8.data() + (size_t)e * RAW_FP8_BYTES + (size_t)r * K;
            y_out[idx] = dot_raw_fp8_avx2(row, xe.data(), xo.data(), sc.data(), K);
        }
    }, ACTIVE, REPS);

    double t_zf_fp8 = bench([&](int e0, int ne) {
        #pragma omp parallel for num_threads(40) schedule(static)
        for (int idx = 0; idx < ne * N; ++idx) {
            int e = e0 + idx / N, r = idx % N;
            const uint8_t* fb = zf_fp8.data() + (size_t)e * FP8_STRIDE;
            const int32_t* feo = reinterpret_cast<const int32_t*>(fb + 2662464LL);
            y_out[idx] = dot_zipfp8_pair5_avx2(fb + 64 + (size_t)r * 1280, reinterpret_cast<const uint32_t*>(fb + 1638464LL) + (size_t)r * 200,
                                               fb + 2667600LL + feo[r], fb, xe.data(), xo.data(), sc.data(), K);
        }
    }, ACTIVE, REPS);

    double tot_raw = (double)N_EXP * RAW_BF16_BYTES;
    std::printf("{\n");
    std::printf("  \"n_experts_cold\": %d, \"active_experts\": %d, \"threads\": 40,\n", N_EXP, ACTIVE);
    std::printf("  \"bf16_max_abs_err\": %.8f, \"fp8_max_abs_err\": %.8f,\n", max_bf16_err, max_fp8_err);
    std::printf("  \"raw_bf16_avx2\": {\"ratio\": 1.0000, \"us\": %.2f},\n", t_raw_bf16);
    std::printf("  \"zipmoe_lz4\":    {\"ratio\": %.4f, \"us\": %.2f, \"slowdown_vs_ours\": %.3f},\n", tot_raw / tot_lz4, t_lz4_bf16, t_lz4_bf16 / t_zf_bf16);
    std::printf("  \"zipmoe_zstd1\":  {\"ratio\": %.4f, \"us\": %.2f, \"slowdown_vs_ours\": %.3f},\n", tot_raw / tot_zstd1, t_zstd1_bf16, t_zstd1_bf16 / t_zf_bf16);
    std::printf("  \"zipmoe_zstd3\":  {\"ratio\": %.4f, \"us\": %.2f, \"slowdown_vs_ours\": %.3f},\n", tot_raw / tot_zstd3, t_zstd3_bf16, t_zstd3_bf16 / t_zf_bf16);
    std::printf("  \"ours_zipbf16_avx2\": {\"ratio\": %.4f, \"us\": %.2f, \"speedup_vs_raw\": %.3f},\n", (double)RAW_BF16_BYTES / ZF_STRIDE, t_zf_bf16, t_raw_bf16 / t_zf_bf16);
    std::printf("  \"raw_fp8_avx2\":  {\"ratio\": 1.0000, \"us\": %.2f},\n", t_raw_fp8);
    std::printf("  \"ours_zipfp8_avx2\":  {\"ratio\": %.4f, \"us\": %.2f, \"speedup_vs_raw\": %.3f}\n", (double)RAW_FP8_BYTES / FP8_STRIDE, t_zf_fp8, t_raw_fp8 / t_zf_fp8);
    std::printf("}\n");
    return 0;
}
