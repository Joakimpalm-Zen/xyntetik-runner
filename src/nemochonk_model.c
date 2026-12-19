// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") inference engine and model_t seam.
//
// Compiled with INKLING2_CFLAGS (-fno-fast-math -ffp-contract=off
// -DRUNNER_PMATH_STRICT_BODIES) so portable transcendental functions (p_expf,
// p_tanhf) and 8-lane IEEE-754 reductions match sm_120 CUDA device kernels
// bit-for-bit across every --hot-experts VRAM/DDR5 split.

#include "nemochonk_model.h"

#include "arch.h"
#include "compat.h"
#include "fp16.h"
#include "gpu.h"
#include "pmath.h"
#include "quants.h"
#include "tpool.h"

#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline unsigned nc_mxcsr_strict_enter(void) {
    unsigned csr = _mm_getcsr();
    _mm_setcsr(csr & ~0x8040u);
    return csr;
}
static inline void nc_mxcsr_strict_leave(unsigned csr) { _mm_setcsr(csr); }
#else
static inline unsigned nc_mxcsr_strict_enter(void) { return 0; }
static inline void nc_mxcsr_strict_leave(unsigned csr) { (void)csr; }
#endif

// -----------------------------------------------------------------------------
// Strict IEEE-754 scalar math helpers (identical to src/nemochonk_cuda.cu)
// -----------------------------------------------------------------------------
static inline float nc_e8m0_half_f32(uint8_t e) {
    union { uint32_t u; float f; } v;
    if (e == 0u)        v.u = 0x00200000u; // 2^-128
    else if (e == 1u)   v.u = 0x00400000u; // 2^-127
    else if (e == 255u) v.u = 0x7F800000u; // +inf (matches quants.c g_e8m0_half[255])
    else                v.u = ((uint32_t)(e - 1u)) << 23;
    return v.f;
}

static inline float nc_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp_b = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    union { uint32_t u; float f; } v;
    if (exp_b == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp_b--; }
        exp_b++;
        mant &= ~0x0400u;
        v.u = sign | ((exp_b + (127u - 15u)) << 23) | (mant << 13);
        return v.f;
    }
    if (exp_b == 31u) {
        v.u = mant ? (sign | 0x7FC00000u | (mant << 13)) : (sign | 0x7F800000u);
        return v.f;
    }
    v.u = sign | ((exp_b + (127u - 15u)) << 23) | (mant << 13);
    return v.f;
}

static inline float nc_silu_val(float x) {
    return x / (1.0f + p_expf(-x));
}

static inline float nc_sigmoid_val(float x) {
    return 1.0f / (1.0f + p_expf(-x));
}

static inline float nc_softplus_val(float x) {
    if (x > 20.0f) return x;
    double e = pm_exp_d((double)x);
    double y = 1.0 + e;
    union { double d; uint64_t u; } vb = { .d = y };
    int k = (int)((vb.u >> 52) & 0x7FFu) - 1023;
    vb.u = (vb.u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m = vb.d;
    if (m > 1.4142135623730951) { m *= 0.5; k++; }
    double f = (m - 1.0) / (m + 1.0);
    double f2 = f * f;
    double p = 2.0 / 15.0;
    p = p * f2 + 2.0 / 13.0;
    p = p * f2 + 2.0 / 11.0;
    p = p * f2 + 2.0 / 9.0;
    p = p * f2 + 2.0 / 7.0;
    p = p * f2 + 2.0 / 5.0;
    p = p * f2 + 2.0 / 3.0;
    p = p * f2 + 2.0;
    const double ln2 = 6.93147180559945309417e-01;
    return (float)((double)k * ln2 + f * p);
}

static inline float nc_clamped_relu2_scalar(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float t = p_tanhf(x * 0.0625f);
    float c = 16.0f * t;
    return c > 0.0f ? (c * c) : 0.0f;
}

static inline int8_t nc_round_i8_host(float v) {
    float a = fabsf(v);
    int iv = (int)(a + 0.5f);
    if ((float)iv - a > 0.5f) iv--;
    if (iv > 127) iv = 127;
    return (int8_t)(v < 0.0f ? -iv : iv);
}

void nc_quantize_q8_cpu(const float *x, nc_q8_block *out, int n_cols, int n_rows) {
    int n_blocks = n_cols >> 5;
    int total = n_rows * n_blocks;
    for (int idx = 0; idx < total; idx++) {
        const float *xp = x + (size_t)idx * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabsf(xp[j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        int32_t sq = 0;
        for (int j = 0; j < 32; j++) {
            int8_t q = nc_round_i8_host(xp[j] * id);
            out[idx].qs[j] = q;
            sq += (int32_t)q;
        }
        out[idx].d = d;
        out[idx].sum_q = sq;
    }
}

// Exact 8-lane reduction matching CUDA __shfl_down_sync(..., 4, 8), (..., 2, 8), (..., 1, 8)
static inline float nc_reduce8_f32(const float acc[8]) {
    float s0 = acc[0] + acc[4];
    float s1 = acc[1] + acc[5];
    float s2 = acc[2] + acc[6];
    float s3 = acc[3] + acc[7];
    float t0 = s0 + s2;
    float t1 = s1 + s3;
    return t0 + t1;
}

// -----------------------------------------------------------------------------
// Native MXFP4 x Canonical-Q8 Dot-Product Kernels:
// 1. Portable C reference
// 2. AVX-512 VNNI (vpshufb + vpdpbusd) and AVX2 (vpshufb + vpmaddubsw)
// Guaranteed 0-ULP bit-identical to each other and to sm_120 CUDA.
// -----------------------------------------------------------------------------
static const uint8_t g_nc_e2m1_u8[16] = {
    12, 13, 14, 15, 16, 18, 20, 24,
    12, 11, 10,  9,  8,  6,  4,  0
};

static void nc_mxfp4_matvec_q8_ref(const uint8_t *W, const nc_q8_block *xq,
                                   float *y, int n_in, int n_out, bool apply_act) {
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    for (int row_i = 0; row_i < n_out; row_i++) {
        const uint8_t *wrow = W + (size_t)row_i * row_bytes;
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *wb = wrow + (size_t)b * 17u;
            const uint8_t *qs = wb + 1;
            const nc_q8_block *xb = &xq[b];
            int32_t ib = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qs[j];
                ib += (int32_t)g_nc_e2m1_u8[byte & 0xFu] * (int32_t)xb->qs[j];
                ib += (int32_t)g_nc_e2m1_u8[byte >> 4]   * (int32_t)xb->qs[j + 16];
            }
            ib -= 12 * xb->sum_q;
            float sc = nc_e8m0_half_f32(wb[0]) * xb->d;
            int l = b & 7;
            acc[l] = acc[l] + ((float)ib * sc);
        }
        float val = nc_reduce8_f32(acc);
        y[row_i] = apply_act ? nc_clamped_relu2_scalar(val) : val;
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
static inline __m128i nc_hsum4x4_epi32(__m512i p16) {
    __m128i sa = _mm512_castsi512_si128(p16);
    __m128i sb = _mm512_extracti32x4_epi32(p16, 1);
    __m128i sc = _mm512_extracti32x4_epi32(p16, 2);
    __m128i sd = _mm512_extracti32x4_epi32(p16, 3);
    __m128i ab = _mm_hadd_epi32(sa, sb);
    __m128i cd = _mm_hadd_epi32(sc, sd);
    return _mm_hadd_epi32(ab, cd);
}

static void nc_mxfp4_matvec_q8_simd(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
    unsigned csr = nc_mxcsr_strict_enter();
    const int n_blocks = n_in >> 5;
    const size_t row_bytes = (size_t)n_blocks * 17u;
    const __m128i tbl128 = _mm_loadu_si128((const __m128i *)g_nc_e2m1_u8);
    const __m512i tbl512 = _mm512_broadcast_i32x4(tbl128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);

    int row_i = 0;
    // Process 4 rows simultaneously when n_blocks >= 8, reusing preloaded xq ZMM vectors
    for (; n_blocks >= 8 && row_i + 4 <= n_out; row_i += 4) {
        const uint8_t *wr0 = W + (size_t)(row_i + 0) * row_bytes;
        const uint8_t *wr1 = W + (size_t)(row_i + 1) * row_bytes;
        const uint8_t *wr2 = W + (size_t)(row_i + 2) * row_bytes;
        const uint8_t *wr3 = W + (size_t)(row_i + 3) * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        int b = 0;
        for (; b + 8 <= n_blocks; b += 8) {
            __m128i xl_a0 = _mm_loadu_si128((const __m128i *)xq[b + 0].qs);
            __m128i xl_a1 = _mm_loadu_si128((const __m128i *)xq[b + 1].qs);
            __m128i xl_a2 = _mm_loadu_si128((const __m128i *)xq[b + 2].qs);
            __m128i xl_a3 = _mm_loadu_si128((const __m128i *)xq[b + 3].qs);
            __m512i xlo_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xl_a0), xl_a1, 1), xl_a2, 2), xl_a3, 3);

            __m128i xh_a0 = _mm_loadu_si128((const __m128i *)(xq[b + 0].qs + 16));
            __m128i xh_a1 = _mm_loadu_si128((const __m128i *)(xq[b + 1].qs + 16));
            __m128i xh_a2 = _mm_loadu_si128((const __m128i *)(xq[b + 2].qs + 16));
            __m128i xh_a3 = _mm_loadu_si128((const __m128i *)(xq[b + 3].qs + 16));
            __m512i xhi_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xh_a0), xh_a1, 1), xh_a2, 2), xh_a3, 3);

            __m128i xl_b0 = _mm_loadu_si128((const __m128i *)xq[b + 4].qs);
            __m128i xl_b1 = _mm_loadu_si128((const __m128i *)xq[b + 5].qs);
            __m128i xl_b2 = _mm_loadu_si128((const __m128i *)xq[b + 6].qs);
            __m128i xl_b3 = _mm_loadu_si128((const __m128i *)xq[b + 7].qs);
            __m512i xlo_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xl_b0), xl_b1, 1), xl_b2, 2), xl_b3, 3);

            __m128i xh_b0 = _mm_loadu_si128((const __m128i *)(xq[b + 4].qs + 16));
            __m128i xh_b1 = _mm_loadu_si128((const __m128i *)(xq[b + 5].qs + 16));
            __m128i xh_b2 = _mm_loadu_si128((const __m128i *)(xq[b + 6].qs + 16));
            __m128i xh_b3 = _mm_loadu_si128((const __m128i *)(xq[b + 7].qs + 16));
            __m512i xhi_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xh_b0), xh_b1, 1), xh_b2, 2), xh_b3, 3);

            __m128i bias_a = _mm_setr_epi32(12 * xq[b + 0].sum_q, 12 * xq[b + 1].sum_q,
                                            12 * xq[b + 2].sum_q, 12 * xq[b + 3].sum_q);
            __m128i bias_b = _mm_setr_epi32(12 * xq[b + 4].sum_q, 12 * xq[b + 5].sum_q,
                                            12 * xq[b + 6].sum_q, 12 * xq[b + 7].sum_q);
            __m256 xd8 = _mm256_setr_ps(xq[b + 0].d, xq[b + 1].d, xq[b + 2].d, xq[b + 3].d,
                                        xq[b + 4].d, xq[b + 5].d, xq[b + 6].d, xq[b + 7].d);

            const uint8_t *wrs[4] = { wr0, wr1, wr2, wr3 };
            __m256 *accs[4] = { &acc0, &acc1, &acc2, &acc3 };
            for (int r = 0; r < 4; r++) {
                const uint8_t *wb = wrs[r] + (size_t)b * 17u;
                __m128i qa0 = _mm_loadu_si128((const __m128i *)(wb + 0 * 17 + 1));
                __m128i qa1 = _mm_loadu_si128((const __m128i *)(wb + 1 * 17 + 1));
                __m128i qa2 = _mm_loadu_si128((const __m128i *)(wb + 2 * 17 + 1));
                __m128i qa3 = _mm_loadu_si128((const __m128i *)(wb + 3 * 17 + 1));
                __m512i qa = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(qa0), qa1, 1), qa2, 2), qa3, 3);
                __m512i pa = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qa, m0f512)), xlo_a);
                pa = _mm512_dpbusd_epi32(pa, _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qa, 4), m0f512)), xhi_a);
                __m128i ia = _mm_sub_epi32(nc_hsum4x4_epi32(pa), bias_a);

                __m128i qb0 = _mm_loadu_si128((const __m128i *)(wb + 4 * 17 + 1));
                __m128i qb1 = _mm_loadu_si128((const __m128i *)(wb + 5 * 17 + 1));
                __m128i qb2 = _mm_loadu_si128((const __m128i *)(wb + 6 * 17 + 1));
                __m128i qb3 = _mm_loadu_si128((const __m128i *)(wb + 7 * 17 + 1));
                __m512i qb = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(qb0), qb1, 1), qb2, 2), qb3, 3);
                __m512i pb = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qb, m0f512)), xlo_b);
                pb = _mm512_dpbusd_epi32(pb, _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qb, 4), m0f512)), xhi_b);
                __m128i ib = _mm_sub_epi32(nc_hsum4x4_epi32(pb), bias_b);

                __m256 f8 = _mm256_cvtepi32_ps(_mm256_set_m128i(ib, ia));
                __m256 ws8 = _mm256_setr_ps(
                    nc_e8m0_half_f32(wb[0 * 17]), nc_e8m0_half_f32(wb[1 * 17]),
                    nc_e8m0_half_f32(wb[2 * 17]), nc_e8m0_half_f32(wb[3 * 17]),
                    nc_e8m0_half_f32(wb[4 * 17]), nc_e8m0_half_f32(wb[5 * 17]),
                    nc_e8m0_half_f32(wb[6 * 17]), nc_e8m0_half_f32(wb[7 * 17]));
                __m256 sc8 = _mm256_mul_ps(ws8, xd8);
                *accs[r] = _mm256_add_ps(*accs[r], _mm256_mul_ps(f8, sc8));
            }
        }

        float lanes[4][8];
        _mm256_storeu_ps(lanes[0], acc0);
        _mm256_storeu_ps(lanes[1], acc1);
        _mm256_storeu_ps(lanes[2], acc2);
        _mm256_storeu_ps(lanes[3], acc3);

        for (int b_rem = b; b_rem < n_blocks; b_rem++) {
            const nc_q8_block *xb = &xq[b_rem];
            const uint8_t *wrs[4] = { wr0, wr1, wr2, wr3 };
            int l = b_rem & 7;
            for (int r = 0; r < 4; r++) {
                const uint8_t *wb = wrs[r] + (size_t)b_rem * 17u;
                __m128i q = _mm_loadu_si128((const __m128i *)(wb + 1));
                __m128i m0f = _mm_set1_epi8(0x0F);
                __m128i p4 = _mm_dpbusd_epi32(_mm_setzero_si128(),
                                              _mm_shuffle_epi8(tbl128, _mm_and_si128(q, m0f)),
                                              _mm_loadu_si128((const __m128i *)xb->qs));
                p4 = _mm_dpbusd_epi32(p4, _mm_shuffle_epi8(tbl128, _mm_and_si128(_mm_srli_epi16(q, 4), m0f)),
                                      _mm_loadu_si128((const __m128i *)(xb->qs + 16)));
                p4 = _mm_hadd_epi32(p4, p4);
                p4 = _mm_hadd_epi32(p4, p4);
                int32_t ib = _mm_cvtsi128_si32(p4) - 12 * xb->sum_q;
                float sc = nc_e8m0_half_f32(wb[0]) * xb->d;
                lanes[r][l] = lanes[r][l] + ((float)ib * sc);
            }
        }

        for (int r = 0; r < 4; r++) {
            float val = nc_reduce8_f32(lanes[r]);
            y[row_i + r] = apply_act ? nc_clamped_relu2_scalar(val) : val;
        }
    }

    if (row_i < n_out) {
        nc_mxfp4_matvec_q8_ref(W + (size_t)row_i * row_bytes, xq, y + row_i,
                               n_in, n_out - row_i, apply_act);
    }
    nc_mxcsr_strict_leave(csr);
}
#elif defined(__AVX2__)
static void nc_mxfp4_matvec_q8_simd(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
    unsigned csr = nc_mxcsr_strict_enter();
    const int n_blocks = n_in >> 5;
    const size_t row_bytes = (size_t)n_blocks * 17u;
    const __m128i tbl = _mm_loadu_si128((const __m128i *)g_nc_e2m1_u8);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);

    for (int row_i = 0; row_i < n_out; row_i++) {
        const uint8_t *wrow = W + (size_t)row_i * row_bytes;
        float lanes[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *wb = wrow + (size_t)b * 17u;
            const nc_q8_block *xb = &xq[b];
            __m128i q    = _mm_loadu_si128((const __m128i *)(wb + 1));
            __m128i u_lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m0f));
            __m128i u_hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
            __m128i x_lo = _mm_loadu_si128((const __m128i *)(xb->qs));
            __m128i x_hi = _mm_loadu_si128((const __m128i *)(xb->qs + 16));
            __m128i p16_lo = _mm_maddubs_epi16(u_lo, x_lo);
            __m128i p16_hi = _mm_maddubs_epi16(u_hi, x_hi);
            // Max element of p16_lo + p16_hi is 4 * 24 * 127 = 12,192 < 32,767 (exact in int16!)
            __m128i p32 = _mm_madd_epi16(_mm_add_epi16(p16_lo, p16_hi), ones16);
            p32 = _mm_hadd_epi32(p32, p32);
            p32 = _mm_hadd_epi32(p32, p32);
            int32_t ib = _mm_cvtsi128_si32(p32) - 12 * xb->sum_q;
            float sc = nc_e8m0_half_f32(wb[0]) * xb->d;
            int l = b & 7;
            lanes[l] = lanes[l] + ((float)ib * sc);
        }
        float val = nc_reduce8_f32(lanes);
        y[row_i] = apply_act ? nc_clamped_relu2_scalar(val) : val;
    }
    nc_mxcsr_strict_leave(csr);
}
#else
static void nc_mxfp4_matvec_q8_simd(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
    nc_mxfp4_matvec_q8_ref(W, xq, y, n_in, n_out, apply_act);
}
#endif

// Multi-token L2-tiled MXFP4 x Canonical-Q8 dispatch for warm experts shared
// across 2..256 tokens (prefill chunks & W=4 MTP verify): streams each 16-row
// tile of W (<= 34.8 KiB, 100% resident in private L2 cache) from DDR5 ONCE
// while reusing unpacked MXFP4 weights in AVX-512 registers across 4 token
// columns at a time at 0-ULP bit-for-bit identity.
static void nc_mxfp4_matmm_q8_simd(const uint8_t *W, const nc_q8_block *const *xq_cols,
                                   float *const *y_cols, int n_cols,
                                   int n_in, int n_out, bool apply_act) {
    if (n_cols <= 1) {
        if (n_cols == 1) nc_mxfp4_matvec_q8_simd(W, xq_cols[0], y_cols[0], n_in, n_out, apply_act);
        return;
    }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
    const int n_blocks = n_in >> 5;
    if (n_blocks < 8) {
        for (int c = 0; c < n_cols; c++)
            nc_mxfp4_matvec_q8_simd(W, xq_cols[c], y_cols[c], n_in, n_out, apply_act);
        return;
    }
    unsigned csr = nc_mxcsr_strict_enter();
    const size_t row_bytes = (size_t)n_blocks * 17u;
    const __m128i tbl128 = _mm_loadu_si128((const __m128i *)g_nc_e2m1_u8);
    const __m512i tbl512 = _mm512_broadcast_i32x4(tbl128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);

    for (int r0 = 0; r0 < n_out; r0 += 16) {
        int r1 = (r0 + 16 < n_out) ? (r0 + 16) : n_out;
        for (int c0 = 0; c0 < n_cols; c0 += 4) {
            int nc = (n_cols - c0) < 4 ? (n_cols - c0) : 4;
            const nc_q8_block *xqs[4] = {
                xq_cols[c0],
                nc >= 2 ? xq_cols[c0 + 1] : xq_cols[c0],
                nc >= 3 ? xq_cols[c0 + 2] : xq_cols[c0],
                nc >= 4 ? xq_cols[c0 + 3] : xq_cols[c0]
            };
            for (int row_i = r0; row_i < r1; row_i++) {
                const uint8_t *wrow = W + (size_t)row_i * row_bytes;
                __m256 accs[4] = {
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps()
                };
                int b = 0;
                for (; b + 8 <= n_blocks; b += 8) {
                    const uint8_t *wb = wrow + (size_t)b * 17u;
                    __m128i qa0 = _mm_loadu_si128((const __m128i *)(wb + 0 * 17 + 1));
                    __m128i qa1 = _mm_loadu_si128((const __m128i *)(wb + 1 * 17 + 1));
                    __m128i qa2 = _mm_loadu_si128((const __m128i *)(wb + 2 * 17 + 1));
                    __m128i qa3 = _mm_loadu_si128((const __m128i *)(wb + 3 * 17 + 1));
                    __m512i qa = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(qa0), qa1, 1), qa2, 2), qa3, 3);
                    __m512i u_lo_a = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qa, m0f512));
                    __m512i u_hi_a = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qa, 4), m0f512));

                    __m128i qb0 = _mm_loadu_si128((const __m128i *)(wb + 4 * 17 + 1));
                    __m128i qb1 = _mm_loadu_si128((const __m128i *)(wb + 5 * 17 + 1));
                    __m128i qb2 = _mm_loadu_si128((const __m128i *)(wb + 6 * 17 + 1));
                    __m128i qb3 = _mm_loadu_si128((const __m128i *)(wb + 7 * 17 + 1));
                    __m512i qb = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(qb0), qb1, 1), qb2, 2), qb3, 3);
                    __m512i u_lo_b = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qb, m0f512));
                    __m512i u_hi_b = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qb, 4), m0f512));

                    __m256 ws8 = _mm256_setr_ps(
                        nc_e8m0_half_f32(wb[0 * 17]), nc_e8m0_half_f32(wb[1 * 17]),
                        nc_e8m0_half_f32(wb[2 * 17]), nc_e8m0_half_f32(wb[3 * 17]),
                        nc_e8m0_half_f32(wb[4 * 17]), nc_e8m0_half_f32(wb[5 * 17]),
                        nc_e8m0_half_f32(wb[6 * 17]), nc_e8m0_half_f32(wb[7 * 17]));

                    for (int k = 0; k < nc; k++) {
                        const nc_q8_block *xq = xqs[k];
                        __m128i xl_a0 = _mm_loadu_si128((const __m128i *)xq[b + 0].qs);
                        __m128i xl_a1 = _mm_loadu_si128((const __m128i *)xq[b + 1].qs);
                        __m128i xl_a2 = _mm_loadu_si128((const __m128i *)xq[b + 2].qs);
                        __m128i xl_a3 = _mm_loadu_si128((const __m128i *)xq[b + 3].qs);
                        __m512i xlo_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xl_a0), xl_a1, 1), xl_a2, 2), xl_a3, 3);

                        __m128i xh_a0 = _mm_loadu_si128((const __m128i *)(xq[b + 0].qs + 16));
                        __m128i xh_a1 = _mm_loadu_si128((const __m128i *)(xq[b + 1].qs + 16));
                        __m128i xh_a2 = _mm_loadu_si128((const __m128i *)(xq[b + 2].qs + 16));
                        __m128i xh_a3 = _mm_loadu_si128((const __m128i *)(xq[b + 3].qs + 16));
                        __m512i xhi_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xh_a0), xh_a1, 1), xh_a2, 2), xh_a3, 3);

                        __m512i pa = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u_lo_a, xlo_a);
                        pa = _mm512_dpbusd_epi32(pa, u_hi_a, xhi_a);
                        __m128i bias_a = _mm_setr_epi32(12 * xq[b + 0].sum_q, 12 * xq[b + 1].sum_q,
                                                        12 * xq[b + 2].sum_q, 12 * xq[b + 3].sum_q);
                        __m128i ia = _mm_sub_epi32(nc_hsum4x4_epi32(pa), bias_a);

                        __m128i xl_b0 = _mm_loadu_si128((const __m128i *)xq[b + 4].qs);
                        __m128i xl_b1 = _mm_loadu_si128((const __m128i *)xq[b + 5].qs);
                        __m128i xl_b2 = _mm_loadu_si128((const __m128i *)xq[b + 6].qs);
                        __m128i xl_b3 = _mm_loadu_si128((const __m128i *)xq[b + 7].qs);
                        __m512i xlo_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xl_b0), xl_b1, 1), xl_b2, 2), xl_b3, 3);

                        __m128i xh_b0 = _mm_loadu_si128((const __m128i *)(xq[b + 4].qs + 16));
                        __m128i xh_b1 = _mm_loadu_si128((const __m128i *)(xq[b + 5].qs + 16));
                        __m128i xh_b2 = _mm_loadu_si128((const __m128i *)(xq[b + 6].qs + 16));
                        __m128i xh_b3 = _mm_loadu_si128((const __m128i *)(xq[b + 7].qs + 16));
                        __m512i xhi_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xh_b0), xh_b1, 1), xh_b2, 2), xh_b3, 3);

                        __m512i pb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u_lo_b, xlo_b);
                        pb = _mm512_dpbusd_epi32(pb, u_hi_b, xhi_b);
                        __m128i bias_b = _mm_setr_epi32(12 * xq[b + 4].sum_q, 12 * xq[b + 5].sum_q,
                                                        12 * xq[b + 6].sum_q, 12 * xq[b + 7].sum_q);
                        __m128i ib = _mm_sub_epi32(nc_hsum4x4_epi32(pb), bias_b);

                        __m256 f8 = _mm256_cvtepi32_ps(_mm256_set_m128i(ib, ia));
                        __m256 xd8 = _mm256_setr_ps(xq[b + 0].d, xq[b + 1].d, xq[b + 2].d, xq[b + 3].d,
                                                    xq[b + 4].d, xq[b + 5].d, xq[b + 6].d, xq[b + 7].d);
                        accs[k] = _mm256_add_ps(accs[k], _mm256_mul_ps(f8, _mm256_mul_ps(ws8, xd8)));
                    }
                }

                float lanes[4][8];
                for (int k = 0; k < nc; k++) _mm256_storeu_ps(lanes[k], accs[k]);
                for (int b_rem = b; b_rem < n_blocks; b_rem++) {
                    const uint8_t *wb = wrow + (size_t)b_rem * 17u;
                    __m128i q = _mm_loadu_si128((const __m128i *)(wb + 1));
                    __m128i m0f = _mm_set1_epi8(0x0F);
                    __m128i ul = _mm_shuffle_epi8(tbl128, _mm_and_si128(q, m0f));
                    __m128i uh = _mm_shuffle_epi8(tbl128, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
                    float ws = nc_e8m0_half_f32(wb[0]);
                    int l = b_rem & 7;
                    for (int k = 0; k < nc; k++) {
                        const nc_q8_block *xb = &xqs[k][b_rem];
                        __m128i p4 = _mm_dpbusd_epi32(_mm_setzero_si128(), ul, _mm_loadu_si128((const __m128i *)xb->qs));
                        p4 = _mm_dpbusd_epi32(p4, uh, _mm_loadu_si128((const __m128i *)(xb->qs + 16)));
                        p4 = _mm_hadd_epi32(p4, p4);
                        p4 = _mm_hadd_epi32(p4, p4);
                        int32_t ib = _mm_cvtsi128_si32(p4) - 12 * xb->sum_q;
                        lanes[k][l] = lanes[k][l] + ((float)ib * (ws * xb->d));
                    }
                }
                for (int k = 0; k < nc; k++) {
                    float val = nc_reduce8_f32(lanes[k]);
                    y_cols[c0 + k][row_i] = apply_act ? nc_clamped_relu2_scalar(val) : val;
                }
            }
        }
    }
    nc_mxcsr_strict_leave(csr);
#else
    size_t row_bytes = (size_t)(n_in >> 5) * 17u;
    for (int r0 = 0; r0 < n_out; r0 += 8) {
        int rn = (n_out - r0) < 8 ? (n_out - r0) : 8;
        const uint8_t *wstrip = W + (size_t)r0 * row_bytes;
        for (int c = 0; c < n_cols; c++) {
            nc_mxfp4_matvec_q8_simd(wstrip, xq_cols[c], y_cols[c] + r0, n_in, rn, apply_act);
        }
    }
#endif
}

void nc_mxfp4_expert_ref_cpu(const void *w1_mxfp4, const void *w2_mxfp4,
                             const nc_q8_block *zq, float *out_lat,
                             int moe_latent, int n_ff_exp) {
    float *h = malloc(sizeof(float) * (size_t)n_ff_exp);
    nc_q8_block *hq = malloc(sizeof(nc_q8_block) * (size_t)(n_ff_exp >> 5));
    if (!h || !hq) { free(h); free(hq); return; }
    nc_mxfp4_matvec_q8_ref((const uint8_t *)w1_mxfp4, zq, h, moe_latent, n_ff_exp, true);
    nc_quantize_q8_cpu(h, hq, n_ff_exp, 1);
    nc_mxfp4_matvec_q8_ref((const uint8_t *)w2_mxfp4, hq, out_lat, n_ff_exp, moe_latent, false);
    free(hq);
    free(h);
}

void nc_mxfp4_expert_simd_cpu(const void *w1_mxfp4, const void *w2_mxfp4,
                              const nc_q8_block *zq, float *out_lat,
                              int moe_latent, int n_ff_exp) {
    float *h = malloc(sizeof(float) * (size_t)n_ff_exp);
    nc_q8_block *hq = malloc(sizeof(nc_q8_block) * (size_t)(n_ff_exp >> 5));
    if (!h || !hq) { free(h); free(hq); return; }
    nc_mxfp4_matvec_q8_simd((const uint8_t *)w1_mxfp4, zq, h, moe_latent, n_ff_exp, true);
    nc_quantize_q8_cpu(h, hq, n_ff_exp, 1);
    nc_mxfp4_matvec_q8_simd((const uint8_t *)w2_mxfp4, hq, out_lat, n_ff_exp, moe_latent, false);
    free(hq);
    free(h);
}

// -----------------------------------------------------------------------------
// Depth-3 Gated DeltaProduct (GDP) C Reference & Chunkwise WY Prefill
// -----------------------------------------------------------------------------
void nc_gdp_step_ref_cpu(const float *q, const float *k, const float *v,
                         const float *decay, const float *beta,
                         const float *gate_raw, const uint16_t *ssm_norm_bf16,
                         float *S_state, float *gdp_out, float rms_eps,
                         int H, int K_qk, int V_dim, int T, bool reset_state) {
    if (reset_state) {
        memset(S_state, 0, sizeof(float) * (size_t)H * (size_t)V_dim * (size_t)K_qk);
    }
    int ck = K_qk >> 5;
    for (int h = 0; h < H; h++) {
        float *Sh = S_state + (size_t)h * (size_t)V_dim * (size_t)K_qk;
        for (int t = 0; t < T; t++) {
            float dec = decay[(size_t)t * (size_t)H + (size_t)h];
            for (int i = 0; i < V_dim * K_qk; i++) Sh[i] = Sh[i] * dec;

            for (int u = 0; u < 3; u++) {
                const float *ku = k + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
                const float *vu = v + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
                float bet = beta[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h];
                for (int uv = 0; uv < V_dim; uv++) {
                    float *srow = Sh + (size_t)uv * (size_t)K_qk;
                    // Match 32-lane warp reduction tree used by sm_120 kernel
                    float lane_sum[32];
                    for (int l = 0; l < 32; l++) {
                        float ps = 0.0f;
                        for (int c = 0; c < ck; c++) ps = ps + (srow[c * 32 + l] * ku[c * 32 + l]);
                        lane_sum[l] = ps;
                    }
                    for (int off = 16; off > 0; off >>= 1)
                        for (int l = 0; l < off; l++)
                            lane_sum[l] = lane_sum[l] + lane_sum[l + off];
                    float proj = lane_sum[0];
                    float err = (vu[uv] - proj) * bet;
                    for (int col = 0; col < K_qk; col++)
                        srow[col] = srow[col] + (err * ku[col]);
                }
            }

            const float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
            const float *gh = gate_raw + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
            float oz[64];
            double ss = 0.0;
            for (int uv = 0; uv < V_dim; uv++) {
                const float *srow = Sh + (size_t)uv * (size_t)K_qk;
                float lane_sum[32];
                for (int l = 0; l < 32; l++) {
                    float ps = 0.0f;
                    for (int c = 0; c < ck; c++) ps = ps + (srow[c * 32 + l] * qh[c * 32 + l]);
                    lane_sum[l] = ps;
                }
                for (int off = 16; off > 0; off >>= 1)
                    for (int l = 0; l < off; l++)
                        lane_sum[l] = lane_sum[l] + lane_sum[l + off];
                float val = lane_sum[0] * nc_silu_val(gh[uv]);
                oz[uv] = val;
                ss += (double)val * (double)val;
            }
            float inv_rms = 1.0f / sqrtf((float)(ss / (double)V_dim) + rms_eps);
            float *odst = gdp_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
            const uint16_t *nw = ssm_norm_bf16 + h * V_dim;
            for (int uv = 0; uv < V_dim; uv++) {
                odst[uv] = (oz[uv] * inv_rms) * bf16_to_f32(nw[uv]);
            }
        }
    }
}

// Chunkwise WY prefill representation for Depth-3 Gated DeltaProduct:
// Expands each token t into 3 virtual substeps (3t + u, u=0..2) with step decay
// gamma_{3t} = decay_t and gamma_{3t+1} = gamma_{3t+2} = 1, solves the chunk
// unit-lower-triangular WY system (I + L) U = diag(beta)(V - diag(Pi) K S_init^T),
// reads out o_t at m = 3t + 2, and updates S_next in one chunk matrix product.
void nc_gdp_chunkwise_wy_cpu(const float *q, const float *k, const float *v,
                             const float *decay, const float *beta,
                             const float *gate_raw, const uint16_t *ssm_norm_bf16,
                             float *S_state, float *gdp_out, float rms_eps,
                             int H, int K_qk, int V_dim, int T,
                             int chunk_substeps, bool reset_state) {
    if (reset_state) {
        memset(S_state, 0, sizeof(float) * (size_t)H * (size_t)V_dim * (size_t)K_qk);
    }
    if (chunk_substeps < 3) chunk_substeps = 12;
    chunk_substeps = (chunk_substeps / 3) * 3; // align to whole 3-Householder tokens
    if (chunk_substeps > 96) chunk_substeps = 96;

    const int tok_per_chunk = chunk_substeps / 3;
    float gam[96], bet_c[96];
    const float *kc[96], *vc[96];
    float L[96][96];
    float U[96][64];

    for (int h = 0; h < H; h++) {
        float *Sh = S_state + (size_t)h * (size_t)V_dim * (size_t)K_qk;
        for (int t0 = 0; t0 < T; t0 += tok_per_chunk) {
            int nt = (T - t0) < tok_per_chunk ? (T - t0) : tok_per_chunk;
            int M = nt * 3;
            for (int ti = 0; ti < nt; ti++) {
                int t = t0 + ti;
                gam[3 * ti + 0] = decay[(size_t)t * (size_t)H + (size_t)h];
                gam[3 * ti + 1] = 1.0f;
                gam[3 * ti + 2] = 1.0f;
                for (int u = 0; u < 3; u++) {
                    kc[3 * ti + u] = k + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
                    vc[3 * ti + u] = v + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
                    bet_c[3 * ti + u] = beta[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h];
                }
            }

            // Build strict lower-triangular WY coupling matrix L_{m, r} (m > r)
            for (int m = 0; m < M; m++) {
                for (int r = 0; r < M; r++) L[m][r] = 0.0f;
                double pi_rm = 1.0;
                for (int r = m - 1; r >= 0; r--) {
                    pi_rm *= (double)gam[r + 1];
                    double kk = 0.0;
                    for (int col = 0; col < K_qk; col++)
                        kk += (double)kc[r][col] * (double)kc[m][col];
                    L[m][r] = (float)((double)bet_c[m] * pi_rm * kk);
                }
            }

            // Right-hand side B_m = beta_m * (v_m - Pi_{0->m} (S_init @ k_m))
            // and forward-substitution solve of (I + L) U = B (WY factor solve)
            double pi_0m = 1.0;
            for (int m = 0; m < M; m++) {
                pi_0m *= (double)gam[m];
                for (int uv = 0; uv < V_dim; uv++) {
                    const float *srow = Sh + (size_t)uv * (size_t)K_qk;
                    double sk = 0.0;
                    for (int col = 0; col < K_qk; col++)
                        sk += (double)srow[col] * (double)kc[m][col];
                    double rhs = (double)bet_c[m] * ((double)vc[m][uv] - pi_0m * sk);
                    for (int r = 0; r < m; r++)
                        rhs -= (double)L[m][r] * (double)U[r][uv];
                    U[m][uv] = (float)rhs;
                }
            }

            // Readout o_t at m = 3*ti + 2 for each token in the chunk
            for (int ti = 0; ti < nt; ti++) {
                int t = t0 + ti;
                int m_end = 3 * ti + 2;
                const float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
                const float *gh = gate_raw + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;

                double pi_0_end = 1.0;
                for (int r = 0; r <= m_end; r++) pi_0_end *= (double)gam[r];

                double kq_scaled[96];
                double pi_tail = 1.0;
                for (int r = m_end; r >= 0; r--) {
                    if (r < m_end) pi_tail *= (double)gam[r + 1];
                    double kq = 0.0;
                    for (int col = 0; col < K_qk; col++)
                        kq += (double)kc[r][col] * (double)qh[col];
                    kq_scaled[r] = pi_tail * kq;
                }

                float oz[64];
                double ss = 0.0;
                for (int uv = 0; uv < V_dim; uv++) {
                    const float *srow = Sh + (size_t)uv * (size_t)K_qk;
                    double sq = 0.0;
                    for (int col = 0; col < K_qk; col++)
                        sq += (double)srow[col] * (double)qh[col];
                    double op = pi_0_end * sq;
                    for (int r = 0; r <= m_end; r++)
                        op += kq_scaled[r] * (double)U[r][uv];
                    float val = (float)op * nc_silu_val(gh[uv]);
                    oz[uv] = val;
                    ss += (double)val * (double)val;
                }
                float inv_rms = 1.0f / sqrtf((float)(ss / (double)V_dim) + rms_eps);
                float *odst = gdp_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
                const uint16_t *nw = ssm_norm_bf16 + h * V_dim;
                for (int uv = 0; uv < V_dim; uv++) {
                    odst[uv] = (oz[uv] * inv_rms) * bf16_to_f32(nw[uv]);
                }
            }

            // Advance chunk state S_init -> S_next in one outer-product sweep
            double pi_chunk = 1.0;
            for (int r = 0; r < M; r++) pi_chunk *= (double)gam[r];
            double pi_r_end[96];
            double pt = 1.0;
            for (int r = M - 1; r >= 0; r--) {
                if (r < M - 1) pt *= (double)gam[r + 1];
                pi_r_end[r] = pt;
            }
            for (int uv = 0; uv < V_dim; uv++) {
                float *srow = Sh + (size_t)uv * (size_t)K_qk;
                for (int col = 0; col < K_qk; col++) {
                    double acc = pi_chunk * (double)srow[col];
                    for (int r = 0; r < M; r++)
                        acc += (pi_r_end[r] * (double)U[r][uv]) * (double)kc[r][col];
                    srow[col] = (float)acc;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Direct CUDA unit-test wrappers for Milestone 3 parity gate
// -----------------------------------------------------------------------------
typedef struct {
    int32_t tok_idx;
    int32_t pick_k;
    int32_t slot;
    int32_t pad;
} nc_hot_task;

bool nc_test_mxfp4_expert_cuda(const void *w1_mxfp4, const void *w2_mxfp4,
                               const nc_q8_block *zq, float *out_lat,
                               int moe_latent, int n_ff_exp) {
    gpu_nc *g = gpu_nc_open();
    if (!g) return false;
    size_t w1_b = (size_t)n_ff_exp * (size_t)(moe_latent >> 5) * 17u;
    size_t w2_b = (size_t)moe_latent * (size_t)(n_ff_exp >> 5) * 17u;
    size_t zq_b = sizeof(nc_q8_block) * (size_t)(moe_latent >> 5);
    size_t hh_b = sizeof(float) * (size_t)n_ff_exp;
    size_t hq_b = sizeof(nc_q8_block) * (size_t)(n_ff_exp >> 5);
    size_t out_b = sizeof(float) * (size_t)moe_latent;
    nc_hot_task tk = { 0, 0, 0, 0 };

    uint64_t dw1 = 0, dw2 = 0, dzq = 0, dtk = 0, dhh = 0, dhq = 0, dout = 0;
    bool ok = gpu_nc_alloc(g, &dw1, w1_b) &&
              gpu_nc_alloc(g, &dw2, w2_b) &&
              gpu_nc_alloc(g, &dzq, zq_b) &&
              gpu_nc_alloc(g, &dtk, sizeof tk) &&
              gpu_nc_alloc(g, &dhh, hh_b) &&
              gpu_nc_alloc(g, &dhq, hq_b) &&
              gpu_nc_alloc(g, &dout, out_b);
    ok = ok && gpu_nc_htod(g, dw1, w1_mxfp4, w1_b)
            && gpu_nc_htod(g, dw2, w2_mxfp4, w2_b)
            && gpu_nc_htod(g, dzq, zq, zq_b)
            && gpu_nc_htod(g, dtk, &tk, sizeof tk);

    int n_tasks = 1, k_used = 1, n_rows_q = 1;
    void *a1[] = { &dw1, &dzq, &dtk, &dhh, &moe_latent, &n_ff_exp, &n_tasks };
    ok = ok && gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, (unsigned)((n_ff_exp + 31) / 32), 1, 1, 256, 1, 1, 0, 0, a1);

    int total_q_blks = n_ff_exp >> 5;
    void *a2[] = { &dhh, &dhq, &n_ff_exp, &n_rows_q };
    ok = ok && gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((total_q_blks + 63) / 64), 1, 1, 64, 1, 1, 0, 0, a2);

    void *a3[] = { &dw2, &dhq, &dtk, &dout, &n_ff_exp, &moe_latent, &k_used, &n_tasks };
    ok = ok && gpu_nc_launch(g, GPU_NC_K_MXFP4_W2, (unsigned)((moe_latent + 31) / 32), 1, 1, 256, 1, 1, 0, 0, a3);
    ok = ok && gpu_nc_sync(g) && gpu_nc_dtoh(g, out_lat, dout, out_b);

    gpu_nc_free_ptr(g, dout);
    gpu_nc_free_ptr(g, dhq);
    gpu_nc_free_ptr(g, dhh);
    gpu_nc_free_ptr(g, dtk);
    gpu_nc_free_ptr(g, dzq);
    gpu_nc_free_ptr(g, dw2);
    gpu_nc_free_ptr(g, dw1);
    gpu_nc_close(g);
    return ok;
}

bool nc_test_gdp_recur_cuda(const float *q, const float *k, const float *v,
                            const float *decay, const float *beta,
                            const float *gate_raw, const uint16_t *ssm_norm_bf16,
                            float *S_state, float *gdp_out, float rms_eps,
                            int H, int K_qk, int V_dim, int T, bool reset_state) {
    gpu_nc *g = gpu_nc_open();
    if (!g) return false;
    size_t qb = sizeof(float) * (size_t)T * (size_t)H * (size_t)K_qk;
    size_t kb = qb * 3u;
    size_t vb = sizeof(float) * (size_t)T * 3u * (size_t)H * (size_t)V_dim;
    size_t db = sizeof(float) * (size_t)T * (size_t)H;
    size_t bb = db * 3u;
    size_t gb = sizeof(float) * (size_t)T * (size_t)H * (size_t)V_dim;
    size_t nb = sizeof(uint16_t) * (size_t)H * (size_t)V_dim;
    size_t sb = sizeof(float) * (size_t)H * (size_t)V_dim * (size_t)K_qk;

    uint64_t dq = 0, dk = 0, dv = 0, ddec = 0, dbet = 0, dgat = 0, dnrm = 0, dS = 0, dout = 0;
    bool ok = gpu_nc_alloc(g, &dq, qb) && gpu_nc_alloc(g, &dk, kb) && gpu_nc_alloc(g, &dv, vb) &&
              gpu_nc_alloc(g, &ddec, db) && gpu_nc_alloc(g, &dbet, bb) && gpu_nc_alloc(g, &dgat, gb) &&
              gpu_nc_alloc(g, &dnrm, nb) && gpu_nc_alloc(g, &dS, sb) && gpu_nc_alloc(g, &dout, gb);
    ok = ok && gpu_nc_htod(g, dq, q, qb) && gpu_nc_htod(g, dk, k, kb) && gpu_nc_htod(g, dv, v, vb) &&
               gpu_nc_htod(g, ddec, decay, db) && gpu_nc_htod(g, dbet, beta, bb) &&
               gpu_nc_htod(g, dgat, gate_raw, gb) && gpu_nc_htod(g, dnrm, ssm_norm_bf16, nb) &&
               gpu_nc_htod(g, dS, S_state, sb);

    int rst = reset_state ? 1 : 0;
    uint64_t zero_stride = 0;
    int zero_i = 0;
    void *args[] = { &dq, &dk, &dv, &ddec, &dbet, &dgat, &dnrm, &dS,
                     &zero_stride, &zero_i, &zero_i, &dout,
                     &rms_eps, &H, &K_qk, &V_dim, &T, &rst };
    ok = ok && gpu_nc_launch(g, GPU_NC_K_GDP_RECUR, (unsigned)H, 1, 1, 32, 8, 1, 0, 0, args);
    ok = ok && gpu_nc_sync(g) && gpu_nc_dtoh(g, S_state, dS, sb) && gpu_nc_dtoh(g, gdp_out, dout, gb);

    gpu_nc_free_ptr(g, dout);
    gpu_nc_free_ptr(g, dS);
    gpu_nc_free_ptr(g, dnrm);
    gpu_nc_free_ptr(g, dgat);
    gpu_nc_free_ptr(g, dbet);
    gpu_nc_free_ptr(g, ddec);
    gpu_nc_free_ptr(g, dv);
    gpu_nc_free_ptr(g, dk);
    gpu_nc_free_ptr(g, dq);
    gpu_nc_close(g);
    return ok;
}

// -----------------------------------------------------------------------------
// Milestone 4: FP8 (E4M3FN) Group-128 Quantization & Deterministic Radix Top-K
// -----------------------------------------------------------------------------
float nc_fp8_group_scale_cpu(float amax) {
    float q = amax / 448.0f;
    uint32_t qb;
    memcpy(&qb, &q, 4);
    uint32_t sb = (qb + 0x007fffffu) & 0x7f800000u;
    float s;
    memcpy(&s, &sb, 4);
    return s;
}

float nc_e4m3fn_to_f32_cpu(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24;
    uint32_t em   = (uint32_t)(b & 0x7Fu);
    union { uint32_t u; float f; } v;
    if (em == 0u)    { v.u = sign; return v.f; }
    if (em == 0x7Fu) { v.u = sign | 0x7FC00000u; return v.f; }
    uint32_t e = em >> 3;
    uint32_t m = em & 7u;
    if (e == 0u) {
        int se = 1;
        while ((m & 8u) == 0u) { m <<= 1; se--; }
        uint32_t fexp  = (uint32_t)(se + 120);
        uint32_t fmant = (m & 7u) << 20;
        v.u = sign | (fexp << 23) | fmant;
        return v.f;
    }
    v.u = sign | ((e + 120u) << 23) | (m << 20);
    return v.f;
}

uint8_t nc_f32_to_e4m3fn_cpu(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint8_t  sign  = (uint8_t)((bits >> 24) & 0x80u);
    uint32_t abs_b = bits & 0x7FFFFFFFu;
    if (abs_b > 0x7F800000u)  return (uint8_t)(sign | 0x7Fu);
    if (abs_b >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu);

    int fexp = (int)((abs_b >> 23) & 0xFFu) - 127;
    if (fexp < -10) return sign;
    if (fexp < -6) {
        uint32_t fmant = (abs_b & 0x007FFFFFu) | 0x00800000u;
        int shift = 14 - fexp;
        uint32_t q    = fmant >> shift;
        uint32_t rem  = fmant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint8_t)(sign | (uint8_t)q);
    }
    uint32_t e8   = (uint32_t)(fexp + 7);
    uint32_t frac = abs_b & 0x007FFFFFu;
    uint32_t m8   = frac >> 20;
    uint32_t rem  = frac & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m8 & 1u))) {
        m8++;
        if (m8 == 8u) { m8 = 0u; e8++; }
    }
    uint32_t em = (e8 << 3) | m8;
    if (em > 0x7Eu) em = 0x7Eu;
    return (uint8_t)(sign | (uint8_t)em);
}

static inline uint32_t nc_float_to_ord_host(float x) {
    if (x == 0.0f) return 0x80000000u;
    uint32_t u;
    memcpy(&u, &x, 4);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

void nc_dsa_topk_select_cpu(const float *scores, int32_t *sel_out, int seq_len, int K_top) {
    if (seq_len <= K_top) {
        for (int s = 0; s < seq_len; s++) sel_out[s] = s;
        return;
    }
    uint32_t prefix = 0u, mask = 0u;
    int rem_k = K_top;
    for (int pass = 0; pass < 4; pass++) {
        int shift = 24 - 8 * pass;
        uint32_t hist[256];
        memset(hist, 0, sizeof hist);
        for (int s = 0; s < seq_len; s++) {
            uint32_t ord = nc_float_to_ord_host(scores[s]);
            if ((ord & mask) == prefix) hist[(ord >> shift) & 0xFFu]++;
        }
        uint32_t chosen = 0u;
        for (int b = 255; b >= 0; b--) {
            int cnt = (int)hist[b];
            if (cnt >= rem_k) { chosen = (uint32_t)b; break; }
            rem_k -= cnt;
        }
        prefix |= (chosen << shift);
        mask   |= (0xFFu << shift);
    }
    int ties_left = rem_k;
    int out_pos = 0;
    for (int s = 0; s < seq_len; s++) {
        uint32_t ord = nc_float_to_ord_host(scores[s]);
        if (ord > prefix) {
            sel_out[out_pos++] = s;
        } else if (ord == prefix && ties_left > 0) {
            sel_out[out_pos++] = s;
            ties_left--;
        }
    }
}

bool nc_test_dsa_topk_cuda(const float *scores, int32_t *sel_out, int seq_len, int K_top) {
    gpu_nc *g = gpu_nc_open();
    if (!g) return false;
    int n_out = seq_len < K_top ? seq_len : K_top;
    size_t sb = sizeof(float) * (size_t)seq_len;
    size_t kb = sizeof(int32_t) * (size_t)(n_out > 0 ? n_out : 1);
    uint64_t dsc = 0, dsel = 0;
    bool ok = gpu_nc_alloc(g, &dsc, sb) && gpu_nc_alloc(g, &dsel, kb) &&
              gpu_nc_htod(g, dsc, scores, sb);
    void *args[] = { &dsc, &dsel, &seq_len, &seq_len, &K_top };
    ok = ok && gpu_nc_launch(g, GPU_NC_K_DSA_TOPK, 1, 1, 1, 256, 1, 1, 0, 0, args) &&
               gpu_nc_sync(g) && gpu_nc_dtoh(g, sel_out, dsel, kb);
    gpu_nc_free_ptr(g, dsel);
    gpu_nc_free_ptr(g, dsc);
    gpu_nc_close(g);
    return ok;
}

// -----------------------------------------------------------------------------
// Full NemoChonk Model Runtime Structures
// -----------------------------------------------------------------------------
typedef struct {
    gguf_tensor *t;
    uint64_t     dptr; // offset-resolved CUdeviceptr inside d_weights_arena
} nc_wt;

typedef struct {
    char     mixer; // 'M' or '*'
    char     ffn;   // 0, '-', 'E'
    int      gdp_idx;
    int      mqa_idx;

    nc_wt    attn_norm;
    nc_wt    hc_attn_read;
    nc_wt    hc_attn_write;
    nc_wt    hc_attn_mix;

    // Mixer tensors
    nc_wt    attn_q;
    nc_wt    attn_k;
    nc_wt    attn_v;
    nc_wt    attn_gate;
    nc_wt    attn_output;
    nc_wt    ssm_conv1d;
    nc_wt    ssm_alpha;
    nc_wt    ssm_beta;
    nc_wt    ssm_a;
    nc_wt    ssm_dt;
    nc_wt    ssm_norm;

    // Indexer tensors (Milestone 4 Sparse-MQA)
    nc_wt    idx_q_norm_w;
    nc_wt    idx_q_norm_b;
    nc_wt    idx_k_norm_w;
    nc_wt    idx_k_norm_b;
    nc_wt    idx_wq_b;
    nc_wt    idx_wk;
    nc_wt    idx_proj;

    // FFN / Shortcut-MoE tensors
    nc_wt    ffn_norm;
    nc_wt    hc_ffn_read;
    nc_wt    hc_ffn_write;
    nc_wt    hc_ffn_mix;
    nc_wt    ffn_up;
    nc_wt    ffn_down;

    nc_wt    hc_moe_read;
    nc_wt    ffn_pre_exp_norm;
    nc_wt    ffn_gate_inp;
    nc_wt    exp_probs_b;
    nc_wt    ffn_latent_down;
    nc_wt    ffn_routed_norm;
    nc_wt    ffn_latent_up;
    nc_wt    ffn_up_shexp;
    nc_wt    ffn_down_shexp;

    gguf_tensor *exps_up_hot;
    gguf_tensor *exps_down_hot;
    gguf_tensor *exps_up_warm;
    gguf_tensor *exps_down_warm;
    gguf_tensor *exps_up_all;
    gguf_tensor *exps_down_all;

    uint64_t d_perm;     // uint16_t[E] on GPU
    uint64_t d_w1_hot;   // eff_hot[b] MXFP4 w1 slices on GPU
    uint64_t d_w2_hot;   // eff_hot[b] MXFP4 w2 slices on GPU
} nc_block;

typedef struct {
    nemochonk_shape s;
    nc_wt           tok_embd;
    nc_wt           output;
    nc_wt           output_norm;
    nc_wt           hc_head_read;
    nc_block        blks[NEMOCHONK_MAX_BLOCKS];

    int             n_ctx;
    int             n_batch;
    int             n_threads;
    int             cur_pos;
    bool            on_cuda;
    bool            last_ok;
    bool            dev_err;
    char            route_detail[128];

    // Warm DDR5 mlock tracking
    void           *locked_addr;
    size_t          locked_len;
    bool            warm_locked;

    // Lazy multi-row keep buffer [rows_cap][n_vocab]
    float          *rows;
    int             rows_cap;
    int             kept_n;

    // CUDA device arenas (5 total allocations -> zero fragmentation, exact teardown)
    gpu_nc         *gpu;
    uint64_t        d_weights_arena;
    uint64_t        d_hot_arena;
    uint64_t        d_gdp_arena;    // 5-slot GDP S_ring + conv_ring across n_gdp_blocks
    uint64_t        d_mqa_arena;    // MQA KV cache across n_mqa_blocks
    uint64_t        d_scratch_arena;

    // Sub-pointers inside d_gdp_arena (slot 0 committed in Milestone 3; 5 slots ready for Milestone 5)
    size_t          gdp_s_layer_bytes;
    size_t          gdp_conv_layer_bytes;
    uint64_t        d_gdp_s_base;
    uint64_t        d_gdp_conv_base;

    // Sub-pointers inside d_mqa_arena (Static 256K/1M FP8 E4M3FN Sparse-MQA + DSA Indexer arena)
    size_t          mqa_k_fp8_layer_bytes;
    size_t          mqa_v_fp8_layer_bytes;
    size_t          mqa_scales_layer_bytes;
    size_t          idx_k_fp8_layer_bytes;
    size_t          idx_k_scale_layer_bytes;
    uint64_t        d_mqa_k_fp8_base;
    uint64_t        d_mqa_v_fp8_base;
    uint64_t        d_mqa_scales_base;
    uint64_t        d_idx_k_fp8_base;
    uint64_t        d_idx_k_scale_base;

    // Sub-pointers inside d_scratch_arena (sized for max_chunk tokens)
    int             max_chunk;
    uint64_t        d_toks;
    uint64_t        d_H;
    uint64_t        d_x;
    uint64_t        d_short;
    uint64_t        d_delta;
    uint64_t        d_delta2;
    uint64_t        d_q;
    uint64_t        d_k;
    uint64_t        d_v;
    uint64_t        d_gate;
    uint64_t        d_alpha;
    uint64_t        d_beta;
    uint64_t        d_conv_out;
    uint64_t        d_qn;
    uint64_t        d_kn;
    uint64_t        d_vn;
    uint64_t        d_dec;
    uint64_t        d_bet;
    uint64_t        d_ff_mid;
    uint64_t        d_moe_logits;
    uint64_t        d_moe_z;
    uint64_t        d_moe_slots;
    uint64_t        d_moe_weights;
    uint64_t        d_moe_zq;
    uint64_t        d_hot_tasks;
    uint64_t        d_hot_h;
    uint64_t        d_hot_hq;
    uint64_t        d_exp_out;
    uint64_t        d_idx_k_raw;
    uint64_t        d_idx_k_ln;
    uint64_t        d_idx_u_ln;
    uint64_t        d_idx_q_raw;
    uint64_t        d_idx_w_raw;
    uint64_t        d_idx_q_e4m3;
    uint64_t        d_idx_w_sc;
    uint64_t        d_dsa_scores;
    uint64_t        d_sel_keys;
    uint64_t        d_logits;

    // Pinned host staging for GPU <-> CPU Shortcut-MoE handoff
    uint16_t       *h_slots;        bool p_slots;
    float          *h_weights;      bool p_weights;
    nc_q8_block    *h_zq;           bool p_zq;
    float          *h_exp_out;      bool p_exp_out;
    nc_hot_task    *h_hot_tasks;    bool p_hot_tasks;

    // Host fallback state & scratch (used when --gpu off or no sm_120 GPU)
    float          *cpu_gdp_s;
    float          *cpu_gdp_conv;
    uint8_t        *cpu_mqa_k_fp8;
    uint8_t        *cpu_mqa_v_fp8;
    float          *cpu_mqa_scales;
    uint8_t        *cpu_idx_k_fp8;
    float          *cpu_idx_k_scale;
    float          *cpu_H;
    float          *cpu_scratch;

    // Optional test tap for inspecting DSA Indexer scores & selected keys
    bool            tap_on;
    int             tap_mqa_idx;
    int             tap_pos;
    float          *tap_scores;
    int             tap_score_cap;
    int32_t        *tap_keys;
    int             tap_keys_cap;

    // Per-pick CPU worker scratch for AVX2/AVX-512 exps_warm
    float          *worker_h;       // [max_picks][n_ff_exp]
    nc_q8_block    *worker_hq;      // [max_picks][n_ff_exp / 32]
    void           *warm_picks_buf; // [max_picks] nc_warm_pick

    // Milestone 5A: 5-slot O(1) GDP recurrent rollback ring (1 committed + 4 verify slots)
    size_t          gdp_slot_bytes;
    int             gdp_live_slot;
    int             gdp_snap_slot;
    int             gdp_snap_pos;
    int             gdp_verify_pos;
    int             gdp_verify_n;
    int             gdp_row_slots[16];
    bool            in_verify;
    size_t          cpu_gdp_s_slot_elems;
    size_t          cpu_gdp_conv_slot_elems;

    // Milestone 5B: --pcie-frac dual-bus async PCIe 5.0 x8 streaming
    float           pcie_frac;
    size_t          w1_slice_bytes;
    size_t          w2_slice_bytes;
    uint64_t        d_pcie_w1;
    uint64_t        d_pcie_w2;
    uint64_t        d_pcie_tasks;
    uint8_t        *h_pcie_w1;      bool p_pcie_w1;
    uint8_t        *h_pcie_w2;      bool p_pcie_w2;
    nc_hot_task    *h_pcie_tasks;   bool p_pcie_tasks;

    // Milestone 5C: Depth-3 MTP drafter (blk.40, W = 4 verify)
    bool            mtp_bound;
    int             mtp_vocab;
    nc_wt           mtp_enorm;
    nc_wt           mtp_hnorm;
    nc_wt           mtp_eh_proj;
    nc_wt           mtp_head_norm;
    uint64_t        d_mtp_k_bf16;
    uint64_t        d_mtp_v_bf16;
    uint64_t        d_mtp_idx_k_fp8;
    uint64_t        d_mtp_idx_k_scale;
    uint64_t        d_target_h;     // [n_batch, D]
    uint64_t        d_mtp_pend_h;   // [D]
    uint64_t        d_mtp_chain_h;  // [D]
    uint64_t        d_mtp_cat;      // [max_chunk, 2*D]
    uint64_t        d_mtp_hrows;    // [max_chunk] int32_t

    uint16_t       *cpu_mtp_k_bf16;
    uint16_t       *cpu_mtp_v_bf16;
    uint8_t        *cpu_mtp_idx_k_fp8;
    float          *cpu_mtp_idx_k_scale;
    float          *cpu_target_h;   // [n_batch, D]
    float          *cpu_mtp_pend_h; // [D]
    float          *cpu_mtp_chain_h;// [D] (also returned as non-NULL handle by model_mtp_hidden)

    int32_t        *mtp_q_tok;      // [n_batch]
    int32_t        *mtp_q_hrow;     // [n_batch] (>=0: target_h row, -1: pend_h, -2: chain_h)
    int             mtp_qn;
    int             mtp_kv_pos;     // shifted MTP KV pairs committed so far
    int             mtp_target_fed; // target tokens fed to MTP so far (incl. pos 0 BOS)
    int             mtp_logits_target_pos;
    int             mtp_pend_kind;  // 0 = none, 1 = target_row, 2 = saved pend_h
    int             mtp_pend_row;
    float          *mtp_logits;     // [n_vocab]
} nc_rt;

#define NC_PCIE_STAGE_SLOTS 8
enum { NC_MTP_PEND_NONE = 0, NC_MTP_PEND_TARGET_ROW = 1, NC_MTP_PEND_SAVED = 2 };

static inline uint16_t nc_f32_to_bf16_rne_cpu(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static nc_rt *nc_of(const model_t *m) {
    return m ? (nc_rt *)m->nemochonk : NULL;
}

static size_t nc_align256(size_t x) {
    return (x + 255u) & ~(size_t)255u;
}

static const uint8_t *nc_host_expert_ptr(const nc_rt *rt, int b, bool is_w2, int slot) {
    const nc_block *blk = &rt->blks[b];
    const nemochonk_shape *sh = &rt->s;
    size_t slice_b = is_w2
        ? (size_t)sh->moe_latent * ggml_row_size(T_MXFP4, sh->n_ff_exp)
        : (size_t)sh->n_ff_exp   * ggml_row_size(T_MXFP4, sh->moe_latent);
    int f_hot = (int)sh->file_hot[b];
    if (f_hot == 0) {
        gguf_tensor *all = is_w2 ? blk->exps_down_all : blk->exps_up_all;
        return (const uint8_t *)all->data + (size_t)slot * slice_b;
    }
    if (slot < f_hot) {
        gguf_tensor *hot = is_w2 ? blk->exps_down_hot : blk->exps_up_hot;
        return (const uint8_t *)hot->data + (size_t)slot * slice_b;
    }
    gguf_tensor *warm = is_w2 ? blk->exps_down_warm : blk->exps_up_warm;
    return (const uint8_t *)warm->data + (size_t)(slot - f_hot) * slice_b;
}

// -----------------------------------------------------------------------------
// CPU Dense / Shared Helpers (for --gpu off fallback, bit-identical to CUDA)
// -----------------------------------------------------------------------------
typedef struct {
    const uint8_t *W;
    const float   *X;
    float         *Y;
    int            type;
    int            n_in;
    int            n_out;
    int            T;
} nc_cpu_mv_job;

static void nc_cpu_mv_worker(void *ctx, int r0, int r1) {
    const nc_cpu_mv_job *job = (const nc_cpu_mv_job *)ctx;
    unsigned csr = nc_mxcsr_strict_enter();
    const int n_in = job->n_in;
    const int n_blocks = n_in >> 5;
    if (job->type == T_Q8_0) {
        size_t rb = (size_t)n_blocks * 34u;
        for (int row_i = r0; row_i < r1; row_i++) {
            const uint8_t *wrow = job->W + (size_t)row_i * rb;
            for (int t = 0; t < job->T; t++) {
                const float *xt = job->X + (size_t)t * (size_t)n_in;
                float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                for (int b = 0; b < n_blocks; b++) {
                    const uint8_t *blk = wrow + (size_t)b * 34u;
                    uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    float wd = nc_f16_bits_to_f32(dh);
                    const int8_t *qs = (const int8_t *)(blk + 2);
                    const float *xb = xt + b * 32;
                    float s = 0.0f;
                    for (int j = 0; j < 32; j++) s = s + ((float)qs[j] * xb[j]);
                    int l = b & 7;
                    acc[l] = acc[l] + (wd * s);
                }
                job->Y[(size_t)t * (size_t)job->n_out + (size_t)row_i] = nc_reduce8_f32(acc);
            }
        }
    } else { // T_BF16
        for (int row_i = r0; row_i < r1; row_i++) {
            const uint16_t *wrow = (const uint16_t *)job->W + (size_t)row_i * (size_t)n_in;
            for (int t = 0; t < job->T; t++) {
                const float *xt = job->X + (size_t)t * (size_t)n_in;
                float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                for (int b = 0; b < n_blocks; b++) {
                    const uint16_t *wb = wrow + b * 32;
                    const float *xb = xt + b * 32;
                    float s = 0.0f;
                    for (int j = 0; j < 32; j++) s = s + (bf16_to_f32(wb[j]) * xb[j]);
                    int l = b & 7;
                    acc[l] = acc[l] + s;
                }
                job->Y[(size_t)t * (size_t)job->n_out + (size_t)row_i] = nc_reduce8_f32(acc);
            }
        }
    }
    nc_mxcsr_strict_leave(csr);
}

static void nc_cpu_matvec(tpool *tp, const gguf_tensor *wt, const float *X, float *Y,
                          int n_in, int n_out, int T) {
    nc_cpu_mv_job job = {
        .W = (const uint8_t *)wt->data, .X = X, .Y = Y,
        .type = wt->type, .n_in = n_in, .n_out = n_out, .T = T
    };
    if (tp && n_out >= 32) tpool_run(tp, nc_cpu_mv_worker, &job, n_out);
    else nc_cpu_mv_worker(&job, 0, n_out);
}

// -----------------------------------------------------------------------------
// Parallel CPU Warm-Expert Worker Pool Dispatch (grouped by expert slot)
// -----------------------------------------------------------------------------
typedef struct {
    int32_t slot;
    int32_t tok_idx;
    int32_t pick_k;
} nc_warm_pick;

static int nc_cmp_warm_pick(const void *a, const void *b) {
    const nc_warm_pick *pa = (const nc_warm_pick *)a;
    const nc_warm_pick *pb = (const nc_warm_pick *)b;
    if (pa->slot != pb->slot) return (pa->slot > pb->slot) - (pa->slot < pb->slot);
    if (pa->tok_idx != pb->tok_idx) return (pa->tok_idx > pb->tok_idx) - (pa->tok_idx < pb->tok_idx);
    return (pa->pick_k > pb->pick_k) - (pa->pick_k < pb->pick_k);
}

typedef struct {
    int32_t slot;
    int32_t start;
    int32_t count;
} nc_warm_group;

static int nc_cmp_warm_group_desc(const void *a, const void *b) {
    const nc_warm_group *ga = (const nc_warm_group *)a;
    const nc_warm_group *gb = (const nc_warm_group *)b;
    if (ga->count != gb->count) return (gb->count > ga->count) - (gb->count < ga->count);
    return (ga->slot > gb->slot) - (ga->slot < gb->slot);
}

typedef struct {
    const nc_rt         *rt;
    int                  blk_id;
    const nc_warm_pick  *picks;
    const nc_warm_group *groups;
    const nc_q8_block   *zq_all;
    float               *exp_out;
    int                  n_groups;
    _Atomic int          next_gi;
} nc_warm_job;

static void nc_warm_group_worker(void *ctx, int w0, int w1) {
    (void)w0;
    (void)w1;
    nc_warm_job *job = (nc_warm_job *)ctx;
    const nc_rt *rt = job->rt;
    const nemochonk_shape *sh = &rt->s;
    const int lat = sh->moe_latent;
    const int n_ff = sh->n_ff_exp;
    const int zq_stride = lat >> 5;
    const int hq_stride = n_ff >> 5;

    const nc_q8_block *zq_ptrs[256];
    float             *h_ptrs[256];
    nc_q8_block       *hq_ptrs[256];
    const nc_q8_block *hq_cptrs[256];
    float             *dst_ptrs[256];

    for (;;) {
        int gi = atomic_fetch_add_explicit(&job->next_gi, 1, memory_order_relaxed);
        if (gi >= job->n_groups) break;
        nc_warm_group grp = job->groups[gi];
        const uint8_t *w1_ptr = nc_host_expert_ptr(rt, job->blk_id, false, grp.slot);
        const uint8_t *w2_ptr = nc_host_expert_ptr(rt, job->blk_id, true,  grp.slot);

        int done = 0;
        while (done < grp.count) {
            int cnt = (grp.count - done) < 256 ? (grp.count - done) : 256;
            for (int j = 0; j < cnt; j++) {
                int idx = grp.start + done + j;
                nc_warm_pick pk = job->picks[idx];
                zq_ptrs[j]  = job->zq_all + (size_t)pk.tok_idx * (size_t)zq_stride;
                h_ptrs[j]   = rt->worker_h + (size_t)idx * (size_t)n_ff;
                hq_ptrs[j]  = rt->worker_hq + (size_t)idx * (size_t)hq_stride;
                hq_cptrs[j] = hq_ptrs[j];
                dst_ptrs[j] = job->exp_out + ((size_t)pk.tok_idx * (size_t)sh->n_expert_used + (size_t)pk.pick_k) * (size_t)lat;
            }
            nc_mxfp4_matmm_q8_simd(w1_ptr, zq_ptrs, h_ptrs, cnt, lat, n_ff, true);
            for (int j = 0; j < cnt; j++) {
                nc_quantize_q8_cpu(h_ptrs[j], hq_ptrs[j], n_ff, 1);
            }
            nc_mxfp4_matmm_q8_simd(w2_ptr, hq_cptrs, dst_ptrs, cnt, n_ff, lat, false);
            done += cnt;
        }
    }
}

static int nc_build_warm_groups(nc_warm_pick *picks, int n_picks, nc_warm_group *groups) {
    if (n_picks <= 0) return 0;
    if (n_picks > 1) qsort(picks, (size_t)n_picks, sizeof(picks[0]), nc_cmp_warm_pick);
    int ng = 0, i = 0;
    while (i < n_picks) {
        int j = i + 1;
        while (j < n_picks && picks[j].slot == picks[i].slot) j++;
        groups[ng++] = (nc_warm_group){ picks[i].slot, i, j - i };
        i = j;
    }
    if (ng > 1) qsort(groups, (size_t)ng, sizeof(groups[0]), nc_cmp_warm_group_desc);
    return ng;
}

// -----------------------------------------------------------------------------
// Bind & Runtime Setup
// -----------------------------------------------------------------------------
static bool nc_bind_tensor(gguf_file *g, const char *name, nc_wt *out) {
    out->t = gguf_find_tensor(g, name);
    out->dptr = 0;
    return out->t != NULL && out->t->data != NULL;
}

bool model_nemochonk_bind(model_t *m, const model_params *p) {
    char why[512] = "";
    nc_rt *rt = calloc(1, sizeof *rt);
    if (!rt) {
        fprintf(stderr, "error: out of memory binding nemochonk model\n");
        return false;
    }

    int hot_override = (p && p->hot_experts_given) ? p->hot_experts : -1;
    bool charge_mtp = !(p && p->no_mtp);
    if (nemochonk_validate_gguf_header(&m->gf, &rt->s, hot_override, charge_mtp, why, sizeof why) != 0) {
        fprintf(stderr, "error: invalid nemochonk GGUF: %s\n", why);
        free(rt);
        return false;
    }

    gguf_file *g = &m->gf;
    bool ok = nc_bind_tensor(g, "token_embd.weight", &rt->tok_embd) &&
              nc_bind_tensor(g, "output.weight", &rt->output) &&
              nc_bind_tensor(g, "output_norm.weight", &rt->output_norm) &&
              nc_bind_tensor(g, "hc_head_read.weight", &rt->hc_head_read);

    int gdp_i = 0, mqa_i = 0;
    for (int b = 0; ok && b < rt->s.n_trunk; b++) {
        nc_block *blk = &rt->blks[b];
        blk->mixer = rt->s.block_mixer[b];
        blk->ffn   = rt->s.block_ffn[b];
        blk->gdp_idx = (blk->mixer == 'M') ? gdp_i++ : -1;
        blk->mqa_idx = (blk->mixer == '*') ? mqa_i++ : -1;

        char nm[128];
        #define NC_REQ(field, suf) do { \
            snprintf(nm, sizeof nm, "blk.%d." suf, b); \
            if (!nc_bind_tensor(g, nm, &blk->field)) { ok = false; } \
        } while (0)

        NC_REQ(attn_norm,     "attn_norm.weight");
        NC_REQ(hc_attn_read,  "hc_attn_read.weight");
        NC_REQ(hc_attn_write, "hc_attn_write.weight");
        NC_REQ(hc_attn_mix,   "hc_attn_mix.weight");

        if (blk->mixer == 'M') {
            NC_REQ(attn_q,      "attn_q.weight");
            NC_REQ(attn_k,      "attn_k.weight");
            NC_REQ(attn_v,      "attn_v.weight");
            NC_REQ(attn_gate,   "attn_gate.weight");
            NC_REQ(attn_output, "attn_output.weight");
            NC_REQ(ssm_conv1d,  "ssm_conv1d.weight");
            NC_REQ(ssm_alpha,   "ssm_alpha.weight");
            NC_REQ(ssm_beta,    "ssm_beta.weight");
            NC_REQ(ssm_a,       "ssm_a");
            NC_REQ(ssm_dt,      "ssm_dt.bias");
            NC_REQ(ssm_norm,    "ssm_norm.weight");
        } else {
            NC_REQ(attn_q,       "attn_q.weight");
            NC_REQ(attn_k,       "attn_k.weight");
            NC_REQ(attn_v,       "attn_v.weight");
            NC_REQ(attn_output,  "attn_output.weight");
            NC_REQ(idx_q_norm_w, "indexer.q_norm.weight");
            NC_REQ(idx_q_norm_b, "indexer.q_norm.bias");
            NC_REQ(idx_k_norm_w, "indexer.k_norm.weight");
            NC_REQ(idx_k_norm_b, "indexer.k_norm.bias");
            NC_REQ(idx_wq_b,     "indexer.attn_q_b.weight");
            NC_REQ(idx_wk,       "indexer.attn_k.weight");
            NC_REQ(idx_proj,     "indexer.proj.weight");
        }

        if (blk->ffn) {
            NC_REQ(ffn_norm,     "ffn_norm.weight");
            NC_REQ(hc_ffn_read,  "hc_ffn_read.weight");
            NC_REQ(hc_ffn_write, "hc_ffn_write.weight");
            NC_REQ(hc_ffn_mix,   "hc_ffn_mix.weight");
            if (blk->ffn == '-') {
                NC_REQ(ffn_up,   "ffn_up.weight");
                NC_REQ(ffn_down, "ffn_down.weight");
            } else if (blk->ffn == 'E') {
                NC_REQ(hc_moe_read,      "hc_moe_read.weight");
                NC_REQ(ffn_pre_exp_norm, "ffn_pre_exp_norm.weight");
                NC_REQ(ffn_gate_inp,     "ffn_gate_inp.weight");
                NC_REQ(exp_probs_b,      "exp_probs_b.bias");
                NC_REQ(ffn_latent_down,  "ffn_latent_down.weight");
                NC_REQ(ffn_routed_norm,  "ffn_routed_norm.weight");
                NC_REQ(ffn_latent_up,    "ffn_latent_up.weight");
                NC_REQ(ffn_up_shexp,     "ffn_up_shexp.weight");
                NC_REQ(ffn_down_shexp,   "ffn_down_shexp.weight");

                int f_hot = (int)rt->s.file_hot[b];
                if (f_hot == 0) {
                    snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", b);
                    blk->exps_up_all = gguf_find_tensor(g, nm);
                    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", b);
                    blk->exps_down_all = gguf_find_tensor(g, nm);
                    ok = ok && blk->exps_up_all && blk->exps_down_all;
                } else {
                    snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_hot.weight", b);
                    blk->exps_up_hot = gguf_find_tensor(g, nm);
                    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_hot.weight", b);
                    blk->exps_down_hot = gguf_find_tensor(g, nm);
                    ok = ok && blk->exps_up_hot && blk->exps_down_hot;
                    if (f_hot < rt->s.n_expert) {
                        snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_warm.weight", b);
                        blk->exps_up_warm = gguf_find_tensor(g, nm);
                        snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_warm.weight", b);
                        blk->exps_down_warm = gguf_find_tensor(g, nm);
                        ok = ok && blk->exps_up_warm && blk->exps_down_warm;
                    }
                }
            }
        }
        #undef NC_REQ
    }

    // Bind Depth-3 MTP predictor block (blk.{n_trunk}) when requested (--mtp / --draft mtp)
    if (p && p->mtp) {
        if (p->no_mtp || rt->s.n_mtp != 1) {
            fprintf(stderr, "error: mtp: %s\n",
                    p->no_mtp ? "cannot bind MTP when --no-mtp is set"
                              : "the export declares no predictor block");
            free(rt);
            return false;
        }
        int b = rt->s.n_trunk;
        nc_block *blk = &rt->blks[b];
        blk->mixer   = rt->s.block_mixer[b];
        blk->ffn     = rt->s.block_ffn[b];
        blk->gdp_idx = -1;
        blk->mqa_idx = rt->s.n_mqa_blocks;
        if (blk->mixer != '*' || blk->ffn != 'E') {
            fprintf(stderr, "error: mtp: blk.%d must be Sparse-MQA + Shortcut-MoE\n", b);
            free(rt);
            return false;
        }
        char nm[128];
        #define NC_MREQ(dst, suf) do { \
            snprintf(nm, sizeof nm, "blk.%d." suf, b); \
            if (!nc_bind_tensor(g, nm, &(dst))) { ok = false; } \
        } while (0)
        NC_MREQ(rt->mtp_enorm,     "nextn.enorm.weight");
        NC_MREQ(rt->mtp_hnorm,     "nextn.hnorm.weight");
        NC_MREQ(rt->mtp_eh_proj,   "nextn.eh_proj.weight");
        NC_MREQ(rt->mtp_head_norm, "nextn.shared_head.norm.weight");
        NC_MREQ(blk->attn_norm,    "attn_norm.weight");
        NC_MREQ(blk->attn_q,       "attn_q.weight");
        NC_MREQ(blk->attn_k,       "attn_k.weight");
        NC_MREQ(blk->attn_v,       "attn_v.weight");
        NC_MREQ(blk->attn_output,  "attn_output.weight");
        NC_MREQ(blk->idx_q_norm_w, "indexer.q_norm.weight");
        NC_MREQ(blk->idx_q_norm_b, "indexer.q_norm.bias");
        NC_MREQ(blk->idx_k_norm_w, "indexer.k_norm.weight");
        NC_MREQ(blk->idx_k_norm_b, "indexer.k_norm.bias");
        NC_MREQ(blk->idx_wq_b,     "indexer.attn_q_b.weight");
        NC_MREQ(blk->idx_wk,       "indexer.attn_k.weight");
        NC_MREQ(blk->idx_proj,     "indexer.proj.weight");
        NC_MREQ(blk->ffn_norm,         "ffn_norm.weight");
        NC_MREQ(blk->ffn_pre_exp_norm, "ffn_pre_exp_norm.weight");
        NC_MREQ(blk->ffn_gate_inp,     "ffn_gate_inp.weight");
        NC_MREQ(blk->exp_probs_b,      "exp_probs_b.bias");
        NC_MREQ(blk->ffn_latent_down,  "ffn_latent_down.weight");
        NC_MREQ(blk->ffn_routed_norm,  "ffn_routed_norm.weight");
        NC_MREQ(blk->ffn_latent_up,    "ffn_latent_up.weight");
        NC_MREQ(blk->ffn_up_shexp,     "ffn_up_shexp.weight");
        NC_MREQ(blk->ffn_down_shexp,   "ffn_down_shexp.weight");
        #undef NC_MREQ

        int f_hot = (int)rt->s.file_hot[b];
        if (f_hot == 0) {
            snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", b);
            blk->exps_up_all = gguf_find_tensor(g, nm);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", b);
            blk->exps_down_all = gguf_find_tensor(g, nm);
            ok = ok && blk->exps_up_all && blk->exps_down_all;
        } else {
            snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_hot.weight", b);
            blk->exps_up_hot = gguf_find_tensor(g, nm);
            snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_hot.weight", b);
            blk->exps_down_hot = gguf_find_tensor(g, nm);
            ok = ok && blk->exps_up_hot && blk->exps_down_hot;
            if (f_hot < rt->s.n_expert) {
                snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps_warm.weight", b);
                blk->exps_up_warm = gguf_find_tensor(g, nm);
                snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps_warm.weight", b);
                blk->exps_down_warm = gguf_find_tensor(g, nm);
                ok = ok && blk->exps_up_warm && blk->exps_down_warm;
            }
        }
        rt->mtp_bound = true;
    }

    if (!ok) {
        fprintf(stderr, "error: failed to bind required nemochonk tensors\n");
        free(rt);
        return false;
    }

    m->nemochonk = rt;
    snprintf(m->arch, sizeof m->arch, "nemochonk");
    m->ad = arch_find("nemochonk");
    m->n_layer = 0; // llama-style layer table stays unused; model_layer_count reports s.n_trunk
    m->mtp_layers = rt->s.n_mtp;
    m->mtp_ready = rt->mtp_bound;
    m->n_embd = rt->s.n_embd;
    m->n_head = rt->s.n_head;
    m->n_head_kv = rt->s.n_head_kv;
    m->head_dim = rt->s.head_dim;
    m->n_ff = rt->s.n_ff_dense;
    m->n_vocab = rt->s.n_vocab;
    m->n_ctx_train = rt->s.n_ctx_train > 0 ? rt->s.n_ctx_train : 1048576;
    m->n_expert = rt->s.n_expert;
    m->n_expert_used = rt->s.n_expert_used;
    return true;
}

typedef struct {
    gpu_nc  *gpu;
    uint64_t base;
    size_t   cur;
    bool     upload;
    bool     ok;
} nc_arena_packer;

static void nc_pack_wt(nc_arena_packer *pk, nc_wt *w) {
    if (!w || !w->t || !pk->ok) return;
    size_t nb = (size_t)w->t->nbytes;
    size_t off = nc_align256(pk->cur);
    pk->cur = off + nb;
    if (pk->upload) {
        w->dptr = pk->base + (uint64_t)off;
        if (!gpu_nc_htod(pk->gpu, w->dptr, w->t->data, nb)) pk->ok = false;
    }
}

static void nc_pack_all_dense(nc_rt *rt, nc_arena_packer *pk) {
    nc_pack_wt(pk, &rt->tok_embd);
    nc_pack_wt(pk, &rt->output);
    nc_pack_wt(pk, &rt->output_norm);
    nc_pack_wt(pk, &rt->hc_head_read);
    for (int b = 0; b < rt->s.n_trunk && pk->ok; b++) {
        nc_block *blk = &rt->blks[b];
        nc_pack_wt(pk, &blk->attn_norm);
        nc_pack_wt(pk, &blk->hc_attn_read);
        nc_pack_wt(pk, &blk->hc_attn_write);
        nc_pack_wt(pk, &blk->hc_attn_mix);
        if (blk->mixer == 'M') {
            nc_pack_wt(pk, &blk->attn_q);
            nc_pack_wt(pk, &blk->attn_k);
            nc_pack_wt(pk, &blk->attn_v);
            nc_pack_wt(pk, &blk->attn_gate);
            nc_pack_wt(pk, &blk->attn_output);
            nc_pack_wt(pk, &blk->ssm_conv1d);
            nc_pack_wt(pk, &blk->ssm_alpha);
            nc_pack_wt(pk, &blk->ssm_beta);
            nc_pack_wt(pk, &blk->ssm_a);
            nc_pack_wt(pk, &blk->ssm_dt);
            nc_pack_wt(pk, &blk->ssm_norm);
        } else {
            nc_pack_wt(pk, &blk->attn_q);
            nc_pack_wt(pk, &blk->attn_k);
            nc_pack_wt(pk, &blk->attn_v);
            nc_pack_wt(pk, &blk->attn_output);
            nc_pack_wt(pk, &blk->idx_q_norm_w);
            nc_pack_wt(pk, &blk->idx_q_norm_b);
            nc_pack_wt(pk, &blk->idx_k_norm_w);
            nc_pack_wt(pk, &blk->idx_k_norm_b);
            nc_pack_wt(pk, &blk->idx_wq_b);
            nc_pack_wt(pk, &blk->idx_wk);
            nc_pack_wt(pk, &blk->idx_proj);
        }
        if (blk->ffn) {
            nc_pack_wt(pk, &blk->ffn_norm);
            nc_pack_wt(pk, &blk->hc_ffn_read);
            nc_pack_wt(pk, &blk->hc_ffn_write);
            nc_pack_wt(pk, &blk->hc_ffn_mix);
            if (blk->ffn == '-') {
                nc_pack_wt(pk, &blk->ffn_up);
                nc_pack_wt(pk, &blk->ffn_down);
            } else if (blk->ffn == 'E') {
                nc_pack_wt(pk, &blk->hc_moe_read);
                nc_pack_wt(pk, &blk->ffn_pre_exp_norm);
                nc_pack_wt(pk, &blk->ffn_gate_inp);
                nc_pack_wt(pk, &blk->exp_probs_b);
                nc_pack_wt(pk, &blk->ffn_latent_down);
                nc_pack_wt(pk, &blk->ffn_routed_norm);
                nc_pack_wt(pk, &blk->ffn_latent_up);
                nc_pack_wt(pk, &blk->ffn_up_shexp);
                nc_pack_wt(pk, &blk->ffn_down_shexp);

                size_t perm_b = sizeof(uint16_t) * (size_t)rt->s.n_expert;
                size_t off = nc_align256(pk->cur);
                pk->cur = off + perm_b;
                if (pk->upload) {
                    blk->d_perm = pk->base + (uint64_t)off;
                    const uint16_t *p_src = &rt->s.perm[b * NEMOCHONK_MAX_EXPERTS];
                    if (!gpu_nc_htod(pk->gpu, blk->d_perm, p_src, perm_b)) pk->ok = false;
                }
            }
        }
    }
    if (rt->mtp_bound && pk->ok) {
        int b = rt->s.n_trunk;
        nc_block *blk = &rt->blks[b];
        nc_pack_wt(pk, &rt->mtp_enorm);
        nc_pack_wt(pk, &rt->mtp_hnorm);
        nc_pack_wt(pk, &rt->mtp_eh_proj);
        nc_pack_wt(pk, &rt->mtp_head_norm);
        nc_pack_wt(pk, &blk->attn_norm);
        nc_pack_wt(pk, &blk->attn_q);
        nc_pack_wt(pk, &blk->attn_k);
        nc_pack_wt(pk, &blk->attn_v);
        nc_pack_wt(pk, &blk->attn_output);
        nc_pack_wt(pk, &blk->idx_q_norm_w);
        nc_pack_wt(pk, &blk->idx_q_norm_b);
        nc_pack_wt(pk, &blk->idx_k_norm_w);
        nc_pack_wt(pk, &blk->idx_k_norm_b);
        nc_pack_wt(pk, &blk->idx_wq_b);
        nc_pack_wt(pk, &blk->idx_wk);
        nc_pack_wt(pk, &blk->idx_proj);
        nc_pack_wt(pk, &blk->ffn_norm);
        nc_pack_wt(pk, &blk->ffn_pre_exp_norm);
        nc_pack_wt(pk, &blk->ffn_gate_inp);
        nc_pack_wt(pk, &blk->exp_probs_b);
        nc_pack_wt(pk, &blk->ffn_latent_down);
        nc_pack_wt(pk, &blk->ffn_routed_norm);
        nc_pack_wt(pk, &blk->ffn_latent_up);
        nc_pack_wt(pk, &blk->ffn_up_shexp);
        nc_pack_wt(pk, &blk->ffn_down_shexp);

        size_t perm_b = sizeof(uint16_t) * (size_t)rt->s.n_expert;
        size_t off = nc_align256(pk->cur);
        pk->cur = off + perm_b;
        if (pk->upload) {
            blk->d_perm = pk->base + (uint64_t)off;
            const uint16_t *p_src = &rt->s.perm[b * NEMOCHONK_MAX_EXPERTS];
            if (!gpu_nc_htod(pk->gpu, blk->d_perm, p_src, perm_b)) pk->ok = false;
        }
    }
}

#ifdef RUNNER_GPU_METAL
#define NC_DEV_ROUTE  "metal"
#define NC_DEV_NAME   "metal"
#define NC_DEV_BANNER "metal+cpu(warm)"

// Until the MTP kernels are available, a load that binds the drafter stays on the CPU.
static bool nc_device_covers(nc_rt *rt, gpu_nc *g) {
    const nemochonk_shape *sh = &rt->s;
    bool hot_any = rt->pcie_frac > 0.0f || rt->mtp_bound;
    const int hot_blk_lim = rt->mtp_bound ? sh->n_blocks : sh->n_trunk;   // nc_cuda_init's own bound
    for (int b = 0; b < hot_blk_lim; b++)
        if (sh->block_ffn[b] == 'E' && sh->eff_hot[b] > 0) hot_any = true;
    static const int trunk[] = { GPU_NC_K_EMBED, GPU_NC_K_HC_READ, GPU_NC_K_RMSNORM, GPU_NC_K_HC_WRITE, GPU_NC_K_ADD,
                                 GPU_NC_K_CRELU2, GPU_NC_K_MV_Q8, GPU_NC_K_MV_BF16, GPU_NC_K_GDP_CONV,
                                 GPU_NC_K_GDP_PREP, GPU_NC_K_GDP_RECUR, GPU_NC_K_MOE_ROUTE, GPU_NC_K_MOE_COMB,
                                 GPU_NC_K_LAYERNORM, GPU_NC_K_MQA_STORE_FP8, GPU_NC_K_DSA_PREP_Q, GPU_NC_K_DSA_SCORE,
                                 GPU_NC_K_DSA_TOPK, GPU_NC_K_MQA_SPARSE };
    static const int experts[] = { GPU_NC_K_MXFP4_W1, GPU_NC_K_MXFP4_W2, GPU_NC_K_QUANT_Q8 };
    static const int mtp[] = { GPU_NC_K_MTP_PREP, GPU_NC_K_MTP_STORE_BF16, GPU_NC_K_MTP_ATTN_BF16 };
    for (size_t i = 0; i < sizeof trunk / sizeof *trunk; i++)
        if (!gpu_nc_has_kernel(g, trunk[i])) {
            fprintf(stderr, "nemochonk: the %s device lacks trunk kernel %d; this load runs on the CPU\n",
                    NC_DEV_ROUTE, trunk[i]);
            return false;
        }
    for (size_t i = 0; hot_any && i < sizeof experts / sizeof *experts; i++)
        if (!gpu_nc_has_kernel(g, experts[i])) {
            fprintf(stderr, "nemochonk: the %s device has no expert kernels yet (kernel %d); this load runs on the "
                    "CPU (--hot-experts 0 without --pcie-frac or MTP keeps the trunk on the device)\n",
                    NC_DEV_ROUTE, experts[i]);
            return false;
        }
    for (size_t i = 0; rt->mtp_bound && i < sizeof mtp / sizeof *mtp; i++)
        if (!gpu_nc_has_kernel(g, mtp[i])) {
            fprintf(stderr, "nemochonk: the %s device has no MTP kernels yet (kernel %d); this load runs on the CPU "
                    "(--no-mtp keeps the trunk on the device)\n", NC_DEV_ROUTE, mtp[i]);
            return false;
        }
    return true;
}

#else
#define NC_DEV_ROUTE  "sm_120"
#define NC_DEV_NAME   "cuda(sm_120)"
#define NC_DEV_BANNER "cuda(sm_120)+cpu(warm)"
#endif

static bool nc_cuda_init(nc_rt *rt, model_t *m) {
    gpu_nc *g = gpu_nc_open();
    if (!g) return false;
    rt->gpu = g;
    const nemochonk_shape *sh = &rt->s;
#ifdef RUNNER_GPU_METAL
    if (!nc_device_covers(rt, g)) return false;
#endif

    // 1. Measure & upload dense + shared + router/norm arena
    nc_arena_packer pk = { .gpu = g, .base = 0, .cur = 0, .upload = false, .ok = true };
    nc_pack_all_dense(rt, &pk);
    size_t dense_arena_b = nc_align256(pk.cur);
    if (!gpu_nc_alloc(g, &rt->d_weights_arena, dense_arena_b)) return false;
    pk.base = rt->d_weights_arena;
    pk.cur = 0;
    pk.upload = true;
    nc_pack_all_dense(rt, &pk);
    if (!pk.ok) return false;

    // 2. Measure & upload exps_hot MXFP4 arena (supports ANY --hot-experts 0..E + 100% VRAM MTP experts!)
    size_t w1_slice_b = (size_t)sh->n_ff_exp * ggml_row_size(T_MXFP4, sh->moe_latent);
    size_t w2_slice_b = (size_t)sh->moe_latent * ggml_row_size(T_MXFP4, sh->n_ff_exp);
    rt->w1_slice_bytes = w1_slice_b;
    rt->w2_slice_bytes = w2_slice_b;
    int hot_blk_lim = rt->mtp_bound ? sh->n_blocks : sh->n_trunk;
    size_t hot_total_b = 0;
    for (int b = 0; b < hot_blk_lim; b++) {
        if (sh->block_ffn[b] != 'E') continue;
        int eh = (int)sh->eff_hot[b];
        if (eh > 0) {
            hot_total_b = nc_align256(hot_total_b) + (size_t)eh * w1_slice_b;
            hot_total_b = nc_align256(hot_total_b) + (size_t)eh * w2_slice_b;
        }
    }
    if (hot_total_b > 0) {
        if (!gpu_nc_alloc(g, &rt->d_hot_arena, hot_total_b)) return false;
        size_t hoff = 0;
        for (int b = 0; b < hot_blk_lim; b++) {
            if (sh->block_ffn[b] != 'E') continue;
            int eh = (int)sh->eff_hot[b];
            if (eh <= 0) continue;
            nc_block *blk = &rt->blks[b];

            hoff = nc_align256(hoff);
            blk->d_w1_hot = rt->d_hot_arena + (uint64_t)hoff;
            for (int sl = 0; sl < eh; sl++) {
                const uint8_t *src = nc_host_expert_ptr(rt, b, false, sl);
                if (!gpu_nc_htod(g, blk->d_w1_hot + (uint64_t)((size_t)sl * w1_slice_b), src, w1_slice_b))
                    return false;
            }
            hoff += (size_t)eh * w1_slice_b;

            hoff = nc_align256(hoff);
            blk->d_w2_hot = rt->d_hot_arena + (uint64_t)hoff;
            for (int sl = 0; sl < eh; sl++) {
                const uint8_t *src = nc_host_expert_ptr(rt, b, true, sl);
                if (!gpu_nc_htod(g, blk->d_w2_hot + (uint64_t)((size_t)sl * w2_slice_b), src, w2_slice_b))
                    return false;
            }
            hoff += (size_t)eh * w2_slice_b;
        }
    }

    // 3. Allocate 5-slot GDP recurrent rollback ring arena (1 committed + 4 speculative slots)
    int H_gdp = sh->gdp_qk_heads;
    int K_gdp = sh->gdp_qk_dim;
    int V_gdp = sh->gdp_v_dim;
    int cdim  = H_gdp * K_gdp + 3 * H_gdp * (K_gdp + V_gdp);
    rt->gdp_s_layer_bytes    = nc_align256(sizeof(float) * (size_t)H_gdp * (size_t)V_gdp * (size_t)K_gdp);
    rt->gdp_conv_layer_bytes = nc_align256(sizeof(float) * 3u * (size_t)cdim);
    size_t gdp_slot_b = (size_t)sh->n_gdp_blocks * (rt->gdp_s_layer_bytes + rt->gdp_conv_layer_bytes);
    rt->gdp_slot_bytes = gdp_slot_b;
    size_t gdp_arena_b = 5u * gdp_slot_b;
    if (gdp_arena_b > 0) {
        if (!gpu_nc_alloc(g, &rt->d_gdp_arena, gdp_arena_b) ||
            !gpu_nc_memset_zero(g, rt->d_gdp_arena, gdp_arena_b))
            return false;
        rt->d_gdp_s_base    = rt->d_gdp_arena;
        rt->d_gdp_conv_base = rt->d_gdp_arena + (uint64_t)((size_t)sh->n_gdp_blocks * rt->gdp_s_layer_bytes);
    }

    // 4. Allocate Static Startup FP8 (E4M3FN) Sparse-MQA + DSA Indexer Arena (+ BF16 MTP KV when bound)
    size_t nmqa = (size_t)sh->n_mqa_blocks;
    rt->mqa_k_fp8_layer_bytes   = nc_align256((size_t)rt->n_ctx * (size_t)sh->head_dim);
    rt->mqa_v_fp8_layer_bytes   = nc_align256((size_t)rt->n_ctx * (size_t)sh->head_dim);
    rt->mqa_scales_layer_bytes  = nc_align256(sizeof(float) * (size_t)rt->n_ctx * 4u);
    rt->idx_k_fp8_layer_bytes   = nc_align256((size_t)rt->n_ctx * (size_t)sh->idx_dim);
    rt->idx_k_scale_layer_bytes = nc_align256(sizeof(float) * (size_t)rt->n_ctx);
    size_t mtp_kv_bf16_b        = nc_align256(sizeof(uint16_t) * (size_t)rt->n_ctx * (size_t)sh->head_dim);
    size_t mqa_arena_b = nmqa * (rt->mqa_k_fp8_layer_bytes +
                                 rt->mqa_v_fp8_layer_bytes +
                                 rt->mqa_scales_layer_bytes +
                                 rt->idx_k_fp8_layer_bytes +
                                 rt->idx_k_scale_layer_bytes)
                       + (rt->mtp_bound ? (2u * mtp_kv_bf16_b + rt->idx_k_fp8_layer_bytes + rt->idx_k_scale_layer_bytes) : 0u);
    if (mqa_arena_b > 0) {
        if (!gpu_nc_alloc(g, &rt->d_mqa_arena, mqa_arena_b))
            return false;
        uint64_t mcur = rt->d_mqa_arena;
        rt->d_mqa_k_fp8_base   = mcur; mcur += (uint64_t)(nmqa * rt->mqa_k_fp8_layer_bytes);
        rt->d_mqa_v_fp8_base   = mcur; mcur += (uint64_t)(nmqa * rt->mqa_v_fp8_layer_bytes);
        rt->d_mqa_scales_base  = mcur; mcur += (uint64_t)(nmqa * rt->mqa_scales_layer_bytes);
        rt->d_idx_k_fp8_base   = mcur; mcur += (uint64_t)(nmqa * rt->idx_k_fp8_layer_bytes);
        rt->d_idx_k_scale_base = mcur; mcur += (uint64_t)(nmqa * rt->idx_k_scale_layer_bytes);
        if (rt->mtp_bound) {
            rt->d_mtp_k_bf16      = mcur; mcur += (uint64_t)mtp_kv_bf16_b;
            rt->d_mtp_v_bf16      = mcur; mcur += (uint64_t)mtp_kv_bf16_b;
            rt->d_mtp_idx_k_fp8   = mcur; mcur += (uint64_t)rt->idx_k_fp8_layer_bytes;
            rt->d_mtp_idx_k_scale = mcur;
        }
    }

    // 5. Allocate GPU activation, DSA Indexer, & hot-expert scratch arena for max_chunk tokens
    int mc = rt->max_chunk;
    int D = sh->n_embd;
    int qdim_mqa = sh->n_head * sh->head_dim;
    int qdim_gdp = H_gdp * K_gdp;
    int q_max = qdim_mqa > qdim_gdp ? qdim_mqa : qdim_gdp;
    int k_max = (3 * qdim_gdp) > sh->head_dim ? (3 * qdim_gdp) : sh->head_dim;
    int v_max = (3 * H_gdp * V_gdp) > sh->head_dim ? (3 * H_gdp * V_gdp) : sh->head_dim;
    int ff_max = sh->n_ff_dense > sh->n_ff_exp ? sh->n_ff_dense : sh->n_ff_exp;
    if (qdim_mqa > ff_max) ff_max = qdim_mqa;
    int max_picks = mc * sh->n_expert_used;
    if (max_picks < 1) max_picks = 1;
    int ih = sh->idx_heads > 0 ? sh->idx_heads : 4;
    int id = sh->idx_dim > 0 ? sh->idx_dim : 128;
    int itop = sh->idx_topk > 0 ? sh->idx_topk : 2048;

    size_t soff = 0;
    #define NC_SCR(field, bytes) do { \
        soff = nc_align256(soff); \
        rt->field = soff; \
        soff += (bytes); \
    } while (0)

    NC_SCR(d_toks,       sizeof(int32_t) * (size_t)mc);
    NC_SCR(d_H,          sizeof(float) * (size_t)mc * 3u * (size_t)D);
    NC_SCR(d_x,          sizeof(float) * (size_t)mc * (size_t)D);
    NC_SCR(d_short,      sizeof(float) * (size_t)mc * (size_t)D);
    NC_SCR(d_delta,      sizeof(float) * (size_t)mc * (size_t)D);
    NC_SCR(d_delta2,     sizeof(float) * (size_t)mc * (size_t)D);
    NC_SCR(d_q,          sizeof(float) * (size_t)mc * (size_t)(q_max > 0 ? q_max : D));
    NC_SCR(d_k,          sizeof(float) * (size_t)mc * (size_t)(k_max > 0 ? k_max : D));
    NC_SCR(d_v,          sizeof(float) * (size_t)mc * (size_t)(v_max > 0 ? v_max : D));
    NC_SCR(d_gate,       sizeof(float) * (size_t)mc * (size_t)(H_gdp * V_gdp + 16));
    NC_SCR(d_alpha,      sizeof(float) * (size_t)mc * (size_t)(H_gdp + 16));
    NC_SCR(d_beta,       sizeof(float) * (size_t)mc * (size_t)(3 * H_gdp + 16));
    NC_SCR(d_conv_out,   sizeof(float) * (size_t)mc * (size_t)(cdim + 16));
    NC_SCR(d_qn,         sizeof(float) * (size_t)mc * (size_t)(qdim_gdp + 16));
    NC_SCR(d_kn,         sizeof(float) * (size_t)mc * (size_t)(3 * qdim_gdp + 16));
    NC_SCR(d_vn,         sizeof(float) * (size_t)mc * (size_t)(3 * H_gdp * V_gdp + 16));
    NC_SCR(d_dec,        sizeof(float) * (size_t)mc * (size_t)(H_gdp + 16));
    NC_SCR(d_bet,        sizeof(float) * (size_t)mc * (size_t)(3 * H_gdp + 16));
    NC_SCR(d_ff_mid,     sizeof(float) * (size_t)mc * (size_t)(ff_max > 0 ? ff_max : D));
    NC_SCR(d_moe_logits, sizeof(float) * (size_t)mc * (size_t)sh->n_expert);
    NC_SCR(d_moe_z,      sizeof(float) * (size_t)mc * (size_t)sh->moe_latent);
    NC_SCR(d_moe_slots,  sizeof(uint16_t) * (size_t)max_picks);
    NC_SCR(d_moe_weights,sizeof(float) * (size_t)max_picks);
    NC_SCR(d_moe_zq,     sizeof(nc_q8_block) * (size_t)mc * (size_t)(sh->moe_latent >> 5));
    NC_SCR(d_hot_tasks,  sizeof(nc_hot_task) * (size_t)max_picks);
    NC_SCR(d_hot_h,      sizeof(float) * (size_t)max_picks * (size_t)sh->n_ff_exp);
    NC_SCR(d_hot_hq,     sizeof(nc_q8_block) * (size_t)max_picks * (size_t)(sh->n_ff_exp >> 5));
    NC_SCR(d_exp_out,    sizeof(float) * (size_t)max_picks * (size_t)sh->moe_latent);
    NC_SCR(d_idx_k_raw,  sizeof(float) * (size_t)mc * (size_t)id);
    NC_SCR(d_idx_k_ln,   sizeof(float) * (size_t)mc * (size_t)id);
    NC_SCR(d_idx_u_ln,   sizeof(float) * (size_t)mc * (size_t)D);
    NC_SCR(d_idx_q_raw,  sizeof(float) * (size_t)mc * (size_t)(ih * id));
    NC_SCR(d_idx_w_raw,  sizeof(float) * (size_t)mc * (size_t)ih);
    NC_SCR(d_idx_q_e4m3, sizeof(float) * (size_t)mc * (size_t)(ih * id));
    NC_SCR(d_idx_w_sc,   sizeof(float) * (size_t)mc * (size_t)ih);
    int dsa_qb = mc < 16 ? (mc > 0 ? mc : 1) : 16;
    NC_SCR(d_dsa_scores, sizeof(float) * (size_t)dsa_qb * (size_t)rt->n_ctx);
    NC_SCR(d_sel_keys,   sizeof(int32_t) * (size_t)mc * (size_t)itop);
    int lg_mc = mc < 64 ? mc : 64;
    NC_SCR(d_logits,     sizeof(float) * (size_t)lg_mc * (size_t)sh->n_vocab);
    if (rt->pcie_frac > 0.0f) {
        NC_SCR(d_pcie_w1,    (size_t)NC_PCIE_STAGE_SLOTS * (w1_slice_b > 0 ? w1_slice_b : 256u));
        NC_SCR(d_pcie_w2,    (size_t)NC_PCIE_STAGE_SLOTS * (w2_slice_b > 0 ? w2_slice_b : 256u));
        NC_SCR(d_pcie_tasks, sizeof(nc_hot_task) * (size_t)max_picks);
    }
    if (rt->mtp_bound) {
        int th_rows = rt->n_batch > mc ? rt->n_batch : mc;
        NC_SCR(d_target_h,    sizeof(float) * (size_t)th_rows * (size_t)D);
        NC_SCR(d_mtp_pend_h,  sizeof(float) * (size_t)D);
        NC_SCR(d_mtp_chain_h, sizeof(float) * (size_t)D);
        NC_SCR(d_mtp_cat,     sizeof(float) * (size_t)mc * 2u * (size_t)D);
        NC_SCR(d_mtp_hrows,   sizeof(int32_t) * (size_t)mc);
    }
    #undef NC_SCR

    size_t scratch_b = nc_align256(soff);
    if (!gpu_nc_alloc(g, &rt->d_scratch_arena, scratch_b)) return false;

    #define NC_BASE(field) (rt->field += rt->d_scratch_arena)
    NC_BASE(d_toks); NC_BASE(d_H); NC_BASE(d_x); NC_BASE(d_short);
    NC_BASE(d_delta); NC_BASE(d_delta2); NC_BASE(d_q); NC_BASE(d_k); NC_BASE(d_v);
    NC_BASE(d_gate); NC_BASE(d_alpha); NC_BASE(d_beta); NC_BASE(d_conv_out);
    NC_BASE(d_qn); NC_BASE(d_kn); NC_BASE(d_vn); NC_BASE(d_dec); NC_BASE(d_bet);
    NC_BASE(d_ff_mid); NC_BASE(d_moe_logits); NC_BASE(d_moe_z);
    NC_BASE(d_moe_slots); NC_BASE(d_moe_weights); NC_BASE(d_moe_zq);
    NC_BASE(d_hot_tasks); NC_BASE(d_hot_h); NC_BASE(d_hot_hq);
    NC_BASE(d_exp_out);
    NC_BASE(d_idx_k_raw); NC_BASE(d_idx_k_ln); NC_BASE(d_idx_u_ln);
    NC_BASE(d_idx_q_raw); NC_BASE(d_idx_w_raw); NC_BASE(d_idx_q_e4m3);
    NC_BASE(d_idx_w_sc); NC_BASE(d_dsa_scores); NC_BASE(d_sel_keys);
    NC_BASE(d_logits);
    if (rt->pcie_frac > 0.0f) {
        NC_BASE(d_pcie_w1); NC_BASE(d_pcie_w2); NC_BASE(d_pcie_tasks);
    }
    if (rt->mtp_bound) {
        NC_BASE(d_target_h); NC_BASE(d_mtp_pend_h); NC_BASE(d_mtp_chain_h);
        NC_BASE(d_mtp_cat);  NC_BASE(d_mtp_hrows);
        if (!gpu_nc_memset_zero(g, rt->d_mtp_pend_h, sizeof(float) * (size_t)D)) return false;
    }
    #undef NC_BASE

    // Release duplicate host page cache for Region 0 bytes already uploaded to VRAM
    size_t map0_sz = 0;
    void *map0 = gguf_map_part(&m->gf, 0, &map0_sz);
    if (map0 && map0_sz > 0) {
        bool all_file_hot_in_vram = true;
        for (int b = 0; b < sh->n_trunk; b++) {
            if (sh->block_ffn[b] == 'E' && sh->eff_hot[b] < sh->file_hot[b]) {
                all_file_hot_in_vram = false;
                break;
            }
        }
        if (all_file_hot_in_vram && sh->warm_region_offset > 4096 &&
            sh->warm_region_offset <= map0_sz) {
            plat_release_pages(map0, (size_t)sh->warm_region_offset);
        }
    }
    return true;
}

bool model_nemochonk_runtime(model_t *m, const model_params *p) {
    nc_rt *rt = nc_of(m);
    if (!rt) return false;
    const nemochonk_shape *sh = &rt->s;

    int def_ctx = m->n_ctx_train < 262144 ? m->n_ctx_train : 262144;
    int n_ctx = (p && p->n_ctx > 0) ? p->n_ctx : def_ctx;
    if (n_ctx > m->n_ctx_train) {
        fprintf(stderr, "error: -c %d exceeds nemochonk max context %d\n", n_ctx, m->n_ctx_train);
        return false;
    }
    rt->n_ctx = n_ctx;
    m->n_ctx = n_ctx;

    int nb = (p && p->n_batch > 0) ? p->n_batch : 512;
    if (nb > n_ctx) nb = n_ctx;
    m->n_batch = nb;
    rt->n_batch = nb;
    rt->max_chunk = nb < 512 ? nb : 512;
    if (rt->max_chunk < 1) rt->max_chunk = 1;
    m->spec_batch = rt->max_chunk;
    rt->gdp_snap_pos = -1;
    rt->mtp_logits_target_pos = -1;
    rt->pcie_frac = (p && p->pcie_frac > 0.0f) ? (p->pcie_frac < 1.0f ? p->pcie_frac : 1.0f) : 0.0f;
    rt->mtp_vocab = (p && p->mtp_vocab > 0) ? p->mtp_vocab : 0;
    m->mtp_vocab  = rt->mtp_vocab;

    rt->n_threads = (p && p->n_threads > 0) ? p->n_threads : plat_default_thread_count();
    if (rt->n_threads < 1) rt->n_threads = 1;
    m->tp = tpool_create(rt->n_threads);
    if (!m->tp) {
        fprintf(stderr, "error: cannot create thread pool for nemochonk\n");
        return false;
    }

    m->kv_f32 = true;
    m->kv_q8 = false;
    m->kv_fp4 = false;
    m->kv_split = false;

    m->logits = malloc(sizeof(float) * (size_t)m->n_vocab);
    if (!m->logits) return false;

    int max_picks = rt->max_chunk * (sh->n_expert_used > 0 ? sh->n_expert_used : 1);
    int n_ff_w = sh->n_ff_exp > 0 ? sh->n_ff_exp : 32;
    rt->worker_h       = malloc(sizeof(float) * (size_t)max_picks * (size_t)n_ff_w);
    rt->worker_hq      = malloc(sizeof(nc_q8_block) * (size_t)max_picks * (size_t)(n_ff_w >> 5));
    rt->warm_picks_buf = malloc(sizeof(nc_warm_pick) * (size_t)(max_picks + 1));
    if (!rt->worker_h || !rt->worker_hq || !rt->warm_picks_buf) return false;

    // Try sm_120 CUDA initialization unless --gpu off
    if (!p || p->gpu_mode != GPU_OFF) {
        if (nc_cuda_init(rt, m)) {
            rt->on_cuda = true;
        }
#ifdef RUNNER_GPU_METAL
        if (!rt->on_cuda) {
            snprintf(m->route_fallback, sizeof m->route_fallback, "%s",
                     rt->gpu ? "NemoChonk Metal buffer setup failed" : "NemoChonk Metal path unavailable");
            fprintf(stderr, "nemochonk: %s, using CPU\n", m->route_fallback);
        }
#endif
        if (!rt->on_cuda && rt->gpu) {
#ifndef RUNNER_GPU_METAL
            fprintf(stderr, "nemochonk: the %s device path did not start (reason above); the whole model runs on the "
                            "CPU\n", NC_DEV_ROUTE);
#endif
            gpu_nc_free_ptr(rt->gpu, rt->d_scratch_arena);
            gpu_nc_free_ptr(rt->gpu, rt->d_mqa_arena);
            gpu_nc_free_ptr(rt->gpu, rt->d_gdp_arena);
            gpu_nc_free_ptr(rt->gpu, rt->d_hot_arena);
            gpu_nc_free_ptr(rt->gpu, rt->d_weights_arena);
            gpu_nc_close(rt->gpu);
            rt->gpu = NULL;
            rt->d_scratch_arena = rt->d_mqa_arena = rt->d_gdp_arena = 0;
            rt->d_hot_arena = rt->d_weights_arena = 0;
        }
    }

    int lat_blks = (sh->moe_latent > 0 ? sh->moe_latent : 32) >> 5;
    rt->h_slots     = gpu_nc_host_alloc(rt->gpu, sizeof(uint16_t) * (size_t)max_picks, &rt->p_slots);
    rt->h_weights   = gpu_nc_host_alloc(rt->gpu, sizeof(float) * (size_t)max_picks, &rt->p_weights);
    rt->h_zq        = gpu_nc_host_alloc(rt->gpu, sizeof(nc_q8_block) * (size_t)rt->max_chunk * (size_t)lat_blks, &rt->p_zq);
    rt->h_exp_out   = gpu_nc_host_alloc(rt->gpu, sizeof(float) * (size_t)max_picks * (size_t)(sh->moe_latent > 0 ? sh->moe_latent : 32), &rt->p_exp_out);
    rt->h_hot_tasks = gpu_nc_host_alloc(rt->gpu, sizeof(nc_hot_task) * (size_t)max_picks, &rt->p_hot_tasks);
    if (!rt->h_slots || !rt->h_weights || !rt->h_zq || !rt->h_exp_out || !rt->h_hot_tasks)
        return false;

    if (rt->on_cuda && rt->pcie_frac > 0.0f) {
        size_t w1b = rt->w1_slice_bytes > 0 ? rt->w1_slice_bytes : 256u;
        size_t w2b = rt->w2_slice_bytes > 0 ? rt->w2_slice_bytes : 256u;
        rt->h_pcie_w1    = gpu_nc_host_alloc(rt->gpu, (size_t)NC_PCIE_STAGE_SLOTS * w1b, &rt->p_pcie_w1);
        rt->h_pcie_w2    = gpu_nc_host_alloc(rt->gpu, (size_t)NC_PCIE_STAGE_SLOTS * w2b, &rt->p_pcie_w2);
        rt->h_pcie_tasks = gpu_nc_host_alloc(rt->gpu, sizeof(nc_hot_task) * (size_t)max_picks, &rt->p_pcie_tasks);
        if (!rt->h_pcie_w1 || !rt->h_pcie_w2 || !rt->h_pcie_tasks) return false;
    }

    if (rt->mtp_bound) {
        int qcap = rt->n_batch > rt->max_chunk ? rt->n_batch : rt->max_chunk;
        rt->mtp_q_tok     = malloc(sizeof(int32_t) * (size_t)qcap);
        rt->mtp_q_hrow    = malloc(sizeof(int32_t) * (size_t)qcap);
        rt->cpu_mtp_chain_h = calloc((size_t)sh->n_embd, sizeof(float));
        rt->mtp_logits    = malloc(sizeof(float) * (size_t)sh->n_vocab);
        if (!rt->mtp_q_tok || !rt->mtp_q_hrow || !rt->cpu_mtp_chain_h || !rt->mtp_logits)
            return false;
        for (int v = 0; v < sh->n_vocab; v++) rt->mtp_logits[v] = -1e38f;
        if (!rt->on_cuda) {
            rt->cpu_mtp_k_bf16      = calloc((size_t)n_ctx * (size_t)sh->head_dim, sizeof(uint16_t));
            rt->cpu_mtp_v_bf16      = calloc((size_t)n_ctx * (size_t)sh->head_dim, sizeof(uint16_t));
            rt->cpu_mtp_idx_k_fp8   = calloc((size_t)n_ctx * (size_t)sh->idx_dim, sizeof(uint8_t));
            rt->cpu_mtp_idx_k_scale = calloc((size_t)n_ctx, sizeof(float));
            rt->cpu_target_h        = calloc((size_t)qcap * (size_t)sh->n_embd, sizeof(float));
            rt->cpu_mtp_pend_h      = calloc((size_t)sh->n_embd, sizeof(float));
            if (!rt->cpu_mtp_k_bf16 || !rt->cpu_mtp_v_bf16 || !rt->cpu_mtp_idx_k_fp8 ||
                !rt->cpu_mtp_idx_k_scale || !rt->cpu_target_h || !rt->cpu_mtp_pend_h)
                return false;
        }
    }

    if (!rt->on_cuda) {
        int H_gdp = sh->gdp_qk_heads;
        int K_gdp = sh->gdp_qk_dim;
        int V_gdp = sh->gdp_v_dim;
        int cdim  = H_gdp * K_gdp + 3 * H_gdp * (K_gdp + V_gdp);
        if (sh->n_gdp_blocks > 0) {
            rt->cpu_gdp_s_slot_elems    = (size_t)sh->n_gdp_blocks * (size_t)H_gdp * (size_t)V_gdp * (size_t)K_gdp;
            rt->cpu_gdp_conv_slot_elems = (size_t)sh->n_gdp_blocks * 3u * (size_t)cdim;
            rt->cpu_gdp_s    = calloc(5u * rt->cpu_gdp_s_slot_elems, sizeof(float));
            rt->cpu_gdp_conv = calloc(5u * rt->cpu_gdp_conv_slot_elems, sizeof(float));
            if (!rt->cpu_gdp_s || !rt->cpu_gdp_conv) return false;
        }
        if (sh->n_mqa_blocks > 0) {
            size_t nm = (size_t)sh->n_mqa_blocks * (size_t)n_ctx;
            rt->cpu_mqa_k_fp8   = calloc(nm * (size_t)sh->head_dim, sizeof(uint8_t));
            rt->cpu_mqa_v_fp8   = calloc(nm * (size_t)sh->head_dim, sizeof(uint8_t));
            rt->cpu_mqa_scales  = calloc(nm * 4u, sizeof(float));
            rt->cpu_idx_k_fp8   = calloc(nm * (size_t)sh->idx_dim, sizeof(uint8_t));
            rt->cpu_idx_k_scale = calloc(nm, sizeof(float));
            if (!rt->cpu_mqa_k_fp8 || !rt->cpu_mqa_v_fp8 || !rt->cpu_mqa_scales ||
                !rt->cpu_idx_k_fp8 || !rt->cpu_idx_k_scale) return false;
        }
        int big_dim = sh->n_ff_dense > sh->n_ff_exp ? sh->n_ff_dense : sh->n_ff_exp;
        if (cdim > big_dim) big_dim = cdim;
        if (sh->n_head * sh->head_dim > big_dim) big_dim = sh->n_head * sh->head_dim;
        if (sh->n_embd > big_dim) big_dim = sh->n_embd;
        rt->cpu_H = malloc(sizeof(float) * (size_t)rt->max_chunk * 3u * (size_t)sh->n_embd);
        rt->cpu_scratch = malloc(sizeof(float) * (size_t)rt->max_chunk * (size_t)big_dim * 8u);
        if (!rt->cpu_H || !rt->cpu_scratch) return false;
    }

    // Advise Region 1 (exps_warm in DDR5 RAM); model.c weights_lock wires this
    // exact host range under --mlock without re-locking Region 0 VRAM weights.
    size_t map0_sz = 0;
    void *map0 = gguf_map_part(&m->gf, 0, &map0_sz);
    if (map0 && sh->warm_region_offset > 0 && sh->warm_region_offset < map0_sz) {
        uint8_t *wptr = (uint8_t *)map0 + sh->warm_region_offset;
        size_t wlen = map0_sz - (size_t)sh->warm_region_offset;
        plat_willneed(wptr, wlen);
    }

    int hot_rep = 0;
    for (int b = 0; rt->on_cuda && b < sh->n_trunk; b++) {
        if (sh->block_ffn[b] == 'E') { hot_rep = (int)sh->eff_hot[b]; break; }
    }
    // The whole expert placement: each trunk MoE layer's hot experts run on the device, the rest on the CPU workers
    // (all of them after a fallback); the MTP block's experts run where the MTP block does. The backend names the CPU
    // half only when some layer keeps experts there: an all-hot load is the device's alone.
    long exp_dev = 0, exp_cpu = 0;
    for (int b = 0; b < sh->n_trunk; b++) {
        if (sh->block_ffn[b] != 'E') continue;
        const long hot = rt->on_cuda ? (long)sh->eff_hot[b] : 0;
        exp_dev += hot;
        exp_cpu += (long)sh->n_expert - hot;
    }
    char mtp_place[64] = "";
    if (rt->mtp_bound)
        snprintf(mtp_place, sizeof mtp_place, "; MTP block: %d on the %s", sh->n_expert, rt->on_cuda ? "device" : "CPU");
    snprintf(rt->route_detail, sizeof rt->route_detail,
             "%s,mxfp4_q8_canon,fp8_dsa",
             rt->on_cuda ? NC_DEV_ROUTE : "cpu");
    fprintf(stderr, "nemochonk: %d trunk blocks (%d GDP, %d MQA, %d DenseFFN, %d Shortcut-MoE), "
                    "backend=%s, hot=%d/%d experts, -c %d -b %d -t %d, routed experts: %ld on the device, %ld on "
                    "the CPU (%d MoE layers x %d)%s\n",
            sh->n_trunk, sh->n_gdp_blocks, sh->n_mqa_blocks,
            sh->n_dense_ffn_blocks, sh->n_moe_blocks,
            rt->on_cuda ? (exp_cpu > 0 ? NC_DEV_BANNER : NC_DEV_NAME) : "cpu",
            hot_rep, sh->n_expert, rt->n_ctx, rt->n_batch, rt->n_threads,
            exp_dev, exp_cpu, sh->n_moe_blocks, sh->n_expert, mtp_place);
    return true;
}

// -----------------------------------------------------------------------------
// GPU Forward Chunk (T <= max_chunk)
// -----------------------------------------------------------------------------
static bool nc_gpu_matvec(nc_rt *rt, const nc_wt *wt, uint64_t d_x, uint64_t d_y,
                          int n_in, int n_out, int T) {
    uint64_t dw = wt->dptr;
    void *args[] = { &dw, &d_x, &d_y, &n_in, &n_out, &T };
    int kid = (wt->t->type == T_Q8_0) ? GPU_NC_K_MV_Q8 : GPU_NC_K_MV_BF16;
    unsigned gx = (unsigned)((n_out + 31) / 32);
    unsigned gy = (unsigned)((T + 7) / 8);
    return gpu_nc_launch(rt->gpu, kid, gx, gy, 1, 256, 1, 1, 0, 0, args);
}

static bool nc_gpu_hc_read(nc_rt *rt, uint64_t d_H, const nc_wt *hc_read,
                           const nc_wt *norm, uint64_t d_out, int D, int T) {
    uint64_t dr = hc_read->dptr, dn = norm->dptr;
    float eps = rt->s.rms_eps;
    void *args[] = { &d_H, &dr, &dn, &d_out, &eps, &D, &T };
    return gpu_nc_launch(rt->gpu, GPU_NC_K_HC_READ, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, args);
}

static bool nc_gpu_hc_write(nc_rt *rt, uint64_t d_H, uint64_t d_delta,
                            const nc_wt *hc_mix, const nc_wt *hc_write, int D, int T) {
    uint64_t dm = hc_mix->dptr, dw = hc_write->dptr;
    int total = T * D;
    void *args[] = { &d_H, &d_delta, &dm, &dw, &D, &T };
    return gpu_nc_launch(rt->gpu, GPU_NC_K_HC_WRITE, (unsigned)((total + 255) / 256), 1, 1, 256, 1, 1, 0, 0, args);
}

static bool nc_gpu_run_mixer(nc_rt *rt, const nc_block *blk, int pos, int T) {
    const nemochonk_shape *sh = &rt->s;
    int D = sh->n_embd;
    if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_attn_read, &blk->attn_norm, rt->d_x, D, T))
        return false;

    if (blk->mixer == 'M') {
        int H_g = sh->gdp_qk_heads;
        int K_g = sh->gdp_qk_dim;
        int V_g = sh->gdp_v_dim;
        int qdim = H_g * K_g;
        int kdim = 3 * qdim;
        int vdim = 3 * H_g * V_g;
        int gdim = H_g * V_g;
        int cdim = qdim + kdim + vdim;
        int rst  = (pos == 0) ? 1 : 0;

        if (!nc_gpu_matvec(rt, &blk->attn_q,    rt->d_x, rt->d_q,     D, qdim,  T) ||
            !nc_gpu_matvec(rt, &blk->attn_k,    rt->d_x, rt->d_k,     D, kdim,  T) ||
            !nc_gpu_matvec(rt, &blk->attn_v,    rt->d_x, rt->d_v,     D, vdim,  T) ||
            !nc_gpu_matvec(rt, &blk->attn_gate, rt->d_x, rt->d_gate,  D, gdim,  T) ||
            !nc_gpu_matvec(rt, &blk->ssm_alpha, rt->d_x, rt->d_alpha, D, H_g,   T) ||
            !nc_gpu_matvec(rt, &blk->ssm_beta,  rt->d_x, rt->d_beta,  D, 3*H_g, T))
            return false;

        uint64_t d_conv_w = blk->ssm_conv1d.dptr;
        uint64_t d_conv_s = rt->d_gdp_conv_base + (uint64_t)((size_t)blk->gdp_idx * rt->gdp_conv_layer_bytes);
        uint64_t sstride  = (uint64_t)rt->gdp_slot_bytes;
        int sl_in         = rt->gdp_live_slot;
        int vring         = rt->in_verify ? 1 : 0;
        void *ac[] = { &rt->d_q, &rt->d_k, &rt->d_v, &d_conv_w, &d_conv_s,
                       &sstride, &sl_in, &vring, &rt->d_conv_out,
                       &qdim, &kdim, &vdim, &T, &rst };
        if (!gpu_nc_launch(rt->gpu, GPU_NC_K_GDP_CONV, (unsigned)((cdim + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ac))
            return false;

        uint64_t d_a  = blk->ssm_a.dptr;
        uint64_t d_dt = blk->ssm_dt.dptr;
        void *ap[] = { &rt->d_conv_out, &rt->d_alpha, &rt->d_beta, &d_a, &d_dt,
                       &rt->d_qn, &rt->d_kn, &rt->d_vn, &rt->d_dec, &rt->d_bet,
                       &H_g, &K_g, &V_g, &T };
        if (!gpu_nc_launch(rt->gpu, GPU_NC_K_GDP_PREP, (unsigned)H_g, (unsigned)T, 1, 32, 1, 1, 0, 0, ap))
            return false;

        uint64_t d_on = blk->ssm_norm.dptr;
        uint64_t d_S  = rt->d_gdp_s_base + (uint64_t)((size_t)blk->gdp_idx * rt->gdp_s_layer_bytes);
        float eps = sh->rms_eps;
        void *ar[] = { &rt->d_qn, &rt->d_kn, &rt->d_vn, &rt->d_dec, &rt->d_bet,
                       &rt->d_gate, &d_on, &d_S, &sstride, &sl_in, &vring,
                       &rt->d_ff_mid, &eps, &H_g, &K_g, &V_g, &T, &rst };
        if (!gpu_nc_launch(rt->gpu, GPU_NC_K_GDP_RECUR, (unsigned)H_g, 1, 1, 32, 8, 1, 0, 0, ar))
            return false;

        if (!nc_gpu_matvec(rt, &blk->attn_output, rt->d_ff_mid, rt->d_delta, gdim, D, T))
            return false;
    } else {
        int nh = sh->n_head;
        int hd = sh->head_dim;
        int qdim = nh * hd;
        int ih = sh->idx_heads;
        int id = sh->idx_dim;
        int itop = sh->idx_topk;
        float ln_eps = sh->ln_eps;

        if (!nc_gpu_matvec(rt, &blk->attn_q, rt->d_x, rt->d_q, D, qdim, T) ||
            !nc_gpu_matvec(rt, &blk->attn_k, rt->d_x, rt->d_k, D, hd,   T) ||
            !nc_gpu_matvec(rt, &blk->attn_v, rt->d_x, rt->d_v, D, hd,   T) ||
            !nc_gpu_matvec(rt, &blk->idx_wk, rt->d_x, rt->d_idx_k_raw, D, id, T))
            return false;

        uint64_t dikw = blk->idx_k_norm_w.dptr, dikb = blk->idx_k_norm_b.dptr;
        void *akln[] = { &rt->d_idx_k_raw, &dikw, &dikb, &rt->d_idx_k_ln, &ln_eps, &id, &T };
        if (!gpu_nc_launch(rt->gpu, GPU_NC_K_LAYERNORM, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, akln))
            return false;

        size_t mi = (size_t)blk->mqa_idx;
        uint64_t dk_fp8  = rt->d_mqa_k_fp8_base   + (uint64_t)(mi * rt->mqa_k_fp8_layer_bytes);
        uint64_t dv_fp8  = rt->d_mqa_v_fp8_base   + (uint64_t)(mi * rt->mqa_v_fp8_layer_bytes);
        uint64_t dkv_sc  = rt->d_mqa_scales_base  + (uint64_t)(mi * rt->mqa_scales_layer_bytes);
        uint64_t dik_fp8 = rt->d_idx_k_fp8_base   + (uint64_t)(mi * rt->idx_k_fp8_layer_bytes);
        uint64_t dik_sc  = rt->d_idx_k_scale_base + (uint64_t)(mi * rt->idx_k_scale_layer_bytes);

        void *as[] = { &rt->d_k, &rt->d_v, &rt->d_idx_k_ln,
                       &dk_fp8, &dv_fp8, &dkv_sc, &dik_fp8, &dik_sc,
                       &hd, &id, &pos, &T };
        if (!gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_STORE_FP8, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, as))
            return false;

        // Stage 1 DSA Indexer runs only for rows whose visible history exceeds idx_topk
        int t_sp0 = (pos + 1 > itop) ? 0 : (itop - pos);
        if (t_sp0 < T) {
            int n_q = T - t_sp0;
            uint64_t dx_sp = rt->d_x + (uint64_t)((size_t)t_sp0 * (size_t)D * sizeof(float));
            uint64_t diqw = blk->idx_q_norm_w.dptr, diqb = blk->idx_q_norm_b.dptr;
            void *aqln[] = { &dx_sp, &diqw, &diqb, &rt->d_idx_u_ln, &ln_eps, &D, &n_q };
            if (!gpu_nc_launch(rt->gpu, GPU_NC_K_LAYERNORM, (unsigned)n_q, 1, 1, 256, 1, 1, 0, 0, aqln) ||
                !nc_gpu_matvec(rt, &blk->idx_wq_b, rt->d_idx_u_ln, rt->d_idx_q_raw, D, ih * id, n_q) ||
                !nc_gpu_matvec(rt, &blk->idx_proj, dx_sp, rt->d_idx_w_raw, D, ih, n_q))
                return false;

            void *apq[] = { &rt->d_idx_q_raw, &rt->d_idx_w_raw, &rt->d_idx_q_e4m3, &rt->d_idx_w_sc,
                            &ih, &id, &n_q };
            if (!gpu_nc_launch(rt->gpu, GPU_NC_K_DSA_PREP_Q, (unsigned)n_q, 1, 1, 256, 1, 1, 0, 0, apq))
                return false;

            int qb_step = (ih * id <= 512 && ih <= 8) ? 16 : 1;
            int sc_stride = rt->n_ctx;
            for (int q0 = 0; q0 < n_q; q0 += qb_step) {
                int nbq = (n_q - q0) < qb_step ? (n_q - q0) : qb_step;
                int t0  = t_sp0 + q0;
                int base_slen = pos + t0 + 1;
                int max_slen  = base_slen + nbq - 1;
                uint64_t dq_r = rt->d_idx_q_e4m3 + (uint64_t)((size_t)q0 * (size_t)(ih * id) * sizeof(float));
                uint64_t dw_r = rt->d_idx_w_sc   + (uint64_t)((size_t)q0 * (size_t)ih * sizeof(float));
                uint64_t dsel = rt->d_sel_keys   + (uint64_t)((size_t)t0 * (size_t)itop * sizeof(int32_t));

                void *asc[] = { &dq_r, &dw_r, &dik_fp8, &dik_sc, &rt->d_dsa_scores,
                                &ih, &id, &base_slen, &sc_stride, &nbq };
                void *atk[] = { &rt->d_dsa_scores, &dsel, &base_slen, &sc_stride, &itop };
                if (!gpu_nc_launch(rt->gpu, GPU_NC_K_DSA_SCORE, (unsigned)((max_slen + 7) / 8), 1, 1, 32, 8, 1, 0, 0, asc) ||
                    !gpu_nc_launch(rt->gpu, GPU_NC_K_DSA_TOPK, (unsigned)nbq, 1, 1, 256, 1, 1, 0, 0, atk))
                    return false;

                if (rt->tap_on && blk->mqa_idx == rt->tap_mqa_idx) {
                    int qb_hit = rt->tap_pos - (pos + t0);
                    if (qb_hit >= 0 && qb_hit < nbq) {
                        int slen = base_slen + qb_hit;
                        uint64_t dsc_hit  = rt->d_dsa_scores + (uint64_t)((size_t)qb_hit * (size_t)sc_stride * sizeof(float));
                        uint64_t dsel_hit = dsel + (uint64_t)((size_t)qb_hit * (size_t)itop * sizeof(int32_t));
                        if (!gpu_nc_sync_stream(rt->gpu, 0)) return false;
                        if (rt->tap_scores && rt->tap_score_cap > 0) {
                            int ncp = slen < rt->tap_score_cap ? slen : rt->tap_score_cap;
                            if (!gpu_nc_dtoh(rt->gpu, rt->tap_scores, dsc_hit, sizeof(float) * (size_t)ncp))
                                return false;
                        }
                        if (rt->tap_keys && rt->tap_keys_cap > 0) {
                            int ncp = itop < rt->tap_keys_cap ? itop : rt->tap_keys_cap;
                            if (!gpu_nc_dtoh(rt->gpu, rt->tap_keys, dsel_hit, sizeof(int32_t) * (size_t)ncp))
                                return false;
                        }
                    }
                }
            }
        }

        unsigned smem_b = (unsigned)(sizeof(float) * (size_t)(itop + 16));
        void *am[] = { &rt->d_q, &dk_fp8, &dv_fp8, &dkv_sc, &rt->d_sel_keys, &rt->d_ff_mid,
                       &nh, &hd, &itop, &pos, &T };
        if (!gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_SPARSE, (unsigned)nh, (unsigned)T, 1, 256, 1, 1, smem_b, 0, am))
            return false;

        if (!nc_gpu_matvec(rt, &blk->attn_output, rt->d_ff_mid, rt->d_delta, qdim, D, T))
            return false;
    }

    return nc_gpu_hc_write(rt, rt->d_H, rt->d_delta, &blk->hc_attn_mix, &blk->hc_attn_write, D, T);
}

static bool nc_forward_chunk_cuda(nc_rt *rt, model_t *m, const int32_t *tokens,
                                  int T, int pos, int chunk_row_off,
                                  bool want_logits, bool keep_all,
                                  float *logits_dst) {
    const nemochonk_shape *sh = &rt->s;
    int D = sh->n_embd;
    gpu_nc *g = rt->gpu;

    if (!gpu_nc_htod_async(g, rt->d_toks, tokens, sizeof(int32_t) * (size_t)T, 0))
        return false;

    uint64_t d_emb = rt->tok_embd.dptr;
    int emb_type = rt->tok_embd.t->type;
    void *ae[] = { &rt->d_toks, &d_emb, &emb_type, &rt->d_H, &D, &T };
    if (!gpu_nc_launch(g, GPU_NC_K_EMBED, (unsigned)((D + 255) / 256), (unsigned)T, 1, 256, 1, 1, 0, 0, ae))
        return false;

    nc_warm_pick *warm_picks = (nc_warm_pick *)rt->warm_picks_buf;
    nc_warm_group warm_groups[NEMOCHONK_MAX_EXPERTS];

    for (int b = 0; b < sh->n_trunk; b++) {
        const nc_block *blk = &rt->blks[b];

        if (blk->ffn != 'E') {
            if (!nc_gpu_run_mixer(rt, blk, pos, T)) return false;
            if (blk->ffn == '-') {
                int n_ff = sh->n_ff_dense;
                int tot_ff = T * n_ff;
                if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_ffn_read, &blk->ffn_norm, rt->d_x, D, T) ||
                    !nc_gpu_matvec(rt, &blk->ffn_up, rt->d_x, rt->d_ff_mid, D, n_ff, T))
                    return false;
                void *aa[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_ff };
                if (!gpu_nc_launch(g, GPU_NC_K_CRELU2, (unsigned)((tot_ff + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aa) ||
                    !nc_gpu_matvec(rt, &blk->ffn_down, rt->d_ff_mid, rt->d_delta, n_ff, D, T) ||
                    !nc_gpu_hc_write(rt, rt->d_H, rt->d_delta, &blk->hc_ffn_mix, &blk->hc_ffn_write, D, T))
                    return false;
            }
            continue;
        }

        // Shortcut-MoE block:
        // Step 1: Pre-mixer shortcut read + router + latent down + canonical Q8 quant
        int E = sh->n_expert;
        int K_u = sh->n_expert_used;
        int lat = sh->moe_latent;
        int n_ff_e = sh->n_ff_exp;
        int eh = (int)sh->eff_hot[b];
        int total_picks = T * K_u;
        size_t zq_bytes = sizeof(nc_q8_block) * (size_t)T * (size_t)(lat >> 5);

        if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_moe_read, &blk->ffn_pre_exp_norm, rt->d_short, D, T) ||
            !nc_gpu_matvec(rt, &blk->ffn_gate_inp, rt->d_short, rt->d_moe_logits, D, E, T) ||
            !nc_gpu_matvec(rt, &blk->ffn_latent_down, rt->d_short, rt->d_moe_z, D, lat, T))
            return false;

        uint64_t d_rb = blk->exp_probs_b.dptr;
        uint64_t d_pm = blk->d_perm;
        float rscale = sh->routed_scale;
        void *ar[] = { &rt->d_moe_logits, &d_rb, &d_pm, &rt->d_moe_z,
                       &rt->d_moe_slots, &rt->d_moe_weights, &rt->d_moe_zq,
                       &rscale, &E, &K_u, &lat, &T };
        if (!gpu_nc_launch(g, GPU_NC_K_MOE_ROUTE, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, ar))
            return false;

        // Pull tiny routing table + canonical Q8 latent buffer to host
        if (!gpu_nc_sync_stream(g, 0) ||
            !gpu_nc_dtoh(g, rt->h_slots, rt->d_moe_slots, sizeof(uint16_t) * (size_t)total_picks) ||
            !gpu_nc_dtoh(g, rt->h_zq, rt->d_moe_zq, zq_bytes))
            return false;

        int n_hot_tasks = 0;
        int n_warm_picks = 0;
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < K_u; k++) {
                int sl = (int)rt->h_slots[t * K_u + k];
                if (sl < eh) {
                    rt->h_hot_tasks[n_hot_tasks++] = (nc_hot_task){ t, k, sl, 0 };
                } else {
                    warm_picks[n_warm_picks++] = (nc_warm_pick){ sl, t, k };
                }
            }
        }

        // Step 2A (ASYNC ON GPU stream 0): Queue paired sequence mixer (GDP/MQA),
        // post-mixer shared expert, AND all hot MXFP4 experts BEFORE launching CPU pool!
        if (n_hot_tasks > 0) {
            if (!gpu_nc_htod_async(g, rt->d_hot_tasks, rt->h_hot_tasks,
                                   sizeof(nc_hot_task) * (size_t)n_hot_tasks, 0))
                return false;
        }
        if (!nc_gpu_run_mixer(rt, blk, pos, T))
            return false;

        int tot_sh = T * n_ff_e;
        if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_ffn_read, &blk->ffn_norm, rt->d_x, D, T) ||
            !nc_gpu_matvec(rt, &blk->ffn_up_shexp, rt->d_x, rt->d_ff_mid, D, n_ff_e, T))
            return false;
        void *ash[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_sh };
        if (!gpu_nc_launch(g, GPU_NC_K_CRELU2, (unsigned)((tot_sh + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ash) ||
            !nc_gpu_matvec(rt, &blk->ffn_down_shexp, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T))
            return false;

        if (n_hot_tasks > 0) {
            uint64_t dw1 = blk->d_w1_hot;
            void *ah1[] = { &dw1, &rt->d_moe_zq, &rt->d_hot_tasks, &rt->d_hot_h, &lat, &n_ff_e, &n_hot_tasks };
            int qblks = n_hot_tasks * (n_ff_e >> 5);
            void *ahq[] = { &rt->d_hot_h, &rt->d_hot_hq, &n_ff_e, &n_hot_tasks };
            if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, (unsigned)((n_ff_e + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah1) ||
                !gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((qblks + 63) / 64), 1, 1, 64, 1, 1, 0, 0, ahq))
                return false;
        }

        // Step 2B (DUAL-BUS CONCURRENT: async PCIe 5.0 x8 stream 1 + CPU AVX-512 DDR5 workers):
        if (n_warm_picks > 0) {
            int n_groups = nc_build_warm_groups(warm_picks, n_warm_picks, warm_groups);
            int n_stream = (rt->pcie_frac > 0.0f && rt->d_pcie_w1)
                         ? (int)ceilf(rt->pcie_frac * (float)n_groups) : 0;
            if (n_stream > n_groups) n_stream = n_groups;

            int nw0 = n_stream < NC_PCIE_STAGE_SLOTS ? n_stream : NC_PCIE_STAGE_SLOTS;
            int n_pt0 = 0;
            size_t w1b = rt->w1_slice_bytes, w2b = rt->w2_slice_bytes;
            uint64_t d_ph  = rt->d_hot_h  + (uint64_t)((size_t)n_hot_tasks * (size_t)n_ff_e * sizeof(float));
            uint64_t d_phq = rt->d_hot_hq + (uint64_t)((size_t)n_hot_tasks * (size_t)(n_ff_e >> 5) * sizeof(nc_q8_block));

            // Launch Wave 0 on async CUDA stream 1 BEFORE starting CPU worker pool!
            if (nw0 > 0) {
                for (int s = 0; s < nw0; s++) {
                    nc_warm_group grp = warm_groups[s];
                    uint8_t *hw1 = rt->h_pcie_w1 + (size_t)s * w1b;
                    uint8_t *hw2 = rt->h_pcie_w2 + (size_t)s * w2b;
                    memcpy(hw1, nc_host_expert_ptr(rt, b, false, grp.slot), w1b);
                    memcpy(hw2, nc_host_expert_ptr(rt, b, true,  grp.slot), w2b);
                    if (!gpu_nc_htod_async(g, rt->d_pcie_w1 + (uint64_t)((size_t)s * w1b), hw1, w1b, 1) ||
                        !gpu_nc_htod_async(g, rt->d_pcie_w2 + (uint64_t)((size_t)s * w2b), hw2, w2b, 1))
                        return false;
                    for (int j = 0; j < grp.count; j++) {
                        nc_warm_pick pk = warm_picks[grp.start + j];
                        rt->h_pcie_tasks[n_pt0++] = (nc_hot_task){
                            (uint16_t)pk.tok_idx, (uint16_t)pk.pick_k, (uint16_t)s, 0
                        };
                    }
                }
                if (!gpu_nc_htod_async(g, rt->d_pcie_tasks, rt->h_pcie_tasks,
                                       sizeof(nc_hot_task) * (size_t)n_pt0, 1))
                    return false;
                int pqblks = n_pt0 * (n_ff_e >> 5);
                void *ap1[] = { &rt->d_pcie_w1, &rt->d_moe_zq, &rt->d_pcie_tasks, &d_ph, &lat, &n_ff_e, &n_pt0 };
                void *apq[] = { &d_ph, &d_phq, &n_ff_e, &n_pt0 };
                if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, (unsigned)((n_ff_e + 31) / 32), (unsigned)n_pt0, 1, 256, 1, 1, 0, 1, ap1) ||
                    !gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((pqblks + 63) / 64), 1, 1, 64, 1, 1, 0, 1, apq))
                    return false;
            }

            if (n_stream < n_groups) {
                int n_cpu_groups = n_groups - n_stream;
                nc_warm_job wjob = {
                    .rt = rt, .blk_id = b, .picks = warm_picks, .groups = warm_groups,
                    .zq_all = rt->h_zq, .exp_out = rt->h_exp_out,
                    .n_groups = n_groups, .next_gi = n_stream
                };
                if (m->tp && n_cpu_groups > 1) {
                    int nw = tpool_size(m->tp);
                    if (nw > n_cpu_groups) nw = n_cpu_groups;
                    tpool_run(m->tp, nc_warm_group_worker, &wjob, nw);
                } else {
                    nc_warm_group_worker(&wjob, 0, 1);
                }

                size_t row_b = sizeof(float) * (size_t)lat;
                if (!gpu_nc_htod_async(g, rt->d_exp_out, rt->h_exp_out,
                                       (size_t)total_picks * row_b, 0))
                    return false;
            }

            if (n_hot_tasks > 0) {
                uint64_t dw2 = blk->d_w2_hot;
                void *ah2[] = { &dw2, &rt->d_hot_hq, &rt->d_hot_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_hot_tasks };
                if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W2, (unsigned)((lat + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah2))
                    return false;
            }

            if (nw0 > 0) {
                if (!gpu_nc_sync_stream(g, 1)) return false;
                void *ap2[] = { &rt->d_pcie_w2, &d_phq, &rt->d_pcie_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_pt0 };
                if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W2, (unsigned)((lat + 31) / 32), (unsigned)n_pt0, 1, 256, 1, 1, 0, 0, ap2))
                    return false;
            }

            for (int goff = NC_PCIE_STAGE_SLOTS; goff < n_stream; goff += NC_PCIE_STAGE_SLOTS) {
                int nwk = (n_stream - goff) < NC_PCIE_STAGE_SLOTS ? (n_stream - goff) : NC_PCIE_STAGE_SLOTS;
                int n_ptk = 0;
                for (int s = 0; s < nwk; s++) {
                    nc_warm_group grp = warm_groups[goff + s];
                    uint8_t *hw1 = rt->h_pcie_w1 + (size_t)s * w1b;
                    uint8_t *hw2 = rt->h_pcie_w2 + (size_t)s * w2b;
                    memcpy(hw1, nc_host_expert_ptr(rt, b, false, grp.slot), w1b);
                    memcpy(hw2, nc_host_expert_ptr(rt, b, true,  grp.slot), w2b);
                    if (!gpu_nc_htod_async(g, rt->d_pcie_w1 + (uint64_t)((size_t)s * w1b), hw1, w1b, 0) ||
                        !gpu_nc_htod_async(g, rt->d_pcie_w2 + (uint64_t)((size_t)s * w2b), hw2, w2b, 0))
                        return false;
                    for (int j = 0; j < grp.count; j++) {
                        nc_warm_pick pk = warm_picks[grp.start + j];
                        rt->h_pcie_tasks[n_ptk++] = (nc_hot_task){
                            (uint16_t)pk.tok_idx, (uint16_t)pk.pick_k, (uint16_t)s, 0
                        };
                    }
                }
                if (!gpu_nc_htod_async(g, rt->d_pcie_tasks, rt->h_pcie_tasks,
                                       sizeof(nc_hot_task) * (size_t)n_ptk, 0))
                    return false;
                int pqblks = n_ptk * (n_ff_e >> 5);
                void *ap1[] = { &rt->d_pcie_w1, &rt->d_moe_zq, &rt->d_pcie_tasks, &d_ph, &lat, &n_ff_e, &n_ptk };
                void *apq[] = { &d_ph, &d_phq, &n_ff_e, &n_ptk };
                void *ap2[] = { &rt->d_pcie_w2, &d_phq, &rt->d_pcie_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_ptk };
                if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, (unsigned)((n_ff_e + 31) / 32), (unsigned)n_ptk, 1, 256, 1, 1, 0, 0, ap1) ||
                    !gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((pqblks + 63) / 64), 1, 1, 64, 1, 1, 0, 0, apq) ||
                    !gpu_nc_launch(g, GPU_NC_K_MXFP4_W2, (unsigned)((lat + 31) / 32), (unsigned)n_ptk, 1, 256, 1, 1, 0, 0, ap2) ||
                    !gpu_nc_sync_stream(g, 0))
                    return false;
            }
        } else if (n_hot_tasks > 0) {
            uint64_t dw2 = blk->d_w2_hot;
            void *ah2[] = { &dw2, &rt->d_hot_hq, &rt->d_hot_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_hot_tasks };
            if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W2, (unsigned)((lat + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah2))
                return false;
        }

        // Step 3: Deterministic top-K combination in k = 0..K_u-1 order -> norm -> latent_up -> add -> hc_write
        int tot_lat = T * lat;
        void *acb[] = { &rt->d_exp_out, &rt->d_moe_weights, &rt->d_moe_z, &K_u, &lat, &T };
        uint64_t drn = blk->ffn_routed_norm.dptr;
        float eps = sh->rms_eps;
        void *arn[] = { &rt->d_moe_z, &drn, &rt->d_moe_z, &eps, &lat, &T };
        int tot_d = T * D;
        void *aad[] = { &rt->d_delta, &rt->d_delta2, &tot_d };
        if (!gpu_nc_launch(g, GPU_NC_K_MOE_COMB, (unsigned)((tot_lat + 255) / 256), 1, 1, 256, 1, 1, 0, 0, acb) ||
            !gpu_nc_launch(g, GPU_NC_K_RMSNORM, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, arn) ||
            !nc_gpu_matvec(rt, &blk->ffn_latent_up, rt->d_moe_z, rt->d_delta2, lat, D, T) ||
            !gpu_nc_launch(g, GPU_NC_K_ADD, (unsigned)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aad) ||
            !nc_gpu_hc_write(rt, rt->d_H, rt->d_delta, &blk->hc_ffn_mix, &blk->hc_ffn_write, D, T))
            return false;
    }

    if (rt->mtp_bound) {
        uint64_t d_th_dst = rt->d_target_h + (uint64_t)(sizeof(float) * (size_t)chunk_row_off * (size_t)D);
        if (!nc_gpu_hc_read(rt, rt->d_H, &rt->hc_head_read, &rt->output_norm, d_th_dst, D, T))
            return false;
    }

    if (!want_logits && !keep_all) {
        return gpu_nc_sync_stream(g, 0);
    }

    int n_emit = keep_all ? T : 1;
    uint64_t d_H_src = keep_all
        ? rt->d_H
        : (rt->d_H + (uint64_t)(sizeof(float) * (size_t)(T - 1) * 3u * (size_t)D));
    for (int e0 = 0; e0 < n_emit; e0 += 64) {
        int ne = (n_emit - e0) < 64 ? (n_emit - e0) : 64;
        uint64_t d_H_sub = d_H_src + (uint64_t)(sizeof(float) * (size_t)e0 * 3u * (size_t)D);
        if (!nc_gpu_hc_read(rt, d_H_sub, &rt->hc_head_read, &rt->output_norm, rt->d_x, D, ne) ||
            !nc_gpu_matvec(rt, &rt->output, rt->d_x, rt->d_logits, D, sh->n_vocab, ne) ||
            !gpu_nc_sync_stream(g, 0) ||
            !gpu_nc_dtoh(g, logits_dst + (size_t)e0 * (size_t)sh->n_vocab,
                         rt->d_logits, sizeof(float) * (size_t)ne * (size_t)sh->n_vocab))
            return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// CPU Fallback Forward Chunk (--gpu off or host without sm_120 GPU)
// -----------------------------------------------------------------------------
static void nc_cpu_hc_read(const float *H, const uint16_t *r_bf16, const uint16_t *n_bf16,
                           float *x_out, float eps, int D, int T) {
    float r0 = bf16_to_f32(r_bf16[0]);
    float r1 = bf16_to_f32(r_bf16[1]);
    float r2 = bf16_to_f32(r_bf16[2]);
    for (int t = 0; t < T; t++) {
        const float *H0 = H + (size_t)t * 3u * (size_t)D;
        const float *H1 = H0 + D;
        const float *H2 = H1 + D;
        float *xo = x_out + (size_t)t * (size_t)D;
        double ss = 0.0;
        for (int d = 0; d < D; d++) {
            float u = ((r0 * H0[d]) + (r1 * H1[d])) + (r2 * H2[d]);
            xo[d] = u;
            ss += (double)u * (double)u;
        }
        float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
        for (int d = 0; d < D; d++) xo[d] = (xo[d] * inv) * bf16_to_f32(n_bf16[d]);
    }
}

static void nc_cpu_rmsnorm(const float *x_in, const uint16_t *n_bf16, float *x_out,
                           float eps, int C, int T) {
    for (int t = 0; t < T; t++) {
        const float *xi = x_in + (size_t)t * (size_t)C;
        float *xo = x_out + (size_t)t * (size_t)C;
        double ss = 0.0;
        for (int c = 0; c < C; c++) ss += (double)xi[c] * (double)xi[c];
        float inv = 1.0f / sqrtf((float)(ss / (double)C) + eps);
        for (int c = 0; c < C; c++) xo[c] = (xi[c] * inv) * bf16_to_f32(n_bf16[c]);
    }
}

static void nc_cpu_hc_write(float *H, const float *delta, const float *M,
                            const uint16_t *w_bf16, int D, int T) {
    float w0 = bf16_to_f32(w_bf16[0]);
    float w1 = bf16_to_f32(w_bf16[1]);
    float w2 = bf16_to_f32(w_bf16[2]);
    for (int t = 0; t < T; t++) {
        float *H0 = H + (size_t)t * 3u * (size_t)D;
        float *H1 = H0 + D;
        float *H2 = H1 + D;
        const float *del = delta + (size_t)t * (size_t)D;
        for (int d = 0; d < D; d++) {
            float h0 = H0[d], h1 = H1[d], h2 = H2[d], dv = del[d];
            H0[d] = (((M[0] * h0) + (M[1] * h1)) + (M[2] * h2)) + (w0 * dv);
            H1[d] = (((M[3] * h0) + (M[4] * h1)) + (M[5] * h2)) + (w1 * dv);
            H2[d] = (((M[6] * h0) + (M[7] * h1)) + (M[8] * h2)) + (w2 * dv);
        }
    }
}

static bool nc_forward_chunk_cpu(nc_rt *rt, model_t *m, const int32_t *tokens,
                                 int T, int pos, int chunk_row_off,
                                 bool want_logits, bool keep_all,
                                 float *logits_dst) {
    const nemochonk_shape *sh = &rt->s;
    const int D = sh->n_embd;
    float *H = rt->cpu_H;

    // 1. Token embeddings -> 3 streams
    size_t emb_rb = ggml_row_size(rt->tok_embd.t->type, D);
    for (int t = 0; t < T; t++) {
        float *H0 = H + (size_t)t * 3u * (size_t)D;
        dequant_row(rt->tok_embd.t->type, (const uint8_t *)rt->tok_embd.t->data + (size_t)tokens[t] * emb_rb, H0, D);
        memcpy(H0 + D,     H0, sizeof(float) * (size_t)D);
        memcpy(H0 + 2 * D, H0, sizeof(float) * (size_t)D);
    }

    int H_g = sh->gdp_qk_heads, K_g = sh->gdp_qk_dim, V_g = sh->gdp_v_dim;
    int qdim_g = H_g * K_g, kdim_g = 3 * qdim_g, vdim_g = 3 * H_g * V_g;
    int cdim_g = qdim_g + kdim_g + vdim_g;
    int qdim_m = sh->n_head * sh->head_dim;
    int max_q = qdim_m > qdim_g ? qdim_m : (qdim_g > 0 ? qdim_g : D);
    int max_ff = sh->n_ff_dense > sh->n_ff_exp ? sh->n_ff_dense : (sh->n_ff_exp > 0 ? sh->n_ff_exp : D);

    float *x_buf     = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *short_buf = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *delta     = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *delta2    = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *q_buf     = malloc(sizeof(float) * (size_t)T * (size_t)max_q);
    float *k_buf     = malloc(sizeof(float) * (size_t)T * (size_t)(kdim_g > sh->head_dim ? kdim_g : sh->head_dim + 16));
    float *v_buf     = malloc(sizeof(float) * (size_t)T * (size_t)(vdim_g > sh->head_dim ? vdim_g : sh->head_dim + 16));
    float *ff_buf    = malloc(sizeof(float) * (size_t)T * (size_t)(max_ff > max_q ? max_ff : max_q));
    if (!x_buf || !short_buf || !delta || !delta2 || !q_buf || !k_buf || !v_buf || !ff_buf) {
        free(x_buf); free(short_buf); free(delta); free(delta2);
        free(q_buf); free(k_buf); free(v_buf); free(ff_buf);
        return false;
    }

    nc_warm_pick *warm_picks = (nc_warm_pick *)rt->warm_picks_buf;
    nc_warm_group warm_groups[NEMOCHONK_MAX_EXPERTS];

    for (int b = 0; b < sh->n_trunk; b++) {
        const nc_block *blk = &rt->blks[b];
        if (blk->ffn == 'E') {
            nc_cpu_hc_read(H, (const uint16_t *)blk->hc_moe_read.t->data,
                           (const uint16_t *)blk->ffn_pre_exp_norm.t->data,
                           short_buf, sh->rms_eps, D, T);
        }

        // Mixer
        nc_cpu_hc_read(H, (const uint16_t *)blk->hc_attn_read.t->data,
                       (const uint16_t *)blk->attn_norm.t->data,
                       x_buf, sh->rms_eps, D, T);
        if (blk->mixer == 'M') {
            int gdim = H_g * V_g;
            float *gate_b  = malloc(sizeof(float) * (size_t)T * (size_t)gdim);
            float *alpha_b = malloc(sizeof(float) * (size_t)T * (size_t)H_g);
            float *beta_b  = malloc(sizeof(float) * (size_t)T * 3u * (size_t)H_g);
            float *conv_o  = malloc(sizeof(float) * (size_t)T * (size_t)cdim_g);
            float *qn      = malloc(sizeof(float) * (size_t)T * (size_t)qdim_g);
            float *kn      = malloc(sizeof(float) * (size_t)T * (size_t)kdim_g);
            float *vn      = malloc(sizeof(float) * (size_t)T * (size_t)vdim_g);
            float *dec     = malloc(sizeof(float) * (size_t)T * (size_t)H_g);
            float *bet     = malloc(sizeof(float) * (size_t)T * 3u * (size_t)H_g);
            if (!gate_b || !alpha_b || !beta_b || !conv_o || !qn || !kn || !vn || !dec || !bet) {
                free(gate_b); free(alpha_b); free(beta_b); free(conv_o);
                free(qn); free(kn); free(vn); free(dec); free(bet);
                free(x_buf); free(short_buf); free(delta); free(delta2);
                free(q_buf); free(k_buf); free(v_buf); free(ff_buf);
                return false;
            }
            nc_cpu_matvec(m->tp, blk->attn_q.t,    x_buf, q_buf,   D, qdim_g,  T);
            nc_cpu_matvec(m->tp, blk->attn_k.t,    x_buf, k_buf,   D, kdim_g,  T);
            nc_cpu_matvec(m->tp, blk->attn_v.t,    x_buf, v_buf,   D, vdim_g,  T);
            nc_cpu_matvec(m->tp, blk->attn_gate.t, x_buf, gate_b,  D, gdim,    T);
            nc_cpu_matvec(m->tp, blk->ssm_alpha.t, x_buf, alpha_b, D, H_g,     T);
            nc_cpu_matvec(m->tp, blk->ssm_beta.t,  x_buf, beta_b,  D, 3 * H_g, T);

            int sl_in = rt->gdp_live_slot;
            float *cs_in = rt->cpu_gdp_conv
                         + (size_t)sl_in * rt->cpu_gdp_conv_slot_elems
                         + (size_t)blk->gdp_idx * 3u * (size_t)cdim_g;
            const uint16_t *cw = (const uint16_t *)blk->ssm_conv1d.t->data;
            for (int c = 0; c < cdim_g; c++) {
                float w0 = bf16_to_f32(cw[c * 4 + 0]), w1 = bf16_to_f32(cw[c * 4 + 1]);
                float w2 = bf16_to_f32(cw[c * 4 + 2]), w3 = bf16_to_f32(cw[c * 4 + 3]);
                float h0 = (pos == 0) ? 0.0f : cs_in[c];
                float h1 = (pos == 0) ? 0.0f : cs_in[cdim_g + c];
                float h2 = (pos == 0) ? 0.0f : cs_in[2 * cdim_g + c];
                for (int t = 0; t < T; t++) {
                    float zt = (c < qdim_g) ? q_buf[t * qdim_g + c]
                             : (c < qdim_g + kdim_g) ? k_buf[t * kdim_g + (c - qdim_g)]
                             : v_buf[t * vdim_g + (c - qdim_g - kdim_g)];
                    float acc = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * zt));
                    conv_o[t * cdim_g + c] = nc_silu_val(acc);
                    h0 = h1; h1 = h2; h2 = zt;
                    if (rt->in_verify) {
                        int dsl = (sl_in + 1 + t) % 5;
                        float *cs_dst = rt->cpu_gdp_conv
                                      + (size_t)dsl * rt->cpu_gdp_conv_slot_elems
                                      + (size_t)blk->gdp_idx * 3u * (size_t)cdim_g;
                        cs_dst[c] = h0; cs_dst[cdim_g + c] = h1; cs_dst[2 * cdim_g + c] = h2;
                    }
                }
                if (!rt->in_verify) {
                    cs_in[c] = h0; cs_in[cdim_g + c] = h1; cs_in[2 * cdim_g + c] = h2;
                }
            }

            const float *sa = (const float *)blk->ssm_a.t->data;
            const uint16_t *sdt = (const uint16_t *)blk->ssm_dt.t->data;
            for (int t = 0; t < T; t++) {
                const float *cr = conv_o + (size_t)t * (size_t)cdim_g;
                for (int h = 0; h < H_g; h++) {
                    const float *qs = cr + h * K_g;
                    float *qd = qn + ((size_t)t * (size_t)H_g + (size_t)h) * (size_t)K_g;
                    double qss = 0.0;
                    for (int p = 0; p < K_g; p++) qss += (double)qs[p] * (double)qs[p];
                    float qsc = 1.0f / (sqrtf((float)qss + 1e-6f) * sqrtf((float)K_g));
                    for (int p = 0; p < K_g; p++) qd[p] = qs[p] * qsc;

                    for (int u = 0; u < 3; u++) {
                        const float *ks = cr + qdim_g + (u * H_g + h) * K_g;
                        float *kd = kn + (((size_t)t * 3u + (size_t)u) * (size_t)H_g + (size_t)h) * (size_t)K_g;
                        double kss = 0.0;
                        for (int p = 0; p < K_g; p++) kss += (double)ks[p] * (double)ks[p];
                        float ksc = 1.0f / sqrtf((float)kss + 1e-6f);
                        for (int p = 0; p < K_g; p++) kd[p] = ks[p] * ksc;

                        const float *vs = cr + qdim_g + kdim_g + (u * H_g + h) * V_g;
                        float *vd = vn + (((size_t)t * 3u + (size_t)u) * (size_t)H_g + (size_t)h) * (size_t)V_g;
                        memcpy(vd, vs, sizeof(float) * (size_t)V_g);
                        bet[(t * 3 + u) * H_g + h] = nc_sigmoid_val(beta_b[t * 3 * H_g + u * H_g + h]);
                    }
                    float g_val = sa[h] * nc_softplus_val(alpha_b[t * H_g + h] + bf16_to_f32(sdt[h]));
                    dec[t * H_g + h] = p_expf(g_val);
                }
            }

            size_t s_l_elems = (size_t)H_g * (size_t)V_g * (size_t)K_g;
            float *S_in = rt->cpu_gdp_s + (size_t)sl_in * rt->cpu_gdp_s_slot_elems + (size_t)blk->gdp_idx * s_l_elems;
            if (!rt->in_verify) {
                nc_gdp_step_ref_cpu(qn, kn, vn, dec, bet, gate_b,
                                    (const uint16_t *)blk->ssm_norm.t->data,
                                    S_in, ff_buf, sh->rms_eps, H_g, K_g, V_g, T, pos == 0);
            } else {
                for (int t = 0; t < T; t++) {
                    int src_sl = (t == 0) ? sl_in : ((sl_in + t) % 5);
                    int dst_sl = (sl_in + 1 + t) % 5;
                    const float *S_src = rt->cpu_gdp_s + (size_t)src_sl * rt->cpu_gdp_s_slot_elems + (size_t)blk->gdp_idx * s_l_elems;
                    float       *S_dst = rt->cpu_gdp_s + (size_t)dst_sl * rt->cpu_gdp_s_slot_elems + (size_t)blk->gdp_idx * s_l_elems;
                    if (t == 0 && pos == 0) memset(S_dst, 0, sizeof(float) * s_l_elems);
                    else                    memcpy(S_dst, S_src, sizeof(float) * s_l_elems);
                    nc_gdp_step_ref_cpu(qn  + (size_t)t * (size_t)qdim_g,
                                        kn  + (size_t)t * (size_t)kdim_g,
                                        vn  + (size_t)t * (size_t)vdim_g,
                                        dec + (size_t)t * (size_t)H_g,
                                        bet + (size_t)t * 3u * (size_t)H_g,
                                        gate_b + (size_t)t * (size_t)gdim,
                                        (const uint16_t *)blk->ssm_norm.t->data,
                                        S_dst, ff_buf + (size_t)t * (size_t)gdim,
                                        sh->rms_eps, H_g, K_g, V_g, 1, false);
                }
            }
            nc_cpu_matvec(m->tp, blk->attn_output.t, ff_buf, delta, gdim, D, T);

            free(gate_b); free(alpha_b); free(beta_b); free(conv_o);
            free(qn); free(kn); free(vn); free(dec); free(bet);
        } else {
            int nh = sh->n_head, hd = sh->head_dim;
            int ih = sh->idx_heads, id = sh->idx_dim, itop = sh->idx_topk;
            int gw = hd < 128 ? hd : 128;

            float *ik_raw = malloc(sizeof(float) * (size_t)T * (size_t)id);
            float *ik_ln  = malloc(sizeof(float) * (size_t)T * (size_t)id);
            float *scores = malloc(sizeof(float) * (size_t)(pos + T));
            int32_t *skeys = malloc(sizeof(int32_t) * (size_t)T * (size_t)itop);
            if (!ik_raw || !ik_ln || !scores || !skeys) {
                free(ik_raw); free(ik_ln); free(scores); free(skeys);
                free(x_buf); free(short_buf); free(delta); free(delta2);
                free(q_buf); free(k_buf); free(v_buf); free(ff_buf);
                return false;
            }

            nc_cpu_matvec(m->tp, blk->attn_q.t, x_buf, q_buf,  D, nh * hd, T);
            nc_cpu_matvec(m->tp, blk->attn_k.t, x_buf, k_buf,  D, hd,      T);
            nc_cpu_matvec(m->tp, blk->attn_v.t, x_buf, v_buf,  D, hd,      T);
            nc_cpu_matvec(m->tp, blk->idx_wk.t, x_buf, ik_raw, D, id,      T);

            // Affine LayerNorm on ik_raw (256-lane tree matching nc_layernorm_rows)
            const uint16_t *kw_b = (const uint16_t *)blk->idx_k_norm_w.t->data;
            const uint16_t *kb_b = (const uint16_t *)blk->idx_k_norm_b.t->data;
            for (int t = 0; t < T; t++) {
                const float *xi = ik_raw + (size_t)t * (size_t)id;
                float *xo = ik_ln + (size_t)t * (size_t)id;
                double p1[256] = {0}, tot1 = 0.0;
                for (int c = 0; c < id; c++) p1[c & 255] += (double)xi[c];
                for (int i = 0; i < 256; i++) tot1 += p1[i];
                float mean = (float)(tot1 / (double)id);
                double p2[256] = {0}, tot2 = 0.0;
                for (int c = 0; c < id; c++) {
                    double df = (double)(xi[c] - mean);
                    p2[c & 255] += df * df;
                }
                for (int i = 0; i < 256; i++) tot2 += p2[i];
                float inv = 1.0f / sqrtf((float)(tot2 / (double)id) + sh->ln_eps);
                for (int c = 0; c < id; c++) {
                    xo[c] = ((xi[c] - mean) * inv) * bf16_to_f32(kw_b[c]) + bf16_to_f32(kb_b[c]);
                }
            }

            size_t loff = (size_t)blk->mqa_idx * (size_t)rt->n_ctx;
            uint8_t *kc_fp8  = rt->cpu_mqa_k_fp8   + loff * (size_t)hd;
            uint8_t *vc_fp8  = rt->cpu_mqa_v_fp8   + loff * (size_t)hd;
            float   *kvc_sc  = rt->cpu_mqa_scales  + loff * 4u;
            uint8_t *ikc_fp8 = rt->cpu_idx_k_fp8   + loff * (size_t)id;
            float   *ikc_sc  = rt->cpu_idx_k_scale + loff;

            for (int t = 0; t < T; t++) {
                size_t rp = (size_t)(pos + t);
                const float *kt  = k_buf + (size_t)t * (size_t)hd;
                const float *vt  = v_buf + (size_t)t * (size_t)hd;
                const float *ikt = ik_ln + (size_t)t * (size_t)id;

                float ka0 = 0.0f, ka1 = 0.0f, va0 = 0.0f, va1 = 0.0f, ia = 0.0f;
                for (int i = 0; i < gw; i++) {
                    if (fabsf(kt[i]) > ka0) ka0 = fabsf(kt[i]);
                    if (fabsf(vt[i]) > va0) va0 = fabsf(vt[i]);
                }
                for (int i = gw; i < hd; i++) {
                    if (fabsf(kt[i]) > ka1) ka1 = fabsf(kt[i]);
                    if (fabsf(vt[i]) > va1) va1 = fabsf(vt[i]);
                }
                for (int i = 0; i < id; i++) if (fabsf(ikt[i]) > ia) ia = fabsf(ikt[i]);

                float sc0 = nc_fp8_group_scale_cpu(ka0);
                float sc1 = (hd > gw) ? nc_fp8_group_scale_cpu(ka1) : 0.0f;
                float sc2 = nc_fp8_group_scale_cpu(va0);
                float sc3 = (hd > gw) ? nc_fp8_group_scale_cpu(va1) : 0.0f;
                float sci = nc_fp8_group_scale_cpu(ia);
                float isc0 = sc0 != 0.0f ? (1.0f / sc0) : 0.0f;
                float isc1 = sc1 != 0.0f ? (1.0f / sc1) : 0.0f;
                float isc2 = sc2 != 0.0f ? (1.0f / sc2) : 0.0f;
                float isc3 = sc3 != 0.0f ? (1.0f / sc3) : 0.0f;
                float isci = sci != 0.0f ? (1.0f / sci) : 0.0f;

                kvc_sc[rp * 4u + 0u] = sc0;
                kvc_sc[rp * 4u + 1u] = sc1;
                kvc_sc[rp * 4u + 2u] = sc2;
                kvc_sc[rp * 4u + 3u] = sc3;
                ikc_sc[rp] = sci;
                for (int d = 0; d < hd; d++) {
                    kc_fp8[rp * (size_t)hd + (size_t)d] = nc_f32_to_e4m3fn_cpu(kt[d] * (d >= gw ? isc1 : isc0));
                    vc_fp8[rp * (size_t)hd + (size_t)d] = nc_f32_to_e4m3fn_cpu(vt[d] * (d >= gw ? isc3 : isc2));
                }
                for (int d = 0; d < id; d++) {
                    ikc_fp8[rp * (size_t)id + (size_t)d] = nc_f32_to_e4m3fn_cpu(ikt[d] * isci);
                }
            }

            int t_sp0 = (pos + 1 > itop) ? 0 : (itop - pos);
            if (t_sp0 < T) {
                int n_q = T - t_sp0;
                float *u_ln  = malloc(sizeof(float) * (size_t)n_q * (size_t)D);
                float *q_raw = malloc(sizeof(float) * (size_t)n_q * (size_t)(ih * id));
                float *w_raw = malloc(sizeof(float) * (size_t)n_q * (size_t)ih);
                if (!u_ln || !q_raw || !w_raw) {
                    free(u_ln); free(q_raw); free(w_raw);
                    free(ik_raw); free(ik_ln); free(scores); free(skeys);
                    free(x_buf); free(short_buf); free(delta); free(delta2);
                    free(q_buf); free(k_buf); free(v_buf); free(ff_buf);
                    return false;
                }
                const uint16_t *qw_b = (const uint16_t *)blk->idx_q_norm_w.t->data;
                const uint16_t *qb_b = (const uint16_t *)blk->idx_q_norm_b.t->data;
                for (int qi = 0; qi < n_q; qi++) {
                    const float *xi = x_buf + (size_t)(t_sp0 + qi) * (size_t)D;
                    float *xo = u_ln + (size_t)qi * (size_t)D;
                    double p1[256] = {0}, tot1 = 0.0;
                    for (int c = 0; c < D; c++) p1[c & 255] += (double)xi[c];
                    for (int i = 0; i < 256; i++) tot1 += p1[i];
                    float mean = (float)(tot1 / (double)D);
                    double p2[256] = {0}, tot2 = 0.0;
                    for (int c = 0; c < D; c++) {
                        double df = (double)(xi[c] - mean);
                        p2[c & 255] += df * df;
                    }
                    for (int i = 0; i < 256; i++) tot2 += p2[i];
                    float inv = 1.0f / sqrtf((float)(tot2 / (double)D) + sh->ln_eps);
                    for (int c = 0; c < D; c++) {
                        xo[c] = ((xi[c] - mean) * inv) * bf16_to_f32(qw_b[c]) + bf16_to_f32(qb_b[c]);
                    }
                }
                nc_cpu_matvec(m->tp, blk->idx_wq_b.t, u_ln, q_raw, D, ih * id, n_q);
                nc_cpu_matvec(m->tp, blk->idx_proj.t, x_buf + (size_t)t_sp0 * (size_t)D, w_raw, D, ih, n_q);

                float inv_sqrt = 1.0f / sqrtf((float)(ih * id));
                for (int qi = 0; qi < n_q; qi++) {
                    int t = t_sp0 + qi;
                    int slen = pos + t + 1;
                    float w_sc[16];
                    for (int h = 0; h < ih; h++) {
                        float *qh = q_raw + ((size_t)qi * (size_t)ih + (size_t)h) * (size_t)id;
                        float am = 0.0f;
                        for (int d = 0; d < id; d++) if (fabsf(qh[d]) > am) am = fabsf(qh[d]);
                        float qs = nc_fp8_group_scale_cpu(am);
                        float iqs = qs != 0.0f ? (1.0f / qs) : 0.0f;
                        w_sc[h] = (w_raw[qi * ih + h] * inv_sqrt) * qs;
                        for (int d = 0; d < id; d++)
                            qh[d] = nc_e4m3fn_to_f32_cpu(nc_f32_to_e4m3fn_cpu(qh[d] * iqs));
                    }
                    for (int s = 0; s < slen; s++) {
                        float ks = ikc_sc[s];
                        if (ks == 0.0f) { scores[s] = 0.0f; continue; }
                        const uint8_t *kr = ikc_fp8 + (size_t)s * (size_t)id;
                        float tot = 0.0f;
                        for (int h = 0; h < ih; h++) {
                            const float *qh = q_raw + ((size_t)qi * (size_t)ih + (size_t)h) * (size_t)id;
                            float ls[32];
                            for (int l = 0; l < 32; l++) {
                                float ps = 0.0f;
                                for (int d = l; d < id; d += 32)
                                    ps = ps + (qh[d] * nc_e4m3fn_to_f32_cpu(kr[d]));
                                ls[l] = ps;
                            }
                            for (int off = 16; off > 0; off >>= 1)
                                for (int l = 0; l < off; l++) ls[l] = ls[l] + ls[l + off];
                            if (ls[0] > 0.0f) tot = tot + (w_sc[h] * ls[0]);
                        }
                        scores[s] = tot * ks;
                    }
                    int32_t *tk = skeys + (size_t)t * (size_t)itop;
                    nc_dsa_topk_select_cpu(scores, tk, slen, itop);
                    if (rt->tap_on && blk->mqa_idx == rt->tap_mqa_idx && (pos + t) == rt->tap_pos) {
                        if (rt->tap_scores && rt->tap_score_cap > 0) {
                            int ncp = slen < rt->tap_score_cap ? slen : rt->tap_score_cap;
                            memcpy(rt->tap_scores, scores, sizeof(float) * (size_t)ncp);
                        }
                        if (rt->tap_keys && rt->tap_keys_cap > 0) {
                            int ncp = itop < rt->tap_keys_cap ? itop : rt->tap_keys_cap;
                            memcpy(rt->tap_keys, tk, sizeof(int32_t) * (size_t)ncp);
                        }
                    }
                }
                free(u_ln); free(q_raw); free(w_raw);
            }

            float scale = 1.0f / sqrtf((float)hd);
            for (int t = 0; t < T; t++) {
                int slen = pos + t + 1;
                bool is_sp = (slen > itop);
                int n_keys = is_sp ? itop : slen;
                const int32_t *tk = skeys + (size_t)t * (size_t)itop;
                for (int h = 0; h < nh; h++) {
                    const float *qh = q_buf + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd;
                    float gm = -1e38f;
                    for (int i = 0; i < n_keys; i++) {
                        int tau = is_sp ? tk[i] : i;
                        const uint8_t *kt = kc_fp8 + (size_t)tau * (size_t)hd;
                        float ks0 = kvc_sc[(size_t)tau * 4u + 0u];
                        float ks1 = kvc_sc[(size_t)tau * 4u + 1u];
                        float lane_s[32];
                        for (int l = 0; l < 32; l++) {
                            float ps = 0.0f;
                            for (int d = l; d < hd; d += 32) {
                                float kv = nc_e4m3fn_to_f32_cpu(kt[d]) * (d >= gw ? ks1 : ks0);
                                ps = ps + (qh[d] * kv);
                            }
                            lane_s[l] = ps;
                        }
                        for (int off = 16; off > 0; off >>= 1)
                            for (int l = 0; l < off; l++)
                                lane_s[l] = lane_s[l] + lane_s[l + off];
                        float sc = lane_s[0] * scale;
                        scores[i] = sc;
                        if (sc > gm) gm = sc;
                    }
                    double zsum = 0.0;
                    for (int i = 0; i < n_keys; i++) {
                        scores[i] = p_expf(scores[i] - gm);
                        zsum += (double)scores[i];
                    }
                    float inv_z = 1.0f / (float)zsum;
                    float *odst = ff_buf + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd;
                    for (int d = 0; d < hd; d++) {
                        int vg = (d >= gw) ? 3 : 2;
                        float acc = 0.0f;
                        for (int i = 0; i < n_keys; i++) {
                            int tau = is_sp ? tk[i] : i;
                            float vs = kvc_sc[(size_t)tau * 4u + (size_t)vg];
                            float vv = nc_e4m3fn_to_f32_cpu(vc_fp8[(size_t)tau * (size_t)hd + (size_t)d]) * vs;
                            acc = acc + (scores[i] * vv);
                        }
                        odst[d] = acc * inv_z;
                    }
                }
            }
            free(ik_raw); free(ik_ln); free(scores); free(skeys);
            nc_cpu_matvec(m->tp, blk->attn_output.t, ff_buf, delta, nh * hd, D, T);
        }
        nc_cpu_hc_write(H, delta, (const float *)blk->hc_attn_mix.t->data,
                        (const uint16_t *)blk->hc_attn_write.t->data, D, T);

        if (blk->ffn == '-') {
            int n_ff = sh->n_ff_dense;
            nc_cpu_hc_read(H, (const uint16_t *)blk->hc_ffn_read.t->data,
                           (const uint16_t *)blk->ffn_norm.t->data,
                           x_buf, sh->rms_eps, D, T);
            nc_cpu_matvec(m->tp, blk->ffn_up.t, x_buf, ff_buf, D, n_ff, T);
            for (int i = 0; i < T * n_ff; i++) ff_buf[i] = nc_clamped_relu2_scalar(ff_buf[i]);
            nc_cpu_matvec(m->tp, blk->ffn_down.t, ff_buf, delta, n_ff, D, T);
            nc_cpu_hc_write(H, delta, (const float *)blk->hc_ffn_mix.t->data,
                            (const uint16_t *)blk->hc_ffn_write.t->data, D, T);
        } else if (blk->ffn == 'E') {
            int E = sh->n_expert, K_u = sh->n_expert_used, lat = sh->moe_latent, n_ff_e = sh->n_ff_exp;
            nc_cpu_hc_read(H, (const uint16_t *)blk->hc_ffn_read.t->data,
                           (const uint16_t *)blk->ffn_norm.t->data,
                           x_buf, sh->rms_eps, D, T);
            nc_cpu_matvec(m->tp, blk->ffn_up_shexp.t, x_buf, ff_buf, D, n_ff_e, T);
            for (int i = 0; i < T * n_ff_e; i++) ff_buf[i] = nc_clamped_relu2_scalar(ff_buf[i]);
            nc_cpu_matvec(m->tp, blk->ffn_down_shexp.t, ff_buf, delta, n_ff_e, D, T);

            float *glogits = malloc(sizeof(float) * (size_t)T * (size_t)E);
            float *z_lat   = malloc(sizeof(float) * (size_t)T * (size_t)lat);
            if (!glogits || !z_lat) {
                free(glogits); free(z_lat);
                free(x_buf); free(short_buf); free(delta); free(delta2);
                free(q_buf); free(k_buf); free(v_buf); free(ff_buf);
                return false;
            }
            nc_cpu_matvec(m->tp, blk->ffn_gate_inp.t, short_buf, glogits, D, E, T);
            nc_cpu_matvec(m->tp, blk->ffn_latent_down.t, short_buf, z_lat, D, lat, T);
            nc_quantize_q8_cpu(z_lat, rt->h_zq, lat, T);

            const float *rb = (const float *)blk->exp_probs_b.t->data;
            const uint16_t *pm = &sh->perm[b * NEMOCHONK_MAX_EXPERTS];
            int n_picks = 0;
            for (int t = 0; t < T; t++) {
                float sc[NEMOCHONK_MAX_EXPERTS], sel[NEMOCHONK_MAX_EXPERTS];
                for (int e = 0; e < E; e++) {
                    sc[e] = nc_sigmoid_val(glogits[t * E + e]);
                    sel[e] = sc[e] + rb[e];
                }
                int win[32];
                float rw[32], wsum = 0.0f;
                for (int k = 0; k < K_u; k++) {
                    int be = -1; float bv = -1e38f;
                    for (int e = 0; e < E; e++) {
                        if (sel[e] > bv) { bv = sel[e]; be = e; }
                    }
                    win[k] = be;
                    sel[be] = -1e38f;
                    rw[k] = sc[be];
                    wsum = wsum + rw[k];
                }
                float inv_w = wsum > 0.0f ? (sh->routed_scale / wsum) : 0.0f;
                for (int k = 0; k < K_u; k++) {
                    int sl = (int)pm[win[k]];
                    rt->h_weights[t * K_u + k] = rw[k] * inv_w;
                    warm_picks[n_picks++] = (nc_warm_pick){ sl, t, k };
                }
            }
            int n_groups = nc_build_warm_groups(warm_picks, n_picks, warm_groups);
            nc_warm_job wjob = {
                .rt = rt, .blk_id = b, .picks = warm_picks, .groups = warm_groups,
                .zq_all = rt->h_zq, .exp_out = rt->h_exp_out,
                .n_groups = n_groups, .next_gi = 0
            };
            if (m->tp && n_groups > 1) {
                int nw = tpool_size(m->tp);
                if (nw > n_groups) nw = n_groups;
                tpool_run(m->tp, nc_warm_group_worker, &wjob, nw);
            } else {
                nc_warm_group_worker(&wjob, 0, 1);
            }

            for (int t = 0; t < T; t++) {
                float *zl = z_lat + (size_t)t * (size_t)lat;
                for (int d = 0; d < lat; d++) {
                    float acc = 0.0f;
                    for (int k = 0; k < K_u; k++) {
                        acc = acc + (rt->h_weights[t * K_u + k] *
                                     rt->h_exp_out[((size_t)t * (size_t)K_u + (size_t)k) * (size_t)lat + (size_t)d]);
                    }
                    zl[d] = acc;
                }
            }
            nc_cpu_rmsnorm(z_lat, (const uint16_t *)blk->ffn_routed_norm.t->data,
                           z_lat, sh->rms_eps, lat, T);
            nc_cpu_matvec(m->tp, blk->ffn_latent_up.t, z_lat, delta2, lat, D, T);
            for (int i = 0; i < T * D; i++) delta[i] = delta[i] + delta2[i];
            nc_cpu_hc_write(H, delta, (const float *)blk->hc_ffn_mix.t->data,
                            (const uint16_t *)blk->hc_ffn_write.t->data, D, T);
            free(glogits);
            free(z_lat);
        }
    }

    if (rt->mtp_bound) {
        nc_cpu_hc_read(H, (const uint16_t *)rt->hc_head_read.t->data,
                       (const uint16_t *)rt->output_norm.t->data,
                       rt->cpu_target_h + (size_t)chunk_row_off * (size_t)D,
                       sh->rms_eps, D, T);
    }

    if (want_logits || keep_all) {
        int n_emit = keep_all ? T : 1;
        const float *H_src = keep_all ? H : (H + (size_t)(T - 1) * 3u * (size_t)D);
        nc_cpu_hc_read(H_src, (const uint16_t *)rt->hc_head_read.t->data,
                       (const uint16_t *)rt->output_norm.t->data,
                       x_buf, sh->rms_eps, D, n_emit);
        nc_cpu_matvec(m->tp, rt->output.t, x_buf, logits_dst, D, sh->n_vocab, n_emit);
    }

    free(x_buf); free(short_buf); free(delta); free(delta2);
    free(q_buf); free(k_buf); free(v_buf); free(ff_buf);
    return true;
}

// -----------------------------------------------------------------------------
// Milestone 5: Depth-3 MTP Forward & Queue Drain (sm_120 CUDA + CPU Fallback)
// -----------------------------------------------------------------------------
static bool nc_mtp_forward_cuda(nc_rt *rt, model_t *m, const int32_t *toks,
                                const int32_t *h_rows, int T, int mtp_pos,
                                bool want_logits) {
    const nemochonk_shape *sh = &rt->s;
    int D = sh->n_embd;
    const int bm = sh->n_trunk;
    const nc_block *blk = &rt->blks[bm];
    gpu_nc *g = rt->gpu;
    float eps = sh->rms_eps;
    float ln_eps = sh->ln_eps;

    if (!gpu_nc_htod_async(g, rt->d_toks, toks, sizeof(int32_t) * (size_t)T, 0) ||
        !gpu_nc_htod_async(g, rt->d_mtp_hrows, h_rows, sizeof(int32_t) * (size_t)T, 0))
        return false;

    uint64_t demb = rt->tok_embd.dptr, den = rt->mtp_enorm.dptr, dhn = rt->mtp_hnorm.dptr;
    int emb_type = rt->tok_embd.t->type;
    void *aprep[] = { &rt->d_toks, &rt->d_mtp_hrows, &demb, &emb_type,
                      &rt->d_target_h, &rt->d_mtp_pend_h, &rt->d_mtp_chain_h,
                      &den, &dhn, &rt->d_mtp_cat, &eps, &D, &T };
    if (!gpu_nc_launch(g, GPU_NC_K_MTP_PREP, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, aprep) ||
        !nc_gpu_matvec(rt, &rt->mtp_eh_proj, rt->d_mtp_cat, rt->d_H, 2 * D, D, T))
        return false;

    // 1. Shortcut routed-expert pre-norm & router from x0 (stored in d_H[0..T*D-1])
    int E = sh->n_expert, K_u = sh->n_expert_used, lat = sh->moe_latent, n_ff_e = sh->n_ff_exp;
    int eh = (int)sh->eff_hot[bm];
    int total_picks = T * K_u;
    uint64_t dpn = blk->ffn_pre_exp_norm.dptr;
    void *apn[] = { &rt->d_H, &dpn, &rt->d_short, &eps, &D, &T };
    if (!gpu_nc_launch(g, GPU_NC_K_RMSNORM, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, apn) ||
        !nc_gpu_matvec(rt, &blk->ffn_gate_inp, rt->d_short, rt->d_moe_logits, D, E, T) ||
        !nc_gpu_matvec(rt, &blk->ffn_latent_down, rt->d_short, rt->d_moe_z, D, lat, T))
        return false;

    uint64_t d_rb = blk->exp_probs_b.dptr, d_pm = blk->d_perm;
    float rscale = sh->routed_scale;
    void *art[] = { &rt->d_moe_logits, &d_rb, &d_pm, &rt->d_moe_z,
                    &rt->d_moe_slots, &rt->d_moe_weights, &rt->d_moe_zq,
                    &rscale, &E, &K_u, &lat, &T };
    if (!gpu_nc_launch(g, GPU_NC_K_MOE_ROUTE, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, art))
        return false;

    size_t zq_bytes = sizeof(nc_q8_block) * (size_t)T * (size_t)(lat >> 5);
    if (!gpu_nc_sync_stream(g, 0) ||
        !gpu_nc_dtoh(g, rt->h_slots, rt->d_moe_slots, sizeof(uint16_t) * (size_t)total_picks))
        return false;
    if (eh < E && !gpu_nc_dtoh(g, rt->h_zq, rt->d_moe_zq, zq_bytes))
        return false;

    int n_hot_tasks = 0, n_warm_picks = 0;
    nc_warm_pick *warm_picks = (nc_warm_pick *)rt->warm_picks_buf;
    nc_warm_group warm_groups[NEMOCHONK_MAX_EXPERTS];
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < K_u; k++) {
            int sl = (int)rt->h_slots[t * K_u + k];
            if (sl < eh) rt->h_hot_tasks[n_hot_tasks++] = (nc_hot_task){ (uint16_t)t, (uint16_t)k, (uint16_t)sl, 0 };
            else         warm_picks[n_warm_picks++] = (nc_warm_pick){ sl, t, k };
        }
    }
    if (n_hot_tasks > 0 &&
        !gpu_nc_htod_async(g, rt->d_hot_tasks, rt->h_hot_tasks,
                           sizeof(nc_hot_task) * (size_t)n_hot_tasks, 0))
        return false;

    // 2. Single-stream MQA with unrounded BF16 KV + DSA Indexer: x1 = x0 + MQA(attn_norm(x0))
    int nh = sh->n_head, hd = sh->head_dim, qdim = nh * hd;
    int ih = sh->idx_heads, id = sh->idx_dim, itop = sh->idx_topk;
    uint64_t dan = blk->attn_norm.dptr;
    void *aan[] = { &rt->d_H, &dan, &rt->d_x, &eps, &D, &T };
    if (!gpu_nc_launch(g, GPU_NC_K_RMSNORM, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, aan) ||
        !nc_gpu_matvec(rt, &blk->attn_q, rt->d_x, rt->d_q, D, qdim, T) ||
        !nc_gpu_matvec(rt, &blk->attn_k, rt->d_x, rt->d_k, D, hd,   T) ||
        !nc_gpu_matvec(rt, &blk->attn_v, rt->d_x, rt->d_v, D, hd,   T) ||
        !nc_gpu_matvec(rt, &blk->idx_wk, rt->d_x, rt->d_idx_k_raw, D, id, T))
        return false;

    uint64_t dikw = blk->idx_k_norm_w.dptr, dikb = blk->idx_k_norm_b.dptr;
    void *akln[] = { &rt->d_idx_k_raw, &dikw, &dikb, &rt->d_idx_k_ln, &ln_eps, &id, &T };
    void *ast[]  = { &rt->d_k, &rt->d_v, &rt->d_idx_k_ln,
                     &rt->d_mtp_k_bf16, &rt->d_mtp_v_bf16,
                     &rt->d_mtp_idx_k_fp8, &rt->d_mtp_idx_k_scale,
                     &hd, &id, &mtp_pos, &T };
    if (!gpu_nc_launch(g, GPU_NC_K_LAYERNORM, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, akln) ||
        !gpu_nc_launch(g, GPU_NC_K_MTP_STORE_BF16, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, ast))
        return false;

    int t_sp0 = (mtp_pos + 1 > itop) ? 0 : (itop - mtp_pos);
    if (t_sp0 < T) {
        int n_q = T - t_sp0;
        uint64_t dx_sp = rt->d_x + (uint64_t)((size_t)t_sp0 * (size_t)D * sizeof(float));
        uint64_t diqw = blk->idx_q_norm_w.dptr, diqb = blk->idx_q_norm_b.dptr;
        void *aqln[] = { &dx_sp, &diqw, &diqb, &rt->d_idx_u_ln, &ln_eps, &D, &n_q };
        void *apq[]  = { &rt->d_idx_q_raw, &rt->d_idx_w_raw, &rt->d_idx_q_e4m3, &rt->d_idx_w_sc, &ih, &id, &n_q };
        if (!gpu_nc_launch(g, GPU_NC_K_LAYERNORM, (unsigned)n_q, 1, 1, 256, 1, 1, 0, 0, aqln) ||
            !nc_gpu_matvec(rt, &blk->idx_wq_b, rt->d_idx_u_ln, rt->d_idx_q_raw, D, ih * id, n_q) ||
            !nc_gpu_matvec(rt, &blk->idx_proj, dx_sp, rt->d_idx_w_raw, D, ih, n_q) ||
            !gpu_nc_launch(g, GPU_NC_K_DSA_PREP_Q, (unsigned)n_q, 1, 1, 256, 1, 1, 0, 0, apq))
            return false;

        int qb_step = (ih * id <= 512 && ih <= 8) ? 16 : 1;
        int sc_stride = rt->n_ctx;
        for (int q0 = 0; q0 < n_q; q0 += qb_step) {
            int nbq = (n_q - q0) < qb_step ? (n_q - q0) : qb_step;
            int t0  = t_sp0 + q0;
            int base_slen = mtp_pos + t0 + 1;
            int max_slen  = base_slen + nbq - 1;
            uint64_t dq_r = rt->d_idx_q_e4m3 + (uint64_t)((size_t)q0 * (size_t)(ih * id) * sizeof(float));
            uint64_t dw_r = rt->d_idx_w_sc   + (uint64_t)((size_t)q0 * (size_t)ih * sizeof(float));
            uint64_t dsel = rt->d_sel_keys   + (uint64_t)((size_t)t0 * (size_t)itop * sizeof(int32_t));
            void *asc[] = { &dq_r, &dw_r, &rt->d_mtp_idx_k_fp8, &rt->d_mtp_idx_k_scale,
                            &rt->d_dsa_scores, &ih, &id, &base_slen, &sc_stride, &nbq };
            void *atk[] = { &rt->d_dsa_scores, &dsel, &base_slen, &sc_stride, &itop };
            if (!gpu_nc_launch(g, GPU_NC_K_DSA_SCORE, (unsigned)((max_slen + 7) / 8), 1, 1, 32, 8, 1, 0, 0, asc) ||
                !gpu_nc_launch(g, GPU_NC_K_DSA_TOPK, (unsigned)nbq, 1, 1, 256, 1, 1, 0, 0, atk))
                return false;
        }
    }

    unsigned smem_b = (unsigned)(sizeof(float) * (size_t)(itop + 16));
    void *amqa[] = { &rt->d_q, &rt->d_mtp_k_bf16, &rt->d_mtp_v_bf16, &rt->d_sel_keys,
                     &rt->d_ff_mid, &nh, &hd, &itop, &mtp_pos, &T };
    int tot_d = T * D;
    void *aadd1[] = { &rt->d_H, &rt->d_delta, &tot_d };
    if (!gpu_nc_launch(g, GPU_NC_K_MTP_ATTN_BF16, (unsigned)nh, (unsigned)T, 1, 256, 1, 1, smem_b, 0, amqa) ||
        !nc_gpu_matvec(rt, &blk->attn_output, rt->d_ff_mid, rt->d_delta, qdim, D, T) ||
        !gpu_nc_launch(g, GPU_NC_K_ADD, (unsigned)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aadd1))
        return false;

    // 3. Shared expert reads ffn_norm(x1) while routed experts (100% VRAM on 95.2B) run MXFP4
    uint64_t dfn = blk->ffn_norm.dptr;
    int tot_sh = T * n_ff_e;
    void *afn[] = { &rt->d_H, &dfn, &rt->d_x, &eps, &D, &T };
    void *ash[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_sh };
    if (!gpu_nc_launch(g, GPU_NC_K_RMSNORM, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, afn) ||
        !nc_gpu_matvec(rt, &blk->ffn_up_shexp, rt->d_x, rt->d_ff_mid, D, n_ff_e, T) ||
        !gpu_nc_launch(g, GPU_NC_K_CRELU2, (unsigned)((tot_sh + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ash) ||
        !nc_gpu_matvec(rt, &blk->ffn_down_shexp, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T))
        return false;

    if (n_hot_tasks > 0) {
        uint64_t dw1 = blk->d_w1_hot;
        int qblks = n_hot_tasks * (n_ff_e >> 5);
        void *ah1[] = { &dw1, &rt->d_moe_zq, &rt->d_hot_tasks, &rt->d_hot_h, &lat, &n_ff_e, &n_hot_tasks };
        void *ahq[] = { &rt->d_hot_h, &rt->d_hot_hq, &n_ff_e, &n_hot_tasks };
        if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, (unsigned)((n_ff_e + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah1) ||
            !gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((qblks + 63) / 64), 1, 1, 64, 1, 1, 0, 0, ahq))
            return false;
    }
    if (n_warm_picks > 0) {
        int n_groups = nc_build_warm_groups(warm_picks, n_warm_picks, warm_groups);
        nc_warm_job wjob = {
            .rt = rt, .blk_id = bm, .picks = warm_picks, .groups = warm_groups,
            .zq_all = rt->h_zq, .exp_out = rt->h_exp_out,
            .n_groups = n_groups, .next_gi = 0
        };
        if (m->tp && n_groups > 1) {
            int nw = tpool_size(m->tp);
            if (nw > n_groups) nw = n_groups;
            tpool_run(m->tp, nc_warm_group_worker, &wjob, nw);
        } else {
            nc_warm_group_worker(&wjob, 0, 1);
        }
        if (!gpu_nc_htod_async(g, rt->d_exp_out, rt->h_exp_out,
                               (size_t)total_picks * sizeof(float) * (size_t)lat, 0))
            return false;
    }
    if (n_hot_tasks > 0) {
        uint64_t dw2 = blk->d_w2_hot;
        void *ah2[] = { &dw2, &rt->d_hot_hq, &rt->d_hot_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_hot_tasks };
        if (!gpu_nc_launch(g, GPU_NC_K_MXFP4_W2, (unsigned)((lat + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah2))
            return false;
    }

    int tot_lat = T * lat;
    uint64_t drn = blk->ffn_routed_norm.dptr;
    void *acb[]   = { &rt->d_exp_out, &rt->d_moe_weights, &rt->d_moe_z, &K_u, &lat, &T };
    void *arn[]   = { &rt->d_moe_z, &drn, &rt->d_moe_z, &eps, &lat, &T };
    void *aadd2[] = { &rt->d_delta, &rt->d_delta2, &tot_d };
    void *aadd3[] = { &rt->d_H, &rt->d_delta, &tot_d };
    if (!gpu_nc_launch(g, GPU_NC_K_MOE_COMB, (unsigned)((tot_lat + 255) / 256), 1, 1, 256, 1, 1, 0, 0, acb) ||
        !gpu_nc_launch(g, GPU_NC_K_RMSNORM, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, arn) ||
        !nc_gpu_matvec(rt, &blk->ffn_latent_up, rt->d_moe_z, rt->d_delta2, lat, D, T) ||
        !gpu_nc_launch(g, GPU_NC_K_ADD, (unsigned)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aadd2) ||
        !gpu_nc_launch(g, GPU_NC_K_ADD, (unsigned)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aadd3))
        return false;

    if (!want_logits) return gpu_nc_sync_stream(g, 0);

    int one = 1;
    uint64_t d_last = rt->d_H + (uint64_t)(sizeof(float) * (size_t)(T - 1) * (size_t)D);
    uint64_t dshn   = rt->mtp_head_norm.dptr;
    void *ahn[] = { &d_last, &dshn, &rt->d_mtp_chain_h, &eps, &D, &one };
    int draft_v = (rt->mtp_vocab > 0 && rt->mtp_vocab < sh->n_vocab) ? rt->mtp_vocab : sh->n_vocab;
    return gpu_nc_launch(g, GPU_NC_K_RMSNORM, 1, 1, 1, 256, 1, 1, 0, 0, ahn) &&
           nc_gpu_matvec(rt, &rt->output, rt->d_mtp_chain_h, rt->d_logits, D, draft_v, 1) &&
           gpu_nc_sync_stream(g, 0) &&
           gpu_nc_dtoh(g, rt->mtp_logits, rt->d_logits, sizeof(float) * (size_t)draft_v);
}

static bool nc_mtp_forward_cpu(nc_rt *rt, model_t *m, const int32_t *toks,
                               const int32_t *h_rows, int T, int mtp_pos,
                               bool want_logits) {
    const nemochonk_shape *sh = &rt->s;
    const int D = sh->n_embd;
    const int bm = sh->n_trunk;
    const nc_block *blk = &rt->blks[bm];
    int nh = sh->n_head, hd = sh->head_dim, qdim = nh * hd;
    int ih = sh->idx_heads, id = sh->idx_dim, itop = sh->idx_topk;
    int E = sh->n_expert, K_u = sh->n_expert_used, lat = sh->moe_latent, n_ff_e = sh->n_ff_exp;
    int max_ff = n_ff_e > qdim ? n_ff_e : qdim;

    float *cat   = malloc(sizeof(float) * (size_t)T * 2u * (size_t)D);
    float *x0    = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *u_b   = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *sh_b  = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *q_b   = malloc(sizeof(float) * (size_t)T * (size_t)qdim);
    float *k_b   = malloc(sizeof(float) * (size_t)T * (size_t)hd);
    float *v_b   = malloc(sizeof(float) * (size_t)T * (size_t)hd);
    float *ff_b  = malloc(sizeof(float) * (size_t)T * (size_t)max_ff);
    float *del   = malloc(sizeof(float) * (size_t)T * (size_t)D);
    float *del2  = malloc(sizeof(float) * (size_t)T * (size_t)D);
    if (!cat || !x0 || !u_b || !sh_b || !q_b || !k_b || !v_b || !ff_b || !del || !del2) {
        free(cat); free(x0); free(u_b); free(sh_b); free(q_b);
        free(k_b); free(v_b); free(ff_b); free(del); free(del2);
        return false;
    }

    size_t emb_rb = ggml_row_size(rt->tok_embd.t->type, D);
    for (int t = 0; t < T; t++) {
        float *ce = cat + (size_t)t * 2u * (size_t)D;
        float *ch = ce + D;
        dequant_row(rt->tok_embd.t->type, (const uint8_t *)rt->tok_embd.t->data + (size_t)toks[t] * emb_rb, ce, D);
        nc_cpu_rmsnorm(ce, (const uint16_t *)rt->mtp_enorm.t->data, ce, sh->rms_eps, D, 1);
        int hr = h_rows[t];
        const float *hs = (hr >= 0) ? (rt->cpu_target_h + (size_t)hr * (size_t)D)
                        : (hr == -1) ? rt->cpu_mtp_pend_h : rt->cpu_mtp_chain_h;
        nc_cpu_rmsnorm(hs, (const uint16_t *)rt->mtp_hnorm.t->data, ch, sh->rms_eps, D, 1);
    }
    nc_cpu_matvec(m->tp, rt->mtp_eh_proj.t, cat, x0, 2 * D, D, T);

    // Shortcut routed pre-norm from x0
    nc_cpu_rmsnorm(x0, (const uint16_t *)blk->ffn_pre_exp_norm.t->data, sh_b, sh->rms_eps, D, T);

    // MQA with unrounded BF16 KV + DSA Indexer
    nc_cpu_rmsnorm(x0, (const uint16_t *)blk->attn_norm.t->data, u_b, sh->rms_eps, D, T);
    float *ik_raw = malloc(sizeof(float) * (size_t)T * (size_t)id);
    float *ik_ln  = malloc(sizeof(float) * (size_t)T * (size_t)id);
    float *scores = malloc(sizeof(float) * (size_t)(mtp_pos + T));
    int32_t *skeys = malloc(sizeof(int32_t) * (size_t)T * (size_t)itop);
    if (!ik_raw || !ik_ln || !scores || !skeys) {
        free(ik_raw); free(ik_ln); free(scores); free(skeys);
        free(cat); free(x0); free(u_b); free(sh_b); free(q_b);
        free(k_b); free(v_b); free(ff_b); free(del); free(del2);
        return false;
    }
    nc_cpu_matvec(m->tp, blk->attn_q.t, u_b, q_b,    D, qdim, T);
    nc_cpu_matvec(m->tp, blk->attn_k.t, u_b, k_b,    D, hd,   T);
    nc_cpu_matvec(m->tp, blk->attn_v.t, u_b, v_b,    D, hd,   T);
    nc_cpu_matvec(m->tp, blk->idx_wk.t, u_b, ik_raw, D, id,   T);

    const uint16_t *kw_b = (const uint16_t *)blk->idx_k_norm_w.t->data;
    const uint16_t *kb_b = (const uint16_t *)blk->idx_k_norm_b.t->data;
    for (int t = 0; t < T; t++) {
        const float *xi = ik_raw + (size_t)t * (size_t)id;
        float *xo = ik_ln + (size_t)t * (size_t)id;
        double p1[256] = {0}, tot1 = 0.0;
        for (int c = 0; c < id; c++) p1[c & 255] += (double)xi[c];
        for (int i = 0; i < 256; i++) tot1 += p1[i];
        float mean = (float)(tot1 / (double)id);
        double p2[256] = {0}, tot2 = 0.0;
        for (int c = 0; c < id; c++) { double df = (double)(xi[c] - mean); p2[c & 255] += df * df; }
        for (int i = 0; i < 256; i++) tot2 += p2[i];
        float inv = 1.0f / sqrtf((float)(tot2 / (double)id) + sh->ln_eps);
        for (int c = 0; c < id; c++) xo[c] = ((xi[c] - mean) * inv) * bf16_to_f32(kw_b[c]) + bf16_to_f32(kb_b[c]);

        size_t rp = (size_t)(mtp_pos + t);
        for (int d = 0; d < hd; d++) {
            rt->cpu_mtp_k_bf16[rp * (size_t)hd + (size_t)d] = nc_f32_to_bf16_rne_cpu(k_b[(size_t)t * (size_t)hd + (size_t)d]);
            rt->cpu_mtp_v_bf16[rp * (size_t)hd + (size_t)d] = nc_f32_to_bf16_rne_cpu(v_b[(size_t)t * (size_t)hd + (size_t)d]);
        }
        float ia = 0.0f;
        for (int c = 0; c < id; c++) if (fabsf(xo[c]) > ia) ia = fabsf(xo[c]);
        float sci = nc_fp8_group_scale_cpu(ia);
        float isci = sci != 0.0f ? (1.0f / sci) : 0.0f;
        rt->cpu_mtp_idx_k_scale[rp] = sci;
        for (int c = 0; c < id; c++)
            rt->cpu_mtp_idx_k_fp8[rp * (size_t)id + (size_t)c] = nc_f32_to_e4m3fn_cpu(xo[c] * isci);
    }

    int t_sp0 = (mtp_pos + 1 > itop) ? 0 : (itop - mtp_pos);
    if (t_sp0 < T) {
        int n_q = T - t_sp0;
        float *u_ln  = malloc(sizeof(float) * (size_t)n_q * (size_t)D);
        float *q_raw = malloc(sizeof(float) * (size_t)n_q * (size_t)(ih * id));
        float *w_raw = malloc(sizeof(float) * (size_t)n_q * (size_t)ih);
        if (!u_ln || !q_raw || !w_raw) {
            free(u_ln); free(q_raw); free(w_raw);
            free(ik_raw); free(ik_ln); free(scores); free(skeys);
            free(cat); free(x0); free(u_b); free(sh_b); free(q_b);
            free(k_b); free(v_b); free(ff_b); free(del); free(del2);
            return false;
        }
        const uint16_t *qw_b = (const uint16_t *)blk->idx_q_norm_w.t->data;
        const uint16_t *qb_b = (const uint16_t *)blk->idx_q_norm_b.t->data;
        for (int qi = 0; qi < n_q; qi++) {
            const float *xi = u_b + (size_t)(t_sp0 + qi) * (size_t)D;
            float *xo = u_ln + (size_t)qi * (size_t)D;
            double p1[256] = {0}, tot1 = 0.0;
            for (int c = 0; c < D; c++) p1[c & 255] += (double)xi[c];
            for (int i = 0; i < 256; i++) tot1 += p1[i];
            float mean = (float)(tot1 / (double)D);
            double p2[256] = {0}, tot2 = 0.0;
            for (int c = 0; c < D; c++) { double df = (double)(xi[c] - mean); p2[c & 255] += df * df; }
            for (int i = 0; i < 256; i++) tot2 += p2[i];
            float inv = 1.0f / sqrtf((float)(tot2 / (double)D) + sh->ln_eps);
            for (int c = 0; c < D; c++) xo[c] = ((xi[c] - mean) * inv) * bf16_to_f32(qw_b[c]) + bf16_to_f32(qb_b[c]);
        }
        nc_cpu_matvec(m->tp, blk->idx_wq_b.t, u_ln, q_raw, D, ih * id, n_q);
        nc_cpu_matvec(m->tp, blk->idx_proj.t, u_b + (size_t)t_sp0 * (size_t)D, w_raw, D, ih, n_q);

        float inv_sq = 1.0f / sqrtf((float)(ih * id));
        for (int qi = 0; qi < n_q; qi++) {
            int t = t_sp0 + qi;
            int slen = mtp_pos + t + 1;
            float qe[8 * 128];
            float ws[8];
            for (int h = 0; h < ih; h++) {
                const float *qh = q_raw + ((size_t)qi * (size_t)ih + (size_t)h) * (size_t)id;
                float am = 0.0f;
                for (int d = 0; d < id; d++) if (fabsf(qh[d]) > am) am = fabsf(qh[d]);
                float qs = nc_fp8_group_scale_cpu(am);
                float iqs = qs != 0.0f ? (1.0f / qs) : 0.0f;
                ws[h] = (w_raw[qi * ih + h] * inv_sq) * qs;
                for (int d = 0; d < id; d++) qe[h * id + d] = nc_e4m3fn_to_f32_cpu(nc_f32_to_e4m3fn_cpu(qh[d] * iqs));
            }
            for (int s = 0; s < slen; s++) {
                float ks = rt->cpu_mtp_idx_k_scale[s];
                if (ks == 0.0f) { scores[s] = 0.0f; continue; }
                const uint8_t *kr = rt->cpu_mtp_idx_k_fp8 + (size_t)s * (size_t)id;
                float tot = 0.0f;
                for (int h = 0; h < ih; h++) {
                    float lane_d[32];
                    for (int l = 0; l < 32; l++) {
                        float ps = 0.0f;
                        for (int d = l; d < id; d += 32) ps = ps + (qe[h * id + d] * nc_e4m3fn_to_f32_cpu(kr[d]));
                        lane_d[l] = ps;
                    }
                    for (int off = 16; off > 0; off >>= 1)
                        for (int l = 0; l < off; l++) lane_d[l] = lane_d[l] + lane_d[l + off];
                    if (lane_d[0] > 0.0f) tot = tot + (ws[h] * lane_d[0]);
                }
                scores[s] = tot * ks;
            }
            nc_dsa_topk_select_cpu(scores, skeys + (size_t)t * (size_t)itop, slen, itop);
        }
        free(u_ln); free(q_raw); free(w_raw);
    }

    float scale = 1.0f / sqrtf((float)hd);
    for (int t = 0; t < T; t++) {
        int slen = mtp_pos + t + 1;
        bool is_sp = (slen > itop);
        int n_keys = is_sp ? itop : slen;
        const int32_t *tk = skeys + (size_t)t * (size_t)itop;
        for (int h = 0; h < nh; h++) {
            const float *qh = q_b + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd;
            float gm = -1e38f;
            for (int i = 0; i < n_keys; i++) {
                int tau = is_sp ? tk[i] : i;
                const uint16_t *kt = rt->cpu_mtp_k_bf16 + (size_t)tau * (size_t)hd;
                float lane_s[32];
                for (int l = 0; l < 32; l++) {
                    float ps = 0.0f;
                    for (int d = l; d < hd; d += 32) ps = ps + (qh[d] * bf16_to_f32(kt[d]));
                    lane_s[l] = ps;
                }
                for (int off = 16; off > 0; off >>= 1)
                    for (int l = 0; l < off; l++) lane_s[l] = lane_s[l] + lane_s[l + off];
                float sc = lane_s[0] * scale;
                scores[i] = sc;
                if (sc > gm) gm = sc;
            }
            double zsum = 0.0;
            for (int i = 0; i < n_keys; i++) { scores[i] = p_expf(scores[i] - gm); zsum += (double)scores[i]; }
            float inv_z = 1.0f / (float)zsum;
            float *odst = ff_b + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd;
            for (int d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (int i = 0; i < n_keys; i++) {
                    int tau = is_sp ? tk[i] : i;
                    acc = acc + (scores[i] * bf16_to_f32(rt->cpu_mtp_v_bf16[(size_t)tau * (size_t)hd + (size_t)d]));
                }
                odst[d] = acc * inv_z;
            }
        }
    }
    free(ik_raw); free(ik_ln); free(scores); free(skeys);
    nc_cpu_matvec(m->tp, blk->attn_output.t, ff_b, del, qdim, D, T);
    for (int i = 0; i < T * D; i++) x0[i] = x0[i] + del[i]; // x1 = x0 + attn_out

    // Shared expert on ffn_norm(x1)
    nc_cpu_rmsnorm(x0, (const uint16_t *)blk->ffn_norm.t->data, u_b, sh->rms_eps, D, T);
    nc_cpu_matvec(m->tp, blk->ffn_up_shexp.t, u_b, ff_b, D, n_ff_e, T);
    for (int i = 0; i < T * n_ff_e; i++) ff_b[i] = nc_clamped_relu2_scalar(ff_b[i]);
    nc_cpu_matvec(m->tp, blk->ffn_down_shexp.t, ff_b, del, n_ff_e, D, T);

    // Routed shortcut experts on sh_b = ffn_pre_exp_norm(x0)
    float *glogits = malloc(sizeof(float) * (size_t)T * (size_t)E);
    float *z_lat   = malloc(sizeof(float) * (size_t)T * (size_t)lat);
    if (!glogits || !z_lat) {
        free(glogits); free(z_lat);
        free(cat); free(x0); free(u_b); free(sh_b); free(q_b);
        free(k_b); free(v_b); free(ff_b); free(del); free(del2);
        return false;
    }
    nc_cpu_matvec(m->tp, blk->ffn_gate_inp.t, sh_b, glogits, D, E, T);
    nc_cpu_matvec(m->tp, blk->ffn_latent_down.t, sh_b, z_lat, D, lat, T);
    nc_quantize_q8_cpu(z_lat, rt->h_zq, lat, T);

    const float *rb = (const float *)blk->exp_probs_b.t->data;
    const uint16_t *pm = &sh->perm[bm * NEMOCHONK_MAX_EXPERTS];
    nc_warm_pick *warm_picks = (nc_warm_pick *)rt->warm_picks_buf;
    nc_warm_group warm_groups[NEMOCHONK_MAX_EXPERTS];
    int n_picks = 0;
    for (int t = 0; t < T; t++) {
        float sc[NEMOCHONK_MAX_EXPERTS], sel[NEMOCHONK_MAX_EXPERTS];
        for (int e = 0; e < E; e++) { sc[e] = nc_sigmoid_val(glogits[t * E + e]); sel[e] = sc[e] + rb[e]; }
        int win[32]; float rw[32], wsum = 0.0f;
        for (int k = 0; k < K_u; k++) {
            int be = 0; float bv = sel[0];
            for (int e = 1; e < E; e++) if (sel[e] > bv) { bv = sel[e]; be = e; }
            win[k] = be; sel[be] = -1e38f; rw[k] = sc[be]; wsum = wsum + rw[k];
        }
        float inv_w = wsum > 0.0f ? (sh->routed_scale / wsum) : 0.0f;
        for (int k = 0; k < K_u; k++) {
            rt->h_weights[t * K_u + k] = rw[k] * inv_w;
            warm_picks[n_picks++] = (nc_warm_pick){ (int)pm[win[k]], t, k };
        }
    }
    int n_groups = nc_build_warm_groups(warm_picks, n_picks, warm_groups);
    nc_warm_job wjob = {
        .rt = rt, .blk_id = bm, .picks = warm_picks, .groups = warm_groups,
        .zq_all = rt->h_zq, .exp_out = rt->h_exp_out,
        .n_groups = n_groups, .next_gi = 0
    };
    if (m->tp && n_groups > 1) {
        int nw = tpool_size(m->tp);
        if (nw > n_groups) nw = n_groups;
        tpool_run(m->tp, nc_warm_group_worker, &wjob, nw);
    } else {
        nc_warm_group_worker(&wjob, 0, 1);
    }
    for (int t = 0; t < T; t++) {
        float *zl = z_lat + (size_t)t * (size_t)lat;
        for (int d = 0; d < lat; d++) {
            float acc = 0.0f;
            for (int k = 0; k < K_u; k++)
                acc = acc + (rt->h_weights[t * K_u + k] * rt->h_exp_out[((size_t)t * (size_t)K_u + (size_t)k) * (size_t)lat + (size_t)d]);
            zl[d] = acc;
        }
    }
    nc_cpu_rmsnorm(z_lat, (const uint16_t *)blk->ffn_routed_norm.t->data, z_lat, sh->rms_eps, lat, T);
    nc_cpu_matvec(m->tp, blk->ffn_latent_up.t, z_lat, del2, lat, D, T);
    for (int i = 0; i < T * D; i++) x0[i] = x0[i] + (del[i] + del2[i]); // x2 = x1 + shared + routed
    free(glogits); free(z_lat);

    if (want_logits) {
        const float *x2_last = x0 + (size_t)(T - 1) * (size_t)D;
        nc_cpu_rmsnorm(x2_last, (const uint16_t *)rt->mtp_head_norm.t->data,
                       rt->cpu_mtp_chain_h, sh->rms_eps, D, 1);
        int draft_v = (rt->mtp_vocab > 0 && rt->mtp_vocab < sh->n_vocab) ? rt->mtp_vocab : sh->n_vocab;
        nc_cpu_matvec(m->tp, rt->output.t, rt->cpu_mtp_chain_h, rt->mtp_logits, D, draft_v, 1);
    }

    free(cat); free(x0); free(u_b); free(sh_b); free(q_b);
    free(k_b); free(v_b); free(ff_b); free(del); free(del2);
    return true;
}

static bool nc_mtp_latch_pending_before_target_overwrite(nc_rt *rt) {
    if (!rt->mtp_bound || rt->mtp_pend_kind != NC_MTP_PEND_TARGET_ROW) return true;
    size_t row_b = sizeof(float) * (size_t)rt->s.n_embd;
    if (rt->on_cuda) {
        uint64_t src = rt->d_target_h + (uint64_t)((size_t)rt->mtp_pend_row * row_b);
        if (!gpu_nc_dtod_async(rt->gpu, rt->d_mtp_pend_h, src, row_b, 0)) return false;
    } else {
        memcpy(rt->cpu_mtp_pend_h,
               rt->cpu_target_h + (size_t)rt->mtp_pend_row * (size_t)rt->s.n_embd,
               row_b);
    }
    rt->mtp_pend_kind = NC_MTP_PEND_SAVED;
    rt->mtp_pend_row  = -1;
    return true;
}

static bool nc_mtp_drain_queue(nc_rt *rt, model_t *m, bool want_logits) {
    if (!rt->mtp_bound) return false;
    if (rt->mtp_qn == 0) return true;
    int done = 0;
    while (done < rt->mtp_qn) {
        int c = (rt->mtp_qn - done) < rt->max_chunk ? (rt->mtp_qn - done) : rt->max_chunk;
        bool last = (done + c == rt->mtp_qn);
        bool ok = rt->on_cuda
            ? nc_mtp_forward_cuda(rt, m, rt->mtp_q_tok + done, rt->mtp_q_hrow + done,
                                  c, rt->mtp_kv_pos + done, want_logits && last)
            : nc_mtp_forward_cpu(rt, m, rt->mtp_q_tok + done, rt->mtp_q_hrow + done,
                                 c, rt->mtp_kv_pos + done, want_logits && last);
        if (!ok) {
            if (rt->on_cuda) rt->dev_err = true;
            return false;
        }
        done += c;
    }
    rt->mtp_kv_pos += rt->mtp_qn;
    rt->mtp_qn = 0;
    if (want_logits) rt->mtp_logits_target_pos = rt->mtp_target_fed;
    return true;
}

// -----------------------------------------------------------------------------
// Public model_t Seam Hooks
// -----------------------------------------------------------------------------
float *model_nemochonk_forward(model_t *m, const int32_t *tokens, int n,
                               int pos, bool want_logits, bool keep_all) {
    nc_rt *rt = nc_of(m);
    if (!rt || !tokens || n <= 0 || rt->dev_err) return NULL;
    rt->last_ok = false;

    if (pos < 0 || pos + n > rt->n_ctx) {
        fprintf(stderr, "error: nemochonk forward pos=%d n=%d exceeds context %d\n",
                pos, n, rt->n_ctx);
        return NULL;
    }
    if (pos != 0 && pos != rt->cur_pos) {
        fprintf(stderr, "error: nemochonk recurrent state cannot jump from pos %d to %d without reset at 0\n",
                rt->cur_pos, pos);
        return NULL;
    }
    for (int i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= rt->s.n_vocab) {
            fprintf(stderr, "error: nemochonk token id %d out of [0, %d)\n", tokens[i], rt->s.n_vocab);
            return NULL;
        }
    }

    if (pos == 0) {
        rt->gdp_live_slot = 0;
        rt->gdp_snap_pos  = -1;
        if (!rt->in_verify) rt->gdp_verify_n = 0;
    } else if (!rt->in_verify && rt->gdp_snap_pos >= 0 &&
               rt->gdp_live_slot == rt->gdp_snap_slot) {
        rt->gdp_snap_pos = -1;
    }

    // Drain any queued MTP pairs referencing d_target_h and latch pending row
    // BEFORE the upcoming target forward overwrites d_target_h!
    if (rt->mtp_bound) {
        if (rt->mtp_qn > 0 && !nc_mtp_drain_queue(rt, m, false)) return NULL;
        if (!nc_mtp_latch_pending_before_target_overwrite(rt)) return NULL;
    }

    if (keep_all) {
        if (n > rt->rows_cap) {
            float *nr = realloc(rt->rows, sizeof(float) * (size_t)n * (size_t)rt->s.n_vocab);
            if (!nr) return NULL;
            rt->rows = nr;
            rt->rows_cap = n;
        }
        rt->kept_n = n;
    } else {
        rt->kept_n = 0;
    }

    int done = 0;
    while (done < n) {
        int chunk = (n - done) < rt->max_chunk ? (n - done) : rt->max_chunk;
        bool is_last = (done + chunk == n);
        bool chunk_keep = keep_all;
        bool chunk_want = !keep_all && want_logits && is_last;
        float *dst = keep_all
            ? (rt->rows + (size_t)done * (size_t)rt->s.n_vocab)
            : m->logits;

        bool ok = rt->on_cuda
            ? nc_forward_chunk_cuda(rt, m, tokens + done, chunk, pos + done, done, chunk_want, chunk_keep, dst)
            : nc_forward_chunk_cpu(rt, m, tokens + done, chunk, pos + done, done, chunk_want, chunk_keep, dst);
        if (!ok) {
            if (rt->on_cuda) rt->dev_err = true;
            fprintf(stderr, "error: nemochonk forward failed at pos %d\n", pos + done);
            return NULL;
        }
        done += chunk;
    }

    rt->cur_pos = pos + n;
    rt->last_ok = true;
    if (keep_all) {
        memcpy(m->logits, rt->rows + (size_t)(n - 1) * (size_t)rt->s.n_vocab,
               sizeof(float) * (size_t)rt->s.n_vocab);
        return want_logits ? m->logits : NULL;
    }
    return want_logits ? m->logits : NULL;
}

float *model_nemochonk_row(model_t *m, int b) {
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->rows || b < 0 || b >= rt->kept_n) return NULL;
    return rt->rows + (size_t)b * (size_t)rt->s.n_vocab;
}

void model_nemochonk_free(model_t *m) {
    nc_rt *rt = nc_of(m);
    if (!rt) return;
    if (rt->warm_locked && rt->locked_addr) {
        plat_munlock(rt->locked_addr, rt->locked_len);
    }
    gpu_nc_host_free(rt->gpu, rt->h_slots, rt->p_slots);
    gpu_nc_host_free(rt->gpu, rt->h_weights, rt->p_weights);
    gpu_nc_host_free(rt->gpu, rt->h_zq, rt->p_zq);
    gpu_nc_host_free(rt->gpu, rt->h_exp_out, rt->p_exp_out);
    gpu_nc_host_free(rt->gpu, rt->h_hot_tasks, rt->p_hot_tasks);
    gpu_nc_host_free(rt->gpu, rt->h_pcie_w1, rt->p_pcie_w1);
    gpu_nc_host_free(rt->gpu, rt->h_pcie_w2, rt->p_pcie_w2);
    gpu_nc_host_free(rt->gpu, rt->h_pcie_tasks, rt->p_pcie_tasks);
    if (rt->gpu) {
        gpu_nc_free_ptr(rt->gpu, rt->d_scratch_arena);
        gpu_nc_free_ptr(rt->gpu, rt->d_mqa_arena);
        gpu_nc_free_ptr(rt->gpu, rt->d_gdp_arena);
        gpu_nc_free_ptr(rt->gpu, rt->d_hot_arena);
        gpu_nc_free_ptr(rt->gpu, rt->d_weights_arena);
        gpu_nc_close(rt->gpu);
    }
    free(rt->rows);
    free(rt->cpu_gdp_s);
    free(rt->cpu_gdp_conv);
    free(rt->cpu_mqa_k_fp8);
    free(rt->cpu_mqa_v_fp8);
    free(rt->cpu_mqa_scales);
    free(rt->cpu_idx_k_fp8);
    free(rt->cpu_idx_k_scale);
    free(rt->cpu_H);
    free(rt->cpu_scratch);
    free(rt->cpu_mtp_k_bf16);
    free(rt->cpu_mtp_v_bf16);
    free(rt->cpu_mtp_idx_k_fp8);
    free(rt->cpu_mtp_idx_k_scale);
    free(rt->cpu_target_h);
    free(rt->cpu_mtp_pend_h);
    free(rt->cpu_mtp_chain_h);
    free(rt->mtp_q_tok);
    free(rt->mtp_q_hrow);
    free(rt->mtp_logits);
    free(rt->worker_h);
    free(rt->worker_hq);
    free(rt->warm_picks_buf);
    free(rt);
    m->nemochonk = NULL;
}

bool model_nemochonk_cuda(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda;
}

int model_nemochonk_n_block(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt ? rt->s.n_trunk : 0;
}

int model_nemochonk_moe_layers(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt ? rt->s.n_moe_blocks : 0;
}

int model_nemochonk_moe_host_layers(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    if (!rt) return 0;
    // A requested hot split does not put any experts on a device after a CPU fallback.
    if (!rt->on_cuda) return rt->s.n_moe_blocks;
    int n = 0;
    for (int b = 0; b < rt->s.n_trunk; b++) {
        if (rt->s.block_ffn[b] == 'E' && rt->s.eff_hot[b] < rt->s.n_expert) n++;
    }
    return n;
}

int model_nemochonk_moe_hot_total(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    if (!rt || !rt->on_cuda) return 0;
    int tot = 0;
    for (int b = 0; b < rt->s.n_trunk; b++) {
        if (rt->s.block_ffn[b] == 'E') tot += (int)rt->s.eff_hot[b];
    }
    return tot;
}

bool model_nemochonk_last_ok(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->last_ok;
}

bool model_nemochonk_device_failed(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->dev_err;
}

const char *model_nemochonk_route_detail(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt ? rt->route_detail : "";
}

void model_nemochonk_each_host_range(const model_t *m,
                                     void (*fn)(const void *addr, size_t len, void *ctx),
                                     void *ctx) {
    const nc_rt *rt = nc_of(m);
    if (!rt || !fn) return;
    size_t map0_sz = 0;
    const void *map0 = gguf_map_part(&m->gf, 0, &map0_sz);
    if (!map0 || !map0_sz) return;
    if (!rt->on_cuda) {
        fn(map0, map0_sz, ctx);
        return;
    }
    if (rt->s.warm_region_offset > 0 && rt->s.warm_region_offset < map0_sz) {
        fn((const uint8_t *)map0 + rt->s.warm_region_offset,
           map0_sz - (size_t)rt->s.warm_region_offset, ctx);
    }
}

void model_nemochonk_mqa_tap(model_t *m, bool enable, int mqa_idx, int target_pos,
                             float *scores_out, int score_cap,
                             int32_t *keys_out, int keys_cap) {
    nc_rt *rt = nc_of(m);
    if (!rt) return;
    rt->tap_on        = enable;
    rt->tap_mqa_idx   = mqa_idx;
    rt->tap_pos       = target_pos;
    rt->tap_scores    = scores_out;
    rt->tap_score_cap = score_cap;
    rt->tap_keys      = keys_out;
    rt->tap_keys_cap  = keys_cap;
}

// -----------------------------------------------------------------------------
// Milestone 5 Public Seam Implementations: 5-Slot GDP Ring & Depth-3 MTP
// -----------------------------------------------------------------------------
bool model_nemochonk_verify(model_t *m, const int32_t *tokens, int n, int pos) {
    nc_rt *rt = nc_of(m);
    if (!rt || n <= 0 || n > rt->n_batch) return false;
    int s0 = (pos == 0) ? 0 : rt->gdp_live_slot;
    bool use_ring = (n <= 4);
    rt->in_verify = use_ring;
    float *res = model_nemochonk_forward(m, tokens, n, pos, true, true);
    rt->in_verify = false;
    if (!res) return false;
    if (use_ring) {
        for (int r = 0; r < n; r++) {
            int sl = (s0 + 1 + r) % 5;
            rt->gdp_row_slots[r] = sl;
            if (rt->gdp_snap_pos >= 0 && sl == rt->gdp_snap_slot)
                rt->gdp_snap_pos = -1;
        }
        rt->gdp_verify_pos = pos;
        rt->gdp_verify_n   = n;
        rt->gdp_live_slot  = rt->gdp_row_slots[n - 1];
    } else {
        rt->gdp_snap_pos = -1;
        rt->gdp_verify_n = 0;
    }
    return true;
}

void model_nemochonk_recurrent_reset(model_t *m) {
    nc_rt *rt = nc_of(m);
    if (!rt) return;
    rt->gdp_live_slot = 0;
    rt->gdp_snap_pos  = -1;
    rt->gdp_verify_n  = 0;
    rt->cur_pos       = 0;
}

bool model_nemochonk_recurrent_snapshot(model_t *m, int pos) {
    nc_rt *rt = nc_of(m);
    if (!rt || pos < 0) return false;
    rt->gdp_snap_slot = (pos == 0) ? 0 : rt->gdp_live_slot;
    rt->gdp_snap_pos  = pos;
    return true;
}

bool model_nemochonk_recurrent_restore(model_t *m, int pos) {
    nc_rt *rt = nc_of(m);
    if (!rt || pos < 0 || pos != rt->gdp_snap_pos) return false;
    rt->gdp_live_slot = rt->gdp_snap_slot;
    rt->cur_pos       = pos;
    rt->gdp_verify_n  = 0;
    return true;
}

bool model_nemochonk_recurrent_restore_row(model_t *m, int r) {
    nc_rt *rt = nc_of(m);
    if (!rt || r < 0 || r >= rt->gdp_verify_n) return false;
    rt->gdp_live_slot = rt->gdp_row_slots[r];
    rt->cur_pos       = rt->gdp_verify_pos + r + 1;
    rt->gdp_verify_n  = 0;
    return true;
}

int model_nemochonk_gdp_live_slot(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt ? rt->gdp_live_slot : 0;
}

bool model_nemochonk_mtp_ready(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->mtp_bound && !rt->dev_err;
}

int model_nemochonk_mtp_position(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt ? rt->mtp_target_fed : 0;
}

void model_nemochonk_mtp_reset(model_t *m, int pos) {
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound) return;
    if (pos <= 0) {
        rt->mtp_qn                = 0;
        rt->mtp_kv_pos            = 0;
        rt->mtp_target_fed        = 0;
        rt->mtp_logits_target_pos = -1;
        rt->mtp_pend_kind         = NC_MTP_PEND_NONE;
        rt->mtp_pend_row          = -1;
        if (rt->on_cuda) {
            (void)gpu_nc_memset_zero(rt->gpu, rt->d_mtp_pend_h, sizeof(float) * (size_t)rt->s.n_embd);
        } else if (rt->cpu_mtp_pend_h) {
            memset(rt->cpu_mtp_pend_h, 0, sizeof(float) * (size_t)rt->s.n_embd);
        }
    } else {
        rt->mtp_qn                = 0;
        rt->mtp_kv_pos            = pos - 1;
        rt->mtp_target_fed        = pos;
        rt->mtp_logits_target_pos = -1;
        if (rt->mtp_pend_kind == NC_MTP_PEND_NONE)
            rt->mtp_pend_kind = NC_MTP_PEND_SAVED;
    }
}

void model_nemochonk_mtp_note_row(model_t *m, int b) {
    nc_rt *rt = nc_of(m);
    int cap = rt ? (rt->n_batch > rt->max_chunk ? rt->n_batch : rt->max_chunk) : 0;
    if (!rt || !rt->mtp_bound || b < 0 || b >= cap) return;
    rt->mtp_pend_kind = NC_MTP_PEND_TARGET_ROW;
    rt->mtp_pend_row  = b;
}

void model_nemochonk_mtp_note_hidden(model_t *m, const float *h) {
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound || !h) return;
    size_t rb = sizeof(float) * (size_t)rt->s.n_embd;
    if (rt->on_cuda) {
        if (!gpu_nc_htod(rt->gpu, rt->d_mtp_pend_h, h, rb)) { rt->dev_err = true; return; }
    } else {
        memcpy(rt->cpu_mtp_pend_h, h, rb);
    }
    rt->mtp_pend_kind = NC_MTP_PEND_SAVED;
    rt->mtp_pend_row  = -1;
}

bool model_nemochonk_mtp_feed(model_t *m, int32_t tok) {
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound || rt->dev_err) return false;
    if (tok < 0 || tok >= rt->s.n_vocab) return false;

    // Target pos 0 (BOS) has no earlier target hidden state; skip dummy pair so
    // prompt[1..N-1] + seed pair 1-to-1 with target h[0..N-1] (M4-M5.md line 19).
    if (rt->mtp_target_fed == 0 && rt->mtp_pend_kind == NC_MTP_PEND_NONE) {
        rt->mtp_target_fed = 1;
        return true;
    }

    int qcap = rt->n_batch > rt->max_chunk ? rt->n_batch : rt->max_chunk;
    if (rt->mtp_qn >= qcap && !nc_mtp_drain_queue(rt, m, false)) return false;
    if (rt->mtp_kv_pos + rt->mtp_qn >= rt->n_ctx) return false;

    int hr = (rt->mtp_pend_kind == NC_MTP_PEND_TARGET_ROW) ? rt->mtp_pend_row : -1;
    rt->mtp_q_tok[rt->mtp_qn]  = tok;
    rt->mtp_q_hrow[rt->mtp_qn] = hr;
    rt->mtp_qn++;
    rt->mtp_target_fed++;
    return true;
}

float *model_nemochonk_mtp_draft_logits(model_t *m) {
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound || rt->dev_err) return NULL;
    if (rt->mtp_qn > 0 && !nc_mtp_drain_queue(rt, m, true)) return NULL;
    return (rt->mtp_logits_target_pos == rt->mtp_target_fed) ? rt->mtp_logits : NULL;
}

float *model_nemochonk_mtp_step(model_t *m, const float *h, int32_t tok, int pos) {
    (void)h;
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound || rt->dev_err || rt->mtp_qn != 0) return NULL;
    if (tok < 0 || tok >= rt->s.n_vocab) return NULL;
    int mtp_slot = pos - 1; // shifted KV slot (e.g. target pos 65 -> MTP KV slot 64, length 65)
    if (mtp_slot < 0 || mtp_slot >= rt->n_ctx) return NULL;
    int32_t hr = -2; // read chained hidden state d_mtp_chain_h / cpu_mtp_chain_h
    bool ok = rt->on_cuda
        ? nc_mtp_forward_cuda(rt, m, &tok, &hr, 1, mtp_slot, true)
        : nc_mtp_forward_cpu(rt, m, &tok, &hr, 1, mtp_slot, true);
    if (!ok) {
        if (rt->on_cuda) rt->dev_err = true;
        return NULL;
    }
    return rt->mtp_logits;
}

const float *model_nemochonk_mtp_hidden(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return (rt && rt->mtp_bound) ? rt->cpu_mtp_chain_h : NULL;
}
