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
#include "fpclass.h"
#include "gpu.h"
#include "pmath.h"
#include "quants.h"
#include "tpool.h"
#include "vision.h"

#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define NC_NEON 1
#endif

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

void nc_quantize_q8_cpu(const float *x, nc_q8_block *out, int n_cols, int n_rows);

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
// 3. AArch64 NEON with optional dot-product instructions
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

static inline uint16_t nc_u16_le_host(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t nc_u32_le_host(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void nc_get_scale_min_k4_host(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

static inline float nc_q4k_elem_host(const uint8_t *blk, int ib, int l) {
    float dall = nc_f16_bits_to_f32(nc_u16_le_host(blk + 0));
    float dmin = nc_f16_bits_to_f32(nc_u16_le_host(blk + 2));
    uint8_t sc, mn;
    nc_get_scale_min_k4_host(ib, blk + 4, &sc, &mn);
    float d = dall * (float)sc;
    float m = dmin * (float)mn;
    uint8_t qb = blk[16 + (ib >> 1) * 32 + l];
    uint8_t qv = (ib & 1) ? (qb >> 4) : (qb & 0xFu);
    return (d * (float)qv) - m;
}

static inline float nc_q5k_elem_host(const uint8_t *blk, int ib, int l) {
    float dall = nc_f16_bits_to_f32(nc_u16_le_host(blk + 0));
    float dmin = nc_f16_bits_to_f32(nc_u16_le_host(blk + 2));
    uint8_t sc, mn;
    nc_get_scale_min_k4_host(ib, blk + 4, &sc, &mn);
    float d = dall * (float)sc;
    float m = dmin * (float)mn;
    uint8_t qb = blk[48 + (ib >> 1) * 32 + l];
    uint8_t qlo = (ib & 1) ? (qb >> 4) : (qb & 0xFu);
    uint8_t qhi = (blk[16 + l] & (uint8_t)(1u << ib)) ? 16u : 0u;
    return (d * (float)(qlo + qhi)) - m;
}

static inline float nc_q6k_elem_host(const uint8_t *blk, int ib, int l) {
    float dall = nc_f16_bits_to_f32(nc_u16_le_host(blk + 208));
    int half_i = ib >> 2;
    int sub4   = ib & 3;
    uint8_t qlb = blk[half_i * 64 + ((sub4 & 1) ? 32 : 0) + l];
    uint8_t qhb = blk[128 + half_i * 32 + l];
    uint8_t qlo = (sub4 >= 2) ? (qlb >> 4) : (qlb & 0xFu);
    uint8_t qhi = (qhb >> (2 * sub4)) & 3u;
    int qv = (int)(qlo | (qhi << 4)) - 32;
    int sc = (int)(int8_t)blk[192 + ib * 2 + (l >> 4)];
    return (dall * (float)sc) * (float)qv;
}

// Two four-byte magnitudes and one sign bit per lane. IQ3 grid
// magnitudes fit signed bytes, so SDOT preserves the integer sum.
static inline int32_t nc_iq3_dot8(uint32_t lo, uint32_t hi, uint8_t signs, const int8_t *x) {
#if defined(NC_NEON) && defined(__ARM_FEATURE_DOTPROD) && defined(__AARCH64EL__)
    const uint8x8_t bits = {1, 2, 4, 8, 16, 32, 64, 128};
    uint8x8_t mask = vtst_u8(vdup_n_u8(signs), bits);
    uint8x8_t mag = vcreate_u8((uint64_t)hi << 32 | lo);
    int8x8_t w = vreinterpret_s8_u8(vsub_u8(veor_u8(mag, mask), mask));
    return vaddv_s32(vdot_s32(vdup_n_s32(0), w, vld1_s8(x)));
#else
    int32_t dot = 0;
    for (int j = 0; j < 4; j++) {
        int a = (int)((lo >> (8 * j)) & 255u);
        int b = (int)((hi >> (8 * j)) & 255u);
        dot += (signs & (1u << j) ? -a : a) * x[j];
        dot += (signs & (16u << j) ? -b : b) * x[j + 4];
    }
    return dot;
#endif
}

static void nc_iq3xxs_matvec_q8_ref(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
    const uint32_t *grid = quants_iq3xxs_grid();
    const uint8_t  *ksigns = quants_ksigns_iq2xs();
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)(n_in >> 8) * 98u;
    for (int row_i = 0; row_i < n_out; row_i++) {
        const uint8_t *wrow = W + (size_t)row_i * row_bytes;
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *blk = wrow + (size_t)(b >> 3) * 98u;
            int ib = b & 7;
            float d = nc_f16_bits_to_f32(nc_u16_le_host(blk));
            uint32_t aux = nc_u32_le_host(blk + 66 + 4 * ib);
            float db = (d * (0.5f + (float)(aux >> 28))) * 0.5f;
            const uint8_t *qs = blk + 2 + 8 * ib;
            const nc_q8_block *xb = &xq[b];
            int32_t ib_dot = 0;
            for (int l = 0; l < 4; l++) {
                uint32_t g1 = grid[qs[2 * l + 0]];
                uint32_t g2 = grid[qs[2 * l + 1]];
                uint8_t signs = ksigns[(aux >> (7 * l)) & 127u];
                ib_dot += nc_iq3_dot8(g1, g2, signs, xb->qs + 8 * l);
            }
            float sc = db * xb->d;
            acc[ib] = acc[ib] + ((float)ib_dot * sc);
        }
        float val = nc_reduce8_f32(acc);
        y[row_i] = apply_act ? nc_clamped_relu2_scalar(val) : val;
    }
}

static void nc_iq3s_matvec_q8_ref(const uint8_t *W, const nc_q8_block *xq,
                                  float *y, int n_in, int n_out, bool apply_act) {
    const uint32_t *grid = quants_iq3s_grid();
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)(n_in >> 8) * 110u;
    for (int row_i = 0; row_i < n_out; row_i++) {
        const uint8_t *wrow = W + (size_t)row_i * row_bytes;
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *blk = wrow + (size_t)(b >> 3) * 110u;
            int ib = b & 7;
            float d = nc_f16_bits_to_f32(nc_u16_le_host(blk));
            uint8_t scb = blk[106 + (ib >> 1)];
            uint8_t nib = (ib & 1) ? (scb >> 4) : (scb & 0xFu);
            float db = d * (float)(1 + 2 * (int)nib);
            uint32_t hb = (uint32_t)blk[66 + ib];
            const uint8_t *qs  = blk + 2 + 8 * ib;
            const uint8_t *sgn = blk + 74 + 4 * ib;
            const nc_q8_block *xb = &xq[b];
            int32_t ib_dot = 0;
            for (int l = 0; l < 4; l++) {
                uint32_t g1 = grid[(uint32_t)qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256u)];
                uint32_t g2 = grid[(uint32_t)qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
                uint8_t signs = sgn[l];
                ib_dot += nc_iq3_dot8(g1, g2, signs, xb->qs + 8 * l);
            }
            float sc = db * xb->d;
            acc[ib] = acc[ib] + ((float)ib_dot * sc);
        }
        float val = nc_reduce8_f32(acc);
        y[row_i] = apply_act ? nc_clamped_relu2_scalar(val) : val;
    }
}

// Keep the baseline ISA of the distributed binary. Only these kernels
// and their helpers may use the wider instructions. The compiler's
// CPU check includes OS support for saving the extended register state.
#if defined(__x86_64__) && (__GNUC__ >= 9 || (defined(__clang__) && __clang_major__ >= 12))
#define NC_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#define NC_VBMI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")))
static bool nc_use_vnni(void) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
}
static bool nc_use_vbmi(void) {
    return nc_use_vnni() && __builtin_cpu_supports("avx512vbmi");
}
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#define NC_VNNI
static bool nc_use_vnni(void) { return true; }
#ifdef __AVX512VBMI__
#define NC_VBMI
static bool nc_use_vbmi(void) { return true; }
#endif
#endif

#ifdef NC_VNNI
// 0-ULP bit-identical AVX-512 block-32 Q8 quantizer
NC_VNNI static void nc_quantize_q8_vnni(const float *x, nc_q8_block *out, int n_cols, int n_rows) {
    int total = n_rows * (n_cols >> 5);
    const __m512 half512 = _mm512_set1_ps(0.5f);
    const __m512 zero512 = _mm512_setzero_ps();
    const __m512i one_i  = _mm512_set1_epi32(1);
    const __m512i max_i  = _mm512_set1_epi32(127);
    const __m512i zero_i = _mm512_setzero_si512();

    for (int idx = 0; idx < total; idx++) {
        const float *xp = x + (size_t)idx * 32u;
        __m512 v0 = _mm512_loadu_ps(xp);
        __m512 v1 = _mm512_loadu_ps(xp + 16);
        __m512 a0 = _mm512_abs_ps(v0);
        __m512 a1 = _mm512_abs_ps(v1);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float d = amax / 127.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        __m512 idv = _mm512_set1_ps(id);

        __m512 sv0 = _mm512_mul_ps(v0, idv);
        __m512 av0 = _mm512_abs_ps(sv0);
        __m512i iv0 = _mm512_cvttps_epi32(_mm512_add_ps(av0, half512));
        __mmask16 dec0 = _mm512_cmp_ps_mask(_mm512_sub_ps(_mm512_cvtepi32_ps(iv0), av0), half512, _CMP_GT_OQ);
        iv0 = _mm512_mask_sub_epi32(iv0, dec0, iv0, one_i);
        iv0 = _mm512_min_epi32(iv0, max_i);
        __mmask16 neg0 = _mm512_cmp_ps_mask(sv0, zero512, _CMP_LT_OQ);
        iv0 = _mm512_mask_sub_epi32(iv0, neg0, zero_i, iv0);

        __m512 sv1 = _mm512_mul_ps(v1, idv);
        __m512 av1 = _mm512_abs_ps(sv1);
        __m512i iv1 = _mm512_cvttps_epi32(_mm512_add_ps(av1, half512));
        __mmask16 dec1 = _mm512_cmp_ps_mask(_mm512_sub_ps(_mm512_cvtepi32_ps(iv1), av1), half512, _CMP_GT_OQ);
        iv1 = _mm512_mask_sub_epi32(iv1, dec1, iv1, one_i);
        iv1 = _mm512_min_epi32(iv1, max_i);
        __mmask16 neg1 = _mm512_cmp_ps_mask(sv1, zero512, _CMP_LT_OQ);
        iv1 = _mm512_mask_sub_epi32(iv1, neg1, zero_i, iv1);

        _mm_storeu_si128((__m128i *)(out[idx].qs),      _mm512_cvtepi32_epi8(iv0));
        _mm_storeu_si128((__m128i *)(out[idx].qs + 16), _mm512_cvtepi32_epi8(iv1));
        out[idx].d = d;
        out[idx].sum_q = _mm512_reduce_add_epi32(_mm512_add_epi32(iv0, iv1));
    }
}

// Branchless 8-wide E8M0 -> FP32 scale decoder (0-ULP bit-identical across all 0..255 codes)
NC_VNNI static inline __m256 nc_e8m0_x8_ps(const uint8_t *wb) {
    __m128i b8 = _mm_setr_epi8((char)wb[0 * 17], (char)wb[1 * 17], (char)wb[2 * 17], (char)wb[3 * 17],
                               (char)wb[4 * 17], (char)wb[5 * 17], (char)wb[6 * 17], (char)wb[7 * 17],
                               0, 0, 0, 0, 0, 0, 0, 0);
    __m256i e32 = _mm256_cvtepu8_epi32(b8);
    __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e32, _mm256_set1_epi32(1)), 23);
    __mmask8 m0   = _mm256_cmpeq_epi32_mask(e32, _mm256_setzero_si256());
    __mmask8 m1   = _mm256_cmpeq_epi32_mask(e32, _mm256_set1_epi32(1));
    __mmask8 m255 = _mm256_cmpeq_epi32_mask(e32, _mm256_set1_epi32(255));
    norm = _mm256_mask_mov_epi32(norm, m0,   _mm256_set1_epi32(0x00200000));
    norm = _mm256_mask_mov_epi32(norm, m1,   _mm256_set1_epi32(0x00400000));
    norm = _mm256_mask_mov_epi32(norm, m255, _mm256_set1_epi32(0x7F800000));
    return _mm256_castsi256_ps(norm);
}

typedef struct {
    __m512i xlo_a;
    __m512i xhi_a;
    __m512i xlo_b;
    __m512i xhi_b;
    __m128i bias_a;
    __m128i bias_b;
    __m256  xd8;
} nc_q8_pack8;

NC_VNNI static inline void nc_pack_xq_col_bias(const nc_q8_block *xq, nc_q8_pack8 *dst, int n_sb, int bias_mul) {
    for (int sb = 0; sb < n_sb; sb++) {
        int b = sb * 8;
        __m128i xl_a0 = _mm_loadu_si128((const __m128i *)xq[b + 0].qs);
        __m128i xl_a1 = _mm_loadu_si128((const __m128i *)xq[b + 1].qs);
        __m128i xl_a2 = _mm_loadu_si128((const __m128i *)xq[b + 2].qs);
        __m128i xl_a3 = _mm_loadu_si128((const __m128i *)xq[b + 3].qs);
        dst[sb].xlo_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xl_a0), xl_a1, 1), xl_a2, 2), xl_a3, 3);

        __m128i xh_a0 = _mm_loadu_si128((const __m128i *)(xq[b + 0].qs + 16));
        __m128i xh_a1 = _mm_loadu_si128((const __m128i *)(xq[b + 1].qs + 16));
        __m128i xh_a2 = _mm_loadu_si128((const __m128i *)(xq[b + 2].qs + 16));
        __m128i xh_a3 = _mm_loadu_si128((const __m128i *)(xq[b + 3].qs + 16));
        dst[sb].xhi_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xh_a0), xh_a1, 1), xh_a2, 2), xh_a3, 3);

        __m128i xl_b0 = _mm_loadu_si128((const __m128i *)xq[b + 4].qs);
        __m128i xl_b1 = _mm_loadu_si128((const __m128i *)xq[b + 5].qs);
        __m128i xl_b2 = _mm_loadu_si128((const __m128i *)xq[b + 6].qs);
        __m128i xl_b3 = _mm_loadu_si128((const __m128i *)xq[b + 7].qs);
        dst[sb].xlo_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xl_b0), xl_b1, 1), xl_b2, 2), xl_b3, 3);

        __m128i xh_b0 = _mm_loadu_si128((const __m128i *)(xq[b + 4].qs + 16));
        __m128i xh_b1 = _mm_loadu_si128((const __m128i *)(xq[b + 5].qs + 16));
        __m128i xh_b2 = _mm_loadu_si128((const __m128i *)(xq[b + 6].qs + 16));
        __m128i xh_b3 = _mm_loadu_si128((const __m128i *)(xq[b + 7].qs + 16));
        dst[sb].xhi_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(xh_b0), xh_b1, 1), xh_b2, 2), xh_b3, 3);

        dst[sb].bias_a = _mm_setr_epi32(bias_mul * xq[b + 0].sum_q, bias_mul * xq[b + 1].sum_q,
                                        bias_mul * xq[b + 2].sum_q, bias_mul * xq[b + 3].sum_q);
        dst[sb].bias_b = _mm_setr_epi32(bias_mul * xq[b + 4].sum_q, bias_mul * xq[b + 5].sum_q,
                                        bias_mul * xq[b + 6].sum_q, bias_mul * xq[b + 7].sum_q);
        dst[sb].xd8 = _mm256_setr_ps(xq[b + 0].d, xq[b + 1].d, xq[b + 2].d, xq[b + 3].d,
                                     xq[b + 4].d, xq[b + 5].d, xq[b + 6].d, xq[b + 7].d);
    }
}

NC_VNNI static inline void nc_pack_xq_col(const nc_q8_block *xq, nc_q8_pack8 *dst, int n_sb) {
    nc_pack_xq_col_bias(xq, dst, n_sb, 12);
}

// 0-ULP bit-identical 8-wide AVX-512 double-polynomial clamped_relu2(x)
NC_VNNI static inline __m256 nc_clamped_relu2_x8_vnni(__m256 xv) {
    const __m256 zero_f = _mm256_setzero_ps();
    __mmask8 pos = _mm256_cmp_ps_mask(xv, zero_f, _CMP_GT_OQ);
    if (pos == 0) return zero_f;

    __m256 sv = _mm256_maskz_mul_ps(pos, xv, _mm256_set1_ps(0.0625f));
    __m512d xd = _mm512_cvtps_pd(sv);

    __mmask8 m_hi   = _mm512_cmp_pd_mask(xd, _mm512_set1_pd(20.0), _CMP_GT_OQ);
    __mmask8 m_tiny = _mm512_cmp_pd_mask(xd, _mm512_set1_pd(1e-4), _CMP_LT_OQ);

    __m512d xd2 = _mm512_mul_pd(xd, xd);
    __m512d tiny_d = _mm512_mul_pd(xd, _mm512_sub_pd(_mm512_set1_pd(1.0),
                                                     _mm512_mul_pd(xd2, _mm512_set1_pd(1.0 / 3.0))));
    __m256 tiny_f = _mm512_cvtpd_ps(tiny_d);

    __m512d two_x = _mm512_min_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), xd), _mm512_set1_pd(40.0));
    __m512d kd = _mm512_mul_pd(two_x, _mm512_set1_pd(1.44269504088896338700e+00));
    __m256i ki = _mm512_cvttpd_epi32(_mm512_add_pd(kd, _mm512_set1_pd(0.5)));
    __m512d kf = _mm512_cvtepi32_pd(ki);
    __m512d r  = _mm512_sub_pd(_mm512_sub_pd(two_x, _mm512_mul_pd(kf, _mm512_set1_pd(6.93147180369123816490e-01))),
                               _mm512_mul_pd(kf, _mm512_set1_pd(1.90821492927058770002e-10)));

    __m512d p = _mm512_set1_pd(1.0 / 6227020800.0);
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 479001600.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 39916800.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 3628800.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 362880.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(0.5));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0));
    p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(1.0));

    __m512i k64 = _mm512_cvtepi32_epi64(_mm256_add_epi32(ki, _mm256_set1_epi32(1023)));
    __m512d pow2k = _mm512_castsi512_pd(_mm512_slli_epi64(k64, 52));
    __m512d e = _mm512_mul_pd(p, pow2k);
    __m512d one_d = _mm512_set1_pd(1.0);
    __m256 th_f = _mm512_cvtpd_ps(_mm512_div_pd(_mm512_sub_pd(e, one_d), _mm512_add_pd(e, one_d)));

    th_f = _mm256_mask_mov_ps(th_f, m_tiny, tiny_f);
    th_f = _mm256_mask_mov_ps(th_f, m_hi, _mm256_set1_ps(1.0f));

    __m256 cv = _mm256_mul_ps(_mm256_set1_ps(16.0f), th_f);
    __mmask8 cpos = (pos & _mm256_cmp_ps_mask(cv, zero_f, _CMP_GT_OQ));
    return _mm256_maskz_mul_ps(cpos, cv, cv);
}

NC_VNNI static inline void nc_clamped_relu2_inplace_vnni(float *y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, nc_clamped_relu2_x8_vnni(_mm256_loadu_ps(y + i)));
    }
    for (; i < n; i++) {
        y[i] = nc_clamped_relu2_scalar(y[i]);
    }
}
#endif

static inline void nc_clamped_relu2_inplace_cpu(float *y, int n) {
#ifdef NC_VNNI
    if (nc_use_vnni()) {
        unsigned csr = nc_mxcsr_strict_enter();
        nc_clamped_relu2_inplace_vnni(y, n);
        nc_mxcsr_strict_leave(csr);
        return;
    }
#endif
    for (int i = 0; i < n; i++) y[i] = nc_clamped_relu2_scalar(y[i]);
}

void nc_quantize_q8_cpu(const float *x, nc_q8_block *out, int n_cols, int n_rows) {
#ifdef NC_VNNI
    if (nc_use_vnni()) {
        unsigned csr = nc_mxcsr_strict_enter();
        nc_quantize_q8_vnni(x, out, n_cols, n_rows);
        nc_mxcsr_strict_leave(csr);
        return;
    }
#endif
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

static const char *nc_host_mx_kernel(void) {
#ifdef NC_VNNI
    if (nc_use_vnni()) return "avx512vnni";
#endif
#ifdef __AVX2__
    return "avx2";
#elif defined(NC_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return "neon_dot";
#elif defined(NC_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

#ifdef NC_VNNI
NC_VNNI static inline __m128i nc_hsum4x4_epi32(__m512i p16) {
    __m128i sa = _mm512_castsi512_si128(p16);
    __m128i sb = _mm512_extracti32x4_epi32(p16, 1);
    __m128i sc = _mm512_extracti32x4_epi32(p16, 2);
    __m128i sd = _mm512_extracti32x4_epi32(p16, 3);
    __m128i ab = _mm_hadd_epi32(sa, sb);
    __m128i cd = _mm_hadd_epi32(sc, sd);
    return _mm_hadd_epi32(ab, cd);
}

NC_VNNI static inline void nc_mxfp4_load_unpack8_vnni(
    const uint8_t *wb, __m512i tbl512, __m512i m0f512,
    __m512i *u_lo_a, __m512i *u_hi_a,
    __m512i *u_lo_b, __m512i *u_hi_b,
    __m256 *ws8)
{
    __m128i qa0 = _mm_loadu_si128((const __m128i *)(wb + 0 * 17 + 1));
    __m128i qa1 = _mm_loadu_si128((const __m128i *)(wb + 1 * 17 + 1));
    __m128i qa2 = _mm_loadu_si128((const __m128i *)(wb + 2 * 17 + 1));
    __m128i qa3 = _mm_loadu_si128((const __m128i *)(wb + 3 * 17 + 1));
    __m512i qa = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(qa0), qa1, 1), qa2, 2), qa3, 3);
    *u_lo_a = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qa, m0f512));
    *u_hi_a = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qa, 4), m0f512));

    __m128i qb0 = _mm_loadu_si128((const __m128i *)(wb + 4 * 17 + 1));
    __m128i qb1 = _mm_loadu_si128((const __m128i *)(wb + 5 * 17 + 1));
    __m128i qb2 = _mm_loadu_si128((const __m128i *)(wb + 6 * 17 + 1));
    __m128i qb3 = _mm_loadu_si128((const __m128i *)(wb + 7 * 17 + 1));
    __m512i qb = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(qb0), qb1, 1), qb2, 2), qb3, 3);
    *u_lo_b = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qb, m0f512));
    *u_hi_b = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qb, 4), m0f512));

    *ws8 = nc_e8m0_x8_ps(wb);
}

#ifdef NC_VBMI
static const uint8_t g_nc_vbmi_q_perm[64] = {
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
   112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127
};
static const uint8_t g_nc_vbmi_sc_perm[64] = {
    0, 17, 34, 51, 64, 81, 98, 115,
    0,  0,  0,  0,  0,  0,  0,   0,
    0,  0,  0,  0,  0,  0,  0,   0,
    0,  0,  0,  0,  0,  0,  0,   0,
    0,  0,  0,  0,  0,  0,  0,   0,
    0,  0,  0,  0,  0,  0,  0,   0,
    0,  0,  0,  0,  0,  0,  0,   0,
    0,  0,  0,  0,  0,  0,  0,   0
};

NC_VBMI static inline void nc_mxfp4_load_unpack8_vbmi(
    const uint8_t *wb, __m512i tbl512, __m512i m0f512,
    __m512i q_perm, __m512i sc_perm,
    __m512i *u_lo_a, __m512i *u_hi_a,
    __m512i *u_lo_b, __m512i *u_hi_b,
    __m256 *ws8)
{
    __m512i v0_a = _mm512_loadu_si512((const void *)(wb + 0));
    __m512i v1_a = _mm512_loadu_si512((const void *)(wb + 4));
    __m512i v0_b = _mm512_loadu_si512((const void *)(wb + 68));
    __m512i v1_b = _mm512_loadu_si512((const void *)(wb + 72));

    __m512i qa = _mm512_permutex2var_epi8(v0_a, q_perm, v1_a);
    __m512i qb = _mm512_permutex2var_epi8(v0_b, q_perm, v1_b);
    *u_lo_a = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qa, m0f512));
    *u_hi_a = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qa, 4), m0f512));
    *u_lo_b = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(qb, m0f512));
    *u_hi_b = _mm512_shuffle_epi8(tbl512, _mm512_and_si512(_mm512_srli_epi16(qb, 4), m0f512));

    __m128i b8 = _mm512_castsi512_si128(_mm512_permutex2var_epi8(v0_a, sc_perm, v0_b));
    __m256i e32 = _mm256_cvtepu8_epi32(b8);
    __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e32, _mm256_set1_epi32(1)), 23);
    __mmask8 m0   = _mm256_cmpeq_epi32_mask(e32, _mm256_setzero_si256());
    __mmask8 m1   = _mm256_cmpeq_epi32_mask(e32, _mm256_set1_epi32(1));
    __mmask8 m255 = _mm256_cmpeq_epi32_mask(e32, _mm256_set1_epi32(255));
    norm = _mm256_mask_mov_epi32(norm, m0,   _mm256_set1_epi32(0x00200000));
    norm = _mm256_mask_mov_epi32(norm, m1,   _mm256_set1_epi32(0x00400000));
    norm = _mm256_mask_mov_epi32(norm, m255, _mm256_set1_epi32(0x7F800000));
    *ws8 = _mm256_castsi256_ps(norm);
}
#endif

NC_VNNI static inline __m256 nc_dot_pack8_vnni(
    __m256 acc, __m512i u_lo_a, __m512i u_hi_a, __m512i u_lo_b, __m512i u_hi_b,
    __m256 ws8, const nc_q8_pack8 *pk)
{
    __m512i pa = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u_lo_a, pk->xlo_a);
    pa = _mm512_dpbusd_epi32(pa, u_hi_a, pk->xhi_a);
    __m128i ia = _mm_sub_epi32(nc_hsum4x4_epi32(pa), pk->bias_a);

    __m512i pb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u_lo_b, pk->xlo_b);
    pb = _mm512_dpbusd_epi32(pb, u_hi_b, pk->xhi_b);
    __m128i ib = _mm_sub_epi32(nc_hsum4x4_epi32(pb), pk->bias_b);

    __m256 f8 = _mm256_cvtepi32_ps(_mm256_set_m128i(ib, ia));
    return _mm256_add_ps(acc, _mm256_mul_ps(f8, _mm256_mul_ps(ws8, pk->xd8)));
}

NC_VNNI static void nc_mxfp4_matvec_q8_vnni(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
    unsigned csr = nc_mxcsr_strict_enter();
    const int n_blocks = n_in >> 5;
    const int n_sb = n_blocks >> 3;
    const size_t row_bytes = (size_t)n_blocks * 17u;
    const __m128i tbl128 = _mm_loadu_si128((const __m128i *)g_nc_e2m1_u8);
    const __m512i tbl512 = _mm512_broadcast_i32x4(tbl128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);
#ifdef NC_VBMI
    const bool use_vbmi = nc_use_vbmi();
    const __m512i q_perm  = _mm512_loadu_si512((const void *)g_nc_vbmi_q_perm);
    const __m512i sc_perm = _mm512_loadu_si512((const void *)g_nc_vbmi_sc_perm);
#endif

    __attribute__((aligned(64))) nc_q8_pack8 pk_stk[32];
    void *pk_raw = NULL;
    nc_q8_pack8 *pk = pk_stk;
    if (n_sb > 32) {
        size_t pkb = (size_t)n_sb * sizeof(nc_q8_pack8) + 64u;
        pk_raw = malloc(pkb);
        pk = pk_raw ? (nc_q8_pack8 *)(((uintptr_t)pk_raw + 63u) & ~(uintptr_t)63u) : NULL;
    }
    if (n_sb > 0 && pk) {
        nc_pack_xq_col(xq, pk, n_sb);
    }

    int row_i = 0;
    for (; n_sb > 0 && pk && row_i + 4 <= n_out; row_i += 4) {
        const uint8_t *wrs[4] = {
            W + (size_t)(row_i + 0) * row_bytes,
            W + (size_t)(row_i + 1) * row_bytes,
            W + (size_t)(row_i + 2) * row_bytes,
            W + (size_t)(row_i + 3) * row_bytes
        };
        __m256 accs[4] = {
            _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps()
        };

        for (int sb = 0; sb < n_sb; sb++) {
            const nc_q8_pack8 *pkb = &pk[sb];
            size_t boff = (size_t)sb * (8u * 17u);
            for (int r = 0; r < 4; r++) {
                __m512i ula, uha, ulb, uhb;
                __m256 ws8;
#ifdef NC_VBMI
                if (use_vbmi)
                    nc_mxfp4_load_unpack8_vbmi(wrs[r] + boff, tbl512, m0f512, q_perm, sc_perm, &ula, &uha, &ulb, &uhb, &ws8);
                else
#endif
                    nc_mxfp4_load_unpack8_vnni(wrs[r] + boff, tbl512, m0f512, &ula, &uha, &ulb, &uhb, &ws8);
                accs[r] = nc_dot_pack8_vnni(accs[r], ula, uha, ulb, uhb, ws8, pkb);
            }
        }

        float lanes[4][8];
        for (int r = 0; r < 4; r++) _mm256_storeu_ps(lanes[r], accs[r]);

        for (int b_rem = n_sb * 8; b_rem < n_blocks; b_rem++) {
            const nc_q8_block *xb = &xq[b_rem];
            __m128i x0 = _mm_loadu_si128((const __m128i *)xb->qs);
            __m128i x1 = _mm_loadu_si128((const __m128i *)(xb->qs + 16));
            __m128i m0f = _mm_set1_epi8(0x0F);
            int l = b_rem & 7;
            for (int r = 0; r < 4; r++) {
                const uint8_t *wb = wrs[r] + (size_t)b_rem * 17u;
                __m128i q = _mm_loadu_si128((const __m128i *)(wb + 1));
                __m128i p4 = _mm_dpbusd_epi32(_mm_setzero_si128(),
                                              _mm_shuffle_epi8(tbl128, _mm_and_si128(q, m0f)), x0);
                p4 = _mm_dpbusd_epi32(p4, _mm_shuffle_epi8(tbl128, _mm_and_si128(_mm_srli_epi16(q, 4), m0f)), x1);
                p4 = _mm_hadd_epi32(p4, p4);
                p4 = _mm_hadd_epi32(p4, p4);
                int32_t ib = _mm_cvtsi128_si32(p4) - 12 * xb->sum_q;
                float sc = nc_e8m0_half_f32(wb[0]) * xb->d;
                lanes[r][l] = lanes[r][l] + ((float)ib * sc);
            }
        }

        for (int r = 0; r < 4; r++) {
            y[row_i + r] = nc_reduce8_f32(lanes[r]);
        }
    }

    if (row_i < n_out) {
        nc_mxfp4_matvec_q8_ref(W + (size_t)row_i * row_bytes, xq, y + row_i,
                               n_in, n_out - row_i, false);
    }
    if (apply_act) {
        nc_clamped_relu2_inplace_vnni(y, n_out);
    }
    free(pk_raw);
    nc_mxcsr_strict_leave(csr);
}

// Multi-token L2-tiled MXFP4 x Canonical-Q8 dispatch for warm experts shared
// across 2..256 tokens (prefill chunks & W=4 MTP verify): packs each token
// column's Q8 blocks ONCE outside the row loop, streams each 16-row tile of W
// (<= 34.8 KiB, 100% resident in private L2 cache) from DDR5, and tiles 2 rows
// x 4 columns in AVX-512 registers at 0-ULP bit-for-bit identity.
NC_VNNI static void nc_mxfp4_matmm_q8_vnni(const uint8_t *W, const nc_q8_block *const *xq_cols,
                                   float *const *y_cols, int n_cols,
                                   int n_in, int n_out, bool apply_act) {
    const int n_blocks = n_in >> 5;
    if (n_blocks < 8) {
        for (int c = 0; c < n_cols; c++)
            nc_mxfp4_matvec_q8_vnni(W, xq_cols[c], y_cols[c], n_in, n_out, apply_act);
        return;
    }
    unsigned csr = nc_mxcsr_strict_enter();
    const int n_sb = n_blocks >> 3;
    const size_t row_bytes = (size_t)n_blocks * 17u;
    const __m128i tbl128 = _mm_loadu_si128((const __m128i *)g_nc_e2m1_u8);
    const __m512i tbl512 = _mm512_broadcast_i32x4(tbl128);
    const __m512i m0f512 = _mm512_set1_epi8(0x0F);
#ifdef NC_VBMI
    const bool use_vbmi = nc_use_vbmi();
    const __m512i q_perm  = _mm512_loadu_si512((const void *)g_nc_vbmi_q_perm);
    const __m512i sc_perm = _mm512_loadu_si512((const void *)g_nc_vbmi_sc_perm);
#endif

    int mb_cap = 128 / n_sb;
    if (mb_cap >= 4) mb_cap &= ~3;
    if (mb_cap < 4) mb_cap = 4;
    if (mb_cap > 32) mb_cap = 32;

    __attribute__((aligned(64))) nc_q8_pack8 pk_stk[128];
    void *pk_raw = NULL;
    nc_q8_pack8 *pk_base = pk_stk;
    if ((size_t)mb_cap * (size_t)n_sb > 128u) {
        size_t pkb = (size_t)mb_cap * (size_t)n_sb * sizeof(nc_q8_pack8) + 64u;
        pk_raw = malloc(pkb);
        if (!pk_raw) {
            nc_mxcsr_strict_leave(csr);
            for (int c = 0; c < n_cols; c++)
                nc_mxfp4_matvec_q8_vnni(W, xq_cols[c], y_cols[c], n_in, n_out, apply_act);
            return;
        }
        pk_base = (nc_q8_pack8 *)(((uintptr_t)pk_raw + 63u) & ~(uintptr_t)63u);
    }

    for (int c_mb = 0; c_mb < n_cols; c_mb += mb_cap) {
        int mb_n = (n_cols - c_mb) < mb_cap ? (n_cols - c_mb) : mb_cap;
        for (int j = 0; j < mb_n; j++) {
            nc_pack_xq_col(xq_cols[c_mb + j], pk_base + (size_t)j * (size_t)n_sb, n_sb);
        }

        for (int r0 = 0; r0 < n_out; r0 += 16) {
            int r1 = (r0 + 16 < n_out) ? (r0 + 16) : n_out;
            for (int j0 = 0; j0 < mb_n; j0 += 4) {
                int nc = (mb_n - j0) < 4 ? (mb_n - j0) : 4;
                const nc_q8_pack8 *pks[4] = {
                    pk_base + (size_t)(j0 + 0) * (size_t)n_sb,
                    nc >= 2 ? (pk_base + (size_t)(j0 + 1) * (size_t)n_sb) : (pk_base + (size_t)j0 * (size_t)n_sb),
                    nc >= 3 ? (pk_base + (size_t)(j0 + 2) * (size_t)n_sb) : (pk_base + (size_t)j0 * (size_t)n_sb),
                    nc >= 4 ? (pk_base + (size_t)(j0 + 3) * (size_t)n_sb) : (pk_base + (size_t)j0 * (size_t)n_sb)
                };

                int row_i = r0;
                for (; row_i + 2 <= r1; row_i += 2) {
                    const uint8_t *wr0 = W + (size_t)(row_i + 0) * row_bytes;
                    const uint8_t *wr1 = W + (size_t)(row_i + 1) * row_bytes;
                    __m256 a0_0 = _mm256_setzero_ps(), a0_1 = _mm256_setzero_ps(),
                           a0_2 = _mm256_setzero_ps(), a0_3 = _mm256_setzero_ps();
                    __m256 a1_0 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(),
                           a1_2 = _mm256_setzero_ps(), a1_3 = _mm256_setzero_ps();

                    for (int sb = 0; sb < n_sb; sb++) {
                        size_t boff = (size_t)sb * (8u * 17u);
                        __m512i ula0, uha0, ulb0, uhb0, ula1, uha1, ulb1, uhb1;
                        __m256 ws8_0, ws8_1;
#ifdef NC_VBMI
                        if (use_vbmi) {
                            nc_mxfp4_load_unpack8_vbmi(wr0 + boff, tbl512, m0f512, q_perm, sc_perm, &ula0, &uha0, &ulb0, &uhb0, &ws8_0);
                            nc_mxfp4_load_unpack8_vbmi(wr1 + boff, tbl512, m0f512, q_perm, sc_perm, &ula1, &uha1, &ulb1, &uhb1, &ws8_1);
                        } else
#endif
                        {
                            nc_mxfp4_load_unpack8_vnni(wr0 + boff, tbl512, m0f512, &ula0, &uha0, &ulb0, &uhb0, &ws8_0);
                            nc_mxfp4_load_unpack8_vnni(wr1 + boff, tbl512, m0f512, &ula1, &uha1, &ulb1, &uhb1, &ws8_1);
                        }
                        a0_0 = nc_dot_pack8_vnni(a0_0, ula0, uha0, ulb0, uhb0, ws8_0, &pks[0][sb]);
                        a1_0 = nc_dot_pack8_vnni(a1_0, ula1, uha1, ulb1, uhb1, ws8_1, &pks[0][sb]);
                        if (nc >= 2) {
                            a0_1 = nc_dot_pack8_vnni(a0_1, ula0, uha0, ulb0, uhb0, ws8_0, &pks[1][sb]);
                            a1_1 = nc_dot_pack8_vnni(a1_1, ula1, uha1, ulb1, uhb1, ws8_1, &pks[1][sb]);
                        }
                        if (nc >= 3) {
                            a0_2 = nc_dot_pack8_vnni(a0_2, ula0, uha0, ulb0, uhb0, ws8_0, &pks[2][sb]);
                            a1_2 = nc_dot_pack8_vnni(a1_2, ula1, uha1, ulb1, uhb1, ws8_1, &pks[2][sb]);
                        }
                        if (nc >= 4) {
                            a0_3 = nc_dot_pack8_vnni(a0_3, ula0, uha0, ulb0, uhb0, ws8_0, &pks[3][sb]);
                            a1_3 = nc_dot_pack8_vnni(a1_3, ula1, uha1, ulb1, uhb1, ws8_1, &pks[3][sb]);
                        }
                    }

                    float l0[4][8], l1[4][8];
                    _mm256_storeu_ps(l0[0], a0_0); _mm256_storeu_ps(l1[0], a1_0);
                    if (nc >= 2) { _mm256_storeu_ps(l0[1], a0_1); _mm256_storeu_ps(l1[1], a1_1); }
                    if (nc >= 3) { _mm256_storeu_ps(l0[2], a0_2); _mm256_storeu_ps(l1[2], a1_2); }
                    if (nc >= 4) { _mm256_storeu_ps(l0[3], a0_3); _mm256_storeu_ps(l1[3], a1_3); }

                    for (int b_rem = n_sb * 8; b_rem < n_blocks; b_rem++) {
                        __m128i m0f = _mm_set1_epi8(0x0F);
                        const uint8_t *wb0 = wr0 + (size_t)b_rem * 17u;
                        const uint8_t *wb1 = wr1 + (size_t)b_rem * 17u;
                        __m128i q0 = _mm_loadu_si128((const __m128i *)(wb0 + 1));
                        __m128i q1 = _mm_loadu_si128((const __m128i *)(wb1 + 1));
                        __m128i ul0 = _mm_shuffle_epi8(tbl128, _mm_and_si128(q0, m0f));
                        __m128i uh0 = _mm_shuffle_epi8(tbl128, _mm_and_si128(_mm_srli_epi16(q0, 4), m0f));
                        __m128i ul1 = _mm_shuffle_epi8(tbl128, _mm_and_si128(q1, m0f));
                        __m128i uh1 = _mm_shuffle_epi8(tbl128, _mm_and_si128(_mm_srli_epi16(q1, 4), m0f));
                        float ws0 = nc_e8m0_half_f32(wb0[0]);
                        float ws1 = nc_e8m0_half_f32(wb1[0]);
                        int l = b_rem & 7;
                        for (int k = 0; k < nc; k++) {
                            const nc_q8_block *xb = &xq_cols[c_mb + j0 + k][b_rem];
                            __m128i x0 = _mm_loadu_si128((const __m128i *)xb->qs);
                            __m128i x1 = _mm_loadu_si128((const __m128i *)(xb->qs + 16));
                            __m128i p4_0 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(_mm_setzero_si128(), ul0, x0), uh0, x1);
                            p4_0 = _mm_hadd_epi32(p4_0, p4_0); p4_0 = _mm_hadd_epi32(p4_0, p4_0);
                            __m128i p4_1 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(_mm_setzero_si128(), ul1, x0), uh1, x1);
                            p4_1 = _mm_hadd_epi32(p4_1, p4_1); p4_1 = _mm_hadd_epi32(p4_1, p4_1);
                            int32_t ib0 = _mm_cvtsi128_si32(p4_0) - 12 * xb->sum_q;
                            int32_t ib1 = _mm_cvtsi128_si32(p4_1) - 12 * xb->sum_q;
                            l0[k][l] = l0[k][l] + ((float)ib0 * (ws0 * xb->d));
                            l1[k][l] = l1[k][l] + ((float)ib1 * (ws1 * xb->d));
                        }
                    }

                    for (int k = 0; k < nc; k++) {
                        y_cols[c_mb + j0 + k][row_i + 0] = nc_reduce8_f32(l0[k]);
                        y_cols[c_mb + j0 + k][row_i + 1] = nc_reduce8_f32(l1[k]);
                    }
                }

                for (; row_i < r1; row_i++) {
                    const uint8_t *wrow = W + (size_t)row_i * row_bytes;
                    __m256 accs[4] = {
                        _mm256_setzero_ps(), _mm256_setzero_ps(),
                        _mm256_setzero_ps(), _mm256_setzero_ps()
                    };
                    for (int sb = 0; sb < n_sb; sb++) {
                        size_t boff = (size_t)sb * (8u * 17u);
                        __m512i ula, uha, ulb, uhb;
                        __m256 ws8;
#ifdef NC_VBMI
                        if (use_vbmi)
                            nc_mxfp4_load_unpack8_vbmi(wrow + boff, tbl512, m0f512, q_perm, sc_perm, &ula, &uha, &ulb, &uhb, &ws8);
                        else
#endif
                            nc_mxfp4_load_unpack8_vnni(wrow + boff, tbl512, m0f512, &ula, &uha, &ulb, &uhb, &ws8);
                        for (int k = 0; k < nc; k++) {
                            accs[k] = nc_dot_pack8_vnni(accs[k], ula, uha, ulb, uhb, ws8, &pks[k][sb]);
                        }
                    }
                    float lanes[4][8];
                    for (int k = 0; k < nc; k++) _mm256_storeu_ps(lanes[k], accs[k]);
                    for (int b_rem = n_sb * 8; b_rem < n_blocks; b_rem++) {
                        const uint8_t *wb = wrow + (size_t)b_rem * 17u;
                        __m128i q = _mm_loadu_si128((const __m128i *)(wb + 1));
                        __m128i m0f = _mm_set1_epi8(0x0F);
                        __m128i ul = _mm_shuffle_epi8(tbl128, _mm_and_si128(q, m0f));
                        __m128i uh = _mm_shuffle_epi8(tbl128, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
                        float ws = nc_e8m0_half_f32(wb[0]);
                        int l = b_rem & 7;
                        for (int k = 0; k < nc; k++) {
                            const nc_q8_block *xb = &xq_cols[c_mb + j0 + k][b_rem];
                            __m128i p4 = _mm_dpbusd_epi32(_mm_setzero_si128(), ul, _mm_loadu_si128((const __m128i *)xb->qs));
                            p4 = _mm_dpbusd_epi32(p4, uh, _mm_loadu_si128((const __m128i *)(xb->qs + 16)));
                            p4 = _mm_hadd_epi32(p4, p4);
                            p4 = _mm_hadd_epi32(p4, p4);
                            int32_t ib = _mm_cvtsi128_si32(p4) - 12 * xb->sum_q;
                            lanes[k][l] = lanes[k][l] + ((float)ib * (ws * xb->d));
                        }
                    }
                    for (int k = 0; k < nc; k++) {
                        y_cols[c_mb + j0 + k][row_i] = nc_reduce8_f32(lanes[k]);
                    }
                }

                if (apply_act) {
                    for (int k = 0; k < nc; k++) {
                        nc_clamped_relu2_inplace_vnni(y_cols[c_mb + j0 + k] + r0, r1 - r0);
                    }
                }
            }
        }
    }

    free(pk_raw);
    nc_mxcsr_strict_leave(csr);
}

NC_VNNI static inline void nc_iq3xxs_load_unpack8_vnni(
    const uint8_t *blk, const uint32_t *grid, const uint8_t *ksigns,
    __m512i *u_lo_a, __m512i *u_hi_a,
    __m512i *u_lo_b, __m512i *u_hi_b,
    __m256 *ws8)
{
    const __m128i b64 = _mm_set1_epi8(64);
    float d = nc_f16_bits_to_f32(nc_u16_le_host(blk));
    float db[8];
    __m128i ulo[8], uhi[8];
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux = nc_u32_le_host(blk + 66 + 4 * ib);
        db[ib] = (d * (0.5f + (float)(aux >> 28))) * 0.5f;
        const uint8_t *qs = blk + 2 + 8 * ib;
        __m128i mlo = _mm_setr_epi32((int)grid[qs[0]], (int)grid[qs[1]], (int)grid[qs[2]], (int)grid[qs[3]]);
        __m128i mhi = _mm_setr_epi32((int)grid[qs[4]], (int)grid[qs[5]], (int)grid[qs[6]], (int)grid[qs[7]]);
        uint16_t slo = (uint16_t)ksigns[aux & 127u] | ((uint16_t)ksigns[(aux >> 7) & 127u] << 8);
        uint16_t shi = (uint16_t)ksigns[(aux >> 14) & 127u] | ((uint16_t)ksigns[(aux >> 21) & 127u] << 8);
        ulo[ib] = _mm_mask_sub_epi8(_mm_add_epi8(b64, mlo), (__mmask16)slo, b64, mlo);
        uhi[ib] = _mm_mask_sub_epi8(_mm_add_epi8(b64, mhi), (__mmask16)shi, b64, mhi);
    }
    *u_lo_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(ulo[0]), ulo[1], 1), ulo[2], 2), ulo[3], 3);
    *u_hi_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(uhi[0]), uhi[1], 1), uhi[2], 2), uhi[3], 3);
    *u_lo_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(ulo[4]), ulo[5], 1), ulo[6], 2), ulo[7], 3);
    *u_hi_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(uhi[4]), uhi[5], 1), uhi[6], 2), uhi[7], 3);
    *ws8 = _mm256_loadu_ps(db);
}

NC_VNNI static inline void nc_iq3s_load_unpack8_vnni(
    const uint8_t *blk, const uint32_t *grid,
    __m512i *u_lo_a, __m512i *u_hi_a,
    __m512i *u_lo_b, __m512i *u_hi_b,
    __m256 *ws8)
{
    const __m128i b64 = _mm_set1_epi8(64);
    float d = nc_f16_bits_to_f32(nc_u16_le_host(blk));
    float db[8];
    __m128i ulo[8], uhi[8];
    for (int ib = 0; ib < 8; ib++) {
        uint8_t scb = blk[106 + (ib >> 1)];
        uint8_t nib = (ib & 1) ? (scb >> 4) : (scb & 0xFu);
        db[ib] = d * (float)(1 + 2 * (int)nib);
        uint32_t hb = (uint32_t)blk[66 + ib];
        const uint8_t *qs  = blk + 2 + 8 * ib;
        const uint8_t *sgn = blk + 74 + 4 * ib;
        __m128i mlo = _mm_setr_epi32((int)grid[(uint32_t)qs[0] | ((hb << 8) & 256u)],
                                     (int)grid[(uint32_t)qs[1] | ((hb << 7) & 256u)],
                                     (int)grid[(uint32_t)qs[2] | ((hb << 6) & 256u)],
                                     (int)grid[(uint32_t)qs[3] | ((hb << 5) & 256u)]);
        __m128i mhi = _mm_setr_epi32((int)grid[(uint32_t)qs[4] | ((hb << 4) & 256u)],
                                     (int)grid[(uint32_t)qs[5] | ((hb << 3) & 256u)],
                                     (int)grid[(uint32_t)qs[6] | ((hb << 2) & 256u)],
                                     (int)grid[(uint32_t)qs[7] | ((hb << 1) & 256u)]);
        uint16_t slo = (uint16_t)sgn[0] | ((uint16_t)sgn[1] << 8);
        uint16_t shi = (uint16_t)sgn[2] | ((uint16_t)sgn[3] << 8);
        ulo[ib] = _mm_mask_sub_epi8(_mm_add_epi8(b64, mlo), (__mmask16)slo, b64, mlo);
        uhi[ib] = _mm_mask_sub_epi8(_mm_add_epi8(b64, mhi), (__mmask16)shi, b64, mhi);
    }
    *u_lo_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(ulo[0]), ulo[1], 1), ulo[2], 2), ulo[3], 3);
    *u_hi_a = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(uhi[0]), uhi[1], 1), uhi[2], 2), uhi[3], 3);
    *u_lo_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(ulo[4]), ulo[5], 1), ulo[6], 2), ulo[7], 3);
    *u_hi_b = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(uhi[4]), uhi[5], 1), uhi[6], 2), uhi[7], 3);
    *ws8 = _mm256_loadu_ps(db);
}

NC_VNNI static void nc_iq3_matvec_q8_vnni(int exp_type, const uint8_t *W, const nc_q8_block *xq,
                                          float *y, int n_in, int n_out, bool apply_act) {
    unsigned csr = nc_mxcsr_strict_enter();
    const bool is_xxs = (exp_type == T_IQ3_XXS);
    const size_t sbb = is_xxs ? 98u : 110u;
    const int n_sb = n_in >> 8;
    const size_t row_bytes = (size_t)n_sb * sbb;
    const uint32_t *grid = is_xxs ? quants_iq3xxs_grid() : quants_iq3s_grid();
    const uint8_t  *ksigns = quants_ksigns_iq2xs();

    __attribute__((aligned(64))) nc_q8_pack8 pk_stk[32];
    void *pk_raw = NULL;
    nc_q8_pack8 *pk = pk_stk;
    if (n_sb > 32) {
        size_t pkb = (size_t)n_sb * sizeof(nc_q8_pack8) + 64u;
        pk_raw = malloc(pkb);
        pk = pk_raw ? (nc_q8_pack8 *)(((uintptr_t)pk_raw + 63u) & ~(uintptr_t)63u) : NULL;
    }
    if (n_sb > 0 && pk) nc_pack_xq_col_bias(xq, pk, n_sb, 64);

    int row_i = 0;
    for (; n_sb > 0 && pk && row_i + 4 <= n_out; row_i += 4) {
        const uint8_t *wrs[4] = {
            W + (size_t)(row_i + 0) * row_bytes,
            W + (size_t)(row_i + 1) * row_bytes,
            W + (size_t)(row_i + 2) * row_bytes,
            W + (size_t)(row_i + 3) * row_bytes
        };
        __m256 accs[4] = {
            _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps()
        };
        for (int sb = 0; sb < n_sb; sb++) {
            const nc_q8_pack8 *pkb = &pk[sb];
            size_t boff = (size_t)sb * sbb;
            for (int r = 0; r < 4; r++) {
                __m512i ula, uha, ulb, uhb;
                __m256 ws8;
                if (is_xxs) nc_iq3xxs_load_unpack8_vnni(wrs[r] + boff, grid, ksigns, &ula, &uha, &ulb, &uhb, &ws8);
                else        nc_iq3s_load_unpack8_vnni(wrs[r] + boff, grid, &ula, &uha, &ulb, &uhb, &ws8);
                accs[r] = nc_dot_pack8_vnni(accs[r], ula, uha, ulb, uhb, ws8, pkb);
            }
        }
        for (int r = 0; r < 4; r++) {
            float lanes[8];
            _mm256_storeu_ps(lanes, accs[r]);
            y[row_i + r] = nc_reduce8_f32(lanes);
        }
    }
    if (row_i < n_out) {
        if (is_xxs) nc_iq3xxs_matvec_q8_ref(W + (size_t)row_i * row_bytes, xq, y + row_i, n_in, n_out - row_i, false);
        else        nc_iq3s_matvec_q8_ref(W + (size_t)row_i * row_bytes, xq, y + row_i, n_in, n_out - row_i, false);
    }
    if (apply_act) nc_clamped_relu2_inplace_vnni(y, n_out);
    free(pk_raw);
    nc_mxcsr_strict_leave(csr);
}

NC_VNNI static void nc_iq3_matmm_q8_vnni(int exp_type, const uint8_t *W,
                                         const nc_q8_block *const *xq_cols,
                                         float *const *y_cols, int n_cols,
                                         int n_in, int n_out, bool apply_act) {
    const int n_sb = n_in >> 8;
    if (n_sb < 1) {
        for (int c = 0; c < n_cols; c++)
            nc_iq3_matvec_q8_vnni(exp_type, W, xq_cols[c], y_cols[c], n_in, n_out, apply_act);
        return;
    }
    unsigned csr = nc_mxcsr_strict_enter();
    const bool is_xxs = (exp_type == T_IQ3_XXS);
    const size_t sbb = is_xxs ? 98u : 110u;
    const size_t row_bytes = (size_t)n_sb * sbb;
    const uint32_t *grid = is_xxs ? quants_iq3xxs_grid() : quants_iq3s_grid();
    const uint8_t  *ksigns = quants_ksigns_iq2xs();

    int mb_cap = 128 / n_sb;
    if (mb_cap >= 4) mb_cap &= ~3;
    if (mb_cap < 4) mb_cap = 4;
    if (mb_cap > 32) mb_cap = 32;

    __attribute__((aligned(64))) nc_q8_pack8 pk_stk[128];
    void *pk_raw = NULL;
    nc_q8_pack8 *pk_base = pk_stk;
    if ((size_t)mb_cap * (size_t)n_sb > 128u) {
        size_t pkb = (size_t)mb_cap * (size_t)n_sb * sizeof(nc_q8_pack8) + 64u;
        pk_raw = malloc(pkb);
        if (!pk_raw) {
            nc_mxcsr_strict_leave(csr);
            for (int c = 0; c < n_cols; c++)
                nc_iq3_matvec_q8_vnni(exp_type, W, xq_cols[c], y_cols[c], n_in, n_out, apply_act);
            return;
        }
        pk_base = (nc_q8_pack8 *)(((uintptr_t)pk_raw + 63u) & ~(uintptr_t)63u);
    }

    for (int c_mb = 0; c_mb < n_cols; c_mb += mb_cap) {
        int mb_n = (n_cols - c_mb) < mb_cap ? (n_cols - c_mb) : mb_cap;
        for (int j = 0; j < mb_n; j++)
            nc_pack_xq_col_bias(xq_cols[c_mb + j], pk_base + (size_t)j * (size_t)n_sb, n_sb, 64);

        for (int r0 = 0; r0 < n_out; r0 += 16) {
            int r1 = (r0 + 16 < n_out) ? (r0 + 16) : n_out;
            for (int j0 = 0; j0 < mb_n; j0 += 4) {
                int nc = (mb_n - j0) < 4 ? (mb_n - j0) : 4;
                const nc_q8_pack8 *pks[4] = {
                    pk_base + (size_t)(j0 + 0) * (size_t)n_sb,
                    nc >= 2 ? (pk_base + (size_t)(j0 + 1) * (size_t)n_sb) : (pk_base + (size_t)j0 * (size_t)n_sb),
                    nc >= 3 ? (pk_base + (size_t)(j0 + 2) * (size_t)n_sb) : (pk_base + (size_t)j0 * (size_t)n_sb),
                    nc >= 4 ? (pk_base + (size_t)(j0 + 3) * (size_t)n_sb) : (pk_base + (size_t)j0 * (size_t)n_sb)
                };
                for (int row_i = r0; row_i < r1; row_i++) {
                    const uint8_t *wrow = W + (size_t)row_i * row_bytes;
                    __m256 accs[4] = {
                        _mm256_setzero_ps(), _mm256_setzero_ps(),
                        _mm256_setzero_ps(), _mm256_setzero_ps()
                    };
                    for (int sb = 0; sb < n_sb; sb++) {
                        __m512i ula, uha, ulb, uhb;
                        __m256 ws8;
                        if (is_xxs) nc_iq3xxs_load_unpack8_vnni(wrow + (size_t)sb * sbb, grid, ksigns, &ula, &uha, &ulb, &uhb, &ws8);
                        else        nc_iq3s_load_unpack8_vnni(wrow + (size_t)sb * sbb, grid, &ula, &uha, &ulb, &uhb, &ws8);
                        for (int k = 0; k < nc; k++)
                            accs[k] = nc_dot_pack8_vnni(accs[k], ula, uha, ulb, uhb, ws8, &pks[k][sb]);
                    }
                    for (int k = 0; k < nc; k++) {
                        float lanes[8];
                        _mm256_storeu_ps(lanes, accs[k]);
                        y_cols[c_mb + j0 + k][row_i] = nc_reduce8_f32(lanes);
                    }
                }
                if (apply_act) {
                    for (int k = 0; k < nc; k++)
                        nc_clamped_relu2_inplace_vnni(y_cols[c_mb + j0 + k] + r0, r1 - r0);
                }
            }
        }
    }
    free(pk_raw);
    nc_mxcsr_strict_leave(csr);
}
#endif

#if defined(__AVX2__)
static void nc_mxfp4_matvec_q8_base(const uint8_t *W, const nc_q8_block *xq,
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
#elif defined(NC_NEON)
// Decode each nibble through the same offset table as the scalar kernel.
// Centering the decoded bytes makes both inputs signed for SDOT. Even
// with -128 in an activation, four products fit in one signed 16-bit lane.
static void nc_mxfp4_matvec_q8_base(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
    const int blocks = n_in >> 5;
    const uint8x16_t table = vsubq_u8(vld1q_u8(g_nc_e2m1_u8), vdupq_n_u8(12));
    for (int row = 0; row < n_out; row++) {
        float lanes[8] = {0};
        for (int b = 0; b < blocks; b++, W += 17) {
            const uint8x16_t q = vld1q_u8(W + 1);
            const int8x16_t lo = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(q, vdupq_n_u8(15))));
            const int8x16_t hi = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8(q, 4)));
            const int8x16_t x0 = vld1q_s8(xq[b].qs);
            const int8x16_t x1 = vld1q_s8(xq[b].qs + 16);
#ifdef __ARM_FEATURE_DOTPROD
            int32x4_t dot = vdotq_s32(vdupq_n_s32(0), lo, x0);
            int32_t ib = vaddvq_s32(vdotq_s32(dot, hi, x1));
#else
            int16x8_t dot = vmull_s8(vget_low_s8(lo), vget_low_s8(x0));
            dot = vmlal_high_s8(dot, lo, x0);
            dot = vmlal_s8(dot, vget_low_s8(hi), vget_low_s8(x1));
            dot = vmlal_high_s8(dot, hi, x1);
            int32_t ib = vaddlvq_s16(dot);
#endif
            const float sc = nc_e8m0_half_f32(W[0]) * xq[b].d;
            lanes[b & 7] += (float)ib * sc;
        }
        const float val = nc_reduce8_f32(lanes);
        y[row] = apply_act ? nc_clamped_relu2_scalar(val) : val;
    }
}
#else
static void nc_mxfp4_matvec_q8_base(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
    nc_mxfp4_matvec_q8_ref(W, xq, y, n_in, n_out, apply_act);
}
#endif

static void nc_mxfp4_matvec_q8_simd(const uint8_t *W, const nc_q8_block *xq,
                                    float *y, int n_in, int n_out, bool apply_act) {
#ifdef NC_VNNI
    if (nc_use_vnni()) {
        nc_mxfp4_matvec_q8_vnni(W, xq, y, n_in, n_out, apply_act);
        return;
    }
#endif
    nc_mxfp4_matvec_q8_base(W, xq, y, n_in, n_out, apply_act);
}

static void nc_mxfp4_matmm_q8_simd(const uint8_t *W, const nc_q8_block *const *xq_cols,
                                   float *const *y_cols, int n_cols,
                                   int n_in, int n_out, bool apply_act) {
    if (n_cols <= 1) {
        if (n_cols == 1) nc_mxfp4_matvec_q8_simd(W, xq_cols[0], y_cols[0], n_in, n_out, apply_act);
        return;
    }
#ifdef NC_VNNI
    if (nc_use_vnni()) {
        nc_mxfp4_matmm_q8_vnni(W, xq_cols, y_cols, n_cols, n_in, n_out, apply_act);
        return;
    }
#endif
    size_t row_bytes = (size_t)(n_in >> 5) * 17u;
    for (int r0 = 0; r0 < n_out; r0 += 8) {
        int rn = (n_out - r0) < 8 ? (n_out - r0) : 8;
        const uint8_t *wstrip = W + (size_t)r0 * row_bytes;
        for (int c = 0; c < n_cols; c++) {
            nc_mxfp4_matvec_q8_base(wstrip, xq_cols[c], y_cols[c] + r0, n_in, rn, apply_act);
        }
    }
}

static void nc_routed_matvec_q8_simd(int exp_type, const uint8_t *W, const nc_q8_block *xq,
                                     float *y, int n_in, int n_out, bool apply_act) {
    if (exp_type == T_MXFP4) {
        nc_mxfp4_matvec_q8_simd(W, xq, y, n_in, n_out, apply_act);
        return;
    }
#ifdef NC_VNNI
    if (nc_use_vnni() && (exp_type == T_IQ3_XXS || exp_type == T_IQ3_S)) {
        nc_iq3_matvec_q8_vnni(exp_type, W, xq, y, n_in, n_out, apply_act);
        return;
    }
#endif
    if (exp_type == T_IQ3_XXS) nc_iq3xxs_matvec_q8_ref(W, xq, y, n_in, n_out, apply_act);
    else                       nc_iq3s_matvec_q8_ref(W, xq, y, n_in, n_out, apply_act);
}

static void nc_routed_matmm_q8_simd(int exp_type, const uint8_t *W,
                                    const nc_q8_block *const *xq_cols,
                                    float *const *y_cols, int n_cols,
                                    int n_in, int n_out, bool apply_act) {
    if (exp_type == T_MXFP4) {
        nc_mxfp4_matmm_q8_simd(W, xq_cols, y_cols, n_cols, n_in, n_out, apply_act);
        return;
    }
#ifdef RUNNER_GPU_METAL
    // H104 stores a mix of IQ2 projections alongside native IQ3. Reuse
    // the IQ2 row dots after expanding each canonical Q8 column once.
    if (exp_type == T_IQ2_XXS || exp_type == T_IQ2_XS || exp_type == T_IQ2_S) {
        const size_t stride = ggml_row_size(exp_type, n_in);
        float x[4096];  // H104 admission bounds both widths (768 and 4096).
        for (int c = 0; c < n_cols; c++) {
            const nc_q8_block *q = xq_cols[c];
            for (int i = 0; i < n_in; i++)
                x[i] = q[i / 32].d * (float)q[i / 32].qs[i % 32];
            for (int r = 0; r < n_out; r++) {
                float v = vec_dot(exp_type, W + r * stride, x, n_in);
                y_cols[c][r] = apply_act ? nc_clamped_relu2_scalar(v) : v;
            }
        }
        return;
    }
#endif
    if (n_cols <= 1) {
        if (n_cols == 1) nc_routed_matvec_q8_simd(exp_type, W, xq_cols[0], y_cols[0], n_in, n_out, apply_act);
        return;
    }
#ifdef NC_VNNI
    if (nc_use_vnni() && (exp_type == T_IQ3_XXS || exp_type == T_IQ3_S)) {
        nc_iq3_matmm_q8_vnni(exp_type, W, xq_cols, y_cols, n_cols, n_in, n_out, apply_act);
        return;
    }
#endif
    size_t row_bytes = ggml_row_size(exp_type, n_in);
    for (int r0 = 0; r0 < n_out; r0 += 8) {
        int rn = (n_out - r0) < 8 ? (n_out - r0) : 8;
        const uint8_t *wstrip = W + (size_t)r0 * row_bytes;
        for (int c = 0; c < n_cols; c++)
            nc_routed_matvec_q8_simd(exp_type, wstrip, xq_cols[c], y_cols[c] + r0, n_in, rn, apply_act);
    }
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

// TEST-ONLY: the reference MXFP4 x canonical-Q8 product (one matrix, the activation when act), for the trainer's
// device gate
void nc_test_mxfp4_matvec_q8(const void *w, const nc_q8_block *xq, float *y, int n_in, int n_out, bool act) {
    nc_mxfp4_matvec_q8_ref((const uint8_t *)w, xq, y, n_in, n_out, act);
}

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
    uint64_t d_w1_extra; // opportunistic extra warm experts cached in GDDR7 [eff_hot[b] .. +n_extra_hot)
    uint64_t d_w2_extra;
    int      n_extra_hot;
    int      moe_idx;
} nc_block;

typedef struct {
    int32_t slot;
    int32_t task0;
    int32_t n_cols;
    int32_t pad;
} nc_hot_tile_host;

#ifdef RUNNER_GPU_CUDA
typedef struct {
    int16_t b;
    int16_t mi;
    int16_t sl;
    int16_t pad;
    int32_t score;
} nc_prom_cand;

typedef struct {
    atomic_int      refs;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             active_readers;
    int             writers_waiting;
    uint64_t        d_pool;
    size_t          pool_bytes;
    size_t          slice_bytes;
    size_t          rung_bytes;
    size_t          chunk_bytes;
    int             n_moe_blocks;
    int             slot_mul;
    int             max_extra_hot;
    int             cur_extra_hot;
    int             max_pool_slabs;
    uint8_t        *slab_taken;
    uint8_t        *h_stage;
    size_t          stage_slot_bytes;
    bool            p_stage;
    bool            dynamic_ok;
    gpu_vmm_pool   *vmm;
    size_t          vmm_gran;
    _Atomic int     next_vmm_slot;
    uint64_t        va_moe_base;
    size_t          va_moe_bytes;
    int             vmm_moe_va_pages;
    int             vmm_moe_pages_mapped;
    int            *vmm_moe_page_ids;
    int16_t         slot_exp[NEMOCHONK_MAX_BLOCKS][NEMOCHONK_MAX_EXPERTS];
    int16_t         exp_to_slot[NEMOCHONK_MAX_BLOCKS][NEMOCHONK_MAX_EXPERTS];
    uint8_t         slot_clock[NEMOCHONK_MAX_BLOCKS][NEMOCHONK_MAX_EXPERTS];
    uint16_t        miss_hits[NEMOCHONK_MAX_BLOCKS][NEMOCHONK_MAX_EXPERTS];
    uint16_t        clock_hand[NEMOCHONK_MAX_BLOCKS];
    uint32_t        step_counter;
    long            evictions;
    long            refills;
    long            promotions;
    atomic_ullong   warm_hits;
    atomic_ullong   warm_misses;
} nc_warm_pool;
#endif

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
    atomic_int     *weight_refs;  // dense and hot device arenas only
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
    void           *h_mqa_kv;
    bool            p_mqa_kv;
    uint64_t        d_mqa_kv_host;
    size_t          mqa_kv_host_bytes;

    // Sub-pointers inside d_scratch_arena (sized for max_chunk tokens)
    int             max_chunk;
    // an adapter on the device route: each hooked projection's A and B uploaded for one adapter identity (lp_id,
    // the model's lora_id when uploaded), the delta's scratch t (max_chunk x the largest rank), the deltas the device
    // added and the host did so far
    struct { uint64_t dA, dB; } lp[NEMOCHONK_MAX_BLOCKS][LW_SLOTS];
    uint64_t        lp_id;
    bool            lp_valid;
    uint64_t        d_lora_t;
    int             lp_pairs;
    size_t          lp_bytes;
    long            n_lora_dev, n_lora_host;
    model_t        *fw_m;            // the model of the device forward in progress (its adapter)
    long            n_tr_dev, n_tr_host;   // --train-gpu: the training forward's trunk and head products, device and CPU
    long            n_mxf_dev, n_mxf_host; // its MXFP4 expert products (one per selected slice, matrix and pass)
    long            n_tt_dev, n_tt_host;   // the backward's transposed products: the trunk's and the head's
    long            n_mxt_dev, n_mxt_host; // the routed experts' (one per batched call)
    int32_t        *bw_keys[NEMOCHONK_MAX_BLOCKS];   // exact-mode training: each MQA block's frozen selections
    int32_t        *bw_win[NEMOCHONK_MAX_BLOCKS];    // and each MoE block's frozen expert choices (T rows)
    int             bw_T;
    uint64_t        dev_bytes;       // the device memory the layout asked for (nemochonk_layout_compute)
    uint64_t        opt_pool_bytes;  // opportunistic GDDR7/unified pool bytes allocated beyond dev_bytes
    uint64_t        host_bytes;      // the runtime's explicit host allocations, counted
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

    // CUDA sm_120 fast-path metadata & opportunistic GDDR7 warm-expert / elastic KV pool
    bool            fast_cuda;
    bool            hot_override_given;
    bool            lora_requests;
    int             n_slots_plan;
    int             reserve_vram_pct;
    size_t          hot_hq_cap_bytes;
    size_t          hot_h_cap_bytes;
    size_t          moe_logits_cap_bytes;
    size_t          moe_slots_cap_bytes;
    uint64_t        d_warm_cache;
    uint64_t        d_kv_slab_buf;
#ifdef RUNNER_GPU_CUDA
    nc_warm_pool   *wpool;
    bool            owns_opt_pool;
    bool            mqa_hot_on;
    int             mqa_hot_cap;
    uint64_t        d_mqa_hot_buf;
    uint64_t        d_mqa_hot_k;
    uint64_t        d_mqa_hot_v;
    uint64_t        d_mqa_hot_sc;
    uint64_t        d_mqa_hot_place;
    uint64_t        d_mqa_hot_owner;
    uint64_t        d_mqa_hot_used;
    uint64_t        d_mqa_hot_meta;
    uint64_t        d_mqa_hot_room;
    uint64_t        d_mqa_hot_miss;
    uint64_t        d_kv_chunk_in_vram;
    int             vmm_slot_tag;
    uint64_t        va_kv_base;
    size_t          va_kv_bytes;
    size_t          vmm_chunk_phys;
    int             vmm_pages_per_chunk;
    int            *vmm_kv_page_ids;
    float           warm_share_frac;
    uint64_t        d_ws_arena;
    uint64_t        d_ws_w1, d_ws_w2, d_ws_tasks, d_ws_tiles, d_ws_h, d_ws_hq;
    uint8_t        *h_ws_w1, *h_ws_w2;
    bool            p_ws_w1, p_ws_w2;
    nc_hot_task    *h_ws_tasks;      bool p_ws_tasks;
    nc_hot_tile_host *h_ws_tiles;    bool p_ws_tiles;
#endif
    bool            mqa_paged;
    int             mqa_chunk_shift;
    int             mqa_n_chunks;
    uint64_t        mqa_k_chunk_layer_b;
    uint64_t        mqa_v_chunk_layer_b;
    uint64_t        mqa_layer_chunk_b;
    uint64_t        mtp_kv_chunk_layer_b;
    uint64_t        mtp_k_chunk_off;
    uint64_t        mtp_v_chunk_off;
    size_t          mqa_chunk_bytes;
    uint64_t        d_kv_chunks;
    uint64_t       *h_kv_chunks;
    uint8_t        *kv_chunk_in_vram;
    int            *kv_chunk_pool_slab;
    int             kv_mapped_chunks;
    int             kv_vram_chunks;
    int             mtp_step_end;
    size_t          elastic_pool_bytes;
    size_t          warm_slice_bytes;
    size_t          warm_rung_bytes;
    int             warm_slot_mul;
    int             max_extra_hot;
    int             cur_extra_hot;
    long            kv_lend_evictions;
    long            kv_lend_refills;
    nc_hot_tile_host *h_hot_tiles;   bool p_hot_tiles;
    nc_hot_task    *h_extra_tasks;  bool p_extra_tasks;
    uint16_t       *h_warm_dst;     bool p_warm_dst;
    uint64_t       *expert_hist;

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
    int             mtp_dlogits_target_pos;
    int             mtp_best_target_pos;
    int32_t         mtp_best_tok;
    int             mtp_pend_kind;  // 0 = none, 1 = target_row, 2 = saved pend_h
    int             mtp_pend_row;
    float          *mtp_logits;     // [n_vocab]
    int             last_dlogits_rows; // rows [0..last_dlogits_rows) live in rt->d_logits for lazy fetch
} nc_rt;

#define NC_PCIE_STAGE_SLOTS 8
#define NC_WARM_SHARE_SLOTS 4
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

static int nc_host_expert_type(const nc_rt *rt, int b, int slot) {
    const nc_block *blk = &rt->blks[b];
    int f_hot = (int)rt->s.file_hot[b];
    if (f_hot == 0) return blk->exps_up_all ? (int)blk->exps_up_all->type : T_MXFP4;
    if (slot < f_hot) return blk->exps_up_hot ? (int)blk->exps_up_hot->type : T_MXFP4;
    return blk->exps_up_warm ? (int)blk->exps_up_warm->type : T_MXFP4;
}

static int nc_host_down_type(const nc_rt *rt, int b, int slot) {
    if (slot >= rt->s.file_hot[b] && rt->s.warm_down_type[b])
        return rt->s.warm_down_type[b];
    return nc_host_expert_type(rt, b, slot);
}

static const uint8_t *nc_host_expert_ptr(const nc_rt *rt, int b, bool is_w2, int slot) {
    const nc_block *blk = &rt->blks[b];
    const nemochonk_shape *sh = &rt->s;
    int et = is_w2 ? nc_host_down_type(rt, b, slot) : nc_host_expert_type(rt, b, slot);
    size_t slice_b = is_w2
        ? (size_t)sh->moe_latent * ggml_row_size(et, sh->n_ff_exp)
        : (size_t)sh->n_ff_exp   * ggml_row_size(et, sh->moe_latent);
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
    } else if (job->type == T_Q4_K || job->type == T_Q5_K || job->type == T_Q6_K) {
        size_t sbb = (job->type == T_Q4_K) ? 144u : (job->type == T_Q5_K ? 176u : 210u);
        size_t rb = (size_t)(n_in >> 8) * sbb;
        for (int row_i = r0; row_i < r1; row_i++) {
            const uint8_t *wrow = job->W + (size_t)row_i * rb;
            float wf[32];
            for (int t = 0; t < job->T; t++) {
                const float *xt = job->X + (size_t)t * (size_t)n_in;
                float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                for (int b = 0; b < n_blocks; b++) {
                    const uint8_t *blk = wrow + (size_t)(b >> 3) * sbb;
                    int ib = b & 7;
                    if (job->type == T_Q4_K)      for (int j = 0; j < 32; j++) wf[j] = nc_q4k_elem_host(blk, ib, j);
                    else if (job->type == T_Q5_K) for (int j = 0; j < 32; j++) wf[j] = nc_q5k_elem_host(blk, ib, j);
                    else                          for (int j = 0; j < 32; j++) wf[j] = nc_q6k_elem_host(blk, ib, j);
                    const float *xb = xt + b * 32;
                    float s = 0.0f;
                    for (int j = 0; j < 32; j++) s = s + (wf[j] * xb[j]);
                    acc[ib] = acc[ib] + s;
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
    int32_t dst0;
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
    int                  gi0;
    int                  n_groups;
    int                  row_step;
    int                  tiles_per_grp;
    int                  total_tiles;
    bool                 compact_dst;
    _Atomic int          next_gi;
} nc_warm_job;

static _Atomic int g_nc_last_warm_workers = 0;
int nc_test_warm_last_workers(void) {
    return atomic_load_explicit(&g_nc_last_warm_workers, memory_order_relaxed);
}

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
        int et = nc_host_expert_type(rt, job->blk_id, grp.slot);
        int down_type = nc_host_down_type(rt, job->blk_id, grp.slot);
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
                size_t dst_row = job->compact_dst
                    ? (size_t)(grp.dst0 + done + j)
                    : ((size_t)pk.tok_idx * (size_t)sh->n_expert_used + (size_t)pk.pick_k);
                dst_ptrs[j] = job->exp_out + dst_row * (size_t)lat;
            }
            nc_routed_matmm_q8_simd(et, w1_ptr, zq_ptrs, h_ptrs, cnt, lat, n_ff, true);
            for (int j = 0; j < cnt; j++) {
                nc_quantize_q8_cpu(h_ptrs[j], hq_ptrs[j], n_ff, 1);
            }
            nc_routed_matmm_q8_simd(down_type, w2_ptr, hq_cptrs, dst_ptrs, cnt, n_ff, lat, false);
            done += cnt;
        }
    }
}

// Fine-grained (group, row-tile) workers for T=1 decode & T<=4 verify when
// active warm expert groups (typically 7..9 at T=1) are fewer than 2*n_threads:
// row_step is a multiple of 32 (exact nc_q8_block & 16-row VNNI boundaries),
// so every output float and Q8 block is 0-ULP bit-identical to whole-expert
// dispatch while waking all pool threads instead of leaving ~35% idle.
static void nc_warm_w1_tile_worker(void *ctx, int w0, int w1) {
    (void)w0;
    (void)w1;
    nc_warm_job *job = (nc_warm_job *)ctx;
    const nc_rt *rt = job->rt;
    const nemochonk_shape *sh = &rt->s;
    const int lat = sh->moe_latent;
    const int n_ff = sh->n_ff_exp;
    const int zq_stride = lat >> 5;
    const int hq_stride = n_ff >> 5;
    const int step = job->row_step;
    const int tpg = job->tiles_per_grp;

    const nc_q8_block *zq_ptrs[256];
    float             *h_ptrs[256];

    for (;;) {
        int ti = atomic_fetch_add_explicit(&job->next_gi, 1, memory_order_relaxed);
        if (ti >= job->total_tiles) break;
        int gi = job->gi0 + (ti / tpg);
        int r0 = (ti % tpg) * step;
        int rn = (n_ff - r0) < step ? (n_ff - r0) : step;
        nc_warm_group grp = job->groups[gi];
        int et = nc_host_expert_type(rt, job->blk_id, grp.slot);
        size_t w1_rb = ggml_row_size(et, lat);
        const uint8_t *w1_strip = nc_host_expert_ptr(rt, job->blk_id, false, grp.slot) + (size_t)r0 * w1_rb;

        int done = 0;
        while (done < grp.count) {
            int cnt = (grp.count - done) < 256 ? (grp.count - done) : 256;
            for (int j = 0; j < cnt; j++) {
                int idx = grp.start + done + j;
                nc_warm_pick pk = job->picks[idx];
                zq_ptrs[j] = job->zq_all + (size_t)pk.tok_idx * (size_t)zq_stride;
                h_ptrs[j]  = rt->worker_h + (size_t)idx * (size_t)n_ff + (size_t)r0;
            }
            nc_routed_matmm_q8_simd(et, w1_strip, zq_ptrs, h_ptrs, cnt, lat, rn, true);
            for (int j = 0; j < cnt; j++) {
                int idx = grp.start + done + j;
                nc_q8_block *hq_dst = rt->worker_hq + (size_t)idx * (size_t)hq_stride + (size_t)(r0 >> 5);
                nc_quantize_q8_cpu(h_ptrs[j], hq_dst, rn, 1);
            }
            done += cnt;
        }
    }
}

static void nc_warm_w2_tile_worker(void *ctx, int w0, int w1) {
    (void)w0;
    (void)w1;
    nc_warm_job *job = (nc_warm_job *)ctx;
    const nc_rt *rt = job->rt;
    const nemochonk_shape *sh = &rt->s;
    const int lat = sh->moe_latent;
    const int n_ff = sh->n_ff_exp;
    const int hq_stride = n_ff >> 5;
    const int step = job->row_step;
    const int tpg = job->tiles_per_grp;

    const nc_q8_block *hq_cptrs[256];
    float             *dst_ptrs[256];

    for (;;) {
        int ti = atomic_fetch_add_explicit(&job->next_gi, 1, memory_order_relaxed);
        if (ti >= job->total_tiles) break;
        int gi = job->gi0 + (ti / tpg);
        int r0 = (ti % tpg) * step;
        int rn = (lat - r0) < step ? (lat - r0) : step;
        nc_warm_group grp = job->groups[gi];
        int et = nc_host_down_type(rt, job->blk_id, grp.slot);
        size_t w2_rb = ggml_row_size(et, n_ff);
        const uint8_t *w2_strip = nc_host_expert_ptr(rt, job->blk_id, true, grp.slot) + (size_t)r0 * w2_rb;

        int done = 0;
        while (done < grp.count) {
            int cnt = (grp.count - done) < 256 ? (grp.count - done) : 256;
            for (int j = 0; j < cnt; j++) {
                int idx = grp.start + done + j;
                nc_warm_pick pk = job->picks[idx];
                hq_cptrs[j] = rt->worker_hq + (size_t)idx * (size_t)hq_stride;
                size_t dst_row = job->compact_dst
                    ? (size_t)(grp.dst0 + done + j)
                    : ((size_t)pk.tok_idx * (size_t)sh->n_expert_used + (size_t)pk.pick_k);
                dst_ptrs[j] = job->exp_out + dst_row * (size_t)lat + (size_t)r0;
            }
            nc_routed_matmm_q8_simd(et, w2_strip, hq_cptrs, dst_ptrs, cnt, n_ff, rn, false);
            done += cnt;
        }
    }
}

static void nc_run_warm_groups_ex(tpool *tp, const nc_rt *rt, int blk_id,
                                  const nc_warm_pick *picks, const nc_warm_group *groups,
                                  int gi0, int n_groups,
                                  const nc_q8_block *zq_all, float *exp_out,
                                  bool compact_dst) {
    int n_cpu_groups = n_groups - gi0;
    if (n_cpu_groups <= 0) return;
    int nw_pool = tp ? tpool_size(tp) : 1;
    nc_warm_job wjob = {
        .rt = rt, .blk_id = blk_id, .picks = picks, .groups = groups,
        .zq_all = zq_all, .exp_out = exp_out,
        .gi0 = gi0, .n_groups = n_groups, .compact_dst = compact_dst,
        .next_gi = gi0
    };
    if (nw_pool <= 1) {
        atomic_store_explicit(&g_nc_last_warm_workers, 1, memory_order_relaxed);
        nc_warm_group_worker(&wjob, 0, 1);
        return;
    }
    if (n_cpu_groups >= 2 * nw_pool) {
        atomic_store_explicit(&g_nc_last_warm_workers, nw_pool, memory_order_relaxed);
        tpool_run(tp, nc_warm_group_worker, &wjob, nw_pool);
        return;
    }
    const int n_ff = rt->s.n_ff_exp;
    const int lat  = rt->s.moe_latent;
    int w1_step = (n_cpu_groups * ((n_ff + 63) / 64) >= 2 * nw_pool) ? 64 : 32;
    int w1_tpg  = (n_ff + w1_step - 1) / w1_step;
    int w1_tot  = n_cpu_groups * w1_tpg;
    int nw1     = nw_pool < w1_tot ? nw_pool : w1_tot;

    wjob.row_step      = w1_step;
    wjob.tiles_per_grp = w1_tpg;
    wjob.total_tiles   = w1_tot;
    atomic_store_explicit(&wjob.next_gi, 0, memory_order_relaxed);
    if (nw1 > 1) tpool_run(tp, nc_warm_w1_tile_worker, &wjob, nw1);
    else         nc_warm_w1_tile_worker(&wjob, 0, 1);

    int w2_step = 32;
    int w2_tpg  = (lat + w2_step - 1) / w2_step;
    int w2_tot  = n_cpu_groups * w2_tpg;
    int nw2     = nw_pool < w2_tot ? nw_pool : w2_tot;

    wjob.row_step      = w2_step;
    wjob.tiles_per_grp = w2_tpg;
    wjob.total_tiles   = w2_tot;
    atomic_store_explicit(&wjob.next_gi, 0, memory_order_relaxed);
    if (nw2 > 1) tpool_run(tp, nc_warm_w2_tile_worker, &wjob, nw2);
    else         nc_warm_w2_tile_worker(&wjob, 0, 1);

    atomic_store_explicit(&g_nc_last_warm_workers, nw1 > nw2 ? nw1 : nw2, memory_order_relaxed);
}

static void nc_run_warm_groups(tpool *tp, const nc_rt *rt, int blk_id,
                               const nc_warm_pick *picks, const nc_warm_group *groups,
                               int gi0, int n_groups,
                               const nc_q8_block *zq_all, float *exp_out) {
    nc_run_warm_groups_ex(tp, rt, blk_id, picks, groups, gi0, n_groups, zq_all, exp_out, false);
}

static int nc_build_warm_groups(nc_warm_pick *picks, int n_picks, nc_warm_group *groups) {
    if (n_picks <= 0) return 0;
    if (n_picks > 1) qsort(picks, (size_t)n_picks, sizeof(picks[0]), nc_cmp_warm_pick);
    int ng = 0, i = 0;
    while (i < n_picks) {
        int j = i + 1;
        while (j < n_picks && picks[j].slot == picks[i].slot) j++;
        groups[ng++] = (nc_warm_group){ picks[i].slot, i, j - i, 0 };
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

    if (nemochonk_validate_load(&m->gf, &rt->s, p, p ? p->n_ctx : 0, p ? p->n_seq : 1,
                                why, sizeof why) != 0) {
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
    if (pk->base) {
        w->dptr = pk->base + (uint64_t)off;
        if (pk->upload && !gpu_nc_htod(pk->gpu, w->dptr, w->t->data, nb)) pk->ok = false;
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
                if (pk->base) {
                    blk->d_perm = pk->base + (uint64_t)off;
                    const uint16_t *p_src = &rt->s.perm[b * NEMOCHONK_MAX_EXPERTS];
                    if (pk->upload && !gpu_nc_htod(pk->gpu, blk->d_perm, p_src, perm_b)) pk->ok = false;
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
        if (pk->base) {
            blk->d_perm = pk->base + (uint64_t)off;
            const uint16_t *p_src = &rt->s.perm[b * NEMOCHONK_MAX_EXPERTS];
            if (pk->upload && !gpu_nc_htod(pk->gpu, blk->d_perm, p_src, perm_b)) pk->ok = false;
        }
    }
}

#ifdef RUNNER_GPU_METAL
#define NC_DEV_ROUTE  "metal"
#define NC_DEV_NAME   "metal"
#define NC_DEV_BANNER "metal+cpu(warm)"

#else
#define NC_DEV_ROUTE  "sm_86+"
#define NC_DEV_NAME   "cuda(sm_86+)"
#define NC_DEV_BANNER "cuda(sm_86+)+cpu(warm)"
#endif

_Static_assert(sizeof(nc_q8_block) == NC_LAYOUT_Q8_BLOCK_BYTES, "nemochonk_layout_compute's Q8 block size");
_Static_assert(sizeof(nc_hot_task) == NC_LAYOUT_HOT_TASK_BYTES, "nemochonk_layout_compute's hot task size");
_Static_assert(sizeof(nc_warm_pick) == NC_LAYOUT_WARM_PICK_BYTES, "nemochonk_layout_compute's warm pick size");
_Static_assert(NC_PCIE_STAGE_SLOTS == NC_LAYOUT_PCIE_SLOTS, "nemochonk_layout_compute's PCIe staging slots");

// Siblings load serially before serving. Only share a complete, identified
// file with identical packing. An unverified mapping gets its own upload.
static nc_rt *nc_weight_source(const model_t *m, const nc_rt *rt, const model_t *base) {
    nc_rt *src = nc_of(base);
    if (!src || !src->on_cuda || !src->weight_refs || !m->file_id_ok || !base->file_id_ok ||
        !base->path || !m->path || strcmp(m->path, base->path) ||
        m->file_size != base->file_size || m->file_ino != base->file_ino ||
        m->file_mtime_ns != base->file_mtime_ns || m->file_ctime_ns != base->file_ctime_ns ||
        src->mtp_bound != rt->mtp_bound || src->s.n_blocks != rt->s.n_blocks ||
        src->s.n_trunk != rt->s.n_trunk) return NULL;
    for (int i = 0; i < rt->s.n_blocks; i++)
        if (src->s.eff_hot[i] != rt->s.eff_hot[i]) return NULL;
    return src;
}

// Each CUDA slot retains the same primary context. Metal slots have private
// handle tables. Release storage on the last reference in either teardown order.
static void nc_drop_weights(nc_rt *rt) {
    if (!rt->weight_refs) return;
    if (atomic_fetch_sub(rt->weight_refs, 1) == 1) {
        gpu_nc_free_ptr(rt->gpu, rt->d_hot_arena);
        gpu_nc_free_ptr(rt->gpu, rt->d_weights_arena);
        free(rt->weight_refs);
    }
#ifdef RUNNER_GPU_METAL
    else gpu_nc_detach_weights(rt->gpu, rt->d_weights_arena, rt->d_hot_arena);
#endif
    rt->weight_refs = NULL;
}

static inline bool nc_extra_hot_route_ok(const nc_rt *rt) {
    return rt && (rt->fast_cuda || rt->mqa_paged) && rt->pcie_frac <= 0.0f &&
           rt->h_hot_tiles && rt->h_extra_tasks && rt->h_warm_dst;
}

#ifdef RUNNER_GPU_CUDA
static bool nc_warm_promote_cfg(void) {
    const char *e = getenv("RUNNER_NC_WARM_PROMOTE");
    if (e && *e && (!strcmp(e, "0") || !strcmp(e, "off"))) return false;
    return true;
}

static void nc_wpool_rdlock(nc_warm_pool *wp) {
    if (!wp) return;
    pthread_mutex_lock(&wp->mu);
    while (wp->writers_waiting > 0)
        pthread_cond_wait(&wp->cv, &wp->mu);
    wp->active_readers++;
    pthread_mutex_unlock(&wp->mu);
}

static void nc_wpool_rdunlock(nc_warm_pool *wp) {
    if (!wp) return;
    pthread_mutex_lock(&wp->mu);
    if (--wp->active_readers == 0 && wp->writers_waiting > 0)
        pthread_cond_broadcast(&wp->cv);
    pthread_mutex_unlock(&wp->mu);
}

static void nc_wpool_wrlock(nc_warm_pool *wp) {
    if (!wp) return;
    pthread_mutex_lock(&wp->mu);
    wp->writers_waiting++;
    while (wp->active_readers > 0)
        pthread_cond_wait(&wp->cv, &wp->mu);
}

static void nc_wpool_wrunlock(nc_warm_pool *wp) {
    if (!wp) return;
    wp->writers_waiting--;
    pthread_cond_broadcast(&wp->cv);
    pthread_mutex_unlock(&wp->mu);
}

static void nc_wpool_sync_rt_mirror(nc_rt *rt) {
    if (!rt || !rt->wpool) return;
    int ex = rt->wpool->cur_extra_hot;
    rt->cur_extra_hot = ex;
    rt->max_extra_hot = rt->wpool->max_extra_hot;
    for (int b = 0; b < rt->s.n_trunk; b++)
        if (rt->s.block_ffn[b] == 'E') rt->blks[b].n_extra_hot = ex;
}

static void nc_wpool_invalidate_above(nc_warm_pool *wp, int new_cap) {
    if (!wp || new_cap >= wp->cur_extra_hot) return;
    int M = wp->n_moe_blocks;
    for (int mi = 0; mi < M; mi++) {
        for (int r = new_cap; r < wp->cur_extra_hot; r++) {
            int16_t old_sl = wp->slot_exp[mi][r];
            if (old_sl >= 0 && old_sl < NEMOCHONK_MAX_EXPERTS && wp->exp_to_slot[mi][old_sl] == r)
                wp->exp_to_slot[mi][old_sl] = -1;
            wp->slot_exp[mi][r] = -1;
            wp->slot_clock[mi][r] = 0;
        }
        if (new_cap > 0 && wp->clock_hand[mi] >= (uint16_t)new_cap)
            wp->clock_hand[mi] = 0;
    }
    wp->cur_extra_hot = new_cap;
}

static int nc_wpool_highest_taken_slab(const nc_warm_pool *wp) {
    if (!wp || !wp->slab_taken) return -1;
    for (int s = wp->max_pool_slabs - 1; s >= 0; s--)
        if (wp->slab_taken[s]) return s;
    return -1;
}

static bool nc_gpu_fence_both_streams(gpu_nc *g) {
    if (!g) return true;
    if (!gpu_nc_sync_stream(g, 0)) return false;
    if (gpu_nc_has_async_streams(g) && !gpu_nc_sync_stream(g, 1)) return false;
    return true;
}

static bool nc_wpool_vmm_ensure_moe_rungs(nc_rt *rt, nc_warm_pool *wp, int want_rungs) {
    if (!wp || !wp->vmm) return true;
    int need_p = (want_rungs > 0 && wp->rung_bytes > 0)
               ? (int)(((size_t)want_rungs * wp->rung_bytes + wp->vmm_gran - 1u) / wp->vmm_gran)
               : 0;
    if (need_p > wp->vmm_moe_va_pages) return false;
    if (need_p < wp->vmm_moe_pages_mapped) {
        if (!nc_gpu_fence_both_streams(rt->gpu)) { rt->dev_err = true; return false; }
        int drop = wp->vmm_moe_pages_mapped - need_p;
        if (!gpu_nc_vmm_unmap_range(rt->gpu, wp->vmm,
                                    wp->va_moe_base + (uint64_t)((size_t)need_p * wp->vmm_gran),
                                    drop, wp->vmm_moe_page_ids + need_p,
                                    GPU_VMM_OWNER_MOE_EXTRA, 0)) {
            rt->dev_err = true;
            return false;
        }
        wp->vmm_moe_pages_mapped = need_p;
    } else if (need_p > wp->vmm_moe_pages_mapped) {
        int add = need_p - wp->vmm_moe_pages_mapped;
        if (gpu_nc_vmm_free_pages(wp->vmm) < add) return false;
        if (!nc_gpu_fence_both_streams(rt->gpu)) { rt->dev_err = true; return false; }
        if (!gpu_nc_vmm_map_range(rt->gpu, wp->vmm,
                                  wp->va_moe_base + (uint64_t)((size_t)wp->vmm_moe_pages_mapped * wp->vmm_gran),
                                  add, GPU_VMM_OWNER_MOE_EXTRA, 0, wp->vmm_moe_pages_mapped,
                                  wp->vmm_moe_page_ids + wp->vmm_moe_pages_mapped)) {
            return false;
        }
        wp->vmm_moe_pages_mapped = need_p;
    }
    return true;
}

static bool nc_wpool_upload_one_pair(nc_rt *rt, nc_warm_pool *wp, int b, int mi, int r, int exp_sl,
                                     int *ping_step, bool use_async) {
    size_t sb = wp->slice_bytes;
    size_t M  = (size_t)wp->n_moe_blocks;
    const uint8_t *src1 = nc_host_expert_ptr(rt, b, false, exp_sl);
    const uint8_t *src2 = nc_host_expert_ptr(rt, b, true,  exp_sl);
    if (!src1 || !src2) return false;
    uint64_t dst1 = wp->d_pool + (uint64_t)((((size_t)r * M + (size_t)mi) * 2u) * sb);
    if (use_async) {
        int slot = (*ping_step) & 1;
        if (*ping_step >= 2 && !gpu_nc_sync_event(rt->gpu, slot))
            return false;
        uint8_t *stg = wp->h_stage + (size_t)slot * wp->stage_slot_bytes;
        memcpy(stg,      src1, sb);
        memcpy(stg + sb, src2, sb);
        if (!gpu_nc_htod_async(rt->gpu, dst1, stg, 2u * sb, 1))
            return false;
        (*ping_step)++;
        if (!gpu_nc_record_event(rt->gpu, slot, 1))
            return false;
        return true;
    }
    return gpu_nc_htod(rt->gpu, dst1, src1, sb) &&
           gpu_nc_htod(rt->gpu, dst1 + (uint64_t)sb, src2, sb);
}

// Caller holds nc_wpool_wrlock(wp) (or is single-threaded inside nc_cuda_init).
static bool nc_wpool_upload_rungs(nc_rt *rt, nc_warm_pool *wp, int r0, int r1) {
    if (!rt || !wp || !wp->d_pool || r1 <= r0) return true;
    const nemochonk_shape *sh = &rt->s;
    size_t sb = wp->slice_bytes;
    int M = wp->n_moe_blocks;
    if (sb == 0 || M <= 0) return false;
    bool use_async = wp->h_stage && wp->p_stage && wp->stage_slot_bytes >= 2u * sb &&
                     gpu_nc_has_async_streams(rt->gpu);
    int ping_step = 0;
    bool ok = true;
    bool dev_fail = false;
    int16_t chosen[NEMOCHONK_MAX_BLOCKS];
    for (int r = r0; r < r1 && ok; r++) {
        int mi = 0;
        for (int b = 0; b < sh->n_trunk; b++) {
            if (sh->block_ffn[b] != 'E') continue;
            int eh = (int)sh->eff_hot[b];
            int E  = sh->n_expert;
            int best_sl = -1;
            int best_hits = -1;
            for (int cand = eh; cand < E; cand++) {
                if (wp->exp_to_slot[mi][cand] >= 0) continue;
                int h = (int)wp->miss_hits[mi][cand];
                if (h > best_hits) {
                    best_hits = h;
                    best_sl = cand;
                }
            }
            if (best_sl < 0) {
                ok = false;
                break;
            }
            if (!nc_wpool_upload_one_pair(rt, wp, b, mi, r, best_sl, &ping_step, use_async)) {
                ok = false;
                dev_fail = true;
                break;
            }
            chosen[mi] = (int16_t)best_sl;
            mi++;
        }
        if (!ok) break;
        // Tentatively mark chosen experts so r+1 picks distinct uncached experts
        for (int m_i = 0; m_i < M; m_i++) {
            int16_t sl = chosen[m_i];
            wp->slot_exp[m_i][r] = sl;
            wp->exp_to_slot[m_i][sl] = (int16_t)r;
            wp->slot_clock[m_i][r] = 1;
        }
    }
    bool sync_ok = use_async ? gpu_nc_sync_stream(rt->gpu, 1) : gpu_nc_sync_stream(rt->gpu, 0);
    if (!sync_ok) dev_fail = true;
    if (!ok || !sync_ok) {
        for (int m_i = 0; m_i < M; m_i++) {
            for (int r = r0; r < r1; r++) {
                int16_t sl = wp->slot_exp[m_i][r];
                if (sl >= 0 && sl < NEMOCHONK_MAX_EXPERTS && wp->exp_to_slot[m_i][sl] == r)
                    wp->exp_to_slot[m_i][sl] = -1;
                wp->slot_exp[m_i][r] = -1;
                wp->slot_clock[m_i][r] = 0;
            }
        }
        if (dev_fail) rt->dev_err = true;
        return false;
    }
    wp->cur_extra_hot = r1;
    return true;
}

static bool nc_upload_hot_arena_fast(nc_rt *rt, const nemochonk_layout *L, int hot_blk_lim) {
    gpu_nc *g = rt->gpu;
    const nemochonk_shape *sh = &rt->s;
    const size_t half_cap = 4ULL << 20;
    bool pinned = false;
    uint8_t *stg = gpu_nc_has_async_streams(g)
                 ? (uint8_t *)gpu_nc_host_alloc(g, 2u * half_cap, &pinned) : NULL;
    bool use_async = (stg != NULL && pinned);
    int ping_step = 0;
    size_t hoff = 0;
    bool ok = true;

    for (int b = 0; b < hot_blk_lim && ok; b++) {
        if (sh->block_ffn[b] != 'E') continue;
        int eh = (int)sh->eff_hot[b];
        if (eh <= 0) continue;
        nc_block *blk = &rt->blks[b];
        size_t bw1 = (size_t)L->w1_hot_slice[b];
        size_t bw2 = (size_t)L->w2_hot_slice[b];

        for (int mat = 0; mat < 2 && ok; mat++) {
            size_t bw = (mat == 0) ? bw1 : bw2;
            hoff = nc_align256(hoff);
            uint64_t dbase = rt->d_hot_arena + (uint64_t)hoff;
            if (mat == 0) blk->d_w1_hot = dbase;
            else          blk->d_w2_hot = dbase;

            if (use_async && bw > 0 && bw <= half_cap) {
                int sl = 0;
                while (sl < eh) {
                    int slot = ping_step & 1;
                    if (ping_step >= 2 && !gpu_nc_sync_event(g, slot)) { ok = false; break; }
                    uint8_t *dst_h = stg + (size_t)slot * half_cap;
                    uint64_t dst_d = dbase + (uint64_t)((size_t)sl * bw);
                    size_t batch_b = 0;
                    while (sl < eh && batch_b + bw <= half_cap) {
                        const uint8_t *src = nc_host_expert_ptr(rt, b, mat == 1, sl);
                        if (!src) { ok = false; break; }
                        memcpy(dst_h + batch_b, src, bw);
                        batch_b += bw;
                        sl++;
                    }
                    if (!ok) break;
                    if (!gpu_nc_htod_async(g, dst_d, dst_h, batch_b, 1) ||
                        !gpu_nc_record_event(g, slot, 1)) {
                        ok = false;
                        break;
                    }
                    ping_step++;
                }
            } else {
                for (int sl = 0; sl < eh; sl++) {
                    const uint8_t *src = nc_host_expert_ptr(rt, b, mat == 1, sl);
                    if (!src || !gpu_nc_htod(g, dbase + (uint64_t)((size_t)sl * bw), src, bw)) {
                        ok = false;
                        break;
                    }
                }
            }
            hoff += (size_t)eh * bw;
        }
    }
    if (use_async) {
        if (!gpu_nc_sync_stream(g, 1)) ok = false;
    }
    if (stg) gpu_nc_host_free(g, stg, pinned);
    return ok;
}

static size_t nc_vram_floor_bytes(void) {
    const char *e = getenv("RUNNER_NC_VRAM_FLOOR_MIB");
    if (e && *e) {
        long mib = strtol(e, NULL, 10);
        if (mib >= 0 && mib <= 65536) return (size_t)mib << 20;
    }
    return (size_t)640u << 20; // 640 MiB desktop compositor & driver headroom
}

#ifdef RUNNER_GPU_CUDA
static bool nc_gpu_fill_ff(gpu_nc *g, uint64_t dst, size_t nbytes) {
    uint8_t ff[4096];
    memset(ff, 0xFF, sizeof ff);
    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = (nbytes - off) < sizeof ff ? (nbytes - off) : sizeof ff;
        if (!gpu_nc_htod(g, dst + (uint64_t)off, ff, chunk)) return false;
        off += chunk;
    }
    return true;
}

static bool nc_mqa_hot_reset_cuda(nc_rt *rt) {
    if (!rt || !rt->mqa_hot_on || !rt->gpu || rt->mqa_hot_cap <= 0 || rt->s.n_mqa_blocks <= 0)
        return true;
    const size_t nmqa  = (size_t)rt->s.n_mqa_blocks;
    const size_t cap   = (size_t)rt->mqa_hot_cap;
    const size_t n_ctx = (size_t)rt->n_ctx;
    const size_t place_b = nmqa * n_ctx * sizeof(int32_t);
    const size_t owner_b = nmqa * cap * sizeof(int32_t);
    const size_t used_b  = nmqa * cap * sizeof(int32_t);
    const size_t meta_b  = nmqa * 4u * sizeof(int32_t);
    return nc_gpu_fill_ff(rt->gpu, rt->d_mqa_hot_place, place_b) &&
           nc_gpu_fill_ff(rt->gpu, rt->d_mqa_hot_owner, owner_b) &&
           gpu_nc_memset_zero(rt->gpu, rt->d_mqa_hot_used, used_b) &&
           gpu_nc_memset_zero(rt->gpu, rt->d_mqa_hot_meta, meta_b);
}

static bool nc_mqa_hot_sync_chunks_cuda(nc_rt *rt) {
    if (!rt || !rt->mqa_hot_on || !rt->gpu || !rt->d_kv_chunk_in_vram ||
        !rt->kv_chunk_in_vram || rt->mqa_n_chunks <= 0)
        return true;
    return gpu_nc_htod(rt->gpu, rt->d_kv_chunk_in_vram, rt->kv_chunk_in_vram,
                       (size_t)rt->mqa_n_chunks * sizeof(uint8_t));
}
#endif

static inline int nc_mtp_live_end(const nc_rt *rt) {
    if (!rt || !rt->mtp_bound) return 0;
    int q_end = rt->mtp_kv_pos + rt->mtp_qn;
    return rt->mtp_step_end > q_end ? rt->mtp_step_end : q_end;
}

static bool nc_kv_lend_step(nc_rt *rt, const model_t *m, int protect_end_pos,
                            int reclaim_floor_pos, bool allow_reclaim) {
    if (!rt->mqa_paged) return true;
    int mtp_end = nc_mtp_live_end(rt);
    int keep_pos = protect_end_pos;
    if (!allow_reclaim && rt->cur_pos > keep_pos) keep_pos = rt->cur_pos;
    if (allow_reclaim && reclaim_floor_pos > keep_pos) keep_pos = reclaim_floor_pos;
    if (mtp_end > keep_pos) keep_pos = mtp_end;
    if (m && m->ssm_mark_pos > keep_pos) keep_pos = m->ssm_mark_pos;
    if (rt->gdp_snap_pos > keep_pos) keep_pos = rt->gdp_snap_pos;
    if (rt->gdp_verify_n > 0 && rt->gdp_verify_pos + rt->gdp_verify_n > keep_pos)
        keep_pos = rt->gdp_verify_pos + rt->gdp_verify_n;

    int CT = 1 << rt->mqa_chunk_shift;
    int reclaim_chunks = keep_pos > 0 ? ((keep_pos + CT - 1) >> rt->mqa_chunk_shift) : 1;
    if (reclaim_chunks < 1) reclaim_chunks = 1;
    if (reclaim_chunks > rt->mqa_n_chunks) reclaim_chunks = rt->mqa_n_chunks;

    int protect_pos = protect_end_pos;
    if (!allow_reclaim && rt->cur_pos > protect_pos) protect_pos = rt->cur_pos;
    if (mtp_end > protect_pos) protect_pos = mtp_end;
    if (m && m->ssm_mark_pos > protect_pos) protect_pos = m->ssm_mark_pos;
    if (rt->gdp_snap_pos > protect_pos) protect_pos = rt->gdp_snap_pos;
    if (rt->gdp_verify_n > 0 && rt->gdp_verify_pos + rt->gdp_verify_n > protect_pos)
        protect_pos = rt->gdp_verify_pos + rt->gdp_verify_n;

    int need_chunks = protect_pos > 0 ? ((protect_pos + CT - 1) >> rt->mqa_chunk_shift) : 1;
    if (need_chunks < 1) need_chunks = 1;
    if (need_chunks > rt->mqa_n_chunks) need_chunks = rt->mqa_n_chunks;

    bool do_reclaim = allow_reclaim && !rt->in_verify && reclaim_chunks < rt->kv_mapped_chunks;
    bool do_grow    = need_chunks > rt->kv_mapped_chunks;
    if (!do_reclaim && !do_grow) return true;

    // Private KV slab buffer (Regime 1 sibling slot): never touches shared wpool slabs
    if (rt->d_kv_slab_buf) {
        if (do_reclaim) {
            if (!gpu_nc_sync(rt->gpu)) return false;
            for (int c = rt->kv_mapped_chunks - 1; c >= reclaim_chunks; c--) {
                if (rt->kv_chunk_in_vram[c]) {
                    rt->kv_vram_chunks--;
                    rt->kv_chunk_in_vram[c] = 0;
                }
                rt->h_kv_chunks[c] = 0;
            }
            if (!gpu_nc_htod(rt->gpu, rt->d_kv_chunks, rt->h_kv_chunks,
                             sizeof(uint64_t) * (size_t)rt->mqa_n_chunks))
                return false;
            rt->kv_mapped_chunks = reclaim_chunks;
        }
        if (need_chunks > rt->kv_mapped_chunks) {
            for (int c = rt->kv_mapped_chunks; c < need_chunks; c++) {
                rt->h_kv_chunks[c] = rt->d_kv_slab_buf + (uint64_t)((size_t)c * rt->mqa_chunk_bytes);
                rt->kv_chunk_in_vram[c] = 1;
                rt->kv_vram_chunks++;
            }
            if (!gpu_nc_htod_async(rt->gpu, rt->d_kv_chunks, rt->h_kv_chunks,
                                   sizeof(uint64_t) * (size_t)rt->mqa_n_chunks, 0))
                return false;
            rt->kv_mapped_chunks = need_chunks;
        }
        return true;
    }

    nc_warm_pool *wp = rt->wpool;
    nc_wpool_wrlock(wp);
    bool ok = true;

    if (wp && wp->vmm && rt->va_kv_base && rt->vmm_kv_page_ids && rt->vmm_pages_per_chunk > 0) {
        const int ppc = rt->vmm_pages_per_chunk;
        if (do_reclaim) {
            if (!nc_gpu_fence_both_streams(rt->gpu)) { rt->dev_err = true; ok = false; goto done; }
            for (int c = rt->kv_mapped_chunks - 1; c >= reclaim_chunks; c--) {
                if (rt->kv_chunk_in_vram[c]) {
                    if (!gpu_nc_vmm_unmap_range(rt->gpu, wp->vmm,
                                                rt->va_kv_base + (uint64_t)((size_t)c * rt->vmm_chunk_phys),
                                                ppc, rt->vmm_kv_page_ids + c * ppc,
                                                GPU_VMM_OWNER_KV, rt->vmm_slot_tag)) {
                        rt->dev_err = true;
                        ok = false;
                        goto done;
                    }
                    rt->kv_vram_chunks--;
                    rt->kv_chunk_in_vram[c] = 0;
                }
                rt->h_kv_chunks[c] = 0;
            }
            if (!gpu_nc_htod(rt->gpu, rt->d_kv_chunks, rt->h_kv_chunks,
                             sizeof(uint64_t) * (size_t)rt->mqa_n_chunks)) {
                rt->dev_err = true;
                ok = false;
                goto done;
            }
            rt->kv_mapped_chunks = reclaim_chunks;

            if (wp->max_extra_hot > wp->cur_extra_hot && wp->rung_bytes > 0) {
                size_t avail_moe_b = ((size_t)wp->vmm_moe_pages_mapped + (size_t)gpu_nc_vmm_free_pages(wp->vmm)) * wp->vmm_gran;
                int target = (int)(avail_moe_b / wp->rung_bytes);
                if (target > wp->max_extra_hot) target = wp->max_extra_hot;
                while (target > wp->cur_extra_hot && !nc_wpool_vmm_ensure_moe_rungs(rt, wp, target)) {
                    if (rt->dev_err) { ok = false; goto done; }
                    target--;
                }
                if (target > wp->cur_extra_hot) {
                    if (nc_wpool_upload_rungs(rt, wp, wp->cur_extra_hot, target)) {
                        wp->refills++;
                        rt->kv_lend_refills++;
                    } else {
                        (void)nc_wpool_vmm_ensure_moe_rungs(rt, wp, wp->cur_extra_hot);
                        if (rt->dev_err) { ok = false; goto done; }
                    }
                }
            }
        }

        if (need_chunks > rt->kv_mapped_chunks) {
            if (!nc_gpu_fence_both_streams(rt->gpu)) { rt->dev_err = true; ok = false; goto done; }
            for (int c = rt->kv_mapped_chunks; c < need_chunks; c++) {
                if (gpu_nc_vmm_free_pages(wp->vmm) < ppc && wp->cur_extra_hot > 0 && wp->rung_bytes > 0) {
                    int saved_ex = wp->cur_extra_hot;
                    int new_ex = saved_ex;
                    while (new_ex > 0) {
                        new_ex--;
                        int rem_p = new_ex > 0
                                  ? (int)(((size_t)new_ex * wp->rung_bytes + wp->vmm_gran - 1u) / wp->vmm_gran)
                                  : 0;
                        int gained = wp->vmm_moe_pages_mapped - rem_p;
                        if (gpu_nc_vmm_free_pages(wp->vmm) + gained >= ppc) break;
                    }
                    int rem_p = new_ex > 0
                              ? (int)(((size_t)new_ex * wp->rung_bytes + wp->vmm_gran - 1u) / wp->vmm_gran)
                              : 0;
                    if (gpu_nc_vmm_free_pages(wp->vmm) + (wp->vmm_moe_pages_mapped - rem_p) >= ppc) {
                        nc_wpool_invalidate_above(wp, new_ex);
                        if (!nc_wpool_vmm_ensure_moe_rungs(rt, wp, new_ex)) {
                            ok = false;
                            goto done;
                        }
                        wp->evictions++;
                        rt->kv_lend_evictions++;
                    }
                }
                bool mapped = false;
                if (gpu_nc_vmm_free_pages(wp->vmm) >= ppc) {
                    uint64_t cva = rt->va_kv_base + (uint64_t)((size_t)c * rt->vmm_chunk_phys);
                    mapped = gpu_nc_vmm_map_range(rt->gpu, wp->vmm, cva, ppc,
                                                  GPU_VMM_OWNER_KV, rt->vmm_slot_tag, c * ppc,
                                                  rt->vmm_kv_page_ids + c * ppc);
                    if (mapped) {
                        rt->h_kv_chunks[c] = cva;
                        rt->kv_chunk_in_vram[c] = 1;
                        rt->kv_vram_chunks++;
                    }
                }
                if (!mapped) {
                    if (!rt->d_mqa_kv_host) { rt->dev_err = true; ok = false; goto done; }
                    rt->h_kv_chunks[c] = rt->d_mqa_kv_host + (uint64_t)((size_t)c * rt->mqa_chunk_bytes);
                    rt->kv_chunk_in_vram[c] = 0;
                }
            }
            if (!gpu_nc_htod_async(rt->gpu, rt->d_kv_chunks, rt->h_kv_chunks,
                                   sizeof(uint64_t) * (size_t)rt->mqa_n_chunks, 0)) {
                rt->dev_err = true;
                ok = false;
                goto done;
            }
            rt->kv_mapped_chunks = need_chunks;
        }
        goto done;
    }

    if (do_reclaim) {
        if (!gpu_nc_sync(rt->gpu)) { ok = false; goto done; }
        for (int c = rt->kv_mapped_chunks - 1; c >= reclaim_chunks; c--) {
            if (rt->kv_chunk_in_vram[c]) {
                int s = rt->kv_chunk_pool_slab ? rt->kv_chunk_pool_slab[c] : -1;
                if (wp && wp->slab_taken && s >= 0 && s < wp->max_pool_slabs)
                    wp->slab_taken[s] = 0;
                if (rt->kv_chunk_pool_slab) rt->kv_chunk_pool_slab[c] = -1;
                rt->kv_vram_chunks--;
                rt->kv_chunk_in_vram[c] = 0;
            }
            rt->h_kv_chunks[c] = 0;
        }
        if (!gpu_nc_htod(rt->gpu, rt->d_kv_chunks, rt->h_kv_chunks,
                         sizeof(uint64_t) * (size_t)rt->mqa_n_chunks)) {
            ok = false;
            goto done;
        }
        rt->kv_mapped_chunks = reclaim_chunks;

        if (wp && wp->max_extra_hot > wp->cur_extra_hot && wp->rung_bytes > 0) {
            int hi = nc_wpool_highest_taken_slab(wp);
            size_t used_kv_b = (hi >= 0) ? (size_t)(hi + 1) * wp->chunk_bytes : 0u;
            int target = wp->pool_bytes >= used_kv_b
                       ? (int)((wp->pool_bytes - used_kv_b) / wp->rung_bytes) : 0;
            if (target > wp->max_extra_hot) target = wp->max_extra_hot;
            if (target > wp->cur_extra_hot) {
                if (nc_wpool_upload_rungs(rt, wp, wp->cur_extra_hot, target)) {
                    wp->refills++;
                    rt->kv_lend_refills++;
                } else if (rt->dev_err) {
                    ok = false;
                    goto done;
                }
            }
        }
    }

    if (need_chunks > rt->kv_mapped_chunks) {
        for (int c = rt->kv_mapped_chunks; c < need_chunks; c++) {
            int free_s = -1;
            if (wp && wp->slab_taken && wp->chunk_bytes > 0) {
                for (int s = 0; s < wp->max_pool_slabs; s++) {
                    if (!wp->slab_taken[s]) { free_s = s; break; }
                }
            }
            if (free_s >= 0) {
                size_t slab_end_b = (size_t)(free_s + 1) * wp->chunk_bytes;
                int cap_extra = wp->rung_bytes > 0
                              ? (int)((wp->pool_bytes - slab_end_b) / wp->rung_bytes) : 0;
                if (cap_extra < wp->cur_extra_hot) {
                    if (!gpu_nc_sync(rt->gpu)) { ok = false; goto done; }
                    nc_wpool_invalidate_above(wp, cap_extra);
                    wp->evictions++;
                    rt->kv_lend_evictions++;
                }
                wp->slab_taken[free_s] = 1;
                if (rt->kv_chunk_pool_slab) rt->kv_chunk_pool_slab[c] = free_s;
                rt->h_kv_chunks[c] = wp->d_pool + (uint64_t)(wp->pool_bytes - slab_end_b);
                rt->kv_chunk_in_vram[c] = 1;
                rt->kv_vram_chunks++;
            } else {
                if (!rt->d_mqa_kv_host) { ok = false; goto done; }
                if (rt->kv_chunk_pool_slab) rt->kv_chunk_pool_slab[c] = -1;
                rt->h_kv_chunks[c] = rt->d_mqa_kv_host + (uint64_t)((size_t)c * rt->mqa_chunk_bytes);
                rt->kv_chunk_in_vram[c] = 0;
            }
        }
        if (!gpu_nc_htod_async(rt->gpu, rt->d_kv_chunks, rt->h_kv_chunks,
                               sizeof(uint64_t) * (size_t)rt->mqa_n_chunks, 0)) {
            ok = false;
            goto done;
        }
        rt->kv_mapped_chunks = need_chunks;
    }

done:
    if (ok && rt->mqa_hot_on) {
        ok = nc_mqa_hot_sync_chunks_cuda(rt) &&
             (!do_reclaim || nc_mqa_hot_reset_cuda(rt));
    }
    nc_wpool_sync_rt_mirror(rt);
    nc_wpool_wrunlock(wp);
    return ok;
}

static void nc_wpool_release(nc_rt *rt) {
    if (!rt) return;
    nc_warm_pool *wp = rt->wpool;
    if (!wp) {
        free(rt->vmm_kv_page_ids);
        rt->vmm_kv_page_ids = NULL;
        return;
    }
    if (wp->vmm) {
        nc_wpool_wrlock(wp);
        if (rt->gpu) (void)nc_gpu_fence_both_streams(rt->gpu);
        bool freed_any = false;
        if (rt->va_kv_base && rt->vmm_kv_page_ids && rt->vmm_pages_per_chunk > 0) {
            const int ppc = rt->vmm_pages_per_chunk;
            for (int c = 0; c < rt->mqa_n_chunks; c++) {
                if (rt->kv_chunk_in_vram && rt->kv_chunk_in_vram[c]) {
                    (void)gpu_nc_vmm_unmap_range(rt->gpu, wp->vmm,
                                                 rt->va_kv_base + (uint64_t)((size_t)c * rt->vmm_chunk_phys),
                                                 ppc, rt->vmm_kv_page_ids + c * ppc,
                                                 GPU_VMM_OWNER_KV, rt->vmm_slot_tag);
                    rt->kv_chunk_in_vram[c] = 0;
                    freed_any = true;
                }
            }
            gpu_nc_vmm_free_va(rt->gpu, wp->vmm, rt->va_kv_base, rt->va_kv_bytes);
            rt->va_kv_base = 0;
            rt->va_kv_bytes = 0;
        }
        free(rt->vmm_kv_page_ids);
        rt->vmm_kv_page_ids = NULL;
        if (freed_any && atomic_load(&wp->refs) > 1 &&
            wp->max_extra_hot > wp->cur_extra_hot && wp->rung_bytes > 0) {
            size_t avail_moe_b = ((size_t)wp->vmm_moe_pages_mapped + (size_t)gpu_nc_vmm_free_pages(wp->vmm)) * wp->vmm_gran;
            int target = (int)(avail_moe_b / wp->rung_bytes);
            if (target > wp->max_extra_hot) target = wp->max_extra_hot;
            if (target > wp->cur_extra_hot && nc_wpool_vmm_ensure_moe_rungs(rt, wp, target)) {
                if (nc_wpool_upload_rungs(rt, wp, wp->cur_extra_hot, target))
                    wp->refills++;
                else
                    (void)nc_wpool_vmm_ensure_moe_rungs(rt, wp, wp->cur_extra_hot);
            }
        }
        nc_wpool_wrunlock(wp);
        rt->wpool = NULL;
        rt->d_warm_cache = 0;
        if (atomic_fetch_sub(&wp->refs, 1) == 1) {
            if (rt->gpu) {
                (void)nc_gpu_fence_both_streams(rt->gpu);
                if (wp->vmm_moe_pages_mapped > 0 && wp->va_moe_base) {
                    (void)gpu_nc_vmm_unmap_range(rt->gpu, wp->vmm, wp->va_moe_base,
                                                 wp->vmm_moe_pages_mapped, wp->vmm_moe_page_ids,
                                                 GPU_VMM_OWNER_MOE_EXTRA, 0);
                    wp->vmm_moe_pages_mapped = 0;
                }
                if (wp->va_moe_base)
                    gpu_nc_vmm_free_va(rt->gpu, wp->vmm, wp->va_moe_base, wp->va_moe_bytes);
                gpu_nc_host_free(rt->gpu, wp->h_stage, wp->p_stage);
                gpu_nc_vmm_pool_destroy(rt->gpu, wp->vmm);
            } else {
                free(wp->h_stage);
            }
            free(wp->vmm_moe_page_ids);
            free(wp->slab_taken);
            pthread_cond_destroy(&wp->cv);
            pthread_mutex_destroy(&wp->mu);
            free(wp);
        }
        return;
    }
    // Release any top-down KV slabs owned by this slot before dropping our reference
    if (rt->kv_chunk_pool_slab && wp->slab_taken) {
        nc_wpool_wrlock(wp);
        if (rt->gpu) (void)gpu_nc_sync(rt->gpu);
        bool freed_any = false;
        for (int c = 0; c < rt->mqa_n_chunks; c++) {
            int s = rt->kv_chunk_pool_slab[c];
            if (s >= 0 && s < wp->max_pool_slabs && wp->slab_taken[s]) {
                wp->slab_taken[s] = 0;
                freed_any = true;
            }
            rt->kv_chunk_pool_slab[c] = -1;
        }
        if (freed_any && atomic_load(&wp->refs) > 1 &&
            wp->max_extra_hot > wp->cur_extra_hot && wp->rung_bytes > 0) {
            int hi = nc_wpool_highest_taken_slab(wp);
            size_t used_kv_b = (hi >= 0) ? (size_t)(hi + 1) * wp->chunk_bytes : 0u;
            int target = wp->pool_bytes >= used_kv_b
                       ? (int)((wp->pool_bytes - used_kv_b) / wp->rung_bytes) : 0;
            if (target > wp->max_extra_hot) target = wp->max_extra_hot;
            if (target > wp->cur_extra_hot && nc_wpool_upload_rungs(rt, wp, wp->cur_extra_hot, target))
                wp->refills++;
        }
        nc_wpool_wrunlock(wp);
    }
    rt->wpool = NULL;
    rt->d_warm_cache = 0;
    if (atomic_fetch_sub(&wp->refs, 1) == 1) {
        if (rt->gpu) {
            (void)gpu_nc_sync(rt->gpu);
            gpu_nc_host_free(rt->gpu, wp->h_stage, wp->p_stage);
            gpu_nc_free_ptr(rt->gpu, wp->d_pool);
        } else {
            free(wp->h_stage);
        }
        free(wp->slab_taken);
        pthread_cond_destroy(&wp->cv);
        pthread_mutex_destroy(&wp->mu);
        free(wp);
    }
}

static bool nc_wpool_promote_step(nc_rt *rt, const nc_prom_cand *cands, int n_cands) {
    nc_warm_pool *wp = rt ? rt->wpool : NULL;
    if (!wp || n_cands <= 0 || !wp->dynamic_ok || atomic_load(&wp->refs) != 1)
        return true;
    nc_wpool_wrlock(wp);
    bool ret_ok = true;
    int ex = wp->cur_extra_hot;
    bool large_moe = (rt->s.n_expert > 256);
    if (ex > 0 && atomic_load(&wp->refs) == 1 &&
        wp->h_stage && wp->p_stage && gpu_nc_has_async_streams(rt->gpu)) {
        int ping_step = 0;
        int uploaded = 0;
        int pend_mi[2], pend_v[2], pend_sl[2];
        int16_t pend_old[2];
        bool mi_used[NEMOCHONK_MAX_BLOCKS] = { false };
        bool up_err = false;
        int max_guard = large_moe ? ex : (8 * ex);
        for (int i = 0; i < n_cands && uploaded < 2; i++) {
            int b  = cands[i].b;
            int mi = cands[i].mi;
            int sl = cands[i].sl;
            if (mi < 0 || mi >= wp->n_moe_blocks || mi >= NEMOCHONK_MAX_BLOCKS ||
                sl < 0 || sl >= NEMOCHONK_MAX_EXPERTS)
                continue;
            if (mi_used[mi] || wp->exp_to_slot[mi][sl] >= 0) continue; // at most 1 promotion per block per step
            // Clock sweep to select unpinned victim slot v in [0 .. ex-1]
            int v = (int)(wp->clock_hand[mi] % (uint16_t)ex);
            int guard = 0;
            while (wp->slot_clock[mi][v] > 0 && guard < max_guard) {
                wp->slot_clock[mi][v]--;
                v = (v + 1) % ex;
                guard++;
            }
            wp->clock_hand[mi] = (uint16_t)((v + 1) % ex);
            if (large_moe && wp->slot_clock[mi][v] > 0)
                continue; // all cached slots in this block were recently hit
            mi_used[mi] = true;
            int16_t old_sl = wp->slot_exp[mi][v];
            // Unpublish victim before async overwrite so a mid-copy failure never leaves a stale map
            if (old_sl >= 0 && old_sl < NEMOCHONK_MAX_EXPERTS && wp->exp_to_slot[mi][old_sl] == v)
                wp->exp_to_slot[mi][old_sl] = -1;
            wp->slot_exp[mi][v] = -1;
            wp->slot_clock[mi][v] = 2;
            if (!nc_wpool_upload_one_pair(rt, wp, b, mi, v, sl, &ping_step, true)) {
                wp->slot_clock[mi][v] = 0;
                up_err = true;
                break;
            }
            pend_mi[uploaded]  = mi;
            pend_v[uploaded]   = v;
            pend_sl[uploaded]  = sl;
            pend_old[uploaded] = old_sl;
            uploaded++;
        }
        bool sync_ok = true;
        if (ping_step > 0 || up_err)
            sync_ok = gpu_nc_sync_stream(rt->gpu, 1);
        if (up_err || !sync_ok) {
            for (int u = 0; u < uploaded; u++)
                wp->slot_clock[pend_mi[u]][pend_v[u]] = 0;
            rt->dev_err = true;
            ret_ok = false;
        } else if (uploaded > 0) {
            for (int u = 0; u < uploaded; u++) {
                int mi = pend_mi[u], v = pend_v[u], sl = pend_sl[u];
                (void)pend_old[u];
                wp->slot_exp[mi][v]   = (int16_t)sl;
                wp->exp_to_slot[mi][sl] = (int16_t)v;
                wp->miss_hits[mi][sl] = 0;
            }
            wp->promotions += uploaded;
        }
        wp->step_counter++;
        if ((wp->step_counter & 255u) == 0u) {
            for (int mi = 0; mi < wp->n_moe_blocks; mi++)
                for (int e = 0; e < rt->s.n_expert; e++)
                    wp->miss_hits[mi][e] >>= 1;
        }
    }
    nc_wpool_wrunlock(wp);
    return ret_ok;
}
#endif

static bool nc_cuda_init(nc_rt *rt, model_t *m, const model_t *base) {
    gpu_nc *g = gpu_nc_open();
    if (!g) return false;
    rt->gpu = g;
    const nemochonk_shape *sh = &rt->s;

    // The arenas and every scratch offset come from the layout fit charges (nemochonk_layout_compute); the dense
    // arena is also measured here, from the tensors the packer uploads, and must be the size the validator summed
    nemochonk_layout L;
    nemochonk_layout_compute(sh, rt->n_ctx, rt->n_batch, true, rt->mtp_bound, rt->pcie_frac > 0.0f, &L);
    rt->dev_bytes = L.device_total;
    rt->fast_cuda = (sh->n_expert >= 64) && !rt->lora_requests && gpu_nc_fast_ok(g);
    rt->moe_logits_cap_bytes = sizeof(float) * (size_t)L.max_chunk * (size_t)(sh->n_expert > 0 ? sh->n_expert : 1);
    rt->moe_slots_cap_bytes  = sizeof(uint16_t) * (size_t)L.max_picks;
    rt->hot_h_cap_bytes      = sizeof(float) * (size_t)L.max_picks * (size_t)(sh->n_ff_exp > 0 ? sh->n_ff_exp : 32);
    rt->hot_hq_cap_bytes     = sizeof(nc_q8_block) * (size_t)L.max_picks * (size_t)((sh->n_ff_exp > 0 ? sh->n_ff_exp : 32) >> 5);

    // 1. Measure & upload dense + shared + router/norm arena
    nc_arena_packer pk = { .gpu = g, .base = 0, .cur = 0, .upload = false, .ok = true };
    nc_pack_all_dense(rt, &pk);
    size_t dense_arena_b = nc_align256(pk.cur);
    if ((uint64_t)dense_arena_b != L.dense) {
        fprintf(stderr, "nemochonk: the dense arena packs to %zu bytes but the layout charges %llu; the %s device "
                        "path declines\n", dense_arena_b, (unsigned long long)L.dense, NC_DEV_ROUTE);
        return false;
    }
    nc_rt *src_rt = nc_weight_source(m, rt, base);
    if (src_rt) {
#ifdef RUNNER_GPU_METAL
        if (!gpu_nc_attach_weights(g, src_rt->gpu, src_rt->d_weights_arena, src_rt->d_hot_arena)) return false;
#endif
        rt->weight_refs = src_rt->weight_refs;
        atomic_fetch_add(rt->weight_refs, 1);
        rt->d_weights_arena = src_rt->d_weights_arena;
        rt->d_hot_arena = src_rt->d_hot_arena;
        rt->dev_bytes -= L.dense + L.hot;
    } else {
        rt->weight_refs = malloc(sizeof *rt->weight_refs);
        if (!rt->weight_refs) return false;
        atomic_init(rt->weight_refs, 1);
        if (!gpu_nc_alloc(g, &rt->d_weights_arena, dense_arena_b)) {
            fprintf(stderr, "nemochonk: cannot allocate %zu bytes for device weights\n", dense_arena_b);
            return false;
        }
    }
    pk.base = rt->d_weights_arena;
    pk.cur = 0;
    pk.upload = !src_rt;
    nc_pack_all_dense(rt, &pk);
    if (!pk.ok) return false;

    // 2. Upload the exps_hot arena (ANY --hot-experts 0..E, + the MTP block's experts when bound)
    rt->w1_slice_bytes = (size_t)L.pcie_w1_slice;
    rt->w2_slice_bytes = (size_t)L.pcie_w2_slice;
    {
        int mi_init = 0;
        for (int b = 0; b < sh->n_blocks; b++) {
            if (b < sh->n_trunk && sh->block_ffn[b] == 'E') rt->blks[b].moe_idx = mi_init++;
            else rt->blks[b].moe_idx = -1;
        }
    }
    int hot_blk_lim = rt->mtp_bound ? sh->n_blocks : sh->n_trunk;
    size_t hot_total_b = (size_t)L.hot;
    if (hot_total_b > 0) {
        if (!src_rt && !gpu_nc_alloc(g, &rt->d_hot_arena, hot_total_b)) {
            fprintf(stderr, "nemochonk: cannot allocate %zu bytes for device experts\n", hot_total_b);
            return false;
        }
#ifdef RUNNER_GPU_CUDA
        if (!src_rt) {
            if (!nc_upload_hot_arena_fast(rt, &L, hot_blk_lim)) return false;
        } else
#endif
        {
            size_t hoff = 0;
            for (int b = 0; b < hot_blk_lim; b++) {
                if (sh->block_ffn[b] != 'E') continue;
                int eh = (int)sh->eff_hot[b];
                if (eh <= 0) continue;
                nc_block *blk = &rt->blks[b];
                size_t bw1 = (size_t)L.w1_hot_slice[b];
                size_t bw2 = (size_t)L.w2_hot_slice[b];

                hoff = nc_align256(hoff);
                blk->d_w1_hot = rt->d_hot_arena + (uint64_t)hoff;
                for (int sl = 0; !src_rt && sl < eh; sl++) {
                    const uint8_t *src = nc_host_expert_ptr(rt, b, false, sl);
                    if (!gpu_nc_htod(g, blk->d_w1_hot + (uint64_t)((size_t)sl * bw1), src, bw1))
                        return false;
                }
                hoff += (size_t)eh * bw1;

                hoff = nc_align256(hoff);
                blk->d_w2_hot = rt->d_hot_arena + (uint64_t)hoff;
                for (int sl = 0; !src_rt && sl < eh; sl++) {
                    const uint8_t *src = nc_host_expert_ptr(rt, b, true, sl);
                    if (!gpu_nc_htod(g, blk->d_w2_hot + (uint64_t)((size_t)sl * bw2), src, bw2))
                        return false;
                }
                hoff += (size_t)eh * bw2;
            }
        }
    }

    // 3. The 5-slot GDP recurrent rollback ring arena (1 committed + 4 speculative slots)
    rt->gdp_s_layer_bytes    = (size_t)L.gdp_s_layer;
    rt->gdp_conv_layer_bytes = (size_t)L.gdp_conv_layer;
    rt->gdp_slot_bytes       = (size_t)L.gdp_slot;
    size_t gdp_arena_b = (size_t)L.gdp;
    if (gdp_arena_b > 0) {
        if (!gpu_nc_alloc(g, &rt->d_gdp_arena, gdp_arena_b) ||
            !gpu_nc_memset_zero(g, rt->d_gdp_arena, gdp_arena_b))
            return false;
        rt->d_gdp_s_base    = rt->d_gdp_arena;
        rt->d_gdp_conv_base = rt->d_gdp_arena + (uint64_t)((size_t)sh->n_gdp_blocks * rt->gdp_s_layer_bytes);
    }

    // 4. The static FP8 (E4M3FN) Sparse-MQA + DSA indexer arena (+ the MTP block's BF16 KV when bound)
    size_t nmqa = (size_t)sh->n_mqa_blocks;
    rt->mqa_k_fp8_layer_bytes   = (size_t)L.mqa_k_layer;
    rt->mqa_v_fp8_layer_bytes   = (size_t)L.mqa_v_layer;
    rt->mqa_scales_layer_bytes  = (size_t)L.mqa_scales_layer;
    rt->idx_k_fp8_layer_bytes   = (size_t)L.idx_k_layer;
    rt->idx_k_scale_layer_bytes = (size_t)L.idx_scale_layer;
    size_t mtp_kv_bf16_b        = (size_t)L.mtp_kv;
    size_t mqa_arena_b = (size_t)(L.mqa_paged ? L.mqa_idx_mtp_pt : L.mqa);
    if (mqa_arena_b > 0) {
        if (!gpu_nc_alloc(g, &rt->d_mqa_arena, mqa_arena_b))
            return false;
    }
    if (L.mqa_paged) {
#ifdef RUNNER_GPU_CUDA
        rt->mqa_paged           = true;
        rt->mqa_chunk_shift     = L.mqa_chunk_shift;
        rt->mqa_n_chunks        = L.mqa_n_chunks;
        rt->mqa_k_chunk_layer_b = L.mqa_k_chunk_layer;
        rt->mqa_v_chunk_layer_b = L.mqa_v_chunk_layer;
        rt->mqa_layer_chunk_b   = L.mqa_layer_chunk;
        rt->mtp_kv_chunk_layer_b= L.mtp_kv_chunk_layer;
        rt->mtp_k_chunk_off     = (uint64_t)nmqa * L.mqa_layer_chunk;
        rt->mtp_v_chunk_off     = rt->mtp_k_chunk_off + L.mtp_kv_chunk_layer;
        rt->mqa_chunk_bytes     = (size_t)L.mqa_chunk_bytes;
        rt->h_kv_chunks         = calloc((size_t)L.mqa_n_chunks, sizeof(uint64_t));
        rt->kv_chunk_in_vram    = calloc((size_t)L.mqa_n_chunks, sizeof(uint8_t));
        rt->kv_chunk_pool_slab  = malloc((size_t)L.mqa_n_chunks * sizeof(int));
        if (!rt->h_kv_chunks || !rt->kv_chunk_in_vram || !rt->kv_chunk_pool_slab) return false;
        for (int ci = 0; ci < L.mqa_n_chunks; ci++) rt->kv_chunk_pool_slab[ci] = -1;
        if (L.mqa_host > 0) {
            size_t mh_b = (size_t)L.mqa_host;
            rt->h_mqa_kv = gpu_nc_host_alloc(g, mh_b, &rt->p_mqa_kv);
            if (rt->h_mqa_kv) rt->host_bytes += (uint64_t)mh_b;
            rt->mqa_kv_host_bytes = rt->h_mqa_kv ? mh_b : 0;
            if (!rt->h_mqa_kv || !rt->p_mqa_kv || !gpu_nc_host_devptr(g, rt->h_mqa_kv, &rt->d_mqa_kv_host))
                return false;
        }
        uint64_t mcur = rt->d_mqa_arena;
        rt->d_idx_k_fp8_base   = mcur; mcur += (uint64_t)(nmqa * rt->idx_k_fp8_layer_bytes);
        rt->d_idx_k_scale_base = mcur; mcur += (uint64_t)(nmqa * rt->idx_k_scale_layer_bytes);
        if (rt->mtp_bound) {
            rt->d_mtp_idx_k_fp8   = mcur; mcur += (uint64_t)rt->idx_k_fp8_layer_bytes;
            rt->d_mtp_idx_k_scale = mcur; mcur += (uint64_t)rt->idx_k_scale_layer_bytes;
        }
        rt->d_kv_chunks = mcur;
#else
        return false;
#endif
    } else if (L.mqa_host > 0) {
#ifndef RUNNER_GPU_METAL
        size_t mh_b = (size_t)L.mqa_host;
        rt->h_mqa_kv = gpu_nc_host_alloc(g, mh_b, &rt->p_mqa_kv);
        if (rt->h_mqa_kv) rt->host_bytes += (uint64_t)mh_b;
        rt->mqa_kv_host_bytes = rt->h_mqa_kv ? mh_b : 0;
        if (!rt->h_mqa_kv || !rt->p_mqa_kv || !gpu_nc_host_devptr(g, rt->h_mqa_kv, &rt->d_mqa_kv_host))
            return false;
        uint64_t hcur = rt->d_mqa_kv_host;
        rt->d_mqa_k_fp8_base  = hcur; hcur += (uint64_t)(nmqa * rt->mqa_k_fp8_layer_bytes);
        rt->d_mqa_v_fp8_base  = hcur; hcur += (uint64_t)(nmqa * rt->mqa_v_fp8_layer_bytes);
        rt->d_mqa_scales_base = hcur; hcur += (uint64_t)(nmqa * rt->mqa_scales_layer_bytes);
        if (rt->mtp_bound) {
            rt->d_mtp_k_bf16  = hcur; hcur += (uint64_t)mtp_kv_bf16_b;
            rt->d_mtp_v_bf16  = hcur; hcur += (uint64_t)mtp_kv_bf16_b;
        }
        uint64_t mcur = rt->d_mqa_arena;
        rt->d_idx_k_fp8_base   = mcur; mcur += (uint64_t)(nmqa * rt->idx_k_fp8_layer_bytes);
        rt->d_idx_k_scale_base = mcur; mcur += (uint64_t)(nmqa * rt->idx_k_scale_layer_bytes);
        if (rt->mtp_bound) {
            rt->d_mtp_idx_k_fp8   = mcur; mcur += (uint64_t)rt->idx_k_fp8_layer_bytes;
            rt->d_mtp_idx_k_scale = mcur;
        }
#else
        return false;
#endif
    } else if (mqa_arena_b > 0) {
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

    // 5. The activation, DSA indexer and hot-expert scratch arena for max_chunk tokens, at the layout's offsets
    const int D = sh->n_embd;
    size_t scratch_b = (size_t)L.scratch;
    if (!gpu_nc_alloc(g, &rt->d_scratch_arena, scratch_b)) return false;
    #define NC_AT(field, k) (rt->field = rt->d_scratch_arena + L.scr[k])
    NC_AT(d_toks, NC_SCR_TOKS); NC_AT(d_H, NC_SCR_H); NC_AT(d_x, NC_SCR_X); NC_AT(d_short, NC_SCR_SHORT);
    NC_AT(d_delta, NC_SCR_DELTA); NC_AT(d_delta2, NC_SCR_DELTA2); NC_AT(d_q, NC_SCR_Q); NC_AT(d_k, NC_SCR_K);
    NC_AT(d_v, NC_SCR_V); NC_AT(d_gate, NC_SCR_GATE); NC_AT(d_alpha, NC_SCR_ALPHA); NC_AT(d_beta, NC_SCR_BETA);
    NC_AT(d_conv_out, NC_SCR_CONV_OUT); NC_AT(d_qn, NC_SCR_QN); NC_AT(d_kn, NC_SCR_KN); NC_AT(d_vn, NC_SCR_VN);
    NC_AT(d_dec, NC_SCR_DEC); NC_AT(d_bet, NC_SCR_BET); NC_AT(d_ff_mid, NC_SCR_FF_MID);
    NC_AT(d_moe_logits, NC_SCR_MOE_LOGITS); NC_AT(d_moe_z, NC_SCR_MOE_Z); NC_AT(d_moe_slots, NC_SCR_MOE_SLOTS);
    NC_AT(d_moe_weights, NC_SCR_MOE_WEIGHTS); NC_AT(d_moe_zq, NC_SCR_MOE_ZQ); NC_AT(d_hot_tasks, NC_SCR_HOT_TASKS);
    NC_AT(d_hot_h, NC_SCR_HOT_H); NC_AT(d_hot_hq, NC_SCR_HOT_HQ); NC_AT(d_exp_out, NC_SCR_EXP_OUT);
    NC_AT(d_idx_k_raw, NC_SCR_IDX_K_RAW); NC_AT(d_idx_k_ln, NC_SCR_IDX_K_LN); NC_AT(d_idx_u_ln, NC_SCR_IDX_U_LN);
    NC_AT(d_idx_q_raw, NC_SCR_IDX_Q_RAW); NC_AT(d_idx_w_raw, NC_SCR_IDX_W_RAW);
    NC_AT(d_idx_q_e4m3, NC_SCR_IDX_Q_E4M3); NC_AT(d_idx_w_sc, NC_SCR_IDX_W_SC);
    NC_AT(d_dsa_scores, NC_SCR_DSA_SCORES); NC_AT(d_sel_keys, NC_SCR_SEL_KEYS); NC_AT(d_logits, NC_SCR_LOGITS);
    if (rt->pcie_frac > 0.0f) {
        NC_AT(d_pcie_w1, NC_SCR_PCIE_W1); NC_AT(d_pcie_w2, NC_SCR_PCIE_W2); NC_AT(d_pcie_tasks, NC_SCR_PCIE_TASKS);
    }
    if (rt->mtp_bound) {
        NC_AT(d_target_h, NC_SCR_TARGET_H); NC_AT(d_mtp_pend_h, NC_SCR_MTP_PEND_H);
        NC_AT(d_mtp_chain_h, NC_SCR_MTP_CHAIN_H); NC_AT(d_mtp_cat, NC_SCR_MTP_CAT); NC_AT(d_mtp_hrows, NC_SCR_MTP_HROWS);
        if (!gpu_nc_memset_zero(g, rt->d_mtp_pend_h, sizeof(float) * (size_t)D)) return false;
    }
    #undef NC_AT

    // Release duplicate host page cache for Region 0 (and Region 1 when 100% hot) bytes already uploaded to VRAM
    size_t map0_sz = 0;
    void *map0 = gguf_map_part(&m->gf, 0, &map0_sz);
    if (map0 && map0_sz > 0) {
        bool all_file_hot_in_vram = true;
        bool all_experts_in_vram = true;
        for (int b = 0; b < sh->n_trunk; b++) {
            if (sh->block_ffn[b] != 'E') continue;
            if (sh->eff_hot[b] < sh->file_hot[b]) all_file_hot_in_vram = false;
            if (sh->eff_hot[b] < sh->n_expert)    all_experts_in_vram = false;
        }
        if (all_experts_in_vram && (sh->n_mtp == 0 || rt->mtp_bound || sh->mtp_exp_bytes == 0)) {
            plat_release_pages(map0, map0_sz);
        } else if (all_file_hot_in_vram && sh->warm_region_offset > 4096 &&
                   sh->warm_region_offset <= map0_sz) {
            plat_release_pages(map0, (size_t)sh->warm_region_offset);
        }
    }

#ifdef RUNNER_GPU_CUDA
    // Unified GDDR7 elastic pool (`nc_warm_pool`):
    // - Top-down: active 16K-token Sparse-MQA (+ MTP BF16 when bound) KV slabs (`slab_taken` bitmap).
    //   In Regime 1 (`L.mqa_host == 0`), slot 0 holds `kv_floor_b = L.mqa_vram_kv` inside `wpool->d_pool`
    //   while sibling slots (`src_rt != NULL`) allocate their own private `d_kv_slab_buf` (`L.mqa_vram_kv`)
    //   and share `wpool`'s extra warm experts with refcounted survivor safety.
    //   In Regime 2 (`L.mqa_host > 0`, e.g. 512K/1M context), all sharing slots allocate disjoint top-down
    //   GDDR7 slabs from `wpool->slab_taken`, falling back seamlessly to private `d_mqa_kv_host`.
    // - Bottom-up: slot-major extra warm experts `[0 .. cur_extra_hot)` across all trunk MoE blocks, with
    //   pinned double-buffered async upload and per-block dynamic Clock/frequency promotion on single-slot runs.
    if (src_rt && src_rt->wpool) {
        nc_warm_pool *wp = src_rt->wpool;
        bool compat = (rt->n_ctx == src_rt->n_ctx && rt->mtp_bound == src_rt->mtp_bound &&
                       rt->mqa_paged == src_rt->mqa_paged &&
                       rt->mqa_chunk_bytes == src_rt->mqa_chunk_bytes);
        if (!compat && rt->mqa_paged && L.mqa_vram_kv > 0) {
            if (!gpu_nc_alloc(g, &rt->d_kv_slab_buf, (size_t)L.mqa_vram_kv))
                return false;
            rt->h_kv_chunks[0] = rt->d_kv_slab_buf;
            rt->kv_chunk_in_vram[0] = 1;
            rt->kv_vram_chunks = 1;
            rt->kv_mapped_chunks = 1;
            if (!gpu_nc_htod(g, rt->d_kv_chunks, rt->h_kv_chunks,
                             sizeof(uint64_t) * (size_t)rt->mqa_n_chunks))
                return false;
        } else if (compat) {
            atomic_fetch_add(&wp->refs, 1);
            rt->wpool = wp;
            rt->owns_opt_pool = false;
            rt->opt_pool_bytes = 0ULL;
            rt->d_warm_cache = wp->d_pool;
            rt->elastic_pool_bytes = wp->pool_bytes;
            rt->warm_slice_bytes = wp->slice_bytes;
            rt->warm_rung_bytes  = wp->rung_bytes;
            rt->warm_slot_mul    = wp->slot_mul;
            if (wp->max_extra_hot > 0 && wp->slice_bytes > 0) {
                size_t mi = 0;
                for (int b = 0; b < sh->n_trunk; b++) {
                    if (sh->block_ffn[b] != 'E') continue;
                    rt->blks[b].d_w1_extra = wp->d_pool + (uint64_t)((2u * mi) * wp->slice_bytes);
                    rt->blks[b].d_w2_extra = rt->blks[b].d_w1_extra + (uint64_t)wp->slice_bytes;
                    mi++;
                }
            }
            if (rt->mqa_paged) {
                if (L.mqa_vram_kv > 0) {
                    if (!gpu_nc_alloc(g, &rt->d_kv_slab_buf, (size_t)L.mqa_vram_kv))
                        return false;
                    rt->h_kv_chunks[0] = rt->d_kv_slab_buf;
                    rt->kv_chunk_in_vram[0] = 1;
                    rt->kv_vram_chunks = 1;
                    rt->kv_mapped_chunks = 1;
                    if (!gpu_nc_htod(g, rt->d_kv_chunks, rt->h_kv_chunks,
                                     sizeof(uint64_t) * (size_t)rt->mqa_n_chunks))
                        return false;
                    nc_wpool_wrlock(wp);
                    nc_wpool_sync_rt_mirror(rt);
                    nc_wpool_wrunlock(wp);
                } else {
                    if (wp->vmm && wp->vmm_gran > 0) {
                        rt->vmm_slot_tag = atomic_fetch_add(&wp->next_vmm_slot, 1) + 1;
                        rt->vmm_chunk_phys = ((rt->mqa_chunk_bytes + wp->vmm_gran - 1u) / wp->vmm_gran) * wp->vmm_gran;
                        rt->vmm_pages_per_chunk = (int)(rt->vmm_chunk_phys / wp->vmm_gran);
                        rt->va_kv_bytes = (size_t)rt->mqa_n_chunks * rt->vmm_chunk_phys;
                        int tot_kp = rt->mqa_n_chunks * rt->vmm_pages_per_chunk;
                        rt->vmm_kv_page_ids = malloc((size_t)(tot_kp > 0 ? tot_kp : 1) * sizeof(int));
                        if (!rt->vmm_kv_page_ids) return false;
                        for (int pi = 0; pi < tot_kp; pi++) rt->vmm_kv_page_ids[pi] = -1;
                        nc_wpool_wrlock(wp);
                        bool rok = gpu_nc_vmm_reserve_va(g, wp->vmm, rt->va_kv_bytes, &rt->va_kv_base);
                        nc_wpool_wrunlock(wp);
                        if (!rok) return false;
                    }
                    if (!nc_kv_lend_step(rt, m, 1, 0, false))
                        return false;
                }
            } else {
                nc_wpool_wrlock(wp);
                nc_wpool_sync_rt_mirror(rt);
                nc_wpool_wrunlock(wp);
            }
        }
    } else if (src_rt && rt->mqa_paged) {
        if (L.mqa_vram_kv > 0) {
            if (!gpu_nc_alloc(g, &rt->d_kv_slab_buf, (size_t)L.mqa_vram_kv))
                return false;
            rt->h_kv_chunks[0] = rt->d_kv_slab_buf;
            rt->kv_chunk_in_vram[0] = 1;
            rt->kv_vram_chunks = 1;
        } else {
            if (!rt->d_mqa_kv_host) return false;
            rt->h_kv_chunks[0] = rt->d_mqa_kv_host;
            rt->kv_chunk_in_vram[0] = 0;
            rt->kv_vram_chunks = 0;
        }
        rt->kv_mapped_chunks = 1;
        if (!gpu_nc_htod(g, rt->d_kv_chunks, rt->h_kv_chunks,
                         sizeof(uint64_t) * (size_t)rt->mqa_n_chunks))
            return false;
    } else {
        const size_t kv_floor_b = rt->mqa_paged ? (size_t)L.mqa_vram_kv : 0u;
        const size_t safety_floor = nc_vram_floor_bytes();
        const int n_slots = rt->n_slots_plan > 1 ? rt->n_slots_plan : 1;
        const size_t sib_need = (n_slots > 1)
                              ? (size_t)(n_slots - 1) * (size_t)(L.gdp + L.mqa + L.scratch) : 0u;
        uint64_t slice_b64 = 0ULL;
        int max_rem = 0;
        const bool can_warm = nemochonk_can_warm_pool(sh, &L, gpu_nc_fast_ok(g),
                                                      rt->hot_override_given, rt->pcie_frac,
                                                      rt->lora_requests, &slice_b64, &max_rem);
        const size_t slice_b = (size_t)slice_b64;
        const char *test_eb = getenv("RUNNER_TEST_NC_ELASTIC_BYTES");
        const bool want_opp = can_warm || (rt->mqa_paged && L.mqa_host > 0);

        size_t vmm_gran = 0;
        const bool use_vmm = gpu_cuda_vmm_requested() &&
                             gpu_cuda_vmm_granularity(&vmm_gran) && vmm_gran > 0;
        const size_t chunk_phys_b = (use_vmm && rt->mqa_paged && rt->mqa_chunk_bytes > 0)
                                  ? (((rt->mqa_chunk_bytes + vmm_gran - 1u) / vmm_gran) * vmm_gran)
                                  : rt->mqa_chunk_bytes;
        const size_t rung_b = (can_warm && sh->n_moe_blocks > 0)
                            ? 2u * (size_t)sh->n_moe_blocks * slice_b : 0u;
        const size_t max_warm_b = (can_warm && max_rem > 0)
                                ? (use_vmm ? ((((size_t)max_rem * rung_b) + vmm_gran - 1u) / vmm_gran) * vmm_gran
                                           : (size_t)max_rem * rung_b)
                                : 0u;
        const size_t max_kv_b   = rt->mqa_paged
                                ? (size_t)(L.mqa_host > 0 ? n_slots : 1) *
                                  (size_t)rt->mqa_n_chunks * chunk_phys_b
                                : 0u;
        const size_t max_useful_b = max_warm_b + max_kv_b;
        const size_t max_opp_b    = max_useful_b > kv_floor_b ? max_useful_b - kv_floor_b : 0u;

        size_t opp_b = 0;
        if (test_eb && *test_eb) {
            unsigned long long tv = strtoull(test_eb, NULL, 10);
            if (use_vmm && tv > 0) tv = ((tv + (uint64_t)vmm_gran - 1ULL) / (uint64_t)vmm_gran) * (uint64_t)vmm_gran;
            if (tv > kv_floor_b) opp_b = (size_t)tv - kv_floor_b;
        } else if (want_opp && max_opp_b > 0) {
            model_gpu_budget_info gbi;
            memset(&gbi, 0, sizeof gbi);
            size_t free_vram = 0, total_vram = 0;
            size_t avail = 0;
            uint64_t held_b = rt->dev_bytes > (uint64_t)kv_floor_b
                            ? rt->dev_bytes - (uint64_t)kv_floor_b : 0ULL;
            if (gpu_device_budget(rt->reserve_vram_pct, held_b, false, &gbi))
                avail = (size_t)gbi.budget;
            else if (gpu_mem_info(&free_vram, &total_vram))
                avail = free_vram;
            size_t need_keep = kv_floor_b + sib_need + safety_floor;
            if (avail > need_keep) {
                opp_b = (avail - need_keep) & ~(size_t)255u;
                if (use_vmm) opp_b = (opp_b / vmm_gran) * vmm_gran;
                if (opp_b > max_opp_b) opp_b = max_opp_b;
                if (!use_vmm) {
                    if (L.mqa_host == 0)
                        opp_b = rung_b > 0 ? (opp_b / rung_b) * rung_b : 0u;
                    else if (!can_warm)
                        opp_b = rt->mqa_chunk_bytes > 0
                              ? (opp_b / rt->mqa_chunk_bytes) * rt->mqa_chunk_bytes : 0u;
                } else if (!can_warm && chunk_phys_b > 0) {
                    opp_b = (opp_b / chunk_phys_b) * chunk_phys_b;
                }
            }
        }

        uint64_t d_pool = 0;
        gpu_vmm_pool *vmm_pool = NULL;
        size_t pool_b = kv_floor_b + opp_b;
        if (use_vmm && pool_b > 0) {
            pool_b = ((pool_b + vmm_gran - 1u) / vmm_gran) * vmm_gran;
            int n_pages = (int)(pool_b / vmm_gran);
            if (n_pages > 0) {
                vmm_pool = gpu_nc_vmm_pool_create(g, n_pages, &vmm_gran);
                while (!vmm_pool && opp_b >= vmm_gran) {
                    opp_b = ((opp_b / 2u) / vmm_gran) * vmm_gran;
                    pool_b = ((kv_floor_b + opp_b + vmm_gran - 1u) / vmm_gran) * vmm_gran;
                    n_pages = (int)(pool_b / vmm_gran);
                    if (n_pages > 0) vmm_pool = gpu_nc_vmm_pool_create(g, n_pages, &vmm_gran);
                }
                if (!vmm_pool) {
                    // If fault injection forced VMM creation failure, fail closed in Regime 1 or when VMM explicitly requested
                    if (kv_floor_b > 0 || getenv("RUNNER_TEST_CUDA_VMM_FAIL_AT")) return false;
                    pool_b = 0;
                } else {
                    pool_b = gpu_nc_vmm_phys_bytes(vmm_pool);
                }
            }
        } else if (pool_b > 0) {
            while (opp_b > 0 && !gpu_nc_alloc(g, &d_pool, kv_floor_b + opp_b)) {
                opp_b = opp_b >= (64ULL << 20) ? ((opp_b / 2) & ~(size_t)255u) : 0;
            }
            pool_b = kv_floor_b + opp_b;
            if (!d_pool && pool_b > 0) {
                if (!gpu_nc_alloc(g, &d_pool, pool_b)) {
                    if (kv_floor_b > 0) return false;
                    pool_b = 0;
                }
            }
        }

        if (vmm_pool && pool_b > 0) {
            nc_warm_pool *wp = calloc(1, sizeof *wp);
            if (!wp) { gpu_nc_vmm_pool_destroy(g, vmm_pool); return false; }
            atomic_init(&wp->refs, 1);
            atomic_init(&wp->next_vmm_slot, 1);
            pthread_mutex_init(&wp->mu, NULL);
            pthread_cond_init(&wp->cv, NULL);
            wp->vmm          = vmm_pool;
            wp->vmm_gran     = vmm_gran;
            wp->pool_bytes   = pool_b;
            wp->chunk_bytes  = rt->mqa_paged ? chunk_phys_b : 0u;
            wp->n_moe_blocks = sh->n_moe_blocks;
            wp->dynamic_ok   = (n_slots == 1) && nc_warm_promote_cfg();
            for (int mi = 0; mi < NEMOCHONK_MAX_BLOCKS; mi++)
                for (int e = 0; e < NEMOCHONK_MAX_EXPERTS; e++) {
                    wp->slot_exp[mi][e]    = -1;
                    wp->exp_to_slot[mi][e] = -1;
                }
            rt->wpool              = wp;
            rt->owns_opt_pool      = true;
            rt->elastic_pool_bytes = pool_b;
            rt->opt_pool_bytes     = (pool_b > kv_floor_b) ? (uint64_t)(pool_b - kv_floor_b) : 0ULL;

            if (rt->mqa_paged) {
                rt->vmm_slot_tag = 1;
                rt->vmm_chunk_phys = chunk_phys_b;
                rt->vmm_pages_per_chunk = (int)(chunk_phys_b / vmm_gran);
                rt->va_kv_bytes = (size_t)rt->mqa_n_chunks * chunk_phys_b;
                int tot_kp = rt->mqa_n_chunks * rt->vmm_pages_per_chunk;
                rt->vmm_kv_page_ids = malloc((size_t)(tot_kp > 0 ? tot_kp : 1) * sizeof(int));
                if (!rt->vmm_kv_page_ids) return false;
                for (int pi = 0; pi < tot_kp; pi++) rt->vmm_kv_page_ids[pi] = -1;
                if (!gpu_nc_vmm_reserve_va(g, vmm_pool, rt->va_kv_bytes, &rt->va_kv_base))
                    return false;
                if (gpu_nc_vmm_free_pages(vmm_pool) >= rt->vmm_pages_per_chunk &&
                    gpu_nc_vmm_map_range(g, vmm_pool, rt->va_kv_base, rt->vmm_pages_per_chunk,
                                         GPU_VMM_OWNER_KV, rt->vmm_slot_tag, 0, rt->vmm_kv_page_ids)) {
                    rt->kv_vram_chunks = 1;
                    rt->h_kv_chunks[0] = rt->va_kv_base;
                    rt->kv_chunk_in_vram[0] = 1;
                } else {
                    if (!rt->d_mqa_kv_host || getenv("RUNNER_TEST_CUDA_VMM_FAIL_AT")) return false;
                    rt->kv_vram_chunks = 0;
                    rt->h_kv_chunks[0] = rt->d_mqa_kv_host;
                    rt->kv_chunk_in_vram[0] = 0;
                }
                rt->kv_mapped_chunks = 1;
                if (!gpu_nc_htod(g, rt->d_kv_chunks, rt->h_kv_chunks,
                                 sizeof(uint64_t) * (size_t)rt->mqa_n_chunks))
                    return false;
            }

            if (can_warm && sh->n_moe_blocks > 0 && rung_b > 0) {
                int max_possible = (int)(pool_b / rung_b);
                if (max_possible > max_rem) max_possible = max_rem;
                if (max_possible > NEMOCHONK_MAX_EXPERTS) max_possible = NEMOCHONK_MAX_EXPERTS;
                if (max_possible > 0) {
                    wp->va_moe_bytes = (((size_t)max_possible * rung_b + vmm_gran - 1u) / vmm_gran) * vmm_gran;
                    wp->vmm_moe_va_pages = (int)(wp->va_moe_bytes / vmm_gran);
                    wp->vmm_moe_page_ids = malloc((size_t)wp->vmm_moe_va_pages * sizeof(int));
                    if (!wp->vmm_moe_page_ids) return false;
                    for (int pi = 0; pi < wp->vmm_moe_va_pages; pi++) wp->vmm_moe_page_ids[pi] = -1;
                    if (!gpu_nc_vmm_reserve_va(g, vmm_pool, wp->va_moe_bytes, &wp->va_moe_base))
                        return false;
                    wp->d_pool           = wp->va_moe_base;
                    rt->d_warm_cache     = wp->va_moe_base;
                    wp->slice_bytes      = slice_b;
                    wp->rung_bytes       = rung_b;
                    wp->slot_mul         = 2 * sh->n_moe_blocks;
                    wp->max_extra_hot    = max_possible;
                    wp->stage_slot_bytes = 2u * slice_b;
                    wp->h_stage          = (uint8_t *)gpu_nc_host_alloc(g, 2u * wp->stage_slot_bytes, &wp->p_stage);
                    rt->warm_slice_bytes = slice_b;
                    rt->warm_rung_bytes  = rung_b;
                    rt->warm_slot_mul    = wp->slot_mul;
                    rt->max_extra_hot    = max_possible;
                    size_t mi = 0;
                    for (int b = 0; b < sh->n_trunk; b++) {
                        if (sh->block_ffn[b] != 'E') continue;
                        rt->blks[b].d_w1_extra = wp->d_pool + (uint64_t)((2u * mi) * slice_b);
                        rt->blks[b].d_w2_extra = rt->blks[b].d_w1_extra + (uint64_t)slice_b;
                        mi++;
                    }
                    size_t rem_b = (size_t)gpu_nc_vmm_free_pages(vmm_pool) * vmm_gran;
                    int init_add = (int)(rem_b / rung_b);
                    if (init_add > max_possible) init_add = max_possible;
                    while (init_add > 0 && !nc_wpool_vmm_ensure_moe_rungs(rt, wp, init_add)) {
                        if (rt->dev_err || getenv("RUNNER_TEST_CUDA_VMM_FAIL_AT")) return false;
                        init_add--;
                    }
                    if (init_add > 0) {
                        if (nc_wpool_upload_rungs(rt, wp, 0, init_add)) {
                            nc_wpool_sync_rt_mirror(rt);
                        } else {
                            (void)nc_wpool_vmm_ensure_moe_rungs(rt, wp, 0);
                            if (rt->dev_err) return false;
                        }
                    }
                }
            }
        } else if (d_pool && pool_b > 0) {
            nc_warm_pool *wp = calloc(1, sizeof *wp);
            if (!wp) { gpu_nc_free_ptr(g, d_pool); return false; }
            atomic_init(&wp->refs, 1);
            pthread_mutex_init(&wp->mu, NULL);
            pthread_cond_init(&wp->cv, NULL);
            wp->d_pool       = d_pool;
            wp->pool_bytes   = pool_b;
            wp->chunk_bytes  = rt->mqa_paged ? rt->mqa_chunk_bytes : 0u;
            wp->n_moe_blocks = sh->n_moe_blocks;
            wp->dynamic_ok   = (n_slots == 1) && nc_warm_promote_cfg();
            for (int mi = 0; mi < NEMOCHONK_MAX_BLOCKS; mi++)
                for (int e = 0; e < NEMOCHONK_MAX_EXPERTS; e++) {
                    wp->slot_exp[mi][e]    = -1;
                    wp->exp_to_slot[mi][e] = -1;
                }
            if (rt->mqa_paged && rt->mqa_chunk_bytes > 0) {
                wp->max_pool_slabs = (int)(pool_b / rt->mqa_chunk_bytes);
                if (wp->max_pool_slabs > 0) {
                    wp->slab_taken = calloc((size_t)wp->max_pool_slabs, sizeof(uint8_t));
                    if (!wp->slab_taken) {
                        gpu_nc_free_ptr(g, d_pool);
                        pthread_cond_destroy(&wp->cv);
                        pthread_mutex_destroy(&wp->mu);
                        free(wp);
                        return false;
                    }
                }
            }
            rt->wpool              = wp;
            rt->owns_opt_pool      = true;
            rt->d_warm_cache       = d_pool;
            rt->elastic_pool_bytes = pool_b;
            rt->opt_pool_bytes     = (pool_b > kv_floor_b) ? (uint64_t)(pool_b - kv_floor_b) : 0ULL;

            if (rt->mqa_paged) {
                if (wp->max_pool_slabs > 0) {
                    wp->slab_taken[0] = 1;
                    rt->kv_chunk_pool_slab[0] = 0;
                    rt->kv_vram_chunks = 1;
                    rt->h_kv_chunks[0] = d_pool + (uint64_t)(pool_b - rt->mqa_chunk_bytes);
                    rt->kv_chunk_in_vram[0] = 1;
                } else {
                    if (!rt->d_mqa_kv_host) return false;
                    rt->kv_vram_chunks = 0;
                    rt->h_kv_chunks[0] = rt->d_mqa_kv_host;
                    rt->kv_chunk_in_vram[0] = 0;
                }
                rt->kv_mapped_chunks = 1;
                if (!gpu_nc_htod(g, rt->d_kv_chunks, rt->h_kv_chunks,
                                 sizeof(uint64_t) * (size_t)rt->mqa_n_chunks))
                    return false;
            }

            if (can_warm && sh->n_moe_blocks > 0) {
                int max_possible = rung_b > 0 ? (int)(pool_b / rung_b) : 0;
                if (max_possible > max_rem) max_possible = max_rem;
                if (max_possible > NEMOCHONK_MAX_EXPERTS) max_possible = NEMOCHONK_MAX_EXPERTS;
                size_t used_kv_b = rt->mqa_paged ? (size_t)rt->kv_vram_chunks * rt->mqa_chunk_bytes : 0u;
                size_t rem_b = pool_b > used_kv_b ? pool_b - used_kv_b : 0u;
                int init_add = rung_b > 0 ? (int)(rem_b / rung_b) : 0;
                if (init_add > max_possible) init_add = max_possible;

                if (max_possible > 0) {
                    wp->slice_bytes      = slice_b;
                    wp->rung_bytes       = rung_b;
                    wp->slot_mul         = 2 * sh->n_moe_blocks;
                    wp->max_extra_hot    = max_possible;
                    wp->stage_slot_bytes = 2u * slice_b;
                    wp->h_stage          = (uint8_t *)gpu_nc_host_alloc(g, 2u * wp->stage_slot_bytes, &wp->p_stage);
                    rt->warm_slice_bytes = slice_b;
                    rt->warm_rung_bytes  = rung_b;
                    rt->warm_slot_mul    = wp->slot_mul;
                    rt->max_extra_hot    = max_possible;
                    size_t mi = 0;
                    for (int b = 0; b < sh->n_trunk; b++) {
                        if (sh->block_ffn[b] != 'E') continue;
                        rt->blks[b].d_w1_extra = d_pool + (uint64_t)((2u * mi) * slice_b);
                        rt->blks[b].d_w2_extra = rt->blks[b].d_w1_extra + (uint64_t)slice_b;
                        mi++;
                    }
                    if (init_add > 0) {
                        if (nc_wpool_upload_rungs(rt, wp, 0, init_add))
                            nc_wpool_sync_rt_mirror(rt);
                        else if (rt->dev_err)
                            return false;
                    }
                }
            }
        } else if (rt->mqa_paged) {
            if (!rt->d_mqa_kv_host) return false;
            rt->kv_vram_chunks = 0;
            rt->h_kv_chunks[0] = rt->d_mqa_kv_host;
            rt->kv_chunk_in_vram[0] = 0;
            rt->kv_mapped_chunks = 1;
            if (!gpu_nc_htod(g, rt->d_kv_chunks, rt->h_kv_chunks,
                             sizeof(uint64_t) * (size_t)rt->mqa_n_chunks))
                return false;
        }
    }

    // Zero-sync per-layer Sparse-MQA VRAM hot-slot demand paging cache (Regime 2:
    // active only when paged MQA KV can spill chunks to host RAM, keeping <5% PCIe
    // misses/token across T = 1..4 with 0-ULP bit-exact parity).
    rt->warm_share_frac = sh->compact_host ? 0.0f : gpu_moe_warm_share_frac();
    if (rt->fast_cuda && rt->warm_share_frac > 0.0f && rt->pcie_frac <= 0.0f &&
        sh->n_moe_blocks > 0 && gpu_nc_has_async_streams(g) &&
        rt->w1_slice_bytes > 0 && rt->w2_slice_bytes > 0) {
        size_t ws_w1_b    = NC_WARM_SHARE_SLOTS * rt->w1_slice_bytes;
        size_t ws_w2_b    = NC_WARM_SHARE_SLOTS * rt->w2_slice_bytes;
        size_t ws_tasks_b = nc_align256(sizeof(nc_hot_task) * (size_t)L.max_picks);
        size_t ws_tiles_b = nc_align256(sizeof(nc_hot_tile_host) * (size_t)L.max_picks);
        size_t ws_h_b     = nc_align256(rt->hot_h_cap_bytes);
        size_t ws_hq_b    = nc_align256(rt->hot_hq_cap_bytes);
        size_t ws_tot_b   = nc_align256(ws_w1_b) + nc_align256(ws_w2_b) +
                            ws_tasks_b + ws_tiles_b + ws_h_b + ws_hq_b;
        size_t free_v = 0, tot_v = 0;
        if ((!gpu_mem_info(&free_v, &tot_v) || free_v > ws_tot_b + (64ULL << 20)) &&
            gpu_nc_alloc(g, &rt->d_ws_arena, ws_tot_b)) {
            uint64_t cur_ws = rt->d_ws_arena;
            rt->d_ws_w1    = cur_ws; cur_ws += (uint64_t)nc_align256(ws_w1_b);
            rt->d_ws_w2    = cur_ws; cur_ws += (uint64_t)nc_align256(ws_w2_b);
            rt->d_ws_tasks = cur_ws; cur_ws += (uint64_t)ws_tasks_b;
            rt->d_ws_tiles = cur_ws; cur_ws += (uint64_t)ws_tiles_b;
            rt->d_ws_h     = cur_ws; cur_ws += (uint64_t)ws_h_b;
            rt->d_ws_hq    = cur_ws;
            rt->h_ws_w1    = (uint8_t *)gpu_nc_host_alloc(g, ws_w1_b, &rt->p_ws_w1);
            rt->h_ws_w2    = (uint8_t *)gpu_nc_host_alloc(g, ws_w2_b, &rt->p_ws_w2);
            rt->h_ws_tasks = (nc_hot_task *)gpu_nc_host_alloc(g, sizeof(nc_hot_task) * (size_t)L.max_picks, &rt->p_ws_tasks);
            rt->h_ws_tiles = (nc_hot_tile_host *)gpu_nc_host_alloc(g, sizeof(nc_hot_tile_host) * (size_t)L.max_picks, &rt->p_ws_tiles);
            if (!rt->h_ws_w1 || !rt->h_ws_w2 || !rt->h_ws_tasks || !rt->h_ws_tiles) {
                gpu_nc_host_free(g, rt->h_ws_w1, rt->p_ws_w1); rt->h_ws_w1 = NULL;
                gpu_nc_host_free(g, rt->h_ws_w2, rt->p_ws_w2); rt->h_ws_w2 = NULL;
                gpu_nc_host_free(g, rt->h_ws_tasks, rt->p_ws_tasks); rt->h_ws_tasks = NULL;
                gpu_nc_host_free(g, rt->h_ws_tiles, rt->p_ws_tiles); rt->h_ws_tiles = NULL;
                gpu_nc_free_ptr(g, rt->d_ws_arena);
                rt->d_ws_arena = 0;
            } else {
                rt->opt_pool_bytes += (uint64_t)ws_tot_b;
            }
        }
    }
    if (rt->mqa_paged && rt->mqa_kv_host_bytes > 0 && sh->n_mqa_blocks > 0 && sh->idx_topk > 0) {
        const char *mhot_env = getenv("RUNNER_TEST_NC_MQA_HOT");
        bool want_mhot = !(mhot_env && *mhot_env && strcmp(mhot_env, "0") == 0);
        if (want_mhot) {
            int cap = 2 * sh->idx_topk;
            if (cap < 16)   cap = 16;
            if (cap > 4096) cap = 4096;
            const size_t nmqa_h = (size_t)sh->n_mqa_blocks;
            const size_t hd_h   = (size_t)sh->head_dim;
            const size_t nctx_h = (size_t)rt->n_ctx;
            const size_t cap_h  = (size_t)cap;
            size_t off_k = 0;
            size_t off_v = nc_align256(off_k + nmqa_h * cap_h * hd_h);
            size_t off_sc = nc_align256(off_v + nmqa_h * cap_h * hd_h);
            size_t off_pl = nc_align256(off_sc + nmqa_h * cap_h * 4u * sizeof(float));
            size_t off_ow = nc_align256(off_pl + nmqa_h * nctx_h * sizeof(int32_t));
            size_t off_us = nc_align256(off_ow + nmqa_h * cap_h * sizeof(int32_t));
            size_t off_mt = nc_align256(off_us + nmqa_h * cap_h * sizeof(int32_t));
            size_t off_rm = nc_align256(off_mt + nmqa_h * 4u * sizeof(int32_t));
            size_t off_ms = nc_align256(off_rm + cap_h * sizeof(int32_t));
            size_t off_cv = nc_align256(off_ms + cap_h * sizeof(int32_t));
            size_t mhot_b = nc_align256(off_cv + (size_t)rt->mqa_n_chunks * sizeof(uint8_t));

            model_gpu_budget_info hbi;
            memset(&hbi, 0, sizeof hbi);
            size_t fv = 0, tv = 0, avail_h = 0;
            uint64_t held_now = rt->dev_bytes + rt->opt_pool_bytes;
            if (gpu_device_budget(rt->reserve_vram_pct, held_now, false, &hbi))
                avail_h = (size_t)hbi.budget;
            else if (gpu_mem_info(&fv, &tv))
                avail_h = fv;
            size_t floor_h = nc_vram_floor_bytes();
            if (avail_h >= mhot_b + floor_h && gpu_nc_alloc(g, &rt->d_mqa_hot_buf, mhot_b)) {
                rt->mqa_hot_on         = true;
                rt->mqa_hot_cap        = cap;
                rt->d_mqa_hot_k        = rt->d_mqa_hot_buf + (uint64_t)off_k;
                rt->d_mqa_hot_v        = rt->d_mqa_hot_buf + (uint64_t)off_v;
                rt->d_mqa_hot_sc       = rt->d_mqa_hot_buf + (uint64_t)off_sc;
                rt->d_mqa_hot_place    = rt->d_mqa_hot_buf + (uint64_t)off_pl;
                rt->d_mqa_hot_owner    = rt->d_mqa_hot_buf + (uint64_t)off_ow;
                rt->d_mqa_hot_used     = rt->d_mqa_hot_buf + (uint64_t)off_us;
                rt->d_mqa_hot_meta     = rt->d_mqa_hot_buf + (uint64_t)off_mt;
                rt->d_mqa_hot_room     = rt->d_mqa_hot_buf + (uint64_t)off_rm;
                rt->d_mqa_hot_miss     = rt->d_mqa_hot_buf + (uint64_t)off_ms;
                rt->d_kv_chunk_in_vram = rt->d_mqa_hot_buf + (uint64_t)off_cv;
                if (nc_mqa_hot_reset_cuda(rt) && nc_mqa_hot_sync_chunks_cuda(rt)) {
                    rt->opt_pool_bytes += (uint64_t)mhot_b;
                } else {
                    gpu_nc_free_ptr(g, rt->d_mqa_hot_buf);
                    rt->d_mqa_hot_buf = 0;
                    rt->mqa_hot_on = false;
                    rt->mqa_hot_cap = 0;
                }
            }
        }
    }
#endif

#ifdef RUNNER_GPU_METAL
    // On 64 GB+ unified memory Macs with heterogeneous MXFP4/IQ3 expert banks, keep exps_hot in
    // d_hot_arena and place all remaining exps_warm experts in a second MTLBuffer (d_warm_cache),
    // keeping each MTLBuffer well within MTLDevice.maxBufferLength (36 GiB on 64 GB systems).
    if (rt->fast_cuda && !sh->compact_host && !rt->hot_override_given && !src_rt &&
        sh->n_expert >= 256 && sh->n_moe_blocks > 0) {
        size_t ws = 0;
        size_t max_buf = gpu_nc_max_buffer_bytes();
        uint64_t ram_tot = plat_ram_bytes();
        size_t cache_b = 0;
        bool can_all_warm = (max_buf > 0 && gpu_max_working_set(&ws) && ws > 0 && ram_tot > 0);
        for (int b = 0; can_all_warm && b < sh->n_trunk; b++) {
            if (sh->block_ffn[b] != 'E') continue;
            int eh = (int)sh->eff_hot[b];
            int rem = sh->n_expert - eh;
            if (rem <= 0 || eh < (int)sh->file_hot[b]) { can_all_warm = false; break; }
            cache_b = nc_align256(cache_b) + (size_t)rem * (size_t)L.w1_warm_slice[b];
            cache_b = nc_align256(cache_b) + (size_t)rem * (size_t)L.w2_warm_slice[b];
        }
        if (can_all_warm && cache_b > 0 && cache_b <= max_buf &&
            rt->dev_bytes + (uint64_t)cache_b + (4ULL << 30) <= (uint64_t)ws &&
            rt->dev_bytes + (uint64_t)cache_b + L.host_runtime + (12ULL << 30) <= ram_tot &&
            gpu_nc_alloc(g, &rt->d_warm_cache, cache_b)) {
            size_t woff = 0;
            bool up_ok = true;
            for (int b = 0; b < sh->n_trunk && up_ok; b++) {
                if (sh->block_ffn[b] != 'E') continue;
                nc_block *blk = &rt->blks[b];
                int eh = (int)sh->eff_hot[b];
                int rem = sh->n_expert - eh;
                size_t ww1 = (size_t)L.w1_warm_slice[b];
                size_t ww2 = (size_t)L.w2_warm_slice[b];
                woff = nc_align256(woff);
                blk->d_w1_extra = rt->d_warm_cache + (uint64_t)woff;
                for (int sl = 0; sl < rem; sl++) {
                    const uint8_t *src = nc_host_expert_ptr(rt, b, false, eh + sl);
                    if (!gpu_nc_htod(g, blk->d_w1_extra + (uint64_t)((size_t)sl * ww1), src, ww1)) {
                        up_ok = false;
                        break;
                    }
                }
                woff += (size_t)rem * ww1;
                woff = nc_align256(woff);
                blk->d_w2_extra = rt->d_warm_cache + (uint64_t)woff;
                for (int sl = 0; sl < rem && up_ok; sl++) {
                    const uint8_t *src = nc_host_expert_ptr(rt, b, true, eh + sl);
                    if (!gpu_nc_htod(g, blk->d_w2_extra + (uint64_t)((size_t)sl * ww2), src, ww2)) {
                        up_ok = false;
                        break;
                    }
                }
                woff += (size_t)rem * ww2;
                if (up_ok) blk->n_extra_hot = rem;
            }
            if (up_ok) {
                rt->opt_pool_bytes = (uint64_t)cache_b;
                if (map0 && map0_sz > 0 && (sh->n_mtp == 0 || rt->mtp_bound || sh->mtp_exp_bytes == 0))
                    plat_release_pages(map0, map0_sz);
            } else {
                for (int b = 0; b < sh->n_trunk; b++) {
                    rt->blks[b].d_w1_extra = rt->blks[b].d_w2_extra = 0;
                    rt->blks[b].n_extra_hot = 0;
                }
                gpu_nc_free_ptr(g, rt->d_warm_cache);
                rt->d_warm_cache = 0;
                rt->opt_pool_bytes = 0;
            }
        }
    }
#endif

    return true;
}

// The runtime's explicit host allocations, counted as they are made (rt->host_bytes): nemochonk_layout_compute
// charges the same list for fit, and the m3 check holds the two equal
static void *nc_host_take(nc_rt *rt, void *ptr, size_t n) {
    if (ptr) rt->host_bytes += (uint64_t)n;
    return ptr;
}
#define NC_HMALLOC(n)            nc_host_take(rt, malloc(n), (n))
#define NC_HCALLOC(c, sz)        nc_host_take(rt, calloc((c), (sz)), (size_t)(c) * (size_t)(sz))
#define NC_HHOST(n, pinned_out)  nc_host_take(rt, gpu_nc_host_alloc(rt->gpu, (n), (pinned_out)), (n))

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
    m->ssm_mark_pos = -1;
    rt->gdp_snap_pos = -1;
    rt->mtp_logits_target_pos = -1;
    rt->mtp_dlogits_target_pos = -1;
    rt->mtp_best_target_pos = -1;
    rt->pcie_frac = (p && p->pcie_frac > 0.0f) ? (p->pcie_frac < 1.0f ? p->pcie_frac : 1.0f) : 0.0f;
    rt->hot_override_given = (p && p->hot_experts_given);
    rt->lora_requests = (p && p->lora_requests);
    rt->n_slots_plan = (p && p->n_seq > 1) ? p->n_seq : 1;
    rt->reserve_vram_pct = p ? p->reserve_vram_pct : 0;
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

    m->logits = NC_HMALLOC(sizeof(float) * (size_t)m->n_vocab);
    if (!m->logits) return false;

    int max_picks = rt->max_chunk * (sh->n_expert_used > 0 ? sh->n_expert_used : 1);
    int n_ff_w = sh->n_ff_exp > 0 ? sh->n_ff_exp : 32;
    rt->worker_h       = NC_HMALLOC(sizeof(float) * (size_t)max_picks * (size_t)n_ff_w);
    rt->worker_hq      = NC_HMALLOC(sizeof(nc_q8_block) * (size_t)max_picks * (size_t)(n_ff_w >> 5));
    rt->warm_picks_buf = NC_HMALLOC(sizeof(nc_warm_pick) * (size_t)(max_picks + 1));
    if (!rt->worker_h || !rt->worker_hq || !rt->warm_picks_buf) return false;

    const bool lora_host = nemochonk_host_adapter(p);
#if defined(RUNNER_GPU_CUDA) || defined(RUNNER_GPU_METAL)
    if (lora_host && p->gpu_mode != GPU_OFF) {
        snprintf(m->route_fallback, sizeof m->route_fallback, "NemoChonk --lora is served on the CPU route");
        fprintf(stderr, "nemochonk: %s (%s kernels do not apply adapters)\n", m->route_fallback, NC_DEV_ROUTE);
    }
#endif
    if ((!p || p->gpu_mode != GPU_OFF) && !lora_host) {
        if (nc_cuda_init(rt, m, p && p->vram_sibling_slot ? p->nc_weights_from : NULL)) {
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
            if (!m->route_fallback[0])
                snprintf(m->route_fallback, sizeof m->route_fallback,
                         "NemoChonk %s device setup failed", NC_DEV_ROUTE);
            fprintf(stderr, "nemochonk: the %s device path did not start (reason above); the whole model runs on the "
                            "CPU\n", NC_DEV_ROUTE);
#endif
#ifdef RUNNER_GPU_CUDA
            nc_wpool_release(rt);
#else
            gpu_nc_free_ptr(rt->gpu, rt->d_warm_cache);
#endif
            if (rt->h_mqa_kv) {
                gpu_nc_host_free(rt->gpu, rt->h_mqa_kv, rt->p_mqa_kv);
                if (rt->host_bytes >= rt->mqa_kv_host_bytes) rt->host_bytes -= rt->mqa_kv_host_bytes;
                rt->h_mqa_kv = NULL;
                rt->p_mqa_kv = false;
                rt->d_mqa_kv_host = 0;
                rt->mqa_kv_host_bytes = 0;
            }
            free(rt->h_kv_chunks);
            free(rt->kv_chunk_in_vram);
            free(rt->kv_chunk_pool_slab);
            rt->h_kv_chunks = NULL;
            rt->kv_chunk_in_vram = NULL;
            rt->kv_chunk_pool_slab = NULL;
            rt->mqa_paged = false;
            rt->kv_mapped_chunks = rt->kv_vram_chunks = 0;
            rt->max_extra_hot = rt->cur_extra_hot = 0;
            rt->elastic_pool_bytes = 0;
            rt->opt_pool_bytes = 0;
            rt->warm_slice_bytes = rt->warm_rung_bytes = 0;
            rt->warm_slot_mul = 0;
            for (int b = 0; b < sh->n_trunk; b++) {
                rt->blks[b].d_w1_extra = rt->blks[b].d_w2_extra = 0;
                rt->blks[b].n_extra_hot = 0;
            }
#ifdef RUNNER_GPU_CUDA
            gpu_nc_host_free(rt->gpu, rt->h_ws_w1, rt->p_ws_w1); rt->h_ws_w1 = NULL;
            gpu_nc_host_free(rt->gpu, rt->h_ws_w2, rt->p_ws_w2); rt->h_ws_w2 = NULL;
            gpu_nc_host_free(rt->gpu, rt->h_ws_tasks, rt->p_ws_tasks); rt->h_ws_tasks = NULL;
            gpu_nc_host_free(rt->gpu, rt->h_ws_tiles, rt->p_ws_tiles); rt->h_ws_tiles = NULL;
            gpu_nc_free_ptr(rt->gpu, rt->d_ws_arena);
            rt->d_ws_arena = 0;
            gpu_nc_free_ptr(rt->gpu, rt->d_mqa_hot_buf);
            rt->d_mqa_hot_buf = 0;
            rt->mqa_hot_on = false;
            rt->mqa_hot_cap = 0;
#endif
            gpu_nc_free_ptr(rt->gpu, rt->d_kv_slab_buf);
            gpu_nc_free_ptr(rt->gpu, rt->d_scratch_arena);
            gpu_nc_free_ptr(rt->gpu, rt->d_mqa_arena);
            gpu_nc_free_ptr(rt->gpu, rt->d_gdp_arena);
            nc_drop_weights(rt);
            gpu_nc_close(rt->gpu);
            rt->gpu = NULL;
            rt->fast_cuda = false;
            rt->dev_err = false;
            rt->dev_bytes = 0;
            rt->d_warm_cache = rt->d_kv_slab_buf = 0;
            rt->d_scratch_arena = rt->d_mqa_arena = rt->d_gdp_arena = 0;
            rt->d_hot_arena = rt->d_weights_arena = 0;
        }
    }

    if (sh->compact_host && !rt->on_cuda) {
        fprintf(stderr, "error: NemoChonk H104 requires an available Metal device\n");
        return false;
    }

    int lat_blks = (sh->moe_latent > 0 ? sh->moe_latent : 32) >> 5;
    rt->h_slots     = NC_HHOST(sizeof(uint16_t) * (size_t)max_picks, &rt->p_slots);
    rt->h_weights   = NC_HHOST(sizeof(float) * (size_t)max_picks, &rt->p_weights);
    rt->h_zq        = NC_HHOST(sizeof(nc_q8_block) * (size_t)rt->max_chunk * (size_t)lat_blks, &rt->p_zq);
    rt->h_exp_out   = NC_HHOST(sizeof(float) * (size_t)max_picks * (size_t)(sh->moe_latent > 0 ? sh->moe_latent : 32), &rt->p_exp_out);
    rt->h_hot_tasks = NC_HHOST(sizeof(nc_hot_task) * (size_t)max_picks, &rt->p_hot_tasks);
    if (!rt->h_slots || !rt->h_weights || !rt->h_zq || !rt->h_exp_out || !rt->h_hot_tasks)
        return false;

    if (rt->on_cuda && (rt->fast_cuda || rt->mqa_paged)) {
        rt->h_hot_tiles   = gpu_nc_host_alloc(rt->gpu, sizeof(nc_hot_tile_host) * (size_t)(max_picks + 64), &rt->p_hot_tiles);
        rt->h_extra_tasks = gpu_nc_host_alloc(rt->gpu, sizeof(nc_hot_task) * (size_t)max_picks, &rt->p_extra_tasks);
        rt->h_warm_dst    = gpu_nc_host_alloc(rt->gpu, sizeof(uint16_t) * (size_t)max_picks, &rt->p_warm_dst);
        if (!rt->h_hot_tiles || !rt->h_extra_tasks || !rt->h_warm_dst)
            return false;
    }

    if (rt->on_cuda && rt->pcie_frac > 0.0f) {
        size_t w1b = rt->w1_slice_bytes > 0 ? rt->w1_slice_bytes : 256u;
        size_t w2b = rt->w2_slice_bytes > 0 ? rt->w2_slice_bytes : 256u;
        rt->h_pcie_w1    = NC_HHOST((size_t)NC_PCIE_STAGE_SLOTS * w1b, &rt->p_pcie_w1);
        rt->h_pcie_w2    = NC_HHOST((size_t)NC_PCIE_STAGE_SLOTS * w2b, &rt->p_pcie_w2);
        rt->h_pcie_tasks = NC_HHOST(sizeof(nc_hot_task) * (size_t)max_picks, &rt->p_pcie_tasks);
        if (!rt->h_pcie_w1 || !rt->h_pcie_w2 || !rt->h_pcie_tasks) return false;
    }

    if (rt->mtp_bound) {
        int qcap = rt->n_batch > rt->max_chunk ? rt->n_batch : rt->max_chunk;
        rt->mtp_q_tok     = NC_HMALLOC(sizeof(int32_t) * (size_t)qcap);
        rt->mtp_q_hrow    = NC_HMALLOC(sizeof(int32_t) * (size_t)qcap);
        rt->cpu_mtp_chain_h = NC_HCALLOC((size_t)sh->n_embd, sizeof(float));
        rt->mtp_logits    = NC_HMALLOC(sizeof(float) * (size_t)sh->n_vocab);
        if (!rt->mtp_q_tok || !rt->mtp_q_hrow || !rt->cpu_mtp_chain_h || !rt->mtp_logits)
            return false;
        for (int v = 0; v < sh->n_vocab; v++) rt->mtp_logits[v] = -1e38f;
        if (!rt->on_cuda) {
            rt->cpu_mtp_k_bf16      = NC_HCALLOC((size_t)n_ctx * (size_t)sh->head_dim, sizeof(uint16_t));
            rt->cpu_mtp_v_bf16      = NC_HCALLOC((size_t)n_ctx * (size_t)sh->head_dim, sizeof(uint16_t));
            rt->cpu_mtp_idx_k_fp8   = NC_HCALLOC((size_t)n_ctx * (size_t)sh->idx_dim, sizeof(uint8_t));
            rt->cpu_mtp_idx_k_scale = NC_HCALLOC((size_t)n_ctx, sizeof(float));
            rt->cpu_target_h        = NC_HCALLOC((size_t)qcap * (size_t)sh->n_embd, sizeof(float));
            rt->cpu_mtp_pend_h      = NC_HCALLOC((size_t)sh->n_embd, sizeof(float));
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
            rt->cpu_gdp_s    = NC_HCALLOC(5u * rt->cpu_gdp_s_slot_elems, sizeof(float));
            rt->cpu_gdp_conv = NC_HCALLOC(5u * rt->cpu_gdp_conv_slot_elems, sizeof(float));
            if (!rt->cpu_gdp_s || !rt->cpu_gdp_conv) return false;
        }
        if (sh->n_mqa_blocks > 0) {
            size_t nm = (size_t)sh->n_mqa_blocks * (size_t)n_ctx;
            rt->cpu_mqa_k_fp8   = NC_HCALLOC(nm * (size_t)sh->head_dim, sizeof(uint8_t));
            rt->cpu_mqa_v_fp8   = NC_HCALLOC(nm * (size_t)sh->head_dim, sizeof(uint8_t));
            rt->cpu_mqa_scales  = NC_HCALLOC(nm * 4u, sizeof(float));
            rt->cpu_idx_k_fp8   = NC_HCALLOC(nm * (size_t)sh->idx_dim, sizeof(uint8_t));
            rt->cpu_idx_k_scale = NC_HCALLOC(nm, sizeof(float));
            if (!rt->cpu_mqa_k_fp8 || !rt->cpu_mqa_v_fp8 || !rt->cpu_mqa_scales ||
                !rt->cpu_idx_k_fp8 || !rt->cpu_idx_k_scale) return false;
        }
        int big_dim = sh->n_ff_dense > sh->n_ff_exp ? sh->n_ff_dense : sh->n_ff_exp;
        if (cdim > big_dim) big_dim = cdim;
        if (sh->n_head * sh->head_dim > big_dim) big_dim = sh->n_head * sh->head_dim;
        if (sh->n_embd > big_dim) big_dim = sh->n_embd;
        rt->cpu_H = NC_HMALLOC(sizeof(float) * (size_t)rt->max_chunk * 3u * (size_t)sh->n_embd);
        rt->cpu_scratch = NC_HMALLOC(sizeof(float) * (size_t)rt->max_chunk * (size_t)big_dim * 8u);
        if (!rt->cpu_H || !rt->cpu_scratch) return false;
    }

    // Advise Region 1 (exps_warm in DDR5 RAM) only when some experts stay warm on host.
    size_t map0_sz = 0;
    void *map0 = gguf_map_part(&m->gf, 0, &map0_sz);
    bool has_warm_host = !rt->on_cuda;
    for (int b = 0; !has_warm_host && b < sh->n_trunk; b++) {
        if (sh->block_ffn[b] == 'E' && (int)sh->eff_hot[b] < sh->n_expert)
            has_warm_host = true;
    }
    if (has_warm_host && map0 && sh->warm_region_offset > 0 && sh->warm_region_offset < map0_sz) {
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
    char dev_route[24] = NC_DEV_ROUTE;
    char dev_name[32] = NC_DEV_NAME;
    char dev_banner[40] = NC_DEV_BANNER;
#ifndef RUNNER_GPU_METAL
    int cc_maj = 0, cc_min = 0;
    if (rt->on_cuda && gpu_nc_cc(rt->gpu, &cc_maj, &cc_min)) {
        snprintf(dev_route, sizeof dev_route, "sm_%d%d", cc_maj, cc_min);
        snprintf(dev_name, sizeof dev_name, "cuda(sm_%d%d)", cc_maj, cc_min);
        snprintf(dev_banner, sizeof dev_banner, "cuda(sm_%d%d)+cpu(warm)", cc_maj, cc_min);
    }
#endif
    char mtp_place[64] = "";
    if (rt->mtp_bound)
        snprintf(mtp_place, sizeof mtp_place, "; MTP block: %d on the %s", sh->n_expert, rt->on_cuda ? "device" : "CPU");
    snprintf(rt->route_detail, sizeof rt->route_detail,
             "%s,mxfp4_q8_canon,fp8_dsa,host_mx=%s",
             rt->on_cuda ? dev_route : "cpu", exp_cpu ? nc_host_mx_kernel() : "none");
    fprintf(stderr, "nemochonk: %d trunk blocks (%d GDP, %d MQA, %d DenseFFN, %d Shortcut-MoE), "
                    "backend=%s, hot=%d/%d experts, -c %d -b %d -t %d, routed experts: %ld on the device, %ld on "
                    "the CPU (%d MoE layers x %d)%s\n",
            sh->n_trunk, sh->n_gdp_blocks, sh->n_mqa_blocks,
            sh->n_dense_ffn_blocks, sh->n_moe_blocks,
            rt->on_cuda ? (exp_cpu > 0 ? dev_banner : dev_name) : "cpu",
            hot_rep, sh->n_expert, rt->n_ctx, rt->n_batch, rt->n_threads,
            exp_dev, exp_cpu, sh->n_moe_blocks, sh->n_expert, mtp_place);
#ifdef RUNNER_GPU_CUDA
    if (rt->on_cuda && (rt->mqa_paged || rt->cur_extra_hot > 0)) {
        fprintf(stderr, "nemochonk: elastic GDDR7 pool %.2f GiB (+%d/%d lent warm experts/layer -> %d/%d active on GPU",
                (double)rt->elastic_pool_bytes / 1073741824.0,
                rt->cur_extra_hot, rt->max_extra_hot, hot_rep + rt->cur_extra_hot, sh->n_expert);
        if (rt->mqa_paged)
            fprintf(stderr, ", MQA K/V paged %d/%d chunks in GDDR7 @ %d tok/chunk)\n",
                    rt->kv_vram_chunks, rt->mqa_n_chunks, 1 << rt->mqa_chunk_shift);
        else
            fprintf(stderr, ")\n");
    }
#endif
    return true;
}

// -----------------------------------------------------------------------------
// GPU Forward Chunk (T <= max_chunk)
// -----------------------------------------------------------------------------
static bool nc_gpu_matvec_ex(nc_rt *rt, const nc_wt *wt, uint64_t d_x, uint64_t d_y,
                             int n_in, int n_out, int T, bool reuse_q8) {
    uint64_t dw = wt->dptr;
    if (rt->fast_cuda) {
        if (wt->t->type == T_Q8_0 && (n_in & 31) == 0) {
            size_t xq_need = (size_t)T * (size_t)(n_in >> 5) * sizeof(nc_q8_block);
            if (xq_need <= rt->hot_hq_cap_bytes && (T <= 8 || (n_in & 63) == 0)) {
                uint64_t d_xq = rt->d_hot_hq;
                if (!reuse_q8) {
                    int tot_blks = T * (n_in >> 5);
                    void *aq[] = { &d_x, &d_xq, &n_in, &T };
                    if (!gpu_nc_launch(rt->gpu, GPU_NC_K_QUANT_Q8_FAST,
                                       (unsigned)((tot_blks + 7) / 8), 1, 1, 256, 1, 1, 0, 0, aq))
                        return false;
                }
                void *amv[] = { &dw, &d_xq, &d_y, &n_in, &n_out, &T };
                if (T <= 8) {
                    return gpu_nc_launch(rt->gpu, GPU_NC_K_GEMV_Q8_DP4A,
                                         (unsigned)((n_out + 7) / 8), 1, 1, 256, 1, 1, 0, 0, amv);
                }
                return gpu_nc_launch(rt->gpu, GPU_NC_K_GEMM_I8_Q8,
                                     (unsigned)((n_out + 127) / 128), (unsigned)((T + 63) / 64), 1,
                                     256, 1, 1, 0, 0, amv);
            }
        } else if ((wt->t->type == T_BF16 || wt->t->type == T_Q4_K ||
                    wt->t->type == T_Q5_K || wt->t->type == T_Q6_K) && (n_in & 255) == 0) {
            void *abf[] = { &dw, &d_x, &d_y, &n_in, &n_out, &T };
            int kgv = (wt->t->type == T_Q4_K) ? GPU_NC_K_GEMV_Q4K_FAST
                    : (wt->t->type == T_Q5_K) ? GPU_NC_K_GEMV_Q5K_FAST
                    : (wt->t->type == T_Q6_K) ? GPU_NC_K_GEMV_Q6K_FAST
                                              : GPU_NC_K_GEMV_BF16_FAST;
            int kgm = (wt->t->type == T_Q4_K) ? GPU_NC_K_GEMM_Q4K_FAST
                    : (wt->t->type == T_Q5_K) ? GPU_NC_K_GEMM_Q5K_FAST
                    : (wt->t->type == T_Q6_K) ? GPU_NC_K_GEMM_Q6K_FAST
                                              : GPU_NC_K_GEMM_BF16_FAST;
            if (T <= 8) {
                return gpu_nc_launch(rt->gpu, kgv,
                                     (unsigned)((n_out + 7) / 8), 1, 1, 256, 1, 1, 0, 0, abf);
            }
            return gpu_nc_launch(rt->gpu, kgm,
                                 (unsigned)((n_out + 3) / 4), (unsigned)((T + 31) / 32), 1,
                                 128, 1, 1, 0, 0, abf);
        }
    }
    void *args[] = { &dw, &d_x, &d_y, &n_in, &n_out, &T };
    int kid = (wt->t->type == T_Q8_0) ? GPU_NC_K_MV_Q8
            : (wt->t->type == T_Q4_K) ? GPU_NC_K_MV_Q4K
            : (wt->t->type == T_Q5_K) ? GPU_NC_K_MV_Q5K
            : (wt->t->type == T_Q6_K) ? GPU_NC_K_MV_Q6K
                                      : GPU_NC_K_MV_BF16;
    unsigned gx = (unsigned)((n_out + 31) / 32);
    unsigned gy = (unsigned)((T + 7) / 8);
    return gpu_nc_launch(rt->gpu, kid, gx, gy, 1, 256, 1, 1, 0, 0, args);
}

static bool nc_gpu_matvec(nc_rt *rt, const nc_wt *wt, uint64_t d_x, uint64_t d_y,
                          int n_in, int n_out, int T) {
    return nc_gpu_matvec_ex(rt, wt, d_x, d_y, n_in, n_out, T, false);
}

static bool nc_gpu_hc_read(nc_rt *rt, uint64_t d_H, const nc_wt *hc_read,
                           const nc_wt *norm, uint64_t d_out, int D, int T) {
    uint64_t dr = hc_read->dptr, dn = norm->dptr;
    float eps = rt->s.rms_eps;
    void *args[] = { &d_H, &dr, &dn, &d_out, &eps, &D, &T };
    int kid = rt->fast_cuda ? GPU_NC_K_HC_READ_FAST : GPU_NC_K_HC_READ;
    return gpu_nc_launch(rt->gpu, kid, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, args);
}

// Sort hot tasks by slot (O(n_tasks + n_slots) counting sort) and build 16-col tiles
static int nc_sort_and_tile_hot_tasks(const nc_hot_task *in_tasks, nc_hot_task *out_tasks,
                                      int n_tasks, int n_slots, nc_hot_tile_host *out_tiles) {
    if (n_tasks <= 0) return 0;
    int cnt[NEMOCHONK_MAX_EXPERTS];
    int off[NEMOCHONK_MAX_EXPERTS];
    int ns = n_slots <= NEMOCHONK_MAX_EXPERTS ? n_slots : NEMOCHONK_MAX_EXPERTS;
    memset(cnt, 0, sizeof(int) * (size_t)ns);
    for (int i = 0; i < n_tasks; i++) {
        int sl = (int)in_tasks[i].slot;
        if (sl >= 0 && sl < ns) cnt[sl]++;
    }
    int sum = 0, n_tiles = 0;
    for (int s = 0; s < ns; s++) {
        off[s] = sum;
        int c = cnt[s];
        if (c > 0 && out_tiles) {
            for (int c0 = 0; c0 < c; c0 += 16) {
                int nc = (c - c0) < 16 ? (c - c0) : 16;
                out_tiles[n_tiles++] = (nc_hot_tile_host){ s, sum + c0, nc, 0 };
            }
        }
        sum += c;
    }
    for (int i = 0; i < n_tasks; i++) {
        nc_hot_task tk = in_tasks[i];
        out_tasks[off[tk.slot]++] = tk;
    }
    return n_tiles;
}

static inline int nc_ref_w1_kid(int exp_type) {
    return (exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_W1
         : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_W1
                                   : GPU_NC_K_MXFP4_W1;
}

static inline int nc_ref_w2_kid(int exp_type) {
    return (exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_W2
         : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_W2
                                   : GPU_NC_K_MXFP4_W2;
}

static bool nc_launch_hot_bank_cuda_stream(nc_rt *rt, int exp_type, uint64_t d_w1, uint64_t d_w2,
                                           uint64_t d_tasks, uint64_t d_tiles,
                                           uint64_t d_h, uint64_t d_hq,
                                           int n_tasks, int n_tiles, int tc_mode,
                                           int lat, int n_ff_e, int K_u, int sid) {
    if (n_tasks <= 0) return true;
    gpu_nc *g = rt->gpu;
    int qblks = n_tasks * (n_ff_e >> 5);
#ifdef RUNNER_GPU_CUDA
    if (tc_mode == 2) {
        int ktc1 = (exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_TEAM_TC_W1Q8_EXACT
                 : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_TEAM_TC_W1Q8_EXACT
                                           : GPU_NC_K_MXFP4_TEAM_TC_W1Q8_EXACT;
        int ktc2 = (exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_TEAM_TC_W2_EXACT
                 : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_TEAM_TC_W2_EXACT
                                           : GPU_NC_K_MXFP4_TEAM_TC_W2_EXACT;
        void *aw1[] = { &d_w1, &rt->d_moe_zq, &d_tasks, &d_tiles, &d_hq, &lat, &n_ff_e, &n_tiles };
        void *aw2[] = { &d_w2, &d_hq, &d_tasks, &d_tiles, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_tiles };
        return gpu_nc_launch(g, ktc1,
                             (unsigned)(n_ff_e >> 5), (unsigned)n_tiles, 1, 256, 1, 1, 0, sid, aw1) &&
               gpu_nc_launch(g, ktc2,
                             (unsigned)((lat + 31) / 32), (unsigned)n_tiles, 1, 256, 1, 1, 0, sid, aw2);
    }
#endif
    if (tc_mode == 1) {
        int ktc1 = (exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_TC_W1
                 : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_TC_W1
                                           : GPU_NC_K_MXFP4_TC_W1;
        int ktc2 = (exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_TC_W2
                 : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_TC_W2
                                           : GPU_NC_K_MXFP4_TC_W2;
        void *aw1[] = { &d_w1, &rt->d_moe_zq, &d_tasks, &d_tiles, &d_h, &lat, &n_ff_e, &n_tiles };
        void *aq[]  = { &d_h, &d_hq, &n_ff_e, &n_tasks };
        void *aw2[] = { &d_w2, &d_hq, &d_tasks, &d_tiles, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_tiles };
        return gpu_nc_launch(g, ktc1,
                             (unsigned)((n_ff_e + 63) / 64), (unsigned)n_tiles, 1, 128, 1, 1, 0, sid, aw1) &&
               gpu_nc_launch(g, GPU_NC_K_QUANT_Q8_FAST,
                             (unsigned)((qblks + 7) / 8), 1, 1, 256, 1, 1, 0, sid, aq) &&
               gpu_nc_launch(g, ktc2,
                             (unsigned)((lat + 63) / 64), (unsigned)n_tiles, 1, 128, 1, 1, 0, sid, aw2);
    }
    void *ah1[] = { &d_w1, &rt->d_moe_zq, &d_tasks, &d_h, &lat, &n_ff_e, &n_tasks };
    void *ahq[] = { &d_h, &d_hq, &n_ff_e, &n_tasks };
    void *ah2[] = { &d_w2, &d_hq, &d_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_tasks };
    int kw2 = rt->fast_cuda
        ? ((exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_W2_FAST
         : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_W2_FAST
                                   : GPU_NC_K_MXFP4_W2_FAST)
        : nc_ref_w2_kid(exp_type);
#ifdef RUNNER_GPU_CUDA
    if (rt->fast_cuda && (n_ff_e & 31) == 0) {
        int kw1q = (exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_W1Q8_FAST
                 : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_W1Q8_FAST
                                           : GPU_NC_K_MXFP4_W1Q8_FAST;
        void *ah1q[] = { &d_w1, &rt->d_moe_zq, &d_tasks, &d_hq, &lat, &n_ff_e, &n_tasks };
        return gpu_nc_launch(g, kw1q, (unsigned)(n_ff_e >> 5), (unsigned)n_tasks, 1, 256, 1, 1, 0, sid, ah1q) &&
               gpu_nc_launch(g, kw2,  (unsigned)((lat + 31) / 32), (unsigned)n_tasks, 1, 256, 1, 1, 0, sid, ah2);
    }
#endif
    int kw1 = rt->fast_cuda
        ? ((exp_type == T_IQ3_XXS) ? GPU_NC_K_IQ3XXS_W1_FAST
         : (exp_type == T_IQ3_S)   ? GPU_NC_K_IQ3S_W1_FAST
                                   : GPU_NC_K_MXFP4_W1_FAST)
        : nc_ref_w1_kid(exp_type);
    if (!gpu_nc_launch(g, kw1, (unsigned)((n_ff_e + 31) / 32), (unsigned)n_tasks, 1, 256, 1, 1, 0, sid, ah1))
        return false;
    bool q_ok = rt->fast_cuda
        ? gpu_nc_launch(g, GPU_NC_K_QUANT_Q8_FAST, (unsigned)((qblks + 7) / 8), 1, 1, 256, 1, 1, 0, sid, ahq)
        : gpu_nc_launch(g, GPU_NC_K_QUANT_Q8,      (unsigned)((qblks + 63) / 64), 1, 1, 64, 1, 1, 0, sid, ahq);
    return q_ok &&
           gpu_nc_launch(g, kw2, (unsigned)((lat + 31) / 32), (unsigned)n_tasks, 1, 256, 1, 1, 0, sid, ah2);
}

static bool nc_launch_hot_bank_cuda(nc_rt *rt, int exp_type, uint64_t d_w1, uint64_t d_w2,
                                    uint64_t d_tasks, uint64_t d_tiles,
                                    uint64_t d_h, uint64_t d_hq,
                                    int n_tasks, int n_tiles, int tc_mode,
                                    int lat, int n_ff_e, int K_u) {
    return nc_launch_hot_bank_cuda_stream(rt, exp_type, d_w1, d_w2, d_tasks, d_tiles,
                                          d_h, d_hq, n_tasks, n_tiles, tc_mode,
                                          lat, n_ff_e, K_u, 0);
}

static bool nc_gpu_hc_write(nc_rt *rt, uint64_t d_H, uint64_t d_delta,
                            const nc_wt *hc_mix, const nc_wt *hc_write, int D, int T) {
    uint64_t dm = hc_mix->dptr, dw = hc_write->dptr;
    int total = T * D;
    void *args[] = { &d_H, &d_delta, &dm, &dw, &D, &T };
    return gpu_nc_launch(rt->gpu, GPU_NC_K_HC_WRITE, (unsigned)((total + 255) / 256), 1, 1, 256, 1, 1, 0, 0, args);
}

// the adapter's pairs on the device for the model's adapter identity: dropped and uploaded again when it changes (a new
// adapter, a per-request one, a release); the scale is read from the host table at each delta (a bypass parks it)
static void nc_dev_lora_drop(nc_rt *rt) {
    for (int l = 0; l < NEMOCHONK_MAX_BLOCKS; l++)
        for (int sl = 0; sl < LW_SLOTS; sl++) {
            if (rt->lp[l][sl].dA) gpu_nc_free_ptr(rt->gpu, rt->lp[l][sl].dA);
            if (rt->lp[l][sl].dB) gpu_nc_free_ptr(rt->gpu, rt->lp[l][sl].dB);
            rt->lp[l][sl].dA = rt->lp[l][sl].dB = 0;
        }
    if (rt->d_lora_t) gpu_nc_free_ptr(rt->gpu, rt->d_lora_t);
    rt->d_lora_t = 0;
    rt->lp_valid = false;
    rt->lp_pairs = 0;
    rt->lp_bytes = 0;
}

static bool nc_dev_lora_sync(nc_rt *rt, model_t *m) {
    if (!m->lora) {
        if (rt->lp_valid) nc_dev_lora_drop(rt);
        return true;
    }
    if (rt->lp_valid && rt->lp_id == m->lora_id) return true;
    nc_dev_lora_drop(rt);
    int rmax = 0;
    for (int l = 0; l < rt->s.n_trunk; l++)
        for (int sl = 0; sl < LW_SLOTS; sl++) {
            const float *a = NULL, *b = NULL;
            int r = 0, n_in = 0, n_out = 0;
            float sc = 0.0f;
            if (!model_lora_slot(m, l, sl, &a, &b, &r, &sc, &n_in, &n_out)) continue;
            const size_t ab = sizeof(float) * (size_t)r * (size_t)n_in, bb = sizeof(float) * (size_t)n_out * (size_t)r;
            if (!gpu_nc_alloc(rt->gpu, &rt->lp[l][sl].dA, ab) || !gpu_nc_htod(rt->gpu, rt->lp[l][sl].dA, a, ab) ||
                !gpu_nc_alloc(rt->gpu, &rt->lp[l][sl].dB, bb) || !gpu_nc_htod(rt->gpu, rt->lp[l][sl].dB, b, bb)) {
                fprintf(stderr, "nemochonk: the adapter's pairs could not be placed on the device\n");
                nc_dev_lora_drop(rt);
                return false;
            }
            rt->lp_pairs++;
            rt->lp_bytes += ab + bb;
            if (r > rmax) rmax = r;
        }
    if (rmax > 0) {
        const size_t tb = sizeof(float) * (size_t)rt->max_chunk * (size_t)rmax;
        if (!gpu_nc_alloc(rt->gpu, &rt->d_lora_t, tb)) { nc_dev_lora_drop(rt); return false; }
        rt->lp_bytes += tb;
    }
    rt->lp_id = m->lora_id;
    rt->lp_valid = true;
    return true;
}

// block b's slot on the device route: its delta onto d_y (gpu_nc_lora_apply), counted; nothing without an adapter there
static bool nc_dev_lora(nc_rt *rt, int b, int slot, uint64_t d_x, uint64_t d_y, int n_in, int n_out, int T) {
    model_t *m = rt->fw_m;
    if (!m || !m->lora) return true;
    const float *a = NULL, *bm = NULL;
    int r = 0, ni = 0, no = 0;
    float sc = 0.0f;
    if (!model_lora_slot(m, b, slot, &a, &bm, &r, &sc, &ni, &no)) return true;
    if (!rt->lp[b][slot].dA || ni != n_in || no != n_out) {
        fprintf(stderr, "nemochonk: block %d's adapter pair is not on the device\n", b);
        return false;
    }
    if (!gpu_nc_lora_apply(rt->gpu, d_x, d_y, rt->lp[b][slot].dA, rt->lp[b][slot].dB, rt->d_lora_t, r, n_in, n_out, T,
                           sc))
        return false;
    rt->n_lora_dev++;
    return true;
}
#define NC_DLORA(b, slot, dX, dY, n_in, n_out, T) nc_dev_lora(rt, (b), (slot), (dX), (dY), (n_in), (n_out), (T))

static bool nc_gpu_run_mixer(nc_rt *rt, const nc_block *blk, int pos, int T) {
    const int bix = (int)(blk - rt->blks);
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

        bool q8_x = (blk->attn_q.t->type == T_Q8_0);
        if (!nc_gpu_matvec_ex(rt, &blk->attn_q,    rt->d_x, rt->d_q,     D, qdim,  T, false) ||
            !nc_gpu_matvec_ex(rt, &blk->attn_k,    rt->d_x, rt->d_k,     D, kdim,  T, q8_x) ||
            !nc_gpu_matvec_ex(rt, &blk->attn_v,    rt->d_x, rt->d_v,     D, vdim,  T, q8_x) ||
            !nc_gpu_matvec_ex(rt, &blk->attn_gate, rt->d_x, rt->d_gate,  D, gdim,  T, q8_x) ||
            !nc_gpu_matvec_ex(rt, &blk->ssm_alpha, rt->d_x, rt->d_alpha, D, H_g,   T, q8_x) ||
            !nc_gpu_matvec_ex(rt, &blk->ssm_beta,  rt->d_x, rt->d_beta,  D, 3*H_g, T, q8_x) ||
            !NC_DLORA(bix, LW_Q,     rt->d_x, rt->d_q,     D, qdim,  T) ||
            !NC_DLORA(bix, LW_K,     rt->d_x, rt->d_k,     D, kdim,  T) ||
            !NC_DLORA(bix, LW_V,     rt->d_x, rt->d_v,     D, vdim,  T) ||
            !NC_DLORA(bix, LW_ZGATE, rt->d_x, rt->d_gate,  D, gdim,  T) ||
            !NC_DLORA(bix, LW_ALPHA, rt->d_x, rt->d_alpha, D, H_g,   T) ||
            !NC_DLORA(bix, LW_BETA,  rt->d_x, rt->d_beta,  D, 3*H_g, T))
            return false;

        uint64_t d_conv_w = blk->ssm_conv1d.dptr;
        uint64_t d_conv_s = rt->d_gdp_conv_base + (uint64_t)((size_t)blk->gdp_idx * rt->gdp_conv_layer_bytes);
        uint64_t sstride  = (uint64_t)rt->gdp_slot_bytes;
        int sl_in         = rt->gdp_live_slot;
        int vring         = rt->in_verify ? 1 : 0;
        void *ac[] = { &rt->d_q, &rt->d_k, &rt->d_v, &d_conv_w, &d_conv_s,
                       &sstride, &sl_in, &vring, &rt->d_conv_out,
                       &qdim, &kdim, &vdim, &T, &rst };
        int k_conv = rt->fast_cuda ? GPU_NC_K_GDP_CONV_FAST : GPU_NC_K_GDP_CONV;
        if (!gpu_nc_launch(rt->gpu, k_conv, (unsigned)((cdim + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ac))
            return false;

        uint64_t d_a  = blk->ssm_a.dptr;
        uint64_t d_dt = blk->ssm_dt.dptr;
        void *ap[] = { &rt->d_conv_out, &rt->d_alpha, &rt->d_beta, &d_a, &d_dt,
                       &rt->d_qn, &rt->d_kn, &rt->d_vn, &rt->d_dec, &rt->d_bet,
                       &H_g, &K_g, &V_g, &T };
        int k_prep = rt->fast_cuda ? GPU_NC_K_GDP_PREP_FAST : GPU_NC_K_GDP_PREP;
        if (!gpu_nc_launch(rt->gpu, k_prep, (unsigned)H_g, (unsigned)T, 1, 32, 1, 1, 0, 0, ap))
            return false;

        uint64_t d_on = blk->ssm_norm.dptr;
        uint64_t d_S  = rt->d_gdp_s_base + (uint64_t)((size_t)blk->gdp_idx * rt->gdp_s_layer_bytes);
        float eps = sh->rms_eps;
        void *ar[] = { &rt->d_qn, &rt->d_kn, &rt->d_vn, &rt->d_dec, &rt->d_bet,
                       &rt->d_gate, &d_on, &d_S, &sstride, &sl_in, &vring,
                       &rt->d_ff_mid, &eps, &H_g, &K_g, &V_g, &T, &rst };
        int k_rec = (rt->fast_cuda && K_g <= 128 && V_g <= 64) ? GPU_NC_K_GDP_RECUR_FAST : GPU_NC_K_GDP_RECUR;
        if (!gpu_nc_launch(rt->gpu, k_rec, (unsigned)H_g, 1, 1, 32, 8, 1, 0, 0, ar))
            return false;

        if (!nc_gpu_matvec(rt, &blk->attn_output, rt->d_ff_mid, rt->d_delta, gdim, D, T) ||
            !NC_DLORA(bix, LW_O, rt->d_ff_mid, rt->d_delta, gdim, D, T))
            return false;
    } else {
        int nh = sh->n_head;
        int hd = sh->head_dim;
        int qdim = nh * hd;
        int ih = sh->idx_heads;
        int id = sh->idx_dim;
        int itop = sh->idx_topk;
        float ln_eps = sh->ln_eps;
        int k_ln = rt->fast_cuda ? GPU_NC_K_LAYERNORM_FAST : GPU_NC_K_LAYERNORM;
        bool q8_x = (blk->attn_q.t->type == T_Q8_0);

        if (!nc_gpu_matvec_ex(rt, &blk->attn_q, rt->d_x, rt->d_q, D, qdim, T, false) ||
            !nc_gpu_matvec_ex(rt, &blk->attn_k, rt->d_x, rt->d_k, D, hd,   T, q8_x) ||
            !nc_gpu_matvec_ex(rt, &blk->attn_v, rt->d_x, rt->d_v, D, hd,   T, q8_x) ||
            !NC_DLORA(bix, LW_Q, rt->d_x, rt->d_q, D, qdim, T) ||
            !NC_DLORA(bix, LW_K, rt->d_x, rt->d_k, D, hd,   T) ||
            !NC_DLORA(bix, LW_V, rt->d_x, rt->d_v, D, hd,   T) ||
            !nc_gpu_matvec_ex(rt, &blk->idx_wk, rt->d_x, rt->d_idx_k_raw, D, id, T, q8_x && !rt->lp_valid))
            return false;

        uint64_t dikw = blk->idx_k_norm_w.dptr, dikb = blk->idx_k_norm_b.dptr;
        void *akln[] = { &rt->d_idx_k_raw, &dikw, &dikb, &rt->d_idx_k_ln, &ln_eps, &id, &T };
        if (!gpu_nc_launch(rt->gpu, k_ln, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, akln))
            return false;

        size_t mi = (size_t)blk->mqa_idx;
        uint64_t dik_fp8 = rt->d_idx_k_fp8_base   + (uint64_t)(mi * rt->idx_k_fp8_layer_bytes);
        uint64_t dik_sc  = rt->d_idx_k_scale_base + (uint64_t)(mi * rt->idx_k_scale_layer_bytes);
        uint64_t dk_fp8  = 0, dv_fp8 = 0, dkv_sc = 0;

#ifdef RUNNER_GPU_CUDA
        if (rt->mqa_paged) {
            if (rt->mqa_hot_on) {
                if (pos == 0 && bix == 0 && !nc_mqa_hot_reset_cuda(rt))
                    return false;
                uint64_t d_pl = rt->d_mqa_hot_place + (uint64_t)(mi * (size_t)rt->n_ctx * sizeof(int32_t));
                uint64_t d_ow = rt->d_mqa_hot_owner + (uint64_t)(mi * (size_t)rt->mqa_hot_cap * sizeof(int32_t));
                uint64_t d_us = rt->d_mqa_hot_used  + (uint64_t)(mi * (size_t)rt->mqa_hot_cap * sizeof(int32_t));
                void *afg[] = { &d_pl, &d_ow, &d_us, &pos, &T, &rt->n_ctx, &rt->mqa_hot_cap };
                if (!gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_CELL_FORGET,
                                   (unsigned)((T + 63) / 64), 1, 1, 64, 1, 1, 0, 0, afg))
                    return false;
            }
            uint64_t p_layer_off = (uint64_t)(mi * (size_t)rt->mqa_layer_chunk_b);
            void *asp[] = { &rt->d_k, &rt->d_v, &rt->d_idx_k_ln,
                            &rt->d_kv_chunks, &p_layer_off,
                            &rt->mqa_k_chunk_layer_b, &rt->mqa_v_chunk_layer_b,
                            &dik_fp8, &dik_sc,
                            &hd, &id, &rt->mqa_chunk_shift, &pos, &T };
            if (!gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_STORE_FP8_PAGED, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, asp))
                return false;
        } else
#endif
        {
            dk_fp8 = rt->d_mqa_k_fp8_base  + (uint64_t)(mi * rt->mqa_k_fp8_layer_bytes);
            dv_fp8 = rt->d_mqa_v_fp8_base  + (uint64_t)(mi * rt->mqa_v_fp8_layer_bytes);
            dkv_sc = rt->d_mqa_scales_base + (uint64_t)(mi * rt->mqa_scales_layer_bytes);
            void *as[] = { &rt->d_k, &rt->d_v, &rt->d_idx_k_ln,
                           &dk_fp8, &dv_fp8, &dkv_sc, &dik_fp8, &dik_sc,
                           &hd, &id, &pos, &T };
            if (!gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_STORE_FP8, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, as))
                return false;
        }

        // Stage 1 DSA Indexer runs only for rows whose visible history exceeds idx_topk
        int t_sp0 = (pos + 1 > itop) ? 0 : (itop - pos);
        if (t_sp0 < T) {
            int n_q = T - t_sp0;
            uint64_t dx_sp = rt->d_x + (uint64_t)((size_t)t_sp0 * (size_t)D * sizeof(float));
            uint64_t diqw = blk->idx_q_norm_w.dptr, diqb = blk->idx_q_norm_b.dptr;
            void *aqln[] = { &dx_sp, &diqw, &diqb, &rt->d_idx_u_ln, &ln_eps, &D, &n_q };
            if (!gpu_nc_launch(rt->gpu, k_ln, (unsigned)n_q, 1, 1, 256, 1, 1, 0, 0, aqln) ||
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
#ifdef RUNNER_GPU_CUDA
        if (rt->mqa_paged) {
            uint64_t p_layer_off = (uint64_t)(mi * (size_t)rt->mqa_layer_chunk_b);
            if (rt->mqa_hot_on && !rt->tap_on && T <= 4 && t_sp0 < T &&
                rt->kv_vram_chunks < rt->kv_mapped_chunks) {
                int cap = rt->mqa_hot_cap;
                const int n_sp_keys = (T - t_sp0) * itop;
                uint64_t d_hk = rt->d_mqa_hot_k     + (uint64_t)(mi * (size_t)cap * (size_t)hd);
                uint64_t d_hv = rt->d_mqa_hot_v     + (uint64_t)(mi * (size_t)cap * (size_t)hd);
                uint64_t d_hs = rt->d_mqa_hot_sc    + (uint64_t)(mi * (size_t)cap * 4u * sizeof(float));
                uint64_t d_pl = rt->d_mqa_hot_place + (uint64_t)(mi * (size_t)rt->n_ctx * sizeof(int32_t));
                uint64_t d_ow = rt->d_mqa_hot_owner + (uint64_t)(mi * (size_t)cap * sizeof(int32_t));
                uint64_t d_us = rt->d_mqa_hot_used  + (uint64_t)(mi * (size_t)cap * sizeof(int32_t));
                uint64_t d_mt = rt->d_mqa_hot_meta  + (uint64_t)(mi * 4u * sizeof(int32_t));
                void *amk[] = { &rt->d_sel_keys, &rt->d_kv_chunk_in_vram,
                                &t_sp0, &T, &itop, &rt->mqa_chunk_shift, &rt->n_ctx,
                                &d_pl, &d_us, &d_mt, &rt->d_mqa_hot_miss, &cap };
                void *arm[] = { &d_us, &d_mt, &rt->d_mqa_hot_room, &cap };
                void *afl[] = { &d_hk, &d_hv, &d_hs, &rt->d_kv_chunks, &p_layer_off,
                                &rt->mqa_k_chunk_layer_b, &rt->mqa_v_chunk_layer_b,
                                &hd, &rt->mqa_chunk_shift, &rt->n_ctx, &cap,
                                &d_pl, &d_ow, &d_us, &d_mt,
                                &rt->d_mqa_hot_room, &rt->d_mqa_hot_miss };
                void *asw[] = { &rt->d_sel_keys, &d_pl, &t_sp0, &T, &itop, &rt->n_ctx };
                void *anx[] = { &d_us, &d_mt, &cap };
                void *amph[] = { &rt->d_q, &rt->d_kv_chunks, &p_layer_off,
                                 &rt->mqa_k_chunk_layer_b, &rt->mqa_v_chunk_layer_b,
                                 &d_hk, &d_hv, &d_hs, &rt->d_sel_keys, &rt->d_ff_mid,
                                 &nh, &hd, &itop, &rt->mqa_chunk_shift, &rt->n_ctx, &pos, &T };
                unsigned fill_grid = (unsigned)(cap < 64 ? cap : 64);
                int k_mqaph = rt->fast_cuda ? GPU_NC_K_MQA_SPARSE_FAST_PAGED_HOT
                                            : GPU_NC_K_MQA_SPARSE_PAGED_HOT;
                if (!gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_CELL_MARK,
                                   (unsigned)((n_sp_keys + 255) / 256), 1, 1, 256, 1, 1, 0, 0, amk) ||
                    !gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_CELL_ROOM,
                                   (unsigned)((cap + 255) / 256), 1, 1, 256, 1, 1, 0, 0, arm) ||
                    !gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_CELL_FILL,
                                   fill_grid, 1, 1, 256, 1, 1, 0, 0, afl) ||
                    !gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_CELL_SWAP,
                                   (unsigned)((n_sp_keys + 255) / 256), 1, 1, 256, 1, 1, 0, 0, asw) ||
                    !gpu_nc_launch(rt->gpu, GPU_NC_K_MQA_CELL_NEXT,
                                   (unsigned)((cap + 255) / 256), 1, 1, 256, 1, 1, 0, 0, anx) ||
                    !gpu_nc_launch(rt->gpu, k_mqaph, (unsigned)nh, (unsigned)T, 1, 256, 1, 1, smem_b, 0, amph))
                    return false;
            } else {
                void *amp[] = { &rt->d_q, &rt->d_kv_chunks, &p_layer_off,
                                &rt->mqa_k_chunk_layer_b, &rt->mqa_v_chunk_layer_b,
                                &rt->d_sel_keys, &rt->d_ff_mid,
                                &nh, &hd, &itop, &rt->mqa_chunk_shift, &pos, &T };
                int k_mqap = rt->fast_cuda ? GPU_NC_K_MQA_SPARSE_FAST_PAGED : GPU_NC_K_MQA_SPARSE_PAGED;
                if (!gpu_nc_launch(rt->gpu, k_mqap, (unsigned)nh, (unsigned)T, 1, 256, 1, 1, smem_b, 0, amp))
                    return false;
            }
        } else
#endif
        {
            void *am[] = { &rt->d_q, &dk_fp8, &dv_fp8, &dkv_sc, &rt->d_sel_keys, &rt->d_ff_mid,
                           &nh, &hd, &itop, &pos, &T };
            int k_mqa = rt->fast_cuda ? GPU_NC_K_MQA_SPARSE_FAST : GPU_NC_K_MQA_SPARSE;
            if (!gpu_nc_launch(rt->gpu, k_mqa, (unsigned)nh, (unsigned)T, 1, 256, 1, 1, smem_b, 0, am))
                return false;
        }

        if (!nc_gpu_matvec(rt, &blk->attn_output, rt->d_ff_mid, rt->d_delta, qdim, D, T) ||
            !NC_DLORA(bix, LW_O, rt->d_ff_mid, rt->d_delta, qdim, D, T))
            return false;
    }

    return nc_gpu_hc_write(rt, rt->d_H, rt->d_delta, &blk->hc_attn_mix, &blk->hc_attn_write, D, T);
}

static bool nc_forward_chunk_cuda_body(nc_rt *rt, model_t *m, const int32_t *tokens,
                                       int T, int pos, int chunk_row_off,
                                       bool want_logits, bool keep_all,
                                       float *logits_dst
#ifdef RUNNER_GPU_CUDA
                                       , int snap_extra_hot,
                                       nc_prom_cand *prom_cands, int *n_prom_out
#endif
                                       ) {
    const nemochonk_shape *sh = &rt->s;
    int D = sh->n_embd;
    gpu_nc *g = rt->gpu;

    rt->fw_m = m;
    if (!nc_dev_lora_sync(rt, m)) return false;
    if (!gpu_nc_htod_async(g, rt->d_toks, tokens, sizeof(int32_t) * (size_t)T, 0))
        return false;

    uint64_t d_emb = rt->tok_embd.dptr;
    int emb_type = rt->tok_embd.t->type;
    void *ae[] = { &rt->d_toks, &d_emb, &emb_type, &rt->d_H, &D, &T };
    if (!gpu_nc_launch(g, GPU_NC_K_EMBED, (unsigned)((D + 255) / 256), (unsigned)T, 1, 256, 1, 1, 0, 0, ae))
        return false;

    if (m->mm_turn) {
        bool any_mm = false;
        for (int t = 0; t < T; t++)
            if (runner_mm_emb_at(m->mm_turn, pos + t) != NULL) { any_mm = true; break; }
        if (any_mm) {
            if (!gpu_nc_sync_stream(g, 0)) return false;
            float *tmp3 = malloc(3u * (size_t)D * sizeof(float));
            if (!tmp3) return false;
            for (int t = 0; t < T; t++) {
                const float *mm_e = runner_mm_emb_at(m->mm_turn, pos + t);
                if (!mm_e) continue;
                memcpy(tmp3,         mm_e, (size_t)D * sizeof(float));
                memcpy(tmp3 + D,     mm_e, (size_t)D * sizeof(float));
                memcpy(tmp3 + 2 * D, mm_e, (size_t)D * sizeof(float));
                if (!gpu_nc_htod_async(g, rt->d_H + (uint64_t)((size_t)t * 3u * (size_t)D * sizeof(float)),
                                       tmp3, 3u * (size_t)D * sizeof(float), 0)) {
                    free(tmp3);
                    return false;
                }
            }
            bool sok = gpu_nc_sync_stream(g, 0);
            free(tmp3);
            if (!sok) return false;
        }
    }

    nc_warm_pick *warm_picks = (nc_warm_pick *)rt->warm_picks_buf;
    nc_warm_group warm_groups[NEMOCHONK_MAX_EXPERTS];

    for (int b = 0; b < sh->n_trunk; b++) {
        const nc_block *blk = &rt->blks[b];

        if (blk->ffn != 'E') {
            if (!nc_gpu_run_mixer(rt, blk, pos, T)) return false;
            if (blk->ffn == '-') {
                int n_ff = sh->n_ff_dense;
                int tot_ff = T * n_ff;
                int k_cr = rt->fast_cuda ? GPU_NC_K_CRELU2_FAST : GPU_NC_K_CRELU2;
                if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_ffn_read, &blk->ffn_norm, rt->d_x, D, T) ||
                    !nc_gpu_matvec(rt, &blk->ffn_up, rt->d_x, rt->d_ff_mid, D, n_ff, T) ||
                    !NC_DLORA(b, LW_UP, rt->d_x, rt->d_ff_mid, D, n_ff, T))
                    return false;
                void *aa[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_ff };
                if (!gpu_nc_launch(g, k_cr, (unsigned)((tot_ff + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aa) ||
                    !nc_gpu_matvec(rt, &blk->ffn_down, rt->d_ff_mid, rt->d_delta, n_ff, D, T) ||
                    !NC_DLORA(b, LW_DOWN, rt->d_ff_mid, rt->d_delta, n_ff, D, T) ||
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
        bool extra_ok = nc_extra_hot_route_ok(rt);
#ifdef RUNNER_GPU_CUDA
        int ex = extra_ok ? snap_extra_hot : 0;
#else
        int ex = extra_ok ? blk->n_extra_hot : 0;
#endif
        int total_picks = T * K_u;
        size_t zq_bytes = sizeof(nc_q8_block) * (size_t)T * (size_t)(lat >> 5);

        if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_moe_read, &blk->ffn_pre_exp_norm, rt->d_short, D, T) ||
            !nc_gpu_matvec_ex(rt, &blk->ffn_gate_inp, rt->d_short, rt->d_moe_logits, D, E, T, false) ||
            !nc_gpu_matvec_ex(rt, &blk->ffn_latent_down, rt->d_short, rt->d_moe_z, D, lat, T,
                              blk->ffn_gate_inp.t->type == T_Q8_0))
            return false;

        uint64_t d_rb = blk->exp_probs_b.dptr;
        uint64_t d_pm = blk->d_perm;
        float rscale = sh->routed_scale;
        void *ar[] = { &rt->d_moe_logits, &d_rb, &d_pm, &rt->d_moe_z,
                       &rt->d_moe_slots, &rt->d_moe_weights, &rt->d_moe_zq,
                       &rscale, &E, &K_u, &lat, &T };
        int k_rt = (rt->fast_cuda && E <= 512 && K_u <= 32) ? GPU_NC_K_MOE_ROUTE_FAST : GPU_NC_K_MOE_ROUTE;
        if (!gpu_nc_launch(g, k_rt, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, ar))
            return false;

        int hot_et  = sh->hot_exp_type[b] ? (int)sh->hot_exp_type[b] : T_MXFP4;
        int warm_et = sh->warm_exp_type[b] ? (int)sh->warm_exp_type[b] : hot_et;

        if (!rt->expert_hist && rt->fast_cuda && eh == E && E <= 512 && rt->pcie_frac <= 0.0f) {
            int max_active_e = E < total_picks ? E : total_picks;
            int max_tiles = (total_picks + 15 * max_active_e) / 16;
            bool dim_ok = (hot_et == T_MXFP4) ? ((lat & 63) == 0 && (n_ff_e & 63) == 0)
                                              : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
            int tc_mode = (T >= 64 && dim_ok && max_tiles > 0 &&
                           (size_t)max_tiles * sizeof(nc_hot_tile_host) <= rt->moe_logits_cap_bytes) ? 1 : 0;
#ifdef RUNNER_GPU_CUDA
            bool exact_dim = (hot_et == T_MXFP4) ? ((lat & 31) == 0 && (n_ff_e & 31) == 0)
                                                 : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
            if (tc_mode == 0 && T >= 2 && exact_dim && max_tiles > 0 &&
                (size_t)max_tiles * sizeof(nc_hot_tile_host) <= rt->moe_logits_cap_bytes)
                tc_mode = 2;
#endif
            int tile_arg = tc_mode ? max_tiles : 0;
            void *atd[] = { &rt->d_moe_slots, &rt->d_hot_tasks, &rt->d_moe_logits, &E, &K_u, &T, &tile_arg };
            if (!gpu_nc_launch(g, GPU_NC_K_MOE_TILE_DEV, 1, 1, 1, 256, 1, 1, 0, 0, atd))
                return false;
            if (!nc_gpu_run_mixer(rt, blk, pos, T))
                return false;
            int tot_sh = T * n_ff_e;
            if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_ffn_read, &blk->ffn_norm, rt->d_x, D, T) ||
                !nc_gpu_matvec(rt, &blk->ffn_up_shexp, rt->d_x, rt->d_ff_mid, D, n_ff_e, T) ||
                !NC_DLORA(b, LW_UP, rt->d_x, rt->d_ff_mid, D, n_ff_e, T))
                return false;
            void *ash[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_sh };
            if (!gpu_nc_launch(g, GPU_NC_K_CRELU2_FAST, (unsigned)((tot_sh + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ash) ||
                !nc_gpu_matvec(rt, &blk->ffn_down_shexp, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T) ||
                !NC_DLORA(b, LW_DOWN, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T))
                return false;
            if (!nc_launch_hot_bank_cuda(rt, hot_et, blk->d_w1_hot, blk->d_w2_hot,
                                         rt->d_hot_tasks, rt->d_moe_logits,
                                         rt->d_hot_h, rt->d_hot_hq,
                                         total_picks, max_tiles, tc_mode, lat, n_ff_e, K_u))
                return false;
        } else {
        const bool async2 = extra_ok && rt->fast_cuda && !rt->tap_on && gpu_nc_has_async_streams(g);
        if (async2) {
            // Overlap router/zq DtoH on stream 1 with mixer + shared expert on stream 0!
            if (!gpu_nc_record_event(g, 0, 0) ||
                !gpu_nc_stream_wait_event(g, 1, 0) ||
                !gpu_nc_dtoh_async(g, rt->h_slots, rt->d_moe_slots, sizeof(uint16_t) * (size_t)total_picks, 1) ||
                ((eh < E) && !gpu_nc_dtoh_async(g, rt->h_zq, rt->d_moe_zq, zq_bytes, 1)))
                return false;

            if (!nc_gpu_run_mixer(rt, blk, pos, T))
                return false;
            int tot_sh = T * n_ff_e;
            if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_ffn_read, &blk->ffn_norm, rt->d_x, D, T) ||
                !nc_gpu_matvec(rt, &blk->ffn_up_shexp, rt->d_x, rt->d_ff_mid, D, n_ff_e, T) ||
                !NC_DLORA(b, LW_UP, rt->d_x, rt->d_ff_mid, D, n_ff_e, T))
                return false;
            void *ash[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_sh };
            int k_crelu = rt->fast_cuda ? GPU_NC_K_CRELU2_FAST : GPU_NC_K_CRELU2;
            if (!gpu_nc_launch(g, k_crelu, (unsigned)((tot_sh + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ash) ||
                !nc_gpu_matvec(rt, &blk->ffn_down_shexp, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T) ||
                !NC_DLORA(b, LW_DOWN, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T))
                return false;

            if (!gpu_nc_sync_stream(g, 1))
                return false;
        } else {
            if (!gpu_nc_sync_stream(g, 0) ||
                !gpu_nc_dtoh(g, rt->h_slots, rt->d_moe_slots, sizeof(uint16_t) * (size_t)total_picks) ||
                ((eh < E) && !gpu_nc_dtoh(g, rt->h_zq, rt->d_moe_zq, zq_bytes)))
                return false;
        }
        if (rt->expert_hist && b < NEMOCHONK_MAX_BLOCKS) {
            uint16_t inv_p[NEMOCHONK_MAX_EXPERTS];
            const uint16_t *pm = sh->perm + (size_t)b * (size_t)E;
            for (int e = 0; e < E; e++) {
                uint16_t sl = sh->has_perm ? pm[e] : (uint16_t)e;
                if (sl < (uint16_t)E) inv_p[sl] = (uint16_t)e;
            }
            uint64_t *bh = rt->expert_hist + (size_t)b * NEMOCHONK_MAX_EXPERTS;
            for (int i = 0; i < total_picks; i++) {
                uint16_t sl = rt->h_slots[i];
                if (sl < (uint16_t)E) bh[inv_p[sl]]++;
            }
        }

        if (extra_ok) {
            int n_hot0 = 0, n_hot1 = 0, n_warm_picks = 0;
#ifdef RUNNER_GPU_CUDA
            nc_warm_pool *wp = rt->wpool;
            int mi = blk->moe_idx;
            bool single_dyn = wp && wp->dynamic_ok && !rt->expert_hist &&
                              atomic_load(&wp->refs) == 1 && mi >= 0 && mi < wp->n_moe_blocks;
#endif
            for (int t = 0; t < T; t++) {
                for (int k = 0; k < K_u; k++) {
                    int sl = (int)rt->h_slots[t * K_u + k];
                    if (sl < eh) {
                        rt->h_extra_tasks[n_hot0++] = (nc_hot_task){ t, k, sl, 0 };
                    } else {
                        int extra_r = -1;
#ifdef RUNNER_GPU_CUDA
                        if (wp && ex > 0 && mi >= 0 && mi < wp->n_moe_blocks &&
                            sl >= 0 && sl < NEMOCHONK_MAX_EXPERTS) {
                            int16_t mapped = wp->exp_to_slot[mi][sl];
                            if (mapped >= 0 && (int)mapped < ex) extra_r = (int)mapped;
                        } else
#endif
                        if (sl < eh + ex) {
                            extra_r = sl - eh;
                        }
                        if (extra_r >= 0) {
                            rt->h_hot_tasks[n_hot1++] = (nc_hot_task){ t, k, extra_r, 0 };
#ifdef RUNNER_GPU_CUDA
                            if (wp) {
                                atomic_fetch_add_explicit(&wp->warm_hits, 1, memory_order_relaxed);
                                if (single_dyn && wp->slot_clock[mi][extra_r] < 7)
                                    wp->slot_clock[mi][extra_r]++;
                            }
#endif
                        } else {
                            warm_picks[n_warm_picks++] = (nc_warm_pick){ sl, t, k };
#ifdef RUNNER_GPU_CUDA
                            if (wp) {
                                atomic_fetch_add_explicit(&wp->warm_misses, 1, memory_order_relaxed);
                                uint16_t prom_thresh = (sh->n_expert > 256) ? ((ex < 16) ? 6 : 10) : 3;
                                int prom_cap = (T <= 4 && sh->n_expert > 256) ? 2 : 4;
                                if (single_dyn && ex >= 1 && sl >= eh && sl < NEMOCHONK_MAX_EXPERTS) {
                                    if (wp->miss_hits[mi][sl] < 65535) wp->miss_hits[mi][sl]++;
                                    if (wp->miss_hits[mi][sl] >= prom_thresh && prom_cands && n_prom_out) {
                                        int min_clk = 7;
                                        for (int vi = 0; vi < ex; vi++) {
                                            if ((int)wp->slot_clock[mi][vi] < min_clk)
                                                min_clk = (int)wp->slot_clock[mi][vi];
                                            if (min_clk == 0) break;
                                        }
                                        int32_t cscore = (int32_t)wp->miss_hits[mi][sl] - 4 * min_clk;
                                        int dup_idx = -1;
                                        for (int pi = 0; pi < *n_prom_out; pi++) {
                                            if (prom_cands[pi].mi == mi && prom_cands[pi].sl == sl) {
                                                dup_idx = pi;
                                                break;
                                            }
                                        }
                                        if (dup_idx >= 0) {
                                            if (cscore > prom_cands[dup_idx].score)
                                                prom_cands[dup_idx].score = cscore;
                                        } else if (*n_prom_out < prom_cap) {
                                            prom_cands[(*n_prom_out)++] = (nc_prom_cand){
                                                (int16_t)b, (int16_t)mi, (int16_t)sl, 0, cscore
                                            };
                                        } else {
                                            int worst = 0;
                                            for (int pi = 1; pi < *n_prom_out; pi++)
                                                if (prom_cands[pi].score < prom_cands[worst].score)
                                                    worst = pi;
                                            if (cscore > prom_cands[worst].score) {
                                                prom_cands[worst] = (nc_prom_cand){
                                                    (int16_t)b, (int16_t)mi, (int16_t)sl, 0, cscore
                                                };
                                            }
                                        }
                                        // Keep prom_cands sorted descending by score
                                        for (int pi = 1; pi < *n_prom_out; pi++) {
                                            nc_prom_cand cur = prom_cands[pi];
                                            int pj = pi - 1;
                                            while (pj >= 0 && prom_cands[pj].score < cur.score) {
                                                prom_cands[pj + 1] = prom_cands[pj];
                                                pj--;
                                            }
                                            prom_cands[pj + 1] = cur;
                                        }
                                    }
                                }
                            }
#endif
                        }
                    }
                }
            }

            // Sort primary & extra hot tasks by slot into h_hot_tasks[0 .. n_hot0 + n_hot1 - 1]
            if (n_hot1 > 0) {
                memmove(rt->h_extra_tasks + n_hot0, rt->h_hot_tasks, sizeof(nc_hot_task) * (size_t)n_hot1);
            }
            int n_tiles0 = nc_sort_and_tile_hot_tasks(rt->h_extra_tasks, rt->h_hot_tasks,
                                                      n_hot0, eh, rt->h_hot_tiles);
            nc_hot_tile_host *tiles1_dst = rt->h_hot_tiles ? (rt->h_hot_tiles + n_tiles0) : NULL;
            int n_tiles1 = nc_sort_and_tile_hot_tasks(rt->h_extra_tasks + n_hot0, rt->h_hot_tasks + n_hot0,
                                                      n_hot1, ex, tiles1_dst);
            if (n_hot1 > 0 && rt->warm_slot_mul > 1) {
                const int32_t smul32 = (int32_t)rt->warm_slot_mul;
                for (int i = 0; i < n_hot1; i++)
                    rt->h_hot_tasks[n_hot0 + i].slot *= smul32;
                if (tiles1_dst) {
                    for (int ti = 0; ti < n_tiles1; ti++)
                        rt->h_hot_tiles[n_tiles0 + ti].slot *= smul32;
                }
            }
            int n_hot_tot = n_hot0 + n_hot1;
            int n_tiles_tot = n_tiles0 + n_tiles1;
#ifdef RUNNER_GPU_METAL
            const int tc_min_t = 64;
#else
            const int tc_min_t = 16;
#endif
            bool tiles_fit = rt->h_hot_tiles &&
                             (size_t)n_tiles_tot * sizeof(nc_hot_tile_host) <= rt->moe_logits_cap_bytes;
            bool geom_tc = (rt->fast_cuda && T >= tc_min_t && (lat & 63) == 0 && (n_ff_e & 63) == 0 && tiles_fit);
            int tc0 = (geom_tc && (hot_et == T_MXFP4 || ((lat & 255) == 0 && (n_ff_e & 255) == 0)) &&
                       n_tiles0 > 0 && n_hot0 >= 2 * n_tiles0) ? 1 : 0;
#ifdef RUNNER_GPU_CUDA
            // For T = 2..15 (e.g. W = 4 MTP verify & draft) and for the elastic warm pool (wp != NULL
            // at all T >= 2), run the 8-warp split-K 0-ULP exact INT8 Tensor-Core team kernels
            // (TEAM_TC_W1Q8_EXACT / TEAM_TC_W2_EXACT), preserving bit-identity with W1Q8_FAST/CPU VNNI.
            int tc1 = (!wp && geom_tc && (warm_et == T_MXFP4 || ((lat & 255) == 0 && (n_ff_e & 255) == 0)) &&
                       n_tiles1 > 0 && n_hot1 >= 2 * n_tiles1) ? 1 : 0;
            if (rt->fast_cuda && T >= 2 && tiles_fit) {
                bool ex0 = (hot_et == T_MXFP4) ? ((lat & 31) == 0 && (n_ff_e & 31) == 0)
                                               : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
                bool ex1 = (warm_et == T_MXFP4) ? ((lat & 31) == 0 && (n_ff_e & 31) == 0)
                                                : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
                if (tc0 == 0 && ex0 && n_tiles0 > 0 && n_hot0 > n_tiles0) tc0 = 2;
                if (tc1 == 0 && ex1 && n_tiles1 > 0 && n_hot1 > n_tiles1) tc1 = 2;
            }
#else
            int tc1 = (geom_tc && (warm_et == T_MXFP4 || ((lat & 255) == 0 && (n_ff_e & 255) == 0)) &&
                       n_tiles1 > 0 && n_hot1 >= 2 * n_tiles1) ? 1 : 0;
#endif

            if (async2) {
                if (n_hot_tot > 0 &&
                    !gpu_nc_htod_async(g, rt->d_hot_tasks, rt->h_hot_tasks,
                                       sizeof(nc_hot_task) * (size_t)n_hot_tot, 1))
                    return false;
                if ((tc0 || tc1) &&
                    !gpu_nc_htod_async(g, rt->d_moe_logits, rt->h_hot_tiles,
                                       sizeof(nc_hot_tile_host) * (size_t)n_tiles_tot, 1))
                    return false;
                if ((n_hot_tot > 0 || tc0 || tc1) &&
                    (!gpu_nc_record_event(g, 1, 1) || !gpu_nc_stream_wait_event(g, 0, 1)))
                    return false;
            } else {
                if (n_hot_tot > 0 &&
                    !gpu_nc_htod_async(g, rt->d_hot_tasks, rt->h_hot_tasks,
                                       sizeof(nc_hot_task) * (size_t)n_hot_tot, 0))
                    return false;
                if ((tc0 || tc1) &&
                    !gpu_nc_htod_async(g, rt->d_moe_logits, rt->h_hot_tiles,
                                       sizeof(nc_hot_tile_host) * (size_t)n_tiles_tot, 0))
                    return false;

                // Queue mixer + shared expert + ALL GPU hot W1 & W2 onto stream 0 BEFORE starting CPU warm pool!
                if (!nc_gpu_run_mixer(rt, blk, pos, T))
                    return false;

                int tot_sh = T * n_ff_e;
                if (!nc_gpu_hc_read(rt, rt->d_H, &blk->hc_ffn_read, &blk->ffn_norm, rt->d_x, D, T) ||
                    !nc_gpu_matvec(rt, &blk->ffn_up_shexp, rt->d_x, rt->d_ff_mid, D, n_ff_e, T) ||
                    !NC_DLORA(b, LW_UP, rt->d_x, rt->d_ff_mid, D, n_ff_e, T))
                    return false;
                void *ash[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_sh };
                int k_crelu = rt->fast_cuda ? GPU_NC_K_CRELU2_FAST : GPU_NC_K_CRELU2;
                if (!gpu_nc_launch(g, k_crelu, (unsigned)((tot_sh + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ash) ||
                    !nc_gpu_matvec(rt, &blk->ffn_down_shexp, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T) ||
                    !NC_DLORA(b, LW_DOWN, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T))
                    return false;
            }

            if (!nc_launch_hot_bank_cuda(rt, hot_et, blk->d_w1_hot, blk->d_w2_hot,
                                         rt->d_hot_tasks, rt->d_moe_logits,
                                         rt->d_hot_h, rt->d_hot_hq,
                                         n_hot0, n_tiles0, tc0, lat, n_ff_e, K_u))
                return false;
            if (n_hot1 > 0) {
                uint64_t d_tk1 = rt->d_hot_tasks  + (uint64_t)((size_t)n_hot0 * sizeof(nc_hot_task));
                uint64_t d_tl1 = rt->d_moe_logits + (uint64_t)((size_t)n_tiles0 * sizeof(nc_hot_tile_host));
                uint64_t d_h1  = rt->d_hot_h      + (uint64_t)((size_t)n_hot0 * (size_t)n_ff_e * sizeof(float));
                uint64_t d_hq1 = rt->d_hot_hq     + (uint64_t)((size_t)n_hot0 * (size_t)(n_ff_e >> 5) * sizeof(nc_q8_block));
                if (!nc_launch_hot_bank_cuda(rt, warm_et, blk->d_w1_extra, blk->d_w2_extra,
                                             d_tk1, d_tl1, d_h1, d_hq1,
                                             n_hot1, n_tiles1, tc1, lat, n_ff_e, K_u))
                    return false;
            }

            if (n_warm_picks > 0) {
                if (T > 1) gpu_nc_submit(g);
                int n_groups = nc_build_warm_groups(warm_picks, n_warm_picks, warm_groups);
                size_t warm_b = (size_t)n_warm_picks * (size_t)lat * sizeof(float);
                bool can_compact = (total_picks <= 65535 && warm_b <= rt->hot_h_cap_bytes &&
                                    (size_t)n_warm_picks * sizeof(uint16_t) <= rt->moe_slots_cap_bytes);
                if (can_compact) {
                    int n_ws_grp = 0;
#ifdef RUNNER_GPU_CUDA
                    size_t w1b = (size_t)sh->n_ff_exp   * ggml_row_size(warm_et, sh->moe_latent);
                    size_t w2b = (size_t)sh->moe_latent * ggml_row_size(warm_et, sh->n_ff_exp);
                    if (rt->warm_share_frac > 0.0f && rt->d_ws_arena && async2 && !rt->tap_on &&
                        n_groups > 0 && w1b <= rt->w1_slice_bytes && w2b <= rt->w2_slice_bytes) {
                        n_ws_grp = (int)ceilf(rt->warm_share_frac * (float)n_groups);
                        if (n_ws_grp > NC_WARM_SHARE_SLOTS) n_ws_grp = NC_WARM_SHARE_SLOTS;
                        if (n_groups > 1 && n_ws_grp >= n_groups) n_ws_grp = n_groups - 1;
                        if (n_ws_grp > n_groups) n_ws_grp = n_groups;
                    }
                    if (n_ws_grp > 0) {
                        int n_ws_tasks = 0;
                        int n_ws_tiles = 0;
                        for (int s = 0; s < n_ws_grp; s++) {
                            nc_warm_group grp = warm_groups[s];
                            uint8_t *hw1 = rt->h_ws_w1 + (size_t)s * w1b;
                            uint8_t *hw2 = rt->h_ws_w2 + (size_t)s * w2b;
                            memcpy(hw1, nc_host_expert_ptr(rt, b, false, grp.slot), w1b);
                            memcpy(hw2, nc_host_expert_ptr(rt, b, true,  grp.slot), w2b);
                            if (gpu_moe_warm_share_inject_fail() ||
                                !gpu_nc_htod_async(g, rt->d_ws_w1 + (uint64_t)((size_t)s * w1b), hw1, w1b, 1) ||
                                gpu_moe_warm_share_inject_fail() ||
                                !gpu_nc_htod_async(g, rt->d_ws_w2 + (uint64_t)((size_t)s * w2b), hw2, w2b, 1)) {
                                rt->dev_err = true;
                                return false;
                            }
                            int t_start = n_ws_tasks;
                            for (int j = 0; j < grp.count; j++) {
                                nc_warm_pick pk = warm_picks[grp.start + j];
                                rt->h_ws_tasks[n_ws_tasks++] = (nc_hot_task){
                                    (uint16_t)pk.tok_idx, (uint16_t)pk.pick_k, (uint16_t)s, 0
                                };
                            }
                            for (int ti = t_start; ti < n_ws_tasks; ti += 16) {
                                int cnt = (n_ws_tasks - ti) < 16 ? (n_ws_tasks - ti) : 16;
                                rt->h_ws_tiles[n_ws_tiles++] = (nc_hot_tile_host){
                                    (uint32_t)ti, (uint16_t)cnt, (uint16_t)s, 0
                                };
                            }
                        }
                        int ws_tc = 0;
                        bool ws_exact_dim = (warm_et == T_MXFP4)
                                          ? ((lat & 31) == 0 && (n_ff_e & 31) == 0)
                                          : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
                        if (T >= 2 && T <= 15 && ws_exact_dim && n_ws_tiles > 0 && n_ws_tasks > n_ws_tiles)
                            ws_tc = 2;
                        if (gpu_moe_warm_share_inject_fail() ||
                            !gpu_nc_htod_async(g, rt->d_ws_tasks, rt->h_ws_tasks,
                                               sizeof(nc_hot_task) * (size_t)n_ws_tasks, 1) ||
                            (ws_tc == 2 && !gpu_nc_htod_async(g, rt->d_ws_tiles, rt->h_ws_tiles,
                                                              sizeof(nc_hot_tile_host) * (size_t)n_ws_tiles, 1)) ||
                            !nc_launch_hot_bank_cuda_stream(rt, warm_et, rt->d_ws_w1, rt->d_ws_w2,
                                                            rt->d_ws_tasks, rt->d_ws_tiles,
                                                            rt->d_ws_h, rt->d_ws_hq,
                                                            n_ws_tasks, n_ws_tiles, ws_tc,
                                                            lat, n_ff_e, K_u, 1)) {
                            rt->dev_err = true;
                            return false;
                        }
                    }
#endif

                    int n_cpu_picks = 0;
                    for (int gi = n_ws_grp; gi < n_groups; gi++) {
                        warm_groups[gi].dst0 = n_cpu_picks;
                        for (int j = 0; j < warm_groups[gi].count; j++) {
                            nc_warm_pick pk = warm_picks[warm_groups[gi].start + j];
                            rt->h_warm_dst[n_cpu_picks++] = (uint16_t)(pk.tok_idx * K_u + pk.pick_k);
                        }
                    }
                    if (n_cpu_picks > 0) {
                        nc_run_warm_groups_ex(m->tp, rt, b, warm_picks, warm_groups,
                                              n_ws_grp, n_groups, rt->h_zq, rt->h_exp_out, true);
                    }
                    size_t cpu_warm_b = (size_t)n_cpu_picks * (size_t)lat * sizeof(float);
                    size_t hot_used_b = (size_t)n_hot_tot * (size_t)n_ff_e * sizeof(float);
                    if (n_cpu_picks == 0) {
                        if (n_ws_grp > 0 &&
                            (!gpu_nc_record_event(g, 2, 1) || !gpu_nc_stream_wait_event(g, 0, 2)))
                            return false;
                    } else if (async2 && hot_used_b + cpu_warm_b <= rt->hot_h_cap_bytes) {
                        uint64_t d_warm_stage = rt->d_hot_h + (uint64_t)hot_used_b;
                        void *ascat[] = { &d_warm_stage, &rt->d_moe_slots, &rt->d_exp_out, &lat, &n_cpu_picks };
                        if (!gpu_nc_htod_async(g, d_warm_stage, rt->h_exp_out, cpu_warm_b, 1) ||
                            !gpu_nc_htod_async(g, rt->d_moe_slots, rt->h_warm_dst,
                                               sizeof(uint16_t) * (size_t)n_cpu_picks, 1) ||
                            !gpu_nc_record_event(g, 2, 1) ||
                            !gpu_nc_stream_wait_event(g, 0, 2) ||
                            !gpu_nc_launch(g, GPU_NC_K_SCATTER_WARM,
                                           (unsigned)((lat + 255) / 256), (unsigned)n_cpu_picks, 1,
                                           256, 1, 1, 0, 0, ascat))
                            return false;
                    } else {
                        if (n_ws_grp > 0 &&
                            (!gpu_nc_record_event(g, 2, 1) || !gpu_nc_stream_wait_event(g, 0, 2)))
                            return false;
                        void *ascat[] = { &rt->d_hot_h, &rt->d_moe_slots, &rt->d_exp_out, &lat, &n_cpu_picks };
                        if (!gpu_nc_htod_async(g, rt->d_hot_h, rt->h_exp_out, cpu_warm_b, 0) ||
                            !gpu_nc_htod_async(g, rt->d_moe_slots, rt->h_warm_dst,
                                               sizeof(uint16_t) * (size_t)n_cpu_picks, 0) ||
                            !gpu_nc_launch(g, GPU_NC_K_SCATTER_WARM,
                                           (unsigned)((lat + 255) / 256), (unsigned)n_cpu_picks, 1,
                                           256, 1, 1, 0, 0, ascat))
                            return false;
                    }
                } else {
                    if (!gpu_nc_sync_stream(g, 0) ||
                        !gpu_nc_dtoh(g, rt->h_exp_out, rt->d_exp_out,
                                     (size_t)total_picks * (size_t)lat * sizeof(float)))
                        return false;
                    nc_run_warm_groups(m->tp, rt, b, warm_picks, warm_groups,
                                       0, n_groups, rt->h_zq, rt->h_exp_out);
                    if (!gpu_nc_htod_async(g, rt->d_exp_out, rt->h_exp_out,
                                           (size_t)total_picks * (size_t)lat * sizeof(float), 0))
                        return false;
                }
            }
        } else {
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
            !nc_gpu_matvec(rt, &blk->ffn_up_shexp, rt->d_x, rt->d_ff_mid, D, n_ff_e, T) ||
            !NC_DLORA(b, LW_UP, rt->d_x, rt->d_ff_mid, D, n_ff_e, T))
            return false;
        void *ash[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_sh };
        if (!gpu_nc_launch(g, GPU_NC_K_CRELU2, (unsigned)((tot_sh + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ash) ||
            !nc_gpu_matvec(rt, &blk->ffn_down_shexp, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T) ||
            !NC_DLORA(b, LW_DOWN, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T))
            return false;

        if (n_hot_tasks > 0) {
            uint64_t dw1 = blk->d_w1_hot;
            void *ah1[] = { &dw1, &rt->d_moe_zq, &rt->d_hot_tasks, &rt->d_hot_h, &lat, &n_ff_e, &n_hot_tasks };
            int qblks = n_hot_tasks * (n_ff_e >> 5);
            void *ahq[] = { &rt->d_hot_h, &rt->d_hot_hq, &n_ff_e, &n_hot_tasks };
            if (!gpu_nc_launch(g, nc_ref_w1_kid(hot_et), (unsigned)((n_ff_e + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah1) ||
                !gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((qblks + 63) / 64), 1, 1, 64, 1, 1, 0, 0, ahq))
                return false;
        }

        // Step 2B (DUAL-BUS CONCURRENT: async PCIe 5.0 x8 stream 1 + CPU AVX-512 DDR5 workers):
        if (n_warm_picks > 0) {
            if (T > 1) gpu_nc_submit(g);
            int n_groups = nc_build_warm_groups(warm_picks, n_warm_picks, warm_groups);
            bool pcie_homog = (eh >= (int)sh->file_hot[b] || hot_et == warm_et);
            int n_stream = (rt->pcie_frac > 0.0f && rt->d_pcie_w1 && pcie_homog)
                         ? (int)ceilf(rt->pcie_frac * (float)n_groups) : 0;
            if (n_stream > n_groups) n_stream = n_groups;

            int nw0 = n_stream < NC_PCIE_STAGE_SLOTS ? n_stream : NC_PCIE_STAGE_SLOTS;
            int n_pt0 = 0;
            size_t w1b = (size_t)sh->n_ff_exp   * ggml_row_size(warm_et, sh->moe_latent);
            size_t w2b = (size_t)sh->moe_latent * ggml_row_size(warm_et, sh->n_ff_exp);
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
                if (!gpu_nc_launch(g, nc_ref_w1_kid(warm_et), (unsigned)((n_ff_e + 31) / 32), (unsigned)n_pt0, 1, 256, 1, 1, 0, 1, ap1) ||
                    !gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((pqblks + 63) / 64), 1, 1, 64, 1, 1, 0, 1, apq))
                    return false;
            }

            if (n_stream < n_groups) {
                nc_run_warm_groups(m->tp, rt, b, warm_picks, warm_groups,
                                   n_stream, n_groups, rt->h_zq, rt->h_exp_out);

                size_t row_b = sizeof(float) * (size_t)lat;
                if (!gpu_nc_htod_async(g, rt->d_exp_out, rt->h_exp_out,
                                       (size_t)total_picks * row_b, 0))
                    return false;
            }

            if (n_hot_tasks > 0) {
                uint64_t dw2 = blk->d_w2_hot;
                void *ah2[] = { &dw2, &rt->d_hot_hq, &rt->d_hot_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_hot_tasks };
                if (!gpu_nc_launch(g, nc_ref_w2_kid(hot_et), (unsigned)((lat + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah2))
                    return false;
            }

            if (nw0 > 0) {
                if (!gpu_nc_sync_stream(g, 1)) return false;
                void *ap2[] = { &rt->d_pcie_w2, &d_phq, &rt->d_pcie_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_pt0 };
                if (!gpu_nc_launch(g, nc_ref_w2_kid(warm_et), (unsigned)((lat + 31) / 32), (unsigned)n_pt0, 1, 256, 1, 1, 0, 0, ap2))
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
                if (!gpu_nc_launch(g, nc_ref_w1_kid(warm_et), (unsigned)((n_ff_e + 31) / 32), (unsigned)n_ptk, 1, 256, 1, 1, 0, 0, ap1) ||
                    !gpu_nc_launch(g, GPU_NC_K_QUANT_Q8, (unsigned)((pqblks + 63) / 64), 1, 1, 64, 1, 1, 0, 0, apq) ||
                    !gpu_nc_launch(g, nc_ref_w2_kid(warm_et), (unsigned)((lat + 31) / 32), (unsigned)n_ptk, 1, 256, 1, 1, 0, 0, ap2) ||
                    !gpu_nc_sync_stream(g, 0))
                    return false;
            }
        } else if (n_hot_tasks > 0) {
            uint64_t dw2 = blk->d_w2_hot;
            void *ah2[] = { &dw2, &rt->d_hot_hq, &rt->d_hot_tasks, &rt->d_exp_out, &n_ff_e, &lat, &K_u, &n_hot_tasks };
            if (!gpu_nc_launch(g, nc_ref_w2_kid(hot_et), (unsigned)((lat + 31) / 32), (unsigned)n_hot_tasks, 1, 256, 1, 1, 0, 0, ah2))
                return false;
        }
        }
        }

        // Step 3: Deterministic top-K combination in k = 0..K_u-1 order -> norm -> latent_up -> add -> hc_write
        int tot_lat = T * lat;
        void *acb[] = { &rt->d_exp_out, &rt->d_moe_weights, &rt->d_moe_z, &K_u, &lat, &T };
        uint64_t drn = blk->ffn_routed_norm.dptr;
        float eps = sh->rms_eps;
        void *arn[] = { &rt->d_moe_z, &drn, &rt->d_moe_z, &eps, &lat, &T };
        int tot_d = T * D;
        void *aad[] = { &rt->d_delta, &rt->d_delta2, &tot_d };
        int k_rms = rt->fast_cuda ? GPU_NC_K_RMSNORM_FAST : GPU_NC_K_RMSNORM;
        if (!gpu_nc_launch(g, GPU_NC_K_MOE_COMB, (unsigned)((tot_lat + 255) / 256), 1, 1, 256, 1, 1, 0, 0, acb) ||
            !gpu_nc_launch(g, k_rms, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, arn) ||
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
    rt->mtp_dlogits_target_pos = -1;
    rt->last_dlogits_rows = 0;
    uint64_t d_H_src = keep_all
        ? rt->d_H
        : (rt->d_H + (uint64_t)(sizeof(float) * (size_t)(T - 1) * 3u * (size_t)D));
    if (m->head_readout_mode == HEAD_READOUT_ARGMAX && n_emit > 0 && n_emit <= 16 &&
        chunk_row_off == 0 && model_nemochonk_head_readout_ok(m, HEAD_READOUT_ARGMAX)) {
        if (!nc_gpu_hc_read(rt, d_H_src, &rt->hc_head_read, &rt->output_norm, rt->d_x, D, n_emit) ||
            !nc_gpu_matvec(rt, &rt->output, rt->d_x, rt->d_logits, D, sh->n_vocab, n_emit))
            return false;
        int nv = sh->n_vocab;
        for (int e = 0; e < n_emit; e++) {
            uint64_t d_row = rt->d_logits + (uint64_t)(sizeof(float) * (size_t)e * (size_t)nv);
            uint64_t d_out = rt->d_sel_keys + (uint64_t)(sizeof(int32_t) * (size_t)e);
            void *args[] = { &d_row, &d_out, &nv };
            if (!gpu_nc_launch(g, GPU_NC_K_ARGMAX_F32, 1, 1, 1, 256, 1, 1, 0, 0, args))
                return false;
        }
        if (!gpu_nc_sync_stream(g, 0) ||
            !gpu_nc_dtoh(g, m->head_fast_argmax, rt->d_sel_keys, sizeof(int32_t) * (size_t)n_emit))
            return false;
        rt->last_dlogits_rows = n_emit;
        m->head_fast_rows = n_emit;
        size_t full_b = sizeof(float) * (size_t)n_emit * (size_t)nv;
        size_t sent_b = sizeof(int32_t) * (size_t)n_emit;
        if (full_b > sent_b) m->head_bytes_avoided += (uint64_t)(full_b - sent_b);
        return true;
    }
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

static bool nc_forward_chunk_cuda(nc_rt *rt, model_t *m, const int32_t *tokens,
                                  int T, int pos, int chunk_row_off,
                                  bool want_logits, bool keep_all,
                                  float *logits_dst) {
#ifdef RUNNER_GPU_CUDA
    nc_warm_pool *wp = rt->wpool;
    nc_wpool_rdlock(wp);
    int snap_ex = wp ? wp->cur_extra_hot : rt->cur_extra_hot;
    nc_prom_cand prom_cands[4];
    int n_prom = 0;
    bool ok = nc_forward_chunk_cuda_body(rt, m, tokens, T, pos, chunk_row_off,
                                         want_logits, keep_all, logits_dst,
                                         snap_ex, prom_cands, &n_prom);
    if (!ok && rt->gpu) {
        (void)gpu_nc_sync(rt->gpu);
    } else if (rt->gpu) {
        if (!gpu_nc_sync_stream(rt->gpu, 0) ||
            (gpu_nc_has_async_streams(rt->gpu) && !gpu_nc_sync_stream(rt->gpu, 1))) {
            rt->dev_err = true;
            ok = false;
        }
    }
    nc_wpool_rdunlock(wp);
    if (ok && n_prom > 0 && !nc_wpool_promote_step(rt, prom_cands, n_prom))
        ok = false;
    if (rt->dev_err) ok = false;
    return ok;
#else
    return nc_forward_chunk_cuda_body(rt, m, tokens, T, pos, chunk_row_off,
                                      want_logits, keep_all, logits_dst);
#endif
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

// An adapter's delta right after a hooked projection's base product, on the CPU route (model_lora_apply_slot, the
// dense families' arithmetic): block b's slot, Y[T][n_out] += scale * B (A X[T][n_in])
#define NC_LORA(b, slot, Y, n_out, X, n_in, T) \
    do { if (m->lora && model_lora_apply_slot(m, (b), (slot), (Y), (n_out), (X), (n_in), (n_in), (n_out), (T))) \
             rt->n_lora_host++; } while (0)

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
        const float *mm_e = runner_mm_emb_at(m->mm_turn, pos + t);
        if (mm_e) memcpy(H0, mm_e, sizeof(float) * (size_t)D);
        else      dequant_row(rt->tok_embd.t->type, (const uint8_t *)rt->tok_embd.t->data + (size_t)tokens[t] * emb_rb, H0, D);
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
            NC_LORA(b, LW_Q,     q_buf,   qdim_g,  x_buf, D, T);
            NC_LORA(b, LW_K,     k_buf,   kdim_g,  x_buf, D, T);
            NC_LORA(b, LW_V,     v_buf,   vdim_g,  x_buf, D, T);
            NC_LORA(b, LW_ZGATE, gate_b,  gdim,    x_buf, D, T);
            NC_LORA(b, LW_ALPHA, alpha_b, H_g,     x_buf, D, T);
            NC_LORA(b, LW_BETA,  beta_b,  3 * H_g, x_buf, D, T);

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
            NC_LORA(b, LW_O, delta, D, ff_buf, gdim, T);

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
            NC_LORA(b, LW_Q, q_buf, nh * hd, x_buf, D, T);
            NC_LORA(b, LW_K, k_buf, hd,      x_buf, D, T);
            NC_LORA(b, LW_V, v_buf, hd,      x_buf, D, T);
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
            NC_LORA(b, LW_O, delta, D, ff_buf, nh * hd, T);
        }
        nc_cpu_hc_write(H, delta, (const float *)blk->hc_attn_mix.t->data,
                        (const uint16_t *)blk->hc_attn_write.t->data, D, T);

        if (blk->ffn == '-') {
            int n_ff = sh->n_ff_dense;
            nc_cpu_hc_read(H, (const uint16_t *)blk->hc_ffn_read.t->data,
                           (const uint16_t *)blk->ffn_norm.t->data,
                           x_buf, sh->rms_eps, D, T);
            nc_cpu_matvec(m->tp, blk->ffn_up.t, x_buf, ff_buf, D, n_ff, T);
            NC_LORA(b, LW_UP, ff_buf, n_ff, x_buf, D, T);
            nc_clamped_relu2_inplace_cpu(ff_buf, T * n_ff);
            nc_cpu_matvec(m->tp, blk->ffn_down.t, ff_buf, delta, n_ff, D, T);
            NC_LORA(b, LW_DOWN, delta, D, ff_buf, n_ff, T);
            nc_cpu_hc_write(H, delta, (const float *)blk->hc_ffn_mix.t->data,
                            (const uint16_t *)blk->hc_ffn_write.t->data, D, T);
        } else if (blk->ffn == 'E') {
            int E = sh->n_expert, K_u = sh->n_expert_used, lat = sh->moe_latent, n_ff_e = sh->n_ff_exp;
            nc_cpu_hc_read(H, (const uint16_t *)blk->hc_ffn_read.t->data,
                           (const uint16_t *)blk->ffn_norm.t->data,
                           x_buf, sh->rms_eps, D, T);
            nc_cpu_matvec(m->tp, blk->ffn_up_shexp.t, x_buf, ff_buf, D, n_ff_e, T);
            NC_LORA(b, LW_UP, ff_buf, n_ff_e, x_buf, D, T);   // the shared expert's (ffn_up_shexp)
            nc_clamped_relu2_inplace_cpu(ff_buf, T * n_ff_e);
            nc_cpu_matvec(m->tp, blk->ffn_down_shexp.t, ff_buf, delta, n_ff_e, D, T);
            NC_LORA(b, LW_DOWN, delta, D, ff_buf, n_ff_e, T);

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
            nc_run_warm_groups(m->tp, rt, b, warm_picks, warm_groups,
                               0, n_groups, rt->h_zq, rt->h_exp_out);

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
static int nc_argmax_host(const float *x, int n) {
    return fp_argmax_f32(x, n);
}

static bool nc_mtp_forward_cuda_body(nc_rt *rt, model_t *m, const int32_t *toks,
                                     const int32_t *h_rows, int T, int mtp_pos,
                                     int logits_mode, int32_t *best_tok_out) {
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
    int k_rms = rt->fast_cuda ? GPU_NC_K_RMSNORM_FAST : GPU_NC_K_RMSNORM;
    int k_ln  = rt->fast_cuda ? GPU_NC_K_LAYERNORM_FAST : GPU_NC_K_LAYERNORM;
    int k_cr  = rt->fast_cuda ? GPU_NC_K_CRELU2_FAST : GPU_NC_K_CRELU2;
    int k_rt  = (rt->fast_cuda && E <= 512 && K_u <= 32) ? GPU_NC_K_MOE_ROUTE_FAST : GPU_NC_K_MOE_ROUTE;
    uint64_t dpn = blk->ffn_pre_exp_norm.dptr;
    void *apn[] = { &rt->d_H, &dpn, &rt->d_short, &eps, &D, &T };
    if (!gpu_nc_launch(g, k_rms, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, apn) ||
        !nc_gpu_matvec_ex(rt, &blk->ffn_gate_inp, rt->d_short, rt->d_moe_logits, D, E, T, false) ||
        !nc_gpu_matvec_ex(rt, &blk->ffn_latent_down, rt->d_short, rt->d_moe_z, D, lat, T,
                          blk->ffn_gate_inp.t->type == T_Q8_0))
        return false;

    uint64_t d_rb = blk->exp_probs_b.dptr, d_pm = blk->d_perm;
    float rscale = sh->routed_scale;
    void *art[] = { &rt->d_moe_logits, &d_rb, &d_pm, &rt->d_moe_z,
                    &rt->d_moe_slots, &rt->d_moe_weights, &rt->d_moe_zq,
                    &rscale, &E, &K_u, &lat, &T };
    if (!gpu_nc_launch(g, k_rt, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, art))
        return false;

    int mtp_et = sh->hot_exp_type[bm] ? (int)sh->hot_exp_type[bm] : T_MXFP4;
    int n_hot_tasks = 0, n_warm_picks = 0, n_mtp_tiles = 0;
    int mtp_tc = 0;
    nc_warm_pick *warm_picks = (nc_warm_pick *)rt->warm_picks_buf;
    nc_warm_group warm_groups[NEMOCHONK_MAX_EXPERTS];
    if (rt->fast_cuda && eh == E && E <= 512 && rt->pcie_frac <= 0.0f) {
        n_hot_tasks = total_picks;
        int max_active_e = E < total_picks ? E : total_picks;
        n_mtp_tiles = (total_picks + 15 * max_active_e) / 16;
        bool dim_ok = (mtp_et == T_MXFP4) ? ((lat & 63) == 0 && (n_ff_e & 63) == 0)
                                          : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
        if (T >= 64 && dim_ok && n_mtp_tiles > 0 &&
            (size_t)n_mtp_tiles * sizeof(nc_hot_tile_host) <= rt->moe_logits_cap_bytes)
            mtp_tc = 1;
#ifdef RUNNER_GPU_CUDA
        bool exact_dim = (mtp_et == T_MXFP4) ? ((lat & 31) == 0 && (n_ff_e & 31) == 0)
                                             : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
        if (mtp_tc == 0 && T >= 2 && exact_dim && n_mtp_tiles > 0 &&
            (size_t)n_mtp_tiles * sizeof(nc_hot_tile_host) <= rt->moe_logits_cap_bytes)
            mtp_tc = 2;
#endif
        int tile_arg = mtp_tc ? n_mtp_tiles : 0;
        void *atd[] = { &rt->d_moe_slots, &rt->d_hot_tasks, &rt->d_moe_logits, &E, &K_u, &T, &tile_arg };
        if (!gpu_nc_launch(g, GPU_NC_K_MOE_TILE_DEV, 1, 1, 1, 256, 1, 1, 0, 0, atd))
            return false;
    } else {
    size_t zq_bytes = sizeof(nc_q8_block) * (size_t)T * (size_t)(lat >> 5);
    if (!gpu_nc_sync_stream(g, 0) ||
        !gpu_nc_dtoh(g, rt->h_slots, rt->d_moe_slots, sizeof(uint16_t) * (size_t)total_picks))
        return false;
    if (eh < E && !gpu_nc_dtoh(g, rt->h_zq, rt->d_moe_zq, zq_bytes))
        return false;

    nc_hot_task *raw_hot = (rt->fast_cuda && rt->h_extra_tasks) ? rt->h_extra_tasks : rt->h_hot_tasks;
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < K_u; k++) {
            int sl = (int)rt->h_slots[t * K_u + k];
            if (sl < eh) raw_hot[n_hot_tasks++] = (nc_hot_task){ (uint16_t)t, (uint16_t)k, (uint16_t)sl, 0 };
            else         warm_picks[n_warm_picks++] = (nc_warm_pick){ sl, t, k };
        }
    }
    if (rt->fast_cuda && rt->h_extra_tasks && rt->h_hot_tiles && n_hot_tasks > 0) {
        n_mtp_tiles = nc_sort_and_tile_hot_tasks(raw_hot, rt->h_hot_tasks, n_hot_tasks, eh, rt->h_hot_tiles);
        bool dim_ok = (mtp_et == T_MXFP4) ? ((lat & 63) == 0 && (n_ff_e & 63) == 0)
                                          : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
        if (T >= 16 && dim_ok && n_mtp_tiles > 0 && n_hot_tasks >= 2 * n_mtp_tiles &&
            (size_t)n_mtp_tiles * sizeof(nc_hot_tile_host) <= rt->moe_logits_cap_bytes)
            mtp_tc = 1;
#ifdef RUNNER_GPU_CUDA
        bool exact_dim = (mtp_et == T_MXFP4) ? ((lat & 31) == 0 && (n_ff_e & 31) == 0)
                                             : ((lat & 255) == 0 && (n_ff_e & 255) == 0);
        if (mtp_tc == 0 && T >= 2 && exact_dim && n_mtp_tiles > 0 && n_hot_tasks > n_mtp_tiles &&
            (size_t)n_mtp_tiles * sizeof(nc_hot_tile_host) <= rt->moe_logits_cap_bytes)
            mtp_tc = 2;
#endif
        if (mtp_tc && !gpu_nc_htod_async(g, rt->d_moe_logits, rt->h_hot_tiles,
                                         sizeof(nc_hot_tile_host) * (size_t)n_mtp_tiles, 0))
            return false;
    }
    if (n_hot_tasks > 0 &&
        !gpu_nc_htod_async(g, rt->d_hot_tasks, rt->h_hot_tasks,
                           sizeof(nc_hot_task) * (size_t)n_hot_tasks, 0))
        return false;
    }

    // 2. Single-stream MQA with unrounded BF16 KV + DSA Indexer: x1 = x0 + MQA(attn_norm(x0))
    int nh = sh->n_head, hd = sh->head_dim, qdim = nh * hd;
    int ih = sh->idx_heads, id = sh->idx_dim, itop = sh->idx_topk;
    uint64_t dan = blk->attn_norm.dptr;
    bool q8_x = (blk->attn_q.t->type == T_Q8_0);
    void *aan[] = { &rt->d_H, &dan, &rt->d_x, &eps, &D, &T };
    if (!gpu_nc_launch(g, k_rms, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, aan) ||
        !nc_gpu_matvec_ex(rt, &blk->attn_q, rt->d_x, rt->d_q, D, qdim, T, false) ||
        !nc_gpu_matvec_ex(rt, &blk->attn_k, rt->d_x, rt->d_k, D, hd,   T, q8_x) ||
        !nc_gpu_matvec_ex(rt, &blk->attn_v, rt->d_x, rt->d_v, D, hd,   T, q8_x) ||
        !nc_gpu_matvec_ex(rt, &blk->idx_wk, rt->d_x, rt->d_idx_k_raw, D, id, T, q8_x))
        return false;

    uint64_t dikw = blk->idx_k_norm_w.dptr, dikb = blk->idx_k_norm_b.dptr;
    void *akln[] = { &rt->d_idx_k_raw, &dikw, &dikb, &rt->d_idx_k_ln, &ln_eps, &id, &T };
    if (!gpu_nc_launch(g, k_ln, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, akln))
        return false;
#ifdef RUNNER_GPU_CUDA
    if (rt->mqa_paged) {
        void *astp[] = { &rt->d_k, &rt->d_v, &rt->d_idx_k_ln,
                         &rt->d_kv_chunks, &rt->mtp_k_chunk_off, &rt->mtp_v_chunk_off,
                         &rt->d_mtp_idx_k_fp8, &rt->d_mtp_idx_k_scale,
                         &hd, &id, &rt->mqa_chunk_shift, &mtp_pos, &T };
        if (!gpu_nc_launch(g, GPU_NC_K_MTP_STORE_BF16_PAGED, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, astp))
            return false;
    } else
#endif
    {
        void *ast[]  = { &rt->d_k, &rt->d_v, &rt->d_idx_k_ln,
                         &rt->d_mtp_k_bf16, &rt->d_mtp_v_bf16,
                         &rt->d_mtp_idx_k_fp8, &rt->d_mtp_idx_k_scale,
                         &hd, &id, &mtp_pos, &T };
        if (!gpu_nc_launch(g, GPU_NC_K_MTP_STORE_BF16, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, ast))
            return false;
    }

    int t_sp0 = (mtp_pos + 1 > itop) ? 0 : (itop - mtp_pos);
    if (t_sp0 < T) {
        int n_q = T - t_sp0;
        uint64_t dx_sp = rt->d_x + (uint64_t)((size_t)t_sp0 * (size_t)D * sizeof(float));
        uint64_t diqw = blk->idx_q_norm_w.dptr, diqb = blk->idx_q_norm_b.dptr;
        void *aqln[] = { &dx_sp, &diqw, &diqb, &rt->d_idx_u_ln, &ln_eps, &D, &n_q };
        void *apq[]  = { &rt->d_idx_q_raw, &rt->d_idx_w_raw, &rt->d_idx_q_e4m3, &rt->d_idx_w_sc, &ih, &id, &n_q };
        if (!gpu_nc_launch(g, k_ln, (unsigned)n_q, 1, 1, 256, 1, 1, 0, 0, aqln) ||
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
#ifdef RUNNER_GPU_CUDA
    if (rt->mqa_paged) {
        void *amqap[] = { &rt->d_q, &rt->d_kv_chunks, &rt->mtp_k_chunk_off, &rt->mtp_v_chunk_off,
                          &rt->d_sel_keys, &rt->d_ff_mid,
                          &nh, &hd, &itop, &rt->mqa_chunk_shift, &mtp_pos, &T };
        if (!gpu_nc_launch(g, GPU_NC_K_MTP_ATTN_BF16_PAGED, (unsigned)nh, (unsigned)T, 1, 256, 1, 1, smem_b, 0, amqap))
            return false;
    } else
#endif
    {
        void *amqa[] = { &rt->d_q, &rt->d_mtp_k_bf16, &rt->d_mtp_v_bf16, &rt->d_sel_keys,
                         &rt->d_ff_mid, &nh, &hd, &itop, &mtp_pos, &T };
        if (!gpu_nc_launch(g, GPU_NC_K_MTP_ATTN_BF16, (unsigned)nh, (unsigned)T, 1, 256, 1, 1, smem_b, 0, amqa))
            return false;
    }
    int tot_d = T * D;
    void *aadd1[] = { &rt->d_H, &rt->d_delta, &tot_d };
    if (!nc_gpu_matvec(rt, &blk->attn_output, rt->d_ff_mid, rt->d_delta, qdim, D, T) ||
        !gpu_nc_launch(g, GPU_NC_K_ADD, (unsigned)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aadd1))
        return false;

    // 3. Shared expert reads ffn_norm(x1) while routed experts (100% VRAM on 95.2B) run MXFP4
    uint64_t dfn = blk->ffn_norm.dptr;
    int tot_sh = T * n_ff_e;
    void *afn[] = { &rt->d_H, &dfn, &rt->d_x, &eps, &D, &T };
    void *ash[] = { &rt->d_ff_mid, &rt->d_ff_mid, &tot_sh };
    if (!gpu_nc_launch(g, k_rms, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, afn) ||
        !nc_gpu_matvec(rt, &blk->ffn_up_shexp, rt->d_x, rt->d_ff_mid, D, n_ff_e, T) ||
        !gpu_nc_launch(g, k_cr, (unsigned)((tot_sh + 255) / 256), 1, 1, 256, 1, 1, 0, 0, ash) ||
        !nc_gpu_matvec(rt, &blk->ffn_down_shexp, rt->d_ff_mid, rt->d_delta, n_ff_e, D, T))
        return false;

    if (!nc_launch_hot_bank_cuda(rt, mtp_et, blk->d_w1_hot, blk->d_w2_hot,
                                 rt->d_hot_tasks, rt->d_moe_logits,
                                 rt->d_hot_h, rt->d_hot_hq,
                                 n_hot_tasks, n_mtp_tiles, mtp_tc, lat, n_ff_e, K_u))
        return false;
    if (n_warm_picks > 0) {
        if (T > 1) gpu_nc_submit(g);
        int n_groups = nc_build_warm_groups(warm_picks, n_warm_picks, warm_groups);
        size_t warm_b = (size_t)n_warm_picks * (size_t)lat * sizeof(float);
        bool can_compact = (rt->fast_cuda && rt->h_warm_dst && total_picks <= 65535 &&
                            warm_b <= rt->hot_h_cap_bytes &&
                            (size_t)n_warm_picks * sizeof(uint16_t) <= rt->moe_slots_cap_bytes);
        if (can_compact) {
            for (int wi = 0; wi < n_warm_picks; wi++)
                rt->h_warm_dst[wi] = (uint16_t)(warm_picks[wi].tok_idx * K_u + warm_picks[wi].pick_k);
            nc_run_warm_groups_ex(m->tp, rt, bm, warm_picks, warm_groups,
                                  0, n_groups, rt->h_zq, rt->h_exp_out, true);
            size_t hot_used_b = (size_t)n_hot_tasks * (size_t)n_ff_e * sizeof(float);
            bool async2 = gpu_nc_has_async_streams(g) && rt->p_exp_out && rt->p_warm_dst;
            if (async2 && hot_used_b + warm_b <= rt->hot_h_cap_bytes) {
                uint64_t d_warm_stage = rt->d_hot_h + (uint64_t)hot_used_b;
                void *ascat[] = { &d_warm_stage, &rt->d_moe_slots, &rt->d_exp_out, &lat, &n_warm_picks };
                if (!gpu_nc_htod_async(g, d_warm_stage, rt->h_exp_out, warm_b, 1) ||
                    !gpu_nc_htod_async(g, rt->d_moe_slots, rt->h_warm_dst,
                                       sizeof(uint16_t) * (size_t)n_warm_picks, 1) ||
                    !gpu_nc_record_event(g, 2, 1) ||
                    !gpu_nc_stream_wait_event(g, 0, 2) ||
                    !gpu_nc_launch(g, GPU_NC_K_SCATTER_WARM,
                                   (unsigned)((lat + 255) / 256), (unsigned)n_warm_picks, 1,
                                   256, 1, 1, 0, 0, ascat))
                    return false;
            } else {
                void *ascat[] = { &rt->d_hot_h, &rt->d_moe_slots, &rt->d_exp_out, &lat, &n_warm_picks };
                if (!gpu_nc_htod_async(g, rt->d_hot_h, rt->h_exp_out, warm_b, 0) ||
                    !gpu_nc_htod_async(g, rt->d_moe_slots, rt->h_warm_dst,
                                       sizeof(uint16_t) * (size_t)n_warm_picks, 0) ||
                    !gpu_nc_launch(g, GPU_NC_K_SCATTER_WARM,
                                   (unsigned)((lat + 255) / 256), (unsigned)n_warm_picks, 1,
                                   256, 1, 1, 0, 0, ascat))
                    return false;
            }
        } else {
            if (!gpu_nc_sync_stream(g, 0) ||
                !gpu_nc_dtoh(g, rt->h_exp_out, rt->d_exp_out,
                             (size_t)total_picks * sizeof(float) * (size_t)lat))
                return false;
            nc_run_warm_groups(m->tp, rt, bm, warm_picks, warm_groups,
                               0, n_groups, rt->h_zq, rt->h_exp_out);
            if (!gpu_nc_htod_async(g, rt->d_exp_out, rt->h_exp_out,
                                   (size_t)total_picks * sizeof(float) * (size_t)lat, 0))
                return false;
        }
    }

    int tot_lat = T * lat;
    uint64_t drn = blk->ffn_routed_norm.dptr;
    void *acb[]   = { &rt->d_exp_out, &rt->d_moe_weights, &rt->d_moe_z, &K_u, &lat, &T };
    void *arn[]   = { &rt->d_moe_z, &drn, &rt->d_moe_z, &eps, &lat, &T };
    void *aadd2[] = { &rt->d_delta, &rt->d_delta2, &tot_d };
    void *aadd3[] = { &rt->d_H, &rt->d_delta, &tot_d };
    if (!gpu_nc_launch(g, GPU_NC_K_MOE_COMB, (unsigned)((tot_lat + 255) / 256), 1, 1, 256, 1, 1, 0, 0, acb) ||
        !gpu_nc_launch(g, k_rms, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, arn) ||
        !nc_gpu_matvec(rt, &blk->ffn_latent_up, rt->d_moe_z, rt->d_delta2, lat, D, T) ||
        !gpu_nc_launch(g, GPU_NC_K_ADD, (unsigned)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aadd2) ||
        !gpu_nc_launch(g, GPU_NC_K_ADD, (unsigned)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, 0, aadd3))
        return false;

    if (logits_mode == 0) return gpu_nc_sync_stream(g, 0);

    int one = 1;
    uint64_t d_last = rt->d_H + (uint64_t)(sizeof(float) * (size_t)(T - 1) * (size_t)D);
    uint64_t dshn   = rt->mtp_head_norm.dptr;
    void *ahn[] = { &d_last, &dshn, &rt->d_mtp_chain_h, &eps, &D, &one };
    int draft_v = (rt->mtp_vocab > 0 && rt->mtp_vocab < sh->n_vocab) ? rt->mtp_vocab : sh->n_vocab;
    rt->mtp_dlogits_target_pos = -1;
    if (!gpu_nc_launch(g, k_rms, 1, 1, 1, 256, 1, 1, 0, 0, ahn) ||
        !nc_gpu_matvec(rt, &rt->output, rt->d_mtp_chain_h, rt->d_logits, D, draft_v, 1))
        return false;
#ifdef RUNNER_GPU_CUDA
    if (logits_mode == 2 && best_tok_out) {
        void *aarg[] = { &rt->d_logits, &rt->d_sel_keys, &draft_v };
        int32_t best = 0;
        if (!gpu_nc_launch(g, GPU_NC_K_ARGMAX_F32, 1, 1, 1, 256, 1, 1, 0, 0, aarg) ||
            !gpu_nc_sync_stream(g, 0) ||
            !gpu_nc_dtoh(g, &best, rt->d_sel_keys, sizeof(int32_t)))
            return false;
        *best_tok_out = best;
        return true;
    }
#endif
    if (!gpu_nc_sync_stream(g, 0) ||
        !gpu_nc_dtoh(g, rt->mtp_logits, rt->d_logits, sizeof(float) * (size_t)draft_v))
        return false;
    if (best_tok_out) *best_tok_out = nc_argmax_host(rt->mtp_logits, draft_v);
    return true;
}

static bool nc_mtp_forward_cuda_ex(nc_rt *rt, model_t *m, const int32_t *toks,
                                   const int32_t *h_rows, int T, int mtp_pos,
                                   int logits_mode, int32_t *best_tok_out) {
#ifdef RUNNER_GPU_CUDA
    nc_warm_pool *wp = (rt->mqa_paged) ? rt->wpool : NULL;
    nc_wpool_rdlock(wp);
    bool ok = nc_mtp_forward_cuda_body(rt, m, toks, h_rows, T, mtp_pos, logits_mode, best_tok_out);
    if (!ok && rt->gpu) {
        (void)gpu_nc_sync(rt->gpu);
    } else if (rt->gpu) {
        if (!gpu_nc_sync_stream(rt->gpu, 0) ||
            (gpu_nc_has_async_streams(rt->gpu) && !gpu_nc_sync_stream(rt->gpu, 1))) {
            rt->dev_err = true;
            ok = false;
        }
    }
    nc_wpool_rdunlock(wp);
    return ok;
#else
    return nc_mtp_forward_cuda_body(rt, m, toks, h_rows, T, mtp_pos, logits_mode, best_tok_out);
#endif
}

static bool nc_mtp_forward_cuda(nc_rt *rt, model_t *m, const int32_t *toks,
                                const int32_t *h_rows, int T, int mtp_pos,
                                bool want_logits) {
    return nc_mtp_forward_cuda_ex(rt, m, toks, h_rows, T, mtp_pos, want_logits ? 1 : 0, NULL);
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
    nc_clamped_relu2_inplace_cpu(ff_b, T * n_ff_e);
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
    nc_run_warm_groups(m->tp, rt, bm, warm_picks, warm_groups,
                       0, n_groups, rt->h_zq, rt->h_exp_out);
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

static bool nc_mtp_drain_queue_ex(nc_rt *rt, model_t *m, int logits_mode) {
    if (!rt->mtp_bound) return false;
    if (rt->mtp_qn == 0) return true;
#ifdef RUNNER_GPU_CUDA
    if (rt->on_cuda && !nc_kv_lend_step(rt, m, rt->mtp_kv_pos + rt->mtp_qn, 0, false)) {
        rt->dev_err = true;
        return false;
    }
#endif
    int done = 0;
    int32_t best_tok = -1;
    while (done < rt->mtp_qn) {
        int c = (rt->mtp_qn - done) < rt->max_chunk ? (rt->mtp_qn - done) : rt->max_chunk;
        bool last = (done + c == rt->mtp_qn);
        int lmode = last ? logits_mode : 0;
        bool ok = rt->on_cuda
            ? nc_mtp_forward_cuda_ex(rt, m, rt->mtp_q_tok + done, rt->mtp_q_hrow + done,
                                     c, rt->mtp_kv_pos + done, lmode, lmode ? &best_tok : NULL)
            : nc_mtp_forward_cpu(rt, m, rt->mtp_q_tok + done, rt->mtp_q_hrow + done,
                                 c, rt->mtp_kv_pos + done, lmode != 0);
        if (!ok) {
            if (rt->on_cuda) rt->dev_err = true;
            return false;
        }
        if (!rt->on_cuda && lmode != 0) {
            int dv = (rt->mtp_vocab > 0 && rt->mtp_vocab < rt->s.n_vocab) ? rt->mtp_vocab : rt->s.n_vocab;
            best_tok = nc_argmax_host(rt->mtp_logits, dv);
        }
        done += c;
    }
    rt->mtp_kv_pos += rt->mtp_qn;
    rt->mtp_qn = 0;
    if (rt->mtp_kv_pos > rt->mtp_step_end) rt->mtp_step_end = rt->mtp_kv_pos;
    if (logits_mode == 1 || (!rt->on_cuda && logits_mode != 0))
        rt->mtp_logits_target_pos = rt->mtp_target_fed;
    else if (rt->on_cuda && logits_mode == 2)
        rt->mtp_dlogits_target_pos = rt->mtp_target_fed;
    if (logits_mode != 0 && best_tok >= 0) {
        rt->mtp_best_tok = best_tok;
        rt->mtp_best_target_pos = rt->mtp_target_fed;
    }
    return true;
}

static bool nc_mtp_drain_queue(nc_rt *rt, model_t *m, bool want_logits) {
    return nc_mtp_drain_queue_ex(rt, m, want_logits ? 1 : 0);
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

    tpool_forward_begin(m->tp);
    float *ret_lg = NULL;

    if (pos == 0) {
        rt->gdp_live_slot = 0;
        m->ssm_mark_pos = -1;
        rt->gdp_snap_pos  = -1;
        if (!rt->in_verify) rt->gdp_verify_n = 0;
    } else if (!rt->in_verify && rt->gdp_snap_pos >= 0 &&
               rt->gdp_live_slot == rt->gdp_snap_slot) {
        rt->gdp_snap_pos = -1;
    }

    // Drain any queued MTP pairs referencing d_target_h and latch pending row
    // BEFORE the upcoming target forward overwrites d_target_h!
    if (rt->mtp_bound) {
        if (rt->mtp_qn > 0 && !nc_mtp_drain_queue(rt, m, false)) goto out;
        if (!nc_mtp_latch_pending_before_target_overwrite(rt)) goto out;
    }

    if (keep_all) {
        if (n > rt->rows_cap) {
            float *nr = realloc(rt->rows, sizeof(float) * (size_t)n * (size_t)rt->s.n_vocab);
            if (!nr) goto out;
            rt->rows = nr;
            rt->rows_cap = n;
        }
        rt->kept_n = n;
    } else {
        rt->kept_n = 0;
    }
    m->head_fast_rows = 0;
    m->head_fetch_failed = false;
    m->head_fast_fetched_mask = 0;
    rt->last_dlogits_rows = 0;

    int done = 0;
    while (done < n) {
        int chunk = (n - done) < rt->max_chunk ? (n - done) : rt->max_chunk;
        bool is_last = (done + chunk == n);
        bool chunk_keep = keep_all;
        bool chunk_want = !keep_all && want_logits && is_last;
        float *dst = keep_all
            ? (rt->rows + (size_t)done * (size_t)rt->s.n_vocab)
            : m->logits;

        bool ok = true;
#ifdef RUNNER_GPU_CUDA
        if (rt->on_cuda && !nc_kv_lend_step(rt, m, pos + done + chunk, pos + n, done == 0))
            ok = false;
#endif
        ok = ok && (rt->on_cuda
            ? nc_forward_chunk_cuda(rt, m, tokens + done, chunk, pos + done, done, chunk_want, chunk_keep, dst)
            : nc_forward_chunk_cpu(rt, m, tokens + done, chunk, pos + done, done, chunk_want, chunk_keep, dst));
        if (!ok) {
            if (rt->on_cuda) rt->dev_err = true;
            fprintf(stderr, "error: nemochonk forward failed at pos %d\n", pos + done);
            goto out;
        }
        done += chunk;
    }

    rt->cur_pos = pos + n;
    rt->last_ok = true;
    if (keep_all) {
        if (m->head_fast_rows == 0)
            memcpy(m->logits, rt->rows + (size_t)(n - 1) * (size_t)rt->s.n_vocab,
                   sizeof(float) * (size_t)rt->s.n_vocab);
        ret_lg = want_logits ? m->logits : NULL;
        goto out;
    }
    ret_lg = want_logits ? m->logits : NULL;
out:
    tpool_forward_end(m->tp);
    return ret_lg;
}

float *model_nemochonk_row(model_t *m, int b) {
    if (m && m->head_fast_rows > b && b >= 0)
        return model_nemochonk_fetch_full_row(m, b);
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->rows || b < 0 || b >= rt->kept_n) return NULL;
    return rt->rows + (size_t)b * (size_t)rt->s.n_vocab;
}

bool model_nemochonk_head_readout_ok(const model_t *m, model_head_readout_mode mode) {
    const nc_rt *rt = m ? nc_of(m) : NULL;
    if (!rt || !rt->on_cuda || !rt->gpu || mode != HEAD_READOUT_ARGMAX)
        return false;
    return gpu_head_readout_ok(m);
}

float *model_nemochonk_fetch_full_row(model_t *m, int row) {
    nc_rt *rt = m ? nc_of(m) : NULL;
    if (!rt || !rt->on_cuda || !rt->gpu || row < 0 || row >= rt->last_dlogits_rows)
        return NULL;
    float *dst = (rt->kept_n > row && rt->rows)
               ? (rt->rows + (size_t)row * (size_t)rt->s.n_vocab)
               : m->logits;
    if (!dst) return NULL;
    size_t row_b = sizeof(float) * (size_t)rt->s.n_vocab;
    uint64_t src = rt->d_logits + (uint64_t)((size_t)row * row_b);
    if (!gpu_nc_dtoh(rt->gpu, dst, src, row_b)) return NULL;
    uint64_t delta = row_b > sizeof(int32_t) ? (uint64_t)(row_b - sizeof(int32_t)) : 0;
    if (m->head_bytes_avoided >= delta) m->head_bytes_avoided -= delta;
    else m->head_bytes_avoided = 0;
    return dst;
}

void model_nemochonk_free(model_t *m) {
    nc_rt *rt = nc_of(m);
    if (!rt) return;
    if (rt->gpu) (void)gpu_nc_sync(rt->gpu);
    if (rt->warm_locked && rt->locked_addr) {
        plat_munlock(rt->locked_addr, rt->locked_len);
    }
#ifdef RUNNER_GPU_CUDA
    nc_wpool_release(rt);
#endif
    free(rt->h_kv_chunks);
    free(rt->kv_chunk_in_vram);
    free(rt->kv_chunk_pool_slab);
    rt->h_kv_chunks = NULL;
    rt->kv_chunk_in_vram = NULL;
    rt->kv_chunk_pool_slab = NULL;
    gpu_nc_host_free(rt->gpu, rt->h_mqa_kv, rt->p_mqa_kv);
    gpu_nc_host_free(rt->gpu, rt->h_slots, rt->p_slots);
    gpu_nc_host_free(rt->gpu, rt->h_weights, rt->p_weights);
    gpu_nc_host_free(rt->gpu, rt->h_zq, rt->p_zq);
    gpu_nc_host_free(rt->gpu, rt->h_exp_out, rt->p_exp_out);
    gpu_nc_host_free(rt->gpu, rt->h_hot_tasks, rt->p_hot_tasks);
    gpu_nc_host_free(rt->gpu, rt->h_pcie_w1, rt->p_pcie_w1);
    gpu_nc_host_free(rt->gpu, rt->h_pcie_w2, rt->p_pcie_w2);
    gpu_nc_host_free(rt->gpu, rt->h_pcie_tasks, rt->p_pcie_tasks);
    gpu_nc_host_free(rt->gpu, rt->h_hot_tiles, rt->p_hot_tiles);
    gpu_nc_host_free(rt->gpu, rt->h_extra_tasks, rt->p_extra_tasks);
    gpu_nc_host_free(rt->gpu, rt->h_warm_dst, rt->p_warm_dst);
#ifdef RUNNER_GPU_CUDA
    gpu_nc_host_free(rt->gpu, rt->h_ws_w1, rt->p_ws_w1);
    gpu_nc_host_free(rt->gpu, rt->h_ws_w2, rt->p_ws_w2);
    gpu_nc_host_free(rt->gpu, rt->h_ws_tasks, rt->p_ws_tasks);
    gpu_nc_host_free(rt->gpu, rt->h_ws_tiles, rt->p_ws_tiles);
#endif
    if (rt->gpu) {
        nc_dev_lora_drop(rt);
#ifndef RUNNER_GPU_CUDA
        gpu_nc_free_ptr(rt->gpu, rt->d_warm_cache);
#else
        gpu_nc_free_ptr(rt->gpu, rt->d_ws_arena);
        rt->d_ws_arena = 0;
        gpu_nc_free_ptr(rt->gpu, rt->d_mqa_hot_buf);
        rt->d_mqa_hot_buf = 0;
        rt->mqa_hot_on = false;
        rt->mqa_hot_cap = 0;
#endif
        gpu_nc_free_ptr(rt->gpu, rt->d_kv_slab_buf);
        gpu_nc_free_ptr(rt->gpu, rt->d_scratch_arena);
        gpu_nc_free_ptr(rt->gpu, rt->d_mqa_arena);
        gpu_nc_free_ptr(rt->gpu, rt->d_gdp_arena);
        nc_drop_weights(rt);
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
    for (int bwb = 0; bwb < NEMOCHONK_MAX_BLOCKS; bwb++) { free(rt->bw_keys[bwb]); free(rt->bw_win[bwb]); }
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

void model_nemochonk_set_expert_hist(model_t *m, uint64_t *hist_64x512) {
    nc_rt *rt = nc_of(m);
    if (rt) rt->expert_hist = hist_64x512;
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

// =====================================================================================================================
// LoRA training on the CPU route (model_nemochonk_lora_backward)
//
// One window from position 0. The forward is this engine's CPU forward block by block (nc_bw_block, the same
// arithmetic as nc_forward_chunk_cpu, held to it bit for bit by the tests), keeping each block's input streams
// (ckpt[b], 3 x D floats a row) and the final ones. The head then gives the loss: the summed weighted cross-entropy
// over transitions t -> t+1 (pos_w[t]; NULL weighs each 1), in double as inkling2_loop's. The backward walks the
// blocks in reverse: each is recomputed from its checkpoint (its output must equal the next checkpoint to the bit, or
// the step fails), then its adjoint runs from the gradient on its output streams to the one on its input streams,
// adding each hooked projection's dA/dB on the way (model_lora_site_backward: the dense families' lora_site_bw).
//
// Adjoints: the hyper-connection reads (stream mix + RMSNorm) and writes (3x3 mix + write weights); the dense FFN and
// the shared expert (clamped ReLU^2); the latent MoE (routed norm, latent up/down, the renormalized sigmoid router
// weights of the selected experts, and the frozen MXFP4 experts with their Q8 inputs straight through); the Gated
// Delta Product (conv1d + SiLU, the q/k L2 norms, the decay and beta gates, the three Householder steps a token in
// reverse time, the gated per-head RMSNorm); the Sparse-MQA attention over the indexer's selection held as selected,
// its FP8 cache straight through. No gradient reaches the indexer (it only selects), the router's selection, the
// embeddings or any frozen weight.
//
// RUNNER_TEST_NC_BW_EXACT=1 (test-only): the forward without its quantizers (the FP8 cache, the experts' Q8 inputs)
// and with the attention selections and expert choices of the first call kept, so a finite difference sees the
// smooth function the straight-through adjoint differentiates (tests/test_nemochonk_m3.c).
// =====================================================================================================================
static bool nc_bw_exact(void) {
    const char *e = getenv("RUNNER_TEST_NC_BW_EXACT");
    return e && !strcmp(e, "1");
}

// the hyper-connection read, nc_cpu_hc_read's arithmetic, keeping the stream combination u and its 1/rms
static void nc_bw_hc_read(const float *H, const uint16_t *r_bf16, const uint16_t *n_bf16, float *x_out, float *u_out,
                          float *inv_out, float eps, int D, int T) {
    nc_cpu_hc_read(H, r_bf16, n_bf16, x_out, eps, D, T);
    float r0 = bf16_to_f32(r_bf16[0]), r1 = bf16_to_f32(r_bf16[1]), r2 = bf16_to_f32(r_bf16[2]);
    for (int t = 0; t < T; t++) {
        const float *H0 = H + (size_t)t * 3u * (size_t)D, *H1 = H0 + D, *H2 = H1 + D;
        float *u = u_out + (size_t)t * (size_t)D;
        double ss = 0.0;
        for (int d = 0; d < D; d++) {
            u[d] = ((r0 * H0[d]) + (r1 * H1[d])) + (r2 * H2[d]);
            ss += (double)u[d] * (double)u[d];
        }
        inv_out[t] = 1.0f / sqrtf((float)(ss / (double)D) + eps);
    }
}

// y = (x * inv) * w (w BF16, NULL: 1): dx += inv * w * dy - x * inv^3 * sum(w * dy * x) / C
static void nc_bw_rms_adj(const float *x, float inv, const uint16_t *w_bf16, const float *dy, float *dx, int C) {
    double dot = 0.0;
    for (int c = 0; c < C; c++) dot += (double)((w_bf16 ? bf16_to_f32(w_bf16[c]) : 1.0f) * dy[c]) * (double)x[c];
    const double k = (double)inv * (double)inv * (double)inv * dot / (double)C;
    for (int c = 0; c < C; c++)
        dx[c] += (float)((double)inv * (double)(w_bf16 ? bf16_to_f32(w_bf16[c]) : 1.0f) * (double)dy[c] - k * (double)x[c]);
}

static void nc_bw_hc_read_adj(const float *u, const float *inv, const uint16_t *r_bf16, const uint16_t *n_bf16,
                              const float *dx, float *dH, int D, int T, float *scratch) {
    float r0 = bf16_to_f32(r_bf16[0]), r1 = bf16_to_f32(r_bf16[1]), r2 = bf16_to_f32(r_bf16[2]);
    for (int t = 0; t < T; t++) {
        memset(scratch, 0, sizeof(float) * (size_t)D);
        nc_bw_rms_adj(u + (size_t)t * (size_t)D, inv[t], n_bf16, dx + (size_t)t * (size_t)D, scratch, D);
        float *g0 = dH + (size_t)t * 3u * (size_t)D, *g1 = g0 + D, *g2 = g1 + D;
        for (int d = 0; d < D; d++) {
            g0[d] += r0 * scratch[d];
            g1[d] += r1 * scratch[d];
            g2[d] += r2 * scratch[d];
        }
    }
}

// H' = M H + w delta (nc_cpu_hc_write): dH (on H') becomes the gradient on H, and ddelta = w . dH'
static void nc_bw_hc_write_adj(const float *M, const uint16_t *w_bf16, float *dH, float *ddelta, int D, int T) {
    float w0 = bf16_to_f32(w_bf16[0]), w1 = bf16_to_f32(w_bf16[1]), w2 = bf16_to_f32(w_bf16[2]);
    for (int t = 0; t < T; t++) {
        float *g0 = dH + (size_t)t * 3u * (size_t)D, *g1 = g0 + D, *g2 = g1 + D;
        float *dd = ddelta + (size_t)t * (size_t)D;
        for (int d = 0; d < D; d++) {
            float a = g0[d], b = g1[d], c = g2[d];
            dd[d] = ((w0 * a) + (w1 * b)) + (w2 * c);
            g0[d] = ((M[0] * a) + (M[3] * b)) + (M[6] * c);
            g1[d] = ((M[1] * a) + (M[4] * b)) + (M[7] * c);
            g2[d] = ((M[2] * a) + (M[5] * b)) + (M[8] * c);
        }
    }
}

static inline float nc_bw_relu2c_d(float x) {   // d/dx of nc_clamped_relu2_scalar: 32 tanh(x/16) (1 - tanh^2)
    if (!(x > 0.0f)) return 0.0f;
    float t = p_tanhf(x * 0.0625f);
    return 32.0f * t * (1.0f - t * t);
}
static inline float nc_bw_silu_d(float x) {
    float s = nc_sigmoid_val(x);
    return s * (1.0f + x * (1.0f - s));
}

// a frozen expert slice as a tensor matvec_t can read ([n_out rows][n_in columns])
static gguf_tensor nc_bw_view(const uint8_t *data, int exp_type, int n_in, int n_out, int b, int slot, bool w2) {
    gguf_tensor t;
    memset(&t, 0, sizeof t);
    snprintf(t.name, sizeof t.name, "blk.%d.ffn_%s_exps[%d]", b, w2 ? "down" : "up", slot);
    t.type = (uint32_t)exp_type;
    t.n_dims = 2;
    t.ne[0] = (uint64_t)n_in;
    t.ne[1] = (uint64_t)n_out;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nbytes = (uint64_t)n_out * ggml_row_size(exp_type, n_in);
    t.data = (void *)data;
    t.scale = 1.0f;
    return t;
}

// y = W x on a routed expert slice in float (no activation quantization): the exact-mode experts
static void nc_bw_mxfp4_mv_f32(const uint8_t *W, int exp_type, const float *x, float *y, int n_in, int n_out, float *row) {
    size_t rb = ggml_row_size(exp_type, n_in);
    for (int o = 0; o < n_out; o++) {
        dequant_row(exp_type, W + (size_t)o * rb, row, n_in);
        double a = 0.0;
        for (int i = 0; i < n_in; i++) a += (double)row[i] * (double)x[i];
        y[o] = (float)a;
    }
}

#define NC_BW_TRY(x) do { if (!(x)) { ok = false; goto done; } } while (0)
// Count the buffers actually requested, including the mixer and the FFN
// that coexist during recomputation. Count early releases conservatively.
static void *nc_bw_calloc(size_t count, size_t width, size_t *requested) {
    if (!count) count = 1;
    if (count > (SIZE_MAX - *requested) / width) return NULL;
    *requested += count * width;
    return calloc(count, width);
}

#define NC_BW_ALLOC(p, n) do { \
    (p) = nc_bw_calloc((size_t)(n), sizeof *(p), &requested); \
    NC_BW_TRY(p); \
} while (0)

// Use the trainer's placement, budget and staging for both directions. Bound staging for wide
// projections and recompute a declined chunk with the same CPU reduction as a host-only step.
static void nc_bw_mv(nc_rt *rt, model_t *m, const gguf_tensor *wt, const float *X, float *Y,
                     int n_in, int n_out, int T) {
    if (!m->train_dev) {
        nc_cpu_matvec(m->tp, wt, X, Y, n_in, n_out, T);
        return;
    }
    const char *limit = getenv("RUNNER_TEST_NC_TRAIN_ROWS");
    const int cap = limit ? atoi(limit) : 0;
    const int chunk = cap > 0 && cap < 256 ? cap : 256;
    for (int t0 = 0; t0 < T; ) {
        const int rows = T - t0 < chunk ? T - t0 : chunk;
        const float *x = X + (size_t)t0 * n_in;
        float *y = Y + (size_t)t0 * n_out;
        if (gpu_train_mm(m, wt, x, n_in, y, n_out, n_in, n_out, NULL, rows)) {
            rt->n_tr_dev++;
        } else {
            nc_cpu_matvec(m->tp, wt, x, y, n_in, n_out, rows);
            rt->n_tr_host++;
        }
        t0 += rows;
    }
}

// The backward's transposed products, attributed: matvec_t (model_matvec_t_add, and model_lora_site_backward's one
// base product) runs on the trainer's device when it can, and the trainer's count of the device calls it completed
// (gpu_train_mvt_done: successes only, never reset) says where this call ran. Device mode only; these counts are the
// run's, for the record, and profiling does not reset them
static void nc_bw_mvt_note(nc_rt *rt, model_t *m, long n0, bool expert) {
    if (!m->train_dev) return;
    const long d = gpu_train_mvt_done(m) - n0;
    if (expert) { if (d > 0) rt->n_mxt_dev += d; else rt->n_mxt_host++; }
    else        { if (d > 0) rt->n_tt_dev += d;  else rt->n_tt_host++; }
}
static bool nc_bw_mvt(nc_rt *rt, model_t *m, bool expert, const gguf_tensor *w, const float *dy, float *dx, int n_in,
                      int n_out, int nb) {
    const long n0 = m->train_dev ? gpu_train_mvt_done(m) : 0;
    if (!model_matvec_t_add(m, w, dy, dx, n_in, n_out, nb)) return false;
    nc_bw_mvt_note(rt, m, n0, expert);
    return true;
}
static bool nc_bw_site(nc_rt *rt, model_t *m, int l, int slot, const gguf_tensor *w, const float *xin, const float *dy,
                       float *dxin, int n_in, int n_out, int nb) {
    const long n0 = m->train_dev ? gpu_train_mvt_done(m) : 0;
    if (!model_lora_site_backward(m, l, slot, w, xin, dy, dxin, n_in, n_out, nb)) return false;
    nc_bw_mvt_note(rt, m, n0, false);
    return true;
}

// --train-gpu's routed experts in the training forward: the picks grouped by their expert, so each selected slice is
// one device product per matrix over every row that chose it (gpu_train_nc_mxfp4: its own budgeted slot, the engine's
// CPU order to the bit): W1's pre-activation, then on the host the clamped ReLU^2 and the Q8 requantization of its rows
// (the CPU route's activated output is that function of the same value), then W2. A slice the device declines or fails
// takes the CPU's arithmetic for its rows. Each pick's pre-activation and output land where the per-pick loop puts them
static bool nc_bw_experts_fwd_dev(nc_rt *rt, model_t *m, int b, const uint16_t *pm, const int32_t *win, int T, int K_u,
                                  int E, int lat, int n_ff_e, const nc_q8_block *zq, float *hp, float *eo, size_t *bytes) {
    if (T <= 0 || K_u <= 0 || T > INT_MAX / K_u) return false;
    const int nb1 = lat >> 5, nb2 = n_ff_e >> 5, P = T * K_u;
    int *cnt = nc_bw_calloc((size_t)E + 1u, sizeof *cnt, bytes);
    int *lst = nc_bw_calloc(P, sizeof *lst, bytes);
    nc_q8_block *xg = nc_bw_calloc((size_t)T * nb1, sizeof *xg, bytes);
    nc_q8_block *hqg = nc_bw_calloc((size_t)T * nb2, sizeof *hqg, bytes);
    float *hg = nc_bw_calloc((size_t)T * n_ff_e, sizeof *hg, bytes);
    float *eg = nc_bw_calloc((size_t)T * lat, sizeof *eg, bytes);
    float *act = nc_bw_calloc((size_t)n_ff_e + 32u, sizeof *act, bytes);
    bool ok = cnt && lst && xg && hqg && hg && eg && act;
    if (ok) {   // a counting sort of the picks by expert, in pick order within each
        for (int p = 0; p < P; p++) cnt[win[p] + 1]++;
        for (int e = 0; e < E; e++) cnt[e + 1] += cnt[e];
        for (int p = 0; p < P; p++) lst[cnt[win[p]]++] = p;   // cnt[e] is now e's end
    }
    for (int e = 0, q0 = 0; ok && e < E; q0 = cnt[e], e++) {
        const int c = cnt[e] - q0;
        if (c <= 0) continue;
        if (c > T) { ok = false; break; }
        const int slot = (int)pm[e];
        const int et = nc_host_expert_type(rt, b, slot);
        const uint8_t *w1 = nc_host_expert_ptr(rt, b, false, slot), *w2 = nc_host_expert_ptr(rt, b, true, slot);
        for (int q = 0; q < c; q++)
            memcpy(xg + (size_t)q * nb1, zq + (size_t)(lst[q0 + q] / K_u) * nb1, sizeof *xg * (size_t)nb1);
        gguf_tensor v1 = nc_bw_view(w1, et, lat, n_ff_e, b, slot, false), v2 = nc_bw_view(w2, et, n_ff_e, lat, b, slot, true);
        if (et == T_MXFP4 && gpu_train_nc_mxfp4(m, &v1, xg, c, hg, lat, n_ff_e, false)) rt->n_mxf_dev++;
        else {
            for (int q = 0; q < c; q++) {
                const nc_q8_block *zp = xg + (size_t)q * nb1;
                float *hpq = hg + (size_t)q * n_ff_e;
                nc_routed_matmm_q8_simd(et, w1, &zp, &hpq, 1, lat, n_ff_e, false);
            }
            rt->n_mxf_host++;
        }
        for (int q = 0; q < c; q++) {
            const float *hrow = hg + (size_t)q * n_ff_e;
            memcpy(hp + (size_t)lst[q0 + q] * n_ff_e, hrow, sizeof(float) * (size_t)n_ff_e);
            for (int i = 0; i < n_ff_e; i++) act[i] = nc_clamped_relu2_scalar(hrow[i]);
            nc_quantize_q8_cpu(act, hqg + (size_t)q * nb2, n_ff_e, 1);
        }
        if (et == T_MXFP4 && gpu_train_nc_mxfp4(m, &v2, hqg, c, eg, n_ff_e, lat, false)) rt->n_mxf_dev++;
        else {
            for (int q = 0; q < c; q++) {
                const nc_q8_block *hqp = hqg + (size_t)q * nb2;
                float *eq = eg + (size_t)q * lat;
                nc_routed_matmm_q8_simd(et, w2, &hqp, &eq, 1, n_ff_e, lat, false);
            }
            rt->n_mxf_host++;
        }
        for (int q = 0; q < c; q++)
            memcpy(eo + (size_t)lst[q0 + q] * lat, eg + (size_t)q * lat, sizeof(float) * (size_t)lat);
    }
    free(cnt); free(lst); free(xg); free(hqg); free(hg); free(eg); free(act);
    return ok;
}

// --train-gpu's routed experts in the backward: the per-pick loop's arithmetic (de = w_k dz; dh = act'(h_pre) *
// W2^T de; dz_lat += W1^T dh), batched. Each token's dz_lat takes its picks in ascending k, each chain continuing the
// last, so the batches are rounds of k: in round k every token's k-th pick, grouped by expert, a token at most once in
// a group. matvec_t's value is per element and batch-invariant, so a group's two products (W2's from zero rows, W1's
// into the gathered dz_lat rows) are the per-pick calls' bits, on the device or the CPU
static bool nc_bw_experts_bwd_dev(nc_rt *rt, model_t *m, int b, const uint16_t *pm, const int32_t *win,
                                  const float *wts, int T, int K_u, int E, int lat, int n_ff_e, const float *dzc,
                                  const float *hp, float *dzl, size_t *bytes) {
    int *cnt = nc_bw_calloc((size_t)E + 1u, sizeof *cnt, bytes);
    int *lst = nc_bw_calloc(T, sizeof *lst, bytes);
    float *dg = nc_bw_calloc((size_t)T * lat, sizeof *dg, bytes);
    float *zg = nc_bw_calloc((size_t)T * lat, sizeof *zg, bytes);
    float *dh = nc_bw_calloc((size_t)T * n_ff_e, sizeof *dh, bytes);
    bool ok = cnt && lst && dg && zg && dh;
    for (int k = 0; ok && k < K_u; k++) {
        memset(cnt, 0, sizeof(int) * ((size_t)E + 1u));
        for (int t = 0; t < T; t++) cnt[win[t * K_u + k] + 1]++;
        for (int e = 0; e < E; e++) cnt[e + 1] += cnt[e];
        for (int t = 0; t < T; t++) lst[cnt[win[t * K_u + k]]++] = t;
        for (int e = 0, q0 = 0; ok && e < E; q0 = cnt[e], e++) {
            const int c = cnt[e] - q0;
            if (c <= 0) continue;
            const int slot = (int)pm[e];
            const int et = nc_host_expert_type(rt, b, slot);
            gguf_tensor v1 = nc_bw_view(nc_host_expert_ptr(rt, b, false, slot), et, lat, n_ff_e, b, slot, false);
            gguf_tensor v2 = nc_bw_view(nc_host_expert_ptr(rt, b, true, slot), et, n_ff_e, lat, b, slot, true);
            for (int q = 0; q < c; q++) {
                const int t = lst[q0 + q];
                const float w = wts[t * K_u + k], *dz = dzc + (size_t)t * lat;
                float *de = dg + (size_t)q * lat;
                for (int d = 0; d < lat; d++) de[d] = w * dz[d];
                memcpy(zg + (size_t)q * lat, dzl + (size_t)t * lat, sizeof(float) * (size_t)lat);
            }
            memset(dh, 0, sizeof(float) * (size_t)c * (size_t)n_ff_e);
            if (!nc_bw_mvt(rt, m, true, &v2, dg, dh, n_ff_e, lat, c)) { ok = false; break; }
            for (int q = 0; q < c; q++) {
                const float *hpk = hp + ((size_t)lst[q0 + q] * K_u + k) * (size_t)n_ff_e;
                float *dhq = dh + (size_t)q * n_ff_e;
                for (int i = 0; i < n_ff_e; i++) dhq[i] *= nc_bw_relu2c_d(hpk[i]);
            }
            if (!nc_bw_mvt(rt, m, true, &v1, dh, zg, lat, n_ff_e, c)) { ok = false; break; }
            for (int q = 0; q < c; q++)
                memcpy(dzl + (size_t)lst[q0 + q] * lat, zg + (size_t)q * lat, sizeof(float) * (size_t)lat);
        }
    }
    free(cnt); free(lst); free(dg); free(zg); free(dh);
    return ok;
}

// One trunk block from its input streams H (T rows of 3 x D, overwritten with its output streams): the forward of
// nc_forward_chunk_cpu at position 0 for these T rows; then, when dH is given (the gradient on the block's output
// streams), its adjoint, leaving in dH the gradient on the block's input streams and adding each hooked projection's
// dA/dB. Exact mode: no FP8 cache, no Q8 expert inputs, and the selections and expert choices frozen at their first
// call (rt->bw_keys / rt->bw_win).
static bool nc_bw_block(nc_rt *rt, model_t *m, int b, int T, float *H, float *dH, size_t *largest) {
    size_t requested = 0;
    const nemochonk_shape *sh = &rt->s;
    const nc_block *blk = &rt->blks[b];
    const int D = sh->n_embd;
    const bool exact = nc_bw_exact();
    // Invalidate every block before changing the length shared by their cached selections.
    if (exact && rt->bw_T != T) {
        model_nemochonk_bw_unfreeze(m);
        rt->bw_T = T;
    }
    const float eps = sh->rms_eps;
    bool ok = true;
    const size_t TD = (size_t)T * (size_t)D;

    // the block's buffers (all NULL first, so every exit frees)
    float *d_o = NULL, *dy = NULL, *d_at = NULL, *dkh = NULL, *dvh = NULL;
    float *H_in = NULL, *x_a = NULL, *u_a = NULL, *inv_a = NULL, *delta = NULL, *dd = NULL, *dx = NULL, *scr = NULL;
    float *short_b = NULL, *u_s = NULL, *inv_s = NULL, *H_mid = NULL;
    float *x_f = NULL, *u_f = NULL, *inv_f = NULL, *ffp = NULL, *ffa = NULL, *dffa = NULL, *dffp = NULL;
    // GDP
    float *q_b = NULL, *k_b = NULL, *v_b = NULL, *g_b = NULL, *al_b = NULL, *be_b = NULL, *acc = NULL, *cvo = NULL;
    float *qn = NULL, *kn = NULL, *vn = NULL, *dec = NULL, *bet = NULL, *qsc = NULL, *ksc = NULL;
    float *S_all = NULL, *yq = NULL, *oz = NULL, *oinv = NULL, *o_b = NULL;
    float *dq_b = NULL, *dk_b = NULL, *dv_b = NULL, *dg_b = NULL, *dal_b = NULL, *dbe_b = NULL;
    float *dqn = NULL, *dkn = NULL, *dvn = NULL, *ddec = NULL, *dbet = NULL, *dcvo = NULL, *dacc = NULL;
    float *dS = NULL, *Su = NULL, *ers = NULL, *prj = NULL;
    // MQA
    float *kh = NULL, *vh = NULL, *ik_raw = NULL, *ik_ln = NULL, *pr = NULL, *at_o = NULL, *scores = NULL;
    uint8_t *ikc8 = NULL;
    float *ikcs = NULL;
    int32_t *skeys = NULL;
    // MoE
    float *gl = NULL, *zl = NULL, *zc = NULL, *zinv = NULL, *zn = NULL, *eo = NULL, *hp = NULL, *wts = NULL, *rws = NULL;
    float *d2 = NULL, *dzn = NULL, *dzc = NULL, *dzl = NULL, *dgl = NULL, *dshort = NULL, *row = NULL, *tmpv = NULL;
    int32_t *win = NULL;
    nc_q8_block *zq = NULL, *hq = NULL;

    const int H_g = sh->gdp_qk_heads, K_g = sh->gdp_qk_dim, V_g = sh->gdp_v_dim;
    const int qdim_g = H_g * K_g, kdim_g = 3 * qdim_g, vdim_g = 3 * H_g * V_g, cdim_g = qdim_g + kdim_g + vdim_g;
    const int gdim = H_g * V_g;
    const int nh = sh->n_head, hd = sh->head_dim, ih = sh->idx_heads, id = sh->idx_dim, itop = sh->idx_topk;
    const int gw = hd < 128 ? hd : 128;
    const int E = sh->n_expert, K_u = sh->n_expert_used, lat = sh->moe_latent, n_ff_e = sh->n_ff_exp;
    const int n_ff = sh->n_ff_dense;

    NC_BW_ALLOC(H_in, 3u * TD);
    memcpy(H_in, H, sizeof(float) * 3u * TD);
    NC_BW_ALLOC(x_a, TD); NC_BW_ALLOC(u_a, TD); NC_BW_ALLOC(inv_a, T);
    NC_BW_ALLOC(delta, TD); NC_BW_ALLOC(scr, D);
    if (blk->ffn == 'E') {
        NC_BW_ALLOC(short_b, TD); NC_BW_ALLOC(u_s, TD); NC_BW_ALLOC(inv_s, T);
        nc_bw_hc_read(H, (const uint16_t *)blk->hc_moe_read.t->data, (const uint16_t *)blk->ffn_pre_exp_norm.t->data,
                      short_b, u_s, inv_s, eps, D, T);
    }
    nc_bw_hc_read(H, (const uint16_t *)blk->hc_attn_read.t->data, (const uint16_t *)blk->attn_norm.t->data, x_a, u_a,
                  inv_a, eps, D, T);

    // ---------------------------------------------------------------- mixer forward
    if (blk->mixer == 'M') {
        NC_BW_ALLOC(q_b, (size_t)T * qdim_g); NC_BW_ALLOC(k_b, (size_t)T * kdim_g); NC_BW_ALLOC(v_b, (size_t)T * vdim_g);
        NC_BW_ALLOC(g_b, (size_t)T * gdim); NC_BW_ALLOC(al_b, (size_t)T * H_g); NC_BW_ALLOC(be_b, (size_t)T * 3 * H_g);
        nc_bw_mv(rt, m, blk->attn_q.t,    x_a, q_b,  D, qdim_g,  T);
        nc_bw_mv(rt, m, blk->attn_k.t,    x_a, k_b,  D, kdim_g,  T);
        nc_bw_mv(rt, m, blk->attn_v.t,    x_a, v_b,  D, vdim_g,  T);
        nc_bw_mv(rt, m, blk->attn_gate.t, x_a, g_b,  D, gdim,    T);
        nc_bw_mv(rt, m, blk->ssm_alpha.t, x_a, al_b, D, H_g,     T);
        nc_bw_mv(rt, m, blk->ssm_beta.t,  x_a, be_b, D, 3 * H_g, T);
        NC_LORA(b, LW_Q,     q_b,  qdim_g,  x_a, D, T);
        NC_LORA(b, LW_K,     k_b,  kdim_g,  x_a, D, T);
        NC_LORA(b, LW_V,     v_b,  vdim_g,  x_a, D, T);
        NC_LORA(b, LW_ZGATE, g_b,  gdim,    x_a, D, T);
        NC_LORA(b, LW_ALPHA, al_b, H_g,     x_a, D, T);
        NC_LORA(b, LW_BETA,  be_b, 3 * H_g, x_a, D, T);

        NC_BW_ALLOC(acc, (size_t)T * cdim_g); NC_BW_ALLOC(cvo, (size_t)T * cdim_g);
        const uint16_t *cw = (const uint16_t *)blk->ssm_conv1d.t->data;
        for (int c = 0; c < cdim_g; c++) {   // the causal depthwise conv from a zero history (position 0)
            float w0 = bf16_to_f32(cw[c * 4 + 0]), w1 = bf16_to_f32(cw[c * 4 + 1]);
            float w2 = bf16_to_f32(cw[c * 4 + 2]), w3 = bf16_to_f32(cw[c * 4 + 3]);
            float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
            for (int t = 0; t < T; t++) {
                float zt = (c < qdim_g) ? q_b[(size_t)t * qdim_g + c]
                         : (c < qdim_g + kdim_g) ? k_b[(size_t)t * kdim_g + (c - qdim_g)]
                         : v_b[(size_t)t * vdim_g + (c - qdim_g - kdim_g)];
                float a = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * zt));
                acc[(size_t)t * cdim_g + c] = a;
                cvo[(size_t)t * cdim_g + c] = nc_silu_val(a);
                h0 = h1; h1 = h2; h2 = zt;
            }
        }
        NC_BW_ALLOC(qn, (size_t)T * qdim_g); NC_BW_ALLOC(kn, (size_t)T * kdim_g); NC_BW_ALLOC(vn, (size_t)T * vdim_g);
        NC_BW_ALLOC(dec, (size_t)T * H_g); NC_BW_ALLOC(bet, (size_t)T * 3 * H_g);
        NC_BW_ALLOC(qsc, (size_t)T * H_g); NC_BW_ALLOC(ksc, (size_t)T * 3 * H_g);
        const float *sa = (const float *)blk->ssm_a.t->data;
        const uint16_t *sdt = (const uint16_t *)blk->ssm_dt.t->data;
        for (int t = 0; t < T; t++) {
            const float *cr = cvo + (size_t)t * (size_t)cdim_g;
            for (int h = 0; h < H_g; h++) {
                const float *qs = cr + h * K_g;
                float *qd = qn + ((size_t)t * (size_t)H_g + (size_t)h) * (size_t)K_g;
                double qss = 0.0;
                for (int p = 0; p < K_g; p++) qss += (double)qs[p] * (double)qs[p];
                float qsc_v = 1.0f / (sqrtf((float)qss + 1e-6f) * sqrtf((float)K_g));
                qsc[t * H_g + h] = qsc_v;
                for (int p = 0; p < K_g; p++) qd[p] = qs[p] * qsc_v;
                for (int u = 0; u < 3; u++) {
                    const float *ks = cr + qdim_g + (u * H_g + h) * K_g;
                    float *kd = kn + (((size_t)t * 3u + (size_t)u) * (size_t)H_g + (size_t)h) * (size_t)K_g;
                    double kss = 0.0;
                    for (int p = 0; p < K_g; p++) kss += (double)ks[p] * (double)ks[p];
                    float ksc_v = 1.0f / sqrtf((float)kss + 1e-6f);
                    ksc[(t * 3 + u) * H_g + h] = ksc_v;
                    for (int p = 0; p < K_g; p++) kd[p] = ks[p] * ksc_v;
                    const float *vs = cr + qdim_g + kdim_g + (u * H_g + h) * V_g;
                    float *vd = vn + (((size_t)t * 3u + (size_t)u) * (size_t)H_g + (size_t)h) * (size_t)V_g;
                    memcpy(vd, vs, sizeof(float) * (size_t)V_g);
                    bet[(t * 3 + u) * H_g + h] = nc_sigmoid_val(be_b[t * 3 * H_g + u * H_g + h]);
                }
                float g_val = sa[h] * nc_softplus_val(al_b[t * H_g + h] + bf16_to_f32(sdt[h]));
                dec[t * H_g + h] = p_expf(g_val);
            }
        }
        // the recurrence a token at a time (nc_gdp_step_ref_cpu's arithmetic), keeping each token's state, S q, the
        // gated output before its RMSNorm and that norm's 1/rms
        const size_t SL = (size_t)V_g * (size_t)K_g;
        NC_BW_ALLOC(S_all, (size_t)T * (size_t)H_g * SL);
        NC_BW_ALLOC(yq, (size_t)T * gdim); NC_BW_ALLOC(oz, (size_t)T * gdim); NC_BW_ALLOC(oinv, (size_t)T * H_g);
        NC_BW_ALLOC(o_b, (size_t)T * gdim);
        {
            float *S = NULL;
            NC_BW_ALLOC(S, (size_t)H_g * SL);
            const uint16_t *nw_all = (const uint16_t *)blk->ssm_norm.t->data;
            const int ck = K_g >> 5;
            for (int t = 0; t < T; t++) {
                for (int h = 0; h < H_g; h++) {
                    float *Sh = S + (size_t)h * SL;
                    const float dv = dec[t * H_g + h];
                    for (size_t i = 0; i < SL; i++) Sh[i] = Sh[i] * dv;
                    for (int u = 0; u < 3; u++) {
                        const float *ku = kn + (((size_t)t * 3u + (size_t)u) * (size_t)H_g + (size_t)h) * (size_t)K_g;
                        const float *vu = vn + (((size_t)t * 3u + (size_t)u) * (size_t)H_g + (size_t)h) * (size_t)V_g;
                        const float bv = bet[(t * 3 + u) * H_g + h];
                        for (int uv = 0; uv < V_g; uv++) {
                            float *srow = Sh + (size_t)uv * (size_t)K_g;
                            float lane_sum[32];
                            for (int l = 0; l < 32; l++) {
                                float ps = 0.0f;
                                for (int c = 0; c < ck; c++) ps = ps + (srow[c * 32 + l] * ku[c * 32 + l]);
                                lane_sum[l] = ps;
                            }
                            for (int off = 16; off > 0; off >>= 1)
                                for (int l = 0; l < off; l++) lane_sum[l] = lane_sum[l] + lane_sum[l + off];
                            float err = (vu[uv] - lane_sum[0]) * bv;
                            for (int col = 0; col < K_g; col++) srow[col] = srow[col] + (err * ku[col]);
                        }
                    }
                    const float *qh = qn + ((size_t)t * (size_t)H_g + (size_t)h) * (size_t)K_g;
                    const float *gh = g_b + ((size_t)t * (size_t)H_g + (size_t)h) * (size_t)V_g;
                    float *ozh = oz + ((size_t)t * (size_t)H_g + (size_t)h) * (size_t)V_g;
                    float *yh = yq + ((size_t)t * (size_t)H_g + (size_t)h) * (size_t)V_g;
                    double ss = 0.0;
                    for (int uv = 0; uv < V_g; uv++) {
                        const float *srow = Sh + (size_t)uv * (size_t)K_g;
                        float lane_sum[32];
                        for (int l = 0; l < 32; l++) {
                            float ps = 0.0f;
                            for (int c = 0; c < ck; c++) ps = ps + (srow[c * 32 + l] * qh[c * 32 + l]);
                            lane_sum[l] = ps;
                        }
                        for (int off = 16; off > 0; off >>= 1)
                            for (int l = 0; l < off; l++) lane_sum[l] = lane_sum[l] + lane_sum[l + off];
                        yh[uv] = lane_sum[0];
                        float val = lane_sum[0] * nc_silu_val(gh[uv]);
                        ozh[uv] = val;
                        ss += (double)val * (double)val;
                    }
                    float inv_rms = 1.0f / sqrtf((float)(ss / (double)V_g) + eps);
                    oinv[t * H_g + h] = inv_rms;
                    float *odst = o_b + ((size_t)t * (size_t)H_g + (size_t)h) * (size_t)V_g;
                    const uint16_t *nw = nw_all + h * V_g;
                    for (int uv = 0; uv < V_g; uv++) odst[uv] = (ozh[uv] * inv_rms) * bf16_to_f32(nw[uv]);
                    memcpy(S_all + ((size_t)t * (size_t)H_g + (size_t)h) * SL, Sh, sizeof(float) * SL);
                }
            }
            free(S);
        }
        nc_bw_mv(rt, m, blk->attn_output.t, o_b, delta, gdim, D, T);
        NC_LORA(b, LW_O, delta, D, o_b, gdim, T);
    } else {
        // Sparse-MQA: q/k/v, the indexer key, the window's FP8 caches, the indexer's selection, the attention
        NC_BW_ALLOC(q_b, (size_t)T * nh * hd); NC_BW_ALLOC(k_b, (size_t)T * hd); NC_BW_ALLOC(v_b, (size_t)T * hd);
        NC_BW_ALLOC(ik_raw, (size_t)T * id); NC_BW_ALLOC(ik_ln, (size_t)T * id);
        nc_bw_mv(rt, m, blk->attn_q.t, x_a, q_b, D, nh * hd, T);
        nc_bw_mv(rt, m, blk->attn_k.t, x_a, k_b, D, hd,      T);
        nc_bw_mv(rt, m, blk->attn_v.t, x_a, v_b, D, hd,      T);
        NC_LORA(b, LW_Q, q_b, nh * hd, x_a, D, T);
        NC_LORA(b, LW_K, k_b, hd,      x_a, D, T);
        NC_LORA(b, LW_V, v_b, hd,      x_a, D, T);
        nc_bw_mv(rt, m, blk->idx_wk.t, x_a, ik_raw, D, id, T);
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
        }
        // k^ and v^: the cache's dequantized rows (FP8 with two group scales each; the attention reads these), or the
        // rows themselves in exact mode; the indexer keys FP8 with one scale
        NC_BW_ALLOC(kh, (size_t)T * hd); NC_BW_ALLOC(vh, (size_t)T * hd);
        NC_BW_ALLOC(ikc8, (size_t)T * id); NC_BW_ALLOC(ikcs, T);
        for (int t = 0; t < T; t++) {
            const float *kt = k_b + (size_t)t * hd, *vt = v_b + (size_t)t * hd, *ikt = ik_ln + (size_t)t * id;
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
            float sc0 = nc_fp8_group_scale_cpu(ka0), sc1 = (hd > gw) ? nc_fp8_group_scale_cpu(ka1) : 0.0f;
            float sc2 = nc_fp8_group_scale_cpu(va0), sc3 = (hd > gw) ? nc_fp8_group_scale_cpu(va1) : 0.0f;
            float sci = nc_fp8_group_scale_cpu(ia);
            float isc0 = sc0 != 0.0f ? (1.0f / sc0) : 0.0f, isc1 = sc1 != 0.0f ? (1.0f / sc1) : 0.0f;
            float isc2 = sc2 != 0.0f ? (1.0f / sc2) : 0.0f, isc3 = sc3 != 0.0f ? (1.0f / sc3) : 0.0f;
            float isci = sci != 0.0f ? (1.0f / sci) : 0.0f;
            for (int d = 0; d < hd; d++) {
                uint8_t k8 = nc_f32_to_e4m3fn_cpu(kt[d] * (d >= gw ? isc1 : isc0));
                uint8_t v8 = nc_f32_to_e4m3fn_cpu(vt[d] * (d >= gw ? isc3 : isc2));
                kh[(size_t)t * hd + d] = exact ? kt[d] : nc_e4m3fn_to_f32_cpu(k8) * (d >= gw ? sc1 : sc0);
                vh[(size_t)t * hd + d] = exact ? vt[d] : nc_e4m3fn_to_f32_cpu(v8) * (d >= gw ? sc3 : sc2);
            }
            ikcs[t] = sci;
            for (int d = 0; d < id; d++) ikc8[(size_t)t * id + d] = nc_f32_to_e4m3fn_cpu(ikt[d] * isci);
        }
        NC_BW_ALLOC(skeys, (size_t)T * (itop > 0 ? itop : 1));
        NC_BW_ALLOC(scores, T + 1);
        const bool frozen = exact && rt->bw_keys[b] && rt->bw_T == T;
        if (frozen) {
            memcpy(skeys, rt->bw_keys[b], sizeof(int32_t) * (size_t)T * (size_t)itop);
        } else if (itop < T) {   // positions past the indexer's window select their keys (as the forward does)
            const int t_sp0 = itop, n_q = T - t_sp0;
            float *u_ln = NULL, *q_raw = NULL, *w_raw = NULL;
            u_ln = nc_bw_calloc((size_t)n_q * D, sizeof *u_ln, &requested);
            q_raw = nc_bw_calloc((size_t)n_q * ih * id, sizeof *q_raw, &requested);
            w_raw = nc_bw_calloc((size_t)n_q * ih, sizeof *w_raw, &requested);
            if (!u_ln || !q_raw || !w_raw) { free(u_ln); free(q_raw); free(w_raw); ok = false; goto done; }
            const uint16_t *qw_b = (const uint16_t *)blk->idx_q_norm_w.t->data;
            const uint16_t *qb_b = (const uint16_t *)blk->idx_q_norm_b.t->data;
            for (int qi = 0; qi < n_q; qi++) {
                const float *xi = x_a + (size_t)(t_sp0 + qi) * (size_t)D;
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
            nc_bw_mv(rt, m, blk->idx_wq_b.t, u_ln, q_raw, D, ih * id, n_q);
            nc_bw_mv(rt, m, blk->idx_proj.t, x_a + (size_t)t_sp0 * (size_t)D, w_raw, D, ih, n_q);
            float inv_sqrt = 1.0f / sqrtf((float)(ih * id));
            for (int qi = 0; qi < n_q; qi++) {
                int t = t_sp0 + qi, slen = t + 1;
                float *w_sc = w_raw + (size_t)qi * ih;
                for (int h = 0; h < ih; h++) {
                    float *qh = q_raw + ((size_t)qi * (size_t)ih + (size_t)h) * (size_t)id;
                    float am = 0.0f;
                    for (int d = 0; d < id; d++) if (fabsf(qh[d]) > am) am = fabsf(qh[d]);
                    float qs = nc_fp8_group_scale_cpu(am);
                    float iqs = qs != 0.0f ? (1.0f / qs) : 0.0f;
                    w_sc[h] = (w_sc[h] * inv_sqrt) * qs;
                    for (int d = 0; d < id; d++) qh[d] = nc_e4m3fn_to_f32_cpu(nc_f32_to_e4m3fn_cpu(qh[d] * iqs));
                }
                for (int s = 0; s < slen; s++) {
                    float ks = ikcs[s];
                    if (ks == 0.0f) { scores[s] = 0.0f; continue; }
                    const uint8_t *kr = ikc8 + (size_t)s * (size_t)id;
                    float tot = 0.0f;
                    for (int h = 0; h < ih; h++) {
                        const float *qh = q_raw + ((size_t)qi * (size_t)ih + (size_t)h) * (size_t)id;
                        float ls[32];
                        for (int l = 0; l < 32; l++) {
                            float ps = 0.0f;
                            for (int d = l; d < id; d += 32) ps = ps + (qh[d] * nc_e4m3fn_to_f32_cpu(kr[d]));
                            ls[l] = ps;
                        }
                        for (int off = 16; off > 0; off >>= 1)
                            for (int l = 0; l < off; l++) ls[l] = ls[l] + ls[l + off];
                        if (ls[0] > 0.0f) tot = tot + (w_sc[h] * ls[0]);
                    }
                    scores[s] = tot * ks;
                }
                nc_dsa_topk_select_cpu(scores, skeys + (size_t)t * (size_t)itop, slen, itop);
            }
            free(u_ln); free(q_raw); free(w_raw);
        }
        if (exact && !frozen) {   // keep this call's selections for the next (exact mode's finite differences)
            free(rt->bw_keys[b]);
            rt->bw_keys[b] = malloc(sizeof(int32_t) * (size_t)T * (size_t)itop);
            if (!rt->bw_keys[b]) { ok = false; goto done; }
            memcpy(rt->bw_keys[b], skeys, sizeof(int32_t) * (size_t)T * (size_t)itop);
        }
        // the attention, keeping each head's probabilities (p = e * inv_z, e = exp(score - max))
        const int nk_max = T < itop ? T : itop;
        NC_BW_ALLOC(pr, (size_t)T * nh * (nk_max > 0 ? nk_max : 1));
        NC_BW_ALLOC(at_o, (size_t)T * nh * hd);
        const float scale = 1.0f / sqrtf((float)hd);
        for (int t = 0; t < T; t++) {
            int slen = t + 1;
            bool is_sp = slen > itop;
            int n_keys = is_sp ? itop : slen;
            const int32_t *tk = skeys + (size_t)t * (size_t)itop;
            for (int h = 0; h < nh; h++) {
                const float *qh = q_b + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd;
                float gm = -1e38f;
                for (int i = 0; i < n_keys; i++) {
                    int tau = is_sp ? tk[i] : i;
                    const float *kt = kh + (size_t)tau * (size_t)hd;
                    float lane_s[32];
                    for (int l = 0; l < 32; l++) {
                        float ps = 0.0f;
                        for (int d = l; d < hd; d += 32) ps = ps + (qh[d] * kt[d]);
                        lane_s[l] = ps;
                    }
                    for (int off = 16; off > 0; off >>= 1)
                        for (int l = 0; l < off; l++) lane_s[l] = lane_s[l] + lane_s[l + off];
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
                float *ph = pr + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)nk_max;
                for (int i = 0; i < n_keys; i++) ph[i] = scores[i] * inv_z;
                float *odst = at_o + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)hd;
                for (int d = 0; d < hd; d++) {
                    float a = 0.0f;
                    for (int i = 0; i < n_keys; i++) {
                        int tau = is_sp ? tk[i] : i;
                        a = a + (scores[i] * vh[(size_t)tau * (size_t)hd + (size_t)d]);
                    }
                    odst[d] = a * inv_z;
                }
            }
        }
        nc_bw_mv(rt, m, blk->attn_output.t, at_o, delta, nh * hd, D, T);
        NC_LORA(b, LW_O, delta, D, at_o, nh * hd, T);
    }
    nc_cpu_hc_write(H, delta, (const float *)blk->hc_attn_mix.t->data, (const uint16_t *)blk->hc_attn_write.t->data,
                    D, T);
    NC_BW_ALLOC(H_mid, 3u * TD);
    memcpy(H_mid, H, sizeof(float) * 3u * TD);
    // ---------------------------------------------------------------- FFN forward
    if (blk->ffn) {
        NC_BW_ALLOC(x_f, TD); NC_BW_ALLOC(u_f, TD); NC_BW_ALLOC(inv_f, T);
        nc_bw_hc_read(H, (const uint16_t *)blk->hc_ffn_read.t->data, (const uint16_t *)blk->ffn_norm.t->data, x_f, u_f,
                      inv_f, eps, D, T);
    }
    if (blk->ffn == '-') {
        NC_BW_ALLOC(ffp, (size_t)T * n_ff); NC_BW_ALLOC(ffa, (size_t)T * n_ff);
        nc_bw_mv(rt, m, blk->ffn_up.t, x_f, ffp, D, n_ff, T);
        NC_LORA(b, LW_UP, ffp, n_ff, x_f, D, T);
        for (size_t i = 0; i < (size_t)T * n_ff; i++) ffa[i] = nc_clamped_relu2_scalar(ffp[i]);
        nc_bw_mv(rt, m, blk->ffn_down.t, ffa, delta, n_ff, D, T);
        NC_LORA(b, LW_DOWN, delta, D, ffa, n_ff, T);
        nc_cpu_hc_write(H, delta, (const float *)blk->hc_ffn_mix.t->data, (const uint16_t *)blk->hc_ffn_write.t->data,
                        D, T);
    } else if (blk->ffn == 'E') {
        NC_BW_ALLOC(ffp, (size_t)T * n_ff_e); NC_BW_ALLOC(ffa, (size_t)T * n_ff_e);
        nc_bw_mv(rt, m, blk->ffn_up_shexp.t, x_f, ffp, D, n_ff_e, T);
        NC_LORA(b, LW_UP, ffp, n_ff_e, x_f, D, T);
        for (size_t i = 0; i < (size_t)T * n_ff_e; i++) ffa[i] = nc_clamped_relu2_scalar(ffp[i]);
        nc_bw_mv(rt, m, blk->ffn_down_shexp.t, ffa, delta, n_ff_e, D, T);
        NC_LORA(b, LW_DOWN, delta, D, ffa, n_ff_e, T);

        NC_BW_ALLOC(gl, (size_t)T * E); NC_BW_ALLOC(zl, (size_t)T * lat);
        nc_bw_mv(rt, m, blk->ffn_gate_inp.t, short_b, gl, D, E, T);
        nc_bw_mv(rt, m, blk->ffn_latent_down.t, short_b, zl, D, lat, T);
        NC_BW_ALLOC(zq, (size_t)T * (lat >> 5)); NC_BW_ALLOC(hq, (size_t)(n_ff_e >> 5));
        nc_quantize_q8_cpu(zl, zq, lat, T);
        // the selection (the bias-shifted sigmoid scores' top K, frozen in exact mode) and the renormalized weights
        NC_BW_ALLOC(win, (size_t)T * K_u); NC_BW_ALLOC(wts, (size_t)T * K_u); NC_BW_ALLOC(rws, (size_t)T * K_u);
        const float *rb = (const float *)blk->exp_probs_b.t->data;
        const bool wfrozen = exact && rt->bw_win[b] && rt->bw_T == T;
        for (int t = 0; t < T; t++) {
            float sc[NEMOCHONK_MAX_EXPERTS], sel[NEMOCHONK_MAX_EXPERTS];
            for (int e = 0; e < E; e++) {
                sc[e] = nc_sigmoid_val(gl[t * E + e]);
                sel[e] = sc[e] + rb[e];
            }
            float wsum = 0.0f;
            for (int k = 0; k < K_u; k++) {
                int be = -1;
                if (wfrozen) {
                    be = rt->bw_win[b][t * K_u + k];
                } else {
                    float bv = -1e38f;
                    for (int e = 0; e < E; e++) if (sel[e] > bv) { bv = sel[e]; be = e; }
                }
                if (be < 0 || be >= E) {
                    fprintf(stderr, "error: nemochonk backward could not select an expert in block %d\n", b);
                    ok = false;
                    goto done;
                }
                win[t * K_u + k] = be;
                sel[be] = -1e38f;
                rws[t * K_u + k] = sc[be];
                wsum = wsum + rws[t * K_u + k];
            }
            float inv_w = wsum > 0.0f ? (sh->routed_scale / wsum) : 0.0f;
            for (int k = 0; k < K_u; k++) wts[t * K_u + k] = rws[t * K_u + k] * inv_w;
        }
        if (exact && !wfrozen) {
            free(rt->bw_win[b]);
            rt->bw_win[b] = malloc(sizeof(int32_t) * (size_t)T * (size_t)K_u);
            if (!rt->bw_win[b]) { ok = false; goto done; }
            memcpy(rt->bw_win[b], win, sizeof(int32_t) * (size_t)T * (size_t)K_u);
        }
        // the experts (the warm workers' arithmetic: W1 on the canonical Q8 input with the activation, its output
        // requantized, W2): keeping each pick's pre-activation and output
        NC_BW_ALLOC(hp, (size_t)T * K_u * n_ff_e); NC_BW_ALLOC(eo, (size_t)T * K_u * lat);
        NC_BW_ALLOC(row, (n_ff_e > lat ? n_ff_e : lat) + 32); NC_BW_ALLOC(tmpv, n_ff_e + 32);
        const uint16_t *pm = &sh->perm[b * NEMOCHONK_MAX_EXPERTS];
        if (m->train_dev && !exact)
            NC_BW_TRY(nc_bw_experts_fwd_dev(rt, m, b, pm, win, T, K_u, E, lat, n_ff_e, zq, hp, eo, &requested));
        else for (int t = 0; t < T; t++)
            for (int k = 0; k < K_u; k++) {
                const int slot = (int)pm[win[t * K_u + k]];
                const int et = nc_host_expert_type(rt, b, slot);
                const uint8_t *w1 = nc_host_expert_ptr(rt, b, false, slot), *w2 = nc_host_expert_ptr(rt, b, true, slot);
                float *hpk = hp + ((size_t)t * K_u + k) * (size_t)n_ff_e;
                float *eok = eo + ((size_t)t * K_u + k) * (size_t)lat;
                if (exact) {
                    nc_bw_mxfp4_mv_f32(w1, et, zl + (size_t)t * lat, hpk, lat, n_ff_e, row);
                    for (int i = 0; i < n_ff_e; i++) tmpv[i] = nc_clamped_relu2_scalar(hpk[i]);
                    nc_bw_mxfp4_mv_f32(w2, et, tmpv, eok, n_ff_e, lat, row);
                } else {
                    const nc_q8_block *zp = zq + (size_t)t * (size_t)(lat >> 5);
                    float *hp_ptr = hpk, *h_ptr = tmpv;
                    nc_routed_matmm_q8_simd(et, w1, &zp, &hp_ptr, 1, lat, n_ff_e, false);
                    nc_routed_matmm_q8_simd(et, w1, &zp, &h_ptr, 1, lat, n_ff_e, true);
                    nc_quantize_q8_cpu(tmpv, hq, n_ff_e, 1);
                    const nc_q8_block *hqp = hq;
                    nc_routed_matmm_q8_simd(et, w2, &hqp, &eok, 1, n_ff_e, lat, false);
                }
            }
        NC_BW_ALLOC(zc, (size_t)T * lat); NC_BW_ALLOC(zinv, T); NC_BW_ALLOC(zn, (size_t)T * lat);
        for (int t = 0; t < T; t++) {
            float *z = zc + (size_t)t * (size_t)lat;
            for (int d = 0; d < lat; d++) {
                float a = 0.0f;
                for (int k = 0; k < K_u; k++) a = a + (wts[t * K_u + k] * eo[((size_t)t * K_u + k) * (size_t)lat + (size_t)d]);
                z[d] = a;
            }
        }
        nc_cpu_rmsnorm(zc, (const uint16_t *)blk->ffn_routed_norm.t->data, zn, eps, lat, T);
        for (int t = 0; t < T; t++) {   // the routed norm's 1/rms, for its adjoint
            const float *z = zc + (size_t)t * (size_t)lat;
            double ss = 0.0;
            for (int d = 0; d < lat; d++) ss += (double)z[d] * (double)z[d];
            zinv[t] = 1.0f / sqrtf((float)(ss / (double)lat) + eps);
        }
        NC_BW_ALLOC(d2, TD);
        nc_bw_mv(rt, m, blk->ffn_latent_up.t, zn, d2, lat, D, T);
        for (size_t i = 0; i < TD; i++) delta[i] = delta[i] + d2[i];
        nc_cpu_hc_write(H, delta, (const float *)blk->hc_ffn_mix.t->data, (const uint16_t *)blk->hc_ffn_write.t->data,
                        D, T);
    }
    if (!dH) goto done;

    // ================================================================ adjoint
    NC_BW_ALLOC(dd, TD); NC_BW_ALLOC(dx, TD);
    if (blk->ffn) {
        nc_bw_hc_write_adj((const float *)blk->hc_ffn_mix.t->data, (const uint16_t *)blk->hc_ffn_write.t->data, dH, dd,
                           D, T);   // dH: now on H_mid
        if (blk->ffn == 'E') {
            // routed: delta2 = latent_up(rmsnorm(sum_k w_k e_k)); e_k = W2 act(W1 z) on z = latent_down(short)
            NC_BW_ALLOC(dzn, (size_t)T * lat); NC_BW_ALLOC(dzc, (size_t)T * lat); NC_BW_ALLOC(dzl, (size_t)T * lat);
            NC_BW_ALLOC(dgl, (size_t)T * E); NC_BW_ALLOC(dshort, TD);
            NC_BW_TRY(nc_bw_mvt(rt, m, false, blk->ffn_latent_up.t, dd, dzn, lat, D, T));
            for (int t = 0; t < T; t++)
                nc_bw_rms_adj(zc + (size_t)t * lat, zinv[t], (const uint16_t *)blk->ffn_routed_norm.t->data,
                              dzn + (size_t)t * lat, dzc + (size_t)t * lat, lat);
            float *dek = NULL, *dhk = NULL;
            dek = nc_bw_calloc((size_t)lat, sizeof *dek, &requested);
            dhk = nc_bw_calloc((size_t)n_ff_e, sizeof *dhk, &requested);
            if (!dek || !dhk) { free(dek); free(dhk); ok = false; goto done; }
            const uint16_t *pm = &sh->perm[b * NEMOCHONK_MAX_EXPERTS];
            const bool devx = m->train_dev && !exact;
            for (int t = 0; t < T && ok; t++) {
                float dw[NEMOCHONK_MAX_EXPERTS];
                const float *dz = dzc + (size_t)t * lat;
                for (int k = 0; k < K_u; k++) {
                    const float *eok = eo + ((size_t)t * K_u + k) * (size_t)lat;
                    double a = 0.0;
                    for (int d = 0; d < lat; d++) a += (double)eok[d] * (double)dz[d];
                    dw[k] = (float)a;
                    // the expert: de = w_k dz; dh = act'(h_pre) * W2^T de; dz_lat += W1^T dh (Q8 straight through);
                    // in device mode batched after this loop (nc_bw_experts_bwd_dev)
                    if (devx) continue;
                    for (int d = 0; d < lat; d++) dek[d] = wts[t * K_u + k] * dz[d];
                    const int slot = (int)pm[win[t * K_u + k]];
                    const int et = nc_host_expert_type(rt, b, slot);
                    gguf_tensor v1 = nc_bw_view(nc_host_expert_ptr(rt, b, false, slot), et, lat, n_ff_e, b, slot, false);
                    gguf_tensor v2 = nc_bw_view(nc_host_expert_ptr(rt, b, true, slot), et, n_ff_e, lat, b, slot, true);
                    memset(dhk, 0, sizeof(float) * (size_t)n_ff_e);
                    if (!nc_bw_mvt(rt, m, true, &v2, dek, dhk, n_ff_e, lat, 1)) { ok = false; break; }
                    const float *hpk = hp + ((size_t)t * K_u + k) * (size_t)n_ff_e;
                    for (int i = 0; i < n_ff_e; i++) dhk[i] *= nc_bw_relu2c_d(hpk[i]);
                    if (!nc_bw_mvt(rt, m, true, &v1, dhk, dzl + (size_t)t * lat, lat, n_ff_e, 1)) { ok = false; break; }
                }
                if (!ok) break;
                // w_k = rs * r_k / S (r = sigmoid of the selected logits, S their sum): dr_j = rs/S (dw_j - sum_k w_k dw_k / rs)
                float S = 0.0f;
                for (int k = 0; k < K_u; k++) S = S + rws[t * K_u + k];
                if (S > 0.0f) {
                    double wd = 0.0;
                    for (int k = 0; k < K_u; k++) wd += (double)wts[t * K_u + k] * (double)dw[k];
                    for (int k = 0; k < K_u; k++) {
                        double dr = (double)sh->routed_scale / (double)S * (double)dw[k] - wd / (double)S;
                        float r = rws[t * K_u + k];
                        dgl[t * E + win[t * K_u + k]] += (float)(dr * (double)r * (1.0 - (double)r));
                    }
                }
            }
            free(dek); free(dhk);
            if (!ok) goto done;
            if (devx) NC_BW_TRY(nc_bw_experts_bwd_dev(rt, m, b, pm, win, wts, T, K_u, E, lat, n_ff_e, dzc, hp, dzl, &requested));
            NC_BW_TRY(nc_bw_mvt(rt, m, false, blk->ffn_gate_inp.t, dgl, dshort, D, E, T));
            NC_BW_TRY(nc_bw_mvt(rt, m, false, blk->ffn_latent_down.t, dzl, dshort, D, lat, T));
            // the shared expert
            NC_BW_ALLOC(dffa, (size_t)T * n_ff_e); NC_BW_ALLOC(dffp, (size_t)T * n_ff_e);
            NC_BW_TRY(nc_bw_site(rt, m, b, LW_DOWN, blk->ffn_down_shexp.t, ffa, dd, dffa, n_ff_e, D, T));
            for (size_t i = 0; i < (size_t)T * n_ff_e; i++) dffp[i] = dffa[i] * nc_bw_relu2c_d(ffp[i]);
            NC_BW_TRY(nc_bw_site(rt, m, b, LW_UP, blk->ffn_up_shexp.t, x_f, dffp, dx, D, n_ff_e, T));
        } else {
            NC_BW_ALLOC(dffa, (size_t)T * n_ff); NC_BW_ALLOC(dffp, (size_t)T * n_ff);
            NC_BW_TRY(nc_bw_site(rt, m, b, LW_DOWN, blk->ffn_down.t, ffa, dd, dffa, n_ff, D, T));
            for (size_t i = 0; i < (size_t)T * n_ff; i++) dffp[i] = dffa[i] * nc_bw_relu2c_d(ffp[i]);
            NC_BW_TRY(nc_bw_site(rt, m, b, LW_UP, blk->ffn_up.t, x_f, dffp, dx, D, n_ff, T));
        }
        nc_bw_hc_read_adj(u_f, inv_f, (const uint16_t *)blk->hc_ffn_read.t->data, (const uint16_t *)blk->ffn_norm.t->data,
                          dx, dH, D, T, scr);
    }

    // mixer: H_mid = M H_in + w delta
    nc_bw_hc_write_adj((const float *)blk->hc_attn_mix.t->data, (const uint16_t *)blk->hc_attn_write.t->data, dH, dd,
                       D, T);   // dH: now on H_in
    memset(dx, 0, sizeof(float) * TD);
    if (blk->mixer == 'M') {
        NC_BW_ALLOC(dqn, (size_t)T * qdim_g); NC_BW_ALLOC(dkn, (size_t)T * kdim_g); NC_BW_ALLOC(dvn, (size_t)T * vdim_g);
        NC_BW_ALLOC(ddec, (size_t)T * H_g); NC_BW_ALLOC(dbet, (size_t)T * 3 * H_g); NC_BW_ALLOC(dg_b, (size_t)T * gdim);
        NC_BW_ALLOC(d_o, (size_t)T * gdim);
        NC_BW_ALLOC(dy, (size_t)T * gdim);
        if (!nc_bw_site(rt, m, b, LW_O, blk->attn_output.t, o_b, dd, d_o, gdim, D, T)) {
            ok = false; goto done;
        }
        // the gated per-head RMSNorm: o = rmsnorm(y * silu(g)) * w
        {
            const uint16_t *nw_all = (const uint16_t *)blk->ssm_norm.t->data;
            for (int t = 0; t < T; t++)
                for (int h = 0; h < H_g; h++) {
                    const size_t base = ((size_t)t * H_g + h) * (size_t)V_g;
                    // The gate gradient can reuse its zeroed slice for the norm adjoint.
                    float *doz = dg_b + base;
                    nc_bw_rms_adj(oz + base, oinv[t * H_g + h], nw_all + h * V_g, d_o + base, doz, V_g);
                    for (int uv = 0; uv < V_g; uv++) {
                        const float g = g_b[base + uv];
                        dy[base + uv] = doz[uv] * nc_silu_val(g);
                        dg_b[base + uv] = doz[uv] * yq[base + uv] * nc_bw_silu_d(g);
                    }
                }
        }
        free(d_o); d_o = NULL;
        // the recurrence in reverse time, a head at a time: dS carries the gradient on the state after each token
        const size_t SL = (size_t)V_g * (size_t)K_g;
        NC_BW_ALLOC(dS, SL); NC_BW_ALLOC(Su, 3u * SL); NC_BW_ALLOC(ers, 3u * (size_t)V_g); NC_BW_ALLOC(prj, 3u * (size_t)V_g);
        for (int h = 0; h < H_g; h++) {
            memset(dS, 0, sizeof(float) * SL);
            for (int t = T - 1; t >= 0; t--) {
                const float *St = S_all + ((size_t)t * H_g + h) * SL;
                const float *Sp = t > 0 ? S_all + ((size_t)(t - 1) * H_g + h) * SL : NULL;
                const float *qh = qn + ((size_t)t * H_g + h) * (size_t)K_g;
                const float *dyh = dy + ((size_t)t * H_g + h) * (size_t)V_g;
                float *dqh = dqn + ((size_t)t * H_g + h) * (size_t)K_g;
                // y = S_t q
                for (int uv = 0; uv < V_g; uv++)
                    for (int col = 0; col < K_g; col++) {
                        dS[(size_t)uv * K_g + col] += dyh[uv] * qh[col];
                        dqh[col] += St[(size_t)uv * K_g + col] * dyh[uv];
                    }
                // the token again from S_{t-1}: the state before each Householder step, its projection and error
                const float dv = dec[t * H_g + h];
                for (size_t i = 0; i < SL; i++) Su[i] = Sp ? Sp[i] * dv : 0.0f;
                for (int u = 0; u < 3; u++) {
                    float *Scur = Su + (size_t)u * SL;
                    const float *ku = kn + (((size_t)t * 3u + u) * H_g + h) * (size_t)K_g;
                    const float *vu = vn + (((size_t)t * 3u + u) * H_g + h) * (size_t)V_g;
                    const float bv = bet[(t * 3 + u) * H_g + h];
                    for (int uv = 0; uv < V_g; uv++) {
                        double p = 0.0;
                        for (int col = 0; col < K_g; col++) p += (double)Scur[(size_t)uv * K_g + col] * (double)ku[col];
                        prj[u * V_g + uv] = (float)p;
                        ers[u * V_g + uv] = (vu[uv] - (float)p) * bv;
                    }
                    if (u < 2) {
                        float *Snext = Su + (size_t)(u + 1) * SL;
                        for (int uv = 0; uv < V_g; uv++)
                            for (int col = 0; col < K_g; col++)
                                Snext[(size_t)uv * K_g + col] = Scur[(size_t)uv * K_g + col] + ers[u * V_g + uv] * ku[col];
                    }
                }
                for (int u = 2; u >= 0; u--) {
                    const float *Scur = Su + (size_t)u * SL;
                    const float *ku = kn + (((size_t)t * 3u + u) * H_g + h) * (size_t)K_g;
                    const float *vu = vn + (((size_t)t * 3u + u) * H_g + h) * (size_t)V_g;
                    float *dku = dkn + (((size_t)t * 3u + u) * H_g + h) * (size_t)K_g;
                    float *dvu = dvn + (((size_t)t * 3u + u) * H_g + h) * (size_t)V_g;
                    const float bv = bet[(t * 3 + u) * H_g + h];
                    double dbv = 0.0;
                    for (int uv = 0; uv < V_g; uv++) {
                        float *dSr = dS + (size_t)uv * K_g;
                        const float *Sr = Scur + (size_t)uv * K_g;
                        double de = 0.0;
                        for (int col = 0; col < K_g; col++) de += (double)dSr[col] * (double)ku[col];
                        const float e = ers[u * V_g + uv];
                        for (int col = 0; col < K_g; col++) dku[col] += dSr[col] * e;   // from err (x) k
                        dvu[uv] += bv * (float)de;
                        dbv += de * (double)(vu[uv] - prj[u * V_g + uv]);
                        const float dp = -bv * (float)de;                               // from err = beta (v - S k)
                        for (int col = 0; col < K_g; col++) {
                            dku[col] += dp * Sr[col];
                            dSr[col] += dp * ku[col];
                        }
                    }
                    dbet[(t * 3 + u) * H_g + h] += (float)dbv;
                }
                // S_0' = dec S_{t-1}
                double dd_ = 0.0;
                if (Sp) for (size_t i = 0; i < SL; i++) dd_ += (double)dS[i] * (double)Sp[i];
                ddec[t * H_g + h] += (float)dd_;
                for (size_t i = 0; i < SL; i++) dS[i] *= dv;
            }
        }
        free(dy); dy = NULL;
        // gates and norms back to the conv outputs, then the conv to the projections
        NC_BW_ALLOC(dal_b, (size_t)T * H_g); NC_BW_ALLOC(dbe_b, (size_t)T * 3 * H_g); NC_BW_ALLOC(dcvo, (size_t)T * cdim_g);
        const float *sa = (const float *)blk->ssm_a.t->data;
        const uint16_t *sdt = (const uint16_t *)blk->ssm_dt.t->data;
        for (int t = 0; t < T; t++) {
            float *dcr = dcvo + (size_t)t * cdim_g;
            const float *cr = cvo + (size_t)t * cdim_g;
            for (int h = 0; h < H_g; h++) {
                // dec = exp(A softplus(alpha + dt)): d alpha = d dec * dec * A * sigmoid(alpha + dt)
                const float a_in = al_b[t * H_g + h] + bf16_to_f32(sdt[h]);
                const float sp_d = a_in > 20.0f ? 1.0f : nc_sigmoid_val(a_in);
                dal_b[t * H_g + h] = ddec[t * H_g + h] * dec[t * H_g + h] * sa[h] * sp_d;
                // q = qs * qsc with qsc = 1 / (|qs|_eps sqrt(K)): dqs = qsc (dq - qs (qs . dq) / (|qs|^2 + 1e-6))
                const float *qs = cr + h * K_g, *dq = dqn + ((size_t)t * H_g + h) * (size_t)K_g;
                double qss = 0.0, qd = 0.0;
                for (int p = 0; p < K_g; p++) { qss += (double)qs[p] * qs[p]; qd += (double)qs[p] * dq[p]; }
                const double rq = (double)((float)qss + 1e-6f);
                for (int p = 0; p < K_g; p++)
                    dcr[h * K_g + p] += (float)((double)qsc[t * H_g + h] * ((double)dq[p] - (double)qs[p] * qd / rq));
                for (int u = 0; u < 3; u++) {
                    const int bi = (t * 3 + u) * H_g + h;
                    const float bv = bet[bi];
                    dbe_b[t * 3 * H_g + u * H_g + h] = dbet[bi] * bv * (1.0f - bv);
                    const float *ks = cr + qdim_g + (u * H_g + h) * K_g;
                    const float *dk = dkn + ((size_t)bi) * (size_t)K_g;
                    double kss = 0.0, kd = 0.0;
                    for (int p = 0; p < K_g; p++) { kss += (double)ks[p] * ks[p]; kd += (double)ks[p] * dk[p]; }
                    const double rk = (double)((float)kss + 1e-6f);
                    for (int p = 0; p < K_g; p++)
                        dcr[qdim_g + (u * H_g + h) * K_g + p] +=
                            (float)((double)ksc[bi] * ((double)dk[p] - (double)ks[p] * kd / rk));
                    const float *dvv = dvn + ((size_t)bi) * (size_t)V_g;
                    for (int p = 0; p < V_g; p++) dcr[qdim_g + kdim_g + (u * H_g + h) * V_g + p] += dvv[p];
                }
            }
        }
        NC_BW_ALLOC(dacc, (size_t)T * cdim_g);
        for (size_t i = 0; i < (size_t)T * cdim_g; i++) dacc[i] = dcvo[i] * nc_bw_silu_d(acc[i]);
        NC_BW_ALLOC(dq_b, (size_t)T * qdim_g); NC_BW_ALLOC(dk_b, (size_t)T * kdim_g); NC_BW_ALLOC(dv_b, (size_t)T * vdim_g);
        const uint16_t *cw = (const uint16_t *)blk->ssm_conv1d.t->data;
        for (int c = 0; c < cdim_g; c++) {   // acc_t = w0 z_{t-3} + w1 z_{t-2} + w2 z_{t-1} + w3 z_t
            float w[4];
            for (int j = 0; j < 4; j++) w[j] = bf16_to_f32(cw[c * 4 + j]);
            for (int t = 0; t < T; t++) {
                float g = 0.0f;
                for (int j = 0; j < 4; j++) {
                    const int ta = t + (3 - j);
                    if (ta < T) g += w[j] * dacc[(size_t)ta * cdim_g + c];
                }
                if (c < qdim_g) dq_b[(size_t)t * qdim_g + c] = g;
                else if (c < qdim_g + kdim_g) dk_b[(size_t)t * kdim_g + (c - qdim_g)] = g;
                else dv_b[(size_t)t * vdim_g + (c - qdim_g - kdim_g)] = g;
            }
        }
        NC_BW_TRY(nc_bw_site(rt, m, b, LW_Q, blk->attn_q.t, x_a, dq_b, dx, D, qdim_g, T));
        NC_BW_TRY(nc_bw_site(rt, m, b, LW_K, blk->attn_k.t, x_a, dk_b, dx, D, kdim_g, T));
        NC_BW_TRY(nc_bw_site(rt, m, b, LW_V, blk->attn_v.t, x_a, dv_b, dx, D, vdim_g, T));
        NC_BW_TRY(nc_bw_site(rt, m, b, LW_ZGATE, blk->attn_gate.t, x_a, dg_b, dx, D, gdim, T));
        NC_BW_TRY(nc_bw_site(rt, m, b, LW_ALPHA, blk->ssm_alpha.t, x_a, dal_b, dx, D, H_g, T));
        NC_BW_TRY(nc_bw_site(rt, m, b, LW_BETA, blk->ssm_beta.t, x_a, dbe_b, dx, D, 3 * H_g, T));
    } else {
        NC_BW_ALLOC(d_at, (size_t)T * nh * hd);
        NC_BW_ALLOC(dkh, (size_t)T * hd);
        NC_BW_ALLOC(dvh, (size_t)T * hd);
        NC_BW_ALLOC(dq_b, (size_t)T * nh * hd);
        if (!nc_bw_site(rt, m, b, LW_O, blk->attn_output.t, at_o, dd, d_at, nh * hd, D, T)) {
            ok = false; goto done;
        }
        const int nk_max = T < itop ? T : itop;
        const float scale = 1.0f / sqrtf((float)hd);
        for (int t = 0; t < T; t++) {
            int slen = t + 1;
            bool is_sp = slen > itop;
            int n_keys = is_sp ? itop : slen;
            const int32_t *tk = skeys + (size_t)t * (size_t)itop;
            for (int h = 0; h < nh; h++) {
                const float *ph = pr + ((size_t)t * nh + h) * (size_t)nk_max;
                const float *dah = d_at + ((size_t)t * nh + h) * (size_t)hd;
                const float *qh = q_b + ((size_t)t * nh + h) * (size_t)hd;
                float *dqh = dq_b + ((size_t)t * nh + h) * (size_t)hd;
                // o = sum_i p_i v_i: dv_i += p_i do; dp_i = do . v_i; ds_i = p_i (dp_i - sum_j p_j dp_j)
                double pdp = 0.0;
                for (int i = 0; i < n_keys; i++) {
                    int tau = is_sp ? tk[i] : i;
                    const float *vt = vh + (size_t)tau * hd;
                    double dp = 0.0;
                    for (int d = 0; d < hd; d++) dp += (double)dah[d] * (double)vt[d];
                    scores[i] = (float)dp;
                    pdp += (double)ph[i] * dp;
                    float *dvt = dvh + (size_t)tau * hd;
                    for (int d = 0; d < hd; d++) dvt[d] += ph[i] * dah[d];
                }
                for (int i = 0; i < n_keys; i++) {
                    int tau = is_sp ? tk[i] : i;
                    const float ds = (float)((double)ph[i] * ((double)scores[i] - pdp)) * scale;
                    const float *kt = kh + (size_t)tau * hd;
                    float *dkt = dkh + (size_t)tau * hd;
                    for (int d = 0; d < hd; d++) {
                        dqh[d] += ds * kt[d];
                        dkt[d] += ds * qh[d];
                    }
                }
            }
        }
        free(d_at); d_at = NULL;
        // the cache's FP8 rounding straight through: dk^ and dv^ are the projections' gradients
        bool sok = nc_bw_site(rt, m, b, LW_Q, blk->attn_q.t, x_a, dq_b, dx, D, nh * hd, T) &&
                   nc_bw_site(rt, m, b, LW_K, blk->attn_k.t, x_a, dkh, dx, D, hd, T) &&
                   nc_bw_site(rt, m, b, LW_V, blk->attn_v.t, x_a, dvh, dx, D, hd, T);
        if (!sok) { ok = false; goto done; }
    }
    nc_bw_hc_read_adj(u_a, inv_a, (const uint16_t *)blk->hc_attn_read.t->data, (const uint16_t *)blk->attn_norm.t->data,
                      dx, dH, D, T, scr);
    if (blk->ffn == 'E')   // the routed path reads the block's input streams (the shortcut)
        nc_bw_hc_read_adj(u_s, inv_s, (const uint16_t *)blk->hc_moe_read.t->data,
                          (const uint16_t *)blk->ffn_pre_exp_norm.t->data, dshort, dH, D, T, scr);

done:
    if (largest && requested > *largest) *largest = requested;
    free(d_o); free(dy); free(d_at); free(dkh); free(dvh);
    free(H_in); free(x_a); free(u_a); free(inv_a); free(delta); free(dd); free(dx); free(scr);
    free(short_b); free(u_s); free(inv_s); free(H_mid); free(x_f); free(u_f); free(inv_f);
    free(ffp); free(ffa); free(dffa); free(dffp);
    free(q_b); free(k_b); free(v_b); free(g_b); free(al_b); free(be_b); free(acc); free(cvo);
    free(qn); free(kn); free(vn); free(dec); free(bet); free(qsc); free(ksc);
    free(S_all); free(yq); free(oz); free(oinv); free(o_b);
    free(dq_b); free(dk_b); free(dv_b); free(dg_b); free(dal_b); free(dbe_b);
    free(dqn); free(dkn); free(dvn); free(ddec); free(dbet); free(dcvo); free(dacc);
    free(dS); free(Su); free(ers); free(prj);
    free(kh); free(vh); free(ik_raw); free(ik_ln); free(pr); free(at_o); free(scores);
    free(ikc8); free(ikcs); free(skeys);
    free(gl); free(zl); free(zc); free(zinv); free(zn); free(eo); free(hp); free(wts); free(rws);
    free(d2); free(dzn); free(dzc); free(dzl); free(dgl); free(dshort); free(row); free(tmpv);
    free(win); free(zq); free(hq);
    return ok;
}
bool model_nemochonk_lora_backward(model_t *m, const int32_t *toks, int T, const float *pos_w, double *loss_out) {
    nc_rt *rt = nc_of(m);
    if (!rt || rt->s.compact_host) return false;
    const nemochonk_shape *sh = &rt->s;
    if (rt->on_cuda) {
        fprintf(stderr, "error: nemochonk training runs on the CPU route (load with --gpu off)\n");
        return false;
    }
    if (!model_lora_grad_alloc(m)) {
        fprintf(stderr, "error: nemochonk backward: out of memory for the adapter's gradients\n");
        return false;
    }
    const int D = sh->n_embd, V = sh->n_vocab, NT = sh->n_trunk;
    if (T < 2 || T > rt->n_ctx) {
        fprintf(stderr, "error: nemochonk backward needs 2..%d tokens (got %d)\n", rt->n_ctx, T);
        return false;
    }
    for (int t = 0; t < T; t++)
        if (toks[t] < 0 || toks[t] >= V) {
            fprintf(stderr, "error: nemochonk backward: token %d at %d is outside the vocabulary\n", (int)toks[t], t);
            return false;
        }
    size_t requested = 0, largest = 0;
    const long c0[8] = { rt->n_tr_dev, rt->n_tr_host, rt->n_mxf_dev, rt->n_mxf_host,
                         rt->n_tt_dev, rt->n_tt_host, rt->n_mxt_dev, rt->n_mxt_host };
    const size_t TD3 = (size_t)T * 3u * (size_t)D;
    bool ok = true;
    float **ckpt = nc_bw_calloc((size_t)NT + 1u, sizeof *ckpt, &requested);
    float *H = NULL, *dH = NULL, *xh = NULL, *uh = NULL, *invh = NULL, *raw = NULL, *dlog = NULL, *dxh = NULL, *scr = NULL;
    double total = 0.0;
    if (!ckpt) return false;
    for (int b = 0; b <= NT; b++) NC_BW_ALLOC(ckpt[b], TD3);
    NC_BW_ALLOC(H, TD3); NC_BW_ALLOC(dH, TD3);
    // the embeddings into the three streams, then every block forward, keeping each block's input
    {
        size_t emb_rb = ggml_row_size(rt->tok_embd.t->type, D);
        for (int t = 0; t < T; t++) {
            float *H0 = ckpt[0] + (size_t)t * 3u * (size_t)D;
            const float *mm_e = runner_mm_emb_at(m->mm_turn, t);
            if (mm_e) memcpy(H0, mm_e, sizeof(float) * (size_t)D);
            else dequant_row(rt->tok_embd.t->type, (const uint8_t *)rt->tok_embd.t->data + (size_t)toks[t] * emb_rb, H0, D);
            memcpy(H0 + D, H0, sizeof(float) * (size_t)D);
            memcpy(H0 + 2 * D, H0, sizeof(float) * (size_t)D);
        }
    }
    for (int b = 0; b < NT; b++) {
        memcpy(ckpt[b + 1], ckpt[b], sizeof(float) * TD3);
        NC_BW_TRY(nc_bw_block(rt, m, b, T, ckpt[b + 1], NULL, &largest));
    }
    // the head and the loss, 64 rows at a time: logits = output(hc_read(H)); dx = output^T dlogits
    NC_BW_ALLOC(xh, (size_t)T * D); NC_BW_ALLOC(uh, (size_t)T * D); NC_BW_ALLOC(invh, T); NC_BW_ALLOC(dxh, (size_t)T * D);
    NC_BW_ALLOC(scr, D);
    nc_bw_hc_read(ckpt[NT], (const uint16_t *)rt->hc_head_read.t->data, (const uint16_t *)rt->output_norm.t->data, xh,
                  uh, invh, sh->rms_eps, D, T);
    NC_BW_ALLOC(raw, (size_t)64 * V); NC_BW_ALLOC(dlog, (size_t)64 * V);
    for (int t0 = 0; t0 < T; t0 += 64) {
        const int nc = T - t0 < 64 ? T - t0 : 64;
        nc_bw_mv(rt, m, rt->output.t, xh + (size_t)t0 * D, raw, D, V, nc);
        if (m->tape_logits_cb)
            for (int c = 0; c < nc; c++) m->tape_logits_cb(m->tape_logits_ud, t0 + c, raw + (size_t)c * V);
        bool any = false;
        for (int c = 0; c < nc; c++) {
            const int t = t0 + c;
            const float *lg = raw + (size_t)c * V;
            float *dl = dlog + (size_t)c * V;
            if (t < T - 1 && (!pos_w || pos_w[t] != 0.0f)) {
                const int target = toks[t + 1];
                const double wt = pos_w ? (double)pos_w[t] : 1.0;
                float mx = lg[0];
                for (int j = 1; j < V; j++) if (lg[j] > mx) mx = lg[j];
                double sum = 0.0;
                for (int j = 0; j < V; j++) sum += exp((double)lg[j] - (double)mx);
                total += wt * (((double)mx + log(sum)) - (double)lg[target]);
                for (int j = 0; j < V; j++) {
                    double p = exp((double)lg[j] - (double)mx) / sum;
                    dl[j] = (float)(wt * (p - (j == target ? 1.0 : 0.0)));
                }
                any = true;
            } else {
                memset(dl, 0, sizeof(float) * (size_t)V);
            }
        }
        if (any) NC_BW_TRY(nc_bw_mvt(rt, m, false, rt->output.t, dlog, dxh + (size_t)t0 * D, D, V, nc));
    }
    nc_bw_hc_read_adj(uh, invh, (const uint16_t *)rt->hc_head_read.t->data, (const uint16_t *)rt->output_norm.t->data,
                      dxh, dH, D, T, scr);
    // the blocks in reverse, each recomputed from its checkpoint and held to the next one bit for bit
    for (int b = NT - 1; b >= 0; b--) {
        memcpy(H, ckpt[b], sizeof(float) * TD3);
        NC_BW_TRY(nc_bw_block(rt, m, b, T, H, dH, &largest));
        if (memcmp(H, ckpt[b + 1], sizeof(float) * TD3) != 0) {
            fprintf(stderr, "error: nemochonk backward: block %d's recompute differs from its forward\n", b);
            ok = false;
            goto done;
        }
    }
done:
    if (ok && getenv("RUNNER_TRAIN_PROF"))
        fprintf(stderr, "train-prof: nemochonk window T=%d, workspace bytes %zu (window %zu, largest block %zu)\n",
                T, requested + largest, requested, largest);
    if (ok && m->train_dev && getenv("RUNNER_TRAIN_PROF")) {
        double tmm, tmvt, kmm, kmvt;
        long nmm = 0, nmvt = 0;
        gpu_train_prof(m, &tmm, &nmm, &tmvt, &nmvt, &kmm, &kmvt);
        fprintf(stderr, "train-prof: device: mm %.2fs/%ld (kernel %.2f) mvt %.2fs/%ld (kernel %.2f)\n",
                tmm, nmm, kmm, tmvt, nmvt, kmvt);
    }
    if (ok && getenv("RUNNER_TRAIN_PROF"))
        fprintf(stderr, "train-prof: nemochonk forward: trunk device %ld host %ld, experts device %ld host %ld; "
                        "transposed: trunk device %ld host %ld, experts device %ld host %ld\n",
                rt->n_tr_dev - c0[0], rt->n_tr_host - c0[1], rt->n_mxf_dev - c0[2], rt->n_mxf_host - c0[3],
                rt->n_tt_dev - c0[4], rt->n_tt_host - c0[5], rt->n_mxt_dev - c0[6], rt->n_mxt_host - c0[7]);
    if (ok) {
        runner_mm_accum_dx(m->mm_turn, dH, T, D, 3);
        if (loss_out) *loss_out = total;
    }
    for (int b = 0; b <= NT; b++) free(ckpt[b]);
    free(ckpt);
    free(H); free(dH); free(xh); free(uh); free(invh); free(raw); free(dlog); free(dxh); free(scr);
    return ok;
}

// --train-gpu's product counts for the run's record (c[8]: the training forward's trunk and head products device, CPU;
// its expert products device, CPU; the backward's transposed products of the trunk and head device, CPU; of the
// experts device, CPU); zeros off the device mode
void model_nemochonk_train_counts(const model_t *m, long c[8]) {
    const nc_rt *rt = m ? (const nc_rt *)m->nemochonk : NULL;
    const long z[8] = { 0 };
    if (!rt) { memcpy(c, z, sizeof z); return; }
    c[0] = rt->n_tr_dev; c[1] = rt->n_tr_host; c[2] = rt->n_mxf_dev; c[3] = rt->n_mxf_host;
    c[4] = rt->n_tt_dev; c[5] = rt->n_tt_host; c[6] = rt->n_mxt_dev; c[7] = rt->n_mxt_host;
}

// Test the training forward against inference and reset exact-mode selections.
bool model_nemochonk_train_logits(model_t *m, const int32_t *toks, int T, float *logits) {
    nc_rt *rt = nc_of(m);
    if (!rt || rt->on_cuda || T < 1 || T > rt->n_ctx) return false;
    const nemochonk_shape *sh = &rt->s;
    const int D = sh->n_embd, NT = sh->n_trunk;
    const size_t TD3 = (size_t)T * 3u * (size_t)D;
    bool ok = true;
    size_t requested = 0;
    float *H = NULL, *x = NULL;
    NC_BW_ALLOC(H, TD3);
    NC_BW_ALLOC(x, (size_t)T * D);
    size_t emb_rb = ggml_row_size(rt->tok_embd.t->type, D);
    for (int t = 0; t < T; t++) {
        float *H0 = H + (size_t)t * 3u * (size_t)D;
        const float *mm_e = runner_mm_emb_at(m->mm_turn, t);
        if (mm_e) memcpy(H0, mm_e, sizeof(float) * (size_t)D);
        else dequant_row(rt->tok_embd.t->type, (const uint8_t *)rt->tok_embd.t->data + (size_t)toks[t] * emb_rb, H0, D);
        memcpy(H0 + D, H0, sizeof(float) * (size_t)D);
        memcpy(H0 + 2 * D, H0, sizeof(float) * (size_t)D);
    }
    for (int b = 0; b < NT; b++) NC_BW_TRY(nc_bw_block(rt, m, b, T, H, NULL, NULL));
    nc_cpu_hc_read(H, (const uint16_t *)rt->hc_head_read.t->data, (const uint16_t *)rt->output_norm.t->data, x,
                   sh->rms_eps, D, T);
    nc_bw_mv(rt, m, rt->output.t, x, logits, D, sh->n_vocab, T);
done:
    free(H); free(x);
    return ok;
}

void model_nemochonk_bw_unfreeze(model_t *m) {
    nc_rt *rt = nc_of(m);
    if (!rt) return;
    for (int b = 0; b < NEMOCHONK_MAX_BLOCKS; b++) {
        free(rt->bw_keys[b]); rt->bw_keys[b] = NULL;
        free(rt->bw_win[b]);  rt->bw_win[b] = NULL;
    }
    rt->bw_T = 0;
}

// The base tensor an adapter slot names on trunk block l (lora_slot_base for this engine): a GDP block's seven
// projections (attn_q, attn_k, attn_v, attn_gate, attn_output, ssm_alpha, ssm_beta), an MQA block's four, a dense
// FFN's up/down, a MoE block's shared expert up/down (ffn_up_shexp / ffn_down_shexp); NULL for anything else (the
// routed experts, the router, the latent projections, the indexer, the MTP block)
gguf_tensor *model_nemochonk_slot_base(const model_t *m, int l, int s) {
    const nc_rt *rt = nc_of(m);
    if (!rt || l < 0 || l >= rt->s.n_trunk) return NULL;
    const nc_block *blk = &rt->blks[l];
    const nc_wt *w = NULL;
    switch (s) {
    case LW_Q: w = &blk->attn_q; break;
    case LW_K: w = &blk->attn_k; break;
    case LW_V: w = &blk->attn_v; break;
    case LW_O: w = &blk->attn_output; break;
    case LW_ZGATE: w = blk->mixer == 'M' ? &blk->attn_gate : NULL; break;
    case LW_ALPHA: w = blk->mixer == 'M' ? &blk->ssm_alpha : NULL; break;
    case LW_BETA:  w = blk->mixer == 'M' ? &blk->ssm_beta : NULL; break;
    case LW_UP:   w = blk->ffn == '-' ? &blk->ffn_up : blk->ffn == 'E' ? &blk->ffn_up_shexp : NULL; break;
    case LW_DOWN: w = blk->ffn == '-' ? &blk->ffn_down : blk->ffn == 'E' ? &blk->ffn_down_shexp : NULL; break;
    default: break;
    }
    return w ? (gguf_tensor *)w->t : NULL;
}

bool model_nemochonk_block_moe(const model_t *m, int l) {
    const nc_rt *rt = nc_of(m);
    return rt && l >= 0 && l < rt->s.n_trunk && rt->blks[l].ffn == 'E';
}

uint64_t model_nemochonk_device_bytes(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda ? rt->dev_bytes + rt->opt_pool_bytes + rt->lp_bytes : 0;
}

uint64_t model_nemochonk_opt_pool_bytes(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda ? rt->opt_pool_bytes : 0;
}

uint64_t model_nemochonk_elastic_pool_bytes(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool) return (uint64_t)rt->wpool->pool_bytes;
#endif
    return rt && rt->on_cuda ? (uint64_t)rt->elastic_pool_bytes : 0;
}

uint64_t model_nemochonk_host_bytes(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt ? rt->host_bytes : 0;
}

int model_nemochonk_extra_hot_count(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool) {
        nc_wpool_rdlock(rt->wpool);
        int v = rt->wpool->cur_extra_hot;
        nc_wpool_rdunlock(rt->wpool);
        return v;
    }
#endif
    return rt && rt->on_cuda ? rt->cur_extra_hot : 0;
}

int model_nemochonk_max_extra_hot_count(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool) {
        nc_wpool_rdlock(rt->wpool);
        int v = rt->wpool->max_extra_hot;
        nc_wpool_rdunlock(rt->wpool);
        return v;
    }
#endif
    return rt && rt->on_cuda ? rt->max_extra_hot : 0;
}

int model_nemochonk_kv_vram_chunks(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda && rt->mqa_paged ? rt->kv_vram_chunks : 0;
}

int model_nemochonk_kv_mapped_chunks(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda && rt->mqa_paged ? rt->kv_mapped_chunks : 0;
}

int model_nemochonk_kv_chunk_tokens(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda && rt->mqa_paged ? (1 << rt->mqa_chunk_shift) : 0;
}

int model_nemochonk_kv_total_chunks(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda && rt->mqa_paged ? rt->mqa_n_chunks : 0;
}

long model_nemochonk_kv_evictions(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool) {
        nc_wpool_rdlock(rt->wpool);
        long v = rt->wpool->evictions;
        nc_wpool_rdunlock(rt->wpool);
        return v;
    }
#endif
    return rt && rt->on_cuda ? rt->kv_lend_evictions : 0;
}

long model_nemochonk_kv_refills(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool) {
        nc_wpool_rdlock(rt->wpool);
        long v = rt->wpool->refills;
        nc_wpool_rdunlock(rt->wpool);
        return v;
    }
#endif
    return rt && rt->on_cuda ? rt->kv_lend_refills : 0;
}

long model_nemochonk_warm_promotions(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool) {
        nc_wpool_rdlock(rt->wpool);
        long v = rt->wpool->promotions;
        nc_wpool_rdunlock(rt->wpool);
        return v;
    }
#else
    (void)rt;
#endif
    return 0;
}

uint64_t model_nemochonk_warm_hits(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool)
        return (uint64_t)atomic_load_explicit(&rt->wpool->warm_hits, memory_order_relaxed);
#else
    (void)rt;
#endif
    return 0;
}

uint64_t model_nemochonk_warm_misses(const model_t *m) {
    const nc_rt *rt = nc_of(m);
#ifdef RUNNER_GPU_CUDA
    if (rt && rt->on_cuda && rt->wpool)
        return (uint64_t)atomic_load_explicit(&rt->wpool->warm_misses, memory_order_relaxed);
#else
    (void)rt;
#endif
    return 0;
}

const char *model_nemochonk_route_detail(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    if (!rt) return "";
    if (!m->lora) return rt->route_detail;
    // a loaded adapter: the deltas the device added and the host did so far, the pairs on the device and their bytes
    static _Thread_local char buf[256];
    snprintf(buf, sizeof buf, "%s lora=dev:%ld,host:%ld,pairs:%d,bytes:%zu", rt->route_detail, rt->n_lora_dev,
             rt->n_lora_host, rt->lp_pairs, rt->lp_bytes);
    return buf;
}

bool model_nemochonk_device_lora(const model_t *m) {
#if defined(RUNNER_GPU_METAL) || defined(RUNNER_GPU_CUDA)
    const nc_rt *rt = nc_of(m);
    return rt && rt->on_cuda;   // the Metal and CUDA device routes apply the adapter themselves (gpu_nc_lora_apply)
#else
    (void)m;
    return false;
#endif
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
    m->ssm_mark_pos = -1;   // verification can write every spare slot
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
    m->ssm_mark_pos = -1;
    rt->gdp_live_slot = 0;
    rt->gdp_snap_pos  = -1;
    rt->gdp_verify_n  = 0;
    rt->cur_pos       = 0;
#ifdef RUNNER_GPU_CUDA
    if (rt->wpool && atomic_load(&rt->wpool->refs) == 1) {
        nc_wpool_wrlock(rt->wpool);
        memset(rt->wpool->miss_hits, 0, sizeof rt->wpool->miss_hits);
        memset(rt->wpool->slot_clock, 0, sizeof rt->wpool->slot_clock);
        nc_wpool_wrunlock(rt->wpool);
    }
    if (rt->on_cuda) {
        if (!nc_kv_lend_step(rt, m, 0, 0, true) || !nc_mqa_hot_reset_cuda(rt))
            rt->dev_err = true;
    }
#endif
}

// Ordinary decode updates the live GDP slot in place. The next slot in
// the five-slot verification ring can hold a prompt boundary until the
// next verify. MQA rows are position indexed and survive a rewind. An MTP
// predictor would also need its pending hidden row, so keep its cold path.
bool model_nemochonk_recurrent_mark(model_t *m, int pos, bool restore) {
    nc_rt *rt = nc_of(m);
    if (!rt || rt->dev_err || rt->mtp_bound || rt->in_verify || pos <= 0 ||
        rt->gdp_verify_n || rt->gdp_snap_pos >= 0 ||
        (restore ? pos != m->ssm_mark_pos || pos > rt->cur_pos : pos != rt->cur_pos))
        return false;
    int live = rt->gdp_live_slot, spare = (live + 1) % 5;
    int src = restore ? spare : live, dst = restore ? live : spare;
    m->ssm_mark_pos = -1;
    if (rt->on_cuda) {
        size_t bytes = rt->gdp_slot_bytes;
        uint64_t base = rt->d_gdp_arena;
        if (bytes && !gpu_nc_dtod_async(rt->gpu, base + (size_t)dst * bytes,
                                        base + (size_t)src * bytes, bytes, 0))
            return false;
    } else {
        size_t ns = rt->cpu_gdp_s_slot_elems, nc = rt->cpu_gdp_conv_slot_elems;
        if (ns) memcpy(rt->cpu_gdp_s + dst * ns, rt->cpu_gdp_s + src * ns, ns * sizeof(float));
        if (nc) memcpy(rt->cpu_gdp_conv + dst * nc, rt->cpu_gdp_conv + src * nc, nc * sizeof(float));
    }
    m->ssm_mark_pos = pos;
    if (restore) {
        rt->cur_pos = pos;
        rt->kept_n = 0;
#ifdef RUNNER_GPU_CUDA
        if (rt->on_cuda && (!nc_kv_lend_step(rt, m, pos, pos, true) || !nc_mqa_hot_reset_cuda(rt))) {
            rt->dev_err = true;
            return false;
        }
#endif
    }
    return true;
}

bool model_nemochonk_recurrent_snapshot(model_t *m, int pos) {
    nc_rt *rt = nc_of(m);
    if (!rt || pos < 0) return false;
    m->ssm_mark_pos = -1;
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
#ifdef RUNNER_GPU_CUDA
    if (rt->on_cuda && !rt->in_verify &&
        (!nc_kv_lend_step(rt, m, pos, pos, true) || !nc_mqa_hot_reset_cuda(rt))) {
        rt->dev_err = true;
        return false;
    }
#endif
    return true;
}

bool model_nemochonk_recurrent_restore_row(model_t *m, int r) {
    nc_rt *rt = nc_of(m);
    if (!rt || r < 0 || r >= rt->gdp_verify_n) return false;
    rt->gdp_live_slot = rt->gdp_row_slots[r];
    rt->cur_pos       = rt->gdp_verify_pos + r + 1;
    rt->gdp_verify_n  = 0;
#ifdef RUNNER_GPU_CUDA
    if (rt->on_cuda && !rt->in_verify &&
        (!nc_kv_lend_step(rt, m, rt->cur_pos, rt->cur_pos, true) || !nc_mqa_hot_reset_cuda(rt))) {
        rt->dev_err = true;
        return false;
    }
#endif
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
        rt->mtp_step_end          = 0;
        rt->mtp_target_fed        = 0;
        rt->mtp_logits_target_pos = -1;
        rt->mtp_dlogits_target_pos = -1;
        rt->mtp_best_target_pos   = -1;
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
        rt->mtp_step_end          = pos - 1;
        rt->mtp_target_fed        = pos;
        rt->mtp_logits_target_pos = -1;
        rt->mtp_dlogits_target_pos = -1;
        rt->mtp_best_target_pos   = -1;
        if (rt->mtp_pend_kind == NC_MTP_PEND_NONE)
            rt->mtp_pend_kind = NC_MTP_PEND_SAVED;
    }
#ifdef RUNNER_GPU_CUDA
    if (rt->on_cuda && !rt->in_verify && !nc_kv_lend_step(rt, m, rt->cur_pos, rt->cur_pos, true))
        rt->dev_err = true;
#endif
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
    if (rt->mtp_logits_target_pos != rt->mtp_target_fed &&
        rt->on_cuda && rt->mtp_dlogits_target_pos == rt->mtp_target_fed) {
        int dv = (rt->mtp_vocab > 0 && rt->mtp_vocab < rt->s.n_vocab) ? rt->mtp_vocab : rt->s.n_vocab;
        if (!gpu_nc_dtoh(rt->gpu, rt->mtp_logits, rt->d_logits, sizeof(float) * (size_t)dv)) {
            rt->dev_err = true;
            return NULL;
        }
        rt->mtp_logits_target_pos = rt->mtp_target_fed;
    }
    return (rt->mtp_logits_target_pos == rt->mtp_target_fed) ? rt->mtp_logits : NULL;
}

float *model_nemochonk_mtp_step(model_t *m, const float *h, int32_t tok, int pos) {
    (void)h;
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound || rt->dev_err || rt->mtp_qn != 0) return NULL;
    if (tok < 0 || tok >= rt->s.n_vocab) return NULL;
    int mtp_slot = pos - 1; // shifted KV slot (e.g. target pos 65 -> MTP KV slot 64, length 65)
    if (mtp_slot < 0 || mtp_slot >= rt->n_ctx) return NULL;
    rt->mtp_logits_target_pos  = -1;
    rt->mtp_dlogits_target_pos = -1;
    rt->mtp_best_target_pos    = -1;
    if (mtp_slot + 1 > rt->mtp_step_end) rt->mtp_step_end = mtp_slot + 1;
#ifdef RUNNER_GPU_CUDA
    if (rt->on_cuda && !nc_kv_lend_step(rt, m, mtp_slot + 1, 0, false)) {
        rt->dev_err = true;
        return NULL;
    }
#endif
    int32_t hr = -2; // read chained hidden state d_mtp_chain_h / cpu_mtp_chain_h
    tpool_forward_begin(m->tp);
    bool ok = rt->on_cuda
        ? nc_mtp_forward_cuda(rt, m, &tok, &hr, 1, mtp_slot, true)
        : nc_mtp_forward_cpu(rt, m, &tok, &hr, 1, mtp_slot, true);
    tpool_forward_end(m->tp);
    if (!ok) {
        if (rt->on_cuda) rt->dev_err = true;
        return NULL;
    }
    return rt->mtp_logits;
}

int model_nemochonk_mtp_draft_token(model_t *m) {
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound || rt->dev_err) return -1;
    if (rt->mtp_qn > 0 && !nc_mtp_drain_queue_ex(rt, m, 2)) return -1;
    if (rt->mtp_best_target_pos == rt->mtp_target_fed) return (int)rt->mtp_best_tok;
    if (rt->mtp_logits_target_pos == rt->mtp_target_fed) {
        int dv = (rt->mtp_vocab > 0 && rt->mtp_vocab < rt->s.n_vocab) ? rt->mtp_vocab : rt->s.n_vocab;
        return nc_argmax_host(rt->mtp_logits, dv);
    }
    return -1;
}

int model_nemochonk_mtp_step_token(model_t *m, const float *h, int32_t tok, int pos) {
    (void)h;
    nc_rt *rt = nc_of(m);
    if (!rt || !rt->mtp_bound || rt->dev_err || rt->mtp_qn != 0) return -1;
    if (tok < 0 || tok >= rt->s.n_vocab) return -1;
    int mtp_slot = pos - 1;
    if (mtp_slot < 0 || mtp_slot >= rt->n_ctx) return -1;
    rt->mtp_logits_target_pos  = -1;
    rt->mtp_dlogits_target_pos = -1;
    rt->mtp_best_target_pos    = -1;
    if (mtp_slot + 1 > rt->mtp_step_end) rt->mtp_step_end = mtp_slot + 1;
#ifdef RUNNER_GPU_CUDA
    if (rt->on_cuda && !nc_kv_lend_step(rt, m, mtp_slot + 1, 0, false)) {
        rt->dev_err = true;
        return -1;
    }
#endif
    int32_t hr = -2;
    int32_t best = -1;
    tpool_forward_begin(m->tp);
    bool ok = rt->on_cuda
        ? nc_mtp_forward_cuda_ex(rt, m, &tok, &hr, 1, mtp_slot, 2, &best)
        : nc_mtp_forward_cpu(rt, m, &tok, &hr, 1, mtp_slot, true);
    tpool_forward_end(m->tp);
    if (!ok) {
        if (rt->on_cuda) rt->dev_err = true;
        return -1;
    }
    if (!rt->on_cuda) {
        int dv = (rt->mtp_vocab > 0 && rt->mtp_vocab < rt->s.n_vocab) ? rt->mtp_vocab : rt->s.n_vocab;
        best = nc_argmax_host(rt->mtp_logits, dv);
    }
    return (int)best;
}

const float *model_nemochonk_mtp_hidden(const model_t *m) {
    const nc_rt *rt = nc_of(m);
    return (rt && rt->mtp_bound) ? rt->cpu_mtp_chain_h : NULL;
}

bool nc_test_vmm_info(const model_t *m, size_t *gran_out, size_t *phys_out, size_t *va_out,
                      uint64_t *moe_va_out, uint64_t *kv_va_out,
                      int *kv_pages_out, int *moe_pages_out, int *free_pages_out) {
#ifdef RUNNER_GPU_CUDA
    const nc_rt *rt = nc_of(m);
    if (!rt || !rt->wpool || !rt->wpool->vmm) return false;
    nc_warm_pool *wp = rt->wpool;
    nc_wpool_rdlock(wp);
    if (gran_out) *gran_out = wp->vmm_gran;
    if (phys_out) *phys_out = gpu_nc_vmm_phys_bytes(wp->vmm);
    if (va_out)   *va_out   = gpu_nc_vmm_va_bytes(wp->vmm);
    if (moe_va_out) *moe_va_out = wp->va_moe_base;
    if (kv_va_out)  *kv_va_out  = rt->va_kv_base;
    if (free_pages_out) *free_pages_out = gpu_nc_vmm_free_pages(wp->vmm);
    int kp = 0, mp = 0;
    bool inv = gpu_nc_vmm_check_invariants(wp->vmm, &kp, &mp);
    if (kv_pages_out)  *kv_pages_out  = kp;
    if (moe_pages_out) *moe_pages_out = mp;
    nc_wpool_rdunlock(wp);
    return inv;
#else
    (void)m; (void)gran_out; (void)phys_out; (void)va_out;
    (void)moe_va_out; (void)kv_va_out;
    (void)kv_pages_out; (void)moe_pages_out; (void)free_pages_out;
    return false;
#endif
}
