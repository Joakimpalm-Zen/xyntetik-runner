// SIMD dot/dequant kernels vs an independent reference.
//
// vec_dot dispatches to AVX2 or NEON kernels depending on the build; this
// test checks every supported format against a double-precision dot over
// dequantized weights. For the formats whose *block dequant* also has a SIMD
// path (Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4), the reference decode is
// reimplemented here from the format spec so the test does not trust the code
// under test.
// q8_quant_row must be byte-identical to the scalar definition on every
// platform (the KV cache is compared across runs), so that one is exact.
#include "quants.h"
#include "fp16.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QK 32
#define QK_K 256

// block layouts, copied from quants.c (kept in sync by the size asserts below)
typedef struct { f16_t d; uint8_t qs[QK / 2]; }                  block_q4_0;
typedef struct { f16_t d, m; uint8_t qs[QK / 2]; }               block_q4_1;
typedef struct { f16_t d; uint8_t qh[4]; uint8_t qs[QK / 2]; }   block_q5_0;
typedef struct { f16_t d, m; uint8_t qh[4]; uint8_t qs[QK / 2]; } block_q5_1;
typedef struct { f16_t d; int8_t qs[QK]; }                       block_q8_0;
typedef struct { uint8_t scales[QK_K / 16]; uint8_t qs[QK_K / 4]; f16_t d, dmin; } block_q2_K;
typedef struct { uint8_t hmask[QK_K / 8]; uint8_t qs[QK_K / 4]; uint8_t scales[12]; f16_t d; } block_q3_K;
typedef struct { f16_t d, dmin; uint8_t scales[12]; uint8_t qs[QK_K / 2]; } block_q4_K;
typedef struct { f16_t d, dmin; uint8_t scales[12]; uint8_t qh[QK_K / 8]; uint8_t qs[QK_K / 2]; } block_q5_K;
typedef struct { uint8_t ql[QK_K / 2]; uint8_t qh[QK_K / 4]; int8_t scales[QK_K / 16]; f16_t d; } block_q6_K;
typedef struct { f16_t d; uint8_t qs[QK / 2]; }                  block_iq4_nl;
typedef struct { f16_t d; uint16_t scales_h; uint8_t scales_l[QK_K / 64]; uint8_t qs[QK_K / 2]; } block_iq4_xs;
typedef struct { uint8_t e; uint8_t qs[QK / 2]; }                block_mxfp4;
#define QK2_0 64
typedef struct { f16_t d; uint8_t qs[QK2_0 / 4]; }               block_q2_0; // ggml-common.h, 18 bytes
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16
typedef struct { uint8_t d[QK_NVFP4 / QK_NVFP4_SUB]; uint8_t qs[QK_NVFP4 / 2]; } block_nvfp4;
typedef struct { f16_t d; uint16_t qs[QK_K / 8]; } block_iq2_xxs;
typedef struct { f16_t d; uint16_t qs[QK_K / 8]; uint8_t scales[QK_K / 32]; } block_iq2_xs;
typedef struct { f16_t d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t scales[QK_K / 32]; } block_iq2_s;
typedef struct { f16_t d; uint8_t qs[3 * QK_K / 8]; } block_iq3_xxs;
typedef struct { f16_t d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t signs[QK_K / 8]; uint8_t scales[QK_K / 64]; } block_iq3_s;
typedef struct { f16_t d; uint8_t qs[QK_K / 8]; uint16_t qh[QK_K / 32]; } block_iq1_s;
typedef struct { uint8_t qs[QK_K / 8]; uint8_t qh[QK_K / 16]; uint8_t scales[QK_K / 32]; } block_iq1_m;
// the i-quant references need the same codebooks the kernels read; the
// header is data extracted verbatim from llama.cpp, shared, not duplicated
#include "../src/quants_iq_grids.h"
#define IQ1S_DELTA 0.125

static const double kv_mxfp4[16] = {
    0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6,
};

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

// deterministic PRNG so failures reproduce
static uint64_t g_rng = 0x243F6A8885A308D3ull;
static uint32_t rnd32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float frnd(void) { return (float)(int32_t)rnd32() / 2147483648.0f; } // [-1,1)
static f16_t sane_f16(void) { return f32_to_f16(0.01f + 0.5f * fabsf(frnd())); }

// ----------------------------------------- fixed-order f32 dot reference

// The f32 dot's summation order, written out: one accumulator per SIMD lane
// fed by an explicit fused multiply-add, the lanes folded in the tree the
// kernel's intrinsics spell, then the tail folded into that scalar one
// fused multiply-add at a time. Every operation here has exactly one
// admissible rounding, so the compiler that builds this test cannot vary
// the result by unrolling or contracting it; the expected bits come from a
// written order, not from the kernel under another blocking. The lane
// count is the ISA's and must be, for the bits to match; the ORDER is what
// this pins.
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define REF_F32_LANES 8
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define REF_F32_LANES 4
#else
#define REF_F32_LANES 1
#endif
static float ref_dot_f32_fixed(const float *w, const float *x, int n) {
    float a[REF_F32_LANES] = { 0 };
    int i = 0;
    for (; i + REF_F32_LANES <= n; i += REF_F32_LANES)
        for (int l = 0; l < REF_F32_LANES; l++)
            a[l] = fmaf(w[i + l], x[i + l], a[l]);
#if REF_F32_LANES == 8
    // _mm_add_ps(lo, hi); _mm_add_ps(l, movehl(l)); _mm_add_ss(l, shuffle(l, 1))
    float s = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
#elif REF_F32_LANES == 4
    // vaddvq_f32: faddp, faddp
    float s = (a[0] + a[1]) + (a[2] + a[3]);
#else
    float s = a[0];
#endif
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
    for (; i < n; i++) s = fmaf(w[i], x[i], s);
#else
    for (; i < n; i++) s += w[i] * x[i];
#endif
    return s;
}

// ------------------------------------------------- independent block decode

static void ref_dq_iq2_xxs(const block_iq2_xxs *b, double *y) {
    double d = f16_to_f32(b->d);
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(aux32, b->qs + 4 * ib32, 8);
        double db = d * (0.5 + (aux32[1] >> 28)) * 0.25;
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
            uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
            for (int j = 0; j < 8; j++)
                y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.0 : 1.0);
            y += 8;
        }
    }
}

static void ref_dq_iq2_xs(const block_iq2_xs *b, double *y) {
    double d = f16_to_f32(b->d);
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        double db[2] = { d * (0.5 + (b->scales[ib32] & 0xf)) * 0.25,
                         d * (0.5 + (b->scales[ib32] >> 4)) * 0.25 };
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid =
                (const uint8_t *)(iq2xs_grid + (b->qs[4 * ib32 + l] & 511));
            uint8_t signs = ksigns_iq2xs[b->qs[4 * ib32 + l] >> 9];
            for (int j = 0; j < 8; j++)
                y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.0 : 1.0);
            y += 8;
        }
    }
}

static void ref_dq_iq2_s(const block_iq2_s *b, double *y) {
    double d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->qs + QK_K / 8;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        double db[2] = { d * (0.5 + (b->scales[ib32] & 0xf)) * 0.25,
                         d * (0.5 + (b->scales[ib32] >> 4)) * 0.25 };
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid = (const uint8_t *)
                (iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
            for (int j = 0; j < 8; j++)
                y[j] = db[l / 2] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.0 : 1.0);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

static void ref_dq_iq3_xxs(const block_iq3_xxs *b, double *y) {
    double d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *sas = b->qs + QK_K / 4;
    uint32_t aux32;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(&aux32, sas + 4 * ib32, 4);
        double db = d * (0.5 + (aux32 >> 28)) * 0.5;
        for (int l = 0; l < 4; l++) {
            uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l]);
            const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; j++) {
                y[j]     = db * g1[j] * (signs & kmask_iq2xs[j] ? -1.0 : 1.0);
                y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.0 : 1.0);
            }
            y += 8;
        }
        qs += 8;
    }
}

static void ref_dq_iq3_s(const block_iq3_s *b, double *y) {
    double d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->signs;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        double db1 = d * (1 + 2 * (b->scales[ib32 / 2] & 0xf));
        double db2 = d * (1 + 2 * (b->scales[ib32 / 2] >> 4));
        for (int k = 0; k < 2; k++) {
            double db = k ? db2 : db1;
            for (int l = 0; l < 4; l++) {
                const uint8_t *g1 = (const uint8_t *)
                    (iq3s_grid + (qs[2 * l] | ((qh[k] << (8 - 2 * l)) & 256)));
                const uint8_t *g2 = (const uint8_t *)
                    (iq3s_grid + (qs[2 * l + 1] | ((qh[k] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; j++) {
                    y[j]     = db * g1[j] * (signs[l] & kmask_iq2xs[j] ? -1.0 : 1.0);
                    y[j + 4] = db * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.0 : 1.0);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

static void ref_dq_iq1_s(const block_iq1_s *b, double *y) {
    double d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs;
    const uint16_t *qh = b->qh;
    for (int ib = 0; ib < QK_K / 32; ib++) {
        double dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
        double delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; l++) {
            const int8_t *grid = (const int8_t *)
                (iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; j++) y[j] = dl * (grid[j] + delta);
            y += 8;
        }
        qs += 4;
    }
}

static void ref_dq_iq1_m(const block_iq1_m *b, double *y) {
    const uint16_t *sc = (const uint16_t *)b->scales;
    f16_t sd = (f16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                       ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    double d = f16_to_f32(sd);
    const uint8_t *qs = b->qs, *qh = b->qh;
    for (int ib = 0; ib < QK_K / 32; ib++) {
        double dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        double dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        uint16_t idx[4] = { (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)),
                            (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                            (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)),
                            (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700)) };
        double delta[4] = { qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                            qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                            qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                            qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA };
        for (int l = 0; l < 4; l++) {
            const int8_t *grid = (const int8_t *)(iq1s_grid + idx[l]);
            double dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; j++) y[j] = dl * (grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}


static void ref_dq_q8_0(const block_q8_0 *b, double *y) {
    double d = f16_to_f32(b->d);
    for (int j = 0; j < QK; j++) y[j] = d * b->qs[j];
}

static const double kv_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static void ref_dq_q4_0(const block_q4_0 *b, double *y) {
    double d = f16_to_f32(b->d);
    for (int j = 0; j < 16; j++) {
        y[j]      = ((b->qs[j] & 0xF) - 8) * d;
        y[j + 16] = ((b->qs[j] >> 4)  - 8) * d;
    }
}

static void ref_dq_iq4_nl(const block_iq4_nl *b, double *y) {
    double d = f16_to_f32(b->d);
    for (int j = 0; j < 16; j++) {
        y[j]      = d * kv_iq4nl[b->qs[j] & 0xF];
        y[j + 16] = d * kv_iq4nl[b->qs[j] >> 4];
    }
}

static void ref_dq_iq4_xs(const block_iq4_xs *b, double *y) {
    double d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs;
    for (int ib = 0; ib < QK_K / 32; ib++) {
        int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                 (((b->scales_h >> 2 * ib) & 3) << 4);
        double dl = d * (ls - 32);
        for (int j = 0; j < 16; j++) {
            y[j]      = dl * kv_iq4nl[qs[j] & 0xF];
            y[j + 16] = dl * kv_iq4nl[qs[j] >> 4];
        }
        qs += 16; y += 32;
    }
}

// Q2_0 reference, transcribed from ggml dequantize_row_q2_0 (not from
// quants.c): element j is bits (j%4)*2 of byte j/4; 00 -1, 01 0, 10 +1, 11 +2.
static void ref_dq_q2_0(const block_q2_0 *b, double *y) {
    double d = f16_to_f32(b->d);
    for (int j = 0; j < QK2_0; j++) {
        int byte_index = j / 4, bit_offset = (j % 4) * 2;
        int q = (b->qs[byte_index] >> bit_offset) & 0x03;
        y[j] = (double)(q - 1) * d;
    }
}

static void ref_dq_mxfp4(const block_mxfp4 *b, double *y) {
    double d = ldexp(1.0, (int)b->e - 127);
    for (int j = 0; j < 16; j++) {
        y[j]      = kv_mxfp4[b->qs[j] & 0xF] * d;
        y[j + 16] = kv_mxfp4[b->qs[j] >> 4]  * d;
    }
}

// independent from quants.c: UE4M3 decoded from the format spec (4 exponent
// bits biased 7, 3 mantissa bits, no sign; 0 and 0x7F decode to zero), E2M1
// codes from the same table MXFP4 uses. Within sub-block s, byte j's low
// nibble is element j and its high nibble element j+8.
// SCOPE, stated where the gate lives (AGENTS.md, "every gate needs one absolute
// anchor"): this reference is NOT independent of the implementation in the way
// the others here are. For every other type the reference decodes a format whose
// layout is pinned by models that demonstrably serve correctly, so a
// disagreement means the fast path is wrong. NVFP4 arrived from a single field
// report with no model in the lab, so BOTH this reference and dq_nvfp4 encode
// the same reading of the format: 16-element sub-blocks, split-half nibbles
// (elements 0-7 from low nibbles, 8-15 from high), UE4M3 scale with 0 and 0x7F
// mapped to zero.
//
// What this pair therefore proves: the float implementation matches a double
// implementation of that reading, so arithmetic and rounding are sound. What it
// CANNOT prove: that the reading is right. A wrong element order or a missing
// per-tensor scale is invisible here because both sides share the assumption.
//
// 2026-08-30: a DGX Spark user's Qwen3.8-27B NVFP4 model loads and then decodes
// a single repeated token, which is the signature of correct shapes and wrong
// values. This gate stayed green throughout. It needs an EXTERNAL anchor -
// upstream test vectors, or a byte comparison against a decoder known to serve
// this format correctly - before NVFP4 can be called verified.
static void ref_dq_nvfp4(const block_nvfp4 *b, double *y) {
    for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; sub++) {
        uint8_t x = b->d[sub];
        double d;
        if (x == 0 || x == 0x7F) d = 0.0;
        else {
            int exp = (x >> 3) & 0xF, man = x & 0x7;
            d = exp == 0 ? ldexp((double)man, -9)
                         : ldexp(1.0 + man / 8.0, exp - 7);
        }
        const uint8_t *q = b->qs + sub * (QK_NVFP4_SUB / 2);
        double *yb = y + sub * QK_NVFP4_SUB;
        for (int j = 0; j < QK_NVFP4_SUB / 2; j++) {
            yb[j]     = kv_mxfp4[q[j] & 0xF] * d;
            yb[j + 8] = kv_mxfp4[q[j] >> 4]  * d;
        }
    }
}

static void ref_dq_q2_K(const block_q2_K *b, double *y) {
    double d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc = b->scales[is++];
            double dl = d * (sc & 0xF), ml = dmin * (sc >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * ((q[l] >> shift) & 3) - ml;
            sc = b->scales[is++];
            dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

static void ref_dq_q3_K(const block_q3_K *b, double *y) {
    // the six-bit group scales are split across scales[0..7] (low nibbles) and
    // scales[8..11] (two high bits each), biased by 32
    int8_t sc[16];
    for (int j = 0; j < 16; j++) {
        int lo = j < 8 ? (b->scales[j] & 0xF) : (b->scales[j - 8] >> 4);
        int hi = (b->scales[8 + j % 4] >> (2 * (j / 4))) & 3;
        sc[j] = (int8_t)(lo | (hi << 4));
    }
    double d_all = f16_to_f32(b->d);
    const uint8_t *q = b->qs, *hm = b->hmask;
    uint8_t m = 1;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            double dl = d_all * (sc[is++] - 32);
            for (int l = 0; l < 16; l++)
                *y++ = dl * (((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (sc[is++] - 32);
            for (int l = 0; l < 16; l++)
                *y++ = dl * (((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2; m <<= 1;
        }
        q += 32;
    }
}

static void ref_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j    ] >> 6) << 4);
    }
}

static void ref_dq_q4_K(const block_q4_K *b, double *y) {
    double d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, mn;
        ref_scale_min_k4(is + 0, b->scales, &sc, &mn);
        double d1 = d * sc, m1 = dmin * mn;
        ref_scale_min_k4(is + 1, b->scales, &sc, &mn);
        double d2 = d * sc, m2 = dmin * mn;
        for (int l = 0; l < 32; l++) y[l]      = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; l++) y[l + 32] = d2 * (q[l] >> 4)  - m2;
        q += 32; is += 2; y += 64;
    }
}

static void ref_dq_q6_K(const block_q6_K *b, double *y) {
    double d = f16_to_f32(b->d);
    const uint8_t *ql = b->ql, *qh = b->qh;
    const int8_t *sc = b->scales;
    for (int half = 0; half < 2; half++) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = (int)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l]      = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

// ------------------------------------------------------------ row builders

// Saturation stress (R13.11). Random payloads almost never put every code
// of a block at its extreme at once, and a kernel that saturates a narrow
// accumulator (an int16 pair sum, a widened nibble product) agrees with
// the reference everywhere else. The trials past RANDOM_TRIALS fill every
// payload byte with one of these patterns (all-zero, all-ones, the signed
// extremes of both nibble and byte codes) and drive every activation to
// the same magnitude with one sign, so the sums reach their largest
// possible size. The scale fields stay sane.
enum { RANDOM_TRIALS = 8 };
static const int k_fills[] = { 0x00, 0xFF, 0x80, 0x7F, 0x88, 0x77 };
#define FILL_TRIALS ((int)(sizeof(k_fills) / sizeof(k_fills[0])) * 2)
static int g_fill = -1;   // -1: random payload bytes

static void set_trial(int trial) {
    g_fill = trial < RANDOM_TRIALS ? -1 : k_fills[(trial - RANDOM_TRIALS) / 2];
}

// every activation the same magnitude: positive on even fill trials,
// negative on odd ones
static void fill_x(int trial, float *x, int n) {
    float v = (trial - RANDOM_TRIALS) % 2 ? -1.0f : 1.0f;
    for (int i = 0; i < n; i++) x[i] = v;
}

// fill a row of blocks with random (or g_fill) payloads and sane scale fields
static void make_row(int type, uint8_t *row, int n) {
    int bs = ggml_block_size(type);
    size_t ts = ggml_type_size(type);
    for (int i = 0; i < n / bs; i++) {
        uint8_t *p = row + i * ts;
        for (size_t j = 0; j < ts; j++) p[j] = g_fill < 0 ? (uint8_t)rnd32() : (uint8_t)g_fill;
        switch (type) {
            case T_F32: case T_F16: case T_BF16: break;
            case T_Q4_0: ((block_q4_0 *)p)->d = sane_f16(); break;
            case T_Q4_1: ((block_q4_1 *)p)->d = sane_f16();
                         ((block_q4_1 *)p)->m = sane_f16(); break;
            case T_Q5_0: ((block_q5_0 *)p)->d = sane_f16(); break;
            case T_Q5_1: ((block_q5_1 *)p)->d = sane_f16();
                         ((block_q5_1 *)p)->m = sane_f16(); break;
            case T_Q8_0: ((block_q8_0 *)p)->d = sane_f16(); break;
            case T_Q2_K: ((block_q2_K *)p)->d = sane_f16();
                         ((block_q2_K *)p)->dmin = sane_f16(); break;
            case T_Q3_K: ((block_q3_K *)p)->d = sane_f16(); break;
            case T_Q4_K: ((block_q4_K *)p)->d = sane_f16();
                         ((block_q4_K *)p)->dmin = sane_f16(); break;
            case T_Q5_K: ((block_q5_K *)p)->d = sane_f16();
                         ((block_q5_K *)p)->dmin = sane_f16(); break;
            case T_Q6_K: ((block_q6_K *)p)->d = sane_f16(); break;
            case T_IQ4_NL: ((block_iq4_nl *)p)->d = sane_f16(); break;
            case T_IQ4_XS: ((block_iq4_xs *)p)->d = sane_f16(); break;
            case T_MXFP4: ((block_mxfp4 *)p)->e = (uint8_t)(117 + rnd32() % 21); break;
            case T_Q2_0: ((block_q2_0 *)p)->d = sane_f16(); break;
            case T_NVFP4: {
                // scales near 1.0 plus the two zero encodings, so products
                // stay in a comparable range and the special cases are hit
                uint8_t *d = ((block_nvfp4 *)p)->d;
                for (int k = 0; k < QK_NVFP4 / QK_NVFP4_SUB; k++) {
                    uint32_t r = rnd32() % 20;
                    d[k] = r == 0 ? 0 : r == 1 ? 0x7F
                                  : (uint8_t)(0x28 + rnd32() % 0x20);
                }
                break;
            }
            case T_IQ2_XXS: ((block_iq2_xxs *)p)->d = sane_f16(); break;
            case T_IQ2_XS: ((block_iq2_xs *)p)->d = sane_f16(); break;
            case T_IQ2_S: ((block_iq2_s *)p)->d = sane_f16(); break;
            case T_IQ3_XXS: ((block_iq3_xxs *)p)->d = sane_f16(); break;
            case T_IQ3_S: ((block_iq3_s *)p)->d = sane_f16(); break;
            case T_IQ1_S: ((block_iq1_s *)p)->d = sane_f16(); break;
            case T_IQ1_M: {
                // the fp16 block scale hides in the top nibbles of the four
                // scale words; plant a sane one there or the reference is NaN
                uint16_t *sc = (uint16_t *)((block_iq1_m *)p)->scales;
                uint16_t d16 = sane_f16();
                sc[0] = (uint16_t)((sc[0] & 0x0fff) | ((d16 & 0x000f) << 12));
                sc[1] = (uint16_t)((sc[1] & 0x0fff) | ((d16 & 0x00f0) << 8));
                sc[2] = (uint16_t)((sc[2] & 0x0fff) | ((d16 & 0x0f00) << 4));
                sc[3] = (uint16_t)((sc[3] & 0x0fff) | (d16 & 0xf000));
                break;
            }
        }
    }
    if (type == T_F32) { float *f = (float *)row; for (int i = 0; i < n; i++) f[i] = frnd(); }
    if (type == T_F16) { f16_t *h = (f16_t *)row; for (int i = 0; i < n; i++) h[i] = f32_to_f16(frnd()); }
    if (type == T_BF16) {
        uint16_t *h = (uint16_t *)row;
        for (int i = 0; i < n; i++) {
            union { float f; uint32_t u; } v = { .f = frnd() };
            h[i] = (uint16_t)(v.u >> 16);
        }
    }
}

// reference weights: independent decode where a SIMD dequant exists, the
// (scalar on the platform under test, or exact) dequant_row elsewhere
static void ref_weights(int type, const uint8_t *row, double *w, int n) {
    int bs = ggml_block_size(type);
    size_t ts = ggml_type_size(type);
    switch (type) {
        case T_Q8_0:
            for (int i = 0; i < n; i += bs) ref_dq_q8_0((const block_q8_0 *)(row + (i / bs) * ts), w + i);
            return;
        case T_Q4_0:
            for (int i = 0; i < n; i += bs) ref_dq_q4_0((const block_q4_0 *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ4_NL:
            for (int i = 0; i < n; i += bs) ref_dq_iq4_nl((const block_iq4_nl *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ4_XS:
            for (int i = 0; i < n; i += bs) ref_dq_iq4_xs((const block_iq4_xs *)(row + (i / bs) * ts), w + i);
            return;
        case T_Q2_K:
            for (int i = 0; i < n; i += bs) ref_dq_q2_K((const block_q2_K *)(row + (i / bs) * ts), w + i);
            return;
        case T_Q3_K:
            for (int i = 0; i < n; i += bs) ref_dq_q3_K((const block_q3_K *)(row + (i / bs) * ts), w + i);
            return;
        case T_Q4_K:
            for (int i = 0; i < n; i += bs) ref_dq_q4_K((const block_q4_K *)(row + (i / bs) * ts), w + i);
            return;
        case T_Q6_K:
            for (int i = 0; i < n; i += bs) ref_dq_q6_K((const block_q6_K *)(row + (i / bs) * ts), w + i);
            return;
        case T_MXFP4:
            for (int i = 0; i < n; i += bs) ref_dq_mxfp4((const block_mxfp4 *)(row + (i / bs) * ts), w + i);
            return;
        case T_Q2_0:
            for (int i = 0; i < n; i += bs) ref_dq_q2_0((const block_q2_0 *)(row + (i / bs) * ts), w + i);
            return;
        case T_NVFP4:
            for (int i = 0; i < n; i += bs) ref_dq_nvfp4((const block_nvfp4 *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ2_XXS:
            for (int i = 0; i < n; i += bs) ref_dq_iq2_xxs((const block_iq2_xxs *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ2_XS:
            for (int i = 0; i < n; i += bs) ref_dq_iq2_xs((const block_iq2_xs *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ2_S:
            for (int i = 0; i < n; i += bs) ref_dq_iq2_s((const block_iq2_s *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ3_XXS:
            for (int i = 0; i < n; i += bs) ref_dq_iq3_xxs((const block_iq3_xxs *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ3_S:
            for (int i = 0; i < n; i += bs) ref_dq_iq3_s((const block_iq3_s *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ1_S:
            for (int i = 0; i < n; i += bs) ref_dq_iq1_s((const block_iq1_s *)(row + (i / bs) * ts), w + i);
            return;
        case T_IQ1_M:
            for (int i = 0; i < n; i += bs) ref_dq_iq1_m((const block_iq1_m *)(row + (i / bs) * ts), w + i);
            return;
        default: {
            float *tmp = malloc((size_t)n * sizeof(float));
            dequant_row(type, row, tmp, n);
            for (int i = 0; i < n; i++) w[i] = tmp[i];
            free(tmp);
        }
    }
}

// ------------------------------------------------------------------- tests

static void test_vec_dot(int type, int n) {
    size_t rowsz = ggml_row_size(type, n);
    uint8_t *row = malloc(rowsz);
    float *x = malloc((size_t)n * sizeof(float));
    double *w = malloc((size_t)n * sizeof(double));
    for (int trial = 0; trial < RANDOM_TRIALS + FILL_TRIALS; trial++) {
        set_trial(trial);
        make_row(type, row, n);
        if (trial < RANDOM_TRIALS) for (int i = 0; i < n; i++) x[i] = frnd();
        else fill_x(trial, x, n);
        ref_weights(type, row, w, n);
        double ref = 0, mag = 0;
        for (int i = 0; i < n; i++) { ref += w[i] * x[i]; mag += fabs(w[i] * x[i]); }
        float got = vec_dot(type, row, x, n);
        double tol = 5e-5 * mag + 1e-4;
        CHECK(fabs(got - ref) <= tol, "vec_dot %s n=%d trial=%d: got %g ref %g (tol %g)",
              ggml_type_name(type), n, trial, (double)got, ref, tol);
    }
    g_fill = -1;
    free(row); free(x); free(w);
}

// vec_dot_multi: every column byte-equal to the single-column vec_dot of
// that column (the small-batch tile dot shares the decode, nothing else)
static void test_vec_dot_multi(int type, int n) {
    size_t rowsz = ggml_row_size(type, n);
    uint8_t *row = malloc(rowsz);
    float *x = malloc((size_t)n * VEC_DOT_MULTI_MAX * sizeof(float));
    for (int trial = 0; trial < RANDOM_TRIALS; trial++) {
        set_trial(trial);
        make_row(type, row, n);
        for (int i = 0; i < n * VEC_DOT_MULTI_MAX; i++) x[i] = frnd();
        for (int nc = 1; nc <= VEC_DOT_MULTI_MAX; nc++) {
            const float *xs[VEC_DOT_MULTI_MAX];
            float got[VEC_DOT_MULTI_MAX];
            for (int c = 0; c < nc; c++) xs[c] = x + (size_t)c * n;
            vec_dot_multi(type, row, xs, nc, n, got);
            for (int c = 0; c < nc; c++) {
                float one = vec_dot(type, row, xs[c], n);
                uint32_t a, b; memcpy(&a, &got[c], 4); memcpy(&b, &one, 4);
                CHECK(a == b, "vec_dot_multi %s n=%d trial=%d nc=%d col=%d: %.9g vs vec_dot %.9g",
                      ggml_type_name(type), n, trial, nc, c, (double)got[c], (double)one);
            }
        }
    }
    free(row); free(x);
}

// vec_dot_xs with vec_dot_xsums' group sums: byte-equal to vec_dot on every
// trial, the deterministic fills (extreme codes, zero blocks, scale
// extremes) included. Its anchor is test_vec_dot's double-precision
// reference, which vec_dot answers to; this proves the hoisted form is it.
static void test_vec_dot_xs(int type, int n) {
    if (!vec_dot_xs_ok(type)) return;
    size_t rowsz = ggml_row_size(type, n);
    uint8_t *row = malloc(rowsz);
    float *x = malloc((size_t)n * sizeof(float));
    float *xs = malloc((size_t)(n / 32) * sizeof(float));
    for (int trial = 0; trial < RANDOM_TRIALS + FILL_TRIALS; trial++) {
        set_trial(trial);
        make_row(type, row, n);
        if (trial < RANDOM_TRIALS) for (int i = 0; i < n; i++) x[i] = frnd();
        else fill_x(trial, x, n);
        vec_dot_xsums(x, n, xs);
        float got = vec_dot_xs(type, row, x, xs, n), one = vec_dot(type, row, x, n);
        uint32_t a, b; memcpy(&a, &got, 4); memcpy(&b, &one, 4);
        CHECK(a == b, "vec_dot_xs %s n=%d trial=%d: %.9g vs vec_dot %.9g",
              ggml_type_name(type), n, trial, (double)got, (double)one);
    }
    g_fill = -1;
    free(row); free(x); free(xs);
}

static void test_dequant(int type, int n) {
    size_t rowsz = ggml_row_size(type, n);
    uint8_t *row = malloc(rowsz);
    float *got = malloc((size_t)n * sizeof(float));
    double *ref = malloc((size_t)n * sizeof(double));
    for (int trial = 0; trial < RANDOM_TRIALS + FILL_TRIALS; trial++) {
        set_trial(trial);
        make_row(type, row, n);
        ref_weights(type, row, ref, n);
        dequant_row(type, row, got, n);
        for (int i = 0; i < n; i++) {
            double tol = 1e-5 * fabs(ref[i]) + 1e-6;
            CHECK(fabs(got[i] - ref[i]) <= tol,
                  "dequant %s trial=%d i=%d: got %g ref %g",
                  ggml_type_name(type), trial, i, (double)got[i], ref[i]);
            if (g_fail > 20) { g_fill = -1; return; }
        }
    }
    g_fill = -1;
    free(row); free(got); free(ref);
}

// Q4_0 / IQ4_NL / IQ4_XS dequantize to the SAME BITS through the SIMD kernels
// as through the scalar formulas, which is stronger than the tolerance above
// and is what the CPU==GPU identity gate rests on: those three do one multiply
// per value with the same operands, so a widen-then-scale kernel has no licence
// to differ at all. The scalar formulas are transcribed here in float (the
// double references cannot express "same bits").
static void ref_exact_q4_0(const uint8_t *row, float *y, int n) {
    for (int i = 0; i < n / QK; i++, y += QK) {
        const block_q4_0 *b = (const block_q4_0 *)(row + (size_t)i * sizeof(*b));
        float d = f16_to_f32(b->d);
        for (int j = 0; j < 16; j++) {
            y[j]      = ((b->qs[j] & 0xF) - 8) * d;
            y[j + 16] = ((b->qs[j] >> 4)  - 8) * d;
        }
    }
}
static void ref_exact_iq4_nl(const uint8_t *row, float *y, int n) {
    for (int i = 0; i < n / QK; i++, y += QK) {
        const block_iq4_nl *b = (const block_iq4_nl *)(row + (size_t)i * sizeof(*b));
        float d = f16_to_f32(b->d);
        for (int j = 0; j < 16; j++) {
            y[j]      = d * (float)kv_iq4nl[b->qs[j] & 0xF];
            y[j + 16] = d * (float)kv_iq4nl[b->qs[j] >> 4];
        }
    }
}
static void ref_exact_iq4_xs(const uint8_t *row, float *y, int n) {
    for (int i = 0; i < n / QK_K; i++) {
        const block_iq4_xs *b = (const block_iq4_xs *)(row + (size_t)i * sizeof(*b));
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs;
        for (int ib = 0; ib < QK_K / 32; ib++) {
            int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                     (((b->scales_h >> 2 * ib) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; j++) {
                y[j]      = dl * (float)kv_iq4nl[qs[j] & 0xF];
                y[j + 16] = dl * (float)kv_iq4nl[qs[j] >> 4];
            }
            qs += 16; y += 32;
        }
    }
}

// MXFP4 is one multiply per value as well, kvalues_mxfp4[code] * 2^(e - 127)
// (quants.c dq_mxfp4), so its SIMD decodes must give the scalar decode's bits:
// the batched prefill decodes every MXFP4 expert row with dequant_row, and the
// CPU route's bits rest on it. The table is the one quants.c carries, its
// second +0.0 included (code 8 is a zero of the negative half, stored as +0.0).
static const float kv_mxfp4_f[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
// The scale comes from a table, as in quants.c: `kv * ldexpf(1.0f, e - 127)`
// is rewritten to ldexpf(kv, e - 127) under -ffast-math, another arithmetic.
static void ref_exact_mxfp4(const uint8_t *row, float *y, int n) {
    static float sc[256];
    static int built;
    if (!built) { for (int e = 0; e < 256; e++) sc[e] = ldexpf(1.0f, e - 127); built = 1; }
    for (int i = 0; i < n / QK; i++, y += QK) {
        const block_mxfp4 *b = (const block_mxfp4 *)(row + (size_t)i * sizeof(*b));
        float d = sc[b->e];
        for (int j = 0; j < 16; j++) {
            y[j]      = kv_mxfp4_f[b->qs[j] & 0xF] * d;
            y[j + 16] = kv_mxfp4_f[b->qs[j] >> 4]  * d;
        }
    }
}

static void test_dequant_exact(int type, int n) {
    size_t rowsz = ggml_row_size(type, n);
    uint8_t *row = malloc(rowsz);
    float *got = malloc((size_t)n * sizeof(float));
    float *want = malloc((size_t)n * sizeof(float));
    for (int trial = 0; trial < 32; trial++) {
        make_row(type, row, n);
        dequant_row(type, row, got, n);
        switch (type) {
            case T_Q4_0:   ref_exact_q4_0(row, want, n); break;
            case T_IQ4_NL: ref_exact_iq4_nl(row, want, n); break;
            case T_IQ4_XS: ref_exact_iq4_xs(row, want, n); break;
            case T_MXFP4:  ref_exact_mxfp4(row, want, n); break;
            default: CHECK(0, "no exact reference for %s", ggml_type_name(type)); return;
        }
        CHECK(memcmp(got, want, (size_t)n * sizeof(float)) == 0,
              "dequant %s trial=%d: SIMD block dequant is not bit-identical to "
              "the scalar formula", ggml_type_name(type), trial);
        if (g_fail > 20) break;
    }
    free(row); free(got); free(want);
}

// Every MXFP4 code at every E8M0 exponent, both nibble halves: block k has
// exponent k (0 to 255: subnormal, normal, overflowing and infinite scales) and
// byte j holds codes j and 15 - j. The comparison is by bytes, so a +0.0 for a
// -0.0 or one NaN for another counts. Its control: the same comparison must
// reject two wrong decodes, the nibble halves swapped and code 8 decoded as
// -0.0 (what a sign-bit-from-bit-3 decode gives), or it could not see a wrong
// kernel either.
static int mxfp4_bad_blocks(const uint8_t *row, const float *got, int nblk) {
    float want[QK];
    int bad = 0;
    for (int k = 0; k < nblk; k++) {
        ref_exact_mxfp4(row + (size_t)k * sizeof(block_mxfp4), want, QK);
        if (memcmp(got + (size_t)k * QK, want, sizeof want)) bad++;
    }
    return bad;
}
static void test_mxfp4_every_code(void) {
    enum { NB = 256 };
    block_mxfp4 *row = malloc(sizeof(block_mxfp4) * NB);
    float *got = malloc(sizeof(float) * QK * NB), *wrong = malloc(sizeof(float) * QK * NB);
    for (int k = 0; k < NB; k++) {
        row[k].e = (uint8_t)k;
        for (int j = 0; j < 16; j++) row[k].qs[j] = (uint8_t)(j | ((15 - j) << 4));
    }
    dequant_row(T_MXFP4, row, got, QK * NB);
    int bad = mxfp4_bad_blocks((const uint8_t *)row, got, NB);
    CHECK(bad == 0, "dequant mxfp4: %d of %d blocks (every code at every exponent) are "
          "not the scalar decode's bits", bad, NB);
    for (int k = 0; k < NB; k++) {          // control 1: the nibble halves swapped
        ref_exact_mxfp4((const uint8_t *)(row + k), wrong + (size_t)k * QK, QK);
        for (int j = 0; j < 16; j++) {
            float t = wrong[(size_t)k * QK + j];
            wrong[(size_t)k * QK + j] = wrong[(size_t)k * QK + j + 16];
            wrong[(size_t)k * QK + j + 16] = t;
        }
    }
    CHECK(mxfp4_bad_blocks((const uint8_t *)row, wrong, NB) == NB,
          "control: a decode with the nibble halves swapped is not rejected in every block");
    for (int k = 0; k < NB; k++) {          // control 2: code 8 as -0.0
        ref_exact_mxfp4((const uint8_t *)(row + k), wrong + (size_t)k * QK, QK);
        wrong[(size_t)k * QK + 8] = -0.0f;  // byte 8's low nibble is code 8
    }
    CHECK(mxfp4_bad_blocks((const uint8_t *)row, wrong, NB) == NB,
          "control: a decode giving -0.0 for code 8 is not rejected in every block");
    free(row); free(got); free(wrong);
}

// dequant_row(T_MXFP4) against the C decode itself, quants.c's
// dequant_row_mxfp4_ref (dq_mxfp4 per block, kept by name, never inlined or
// dispatched), byte for byte. Rows: 16 random blocks at each of the 256
// exponents, then every code at every exponent. Where dequant_row has a SIMD
// decode (x86 AVX2 and AVX-512, arm64) this is a kernel against the scalar
// code; where it has none, the two are the same code and agree trivially.
// The control is a mutant that must be caught: the reference's output with
// one lane per block (lane 5) decoded at its block's exponent plus one (minus
// one at 255), the off-by-one scale a wrong index or broadcast gives. It
// must be rejected in every block where that changes lane 5's bits: all but
// the zero codes (0 and 8 decode to 0.0 at any scale) and the top exponents,
// where both scales already overflow to inf. More than half the blocks must
// be such blocks, or the mutant tests too little. This build keeps
// subnormals (test-quants-simd is built without -ffast-math), so exponents
// 0 and 1 count too.
static int mxfp4_ref_bad_blocks(const block_mxfp4 *row, const float *got, int nblk) {
    float want[QK];
    int bad = 0;
    for (int k = 0; k < nblk; k++) {
        dequant_row_mxfp4_ref(row + k, want, QK);
        if (memcmp(got + (size_t)k * QK, want, sizeof want)) bad++;
    }
    return bad;
}
static void test_mxfp4_vs_c_decode(void) {
    enum { PER_E = 16, NB = 256 * PER_E + 256 };
    block_mxfp4 *row = malloc(sizeof(block_mxfp4) * NB);
    float *got = malloc(sizeof(float) * QK * NB), *mut = malloc(sizeof(float) * QK * NB);
    for (int k = 0; k < 256 * PER_E; k++) {
        row[k].e = (uint8_t)(k / PER_E);
        for (int j = 0; j < 16; j++) row[k].qs[j] = (uint8_t)rnd32();
    }
    for (int k = 256 * PER_E; k < NB; k++) {
        row[k].e = (uint8_t)(k - 256 * PER_E);
        for (int j = 0; j < 16; j++) row[k].qs[j] = (uint8_t)(j | ((15 - j) << 4));
    }
    dequant_row(T_MXFP4, row, got, QK * NB);
    int bad = mxfp4_ref_bad_blocks(row, got, NB);
    CHECK(bad == 0, "dequant mxfp4 against the C decode (dequant_row_mxfp4_ref): %d of %d "
          "blocks differ", bad, NB);
    dequant_row_mxfp4_ref(row, mut, QK * NB);
    int live = 0;
    for (int k = 0; k < NB; k++) {
        block_mxfp4 off = row[k];
        off.e = (uint8_t)(row[k].e < 255 ? row[k].e + 1 : 254);
        float t[QK];
        dequant_row_mxfp4_ref(&off, t, QK);
        if (memcmp(&mut[(size_t)k * QK + 5], &t[5], sizeof t[5])) live++;
        mut[(size_t)k * QK + 5] = t[5];
    }
    int caught = mxfp4_ref_bad_blocks(row, mut, NB);
    CHECK(caught == live && live > NB / 2,
          "control: a mutant with lane 5's scale one exponent off is caught in %d blocks, "
          "%d expected (of %d)", caught, live, NB);
    free(row); free(got); free(mut);
}

// A one-hot activation turns a "scale times code" dot into its weight: the
// fused kernels multiply the code by x (exact: x is 1 or 0), sum it with exact
// zeros and round once at the scale, which is the one rounding the dequantizer
// makes. So vec_dot(row, e_j) equals dequant_row(row)[j] bit for bit for these
// formats, and the check pins every decode table, sign mask and grid index of
// the fused dots (IQ3_S and IQ3_XXS read float twins of their byte grids)
// against the dequantizer's byte path, lane by lane. Formats with a separate
// min term (the K-quants) round twice and are not in this list.
static void test_dot_onehot(int type, int n) {
    size_t rowsz = ggml_row_size(type, n);
    uint8_t *row = malloc(rowsz);
    float *w = malloc((size_t)n * sizeof(float));
    float *x = calloc((size_t)n, sizeof(float));
    for (int trial = 0; trial < 8; trial++) {
        set_trial(trial);
        make_row(type, row, n);
        dequant_row(type, row, w, n);
        for (int j = 0; j < n; j++) {
            x[j] = 1.0f;
            float got = vec_dot(type, row, x, n);
            x[j] = 0.0f;
            CHECK(got == w[j], "vec_dot %s one-hot trial=%d j=%d: %.9g, dequant %.9g",
                  ggml_type_name(type), trial, j, (double)got, (double)w[j]);
            if (g_fail > 20) { g_fill = -1; free(row); free(w); free(x); return; }
        }
    }
    g_fill = -1;
    free(row); free(w); free(x);
}

// scalar q8_quant_row, verbatim semantics — the SIMD path must match exactly
static void ref_q8_quant_row(const float *x, block_q8_0 *b, int n) {
    for (int i = 0; i < n / QK; i++, b++, x += QK) {
        float amax = 0;
        for (int j = 0; j < QK; j++) {
            float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        b->d = f32_to_f16(d);
        for (int j = 0; j < QK; j++) b->qs[j] = (int8_t)roundf(x[j] * id);
    }
}

static void test_q8_kv(int n) {
    float *x = malloc((size_t)n * sizeof(float));
    block_q8_0 *got = malloc(ggml_row_size(T_Q8_0, n));
    block_q8_0 *ref = malloc(ggml_row_size(T_Q8_0, n));
    for (int trial = 0; trial < 16; trial++) {
        for (int i = 0; i < n; i++) x[i] = frnd() * (trial + 1);
        if (trial == 3) memset(x, 0, 32 * sizeof(float)); // all-zero block
        // exact half-integer products to exercise tie rounding
        if (trial == 4) for (int i = 0; i < n; i++) x[i] = (float)((int)(rnd32() % 255) - 127) * 0.5f;
        q8_quant_row(x, got, n);
        ref_q8_quant_row(x, ref, n);
        CHECK(memcmp(got, ref, ggml_row_size(T_Q8_0, n)) == 0,
              "q8_quant_row trial=%d: SIMD and scalar rows differ", trial);

        float acc_got[512], acc_ref[512];
        for (int i = 0; i < n; i++) acc_got[i] = acc_ref[i] = frnd();
        float a = frnd();
        q8_accum_row(got, a, acc_got, n);
        const block_q8_0 *b = ref;
        for (int i = 0; i < n / QK; i++, b++)
            for (int j = 0; j < QK; j++)
                acc_ref[i * QK + j] += a * f16_to_f32(b->d) * b->qs[j];
        for (int i = 0; i < n; i++)
            CHECK(fabsf(acc_got[i] - acc_ref[i]) <= 1e-5f * fabsf(acc_ref[i]) + 1e-6f,
                  "q8_accum_row trial=%d i=%d: got %g ref %g",
                  trial, i, (double)acc_got[i], (double)acc_ref[i]);
    }
    free(x); free(got); free(ref);
}

// ------------------------------------------------------- int8 activation quantizer
//
// i8_quant_act quantizes activations into 16-element int8 blocks (shared by
// RUNNER_CPU_I8_PREFILL). Its vectorized body must match the scalar definition
// block-for-block, exactly, including ties.
#define I8_REF_QK 16
typedef struct { float d; int32_t s; int8_t qs[I8_REF_QK]; } ref_block_i8a;

static void ref_i8_quant_act(const float *x, ref_block_i8a *b, int n) {
    for (int i = 0; i < n / I8_REF_QK; i++, b++, x += I8_REF_QK) {
        float amax = 0;
        for (int j = 0; j < I8_REF_QK; j++) {
            float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        b->d = d;
        int32_t s = 0;
        for (int j = 0; j < I8_REF_QK; j++) {
            // round half away from zero with a single rounding — see the
            // i8_quant_act contract in quants.c
            b->qs[j] = (int8_t)fmaf(x[j], id, copysignf(0.5f, x[j]));
            s += b->qs[j];
        }
        b->s = s;
    }
}

// The vectorized quantizer against the scalar definition, at volume and on
// exact ties: a .5 product is where a fused multiply-add and a two-step
// round would part company, so those are constructed rather than hoped for.
static void test_i8_quant_act(void) {
    enum { N = 4096 };
    float *x = malloc(N * sizeof(float));
    void *got = malloc((size_t)(N / I8_REF_QK) * sizeof(ref_block_i8a));
    ref_block_i8a *ref = malloc((size_t)(N / I8_REF_QK) * sizeof(ref_block_i8a));
    for (int trial = 0; trial < 200; trial++) {
        for (int i = 0; i < N; i++) x[i] = frnd() * (float)(1 << (trial % 20));
        if (trial % 4 == 1) {
            // exact half-integer products: amax fixes d to a power of two, so
            // (k + 0.5) * d is representable and x*id lands exactly on k+0.5
            float u = ldexpf(1.0f, (trial % 9) - 4);
            for (int b = 0; b < N / I8_REF_QK; b++) {
                x[b * I8_REF_QK] = 127.0f * u;
                for (int j = 1; j < I8_REF_QK; j++)
                    x[b * I8_REF_QK + j] = ((float)(int)(rnd32() % 253 - 126) + 0.5f) * u;
            }
        }
        if (trial % 4 == 2) memset(x, 0, N * sizeof(float));
        i8_quant_act(x, got, N);
        ref_i8_quant_act(x, ref, N);
        CHECK(memcmp(got, ref, (size_t)(N / I8_REF_QK) * sizeof(ref_block_i8a)) == 0,
              "i8_quant_act trial=%d: differs from the scalar definition", trial);
        if (g_fail > 20) break;
    }
    free(x); free(got); free(ref);
}

// The dispatch counter i8_dot_dispatches() reports is incremented inside
// i8_quant_act, and its comment claimed the increment happens "on the calling
// thread only, so no atomics". That is true of the per-ROW loop and false of
// the process: `runner --serve --parallel N` runs N slot threads, each calling
// matvec_b for its own request, so a plain ++ on a shared global is a data
// race — undefined behaviour, and observably a count that is simply wrong.
//
// Four threads, 200k increments each. Lost updates are near-certain with a
// non-atomic counter and impossible with a relaxed atomic one.
enum { I8_RACE_THREADS = 4, I8_RACE_CALLS = 200000 };

static void *i8_dispatch_hammer(void *unused) {
    (void)unused;
    float x[I8_REF_QK];
    ref_block_i8a scratch;
    for (int i = 0; i < I8_REF_QK; i++) x[i] = (float)i;
    for (int i = 0; i < I8_RACE_CALLS; i++)
        i8_quant_act(x, &scratch, I8_REF_QK);
    return NULL;
}

static void test_i8_dispatch_count_survives_parallel_slots(void) {
    unsigned long before = i8_dot_dispatches();
    pthread_t th[I8_RACE_THREADS];
    int started = 0;
    for (int i = 0; i < I8_RACE_THREADS; i++)
        if (pthread_create(&th[i], NULL, i8_dispatch_hammer, NULL) == 0) started++;
        else break;
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    CHECK(started == I8_RACE_THREADS, "could not start %d hammer threads",
          I8_RACE_THREADS);
    unsigned long want = (unsigned long)started * I8_RACE_CALLS;
    CHECK(i8_dot_dispatches() - before == want,
          "i8 dispatch count is %lu after %lu concurrent quantizations",
          i8_dot_dispatches() - before, want);
}

// The K-quant int8 decode dot (R3.1.4, RUNNER_CPU_I8K): Q4_K and Q6_K rows
// against 256-element activation blocks. (a) the vector kernel and its scalar
// twin give the same bytes (each superblock is integer to its one float
// multiply-add); (b) against a double reference on the same quantized
// activations; (c) against the true dot, within half a quantization step per
// element. The block layout is the quantizer's: d, 256 int8, 16 int16 sums.
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } ref_block_i8k;
static int g_i8k_checked;

static void test_i8k_dot(int type, int n) {
    if (!i8k_dot_ok(type, n)) return;
    g_i8k_checked++;
    size_t rowsz = ggml_row_size(type, n);
    uint8_t *row = malloc(rowsz);
    float *x = malloc((size_t)n * sizeof(float));
    double *w = malloc((size_t)n * sizeof(double));
    ref_block_i8k *xk = malloc(i8k_act_size(n));
    CHECK(i8k_act_size(n) == (size_t)(n / 256) * sizeof(ref_block_i8k),
          "i8k_act_size(%d) = %zu, reference layout is %zu", n, i8k_act_size(n),
          (size_t)(n / 256) * sizeof(ref_block_i8k));
    for (int trial = 0; trial < RANDOM_TRIALS + FILL_TRIALS; trial++) {
        set_trial(trial);
        make_row(type, row, n);
        for (int i = 0; i < n; i++) x[i] = frnd();
        if (trial >= RANDOM_TRIALS) fill_x(trial, x, n);
        if (trial == 3) memset(x, 0, 256 * sizeof(float));
        if (trial == 4) for (int i = 0; i < 256; i++) x[i] = frnd() * 4096.0f;
        ref_weights(type, row, w, n);
        i8k_quant_act(x, xk, n);
        for (int b = 0; b < n / 256; b++)
            for (int g = 0; g < 16; g++) {
                int s = 0;
                for (int k = 0; k < 16; k++) s += xk[b].qs[g * 16 + k];
                CHECK(s == xk[b].bsums[g], "i8k_quant_act trial=%d: block %d sum %d is %d",
                      trial, b, g, xk[b].bsums[g]);
            }
        float got = vec_dot_i8k(type, row, xk, n);
        float sc = vec_dot_i8k_scalar(type, row, xk, n);
        CHECK(memcmp(&got, &sc, sizeof got) == 0,
              "vec_dot_i8k %s n=%d trial=%d: %.9g against its scalar twin %.9g",
              ggml_type_name(type), n, trial, (double)got, (double)sc);
        double qref = 0, qmag = 0, ref = 0, bound = 0;
        for (int b = 0; b < n / 256; b++) {
            double amax = 0, sw = 0;
            for (int k = 0; k < 256; k++) {
                int i = b * 256 + k;
                double xv = (double)xk[b].d * xk[b].qs[k];
                qref += w[i] * xv;
                qmag += fabs(w[i] * xv);
                ref += w[i] * x[i];
                if (fabs(x[i]) > amax) amax = fabs(x[i]);
                sw += fabs(w[i]);
            }
            bound += amax / 254.0 * sw;
        }
        double qtol = 5e-5 * qmag + 1e-4;
        CHECK(fabs(got - qref) <= qtol,
              "vec_dot_i8k %s n=%d trial=%d: got %g vs same-quant ref %g (tol %g)",
              ggml_type_name(type), n, trial, (double)got, qref, qtol);
        CHECK(fabs(got - ref) <= bound + 1e-4,
              "vec_dot_i8k %s n=%d trial=%d: got %g true ref %g exceeds the "
              "activation-quantization bound %g",
              ggml_type_name(type), n, trial, (double)got, ref, bound);
        if (g_fail > 20) break;
    }
    g_fill = -1;
    free(row); free(x); free(w); free(xk);
}

// The int8 prefill tiles (R3.1.5 B): four rows packed once against eleven
// activation columns (two four-column passes and a tail of three). The NEON
// kernel must give the scalar kernel's bits, and both the double-precision
// dot of the same weights with the same quantized activations, to fp32
// rounding. A scale companion other than one folds into the pack.
static int g_i8t_checked = 0;

static void test_i8_tile(int type, int n) {
    if (!i8_tile_ok(type, n)) return;
    g_i8t_checked++;
    enum { R = I8_TILE_ROWS, NC = 11 };
    size_t rowsz = ggml_row_size(type, n), asz = i8_act_size(n);
    uint8_t *rows = malloc(rowsz * R);
    double *w = malloc(sizeof(double) * (size_t)n * R);
    float *x = malloc(sizeof(float) * (size_t)n);
    uint8_t *xq = malloc(asz * NC);
    void *pack = malloc(i8_tile_size(n));
    float got[R * NC], ref[R * NC];
    for (int trial = 0; trial < 4; trial++) {
        set_trial(trial);
        const void *rp[R];
        for (int r = 0; r < R; r++) {
            make_row(type, rows + rowsz * r, n);
            ref_weights(type, rows + rowsz * r, w + (size_t)n * r, n);
            rp[r] = rows + rowsz * r;
        }
        for (int c = 0; c < NC; c++) {
            for (int i = 0; i < n; i++) x[i] = frnd();
            if (trial == 3 && c == 2) memset(x, 0, sizeof(float) * (size_t)n);
            i8_quant_act(x, xq + asz * c, n);
        }
        float scale = trial == 2 ? 0.5f : 1.0f;
        CHECK(i8_tile_pack(type, rp, n, scale, pack), "i8_tile_pack %s n=%d",
              ggml_type_name(type), n);
        i8_tile_dot(pack, n, xq, asz, NC, got, NC);
        i8_tile_dot_scalar(pack, n, xq, asz, NC, ref, NC);
        CHECK(memcmp(got, ref, sizeof got) == 0,
              "i8_tile_dot %s n=%d trial=%d: the kernel differs from the scalar one",
              ggml_type_name(type), n, trial);
        for (int r = 0; r < R; r++)
            for (int c = 0; c < NC; c++) {
                const ref_block_i8a *xb = (const ref_block_i8a *)(xq + asz * c);
                double q = 0, mag = 0;
                for (int i = 0; i < n; i++) {
                    double xv = (double)xb[i / I8_REF_QK].d * xb[i / I8_REF_QK].qs[i % I8_REF_QK];
                    q += w[(size_t)n * r + i] * scale * xv;
                    mag += fabs(w[(size_t)n * r + i] * scale * xv);
                }
                CHECK(fabs(ref[r * NC + c] - q) <= 5e-5 * mag + 1e-4,
                      "i8_tile_dot %s n=%d trial=%d row %d col %d: got %g vs same-quant ref %g",
                      ggml_type_name(type), n, trial, r, c, (double)ref[r * NC + c], q);
            }
        if (g_fail > 20) break;
    }
    free(rows); free(w); free(x); free(xq); free(pack);
}

// ------------------------------------------------------------ f16 -> f32
//
// dequant_row(T_F16) is the batched prefill path's weight decode and does not
// go through dequant_block, so nothing above covers it. Every one of the 65536
// encodings is checked, not a sample: the subnormal run and the exponent-0
// boundary are where a decode goes wrong and neither shows up in random
// weights. Only NaN is allowed to differ in the quiet bit — aarch64's fcvt
// quiets a signalling NaN and a table decode does not, and no finite value is
// affected by that.
static float ref_f16_decode(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FF, f;
    if (exp == 0 && mant == 0) f = sign;
    else if (exp == 0) {                                  // subnormal
        uint32_t e = 113;
        while (!(mant & 0x400)) { mant <<= 1; e--; }
        f = sign | (e << 23) | ((mant & 0x3FF) << 13);
    } else if (exp == 31) f = sign | 0x7F800000u | (mant << 13);
    else f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float v;
    memcpy(&v, &f, 4);
    return v;
}

static void test_f16_decode(void) {
    static f16_t row[65536];
    static float got[65536];
    for (uint32_t h = 0; h < 65536; h++) row[h] = (f16_t)h;
    dequant_row(T_F16, row, got, 65536);
    for (uint32_t h = 0; h < 65536; h++) {
        float want = ref_f16_decode((uint16_t)h);
        if (isnan(want)) {
            CHECK(isnan(got[h]), "dequant_row f16 %04x: %g is not a NaN",
                  h, (double)got[h]);
            continue;
        }
        uint32_t a, b;
        memcpy(&a, &got[h], 4);
        memcpy(&b, &want, 4);
        CHECK(a == b, "dequant_row f16 %04x: got %08x (%g) want %08x (%g)",
              h, a, (double)got[h], b, (double)want);
        if (g_fail > 20) return;
    }
}

// ------------------------------------------------------------ f32 -> f16
//
// Both f32_to_f16 implementations (aarch64 fcvt, portable integer math) must
// be THE correctly-rounded conversion: nearest, ties to even. A block scale or
// an f16 KV entry that depends on the build's ISA is not reproducible, and
// llama.cpp rounds ties to even, so a different rule also drifts the files this
// quantizer writes away from the reference.
//
// The reference here is the definition, not a third implementation: search the
// f16 decode table for the encoding closest to |f|, break ties toward the even
// encoding. It shares no arithmetic with either path under test.
static f16_t ref_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, m32 = u & 0x7FFFFF;
    if (((u >> 23) & 0xFF) == 0xFF)                       // inf / nan
        return (f16_t)(m32 ? (sign | 0x7C00 | (m32 >> 13) | 0x0200)
                           : (sign | 0x7C00));
    double a = fabs((double)f);
    if (a >= 65520.0) return (f16_t)(sign | 0x7C00);      // rounds up to inf
    uint32_t lo = 0, hi = 0x7BFF;                         // monotone in the encoding
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if ((double)f16_to_f32((f16_t)mid) < a) lo = mid + 1; else hi = mid;
    }
    if (lo == 0) return (f16_t)sign;
    double dhi = (double)f16_to_f32((f16_t)lo) - a;
    double dlo = a - (double)f16_to_f32((f16_t)(lo - 1));
    uint32_t pick = dhi < dlo ? lo : dlo < dhi ? lo - 1 : (lo & 1 ? lo - 1 : lo);
    return (f16_t)(sign | pick);
}

static void check_f16(float f, const char *what) {
    f16_t want = ref_f32_to_f16(f);
    uint32_t bits;
    memcpy(&bits, &f, 4);
    CHECK(f32_to_f16(f) == want, "f32_to_f16(%s %a / %08x) = %04x, want %04x",
          what, (double)f, bits, f32_to_f16(f), want);
    CHECK(f32_to_f16_soft(f) == want,
          "f32_to_f16_soft(%s %a / %08x) = %04x, want %04x",
          what, (double)f, bits, f32_to_f16_soft(f), want);
}

static void test_f32_to_f16(void) {
    // every f16 value must survive the round trip unchanged
    for (uint32_t h = 0; h < 65536; h++) {
        float f = f16_to_f32((f16_t)h);
        if (isnan(f) || isinf(f)) continue;
        f16_t got = f32_to_f16(f);
        CHECK(got == (f16_t)h || (f == 0.0f && (got & 0x7FFF) == 0),
              "round trip f16 %04x -> %a -> %04x", h, (double)f, got);
        if (g_fail > 20) return;
    }
    // the exact midpoint between neighbouring f16 values, and the two f32
    // neighbours of that midpoint: this is the whole tie-breaking surface, and
    // 0x1p-25 (the tie between zero and the smallest subnormal) is in it
    for (uint32_t h = 0; h < 0x7BFF; h++) {
        double lo = f16_to_f32((f16_t)h), hi = f16_to_f32((f16_t)(h + 1));
        float mid = (float)((lo + hi) / 2);
        if ((double)mid * 2.0 != lo + hi) continue;   // not exactly representable
        uint32_t b;
        memcpy(&b, &mid, 4);
        for (int k = -1; k <= 1; k++) {
            uint32_t bk = b + (uint32_t)k;
            float f;
            memcpy(&f, &bk, 4);
            check_f16(f, "tie");
            memcpy(&f, &bk, 4);
            f = -f;
            check_f16(f, "-tie");
        }
        if (g_fail > 20) return;
    }
    // the boundaries where the format changes shape
    static const float edge[] = {
        0.0f, -0.0f, 6.09755516e-05f, 6.10351562e-05f,   // subnormal <-> normal
        5.96046448e-08f, 2.98023224e-08f,                // 2^-24, 2^-25
        65504.0f, 65519.0f, 65520.0f, 65536.0f, -65520.0f,
        1.0f, -1.0f, 1e-30f, 1e30f, 3.4028235e38f,
    };
    for (size_t i = 0; i < sizeof(edge) / sizeof(edge[0]); i++)
        check_f16(edge[i], "edge");
    // a wide random sweep over the whole 32-bit pattern space
    for (int i = 0; i < 400000; i++) {
        uint32_t b = rnd32();
        float f;
        memcpy(&f, &b, 4);
        check_f16(f, "random");
        if (g_fail > 20) return;
    }
}

static void test_multi(void) {
    // nb=7 exercises the 4-column block and the remainder; odd stride and
    // n not a multiple of the vector width exercise the tails
    int n = 133, nb = 7, stride = n + 3;
    float *w = malloc((size_t)n * sizeof(float));
    float *x = malloc((size_t)nb * stride * sizeof(float));
    float out[7];
    for (int trial = 0; trial < 8; trial++) {
        for (int i = 0; i < n; i++) w[i] = frnd();
        for (int i = 0; i < nb * stride; i++) x[i] = frnd();
        vec_dot_f32_multi(w, x, stride, nb, n, out);
        for (int b = 0; b < nb; b++) {
            double ref = 0, mag = 0;
            for (int i = 0; i < n; i++) {
                ref += (double)w[i] * x[b * stride + i];
                mag += fabs((double)w[i] * x[b * stride + i]);
            }
            CHECK(fabs(out[b] - ref) <= 5e-5 * mag + 1e-4,
                  "vec_dot_f32_multi trial=%d col=%d: got %g ref %g",
                  trial, b, (double)out[b], ref);
        }
    }
    free(w); free(x);
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    f16_init();

    // layout drift between this file's copies and quants.c would invalidate
    // every reference below
    CHECK(ggml_type_size(T_Q4_0) == sizeof(block_q4_0), "q4_0 size");
    CHECK(ggml_type_size(T_Q4_1) == sizeof(block_q4_1), "q4_1 size");
    CHECK(ggml_type_size(T_Q5_0) == sizeof(block_q5_0), "q5_0 size");
    CHECK(ggml_type_size(T_Q5_1) == sizeof(block_q5_1), "q5_1 size");
    CHECK(ggml_type_size(T_Q8_0) == sizeof(block_q8_0), "q8_0 size");
    CHECK(ggml_type_size(T_Q2_K) == sizeof(block_q2_K), "q2_K size");
    CHECK(ggml_type_size(T_Q3_K) == sizeof(block_q3_K), "q3_K size");
    CHECK(ggml_type_size(T_Q4_K) == sizeof(block_q4_K), "q4_K size");
    CHECK(ggml_type_size(T_Q5_K) == sizeof(block_q5_K), "q5_K size");
    CHECK(ggml_type_size(T_Q6_K) == sizeof(block_q6_K), "q6_K size");
    CHECK(ggml_type_size(T_IQ4_NL) == sizeof(block_iq4_nl), "iq4_nl size");
    CHECK(ggml_type_size(T_IQ4_XS) == sizeof(block_iq4_xs), "iq4_xs size");
    CHECK(ggml_type_size(T_MXFP4) == sizeof(block_mxfp4), "mxfp4 size");
    CHECK(ggml_type_size(T_NVFP4) == sizeof(block_nvfp4), "nvfp4 size");
    CHECK(ggml_type_size(T_NVFP4) == 36 && ggml_block_size(T_NVFP4) == 64,
          "nvfp4 wire format is 36 bytes per 64 elements");
    CHECK(ggml_type_size(T_Q2_0) == sizeof(block_q2_0), "q2_0 size");
    CHECK(ggml_type_size(T_Q2_0) == 18 && ggml_block_size(T_Q2_0) == 64,
          "q2_0 wire format is 18 bytes per 64 elements");
    {
        // one hand-built block: d = 1.5, first byte 0b11100100 = codes 0,1,2,3
        block_q2_0 b; memset(&b, 0, sizeof b);
        b.d = f32_to_f16(1.5f); b.qs[0] = 0xE4;
        float y[QK2_0]; dequant_row(T_Q2_0, &b, y, QK2_0);
        CHECK(y[0] == -1.5f && y[1] == 0.0f && y[2] == 1.5f && y[3] == 3.0f && y[4] == -1.5f,
              "q2_0 hand block decodes to {-1.5, 0, 1.5, 3, -1.5...}: got %g %g %g %g %g",
              (double)y[0], (double)y[1], (double)y[2], (double)y[3], (double)y[4]);
    }
    CHECK(ggml_type_size(T_IQ2_XXS) == sizeof(block_iq2_xxs), "iq2_xxs size");
    CHECK(ggml_type_size(T_IQ2_XS) == sizeof(block_iq2_xs), "iq2_xs size");
    CHECK(ggml_type_size(T_IQ2_S) == sizeof(block_iq2_s), "iq2_s size");
    CHECK(ggml_type_size(T_IQ3_XXS) == sizeof(block_iq3_xxs), "iq3_xxs size");
    CHECK(ggml_type_size(T_IQ3_S) == sizeof(block_iq3_s), "iq3_s size");
    CHECK(ggml_type_size(T_IQ1_S) == sizeof(block_iq1_s), "iq1_s size");
    CHECK(ggml_type_size(T_IQ1_M) == sizeof(block_iq1_m), "iq1_m size");

    static const int types[] = {
        T_F32, T_F16, T_BF16, T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0,
        T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_NL, T_IQ4_XS, T_MXFP4,
        T_NVFP4, T_Q2_0,
        T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_IQ1_S, T_IQ1_M,
    };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        test_vec_dot(types[t], 4096);
        test_vec_dot(types[t], 256);   // single K-block / few 32-blocks
        test_vec_dot_multi(types[t], 4096);
        test_vec_dot_multi(types[t], 256);
        test_vec_dot_xs(types[t], 4096);
        test_vec_dot_xs(types[t], 256);
    }
    // BF16 rows of any length: odd lengths exercise every scalar tail after
    // the 16-wide NEON / AVX-512 and 8-wide AVX2 steps, which every multi
    // and tile blocking must sum in the single kernel's explicit-fmaf order
    {
        static const int odd_bf[] = { 1, 7, 15, 17, 31, 33, 63, 1003 };
        for (size_t oi = 0; oi < sizeof(odd_bf) / sizeof(*odd_bf); oi++) {
            test_vec_dot(T_BF16, odd_bf[oi]);
            test_vec_dot_multi(T_BF16, odd_bf[oi]);
        }
    }
    CHECK(vec_dot_xs_ok(T_Q4_K) == vec_dot_xs_ok(T_Q5_K) && !vec_dot_xs_ok(T_Q6_K),
          "vec_dot_xs covers exactly the min-term K-quants");
    test_dequant(T_Q8_0, 4096);
    test_dequant(T_Q4_0, 4096);
    test_dequant(T_IQ4_NL, 4096);
    test_dequant(T_IQ4_XS, 4096);
    test_dequant_exact(T_Q4_0, 4096);
    test_dequant_exact(T_IQ4_NL, 4096);
    test_dequant_exact(T_IQ4_XS, 4096);
    test_dequant_exact(T_MXFP4, 4096);
    test_mxfp4_every_code();
    test_mxfp4_vs_c_decode();
    {
        static const int onehot[] = { T_Q8_0, T_Q4_0, T_Q3_K, T_IQ4_NL, T_MXFP4, T_IQ3_XXS, T_IQ3_S,
                                      T_IQ2_XXS, T_IQ2_XS, T_IQ2_S };
        for (size_t t = 0; t < sizeof(onehot) / sizeof(onehot[0]); t++)
            test_dot_onehot(onehot[t], 512);
    }
    test_dequant(T_Q2_K, 4096);
    test_dequant(T_Q3_K, 4096);
    test_dequant(T_Q4_K, 4096);
    test_dequant(T_Q6_K, 4096);
    test_dequant(T_MXFP4, 4096);
    test_dequant(T_NVFP4, 4096);
    test_dequant(T_Q2_0, 4096);
    test_dequant(T_IQ2_XXS, 4096);
    test_dequant(T_IQ2_XS, 4096);
    test_dequant(T_IQ2_S, 4096);
    test_dequant(T_IQ3_XXS, 4096);
    test_dequant(T_IQ3_S, 4096);
    test_dequant(T_IQ1_S, 4096);
    test_dequant(T_IQ1_M, 4096);
    test_q8_kv(512);
    test_multi();
    test_f16_decode();
    test_f32_to_f16();

    test_i8_quant_act();
    test_i8_dispatch_count_survives_parallel_slots();
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        test_i8_tile(types[t], 4096);
        test_i8_tile(types[t], 256);
    }
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        test_i8k_dot(types[t], 4096);
        test_i8k_dot(types[t], 256);
    }
    // Q4_K and Q6_K at both lengths, on every build (the scalar twin elsewhere)
    CHECK(g_i8k_checked == 4, "K-quant int8 decode dot: %d combos exercised, expected 4",
          g_i8k_checked);
    CHECK(!i8k_dot_ok(T_Q4_K, 128) && !i8k_dot_ok(T_Q8_0, 4096),
          "i8k_dot_ok declines a partial block and a type it has no kernel for");
    // Q8_0, Q4_0, Q4_K and Q6_K at both lengths, on every build
    CHECK(g_i8t_checked == 8, "int8 prefill tiles: %d combos exercised, expected 8",
          g_i8t_checked);
    CHECK(!i8_tile_ok(T_Q6_K, 128) && !i8_tile_ok(T_Q8_0, 48) && !i8_tile_ok(T_Q5_K, 256),
          "i8_tile_ok declines a partial block and a type it has no pack for");

    // vec_dot_f32_multi: the batched prefill inner loop.
    //
    // The invariant is BLOCKING-INDEPENDENCE, not agreement with the
    // single-column dot: each column keeps its own accumulator and walks the
    // row in one order, so a column's result cannot depend on how many
    // columns travel with it. (`dot_f32_row` reduces with a different
    // accumulator layout and has always produced slightly different bits —
    // measured here 2026-09-02 when a widening was first gated against it by
    // mistake. Prefill uses this kernel and decode uses that one; each is
    // internally stable, which is what "same executable, same tokens" needs.)
    // This is what lets the register blocking widen or tile without touching
    // the token contract. Widths straddle the 8- and 4-column blocks and
    // their remainders; row lengths straddle the SIMD step and its tail.
    {
        enum { MAXN = 300, MAXB = 19 };
        static float wv[MAXN], xv[MAXB * MAXN], got[MAXB];
        for (int i = 0; i < MAXN; i++) wv[i] = frnd();
        for (int i = 0; i < MAXB * MAXN; i++) xv[i] = frnd();
        const int ns[] = { 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 127, 256, 300 };
        const int bs[] = { 1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 19 };
        for (size_t ni = 0; ni < sizeof(ns) / sizeof(*ns); ni++) {
            int n = ns[ni];
            for (size_t bi = 0; bi < sizeof(bs) / sizeof(*bs); bi++) {
                int nb = bs[bi];
                for (int k = 0; k < nb; k++) got[k] = 1234.5f;
                vec_dot_f32_multi(wv, xv, MAXN, nb, n, got);
                for (int k = 0; k < nb; k++) {
                    // the same column, computed one at a time (the narrowest
                    // blocking the kernel has)
                    float want = 1234.5f;
                    vec_dot_f32_multi(wv, xv + (size_t)k * MAXN, MAXN, 1, n, &want);
                    CHECK(got[k] == want,
                          "vec_dot_f32_multi n=%d nb=%d col=%d: %.9g != %.9g",
                          n, nb, k, (double)got[k], (double)want);
                    // ... and against the written order. The nb=1 check
                    // proves the blockings agree with each other; this says
                    // what they agree ON, and holds when every blocking
                    // drifts together. It is what failed on GCC hosts before
                    // the tail went to an explicit fmaf (2026-09-05): the
                    // 4-column block's tail was compiled as a rounded
                    // product plus an add, the 1-column tail as one fused
                    // operation, and the same column differed by one ulp
                    // depending on how many columns travelled with it.
                    float spec = ref_dot_f32_fixed(wv, xv + (size_t)k * MAXN, n);
                    CHECK(got[k] == spec,
                          "vec_dot_f32_multi n=%d nb=%d col=%d: %.9g != fixed-order %.9g",
                          n, nb, k, (double)got[k], (double)spec);
                }
            }
        }
        // Absolute anchor, independent of any summation order: w = 1..n and
        // column k = k+1 give dot = (k+1) * n(n+1)/2, an integer below 2^24
        // at every partial sum, so every rounding along the way is exact and
        // any order must land on it. This is what catches a kernel that
        // reads the wrong column or drops the tail while remaining
        // perfectly self-consistent.
        for (int i = 0; i < MAXN; i++) wv[i] = (float)(i + 1);
        for (int k = 0; k < MAXB; k++)
            for (int i = 0; i < MAXN; i++) xv[(size_t)k * MAXN + i] = (float)(k + 1);
        for (size_t ni = 0; ni < sizeof(ns) / sizeof(*ns); ni++) {
            int n = ns[ni];
            for (size_t bi = 0; bi < sizeof(bs) / sizeof(*bs); bi++) {
                int nb = bs[bi];
                vec_dot_f32_multi(wv, xv, MAXN, nb, n, got);
                for (int k = 0; k < nb; k++) {
                    float exact = (float)((k + 1) * (n * (n + 1) / 2));
                    CHECK(got[k] == exact,
                          "vec_dot_f32_multi n=%d nb=%d col=%d: %.9g != exact %.9g",
                          n, nb, k, (double)got[k], (double)exact);
                    CHECK(ref_dot_f32_fixed(wv, xv + (size_t)k * MAXN, n) == exact,
                          "fixed-order reference n=%d col=%d misses the exact sum", n, k);
                }
            }
        }
    }

    // and the row tiles it feeds (4, 8 and 16 rows: the register tile and the
    // row groups mv_rows hands it): same contract, one accumulator per output
    // walking the row in one order, so every element must equal that column
    // computed alone.
    {
        enum { MAXN = 2055, MAXB = 19, MAXR = 16 };
        static float wrows[MAXR][MAXN], xv2[MAXB * MAXN], tout[MAXR * MAXB];
        const float *wp[MAXR];
        for (int r = 0; r < MAXR; r++) {
            for (int i = 0; i < MAXN; i++) wrows[r][i] = frnd();
            wp[r] = wrows[r];
        }
        for (int i = 0; i < MAXB * MAXN; i++) xv2[i] = frnd();
        const int ns2[] = { 1, 4, 7, 8, 16, 33, 64, 300, 512, 513, 2048, 2051 };
        const int bs2[] = { 1, 4, 7, 8, 9, 10, 11, 14, 16, 19 };
        const int rs2[] = { 4, 8, 16 };
        for (size_t ri = 0; ri < sizeof(rs2) / sizeof(*rs2); ri++)
        for (size_t ni = 0; ni < sizeof(ns2) / sizeof(*ns2); ni++)
            for (size_t bi = 0; bi < sizeof(bs2) / sizeof(*bs2); bi++) {
                int n = ns2[ni], nb = bs2[bi], NROW = rs2[ri];
                for (int k = 0; k < MAXR * MAXB; k++) tout[k] = 4321.5f;
                vec_dot_f32_tile(wp, NROW, xv2, MAXN, nb, n, tout, MAXB);
                for (int r = 0; r < NROW; r++)
                    for (int k = 0; k < nb; k++) {
                        float want = 4321.5f;
                        vec_dot_f32_multi(wrows[r], xv2 + (size_t)k * MAXN,
                                          MAXN, 1, n, &want);
                        CHECK(memcmp(&tout[r * MAXB + k], &want, sizeof(float)) == 0,
                              "vec_dot_f32_tile rows=%d n=%d nb=%d row=%d col=%d: %.9g != %.9g",
                              NROW, n, nb, r, k, (double)tout[r * MAXB + k], (double)want);
                        float spec = ref_dot_f32_fixed(wrows[r], xv2 + (size_t)k * MAXN, n);
                        CHECK(tout[r * MAXB + k] == spec,
                              "vec_dot_f32_tile rows=%d n=%d nb=%d row=%d col=%d: %.9g != fixed-order %.9g",
                              NROW, n, nb, r, k, (double)tout[r * MAXB + k], (double)spec);
                    }
                // and nothing outside the NROW x nb outputs it owns
                for (int r = 0; r < MAXR; r++)
                    for (int k = (r < NROW ? nb : 0); k < MAXB; k++)
                        CHECK(tout[r * MAXB + k] == 4321.5f,
                              "vec_dot_f32_tile rows=%d n=%d nb=%d wrote outside its outputs at row=%d col=%d",
                              NROW, n, nb, r, k);
            }
    }

    // BF16 SIMD row decode: bit-identical to bf16_to_f32 over all 65536 uint16_t
    // encodings and every odd tail length (1..63, 1003).
    {
        uint16_t *u = malloc(sizeof(uint16_t) * 65536);
        float *got_dq = malloc(sizeof(float) * 65536);
        float *want_dq = malloc(sizeof(float) * 65536);
        for (int i = 0; i < 65536; i++) {
            u[i] = (uint16_t)i;
            want_dq[i] = bf16_to_f32(u[i]);
        }
        dequant_row(T_BF16, u, got_dq, 65536);
        CHECK(memcmp(got_dq, want_dq, sizeof(float) * 65536) == 0,
              "dequant_row(T_BF16) equals scalar bf16_to_f32 over all 65536 encodings");
        static const int bf_lens[] = { 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 512, 513, 1003, 2048, 2051 };
        for (size_t li = 0; li < sizeof(bf_lens) / sizeof(*bf_lens); li++) {
            const int len = bf_lens[li];
            memset(got_dq, 0, sizeof(float) * (size_t)(len + 4));
            dequant_row(T_BF16, u + (li * 137) % 1024, got_dq, len);
            for (int i = 0; i < len; i++) {
                float w = bf16_to_f32(u[(li * 137) % 1024 + i]);
                CHECK(memcmp(&got_dq[i], &w, 4) == 0,
                      "dequant_row(T_BF16) odd len=%d idx=%d mismatch", len, i);
            }
        }
        free(u); free(got_dq); free(want_dq);
    }

    // Tier C exact wide-batch tile for T_BF16: 0 bits differ against single-column
    // vec_dot(T_BF16) * scale across row counts, 1..64 columns, lengths, strides, scales.
    {
        enum { MAXR = 17, MAXB = 64, MAXN = 1050, XSTRIDE = 1063, YSTRIDE = 23 };
        uint16_t *wbf = malloc(sizeof(uint16_t) * MAXR * MAXN);
        float *xbf = malloc(sizeof(float) * MAXB * XSTRIDE);
        float *ybf = malloc(sizeof(float) * MAXB * YSTRIDE);
        for (int r = 0; r < MAXR; r++) make_row(T_BF16, (uint8_t *)(wbf + (size_t)r * MAXN), MAXN);
        for (int c = 0; c < MAXB; c++)
            for (int i = 0; i < MAXN; i++) xbf[(size_t)c * XSTRIDE + i] = frnd();
        static const int b_nrs[] = { 1, 2, 3, 4, 7, 16, 17 };
        static const int b_nbs[] = { 1, 2, 3, 7, 8, 9, 16, 33, 64 };
        static const int b_ns[]  = { 1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 128, 1003 };
        static const float b_sc[] = { 1.0f, -0.375f };
        long bf_diff = 0;
        for (size_t ri = 0; ri < sizeof(b_nrs) / sizeof(*b_nrs); ri++)
            for (size_t bi = 0; bi < sizeof(b_nbs) / sizeof(*b_nbs); bi++)
                for (size_t ni = 0; ni < sizeof(b_ns) / sizeof(*b_ns); ni++) {
                    int nr = b_nrs[ri], nb = b_nbs[bi], n = b_ns[ni];
                    float scale = b_sc[(ri + bi + ni) % 2];
                    for (size_t i = 0; i < (size_t)MAXB * YSTRIDE; i++) ybf[i] = -999.0f;
                    vec_dot_exact_tile(T_BF16, wbf, (size_t)MAXN * 2, nr, xbf, XSTRIDE,
                                       nb, n, scale, ybf, YSTRIDE);
                    for (int c = 0; c < nb; c++)
                        for (int r = 0; r < nr; r++) {
                            float want = vec_dot(T_BF16, wbf + (size_t)r * MAXN,
                                                 xbf + (size_t)c * XSTRIDE, n) * scale;
                            bf_diff += memcmp(&ybf[(size_t)c * YSTRIDE + r], &want, 4) != 0;
                        }
                }
        CHECK(bf_diff == 0, "vec_dot_exact_tile(T_BF16) matches vec_dot*scale bit-for-bit: %ld differ", bf_diff);
        free(wbf); free(xbf); free(ybf);
    }

    // R4.48.25.1: the tile's tail and the dot's are one rule (quants.c DOT_TAIL). At every length mod 32 (the AVX-512
    // dots step 32 then 16, NEON 16, AVX2 8, so this reaches every tail each ISA has) past 64 and past Inkling 2
    // Mini's 2304, the exact tile at 7, 8 and 9 columns and the multi-column dot at 7 (inkling2.c sends a batch of 8
    // or more to the tile, fewer to vec_dot_multi) equal vec_dot*scale bit for bit.
    {
        enum { NR = 5, NB = 9, MAXK = 2304 + 32 };
        uint16_t *w = malloc(sizeof(uint16_t) * NR * MAXK);
        float *x = malloc(sizeof(float) * NB * MAXK), *y = malloc(sizeof(float) * NB * NR);
        for (int r = 0; r < NR; r++) make_row(T_BF16, (uint8_t *)(w + (size_t)r * MAXK), MAXK);
        for (int i = 0; i < NB * MAXK; i++) x[i] = frnd();
        long diff = 0, checked = 0;
        for (int base = 64; base <= 2304; base += 2240)
            for (int rem = 0; rem < 32; rem++) {
                const int n = base + rem;
                for (int nb = 7; nb <= NB; nb++) {
                    vec_dot_exact_tile(T_BF16, w, (size_t)MAXK * 2, NR, x, MAXK, nb, n, 0.75f, y, NR);
                    for (int c = 0; c < nb; c++)
                        for (int r = 0; r < NR; r++) {
                            const float want = vec_dot(T_BF16, w + (size_t)r * MAXK, x + (size_t)c * MAXK, n) * 0.75f;
                            diff += memcmp(&y[(size_t)c * NR + r], &want, 4) != 0;
                            checked++;
                        }
                }
                for (int r = 0; r < NR; r++) {
                    const float *xs[7];
                    float out[7];
                    for (int c = 0; c < 7; c++) xs[c] = x + (size_t)c * MAXK;
                    vec_dot_multi(T_BF16, w + (size_t)r * MAXK, xs, 7, n, out);
                    for (int c = 0; c < 7; c++) {
                        const float want = vec_dot(T_BF16, w + (size_t)r * MAXK, xs[c], n);
                        diff += memcmp(&out[c], &want, 4) != 0;
                        checked++;
                    }
                }
            }
        CHECK(diff == 0, "BF16 tile at 7/8/9 columns and multi at 7 equal vec_dot bit for bit at K = 64 + r and "
              "2304 + r, r = 0..31: %ld of %ld differ", diff, checked);
        free(w); free(x); free(y);
    }

    // vec_dot_f32_tile bit-identity against vec_dot_f32_multi across nrow = {4,8,12,16},
    // nb = 1..19 (exercising 6,6,4, 6,4, 6,2,1, odd tails), and all K mod 32 tails:
    {
        enum { NR = 16, NB = 19, MAXK = 512 + 32 };
        float *w = malloc(sizeof(float) * NR * MAXK);
        float *x = malloc(sizeof(float) * NB * MAXK);
        float *yt = malloc(sizeof(float) * NR * NB);
        float *yr = malloc(sizeof(float) * NR * NB);
        const float *wptrs[NR];
        for (int r = 0; r < NR; r++) {
            wptrs[r] = w + (size_t)r * MAXK;
            for (int i = 0; i < MAXK; i++) w[(size_t)r * MAXK + i] = frnd();
        }
        for (int i = 0; i < NB * MAXK; i++) x[i] = frnd();
        long diff = 0, checked = 0;
        const int nrows[] = { 4, 8, 12, 16 };
        const int ks[] = { 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 519 };
        for (size_t ni = 0; ni < sizeof(nrows) / sizeof(nrows[0]); ni++) {
            int nr = nrows[ni];
            if (nr > VEC_DOT_F32_TILE_ROWS) continue;
            for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
                int n = ks[ki];
                for (int nb = 1; nb <= NB; nb++) {
                    vec_dot_f32_tile(wptrs, nr, x, MAXK, nb, n, yt, NB);
                    for (int r = 0; r < nr; r++) {
                        vec_dot_f32_multi(wptrs[r], x, MAXK, nb, n, yr + (size_t)r * NB);
                        for (int c = 0; c < nb; c++) {
                            diff += memcmp(&yt[(size_t)r * NB + c], &yr[(size_t)r * NB + c], 4) != 0;
                            checked++;
                        }
                    }
                }
            }
        }
        CHECK(diff == 0, "vec_dot_f32_tile equals vec_dot_f32_multi bit-for-bit across all tile rows, col counts 1..19, and tails: %ld of %ld differ", diff, checked);
        free(w); free(x); free(yt); free(yr);
    }

    // Q3_K absolute boundary anchors (exact zero code, min code -4 at max positive
    // 6-bit scale +31, max code +3 at min negative 6-bit scale -32) + multi-column
    // no-fallback check (quants_vdm_stats().fallbacks == 0 on T_Q3_K).
    {
        block_q3_K blk;
        float xcols[VEC_DOT_MULTI_MAX][QK_K];
        const float *xs[VEC_DOT_MULTI_MAX];
        float out[VEC_DOT_MULTI_MAX];
        for (int c = 0; c < VEC_DOT_MULTI_MAX; c++) {
            xs[c] = xcols[c];
            for (int i = 0; i < QK_K; i++)
                xcols[c][i] = (float)((c + 1) * ((i & 3) == 0 ? 1 : -1)) * 0.25f + 0.5f;
        }

        // 1. Exact zero block: low2 = 0, hmask = 0xFF => every weight is 0 - 0 = 0.0f
        memset(&blk, 0, sizeof blk);
        memset(blk.hmask, 0xFF, sizeof blk.hmask);
        memset(blk.scales, 0xFF, sizeof blk.scales); // scale = +31, still 0 * +31 = 0
        blk.d = f32_to_f16(2.0f);
        vec_dot_multi(T_Q3_K, &blk, xs, VEC_DOT_MULTI_MAX, QK_K, out);
        for (int c = 0; c < VEC_DOT_MULTI_MAX; c++) {
            CHECK(out[c] == 0.0f && vec_dot(T_Q3_K, &blk, xs[c], QK_K) == 0.0f,
                  "Q3_K zero-code block col=%d must equal exact 0.0, got %.9g", c, (double)out[c]);
        }

        // 2. Minimum code (-4: qs=0x00, hmask=0x00) at max 6-bit scale (63 => 63-32 = +31), d=0.5f => w = -62.0f
        memset(&blk, 0, sizeof blk);
        memset(blk.scales, 0xFF, sizeof blk.scales);
        blk.d = f32_to_f16(0.5f);
        vec_dot_multi(T_Q3_K, &blk, xs, VEC_DOT_MULTI_MAX, QK_K, out);
        for (int c = 0; c < VEC_DOT_MULTI_MAX; c++) {
            double sx = 0.0;
            for (int i = 0; i < QK_K; i++) sx += (double)xcols[c][i];
            float want = (float)(-62.0 * sx);
            float single = vec_dot(T_Q3_K, &blk, xs[c], QK_K);
            CHECK(fabsf(out[c] - want) <= 1e-3f && memcmp(&out[c], &single, 4) == 0,
                  "Q3_K min-code (-4, scale +31) col=%d got %.9g single %.9g want %.9g",
                  c, (double)out[c], (double)single, (double)want);
        }

        // 3. Maximum code (+3: qs=0xFF, hmask=0xFF) at min 6-bit scale (0 => 0-32 = -32), d=0.25f => w = -24.0f
        memset(&blk, 0, sizeof blk);
        memset(blk.qs, 0xFF, sizeof blk.qs);
        memset(blk.hmask, 0xFF, sizeof blk.hmask);
        blk.d = f32_to_f16(0.25f);
        unsigned long fb_before = vec_dot_multi_fallbacks();
        vec_dot_multi(T_Q3_K, &blk, xs, VEC_DOT_MULTI_MAX, QK_K, out);
        unsigned long fb_after = vec_dot_multi_fallbacks();
        if (VEC_DOT_MULTI_MAX > 0) {
#if !defined(RUNNER_CANON_KERNELS)
            CHECK(fb_after == fb_before,
                  "vec_dot_multi(T_Q3_K) must dispatch native/hoisted multi-dot without fallback (%lu -> %lu)",
                  fb_before, fb_after);
#else
            (void)fb_before; (void)fb_after;
#endif
        }
        for (int c = 0; c < VEC_DOT_MULTI_MAX; c++) {
            double sx = 0.0;
            for (int i = 0; i < QK_K; i++) sx += (double)xcols[c][i];
            float want = (float)(-24.0 * sx);
            float single = vec_dot(T_Q3_K, &blk, xs[c], QK_K);
            CHECK(fabsf(out[c] - want) <= 1e-3f && memcmp(&out[c], &single, 4) == 0,
                  "Q3_K max-code (+3, scale -32) col=%d got %.9g single %.9g want %.9g",
                  c, (double)out[c], (double)single, (double)want);
        }

        // 4. n=768 (3 super-blocks), hmask per-bit lane boundaries, and nc=9 (> VEC_DOT_MULTI_MAX)
        {
            enum { N3 = 768, NC9 = VEC_DOT_MULTI_MAX + 1 };
            block_q3_K row3[3];
            float x9[NC9][N3], out9[NC9];
            const float *xs9[NC9];
            memset(row3, 0, sizeof row3);
            for (int b = 0; b < 3; b++) {
                row3[b].d = f32_to_f16(0.125f * (float)(b + 1));
                for (int j = 0; j < 12; j++) row3[b].scales[j] = (uint8_t)((j * 19 + b * 7) & 0xFF);
                for (int j = 0; j < 32; j++) row3[b].hmask[j] = (uint8_t)(1u << (j & 7));
                for (int j = 0; j < 64; j++) row3[b].qs[j] = (uint8_t)((j * 37 + b * 13) & 0xFF);
            }
            for (int c = 0; c < NC9; c++) {
                xs9[c] = x9[c];
                for (int i = 0; i < N3; i++) x9[c][i] = frnd();
            }
            for (int nc = 2; nc <= VEC_DOT_MULTI_MAX; nc++) {
                unsigned long f0 = vec_dot_multi_fallbacks();
                vec_dot_multi(T_Q3_K, row3, xs9, nc, N3, out9);
#if !defined(RUNNER_CANON_KERNELS)
                CHECK(vec_dot_multi_fallbacks() == f0, "Q3_K n=768 nc=%d used fallback", nc);
#else
                (void)f0;
#endif
                for (int c = 0; c < nc; c++) {
                    float one = vec_dot(T_Q3_K, row3, xs9[c], N3);
                    CHECK(memcmp(&out9[c], &one, 4) == 0, "Q3_K n=768 nc=%d col=%d mismatch", nc, c);
                }
            }
            vec_dot_multi(T_Q3_K, row3, xs9, NC9, N3, out9);
            for (int c = 0; c < NC9; c++) {
                float one = vec_dot(T_Q3_K, row3, xs9[c], N3);
                CHECK(memcmp(&out9[c], &one, 4) == 0, "Q3_K n=768 nc=9 guarded fallback col=%d mismatch", c);
            }
        }
    }

    if (g_fail) { fprintf(stderr, "test_quants_simd: %d FAILURES\n", g_fail); return 1; }
    printf("test_quants_simd: OK\n");
    return 0;
}
