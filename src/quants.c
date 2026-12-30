// RUNNER_NO_SIMD (cross-ISA bit-exactness experiment, R12.1): compile the
// scalar reference kernels only, so the reduction order is the source order
// on every ISA. The SIMD selection below is preprocessor-keyed on the
// target's own macros; undefining them here is the whole switch.
#ifdef RUNNER_NO_SIMD
#undef __AVX2__
#undef __FMA__
#undef __F16C__
#undef __AVX512F__
#undef __AVX512VNNI__
#undef __AVX512VL__
#undef __ARM_NEON
#endif
// Quantization block formats (ggml-compatible), dot kernels, threadpool.
#include "quants.h"
#include "fp16.h"
#include "tpool.h"
#include "fpenv.h"

#include <math.h>
#include "pmath.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>

// ---------------------------------------------------------------- fp16 table

float g_f16_table[65536];

static float f16_decode(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else { // subnormal
            uint32_t e = 113;
            while (!(mant & 0x400)) { mant <<= 1; e--; }
            mant &= 0x3FF;
            f = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    union { uint32_t u; float fl; } v = { f };
    return v.fl;
}

static void dot_tables_init(void);

static void f16_build(void) {
    for (uint32_t i = 0; i < 65536; i++) g_f16_table[i] = f16_decode((uint16_t)i);
    dot_tables_init();
}

// Once per process, from any thread. model_load calls it, so a program that
// loads a model needs no call of its own: the table used to be filled only
// by a caller that remembered to, and one that forgot read every f16 value
// (the KV cache, a block's scale) as zero without an error.
void f16_init(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, f16_build);
}

// MXFP4's E8M0 block scale, 2^(e-127), and the half of it the SIMD kernels
// use with their doubled-integer value table, one entry per scale byte and
// computed by the expressions the kernels used to evaluate per block: a
// libm ldexpf call per 32 weights was most of the arm64 dot's time (an M1
// core read MXFP4 rows 1.67x faster from the table).
static float g_e8m0[256], g_e8m0_half[256];
// NVFP4's UE4M3 sub-block scales as floats (ue4m3_to_fp32, below), and the same halved for the doubled-integer E2M1
// table the SIMD dot shuffles (R4.48.15). The smallest nonzero scale is 2^-9, so the half is a normal float.
static float g_ue4m3[256], g_ue4m3_half[256];
static float ue4m3_to_fp32(uint8_t x);


// ---------------------------------------------------------------- block defs

#define QK 32
#define QK_K 256

typedef struct { f16_t d; uint8_t qs[QK / 2]; }                  block_q4_0; // 18
typedef struct { f16_t d, m; uint8_t qs[QK / 2]; }               block_q4_1; // 20
typedef struct { f16_t d; uint8_t qh[4]; uint8_t qs[QK / 2]; }   block_q5_0; // 22
typedef struct { f16_t d, m; uint8_t qh[4]; uint8_t qs[QK / 2]; } block_q5_1; // 24
typedef struct { f16_t d; int8_t qs[QK]; }                       block_q8_0; // 34
typedef struct { uint8_t scales[QK_K / 16]; uint8_t qs[QK_K / 4]; f16_t d, dmin; } block_q2_K; // 84
typedef struct { uint8_t hmask[QK_K / 8]; uint8_t qs[QK_K / 4]; uint8_t scales[12]; f16_t d; } block_q3_K; // 110
typedef struct { f16_t d, dmin; uint8_t scales[12]; uint8_t qs[QK_K / 2]; } block_q4_K; // 144
typedef struct { f16_t d, dmin; uint8_t scales[12]; uint8_t qh[QK_K / 8]; uint8_t qs[QK_K / 2]; } block_q5_K; // 176
typedef struct { uint8_t ql[QK_K / 2]; uint8_t qh[QK_K / 4]; int8_t scales[QK_K / 16]; f16_t d; } block_q6_K; // 210
typedef struct { f16_t d; uint8_t qs[QK / 2]; }                  block_iq4_nl; // 18
typedef struct { f16_t d; uint16_t scales_h; uint8_t scales_l[QK_K / 64]; uint8_t qs[QK_K / 2]; } block_iq4_xs; // 136
// OCP microscaling FP4: one E8M0 (power-of-two) block scale byte + 32 packed
// E2M1 4-bit codes (the gpt-oss expert-tensor format).
typedef struct { uint8_t e; uint8_t qs[QK / 2]; }               block_mxfp4; // 17
// NVIDIA FP4: a 64-element super-block of four 16-element sub-blocks, one
// UE4M3 scale byte each, then 32 packed E2M1 4-bit codes. llama.cpp
// block_nvfp4 (PR 19769), byte-identical: within sub-block s, byte j's low
// nibble is element j and its high nibble element j+8.
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16
typedef struct { uint8_t d[QK_NVFP4 / QK_NVFP4_SUB]; uint8_t qs[QK_NVFP4 / 2]; } block_nvfp4; // 36
// Q2_0 (llama.cpp ggml-common.h, byte-identical): one f16 scale, then 64
// two-bit codes packed four per byte, element j at bits (j%4)*2 of byte j/4;
// code q decodes to (q - 1) * d, so the levels are {-1, 0, +1, +2} * d.
#define QK2_0 64
typedef struct { f16_t d; uint8_t qs[QK2_0 / 4]; } block_q2_0; // 18
// codebook i-quants (llama.cpp b10353 ggml-common.h shapes, byte-identical)
typedef struct { f16_t d; uint16_t qs[QK_K / 8]; } block_iq2_xxs; // 66
typedef struct { f16_t d; uint16_t qs[QK_K / 8]; uint8_t scales[QK_K / 32]; } block_iq2_xs; // 74
typedef struct { f16_t d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t scales[QK_K / 32]; } block_iq2_s; // 82
typedef struct { f16_t d; uint8_t qs[3 * QK_K / 8]; } block_iq3_xxs; // 98
typedef struct { f16_t d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t signs[QK_K / 8]; uint8_t scales[QK_K / 64]; } block_iq3_s; // 110
typedef struct { f16_t d; uint8_t qs[QK_K / 8]; uint16_t qh[QK_K / 32]; } block_iq1_s; // 50
typedef struct { uint8_t qs[QK_K / 8]; uint8_t qh[QK_K / 16]; uint8_t scales[QK_K / 32]; } block_iq1_m; // 56
#define IQ1S_DELTA 0.125f
#include "quants_iq_grids.h"

// Float twins of the IQ3 grids, and an 8-lane float sign mask per sign byte,
// for the fused IQ3_S / IQ3_XXS dots: a grid word's four magnitudes load as
// four floats and a sign byte becomes an XOR of the float sign bits. These
// are the values the int8 decode widened to (the magnitudes are small
// nonzero integers, exact in float, and negating one is exact), without the
// byte assembly and widening on the hot path. Built once by f16_init.
static _Alignas(32) float g_iq3s_gridf[512][4];
static _Alignas(32) float g_iq3xxs_gridf[256][4];
static _Alignas(32) uint32_t g_iq_sign8[256][8];

const uint32_t *quants_iq3xxs_grid(void) { return iq3xxs_grid; }
const uint32_t *quants_iq3s_grid(void)   { return iq3s_grid; }
const uint8_t  *quants_ksigns_iq2xs(void){ return ksigns_iq2xs; }

static void dot_tables_init(void) {
    for (int e = 0; e < 256; e++) {
        g_e8m0[e] = ldexpf(1.0f, e - 127);
        g_e8m0_half[e] = 0.5f * ldexpf(1.0f, e - 127);
        g_ue4m3[e] = ue4m3_to_fp32((uint8_t)e);
        g_ue4m3_half[e] = 0.5f * g_ue4m3[e];
    }
    for (int g = 0; g < 512; g++) {
        const uint8_t *m = (const uint8_t *)(iq3s_grid + g);
        for (int j = 0; j < 4; j++) g_iq3s_gridf[g][j] = m[j];
    }
    for (int g = 0; g < 256; g++) {
        const uint8_t *m = (const uint8_t *)(iq3xxs_grid + g);
        for (int j = 0; j < 4; j++) g_iq3xxs_gridf[g][j] = m[j];
    }
    for (int v = 0; v < 256; v++)
        for (int j = 0; j < 8; j++) g_iq_sign8[v][j] = (v >> j & 1) ? 0x80000000u : 0;
}

// IQ3_S: group g (0..7) of a 32-weight sub-block indexes the grid with qs[g]
// and bit g of the sub-block's qh byte as its ninth bit (dq_iq3_s's shifts)
#if (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)) || \
    (defined(__aarch64__) && defined(__ARM_NEON))
static inline const float *iq3s_wf(const uint8_t *qs, unsigned h, int g) {
    return g_iq3s_gridf[qs[g] | (((h >> g) & 1) << 8)];
}
#endif


static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// E2M1 magnitudes {0,.5,1,1.5,2,3,4,6} with sign in the high nibble half;
// numerically identical to ggml's integer table halved (matches gpt-oss GGUFs).
static const float kvalues_mxfp4[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// the same E2M1 table doubled to integers so SIMD nibble lookups can run in
// int8 (pshufb / tbl); the 0.5 factor is folded into the block scale
#if (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)) || \
    (defined(__aarch64__) && defined(__ARM_NEON))
static const int8_t kvalues_mxfp4_i8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};
#endif

int ggml_block_size(int type) {
    switch (type) {
        case T_F32: case T_F16: case T_BF16: return 1;
        case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0:
        case T_IQ4_NL: case T_MXFP4: return QK;
        case T_NVFP4: return QK_NVFP4;
        case T_Q2_0: return QK2_0;
        case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_Q2_K: case T_Q3_K:
        case T_IQ4_XS:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
        case T_IQ3_XXS: case T_IQ3_S:
        case T_IQ1_S: case T_IQ1_M: return QK_K;
        default: return 1;
    }
}

size_t ggml_type_size(int type) {
    switch (type) {
        case T_F32:  return 4;
        case T_F16:  return 2;
        case T_BF16: return 2;
        case T_Q4_0: return sizeof(block_q4_0);
        case T_Q4_1: return sizeof(block_q4_1);
        case T_Q5_0: return sizeof(block_q5_0);
        case T_Q5_1: return sizeof(block_q5_1);
        case T_Q8_0: return sizeof(block_q8_0);
        case T_Q4_K: return sizeof(block_q4_K);
        case T_Q5_K: return sizeof(block_q5_K);
        case T_Q6_K: return sizeof(block_q6_K);
        case T_Q2_K: return sizeof(block_q2_K);
        case T_Q3_K: return sizeof(block_q3_K);
        case T_IQ4_NL: return sizeof(block_iq4_nl);
        case T_IQ4_XS: return sizeof(block_iq4_xs);
        case T_IQ2_XXS: return sizeof(block_iq2_xxs);
        case T_IQ2_XS: return sizeof(block_iq2_xs);
        case T_IQ2_S: return sizeof(block_iq2_s);
        case T_IQ3_XXS: return sizeof(block_iq3_xxs);
        case T_IQ3_S: return sizeof(block_iq3_s);
        case T_IQ1_S: return sizeof(block_iq1_s);
        case T_IQ1_M: return sizeof(block_iq1_m);
        case T_MXFP4: return sizeof(block_mxfp4);
        case T_NVFP4: return sizeof(block_nvfp4);
        case T_Q2_0: return sizeof(block_q2_0);
        default:     return 1;
    }
}

const char *ggml_type_name(int type) {
    switch (type) {
        case T_F32: return "F32";   case T_F16: return "F16";  case T_BF16: return "BF16";
        case T_Q4_0: return "Q4_0"; case T_Q4_1: return "Q4_1";
        case T_Q5_0: return "Q5_0"; case T_Q5_1: return "Q5_1";
        case T_Q8_0: return "Q8_0";
        case T_Q4_K: return "Q4_K"; case T_Q5_K: return "Q5_K"; case T_Q6_K: return "Q6_K";
        case T_Q2_K: return "Q2_K"; case T_Q3_K: return "Q3_K";
        case T_IQ4_NL: return "IQ4_NL"; case T_IQ4_XS: return "IQ4_XS";
        case T_IQ2_XXS: return "IQ2_XXS"; case T_IQ2_XS: return "IQ2_XS";
        case T_IQ2_S: return "IQ2_S";
        case T_IQ3_XXS: return "IQ3_XXS"; case T_IQ3_S: return "IQ3_S";
        case T_IQ1_S: return "IQ1_S"; case T_IQ1_M: return "IQ1_M";
        case T_MXFP4: return "MXFP4";
        // named but not decoded: the refusal names the format and the reader
        // learns "runner lacks NVFP4", not "my file is garbage"
        case T_NVFP4: return "NVFP4";
        case T_Q2_0: return "Q2_0";
        case T_Q1_0: return "Q1_0";
        default: return "?";
    }
}

bool ggml_type_supported(int type) {
    switch (type) {
        case T_F32: case T_F16: case T_BF16:
        case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0:
        case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K:
        case T_IQ4_NL: case T_IQ4_XS: case T_MXFP4: case T_NVFP4:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
        case T_IQ3_XXS: case T_IQ3_S: case T_IQ1_S: case T_IQ1_M:
        case T_Q2_0:
            return true;
        default:
            return false;
    }
}

// ---------------------------------------------------------------- dequant

// Q2_0, per ggml dequantize_row_q2_0: 00 = -1, 01 = 0, 10 = +1, 11 = +2.
static void dq_q2_0(const block_q2_0 *b, float *y) {
    const float d = f16_to_f32(b->d);
    for (int j = 0; j < QK2_0; j++)
        y[j] = (float)((int)((b->qs[j >> 2] >> ((j & 3) * 2)) & 3) - 1) * d;
}

static void dq_mxfp4(const block_mxfp4 *b, float *y) {
    // E8M0 block scale: the byte is a biased power-of-two exponent, 2^(e-127).
    float d = g_e8m0[b->e];
    for (int j = 0; j < 16; j++) {
        y[j]      = kvalues_mxfp4[b->qs[j] & 0xF] * d;
        y[j + 16] = kvalues_mxfp4[b->qs[j] >> 4]  * d;
    }
}

// UE4M3 sub-block scale (MIT, The ggml authors; see NOTICE), verbatim
// llama.cpp ggml_ue4m3_to_fp32 EXCEPT the
// trailing *0.5f: upstream pairs that halving with its doubled-integer E2M1
// table, and kvalues_mxfp4 above is already the halved float table, so the
// two conventions meet at identical values by dropping both factors.
static float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    if (exp == 0) return ldexpf((float)man, -9);
    return ldexpf(1.0f + (float)man / 8.0f, exp - 7);
}

static void dq_nvfp4(const block_nvfp4 *b, float *y) {
    for (int s = 0; s < QK_NVFP4 / QK_NVFP4_SUB; s++) {
        float d = ue4m3_to_fp32(b->d[s]);
        const uint8_t *q = b->qs + s * (QK_NVFP4_SUB / 2);
        float *yb = y + s * QK_NVFP4_SUB;
        for (int j = 0; j < QK_NVFP4_SUB / 2; j++) {
            yb[j]     = kvalues_mxfp4[q[j] & 0xF] * d;
            yb[j + 8] = kvalues_mxfp4[q[j] >> 4]  * d;
        }
    }
}

static void dq_q4_0(const block_q4_0 *b, float *y) {
    float d = f16_to_f32(b->d);
    for (int j = 0; j < 16; j++) {
        y[j]      = ((b->qs[j] & 0xF) - 8) * d;
        y[j + 16] = ((b->qs[j] >> 4)  - 8) * d;
    }
}

static void dq_q4_1(const block_q4_1 *b, float *y) {
    float d = f16_to_f32(b->d), m = f16_to_f32(b->m);
    for (int j = 0; j < 16; j++) {
        y[j]      = (b->qs[j] & 0xF) * d + m;
        y[j + 16] = (b->qs[j] >> 4)  * d + m;
    }
}

static void dq_q5_0(const block_q5_0 *b, float *y) {
    float d = f16_to_f32(b->d);
    uint32_t qh; memcpy(&qh, b->qh, 4);
    for (int j = 0; j < 16; j++) {
        int x0 = (b->qs[j] & 0xF) | (((qh >> j) & 1) << 4);
        int x1 = (b->qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4);
        y[j]      = (x0 - 16) * d;
        y[j + 16] = (x1 - 16) * d;
    }
}

static void dq_q5_1(const block_q5_1 *b, float *y) {
    float d = f16_to_f32(b->d), m = f16_to_f32(b->m);
    uint32_t qh; memcpy(&qh, b->qh, 4);
    for (int j = 0; j < 16; j++) {
        int x0 = (b->qs[j] & 0xF) | (((qh >> j) & 1) << 4);
        int x1 = (b->qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4);
        y[j]      = x0 * d + m;
        y[j + 16] = x1 * d + m;
    }
}

static void dq_q8_0(const block_q8_0 *b, float *y) {
    float d = f16_to_f32(b->d);
    for (int j = 0; j < QK; j++) y[j] = b->qs[j] * d;
}

static void dq_q2_K(const block_q2_K *b, float *y) {
    float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc = b->scales[is++];
            float dl = d * (sc & 0xF), ml = dmin * (sc >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * ((q[l] >> shift) & 3) - ml;
            sc = b->scales[is++];
            dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

static inline void unpack_q3_K_scales(const uint8_t *src, int8_t out[16]) {
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    memcpy(aux, src, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    memcpy(out, aux, 16);
}

static void dq_q3_K(const block_q3_K *b, float *y) {
    int8_t scales[16];
    unpack_q3_K_scales(b->scales, scales);

    float d_all = f16_to_f32(b->d);
    const uint8_t *q = b->qs, *hm = b->hmask;
    uint8_t m = 1;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            float dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; l++)
                *y++ = dl * (((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; l++)
                *y++ = dl * (((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2; m <<= 1;
        }
        q += 32;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j    ] >> 6) << 4);
    }
}

static void dq_q4_K(const block_q4_K *b, float *y) {
    float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is + 0, b->scales, &sc, &mn);
        float d1 = d * sc, m1 = dmin * mn;
        get_scale_min_k4(is + 1, b->scales, &sc, &mn);
        float d2 = d * sc, m2 = dmin * mn;
        for (int l = 0; l < 32; l++) y[l]      = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; l++) y[l + 32] = d2 * (q[l] >> 4)  - m2;
        q += 32; is += 2; y += 64;
    }
}

static void dq_q5_K(const block_q5_K *b, float *y) {
    float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs, *qh = b->qh;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is + 0, b->scales, &sc, &mn);
        float d1 = d * sc, m1 = dmin * mn;
        get_scale_min_k4(is + 1, b->scales, &sc, &mn);
        float d2 = d * sc, m2 = dmin * mn;
        for (int l = 0; l < 32; l++) y[l]      = d1 * ((q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; l++) y[l + 32] = d2 * ((q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
        q += 32; is += 2; y += 64; u1 <<= 2; u2 <<= 2;
    }
}

static void dq_q6_K(const block_q6_K *b, float *y) {
    float d = f16_to_f32(b->d);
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

static void dq_iq4_nl(const block_iq4_nl *b, float *y) {
    float d = f16_to_f32(b->d);
    for (int j = 0; j < 16; j++) {
        y[j]      = d * kvalues_iq4nl[b->qs[j] & 0xF];
        y[j + 16] = d * kvalues_iq4nl[b->qs[j] >> 4];
    }
}

static void dq_iq4_xs(const block_iq4_xs *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs;
    for (int ib = 0; ib < QK_K / 32; ib++) {
        int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                 (((b->scales_h >> 2 * ib) & 3) << 4);
        float dl = d * (ls - 32);
        for (int j = 0; j < 16; j++) {
            y[j]      = dl * kvalues_iq4nl[qs[j] & 0xF];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
        qs += 16; y += 32;
    }
}

// ------------------------------------------------- codebook i-quant dequant
// Transcribed per-block from llama.cpp b10353 ggml-quants.c
// dequantize_row_iq* (the outer nb loop lives in dequant_row here); the
// codebook grids and sign tables are in quants_iq_grids.h, verbatim. MIT,
// The ggml authors: LICENSES/ggml-MIT.txt (see NOTICE).

static void dq_iq2_xxs(const block_iq2_xxs *b, float *y) {
    float d = f16_to_f32(b->d);
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(aux32, b->qs + 4 * ib32, 2 * sizeof(uint32_t));
        float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
            uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
            for (int j = 0; j < 8; j++)
                y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

static void dq_iq2_xs(const block_iq2_xs *b, float *y) {
    float d = f16_to_f32(b->d);
    float db[2];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        db[0] = d * (0.5f + (b->scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (b->scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid =
                (const uint8_t *)(iq2xs_grid + (b->qs[4 * ib32 + l] & 511));
            uint8_t signs = ksigns_iq2xs[b->qs[4 * ib32 + l] >> 9];
            for (int j = 0; j < 8; j++)
                y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

static void dq_iq2_s(const block_iq2_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->qs + QK_K / 8;
    float db[2];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        db[0] = d * (0.5f + (b->scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (b->scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            float dl = db[l / 2];
            const uint8_t *grid = (const uint8_t *)
                (iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
            for (int j = 0; j < 8; j++)
                y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

static void dq_iq3_xxs(const block_iq3_xxs *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *scales_and_signs = b->qs + QK_K / 4;
    uint32_t aux32;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
        float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) {
            uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const uint8_t *grid1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t *grid2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; j++) {
                y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

static void dq_iq3_s(const block_iq3_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->signs;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        float db1 = d * (1 + 2 * (b->scales[ib32 / 2] & 0xf));
        float db2 = d * (1 + 2 * (b->scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid1 = (const uint8_t *)
                (iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
            const uint8_t *grid2 = (const uint8_t *)
                (iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; j++) {
                y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid1 = (const uint8_t *)
                (iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
            const uint8_t *grid2 = (const uint8_t *)
                (iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; j++) {
                y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

static void dq_iq1_s(const block_iq1_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs;
    const uint16_t *qh = b->qh;
    for (int ib = 0; ib < QK_K / 32; ib++) {
        float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
        float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; l++) {
            const int8_t *grid = (const int8_t *)
                (iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; j++) y[j] = dl * (grid[j] + delta);
            y += 8;
        }
        qs += 4;
    }
}

static void dq_iq1_m(const block_iq1_m *b, float *y) {
    // the block-level fp16 scale is scattered across the top nibbles of the
    // four 16-bit scale words (llama.cpp iq1m_scale_t)
    const uint16_t *sc = (const uint16_t *)b->scales;
    f16_t sd = (f16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                       ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    float d = f16_to_f32(sd);
    const uint8_t *qs = b->qs, *qh = b->qh;
    float delta[4];
    uint16_t idx[4];
    for (int ib = 0; ib < QK_K / 32; ib++) {
        float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
        idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
        idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
        idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
        delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
        delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 2; l++) {
            const int8_t *grid = (const int8_t *)(iq1s_grid + idx[l]);
            for (int j = 0; j < 8; j++) y[j] = dl1 * (grid[j] + delta[l]);
            y += 8;
        }
        for (int l = 2; l < 4; l++) {
            const int8_t *grid = (const int8_t *)(iq1s_grid + idx[l]);
            for (int j = 0; j < 8; j++) y[j] = dl2 * (grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
// vectorized block dequant for the batched prompt path (dequant once, dot
// many); the same unpack tricks as the vec_dot kernels below, storing floats
static inline void st8i(float *y, __m128i v8lo) {
    _mm256_storeu_ps(y, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8lo)));
}
static inline void st16i(float *y, __m128i v16) {
    st8i(y, v16);
    st8i(y + 8, _mm_srli_si128(v16, 8));
}
static inline void scale16(float *y, float d) {
    __m256 dv = _mm256_set1_ps(d);
    _mm256_storeu_ps(y,     _mm256_mul_ps(_mm256_loadu_ps(y),     dv));
    _mm256_storeu_ps(y + 8, _mm256_mul_ps(_mm256_loadu_ps(y + 8), dv));
}
static void dq_q4_0_avx2(const block_q4_0 *b, float *y) {
    const __m128i mF = _mm_set1_epi8(0xF), m8 = _mm_set1_epi8(8);
    float d = f16_to_f32(b->d);
    __m128i q = _mm_loadu_si128((const __m128i *)b->qs);
    st16i(y,      _mm_sub_epi8(_mm_and_si128(q, mF), m8));
    st16i(y + 16, _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mF), m8));
    scale16(y, d); scale16(y + 16, d);
}
static void dq_q8_0_avx2(const block_q8_0 *b, float *y) {
    float d = f16_to_f32(b->d);
    st16i(y,      _mm_loadu_si128((const __m128i *)b->qs));
    st16i(y + 16, _mm_loadu_si128((const __m128i *)(b->qs + 16)));
    scale16(y, d); scale16(y + 16, d);
}
static void dq_q4_K_avx2(const block_q4_K *b, float *y) {
    const __m128i mF = _mm_set1_epi8(0xF);
    float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is + 0, b->scales, &sc, &mn);
        float d1 = d * sc, m1 = dmin * mn;
        get_scale_min_k4(is + 1, b->scales, &sc, &mn);
        float d2 = d * sc, m2 = dmin * mn;
        __m256 d1v = _mm256_set1_ps(d1), m1v = _mm256_set1_ps(m1);
        __m256 d2v = _mm256_set1_ps(d2), m2v = _mm256_set1_ps(m2);
        for (int l = 0; l < 32; l += 16) {
            __m128i qv = _mm_loadu_si128((const __m128i *)(q + l));
            __m128i lo = _mm_and_si128(qv, mF);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), mF);
            st16i(y + l, lo);
            st16i(y + 32 + l, hi);
            for (int o = 0; o < 16; o += 8) {
                _mm256_storeu_ps(y + l + o, _mm256_fmsub_ps(
                    _mm256_loadu_ps(y + l + o), d1v, m1v));
                _mm256_storeu_ps(y + 32 + l + o, _mm256_fmsub_ps(
                    _mm256_loadu_ps(y + 32 + l + o), d2v, m2v));
            }
        }
        q += 32; is += 2; y += 64;
    }
}
static void dq_q5_K_avx2(const block_q5_K *b, float *y) {
    const __m128i mF = _mm_set1_epi8(0xF), m10 = _mm_set1_epi8(0x10), z = _mm_setzero_si128();
    float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs, *qh = b->qh;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is + 0, b->scales, &sc, &mn);
        float d1 = d * sc, m1 = dmin * mn;
        get_scale_min_k4(is + 1, b->scales, &sc, &mn);
        float d2 = d * sc, m2 = dmin * mn;
        __m256 d1v = _mm256_set1_ps(d1), m1v = _mm256_set1_ps(m1);
        __m256 d2v = _mm256_set1_ps(d2), m2v = _mm256_set1_ps(m2);
        __m128i u1v = _mm_set1_epi8((char)u1), u2v = _mm_set1_epi8((char)u2);
        for (int l = 0; l < 32; l += 16) {
            __m128i qv = _mm_loadu_si128((const __m128i *)(q + l));
            __m128i hv = _mm_loadu_si128((const __m128i *)(qh + l));
            __m128i h1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hv, u1v), z), m10);
            __m128i h2 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hv, u2v), z), m10);
            __m128i lo = _mm_add_epi8(_mm_and_si128(qv, mF), h1);
            __m128i hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(qv, 4), mF), h2);
            st16i(y + l, lo);
            st16i(y + 32 + l, hi);
            for (int o = 0; o < 16; o += 8) {
#if defined(RUNNER_CANON_KERNELS)
                _mm256_storeu_ps(y + l + o, _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(y + l + o), d1v), m1v));
                _mm256_storeu_ps(y + 32 + l + o, _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(y + 32 + l + o), d2v), m2v));
#else
                _mm256_storeu_ps(y + l + o, _mm256_fmsub_ps(
                    _mm256_loadu_ps(y + l + o), d1v, m1v));
                _mm256_storeu_ps(y + 32 + l + o, _mm256_fmsub_ps(
                    _mm256_loadu_ps(y + 32 + l + o), d2v, m2v));
#endif
            }
        }
        q += 32; is += 2; y += 64; u1 <<= 2; u2 <<= 2;
    }
}
static void dq_q6_K_avx2(const block_q6_K *b, float *y) {
    const __m128i mF = _mm_set1_epi8(0xF), m3 = _mm_set1_epi8(3),
                  m32 = _mm_set1_epi8(32);
    float d = f16_to_f32(b->d);
    const uint8_t *ql = b->ql, *qh = b->qh;
    const int8_t *sc = b->scales;
    for (int half = 0; half < 2; half++) {
        for (int base = 0; base < 32; base += 16) {
            int is = base / 16;
            __m128i l0 = _mm_loadu_si128((const __m128i *)(ql + base));
            __m128i l1 = _mm_loadu_si128((const __m128i *)(ql + base + 32));
            __m128i h  = _mm_loadu_si128((const __m128i *)(qh + base));
            __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l0, mF),
                    _mm_slli_epi16(_mm_and_si128(h, m3), 4)), m32);
            __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l1, mF),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), m3), 4)), m32);
            __m128i q3 = _mm_sub_epi8(_mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16(l0, 4), mF),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), m3), 4)), m32);
            __m128i q4 = _mm_sub_epi8(_mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16(l1, 4), mF),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), m3), 4)), m32);
            st16i(y + base, q1);        scale16(y + base,      d * sc[is]);
            st16i(y + 32 + base, q2);   scale16(y + 32 + base, d * sc[is + 2]);
            st16i(y + 64 + base, q3);   scale16(y + 64 + base, d * sc[is + 4]);
            st16i(y + 96 + base, q4);   scale16(y + 96 + base, d * sc[is + 6]);
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

// ---- codebook i-quants (same shapes as the NEON versions below: signed
// byte negate-select applies the sign table, then one widen+scale pass)
static const uint8_t avx2_iq_kmask[16] = { 1, 2, 4, 8, 16, 32, 64, 128,
                                           1, 2, 4, 8, 16, 32, 64, 128 };

static inline void avx2_iq_sign16(const uint8_t *mag, uint8_t s0, uint8_t s1,
                                  float *y, float db) {
    __m128i m = _mm_loadu_si128((const __m128i *)mag);
    __m128i sv = _mm_set_epi64x((long long)(0x0101010101010101ULL * s1),
                                (long long)(0x0101010101010101ULL * s0));
    __m128i km = _mm_loadu_si128((const __m128i *)avx2_iq_kmask);
    __m128i neg = _mm_cmpeq_epi8(_mm_and_si128(sv, km), km);
    __m128i v = _mm_blendv_epi8(m, _mm_sub_epi8(_mm_setzero_si128(), m), neg);
    st16i(y, v);
    scale16(y, db);
}

// eight IQ3 weights from the float grids: grid words a then b, signed by the
// eight bits of sign byte s
static inline __m256 avx2_iq_w8(const float *a, const float *b, uint8_t s) {
    __m256 m = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(a)),
                                    _mm_load_ps(b), 1);
    return _mm256_xor_ps(m, _mm256_load_ps((const float *)g_iq_sign8[s]));
}

static inline void avx2_iq1_16(const int8_t *g16, float dl, float d0, float d1,
                               float *y) {
    __m128i v = _mm_loadu_si128((const __m128i *)g16);
    __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
    __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
    lo = _mm256_mul_ps(_mm256_add_ps(lo, _mm256_set1_ps(d0)), _mm256_set1_ps(dl));
    hi = _mm256_mul_ps(_mm256_add_ps(hi, _mm256_set1_ps(d1)), _mm256_set1_ps(dl));
    _mm256_storeu_ps(y, lo);
    _mm256_storeu_ps(y + 8, hi);
}

static void dq_iq2_xxs_avx2(const block_iq2_xxs *b, float *y) {
    float d = f16_to_f32(b->d);
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(aux32, b->qs + 4 * ib32, 2 * sizeof(uint32_t));
        float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
        for (int half = 0; half < 2; half++) {
            memcpy(mag,     iq2xxs_grid + aux8[2 * half],     8);
            memcpy(mag + 8, iq2xxs_grid + aux8[2 * half + 1], 8);
            avx2_iq_sign16(mag,
                           ksigns_iq2xs[(aux32[1] >> (14 * half)) & 127],
                           ksigns_iq2xs[(aux32[1] >> (14 * half + 7)) & 127],
                           y, db);
            y += 16;
        }
    }
}

static void dq_iq2_xs_avx2(const block_iq2_xs *b, float *y) {
    float d = f16_to_f32(b->d);
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        float db[2] = { d * (0.5f + (b->scales[ib32] & 0xf)) * 0.25f,
                        d * (0.5f + (b->scales[ib32] >> 4)) * 0.25f };
        for (int half = 0; half < 2; half++) {
            uint16_t q0 = b->qs[4 * ib32 + 2 * half];
            uint16_t q1 = b->qs[4 * ib32 + 2 * half + 1];
            memcpy(mag,     iq2xs_grid + (q0 & 511), 8);
            memcpy(mag + 8, iq2xs_grid + (q1 & 511), 8);
            avx2_iq_sign16(mag, ksigns_iq2xs[q0 >> 9], ksigns_iq2xs[q1 >> 9],
                           y, db[half]);
            y += 16;
        }
    }
}

static void dq_iq2_s_avx2(const block_iq2_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->qs + QK_K / 8;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        float db[2] = { d * (0.5f + (b->scales[ib32] & 0xf)) * 0.25f,
                        d * (0.5f + (b->scales[ib32] >> 4)) * 0.25f };
        for (int half = 0; half < 2; half++) {
            int l0 = 2 * half, l1 = 2 * half + 1;
            memcpy(mag, iq2s_grid + (qs[l0] | ((qh[ib32] << (8 - 2 * l0)) & 0x300)), 8);
            memcpy(mag + 8, iq2s_grid + (qs[l1] | ((qh[ib32] << (8 - 2 * l1)) & 0x300)), 8);
            avx2_iq_sign16(mag, signs[l0], signs[l1], y, db[half]);
            y += 16;
        }
        qs += 4;
        signs += 4;
    }
}

static void dq_iq3_xxs_avx2(const block_iq3_xxs *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *sas = b->qs + QK_K / 4;
    uint32_t aux32;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(&aux32, sas + 4 * ib32, sizeof(uint32_t));
        float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int half = 0; half < 2; half++) {
            const uint8_t *q = qs + 4 * half;
            memcpy(mag,      iq3xxs_grid + q[0], 4);
            memcpy(mag + 4,  iq3xxs_grid + q[1], 4);
            memcpy(mag + 8,  iq3xxs_grid + q[2], 4);
            memcpy(mag + 12, iq3xxs_grid + q[3], 4);
            avx2_iq_sign16(mag,
                           ksigns_iq2xs[(aux32 >> (14 * half)) & 127],
                           ksigns_iq2xs[(aux32 >> (14 * half + 7)) & 127],
                           y, db);
            y += 16;
        }
        qs += 8;
    }
}

static void dq_iq3_s_avx2(const block_iq3_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->signs;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        float db1 = d * (1 + 2 * (b->scales[ib32 / 2] & 0xf));
        float db2 = d * (1 + 2 * (b->scales[ib32 / 2] >> 4));
        for (int k = 0; k < 2; k++) {
            float db = k ? db2 : db1;
            for (int half = 0; half < 2; half++) {
                int l0 = 2 * half, l1 = 2 * half + 1;
                memcpy(mag, iq3s_grid + (qs[2 * l0] | ((qh[k] << (8 - 2 * l0)) & 256)), 4);
                memcpy(mag + 4, iq3s_grid + (qs[2 * l0 + 1] | ((qh[k] << (7 - 2 * l0)) & 256)), 4);
                memcpy(mag + 8, iq3s_grid + (qs[2 * l1] | ((qh[k] << (8 - 2 * l1)) & 256)), 4);
                memcpy(mag + 12, iq3s_grid + (qs[2 * l1 + 1] | ((qh[k] << (7 - 2 * l1)) & 256)), 4);
                avx2_iq_sign16(mag, signs[l0], signs[l1], y, db);
                y += 16;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

static void dq_iq1_s_avx2(const block_iq1_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs;
    const uint16_t *qh = b->qh;
    int8_t g16[16];
    for (int ib = 0; ib < QK_K / 32; ib++) {
        float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
        float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int half = 0; half < 2; half++) {
            int l0 = 2 * half, l1 = 2 * half + 1;
            memcpy(g16, iq1s_grid + (qs[l0] | (((qh[ib] >> 3 * l0) & 7) << 8)), 8);
            memcpy(g16 + 8, iq1s_grid + (qs[l1] | (((qh[ib] >> 3 * l1) & 7) << 8)), 8);
            avx2_iq1_16(g16, dl, delta, delta, y);
            y += 16;
        }
        qs += 4;
    }
}

// Q2_0: the 16 code bytes hold four 2-bit planes (element 4k+s is bits 2s of
// byte k). Mask each plane, then interleave bytes (plane 0 with 1, 2 with 3)
// and words so the 64 codes come back in element order: 16 per vector,
// four vectors. Code - 1 is the level; one block scale.
static inline void q2_0_unpack_avx2(const uint8_t *qs, __m128i out[4]) {
    const __m128i m3 = _mm_set1_epi8(3), one = _mm_set1_epi8(1);
    __m128i q  = _mm_loadu_si128((const __m128i *)qs);
    __m128i p0 = _mm_and_si128(q, m3);
    __m128i p1 = _mm_and_si128(_mm_srli_epi16(q, 2), m3);
    __m128i p2 = _mm_and_si128(_mm_srli_epi16(q, 4), m3);
    __m128i p3 = _mm_and_si128(_mm_srli_epi16(q, 6), m3);
    __m128i a = _mm_unpacklo_epi8(p0, p1), b = _mm_unpacklo_epi8(p2, p3);
    __m128i c = _mm_unpackhi_epi8(p0, p1), d = _mm_unpackhi_epi8(p2, p3);
    out[0] = _mm_sub_epi8(_mm_unpacklo_epi16(a, b), one);   // elements  0..15
    out[1] = _mm_sub_epi8(_mm_unpackhi_epi16(a, b), one);   // elements 16..31
    out[2] = _mm_sub_epi8(_mm_unpacklo_epi16(c, d), one);   // elements 32..47
    out[3] = _mm_sub_epi8(_mm_unpackhi_epi16(c, d), one);   // elements 48..63
}

static void dq_q2_0_avx2(const block_q2_0 *b, float *y) {
    __m128i e[4];
    q2_0_unpack_avx2(b->qs, e);
    const __m256 d = _mm256_set1_ps(f16_to_f32(b->d));
    for (int k = 0; k < 4; k++) {
        __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e[k]));
        __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e[k], 8)));
        _mm256_storeu_ps(y + 16 * k,     _mm256_mul_ps(lo, d));
        _mm256_storeu_ps(y + 16 * k + 8, _mm256_mul_ps(hi, d));
    }
}

// MXFP4 on x86 (R3.73). Each value is the scalar decode's one multiply,
// kvalues_mxfp4[code] * g_e8m0[e], with the same two operands, so the bits
// are dq_mxfp4's under any MXCSR (tests/test_quants_simd.c checks every code
// at every exponent). The table value is looked up whole, never rebuilt: code
// 8 is +0.0 in the table, so a sign taken from bit 3 would give -0.0 there,
// and the half scale the int8 kernels fold in is not the full one once
// denormals-are-zero flushes it (exponent 1). AVX-512 permutes all sixteen
// entries at once; AVX2 permutes each half of eight and blends on bit 3.
// It replaced the C decode, a table lookup per weight behind a switch per
// 32 weights, in the batched prefill's weight decode: about 1 ns a weight
// per worker on a Zen 4, six times Q4_K's SIMD decode (the R3.60 bench).
static inline void dq_mxfp4_avx2(const block_mxfp4 *b, float *y) {
    const __m128i mF = _mm_set1_epi8(0xF);
    const __m128i q  = _mm_loadu_si128((const __m128i *)b->qs);
    const __m128i lo = _mm_and_si128(q, mF);                       // codes of y[0..15]
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mF);    // codes of y[16..31]
#if defined(__AVX512F__)
    const __m512 tbl = _mm512_loadu_ps(kvalues_mxfp4);
    const __m512 d = _mm512_set1_ps(g_e8m0[b->e]);
    _mm512_storeu_ps(y,      _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(lo), tbl), d));
    _mm512_storeu_ps(y + 16, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(hi), tbl), d));
#else
    const __m256 t0 = _mm256_loadu_ps(kvalues_mxfp4), t1 = _mm256_loadu_ps(kvalues_mxfp4 + 8);
    const __m256 d = _mm256_set1_ps(g_e8m0[b->e]);
    const __m128i part[4] = { lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8) };
    for (int k = 0; k < 4; k++) {
        __m256i idx = _mm256_cvtepu8_epi32(part[k]);
        // bit 3 of the code picks the table's second half (blendv reads bit 31)
        __m256 v = _mm256_blendv_ps(_mm256_permutevar8x32_ps(t0, idx),
                                    _mm256_permutevar8x32_ps(t1, idx),
                                    _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
        _mm256_storeu_ps(y + 8 * k, _mm256_mul_ps(v, d));
    }
#endif
}

// NVFP4 (R4.48.15): kvalues_mxfp4[code] * UE4M3[scale] with the same two operands as dq_nvfp4, so the bits are its
// bits (tests/test_nvfp4_dot.c checks every code at every scale byte). Sub-block s holds sixteen values: the low
// nibbles of its eight bytes are values 0..7, the high nibbles 8..15. Each half of eight goes through the table's
// two halves and a blend on bit 3, as dq_mxfp4_avx2's AVX2 branch does. AVX2 only (no AVX-512 branch yet).
static inline void dq_nvfp4_avx2(const block_nvfp4 *b, float *y) {
    const __m128i mF = _mm_set1_epi8(0xF);
#if defined(__AVX512F__)
    const __m512 tbl = _mm512_loadu_ps(kvalues_mxfp4);
    for (int h = 0; h < 2; h++) {                       // sub-blocks 2h and 2h + 1
        const __m128i q  = _mm_loadu_si128((const __m128i *)(b->qs + 16 * h));
        const __m128i lo = _mm_and_si128(q, mF), hi = _mm_and_si128(_mm_srli_epi16(q, 4), mF);
        const __m128i s0 = _mm_unpacklo_epi64(lo, hi);
        const __m128i s1 = _mm_unpackhi_epi64(lo, hi);
        _mm512_storeu_ps(y + 32 * h,
                         _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(s0), tbl),
                                       _mm512_set1_ps(g_ue4m3[b->d[2 * h]])));
        _mm512_storeu_ps(y + 32 * h + 16,
                         _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(s1), tbl),
                                       _mm512_set1_ps(g_ue4m3[b->d[2 * h + 1]])));
    }
#else
    const __m256 t0 = _mm256_loadu_ps(kvalues_mxfp4), t1 = _mm256_loadu_ps(kvalues_mxfp4 + 8);
    for (int h = 0; h < 2; h++) {                       // sub-blocks 2h and 2h + 1
        const __m128i q  = _mm_loadu_si128((const __m128i *)(b->qs + 16 * h));
        const __m128i lo = _mm_and_si128(q, mF), hi = _mm_and_si128(_mm_srli_epi16(q, 4), mF);
        // values 0..7 and 8..15 of sub-block 2h, then of 2h + 1
        const __m128i part[4] = { lo, hi, _mm_srli_si128(lo, 8), _mm_srli_si128(hi, 8) };
        for (int k = 0; k < 4; k++) {
            const __m256i idx = _mm256_cvtepu8_epi32(part[k]);
            const __m256 v = _mm256_blendv_ps(_mm256_permutevar8x32_ps(t0, idx), _mm256_permutevar8x32_ps(t1, idx),
                                              _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
            _mm256_storeu_ps(y + 32 * h + 8 * k, _mm256_mul_ps(v, _mm256_set1_ps(g_ue4m3[b->d[2 * h + k / 2]])));
        }
    }
#endif
}

static void dq_iq1_m_avx2(const block_iq1_m *b, float *y) {
    const uint16_t *sc = (const uint16_t *)b->scales;
    f16_t sd = (f16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                       ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    float d = f16_to_f32(sd);
    const uint8_t *qs = b->qs, *qh = b->qh;
    int8_t g16[16];
    for (int ib = 0; ib < QK_K / 32; ib++) {
        float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        memcpy(g16,     iq1s_grid + (qs[0] | ((qh[0] << 8) & 0x700)), 8);
        memcpy(g16 + 8, iq1s_grid + (qs[1] | ((qh[0] << 4) & 0x700)), 8);
        avx2_iq1_16(g16, dl1,
                    qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                    qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA, y);
        y += 16;
        memcpy(g16,     iq1s_grid + (qs[2] | ((qh[1] << 8) & 0x700)), 8);
        memcpy(g16 + 8, iq1s_grid + (qs[3] | ((qh[1] << 4) & 0x700)), 8);
        avx2_iq1_16(g16, dl2,
                    qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                    qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA, y);
        y += 16;
        qs += 4;
        qh += 2;
    }
}
#endif

// NEON kernels (aarch64). Same math as the scalar code — only the
// accumulation order differs (4-lane FMA), so results can drift in the last
// ulps but stay well inside quantization noise, exactly like the AVX2 path.
#if defined(__aarch64__) && defined(__ARM_NEON)
#define RUNNER_NEON 1
#include <arm_neon.h>

// widen 16 signed bytes into four float32x4 lanes-in-order
static inline void i8_to_f32x4(int8x16_t q, float32x4_t f[4]) {
    int16x8_t lo = vmovl_s8(vget_low_s8(q));
    int16x8_t hi = vmovl_s8(vget_high_s8(q));
    f[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
    f[1] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
    f[2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
    f[3] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
}
// widen 16 unsigned bytes (nibble values) into the same four float32x4
// lanes-in-order. A table lookup moves byte k to the low byte of 32-bit lane
// k (index 255 reads zero), one TBL per four lanes where the widening chain
// took one and a half; the integers, and so the floats, are the same. The
// Q4_K/Q5_K kernels spend most of their instructions widening (arm64 dot
// about 10% faster per core on a 4096-wide row held in cache).
static const uint8_t u8_lane_idx[4][16] = {
    { 0, 255, 255, 255,  1, 255, 255, 255,  2, 255, 255, 255,  3, 255, 255, 255 },
    { 4, 255, 255, 255,  5, 255, 255, 255,  6, 255, 255, 255,  7, 255, 255, 255 },
    { 8, 255, 255, 255,  9, 255, 255, 255, 10, 255, 255, 255, 11, 255, 255, 255 },
    {12, 255, 255, 255, 13, 255, 255, 255, 14, 255, 255, 255, 15, 255, 255, 255 },
};
static inline void u8_to_f32x4(uint8x16_t q, float32x4_t f[4]) {
    f[0] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(q, vld1q_u8(u8_lane_idx[0]))));
    f[1] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(q, vld1q_u8(u8_lane_idx[1]))));
    f[2] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(q, vld1q_u8(u8_lane_idx[2]))));
    f[3] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(q, vld1q_u8(u8_lane_idx[3]))));
}
// dot of a full 32-value block (two 16-byte halves, already widened order):
// four independent mul+fma chains, summed at the end — a single accumulator
// serializes eight FMAs and halves throughput on wide cores
static inline float32x4_t dot32(int8x16_t qa, int8x16_t qb, const float *x) {
    float32x4_t fa[4], fb[4];
    i8_to_f32x4(qa, fa);
    i8_to_f32x4(qb, fb);
    float32x4_t t0 = vmulq_f32(fa[0], vld1q_f32(x));
    float32x4_t t1 = vmulq_f32(fa[1], vld1q_f32(x + 4));
    float32x4_t t2 = vmulq_f32(fa[2], vld1q_f32(x + 8));
    float32x4_t t3 = vmulq_f32(fa[3], vld1q_f32(x + 12));
    t0 = vfmaq_f32(t0, fb[0], vld1q_f32(x + 16));
    t1 = vfmaq_f32(t1, fb[1], vld1q_f32(x + 20));
    t2 = vfmaq_f32(t2, fb[2], vld1q_f32(x + 24));
    t3 = vfmaq_f32(t3, fb[3], vld1q_f32(x + 28));
    return vaddq_f32(vaddq_f32(t0, t1), vaddq_f32(t2, t3));
}
// same shape for unsigned nibble values, widened by table lookup
// dot32u on weights already widened to floats: the multi-column kernels
// widen a block once and give every column this same sequence
static inline float32x4_t dot32f(const float32x4_t fa[4], const float32x4_t fb[4],
                                 const float *x) {
    float32x4_t t0 = vmulq_f32(fa[0], vld1q_f32(x));
    float32x4_t t1 = vmulq_f32(fa[1], vld1q_f32(x + 4));
    float32x4_t t2 = vmulq_f32(fa[2], vld1q_f32(x + 8));
    float32x4_t t3 = vmulq_f32(fa[3], vld1q_f32(x + 12));
    t0 = vfmaq_f32(t0, fb[0], vld1q_f32(x + 16));
    t1 = vfmaq_f32(t1, fb[1], vld1q_f32(x + 20));
    t2 = vfmaq_f32(t2, fb[2], vld1q_f32(x + 24));
    t3 = vfmaq_f32(t3, fb[3], vld1q_f32(x + 28));
    return vaddq_f32(vaddq_f32(t0, t1), vaddq_f32(t2, t3));
}
static inline float32x4_t dot32u(uint8x16_t qa, uint8x16_t qb, const float *x) {
    float32x4_t fa[4], fb[4];
    u8_to_f32x4(qa, fa);
    u8_to_f32x4(qb, fb);
    return dot32f(fa, fb, x);
}
static inline float32x4_t sum32(const float *x) {
    float32x4_t t0 = vaddq_f32(vld1q_f32(x),      vld1q_f32(x + 16));
    float32x4_t t1 = vaddq_f32(vld1q_f32(x + 4),  vld1q_f32(x + 20));
    float32x4_t t2 = vaddq_f32(vld1q_f32(x + 8),  vld1q_f32(x + 24));
    float32x4_t t3 = vaddq_f32(vld1q_f32(x + 12), vld1q_f32(x + 28));
    return vaddq_f32(vaddq_f32(t0, t1), vaddq_f32(t2, t3));
}
// dot of one 16-byte vector with x[0..15], two chains
static inline float32x4_t dot16f(const float32x4_t f[4], const float *x) {
    float32x4_t t0 = vmulq_f32(f[0], vld1q_f32(x));
    float32x4_t t1 = vmulq_f32(f[1], vld1q_f32(x + 4));
    t0 = vfmaq_f32(t0, f[2], vld1q_f32(x + 8));
    t1 = vfmaq_f32(t1, f[3], vld1q_f32(x + 12));
    return vaddq_f32(t0, t1);
}
static inline float32x4_t dot16(int8x16_t q, const float *x) {
    float32x4_t f[4];
    i8_to_f32x4(q, f);
    return dot16f(f, x);
}
static inline void st16f(float *y, const float32x4_t f[4], float d) {
    vst1q_f32(y,      vmulq_n_f32(f[0], d));
    vst1q_f32(y + 4,  vmulq_n_f32(f[1], d));
    vst1q_f32(y + 8,  vmulq_n_f32(f[2], d));
    vst1q_f32(y + 12, vmulq_n_f32(f[3], d));
}
// y = d*q - m for 16 widened bytes
static inline void st16fm(float *y, const float32x4_t f[4], float d, float m) {
    float32x4_t dv = vdupq_n_f32(d), nm = vdupq_n_f32(-m);
    vst1q_f32(y,      vfmaq_f32(nm, f[0], dv));
    vst1q_f32(y + 4,  vfmaq_f32(nm, f[1], dv));
    vst1q_f32(y + 8,  vfmaq_f32(nm, f[2], dv));
    vst1q_f32(y + 12, vfmaq_f32(nm, f[3], dv));
}

static void dq_q8_0_neon(const block_q8_0 *b, float *y) {
    float d = f16_to_f32(b->d);
    float32x4_t f[4];
    i8_to_f32x4(vld1q_s8(b->qs), f);      st16f(y, f, d);
    i8_to_f32x4(vld1q_s8(b->qs + 16), f); st16f(y + 16, f, d);
}

// Bit-identical to the scalar dq_q4_0 / dq_iq4_nl / dq_iq4_xs below, not
// merely close: each value is one multiply of an f16-derived scale (11
// significant bits) by a small integer code (<= 7 bits for the IQ4 codebook,
// 4 for a q4_0 nibble), so the product needs at most 24 bits and is exact in
// f32 whichever way it is grouped. That is what lets these join the dispatch
// without touching the CPU==GPU identity gate; test_dequant_exact pins it.
static void dq_q4_0_neon(const block_q4_0 *b, float *y) {
    const uint8x16_t mF = vdupq_n_u8(0xF);
    const int8x16_t m8 = vdupq_n_s8(8);
    float d = f16_to_f32(b->d);
    uint8x16_t q = vld1q_u8(b->qs);
    float32x4_t f[4];
    i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mF)), m8), f);
    st16f(y, f, d);
    i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), m8), f);
    st16f(y + 16, f, d);
}

// IQ4: the nibble indexes a 16-entry codebook, which is one tbl lookup.
static void dq_iq4_nl_neon(const block_iq4_nl *b, float *y) {
    const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float d = f16_to_f32(b->d);
    uint8x16_t q = vld1q_u8(b->qs);
    float32x4_t f[4];
    i8_to_f32x4(vqtbl1q_s8(tbl, vandq_u8(q, mF)), f);  st16f(y, f, d);
    i8_to_f32x4(vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), f); st16f(y + 16, f, d);
}

static void dq_iq4_xs_neon(const block_iq4_xs *b, float *y) {
    const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs;
    for (int ib = 0; ib < QK_K / 32; ib++) {
        int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                 (((b->scales_h >> 2 * ib) & 3) << 4);
        float dl = d * (ls - 32);
        uint8x16_t q = vld1q_u8(qs);
        float32x4_t f[4];
        i8_to_f32x4(vqtbl1q_s8(tbl, vandq_u8(q, mF)), f);  st16f(y, f, dl);
        i8_to_f32x4(vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), f); st16f(y + 16, f, dl);
        qs += 16; y += 32;
    }
}

// Q2_0 on NEON: the same plane split and two-level zip as the AVX2 kernel.
static inline void q2_0_unpack_neon(const uint8_t *qs, int8x16_t out[4]) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t one = vdupq_n_s8(1);
    uint8x16_t q  = vld1q_u8(qs);
    uint8x16_t p0 = vandq_u8(q, m3), p1 = vandq_u8(vshrq_n_u8(q, 2), m3);
    uint8x16_t p2 = vandq_u8(vshrq_n_u8(q, 4), m3), p3 = vshrq_n_u8(q, 6);
    uint8x16_t a = vzip1q_u8(p0, p1), b = vzip1q_u8(p2, p3);
    uint8x16_t c = vzip2q_u8(p0, p1), d = vzip2q_u8(p2, p3);
    uint16x8_t a16 = vreinterpretq_u16_u8(a), b16 = vreinterpretq_u16_u8(b);
    uint16x8_t c16 = vreinterpretq_u16_u8(c), d16 = vreinterpretq_u16_u8(d);
    out[0] = vsubq_s8(vreinterpretq_s8_u16(vzip1q_u16(a16, b16)), one);
    out[1] = vsubq_s8(vreinterpretq_s8_u16(vzip2q_u16(a16, b16)), one);
    out[2] = vsubq_s8(vreinterpretq_s8_u16(vzip1q_u16(c16, d16)), one);
    out[3] = vsubq_s8(vreinterpretq_s8_u16(vzip2q_u16(c16, d16)), one);
}

static void dq_q2_0_neon(const block_q2_0 *b, float *y) {
    int8x16_t e[4];
    q2_0_unpack_neon(b->qs, e);
    const float d = f16_to_f32(b->d);
    for (int k = 0; k < 4; k++) {
        float32x4_t f[4];
        i8_to_f32x4(e[k], f);
        for (int j = 0; j < 4; j++) vst1q_f32(y + 16 * k + 4 * j, vmulq_n_f32(f[j], d));
    }
}

// NVFP4 (R4.48.15): the doubled-integer E2M1 table (TBL) times the halved UE4M3 scale, the bits of dq_nvfp4's
// kvalues_mxfp4[code] * UE4M3[scale] (the halving is exact: the smallest nonzero scale is 2^-9; code 8 is +0 in
// both tables). The sixteen bytes of sub-blocks 2h and 2h + 1 give, per sub-block, the low nibbles of its eight
// bytes as values 0..7 and the high nibbles as 8..15, so each sub-block is the low or the high halves of the two
// lookups put together.
static inline void nvfp4_subs_neon(const uint8_t *qs, int8x16_t *even, int8x16_t *odd) {
    const int8x16_t tbl = vld1q_s8(kvalues_mxfp4_i8);
    const uint8x16_t q = vld1q_u8(qs);
    const int8x16_t lo = vqtbl1q_s8(tbl, vandq_u8(q, vdupq_n_u8(0xF)));
    const int8x16_t hi = vqtbl1q_s8(tbl, vshrq_n_u8(q, 4));
    *even = vcombine_s8(vget_low_s8(lo), vget_low_s8(hi));
    *odd = vcombine_s8(vget_high_s8(lo), vget_high_s8(hi));
}
static void dq_nvfp4_neon(const block_nvfp4 *b, float *y) {
    for (int h = 0; h < 2; h++) {
        int8x16_t e, o;
        nvfp4_subs_neon(b->qs + 16 * h, &e, &o);
        float32x4_t f[4];
        i8_to_f32x4(e, f);   st16f(y + 32 * h, f, g_ue4m3_half[b->d[2 * h]]);
        i8_to_f32x4(o, f);   st16f(y + 32 * h + 16, f, g_ue4m3_half[b->d[2 * h + 1]]);
    }
}

static void dq_mxfp4_neon(const block_mxfp4 *b, float *y) {
    const int8x16_t tbl = vld1q_s8(kvalues_mxfp4_i8);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float d = g_e8m0_half[b->e];
    uint8x16_t q = vld1q_u8(b->qs);
    float32x4_t f[4];
    i8_to_f32x4(vqtbl1q_s8(tbl, vandq_u8(q, mF)), f);      st16f(y, f, d);
    i8_to_f32x4(vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), f);     st16f(y + 16, f, d);
}

static void dq_q4_K_neon(const block_q4_K *b, float *y) {
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is + 0, b->scales, &sc, &mn);
        float d1 = d * sc, m1 = dmin * mn;
        get_scale_min_k4(is + 1, b->scales, &sc, &mn);
        float d2 = d * sc, m2 = dmin * mn;
        for (int l = 0; l < 32; l += 16) {
            uint8x16_t qv = vld1q_u8(q + l);
            float32x4_t f[4];
            u8_to_f32x4(vandq_u8(qv, mF), f);   st16fm(y + l, f, d1, m1);
            u8_to_f32x4(vshrq_n_u8(qv, 4), f);  st16fm(y + 32 + l, f, d2, m2);
        }
        q += 32; is += 2; y += 64;
    }
}

// Q2_K / Q3_K pack four 2-bit planes into one byte, so the plane shift is an
// immediate and the j loop has to be unrolled; each plane function takes the
// already-shifted vectors and returns where the next plane writes. Both keep
// the scalar code's own operand order.
static inline float *q2k_plane(uint8x16_t v0, uint8x16_t v1, uint8x16_t m3,
                               const uint8_t *scales, int *is, float d, float dmin,
                               float *y) {
    float32x4_t f[4];
    uint8_t sc = scales[(*is)++];
    u8_to_f32x4(vandq_u8(v0, m3), f);
    st16fm(y, f, d * (sc & 0xF), dmin * (sc >> 4));
    sc = scales[(*is)++];
    u8_to_f32x4(vandq_u8(v1, m3), f);
    st16fm(y + 16, f, d * (sc & 0xF), dmin * (sc >> 4));
    return y + 32;
}

// `m` is the bit of the high-bit plane this 2-bit plane pairs with.
static inline float *q3k_plane(uint8x16_t q0, uint8x16_t q1, uint8x16_t m3,
                               uint8x16_t m4, uint8x16_t h0, uint8x16_t h1, uint8_t m,
                               const int8_t *scales, int *is, float d_all, float *y) {
    uint8x16_t mv = vdupq_n_u8(m);
    float32x4_t f[4];
    int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m3)),
        vreinterpretq_s8_u8(vandq_u8(vmvnq_u8(vtstq_u8(h0, mv)), m4)));
    int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m3)),
        vreinterpretq_s8_u8(vandq_u8(vmvnq_u8(vtstq_u8(h1, mv)), m4)));
    i8_to_f32x4(v0, f); st16f(y, f, d_all * (scales[(*is)++] - 32));
    i8_to_f32x4(v1, f); st16f(y + 16, f, d_all * (scales[(*is)++] - 32));
    return y + 32;
}

static void dq_q2_K_neon(const block_q2_K *b, float *y) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
        y = q2k_plane(q0, q1, m3, b->scales, &is, d, dmin, y);
        y = q2k_plane(vshrq_n_u8(q0, 2), vshrq_n_u8(q1, 2), m3, b->scales, &is, d, dmin, y);
        y = q2k_plane(vshrq_n_u8(q0, 4), vshrq_n_u8(q1, 4), m3, b->scales, &is, d, dmin, y);
        y = q2k_plane(vshrq_n_u8(q0, 6), vshrq_n_u8(q1, 6), m3, b->scales, &is, d, dmin, y);
        q += 32;
    }
}

static void dq_q3_K_neon(const block_q3_K *b, float *y) {
    const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    uint32_t aux[4];
    const int8_t *scales = (const int8_t *)aux;
    memcpy(aux, b->scales, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

    const uint8x16_t m3 = vdupq_n_u8(3), m4 = vdupq_n_u8(4);
    float d_all = f16_to_f32(b->d);
    const uint8_t *q = b->qs;
    // the high-bit plane is one 32-byte mask for the whole super-block, walked
    // by the bit `m` rather than by a pointer
    uint8x16_t h0 = vld1q_u8(b->hmask), h1 = vld1q_u8(b->hmask + 16);
    uint8_t m = 1;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
        y = q3k_plane(q0, q1, m3, m4, h0, h1, m, scales, &is, d_all, y);
        m <<= 1;
        y = q3k_plane(vshrq_n_u8(q0, 2), vshrq_n_u8(q1, 2), m3, m4, h0, h1, m, scales, &is, d_all, y);
        m <<= 1;
        y = q3k_plane(vshrq_n_u8(q0, 4), vshrq_n_u8(q1, 4), m3, m4, h0, h1, m, scales, &is, d_all, y);
        m <<= 1;
        y = q3k_plane(vshrq_n_u8(q0, 6), vshrq_n_u8(q1, 6), m3, m4, h0, h1, m, scales, &is, d_all, y);
        m <<= 1;
        q += 32;
    }
}

static void dq_q6_K_neon(const block_q6_K *b, float *y) {
    const uint8x16_t mF = vdupq_n_u8(0xF), m3 = vdupq_n_u8(3);
    const int8x16_t m32 = vdupq_n_s8(32);
    float d = f16_to_f32(b->d);
    const uint8_t *ql = b->ql, *qh = b->qh;
    const int8_t *sc = b->scales;
    for (int half = 0; half < 2; half++) {
        for (int base = 0; base < 32; base += 16) {
            int is = base / 16;
            uint8x16_t l0 = vld1q_u8(ql + base);
            uint8x16_t l1 = vld1q_u8(ql + base + 32);
            uint8x16_t h  = vld1q_u8(qh + base);
            int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(l0, mF),
                    vshlq_n_u8(vandq_u8(h, m3), 4))), m32);
            int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(l1, mF),
                    vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4))), m32);
            int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(l0, 4),
                    vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4))), m32);
            int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8(l1, 4),
                    vshlq_n_u8(vshrq_n_u8(h, 6), 4))), m32);
            float32x4_t f[4];
            i8_to_f32x4(q1, f); st16f(y + base,      f, d * sc[is]);
            i8_to_f32x4(q2, f); st16f(y + 32 + base, f, d * sc[is + 2]);
            i8_to_f32x4(q3, f); st16f(y + 64 + base, f, d * sc[is + 4]);
            i8_to_f32x4(q4, f); st16f(y + 96 + base, f, d * sc[is + 6]);
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

// ---- codebook i-quants. The grids hold u8 magnitudes <= 62, so a signed
// byte negate-select applies the sign table before the one widen+scale pass.
// kmask duplicated across both halves: lane j tests bit j%8 of its sign byte.
static const uint8_t neon_iq_kmask[16] = { 1, 2, 4, 8, 16, 32, 64, 128,
                                           1, 2, 4, 8, 16, 32, 64, 128 };

// four IQ3 weights from the float grids: grid word a, signed by bits
// 4*hi .. 4*hi+3 of sign byte s
static inline float32x4_t neon_iq_w4(const float *a, uint8_t s, int hi) {
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(a)),
                                           vld1q_u32(g_iq_sign8[s] + 4 * hi)));
}

// y[0..15] = db * +/-mag[0..15], sign bit j of s0 (first 8) / s1 (second 8)
static inline void neon_iq_sign16(const uint8_t *mag, uint8_t s0, uint8_t s1,
                                  float *y, float db) {
    int8x16_t m = vld1q_s8((const int8_t *)mag);
    uint8x16_t neg = vtstq_u8(vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1)),
                              vld1q_u8(neon_iq_kmask));
    int8x16_t v = vbslq_s8(neg, vnegq_s8(m), m);
    float32x4_t f[4];
    i8_to_f32x4(v, f);
    st16f(y, f, db);
}

static void dq_iq2_xxs_neon(const block_iq2_xxs *b, float *y) {
    float d = f16_to_f32(b->d);
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(aux32, b->qs + 4 * ib32, 2 * sizeof(uint32_t));
        float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
        for (int half = 0; half < 2; half++) {
            memcpy(mag,     iq2xxs_grid + aux8[2 * half],     8);
            memcpy(mag + 8, iq2xxs_grid + aux8[2 * half + 1], 8);
            neon_iq_sign16(mag,
                           ksigns_iq2xs[(aux32[1] >> (14 * half)) & 127],
                           ksigns_iq2xs[(aux32[1] >> (14 * half + 7)) & 127],
                           y, db);
            y += 16;
        }
    }
}

static void dq_iq2_xs_neon(const block_iq2_xs *b, float *y) {
    float d = f16_to_f32(b->d);
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        float db[2] = { d * (0.5f + (b->scales[ib32] & 0xf)) * 0.25f,
                        d * (0.5f + (b->scales[ib32] >> 4)) * 0.25f };
        for (int half = 0; half < 2; half++) {
            uint16_t q0 = b->qs[4 * ib32 + 2 * half];
            uint16_t q1 = b->qs[4 * ib32 + 2 * half + 1];
            memcpy(mag,     iq2xs_grid + (q0 & 511), 8);
            memcpy(mag + 8, iq2xs_grid + (q1 & 511), 8);
            neon_iq_sign16(mag, ksigns_iq2xs[q0 >> 9], ksigns_iq2xs[q1 >> 9],
                           y, db[half]);
            y += 16;
        }
    }
}

static void dq_iq2_s_neon(const block_iq2_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->qs + QK_K / 8;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        float db[2] = { d * (0.5f + (b->scales[ib32] & 0xf)) * 0.25f,
                        d * (0.5f + (b->scales[ib32] >> 4)) * 0.25f };
        for (int half = 0; half < 2; half++) {
            int l0 = 2 * half, l1 = 2 * half + 1;
            memcpy(mag, iq2s_grid + (qs[l0] | ((qh[ib32] << (8 - 2 * l0)) & 0x300)), 8);
            memcpy(mag + 8, iq2s_grid + (qs[l1] | ((qh[ib32] << (8 - 2 * l1)) & 0x300)), 8);
            neon_iq_sign16(mag, signs[l0], signs[l1], y, db[half]);
            y += 16;
        }
        qs += 4;
        signs += 4;
    }
}

static void dq_iq3_xxs_neon(const block_iq3_xxs *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *sas = b->qs + QK_K / 4;
    uint32_t aux32;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
        memcpy(&aux32, sas + 4 * ib32, sizeof(uint32_t));
        float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int half = 0; half < 2; half++) {
            const uint8_t *q = qs + 4 * half;
            memcpy(mag,      iq3xxs_grid + q[0], 4);
            memcpy(mag + 4,  iq3xxs_grid + q[1], 4);
            memcpy(mag + 8,  iq3xxs_grid + q[2], 4);
            memcpy(mag + 12, iq3xxs_grid + q[3], 4);
            neon_iq_sign16(mag,
                           ksigns_iq2xs[(aux32 >> (14 * half)) & 127],
                           ksigns_iq2xs[(aux32 >> (14 * half + 7)) & 127],
                           y, db);
            y += 16;
        }
        qs += 8;
    }
}

static void dq_iq3_s_neon(const block_iq3_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->signs;
    uint8_t mag[16];
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        float db1 = d * (1 + 2 * (b->scales[ib32 / 2] & 0xf));
        float db2 = d * (1 + 2 * (b->scales[ib32 / 2] >> 4));
        for (int k = 0; k < 2; k++) {
            float db = k ? db2 : db1;
            for (int half = 0; half < 2; half++) {
                int l0 = 2 * half, l1 = 2 * half + 1;
                memcpy(mag, iq3s_grid + (qs[2 * l0] | ((qh[k] << (8 - 2 * l0)) & 256)), 4);
                memcpy(mag + 4, iq3s_grid + (qs[2 * l0 + 1] | ((qh[k] << (7 - 2 * l0)) & 256)), 4);
                memcpy(mag + 8, iq3s_grid + (qs[2 * l1] | ((qh[k] << (8 - 2 * l1)) & 256)), 4);
                memcpy(mag + 12, iq3s_grid + (qs[2 * l1 + 1] | ((qh[k] << (7 - 2 * l1)) & 256)), 4);
                neon_iq_sign16(mag, signs[l0], signs[l1], y, db);
                y += 16;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

// iq1: signed int8 grid values plus a per-group delta, y = dl * (g + delta)
static inline void neon_iq1_16(const int8_t *g16, float dl, float d0, float d1,
                               float *y) {
    float32x4_t f[4];
    i8_to_f32x4(vld1q_s8(g16), f);
    f[0] = vaddq_f32(f[0], vdupq_n_f32(d0));
    f[1] = vaddq_f32(f[1], vdupq_n_f32(d0));
    f[2] = vaddq_f32(f[2], vdupq_n_f32(d1));
    f[3] = vaddq_f32(f[3], vdupq_n_f32(d1));
    st16f(y, f, dl);
}

static void dq_iq1_s_neon(const block_iq1_s *b, float *y) {
    float d = f16_to_f32(b->d);
    const uint8_t *qs = b->qs;
    const uint16_t *qh = b->qh;
    int8_t g16[16];
    for (int ib = 0; ib < QK_K / 32; ib++) {
        float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
        float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int half = 0; half < 2; half++) {
            int l0 = 2 * half, l1 = 2 * half + 1;
            memcpy(g16, iq1s_grid + (qs[l0] | (((qh[ib] >> 3 * l0) & 7) << 8)), 8);
            memcpy(g16 + 8, iq1s_grid + (qs[l1] | (((qh[ib] >> 3 * l1) & 7) << 8)), 8);
            neon_iq1_16(g16, dl, delta, delta, y);
            y += 16;
        }
        qs += 4;
    }
}

static void dq_iq1_m_neon(const block_iq1_m *b, float *y) {
    const uint16_t *sc = (const uint16_t *)b->scales;
    f16_t sd = (f16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                       ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    float d = f16_to_f32(sd);
    const uint8_t *qs = b->qs, *qh = b->qh;
    int8_t g16[16];
    for (int ib = 0; ib < QK_K / 32; ib++) {
        float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        memcpy(g16,     iq1s_grid + (qs[0] | ((qh[0] << 8) & 0x700)), 8);
        memcpy(g16 + 8, iq1s_grid + (qs[1] | ((qh[0] << 4) & 0x700)), 8);
        neon_iq1_16(g16, dl1,
                    qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                    qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA, y);
        y += 16;
        memcpy(g16,     iq1s_grid + (qs[2] | ((qh[1] << 8) & 0x700)), 8);
        memcpy(g16 + 8, iq1s_grid + (qs[3] | ((qh[1] << 4) & 0x700)), 8);
        neon_iq1_16(g16, dl2,
                    qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                    qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA, y);
        y += 16;
        qs += 4;
        qh += 2;
    }
}
#endif // RUNNER_NEON

static void dequant_block(int type, const void *src, float *dst) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    switch (type) {
        case T_Q4_0: dq_q4_0_avx2(src, dst); return;
        case T_Q8_0: dq_q8_0_avx2(src, dst); return;
        case T_Q4_K: dq_q4_K_avx2(src, dst); return;
        case T_Q5_K: dq_q5_K_avx2(src, dst); return;
        case T_Q6_K: dq_q6_K_avx2(src, dst); return;
        case T_IQ2_XXS: dq_iq2_xxs_avx2(src, dst); return;
        case T_IQ2_XS: dq_iq2_xs_avx2(src, dst); return;
        case T_IQ2_S: dq_iq2_s_avx2(src, dst); return;
        case T_IQ3_XXS: dq_iq3_xxs_avx2(src, dst); return;
        case T_IQ3_S: dq_iq3_s_avx2(src, dst); return;
        case T_IQ1_S: dq_iq1_s_avx2(src, dst); return;
        case T_IQ1_M: dq_iq1_m_avx2(src, dst); return;
        case T_Q2_0:  dq_q2_0_avx2(src, dst); return;
        case T_MXFP4: dq_mxfp4_avx2(src, dst); return;
        case T_NVFP4: dq_nvfp4_avx2(src, dst); return;
    }
#elif RUNNER_NEON
    switch (type) {
        case T_Q4_0:  dq_q4_0_neon(src, dst); return;
        case T_Q8_0:  dq_q8_0_neon(src, dst); return;
        case T_Q2_K:  dq_q2_K_neon(src, dst); return;
        case T_Q3_K:  dq_q3_K_neon(src, dst); return;
        case T_Q4_K:  dq_q4_K_neon(src, dst); return;
        case T_Q6_K:  dq_q6_K_neon(src, dst); return;
        case T_IQ4_NL: dq_iq4_nl_neon(src, dst); return;
        case T_IQ4_XS: dq_iq4_xs_neon(src, dst); return;
        case T_MXFP4: dq_mxfp4_neon(src, dst); return;
        case T_NVFP4: dq_nvfp4_neon(src, dst); return;
        case T_Q2_0:  dq_q2_0_neon(src, dst); return;
        case T_IQ2_XXS: dq_iq2_xxs_neon(src, dst); return;
        case T_IQ2_XS: dq_iq2_xs_neon(src, dst); return;
        case T_IQ2_S: dq_iq2_s_neon(src, dst); return;
        case T_IQ3_XXS: dq_iq3_xxs_neon(src, dst); return;
        case T_IQ3_S: dq_iq3_s_neon(src, dst); return;
        case T_IQ1_S: dq_iq1_s_neon(src, dst); return;
        case T_IQ1_M: dq_iq1_m_neon(src, dst); return;
    }
#endif
    switch (type) {
        case T_Q4_0: dq_q4_0(src, dst); break;
        case T_Q4_1: dq_q4_1(src, dst); break;
        case T_Q5_0: dq_q5_0(src, dst); break;
        case T_Q5_1: dq_q5_1(src, dst); break;
        case T_Q8_0: dq_q8_0(src, dst); break;
        case T_Q2_K: dq_q2_K(src, dst); break;
        case T_Q3_K: dq_q3_K(src, dst); break;
        case T_Q4_K: dq_q4_K(src, dst); break;
        case T_Q5_K: dq_q5_K(src, dst); break;
        case T_Q6_K: dq_q6_K(src, dst); break;
        case T_IQ4_NL: dq_iq4_nl(src, dst); break;
        case T_IQ4_XS: dq_iq4_xs(src, dst); break;
        case T_IQ2_XXS: dq_iq2_xxs(src, dst); break;
        case T_IQ2_XS: dq_iq2_xs(src, dst); break;
        case T_IQ2_S: dq_iq2_s(src, dst); break;
        case T_IQ3_XXS: dq_iq3_xxs(src, dst); break;
        case T_IQ3_S: dq_iq3_s(src, dst); break;
        case T_IQ1_S: dq_iq1_s(src, dst); break;
        case T_IQ1_M: dq_iq1_m(src, dst); break;
        case T_MXFP4: dq_mxfp4(src, dst); break;
        case T_NVFP4: dq_nvfp4(src, dst); break;
        case T_Q2_0: dq_q2_0(src, dst); break;
    }
}

// The C decode of an MXFP4 row, kept by name as the reference the SIMD
// decodes are tested against (tests/test_quants_simd.c, tests/test_dot_route.c):
// dq_mxfp4 per block, never inlined into a caller and never dispatched, so a
// test compares a kernel with the scalar decode itself rather than with a
// transcription of it.
__attribute__((noinline)) void dequant_row_mxfp4_ref(const void *src, float *dst, int n) {
    const block_mxfp4 *b = src;
    for (int i = 0; i < n / QK; i++) dq_mxfp4(b + i, dst + (size_t)i * QK);
}

void dequant_row(int type, const void *src, float *dst, int n) {
    if (type == T_F32) { memcpy(dst, src, (size_t)n * 4); return; }
    if (type == T_F16) {
        // f16_load, not the g_f16_table lookup f16_to_f32 does: this loop runs
        // per weight row in the batched prefill path, and on aarch64 f16_load
        // is an fcvtl the compiler vectorizes, where the table is a gather
        // into 256 KB (twice this core's L1D). Same values either way — the
        // table decode and fcvt agree on all 65536 encodings except the quiet
        // bit of a signalling NaN. Measured on M1, s135-f16, --gpu off:
        // prefill 271 -> 294 tok/s, decode unchanged (it takes vec_dot).
        const f16_t *h = src;
        for (int i = 0; i < n; i++) dst[i] = f16_load(h + i);
        return;
    }
    if (type == T_BF16) {
        const uint16_t *h = src;
        int i = 0;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && defined(__AVX512F__)
        for (; i + 16 <= n; i += 16) {
            const __m512i wi = _mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(h + i))), 16);
            _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(wi));
        }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        for (; i + 8 <= n; i += 8) {
            const __m256i wi = _mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(h + i))), 16);
            _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(wi));
        }
#elif RUNNER_NEON
        for (; i + 8 <= n; i += 8) {
            uint16x8_t v = vld1q_u16(h + i);
            vst1q_f32(dst + i,     vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(v)), 16)));
            vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(v)), 16)));
        }
#endif
        for (; i < n; i++) dst[i] = bf16_to_f32(h[i]);
        return;
    }
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (type == T_MXFP4) {   // the kernel per block, without a switch per 32 weights
        const block_mxfp4 *b = src;
        for (int i = 0; i < n / QK; i++) dq_mxfp4_avx2(b + i, dst + (size_t)i * QK);
        return;
    }
    if (type == T_NVFP4) {
        const block_nvfp4 *b = src;
        for (int i = 0; i < n / QK_NVFP4; i++) dq_nvfp4_avx2(b + i, dst + (size_t)i * QK_NVFP4);
        return;
    }
#endif
    int bs = ggml_block_size(type);
    size_t ts = ggml_type_size(type);
    const uint8_t *p = src;
    for (int i = 0; i < n; i += bs, p += ts) dequant_block(type, p, dst + i);
}

// ------------------------------------------------------------- batched dots

// ---- the batched prefill tile ------------------------------------------
//
// out[r*out_stride + b] = dot(w[r], x + b*x_stride).
//
// The one-row kernel below is LOAD-BOUND, not latency-bound: it issues one
// weight load and one activation load per FMA, so widening its column
// blocking from 4 to 8 bought 3% on an M1 (measured 2026-09-02) even though
// the kernel was 70% of a CPU prefill profile. A tile fixes the arithmetic
// intensity instead: with R rows and C columns resident in registers, R*C
// FMAs ride on R+C loads. At 4x8 that is 32 FMAs per 12 loads against 1 per
// 2 in the row kernel.
//
// Bit-identity is preserved by construction: each output keeps ONE
// accumulator walking i in the same order the single-column dot uses. The
// tile changes which values sit in registers, never the order they are
// summed in.
// 4x4, not 4x8: ARM64 has 32 NEON registers and a 4x8 tile wants 32
// accumulators plus 12 operand vectors, which spills and measured SLOWER
// than the row kernel on an M1 (2026-09-02). 4x4 needs 16 + 8 and fits.
// The scalar tail every f32 dot kernel below ends with: the last n mod 8
// (n mod 4 on NEON) elements, folded into the lane reduction one at a time.
// An EXPLICIT fused multiply-add, not `s += w[i] * x[i]`, because the plain
// form has two admissible roundings and the compiler picks per loop shape:
// GCC contracts a*b+c into one FMA by default in gnu11 (-ffp-contract=fast,
// independent of -ffast-math, which this file is built without) but only
// where its unroller and SLP vectorizer leave the pattern intact. Measured
// with GCC 15 at -march=x86-64-v3 and native (2026-09-05): the 4-column
// block's tail came out as vmulps + vaddss (product rounded, then the add),
// the 1- and 8-column tails as a vmulps quad followed by vfmadd231ss for
// the rest, and the same column differed by one ulp depending on how many
// columns travelled with it; the ubuntu-latest CI hosts (GCC, -march=native) split the 8-column block
// from the 1-column path the same way. fmaf() has one admissible result, so
// every blocking sums its tail identically by construction, whatever the
// compiler unrolls or vectorizes, and blocking-independence no longer rests
// on codegen luck. Nothing else in these kernels is contractable: the lane
// bodies are FMA intrinsics and the reductions are bare adds.
// Where the target has no FMA instruction there is nothing to contract
// into and fmaf would be a libm call, so the plain form is exact there.
// ONE tail rule for float and BF16 weights (R4.48.25.1). The exact tile's rows, decoded to float, end in
// f32_dot_tail, and the BF16 single and multi-column dots end in bf16_dot_tail. The tile must equal the dot bit for
// bit: inkling2.c's prefill sends an expert's batch of 8 or more positions to the tile and fewer to the dot, so
// otherwise a position's value would depend on how many others chose its expert. Both tails expand DOT_TAIL, so no
// build can give them different loops. The pragma: GCC 16.2 (MSYS2 UCRT64) crashes in its loop vectorizer on the BF16
// fmaf reduction at -O3 with reassociation allowed (-ffast-math, as the test binaries that compile quants.c with
// CFLAGS have) on an AVX-512 target, once dot_bf16_avx512 inlines it into vec_dot (an internal compiler error in the
// vect pass). That one configuration keeps the loops scalar: both of them, so the float tail is not vectorized where
// the BF16 tail is not. In every other build (quants.o and the T3 build without reassociation, a fast-math build
// without AVX-512) the pragma is not there and the code is what it was.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14 && defined(__ASSOCIATIVE_MATH__) && \
    defined(__AVX512F__)
#define DOT_TAIL_SCALAR _Pragma("GCC novector")
#else
#define DOT_TAIL_SCALAR
#endif
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
#define DOT_TAIL(s, W, x, i, n) do { DOT_TAIL_SCALAR for (; (i) < (n); (i)++) (s) = fmaf(W(i), (x)[i], (s)); } while (0)
#else
#define DOT_TAIL(s, W, x, i, n) do { DOT_TAIL_SCALAR for (; (i) < (n); (i)++) (s) += W(i) * (x)[i]; } while (0)
#endif
static inline float f32_dot_tail(float s, const float *w, const float *x, int i, int n) {
#define DOT_TAIL_W(k) w[k]
    DOT_TAIL(s, DOT_TAIL_W, x, i, n);
#undef DOT_TAIL_W
    return s;
}
static inline float bf16_dot_tail(float s, const uint16_t *w, const float *x, int i, int n) {
#define DOT_TAIL_W(k) bf16_to_f32(w[k])
    DOT_TAIL(s, DOT_TAIL_W, x, i, n);
#undef DOT_TAIL_W
    return s;
}

// AVX2's register tile takes three columns where only the 16 ymm registers
// exist and four where AVX-512VL adds sixteen more (a native build on such a
// host: 21 values then fit, and the wider tile reuses each weight load more)
#if defined(__AVX512VL__)
enum { F32_TILE_ROWS = 4, F32_TILE_COLS = 4, F32_TILE_COLS_AVX2 = 4 };
#else
enum { F32_TILE_ROWS = 4, F32_TILE_COLS = 4, F32_TILE_COLS_AVX2 = 3 };
#endif

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
// One AVX2 register tile: the F32_TILE_ROWS weight rows against nc <=
// F32_TILE_COLS_AVX2 activation columns. Every call passes nc as a literal,
// so the loops unroll and the accumulators stay in registers. Three columns
// on plain AVX2, not NEON's four: 4 x 4 needs 16 accumulators + 4 activation
// + 1 weight vector = 21 against 16 ymm registers, and the inner loop
// compiled at -march=x86-64-v3 kept 5 accumulators in memory under GCC 15
// and 8 under clang, each reloaded and stored again on every step
// (disassembly, 2026-10-22). 4 x 3 needs 16 and both compilers keep it all
// in registers. With AVX-512VL (32 ymm registers) the 4 x 4 tile fits.
static inline __attribute__((always_inline))
void f32_tile_avx2(const float *const *w, const float *x, int x_stride, int nc,
                   int n, float *out, int out_stride) {
    const float *xp[F32_TILE_COLS_AVX2];
    for (int c = 0; c < nc; c++)
        xp[c] = x + (size_t)c * x_stride;
    __m256 acc[F32_TILE_ROWS][F32_TILE_COLS_AVX2];
    for (int r = 0; r < F32_TILE_ROWS; r++)
        for (int c = 0; c < nc; c++)
            acc[r][c] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv[F32_TILE_COLS_AVX2];
        for (int c = 0; c < nc; c++)
            xv[c] = _mm256_loadu_ps(xp[c] + i);
        for (int r = 0; r < F32_TILE_ROWS; r++) {
            __m256 wv = _mm256_loadu_ps(w[r] + i);
            for (int c = 0; c < nc; c++)
                acc[r][c] = _mm256_fmadd_ps(wv, xv[c], acc[r][c]);
        }
    }
    for (int r = 0; r < F32_TILE_ROWS; r++)
        for (int c = 0; c < nc; c++) {
            __m128 l = _mm_add_ps(_mm256_castps256_ps128(acc[r][c]),
                                  _mm256_extractf128_ps(acc[r][c], 1));
            l = _mm_add_ps(l, _mm_movehl_ps(l, l));
            l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
            float s = _mm_cvtss_f32(l);
            s = f32_dot_tail(s, w[r], xp[c], i, n);
            out[(size_t)r * out_stride + c] = s;
        }
}

#if (defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__FMA__)) || \
    ((defined(__GNUC__) || defined(__clang__)) && !defined(__AVX512F__))
#define F32_TILE_HAVE_AVX512 1
// Native AVX-512 builds (-march=native on Zen 4/5, Ice Lake+) and runtime-dispatched
// portable x86-64-v3 builds both use the dual-column-packed 8x6 / 4x6 ZMM register tile:
// each 512-bit ZMM accumulator packs two independent 8-lane __m256 column
// accumulators (col 2*p in lanes 0..7, col 2*p+1 in lanes 8..15) and
// broadcasts each 256-bit weight slice w[r][i..i+7] across both halves via
// vbroadcastf32x8, fitting 8 rows x 6 columns = 48 __m256 accumulators in 24
// ZMM registers (+ 3 activation ZMMs + 1 weight ZMM = 28 of 32 ZMMs, zero
// spills) while preserving 0-ULP bit-for-bit identity with f32_tile_avx2 and
// vec_dot_f32_multi at every length and column count.
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__FMA__)
#define F32_TILE_AVX512_ATTR __attribute__((noinline))
static inline bool f32_tile_has_avx512(void) { return true; }
#else
#define F32_TILE_AVX512_ATTR __attribute__((target("avx512f,avx512dq,avx512vl,fma"), noinline))
static _Atomic int g_f32_tile_avx512_cap = -1;

static inline bool f32_tile_has_avx512(void) {
    int cap = atomic_load_explicit(&g_f32_tile_avx512_cap, memory_order_relaxed);
    if (__builtin_expect(cap < 0, 0)) {
        cap = (__builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("fma")) ? 1 : 0;
        atomic_store_explicit(&g_f32_tile_avx512_cap, cap, memory_order_relaxed);
    }
    return cap != 0;
}
#endif

#define F32_TILE_ZMM_REDUCE_PAIR(zacc, wr0, xp0, xp1, idx_end, n_len, dst0, dst1) do { \
    __m256 a0_ = _mm512_castps512_ps256(zacc);                                         \
    __m256 a1_ = _mm512_extractf32x8_ps(zacc, 1);                                      \
    __m128 l0_ = _mm_add_ps(_mm256_castps256_ps128(a0_), _mm256_extractf128_ps(a0_, 1));\
    __m128 l1_ = _mm_add_ps(_mm256_castps256_ps128(a1_), _mm256_extractf128_ps(a1_, 1));\
    l0_ = _mm_add_ps(l0_, _mm_movehl_ps(l0_, l0_));                                    \
    l1_ = _mm_add_ps(l1_, _mm_movehl_ps(l1_, l1_));                                    \
    l0_ = _mm_add_ss(l0_, _mm_shuffle_ps(l0_, l0_, 1));                                \
    l1_ = _mm_add_ss(l1_, _mm_shuffle_ps(l1_, l1_, 1));                                \
    float s0_ = _mm_cvtss_f32(l0_), s1_ = _mm_cvtss_f32(l1_);                          \
    s0_ = f32_dot_tail(s0_, (wr0), (xp0), (idx_end), (n_len));                         \
    s1_ = f32_dot_tail(s1_, (wr0), (xp1), (idx_end), (n_len));                         \
    *(dst0) = s0_;                                                                     \
    *(dst1) = s1_;                                                                     \
} while (0)

#define F32_LOAD_XPAIR(p0, p1, idx) \
    _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps((p0) + (idx))), _mm256_loadu_ps((p1) + (idx)), 1)

F32_TILE_AVX512_ATTR
static void f32_tile_avx512_r8_p3(const float *const *w, const float *x, int x_stride,
                                  int n, float *out, int out_stride) {
    const size_t xs = (size_t)x_stride;
    const float *xp0 = x, *xp1 = x + xs, *xp2 = x + 2 * xs;
    const float *xp3 = x + 3 * xs, *xp4 = xp3 + xs, *xp5 = xp3 + 2 * xs;
    const float *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
    const float *w4 = w[4], *w5 = w[5], *w6 = w[6], *w7 = w[7];
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps(), a42 = _mm512_setzero_ps();
    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps(), a52 = _mm512_setzero_ps();
    __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps(), a62 = _mm512_setzero_ps();
    __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps(), a72 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512 xv0 = F32_LOAD_XPAIR(xp0, xp1, i);
        __m512 xv1 = F32_LOAD_XPAIR(xp2, xp3, i);
        __m512 xv2 = F32_LOAD_XPAIR(xp4, xp5, i);
        __m512 wv;
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w0 + i)); a00 = _mm512_fmadd_ps(wv, xv0, a00); a01 = _mm512_fmadd_ps(wv, xv1, a01); a02 = _mm512_fmadd_ps(wv, xv2, a02);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w1 + i)); a10 = _mm512_fmadd_ps(wv, xv0, a10); a11 = _mm512_fmadd_ps(wv, xv1, a11); a12 = _mm512_fmadd_ps(wv, xv2, a12);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w2 + i)); a20 = _mm512_fmadd_ps(wv, xv0, a20); a21 = _mm512_fmadd_ps(wv, xv1, a21); a22 = _mm512_fmadd_ps(wv, xv2, a22);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w3 + i)); a30 = _mm512_fmadd_ps(wv, xv0, a30); a31 = _mm512_fmadd_ps(wv, xv1, a31); a32 = _mm512_fmadd_ps(wv, xv2, a32);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w4 + i)); a40 = _mm512_fmadd_ps(wv, xv0, a40); a41 = _mm512_fmadd_ps(wv, xv1, a41); a42 = _mm512_fmadd_ps(wv, xv2, a42);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w5 + i)); a50 = _mm512_fmadd_ps(wv, xv0, a50); a51 = _mm512_fmadd_ps(wv, xv1, a51); a52 = _mm512_fmadd_ps(wv, xv2, a52);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w6 + i)); a60 = _mm512_fmadd_ps(wv, xv0, a60); a61 = _mm512_fmadd_ps(wv, xv1, a61); a62 = _mm512_fmadd_ps(wv, xv2, a62);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w7 + i)); a70 = _mm512_fmadd_ps(wv, xv0, a70); a71 = _mm512_fmadd_ps(wv, xv1, a71); a72 = _mm512_fmadd_ps(wv, xv2, a72);
    }
    const size_t os = (size_t)out_stride;
    F32_TILE_ZMM_REDUCE_PAIR(a00, w0, xp0, xp1, i, n, out + 0 * os + 0, out + 0 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a01, w0, xp2, xp3, i, n, out + 0 * os + 2, out + 0 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a02, w0, xp4, xp5, i, n, out + 0 * os + 4, out + 0 * os + 5);
    F32_TILE_ZMM_REDUCE_PAIR(a10, w1, xp0, xp1, i, n, out + 1 * os + 0, out + 1 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a11, w1, xp2, xp3, i, n, out + 1 * os + 2, out + 1 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a12, w1, xp4, xp5, i, n, out + 1 * os + 4, out + 1 * os + 5);
    F32_TILE_ZMM_REDUCE_PAIR(a20, w2, xp0, xp1, i, n, out + 2 * os + 0, out + 2 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a21, w2, xp2, xp3, i, n, out + 2 * os + 2, out + 2 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a22, w2, xp4, xp5, i, n, out + 2 * os + 4, out + 2 * os + 5);
    F32_TILE_ZMM_REDUCE_PAIR(a30, w3, xp0, xp1, i, n, out + 3 * os + 0, out + 3 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a31, w3, xp2, xp3, i, n, out + 3 * os + 2, out + 3 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a32, w3, xp4, xp5, i, n, out + 3 * os + 4, out + 3 * os + 5);
    F32_TILE_ZMM_REDUCE_PAIR(a40, w4, xp0, xp1, i, n, out + 4 * os + 0, out + 4 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a41, w4, xp2, xp3, i, n, out + 4 * os + 2, out + 4 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a42, w4, xp4, xp5, i, n, out + 4 * os + 4, out + 4 * os + 5);
    F32_TILE_ZMM_REDUCE_PAIR(a50, w5, xp0, xp1, i, n, out + 5 * os + 0, out + 5 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a51, w5, xp2, xp3, i, n, out + 5 * os + 2, out + 5 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a52, w5, xp4, xp5, i, n, out + 5 * os + 4, out + 5 * os + 5);
    F32_TILE_ZMM_REDUCE_PAIR(a60, w6, xp0, xp1, i, n, out + 6 * os + 0, out + 6 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a61, w6, xp2, xp3, i, n, out + 6 * os + 2, out + 6 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a62, w6, xp4, xp5, i, n, out + 6 * os + 4, out + 6 * os + 5);
    F32_TILE_ZMM_REDUCE_PAIR(a70, w7, xp0, xp1, i, n, out + 7 * os + 0, out + 7 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a71, w7, xp2, xp3, i, n, out + 7 * os + 2, out + 7 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a72, w7, xp4, xp5, i, n, out + 7 * os + 4, out + 7 * os + 5);
}

F32_TILE_AVX512_ATTR
static void f32_tile_avx512_r8_p2(const float *const *w, const float *x, int x_stride,
                                  int n, float *out, int out_stride) {
    const size_t xs = (size_t)x_stride;
    const float *xp0 = x, *xp1 = x + xs, *xp2 = x + 2 * xs, *xp3 = x + 3 * xs;
    const float *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
    const float *w4 = w[4], *w5 = w[5], *w6 = w[6], *w7 = w[7];
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps();
    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps();
    __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps();
    __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512 xv0 = F32_LOAD_XPAIR(xp0, xp1, i);
        __m512 xv1 = F32_LOAD_XPAIR(xp2, xp3, i);
        __m512 wv;
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w0 + i)); a00 = _mm512_fmadd_ps(wv, xv0, a00); a01 = _mm512_fmadd_ps(wv, xv1, a01);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w1 + i)); a10 = _mm512_fmadd_ps(wv, xv0, a10); a11 = _mm512_fmadd_ps(wv, xv1, a11);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w2 + i)); a20 = _mm512_fmadd_ps(wv, xv0, a20); a21 = _mm512_fmadd_ps(wv, xv1, a21);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w3 + i)); a30 = _mm512_fmadd_ps(wv, xv0, a30); a31 = _mm512_fmadd_ps(wv, xv1, a31);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w4 + i)); a40 = _mm512_fmadd_ps(wv, xv0, a40); a41 = _mm512_fmadd_ps(wv, xv1, a41);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w5 + i)); a50 = _mm512_fmadd_ps(wv, xv0, a50); a51 = _mm512_fmadd_ps(wv, xv1, a51);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w6 + i)); a60 = _mm512_fmadd_ps(wv, xv0, a60); a61 = _mm512_fmadd_ps(wv, xv1, a61);
        wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w7 + i)); a70 = _mm512_fmadd_ps(wv, xv0, a70); a71 = _mm512_fmadd_ps(wv, xv1, a71);
    }
    const size_t os = (size_t)out_stride;
    F32_TILE_ZMM_REDUCE_PAIR(a00, w0, xp0, xp1, i, n, out + 0 * os + 0, out + 0 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a01, w0, xp2, xp3, i, n, out + 0 * os + 2, out + 0 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a10, w1, xp0, xp1, i, n, out + 1 * os + 0, out + 1 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a11, w1, xp2, xp3, i, n, out + 1 * os + 2, out + 1 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a20, w2, xp0, xp1, i, n, out + 2 * os + 0, out + 2 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a21, w2, xp2, xp3, i, n, out + 2 * os + 2, out + 2 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a30, w3, xp0, xp1, i, n, out + 3 * os + 0, out + 3 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a31, w3, xp2, xp3, i, n, out + 3 * os + 2, out + 3 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a40, w4, xp0, xp1, i, n, out + 4 * os + 0, out + 4 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a41, w4, xp2, xp3, i, n, out + 4 * os + 2, out + 4 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a50, w5, xp0, xp1, i, n, out + 5 * os + 0, out + 5 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a51, w5, xp2, xp3, i, n, out + 5 * os + 2, out + 5 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a60, w6, xp0, xp1, i, n, out + 6 * os + 0, out + 6 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a61, w6, xp2, xp3, i, n, out + 6 * os + 2, out + 6 * os + 3);
    F32_TILE_ZMM_REDUCE_PAIR(a70, w7, xp0, xp1, i, n, out + 7 * os + 0, out + 7 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a71, w7, xp2, xp3, i, n, out + 7 * os + 2, out + 7 * os + 3);
}

F32_TILE_AVX512_ATTR
static void f32_tile_avx512_r8_p1(const float *const *w, const float *x, int x_stride,
                                  int n, float *out, int out_stride) {
    const float *xp0 = x, *xp1 = x + x_stride;
    const float *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
    const float *w4 = w[4], *w5 = w[5], *w6 = w[6], *w7 = w[7];
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512 xv0 = F32_LOAD_XPAIR(xp0, xp1, i);
        a0 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w0 + i)), xv0, a0);
        a1 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w1 + i)), xv0, a1);
        a2 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w2 + i)), xv0, a2);
        a3 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w3 + i)), xv0, a3);
        a4 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w4 + i)), xv0, a4);
        a5 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w5 + i)), xv0, a5);
        a6 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w6 + i)), xv0, a6);
        a7 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w7 + i)), xv0, a7);
    }
    const size_t os = (size_t)out_stride;
    F32_TILE_ZMM_REDUCE_PAIR(a0, w0, xp0, xp1, i, n, out + 0 * os + 0, out + 0 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a1, w1, xp0, xp1, i, n, out + 1 * os + 0, out + 1 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a2, w2, xp0, xp1, i, n, out + 2 * os + 0, out + 2 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a3, w3, xp0, xp1, i, n, out + 3 * os + 0, out + 3 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a4, w4, xp0, xp1, i, n, out + 4 * os + 0, out + 4 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a5, w5, xp0, xp1, i, n, out + 5 * os + 0, out + 5 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a6, w6, xp0, xp1, i, n, out + 6 * os + 0, out + 6 * os + 1);
    F32_TILE_ZMM_REDUCE_PAIR(a7, w7, xp0, xp1, i, n, out + 7 * os + 0, out + 7 * os + 1);
}

F32_TILE_AVX512_ATTR
static void f32_tile_avx512_r4_pairs(const float *const *w, const float *x, int x_stride,
                                     int np, int n, float *out, int out_stride) {
    const size_t xs = (size_t)x_stride, os = (size_t)out_stride;
    const float *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
    if (np == 3) {
        const float *xp0 = x, *xp1 = x + xs, *xp2 = x + 2 * xs;
        const float *xp3 = x + 3 * xs, *xp4 = xp3 + xs, *xp5 = xp3 + 2 * xs;
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m512 xv0 = F32_LOAD_XPAIR(xp0, xp1, i);
            __m512 xv1 = F32_LOAD_XPAIR(xp2, xp3, i);
            __m512 xv2 = F32_LOAD_XPAIR(xp4, xp5, i);
            __m512 wv;
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w0 + i)); a00 = _mm512_fmadd_ps(wv, xv0, a00); a01 = _mm512_fmadd_ps(wv, xv1, a01); a02 = _mm512_fmadd_ps(wv, xv2, a02);
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w1 + i)); a10 = _mm512_fmadd_ps(wv, xv0, a10); a11 = _mm512_fmadd_ps(wv, xv1, a11); a12 = _mm512_fmadd_ps(wv, xv2, a12);
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w2 + i)); a20 = _mm512_fmadd_ps(wv, xv0, a20); a21 = _mm512_fmadd_ps(wv, xv1, a21); a22 = _mm512_fmadd_ps(wv, xv2, a22);
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w3 + i)); a30 = _mm512_fmadd_ps(wv, xv0, a30); a31 = _mm512_fmadd_ps(wv, xv1, a31); a32 = _mm512_fmadd_ps(wv, xv2, a32);
        }
        F32_TILE_ZMM_REDUCE_PAIR(a00, w0, xp0, xp1, i, n, out + 0 * os + 0, out + 0 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a01, w0, xp2, xp3, i, n, out + 0 * os + 2, out + 0 * os + 3);
        F32_TILE_ZMM_REDUCE_PAIR(a02, w0, xp4, xp5, i, n, out + 0 * os + 4, out + 0 * os + 5);
        F32_TILE_ZMM_REDUCE_PAIR(a10, w1, xp0, xp1, i, n, out + 1 * os + 0, out + 1 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a11, w1, xp2, xp3, i, n, out + 1 * os + 2, out + 1 * os + 3);
        F32_TILE_ZMM_REDUCE_PAIR(a12, w1, xp4, xp5, i, n, out + 1 * os + 4, out + 1 * os + 5);
        F32_TILE_ZMM_REDUCE_PAIR(a20, w2, xp0, xp1, i, n, out + 2 * os + 0, out + 2 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a21, w2, xp2, xp3, i, n, out + 2 * os + 2, out + 2 * os + 3);
        F32_TILE_ZMM_REDUCE_PAIR(a22, w2, xp4, xp5, i, n, out + 2 * os + 4, out + 2 * os + 5);
        F32_TILE_ZMM_REDUCE_PAIR(a30, w3, xp0, xp1, i, n, out + 3 * os + 0, out + 3 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a31, w3, xp2, xp3, i, n, out + 3 * os + 2, out + 3 * os + 3);
        F32_TILE_ZMM_REDUCE_PAIR(a32, w3, xp4, xp5, i, n, out + 3 * os + 4, out + 3 * os + 5);
    } else if (np == 2) {
        const float *xp0 = x, *xp1 = x + xs, *xp2 = x + 2 * xs, *xp3 = x + 3 * xs;
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m512 xv0 = F32_LOAD_XPAIR(xp0, xp1, i);
            __m512 xv1 = F32_LOAD_XPAIR(xp2, xp3, i);
            __m512 wv;
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w0 + i)); a00 = _mm512_fmadd_ps(wv, xv0, a00); a01 = _mm512_fmadd_ps(wv, xv1, a01);
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w1 + i)); a10 = _mm512_fmadd_ps(wv, xv0, a10); a11 = _mm512_fmadd_ps(wv, xv1, a11);
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w2 + i)); a20 = _mm512_fmadd_ps(wv, xv0, a20); a21 = _mm512_fmadd_ps(wv, xv1, a21);
            wv = _mm512_broadcast_f32x8(_mm256_loadu_ps(w3 + i)); a30 = _mm512_fmadd_ps(wv, xv0, a30); a31 = _mm512_fmadd_ps(wv, xv1, a31);
        }
        F32_TILE_ZMM_REDUCE_PAIR(a00, w0, xp0, xp1, i, n, out + 0 * os + 0, out + 0 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a01, w0, xp2, xp3, i, n, out + 0 * os + 2, out + 0 * os + 3);
        F32_TILE_ZMM_REDUCE_PAIR(a10, w1, xp0, xp1, i, n, out + 1 * os + 0, out + 1 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a11, w1, xp2, xp3, i, n, out + 1 * os + 2, out + 1 * os + 3);
        F32_TILE_ZMM_REDUCE_PAIR(a20, w2, xp0, xp1, i, n, out + 2 * os + 0, out + 2 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a21, w2, xp2, xp3, i, n, out + 2 * os + 2, out + 2 * os + 3);
        F32_TILE_ZMM_REDUCE_PAIR(a30, w3, xp0, xp1, i, n, out + 3 * os + 0, out + 3 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a31, w3, xp2, xp3, i, n, out + 3 * os + 2, out + 3 * os + 3);
    } else {
        const float *xp0 = x, *xp1 = x + xs;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m512 xv0 = F32_LOAD_XPAIR(xp0, xp1, i);
            a0 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w0 + i)), xv0, a0);
            a1 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w1 + i)), xv0, a1);
            a2 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w2 + i)), xv0, a2);
            a3 = _mm512_fmadd_ps(_mm512_broadcast_f32x8(_mm256_loadu_ps(w3 + i)), xv0, a3);
        }
        F32_TILE_ZMM_REDUCE_PAIR(a0, w0, xp0, xp1, i, n, out + 0 * os + 0, out + 0 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a1, w1, xp0, xp1, i, n, out + 1 * os + 0, out + 1 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a2, w2, xp0, xp1, i, n, out + 2 * os + 0, out + 2 * os + 1);
        F32_TILE_ZMM_REDUCE_PAIR(a3, w3, xp0, xp1, i, n, out + 3 * os + 0, out + 3 * os + 1);
    }
}
#endif
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && \
    !(defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
// One NEON register tile of eight weight rows against nc <= 3 activation
// columns (24 accumulators + 3 activation + 1 weight register of 32).
static inline __attribute__((always_inline))
void f32_tile_neon8(const float *const *w, const float *x, int x_stride, int nc,
                    int n, float *out, int out_stride) {
    enum { R = 2 * F32_TILE_ROWS };
    const float *xp[3];
    for (int c = 0; c < nc; c++)
        xp[c] = x + (size_t)c * x_stride;
    float32x4_t acc[R][3];
    for (int r = 0; r < R; r++)
        for (int c = 0; c < nc; c++)
            acc[r][c] = vdupq_n_f32(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv[3];
        for (int c = 0; c < nc; c++)
            xv[c] = vld1q_f32(xp[c] + i);
        for (int r = 0; r < R; r++) {
            float32x4_t wv = vld1q_f32(w[r] + i);
            for (int c = 0; c < nc; c++)
                acc[r][c] = vfmaq_f32(acc[r][c], wv, xv[c]);
        }
    }
    for (int r = 0; r < R; r++)
        for (int c = 0; c < nc; c++) {
            float s = vaddvq_f32(acc[r][c]);
            s = f32_dot_tail(s, w[r], xp[c], i, n);
            out[(size_t)r * out_stride + c] = s;
        }
}
#endif

void vec_dot_f32_tile(const float *const *w, int nrow, const float *x,
                      int x_stride, int nb, int n, float *out, int out_stride) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (nrow % F32_TILE_ROWS == 0 && nrow <= VEC_DOT_F32_TILE_ROWS) {
#if defined(F32_TILE_HAVE_AVX512)
        if (f32_tile_has_avx512() && nb >= 2) {
            int b = 0;
            while (b + 2 <= nb) {
                int left = nb - b;
                int nc = left >= 6 ? 6 : left >= 4 ? 4 : 2;
                int np = nc >> 1;
                const float *xb = x + (size_t)b * x_stride;
                int r = 0;
                for (; r + 8 <= nrow; r += 8) {
                    float *ob = out + (size_t)r * out_stride + b;
                    if (np == 3)      f32_tile_avx512_r8_p3(w + r, xb, x_stride, n, ob, out_stride);
                    else if (np == 2) f32_tile_avx512_r8_p2(w + r, xb, x_stride, n, ob, out_stride);
                    else              f32_tile_avx512_r8_p1(w + r, xb, x_stride, n, ob, out_stride);
                }
                for (; r + 4 <= nrow; r += 4) {
                    float *ob = out + (size_t)r * out_stride + b;
                    f32_tile_avx512_r4_pairs(w + r, xb, x_stride, np, n, ob, out_stride);
                }
                b += nc;
            }
            if (b < nb) {
                const float *xb = x + (size_t)b * x_stride;
                for (int r = 0; r < nrow; r += F32_TILE_ROWS)
                    f32_tile_avx2(w + r, xb, x_stride, 1, n, out + (size_t)r * out_stride + b, out_stride);
            }
            return;
        }
#endif
        // threes, with a remainder of four taken as two twos (8 accumulator
        // chains each, enough to keep both FMA ports busy): a sixteen-column
        // chunk runs 3,3,3,3,2,2 (4,4,4,4 with AVX-512VL's registers) and
        // only nb == 1 takes the one-column tile;
        // every four-row quad of the group runs against a column group while
        // its activations are still in L1
        for (int b = 0; b < nb;) {
            int left = nb - b;
#if defined(__AVX512VL__)
            int nc = left >= 4 ? 4 : left;
#else
            int nc = left >= 5 || left == 3 ? 3 : left >= 2 ? 2 : 1;
#endif
            const float *xb = x + (size_t)b * x_stride;
            for (int r = 0; r < nrow; r += F32_TILE_ROWS) {
                float *ob = out + (size_t)r * out_stride + b;
#if defined(__AVX512VL__)
                if (nc == 4)
                    f32_tile_avx2(w + r, xb, x_stride, 4, n, ob, out_stride);
                else
#endif
                if (nc == 3)
                    f32_tile_avx2(w + r, xb, x_stride, 3, n, ob, out_stride);
                else if (nc == 2)
                    f32_tile_avx2(w + r, xb, x_stride, 2, n, ob, out_stride);
                else
                    f32_tile_avx2(w + r, xb, x_stride, 1, n, ob, out_stride);
            }
            b += nc;
        }
        return;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    if (nrow % (2 * F32_TILE_ROWS) == 0 && nrow <= VEC_DOT_F32_TILE_ROWS) {
        for (int b = 0; b < nb;) {
            int left = nb - b, nc = left >= 5 || left == 3 ? 3 : left >= 2 ? 2 : 1;
            const float *xb = x + (size_t)b * x_stride;
            for (int r = 0; r < nrow; r += 2 * F32_TILE_ROWS) {
                float *ob = out + (size_t)r * out_stride + b;
                if (nc == 3)
                    f32_tile_neon8(w + r, xb, x_stride, 3, n, ob, out_stride);
                else if (nc == 2)
                    f32_tile_neon8(w + r, xb, x_stride, 2, n, ob, out_stride);
                else
                    f32_tile_neon8(w + r, xb, x_stride, 1, n, ob, out_stride);
            }
            b += nc;
        }
        return;
    }
    if (nrow == F32_TILE_ROWS) {
        int b = 0;
        for (; b + F32_TILE_COLS <= nb; b += F32_TILE_COLS) {
            const float *xp[F32_TILE_COLS];
            for (int c = 0; c < F32_TILE_COLS; c++)
                xp[c] = x + (size_t)(b + c) * x_stride;
            float32x4_t acc[F32_TILE_ROWS][F32_TILE_COLS];
            for (int r = 0; r < F32_TILE_ROWS; r++)
                for (int c = 0; c < F32_TILE_COLS; c++)
                    acc[r][c] = vdupq_n_f32(0);
            int i = 0;
            for (; i + 4 <= n; i += 4) {
                float32x4_t xv[F32_TILE_COLS];
                for (int c = 0; c < F32_TILE_COLS; c++)
                    xv[c] = vld1q_f32(xp[c] + i);
                for (int r = 0; r < F32_TILE_ROWS; r++) {
                    float32x4_t wv = vld1q_f32(w[r] + i);
                    for (int c = 0; c < F32_TILE_COLS; c++)
                        acc[r][c] = vfmaq_f32(acc[r][c], wv, xv[c]);
                }
            }
            for (int r = 0; r < F32_TILE_ROWS; r++)
                for (int c = 0; c < F32_TILE_COLS; c++) {
                    float s = vaddvq_f32(acc[r][c]);
                    s = f32_dot_tail(s, w[r], xp[c], i, n);
                    out[(size_t)r * out_stride + b + c] = s;
                }
        }
        for (int r = 0; r < nrow; r++)
            if (b < nb)
                vec_dot_f32_multi(w[r], x + (size_t)b * x_stride, x_stride,
                                  nb - b, n, out + (size_t)r * out_stride + b);
        return;
    }
#endif
    for (int r = 0; r < nrow; r++)
        vec_dot_f32_multi(w[r], x, x_stride, nb, n, out + (size_t)r * out_stride);
}

// out[b] = dot(w, x + b*x_stride) for nb activation columns sharing one
// dequantized weight row — the inner loop of batched prompt eval. Register
// blocking reuses each weight load across several columns.
//
// EIGHT columns per pass, not four. Each column keeps its OWN accumulator and
// walks the row in the same order, so the widening is bit-identical to the
// 4-column form and to the single-column dot (unrolling the REDUCTION instead
// would not be, and is why that is not what this does). What it buys is
// independent FMA chains: an M1 firing 4 FP pipes at ~3-cycle FMA latency
// needs about a dozen in flight to saturate, and four chains left it
// latency-bound — this kernel was 5578 of 8000 samples in a CPU prefill
// profile (2026-09-02), the largest single item by far.
void vec_dot_f32_multi(const float *w, const float *x, int x_stride,
                       int nb, int n, float *out) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    int b = 0;
    for (; b + 8 <= nb; b += 8) {
        const float *xp[8];
        for (int k = 0; k < 8; k++) xp[k] = x + (size_t)(b + k) * x_stride;
        __m256 a[8];
        for (int k = 0; k < 8; k++) a[k] = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 wv = _mm256_loadu_ps(w + i);
            for (int k = 0; k < 8; k++)
                a[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xp[k] + i), a[k]);
        }
        for (int k = 0; k < 8; k++) {
            __m128 l = _mm_add_ps(_mm256_castps256_ps128(a[k]),
                                  _mm256_extractf128_ps(a[k], 1));
            l = _mm_add_ps(l, _mm_movehl_ps(l, l));
            l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
            float s = _mm_cvtss_f32(l);
            s = f32_dot_tail(s, w, xp[k], i, n);
            out[b + k] = s;
        }
    }
    for (; b + 4 <= nb; b += 4) {
        const float *x0 = x + (size_t)b * x_stride;
        const float *x1 = x0 + x_stride, *x2 = x1 + x_stride, *x3 = x2 + x_stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 wv = _mm256_loadu_ps(w + i);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + i), a2);
            a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + i), a3);
        }
        float s0, s1, s2, s3;
        {
            __m128 l0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
            __m128 l1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
            __m128 l2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
            __m128 l3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
            l0 = _mm_add_ps(l0, _mm_movehl_ps(l0, l0)); l0 = _mm_add_ss(l0, _mm_shuffle_ps(l0, l0, 1));
            l1 = _mm_add_ps(l1, _mm_movehl_ps(l1, l1)); l1 = _mm_add_ss(l1, _mm_shuffle_ps(l1, l1, 1));
            l2 = _mm_add_ps(l2, _mm_movehl_ps(l2, l2)); l2 = _mm_add_ss(l2, _mm_shuffle_ps(l2, l2, 1));
            l3 = _mm_add_ps(l3, _mm_movehl_ps(l3, l3)); l3 = _mm_add_ss(l3, _mm_shuffle_ps(l3, l3, 1));
            s0 = _mm_cvtss_f32(l0); s1 = _mm_cvtss_f32(l1);
            s2 = _mm_cvtss_f32(l2); s3 = _mm_cvtss_f32(l3);
        }
        s0 = f32_dot_tail(s0, w, x0, i, n); s1 = f32_dot_tail(s1, w, x1, i, n);
        s2 = f32_dot_tail(s2, w, x2, i, n); s3 = f32_dot_tail(s3, w, x3, i, n);
        out[b] = s0; out[b + 1] = s1; out[b + 2] = s2; out[b + 3] = s3;
    }
    for (; b < nb; b++) {
        const float *xb = x + (size_t)b * x_stride;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),
                                  _mm256_loadu_ps(xb + i), acc);
        __m128 l = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        l = _mm_add_ps(l, _mm_movehl_ps(l, l));
        l = _mm_add_ss(l, _mm_shuffle_ps(l, l, 1));
        float s = _mm_cvtss_f32(l);
        out[b] = f32_dot_tail(s, w, xb, i, n);
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    int b = 0;
    for (; b + 8 <= nb; b += 8) {
        const float *xp[8];
        for (int k = 0; k < 8; k++) xp[k] = x + (size_t)(b + k) * x_stride;
        float32x4_t a[8];
        for (int k = 0; k < 8; k++) a[k] = vdupq_n_f32(0);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4_t wv = vld1q_f32(w + i);
            for (int k = 0; k < 8; k++)
                a[k] = vfmaq_f32(a[k], wv, vld1q_f32(xp[k] + i));
        }
        for (int k = 0; k < 8; k++) {
            float s = vaddvq_f32(a[k]);
            s = f32_dot_tail(s, w, xp[k], i, n);
            out[b + k] = s;
        }
    }
    for (; b + 4 <= nb; b += 4) {
        const float *x0 = x + (size_t)b * x_stride;
        const float *x1 = x0 + x_stride, *x2 = x1 + x_stride, *x3 = x2 + x_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4_t wv = vld1q_f32(w + i);
            a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + i));
            a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + i));
            a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + i));
            a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + i));
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        s0 = f32_dot_tail(s0, w, x0, i, n); s1 = f32_dot_tail(s1, w, x1, i, n);
        s2 = f32_dot_tail(s2, w, x2, i, n); s3 = f32_dot_tail(s3, w, x3, i, n);
        out[b] = s0; out[b + 1] = s1; out[b + 2] = s2; out[b + 3] = s3;
    }
    for (; b < nb; b++) {
        const float *xb = x + (size_t)b * x_stride;
        float32x4_t acc = vdupq_n_f32(0);
        int i = 0;
        for (; i + 4 <= n; i += 4)
            acc = vfmaq_f32(acc, vld1q_f32(w + i), vld1q_f32(xb + i));
        float s = vaddvq_f32(acc);
        out[b] = f32_dot_tail(s, w, xb, i, n);
    }
#else
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * x_stride;
        out[b] = f32_dot_tail(0.0f, w, xb, 0, n);
    }
#endif
}

// ------------------------------------------------------------- q8 KV cache

// quantize a row of floats into q8_0 blocks (n must be a multiple of 32)
void q8_quant_row(const float *x, void *dst, int n) {
    block_q8_0 *b = dst;
#if defined(__aarch64__) && defined(__ARM_NEON)
    // vcvtaq rounds ties away from zero — identical to the scalar roundf, so
    // the two paths produce byte-identical blocks
    for (int i = 0; i < n / QK; i++, b++, x += QK) {
        float32x4_t mx = vabsq_f32(vld1q_f32(x));
        for (int j = 4; j < QK; j += 4)
            mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(x + j)));
        float amax = vmaxvq_f32(mx);
        float d = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        b->d = f32_to_f16(d);
        for (int j = 0; j < QK; j += 16) {
            int32x4_t i0 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + j), id));
            int32x4_t i1 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 4), id));
            int32x4_t i2 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 8), id));
            int32x4_t i3 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 12), id));
            int16x8_t lo = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
            int16x8_t hi = vcombine_s16(vmovn_s32(i2), vmovn_s32(i3));
            vst1q_s8(b->qs + j, vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)));
        }
    }
#else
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
#endif
}

// ------------------------------------------------------------ fp4 KV cache
// The --kv fp4 cache stores each 16 values as one UE4M3 scale byte followed
// by 8 bytes of E2M1 nibbles (byte j: low nibble = element j, high nibble =
// element j + 8, the block_nvfp4 sub-block convention above), 9 bytes per 16:
// the NVFP4 layout without the second-level tensor scale. The scale is the
// smallest UE4M3 value at or above amax/6, so every |x|/d lands inside the
// E2M1 range and the codes never clip; the nibble is the nearest E2M1
// magnitude (ties up) with the sign in bit 3. The CUDA and Metal store
// kernels repeat this arithmetic step for step, so a row quantised on any
// backend is byte-identical to the CPU's.
#define QK_KVFP4 16
#define KVFP4_BYTES 9

float kv_ue4m3_to_f32(uint8_t x) { return ue4m3_to_fp32(x); }

// the smallest UE4M3 code whose value is >= s (s > 0); 0 for s <= 0
uint8_t kv_ue4m3_ceil(float s) {
    if (!(s > 0.0f)) return 0;
    if (s >= 448.0f) return 0x7E;                 // largest finite: (1+6/8)*2^8
    int e;
    float f = frexpf(s, &e);                      // s = f * 2^e, f in [0.5, 1)
    int E = e - 1 + 7;                            // normal: (1+m/8) * 2^(E-7)
    if (E >= 1) {
        int m = (int)ceilf((f * 2.0f - 1.0f) * 8.0f);
        if (m == 8) { m = 0; E++; }
        if (E > 15 || (E == 15 && m == 7)) return 0x7E;
        return (uint8_t)((E << 3) | m);
    }
    int m = (int)ceilf(s * 512.0f);              // subnormal: m * 2^-9
    if (m >= 8) return 0x08;                      // == 1.0 * 2^-6
    return (uint8_t)m;
}

// nearest E2M1 code for v (|v| <= 6 by construction of the scale)
static inline uint8_t e2m1_code(float v) {
    float a = fabsf(v);
    uint8_t i = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3
              : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
    return (v < 0.0f && i) ? (uint8_t)(i | 8) : i;
}

// quantize a row of floats into fp4 KV blocks (n must be a multiple of 16)
void fp4_quant_row(const float *x, void *dst, int n) {
    uint8_t *b = dst;
    for (int i = 0; i < n / QK_KVFP4; i++, b += KVFP4_BYTES, x += QK_KVFP4) {
        float amax = 0;
        for (int j = 0; j < QK_KVFP4; j++) {
            float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        uint8_t sc = kv_ue4m3_ceil(amax / 6.0f);
        float d = ue4m3_to_fp32(sc);
        float id = d > 0 ? 1.0f / d : 0.0f;
        b[0] = sc;
        for (int j = 0; j < QK_KVFP4 / 2; j++)
            b[1 + j] = (uint8_t)(e2m1_code(x[j] * id) |
                                 (e2m1_code(x[j + 8] * id) << 4));
    }
}

void fp4_dequant_row(const void *src, float *y, int n) {
    const uint8_t *b = src;
    for (int i = 0; i < n / QK_KVFP4; i++, b += KVFP4_BYTES, y += QK_KVFP4) {
        float d = ue4m3_to_fp32(b[0]);
        for (int j = 0; j < QK_KVFP4 / 2; j++) {
            y[j]     = kvalues_mxfp4[b[1 + j] & 0xF] * d;
            y[j + 8] = kvalues_mxfp4[b[1 + j] >> 4]  * d;
        }
    }
}

// dot(dequant(row), x): the K score in fp4 attention
float fp4_dot_row(const void *src, const float *x, int n) {
    const uint8_t *b = src;
    float s = 0;
    for (int i = 0; i < n / QK_KVFP4; i++, b += KVFP4_BYTES, x += QK_KVFP4) {
        float d = ue4m3_to_fp32(b[0]);
        float t = 0;
        for (int j = 0; j < QK_KVFP4 / 2; j++)
            t += x[j] * kvalues_mxfp4[b[1 + j] & 0xF]
               + x[j + 8] * kvalues_mxfp4[b[1 + j] >> 4];
        s += d * t;
    }
    return s;
}

// out[i] += a * dequant(row)[i]: the V accumulation in fp4 attention
void fp4_accum_row(const void *src, float a, float *out, int n) {
    const uint8_t *b = src;
    for (int i = 0; i < n / QK_KVFP4; i++, b += KVFP4_BYTES, out += QK_KVFP4) {
        float ad = a * ue4m3_to_fp32(b[0]);
        for (int j = 0; j < QK_KVFP4 / 2; j++) {
            out[j]     += ad * kvalues_mxfp4[b[1 + j] & 0xF];
            out[j + 8] += ad * kvalues_mxfp4[b[1 + j] >> 4];
        }
    }
}

// out[i] += a * dequant(row)[i] — the V accumulation in q8 attention
void q8_accum_row(const void *src, float a, float *out, int n) {
    const block_q8_0 *b = src;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (int i = 0; i < n / QK; i++, b++, out += QK) {
        float ad = a * f16_to_f32(b->d);
        float32x4_t f[4];
        i8_to_f32x4(vld1q_s8(b->qs), f);
        for (int j = 0; j < 4; j++)
            vst1q_f32(out + 4 * j,
                      vfmaq_n_f32(vld1q_f32(out + 4 * j), f[j], ad));
        i8_to_f32x4(vld1q_s8(b->qs + 16), f);
        for (int j = 0; j < 4; j++)
            vst1q_f32(out + 16 + 4 * j,
                      vfmaq_n_f32(vld1q_f32(out + 16 + 4 * j), f[j], ad));
    }
#else
    for (int i = 0; i < n / QK; i++, b++, out += QK) {
        float ad = a * f16_to_f32(b->d);
        for (int j = 0; j < QK; j++) out[j] += ad * b->qs[j];
    }
#endif
}

// ---------------------------------------------------------------- vec_dot

// AVX2 kernels for the hot quant formats. Same math as the scalar code —
// only the accumulation order differs (8-lane FMA), so results can drift in
// the last ulps but stay well inside quantization noise. NEON kernels below
// mirror this set for aarch64; scalar code remains the fallback elsewhere.
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define RUNNER_AVX2 1
#include <immintrin.h>

static inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
// low/high 8 bytes of a 16-byte vector as 8 floats (sign-extended)
static inline __m256 i8lo_ps(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}
static inline __m256 i8hi_ps(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
}

static float dot_f16_avx2(const f16_t *w, const float *x, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i))),
                             _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8))),
                             _mm256_loadu_ps(x + i + 8), a1);
    }
    float s = hsum8(_mm256_add_ps(a0, a1));
    for (; i < n; i++) s += f16_to_f32(w[i]) * x[i];
    return s;
}

#if !defined(__AVX512F__)
static float dot_bf16_avx2(const uint16_t *w, const float *x, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i wi = _mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i))), 16);
        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(wi), _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum8(acc);
    return bf16_dot_tail(s, w, x, i, n);
}
#endif

// canon_dot_q8_0 keeps the 8-lane AVX2 reduction tree even on AVX-512 builds.
#if !defined(__AVX512F__) || defined(RUNNER_CANON_KERNELS)
static float dot_q8_0_avx2(const block_q8_0 *b, const float *x, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *)b[i].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *)(b[i].qs + 16));
        const float *xp = x + i * QK;
        __m256 t = _mm256_mul_ps(i8lo_ps(q0), _mm256_loadu_ps(xp));
        t = _mm256_fmadd_ps(i8hi_ps(q0), _mm256_loadu_ps(xp + 8), t);
        t = _mm256_fmadd_ps(i8lo_ps(q1), _mm256_loadu_ps(xp + 16), t);
        t = _mm256_fmadd_ps(i8hi_ps(q1), _mm256_loadu_ps(xp + 24), t);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(b[i].d)), t, acc);
    }
    return hsum8(acc);
}
#endif

static float dot_q4_0_avx2(const block_q4_0 *b, const float *x, int n) {
    const __m128i mF = _mm_set1_epi8(0xF), m8 = _mm_set1_epi8(8);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        __m128i q  = _mm_loadu_si128((const __m128i *)b[i].qs);
        __m128i lo = _mm_sub_epi8(_mm_and_si128(q, mF), m8);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mF), m8);
        const float *xp = x + i * QK;
        __m256 t = _mm256_mul_ps(i8lo_ps(lo), _mm256_loadu_ps(xp));
        t = _mm256_fmadd_ps(i8hi_ps(lo), _mm256_loadu_ps(xp + 8), t);
        t = _mm256_fmadd_ps(i8lo_ps(hi), _mm256_loadu_ps(xp + 16), t);
        t = _mm256_fmadd_ps(i8hi_ps(hi), _mm256_loadu_ps(xp + 24), t);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(b[i].d)), t, acc);
    }
    return hsum8(acc);
}

// The K-quant dots keep one vector accumulator per row: each 32-weight
// sub-block's eight-lane sum t is scaled into it (acc += d*sc * t) and the
// min term is summed apart from the per-32 activation sums, one horizontal
// reduction a row. They used to reduce horizontally twice per 64 weights
// (hsum8 of each sub-block, then a scalar chain), which held the Q4_K dot to
// about 60% of Q4_0's rate per weight; 1.44x faster on an x86 core, 1.17x
// on an M1 (2026-10-21), a different order of the same fp32 terms. The
// group sums come from the caller (vec_dot_xsums) or are formed here in the
// same order, so vec_dot_xs, vec_dot and vec_dot_multi stay byte-equal.
static inline float add_min2_avx2(float msum, float m1, float sx1, float m2, float sx2) {
    __m128 p1 = _mm_mul_ss(_mm_set_ss(m1), _mm_set_ss(sx1));
    __m128 p2 = _mm_mul_ss(_mm_set_ss(m2), _mm_set_ss(sx2));
    return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(msum), _mm_add_ss(p1, p2)));
}

static inline float dot_q4_K_avx2_core(const block_q4_K *b, const float *x,
                                       const float *xs, int n, const int own_sums) {
    const __m128i mF = _mm_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    float msum = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs;
        const float *xp = x + i * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            __m256 t1 = _mm256_setzero_ps(), t2 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
            for (int l = 0; l < 32; l += 16) {
                __m128i qv = _mm_loadu_si128((const __m128i *)(q + l));
                __m128i lo = _mm_and_si128(qv, mF);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), mF);
                __m256 x0 = _mm256_loadu_ps(xp + l),      x1 = _mm256_loadu_ps(xp + l + 8);
                __m256 x2 = _mm256_loadu_ps(xp + 32 + l), x3 = _mm256_loadu_ps(xp + 32 + l + 8);
                t1 = _mm256_fmadd_ps(i8lo_ps(lo), x0, t1);
                t1 = _mm256_fmadd_ps(i8hi_ps(lo), x1, t1);
                t2 = _mm256_fmadd_ps(i8lo_ps(hi), x2, t2);
                t2 = _mm256_fmadd_ps(i8hi_ps(hi), x3, t2);
                if (own_sums) {
                    s1 = _mm256_add_ps(s1, _mm256_add_ps(x0, x1));
                    s2 = _mm256_add_ps(s2, _mm256_add_ps(x2, x3));
                }
            }
            const int g = (i * QK_K + j) / 32;
            float sx1 = own_sums ? hsum8(s1) : xs[g], sx2 = own_sums ? hsum8(s2) : xs[g + 1];
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), t1, acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), t2, acc);
            msum = add_min2_avx2(msum, m1, sx1, m2, sx2);
            q += 32; is += 2; xp += 64;
        }
    }
    return hsum8(acc) - msum;
}
static inline float dot_q4_K_avx2_xs(const block_q4_K *b, const float *x,
                                     const float *xs, int n) {
    return xs ? dot_q4_K_avx2_core(b, x, xs, n, 0) : dot_q4_K_avx2_core(b, x, NULL, n, 1);
}
static float dot_q4_K_avx2(const block_q4_K *b, const float *x, int n) {
    return dot_q4_K_avx2_xs(b, x, NULL, n);
}

// Q5_K: Q4_K's accumulation (dot_q4_K_avx2_core) with the fifth bit
static inline float dot_q5_K_avx2_core(const block_q5_K *b, const float *x,
                                       const float *xs, int n, const int own_sums) {
    const __m128i mF = _mm_set1_epi8(0xF), m16 = _mm_set1_epi8(16);
    __m256 acc = _mm256_setzero_ps();
    float msum = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs, *qh = b->qh;
        const float *xp = x + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            __m128i u1v = _mm_set1_epi8((char)u1), u2v = _mm_set1_epi8((char)u2);
            __m256 t1 = _mm256_setzero_ps(), t2 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
            for (int l = 0; l < 32; l += 16) {
                __m128i qv  = _mm_loadu_si128((const __m128i *)(q + l));
                __m128i qhv = _mm_loadu_si128((const __m128i *)(qh + l));
                __m128i lo = _mm_and_si128(qv, mF);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), mF);
                lo = _mm_add_epi8(lo, _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(qhv, u1v), u1v), m16));
                hi = _mm_add_epi8(hi, _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(qhv, u2v), u2v), m16));
                __m256 x0 = _mm256_loadu_ps(xp + l),      x1 = _mm256_loadu_ps(xp + l + 8);
                __m256 x2 = _mm256_loadu_ps(xp + 32 + l), x3 = _mm256_loadu_ps(xp + 32 + l + 8);
                t1 = _mm256_fmadd_ps(i8lo_ps(lo), x0, t1);
                t1 = _mm256_fmadd_ps(i8hi_ps(lo), x1, t1);
                t2 = _mm256_fmadd_ps(i8lo_ps(hi), x2, t2);
                t2 = _mm256_fmadd_ps(i8hi_ps(hi), x3, t2);
                if (own_sums) {
                    s1 = _mm256_add_ps(s1, _mm256_add_ps(x0, x1));
                    s2 = _mm256_add_ps(s2, _mm256_add_ps(x2, x3));
                }
            }
            const int g = (i * QK_K + j) / 32;
            float sx1 = own_sums ? hsum8(s1) : xs[g], sx2 = own_sums ? hsum8(s2) : xs[g + 1];
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), t1, acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), t2, acc);
            msum = add_min2_avx2(msum, m1, sx1, m2, sx2);
            q += 32; is += 2; xp += 64; u1 <<= 2; u2 <<= 2;
        }
    }
    return hsum8(acc) - msum;
}
static inline float dot_q5_K_avx2_xs(const block_q5_K *b, const float *x,
                                     const float *xs, int n) {
    return xs ? dot_q5_K_avx2_core(b, x, xs, n, 0) : dot_q5_K_avx2_core(b, x, NULL, n, 1);
}
static float dot_q5_K_avx2(const block_q5_K *b, const float *x, int n) {
    return dot_q5_K_avx2_xs(b, x, NULL, n);
}

static inline __m128i q3k_sub16_avx2(__m128i qv, __m128i hv, uint8_t m) {
    const __m128i m3 = _mm_set1_epi8(3), m4 = _mm_set1_epi8(4), z = _mm_setzero_si128();
    __m128i mv = _mm_set1_epi8((char)m);
    return _mm_sub_epi8(_mm_and_si128(qv, m3),
                        _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hv, mv), z), m4));
}

static float dot_q3_K_avx2(const block_q3_K *b, const float *x, int n) {
    __m256 acc = _mm256_setzero_ps();
    int8_t sc[16];
    for (int i = 0; i < n / QK_K; i++, b++) {
        unpack_q3_K_scales(b->scales, sc);
        float d = f16_to_f32(b->d);
        __m128i h0 = _mm_loadu_si128((const __m128i *)b->hmask);
        __m128i h1 = _mm_loadu_si128((const __m128i *)(b->hmask + 16));
        const uint8_t *q = b->qs;
        const float *xp = x + i * QK_K;
        uint8_t m = 1;
        int is = 0;
        for (int half = 0; half < 2; half++) {
            __m128i q0 = _mm_loadu_si128((const __m128i *)q);
            __m128i q1 = _mm_loadu_si128((const __m128i *)(q + 16));
            __m128i p0[4] = { q0, _mm_srli_epi16(q0, 2), _mm_srli_epi16(q0, 4), _mm_srli_epi16(q0, 6) };
            __m128i p1[4] = { q1, _mm_srli_epi16(q1, 2), _mm_srli_epi16(q1, 4), _mm_srli_epi16(q1, 6) };
            for (int p = 0; p < 4; p++) {
                __m128i v0 = q3k_sub16_avx2(p0[p], h0, m);
                __m128i v1 = q3k_sub16_avx2(p1[p], h1, m);
                m <<= 1;
                __m256 a0 = _mm256_mul_ps(i8lo_ps(v0), _mm256_loadu_ps(xp + 32 * p));
                a0 = _mm256_fmadd_ps(i8hi_ps(v0), _mm256_loadu_ps(xp + 32 * p + 8), a0);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)(sc[is++] - 32)), a0, acc);
                __m256 a1 = _mm256_mul_ps(i8lo_ps(v1), _mm256_loadu_ps(xp + 32 * p + 16));
                a1 = _mm256_fmadd_ps(i8hi_ps(v1), _mm256_loadu_ps(xp + 32 * p + 24), a1);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)(sc[is++] - 32)), a1, acc);
            }
            q += 32;
            xp += 128;
        }
    }
    return hsum8(acc);
}

static float dot_q6_K_avx2(const block_q6_K *b, const float *x, int n) {
    const __m128i mF = _mm_set1_epi8(0xF), m3 = _mm_set1_epi8(3), m32 = _mm_set1_epi8(32);
    // the K-quant accumulation (dot_q4_K_avx2_core): each 16-weight
    // sub-block's sum scaled into one vector accumulator, one reduction a row
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *ql = b->ql, *qh = b->qh;
        const int8_t *sc = b->scales;
        const float *xp = x + i * QK_K;
        for (int half = 0; half < 2; half++) {
            for (int base = 0; base < 32; base += 16) {
                int is = base / 16;
                __m128i l0 = _mm_loadu_si128((const __m128i *)(ql + base));
                __m128i l1 = _mm_loadu_si128((const __m128i *)(ql + base + 32));
                __m128i h  = _mm_loadu_si128((const __m128i *)(qh + base));
                __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l0, mF),
                        _mm_slli_epi16(_mm_and_si128(h, m3), 4)), m32);
                __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l1, mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), m3), 4)), m32);
                __m128i q3 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l0, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), m3), 4)), m32);
                __m128i q4 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l1, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), m3), 4)), m32);
                __m256 a1 = _mm256_mul_ps(i8lo_ps(q1), _mm256_loadu_ps(xp + base));
                a1 = _mm256_fmadd_ps(i8hi_ps(q1), _mm256_loadu_ps(xp + base + 8), a1);
                __m256 a2 = _mm256_mul_ps(i8lo_ps(q2), _mm256_loadu_ps(xp + 32 + base));
                a2 = _mm256_fmadd_ps(i8hi_ps(q2), _mm256_loadu_ps(xp + 32 + base + 8), a2);
                __m256 a3 = _mm256_mul_ps(i8lo_ps(q3), _mm256_loadu_ps(xp + 64 + base));
                a3 = _mm256_fmadd_ps(i8hi_ps(q3), _mm256_loadu_ps(xp + 64 + base + 8), a3);
                __m256 a4 = _mm256_mul_ps(i8lo_ps(q4), _mm256_loadu_ps(xp + 96 + base));
                a4 = _mm256_fmadd_ps(i8hi_ps(q4), _mm256_loadu_ps(xp + 96 + base + 8), a4);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[is]), a1, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[2 + is]), a2, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[4 + is]), a3, acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[6 + is]), a4, acc);
            }
            ql += 64; qh += 32; sc += 8; xp += 128;
        }
    }
    return hsum8(acc);
}

#if !defined(RUNNER_CANON_KERNELS) && defined(F32_TILE_HAVE_AVX512)
F32_TILE_AVX512_ATTR
static void dot_q6_K_pair_avx512(const block_q6_K *b0, const block_q6_K *b1,
                                 const float *x, int n, float *out0, float *out1) {
    const __m128i mF = _mm_set1_epi8(0xF), m3 = _mm_set1_epi8(3), m32 = _mm_set1_epi8(32);
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b0++, b1++) {
        float d0 = f16_to_f32(b0->d), d1 = f16_to_f32(b1->d);
        const uint8_t *ql0 = b0->ql, *qh0 = b0->qh;
        const uint8_t *ql1 = b1->ql, *qh1 = b1->qh;
        const int8_t *sc0 = b0->scales, *sc1 = b1->scales;
        const float *xp = x + i * QK_K;
        for (int half = 0; half < 2; half++) {
            for (int base = 0; base < 32; base += 16) {
                int is = base / 16;
                __m128i l00 = _mm_loadu_si128((const __m128i *)(ql0 + base));
                __m128i l01 = _mm_loadu_si128((const __m128i *)(ql0 + base + 32));
                __m128i h0  = _mm_loadu_si128((const __m128i *)(qh0 + base));
                __m128i l10 = _mm_loadu_si128((const __m128i *)(ql1 + base));
                __m128i l11 = _mm_loadu_si128((const __m128i *)(ql1 + base + 32));
                __m128i h1  = _mm_loadu_si128((const __m128i *)(qh1 + base));

                __m128i q0_1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l00, mF),
                        _mm_slli_epi16(_mm_and_si128(h0, m3), 4)), m32);
                __m128i q0_2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l01, mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 2), m3), 4)), m32);
                __m128i q0_3 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l00, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 4), m3), 4)), m32);
                __m128i q0_4 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l01, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h0, 6), m3), 4)), m32);

                __m128i q1_1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l10, mF),
                        _mm_slli_epi16(_mm_and_si128(h1, m3), 4)), m32);
                __m128i q1_2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l11, mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 2), m3), 4)), m32);
                __m128i q1_3 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l10, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 4), m3), 4)), m32);
                __m128i q1_4 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l11, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h1, 6), m3), 4)), m32);

                #define Q6_PAIR_SUB(qA, qB, xoff, sc_idx) do { \
                    __m512 xlo = _mm512_broadcast_f32x8(_mm256_loadu_ps(xp + (xoff))); \
                    __m512 xhi = _mm512_broadcast_f32x8(_mm256_loadu_ps(xp + (xoff) + 8)); \
                    __m512 wlo = _mm512_insertf32x8(_mm512_castps256_ps512(i8lo_ps(qA)), i8lo_ps(qB), 1); \
                    __m512 whi = _mm512_insertf32x8(_mm512_castps256_ps512(i8hi_ps(qA)), i8hi_ps(qB), 1); \
                    __m512 sub = _mm512_fmadd_ps(whi, xhi, _mm512_mul_ps(wlo, xlo)); \
                    __m512 sv  = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0 * sc0[sc_idx])), \
                                                    _mm256_set1_ps(d1 * sc1[sc_idx]), 1); \
                    acc = _mm512_fmadd_ps(sv, sub, acc); \
                } while (0)
                Q6_PAIR_SUB(q0_1, q1_1, base,      is);
                Q6_PAIR_SUB(q0_2, q1_2, 32 + base, 2 + is);
                Q6_PAIR_SUB(q0_3, q1_3, 64 + base, 4 + is);
                Q6_PAIR_SUB(q0_4, q1_4, 96 + base, 6 + is);
                #undef Q6_PAIR_SUB
            }
            ql0 += 64; qh0 += 32; sc0 += 8;
            ql1 += 64; qh1 += 32; sc1 += 8;
            xp += 128;
        }
    }
    *out0 = hsum8(_mm512_castps512_ps256(acc));
    *out1 = hsum8(_mm512_extractf32x8_ps(acc, 1));
}
#endif
// IQ4: the nibble is an index into the 16-entry kvalues table — pshufb does
// the whole lookup in one instruction
static float dot_iq4_nl_avx2(const block_iq4_nl *b, const float *x, int n) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i mF  = _mm_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        __m128i q  = _mm_loadu_si128((const __m128i *)b[i].qs); // 16B, 32 vals
        __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
        __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
        const float *xp = x + i * QK;
        __m256 t = _mm256_mul_ps(i8lo_ps(lo), _mm256_loadu_ps(xp));
        t = _mm256_fmadd_ps(i8hi_ps(lo), _mm256_loadu_ps(xp + 8), t);
        t = _mm256_fmadd_ps(i8lo_ps(hi), _mm256_loadu_ps(xp + 16), t);
        t = _mm256_fmadd_ps(i8hi_ps(hi), _mm256_loadu_ps(xp + 24), t);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(b[i].d)), t, acc);
    }
    return hsum8(acc);
}

// MXFP4: nibble → E2M1 value via the doubled-integer table (pshufb), the 0.5
// folded into the block scale
static float dot_mxfp4_avx2(const block_mxfp4 *b, const float *x, int n) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_mxfp4_i8);
    const __m128i mF  = _mm_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        __m128i q  = _mm_loadu_si128((const __m128i *)b[i].qs);
        __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
        __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
        const float *xp = x + i * QK;
        __m256 t = _mm256_mul_ps(i8lo_ps(lo), _mm256_loadu_ps(xp));
        t = _mm256_fmadd_ps(i8hi_ps(lo), _mm256_loadu_ps(xp + 8), t);
        t = _mm256_fmadd_ps(i8lo_ps(hi), _mm256_loadu_ps(xp + 16), t);
        t = _mm256_fmadd_ps(i8hi_ps(hi), _mm256_loadu_ps(xp + 24), t);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(g_e8m0_half[b[i].e]), t, acc);
    }
    return hsum8(acc);
}

// NVFP4 (R4.48.15): the doubled-integer E2M1 table (pshufb), the 0.5 folded into each sub-block's scale. Sub-block
// s's low nibbles pair with x[16s .. 16s + 7], its high nibbles with x[16s + 8 .. 16s + 15]. Two accumulators, the
// even and the odd sub-blocks, summed at the end: a fixed order whatever the thread count.
#if !defined(__AVX512F__)
static float dot_nvfp4_avx2(const block_nvfp4 *b, const float *x, int n) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_mxfp4_i8);
    const __m128i mF  = _mm_set1_epi8(0xF);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_NVFP4; i++) {
        const float *xp = x + i * QK_NVFP4;
        for (int h = 0; h < 2; h++) {
            const __m128i q  = _mm_loadu_si128((const __m128i *)(b[i].qs + 16 * h));
            const __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
            const __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
            const float *xs = xp + 32 * h;
            __m256 te = _mm256_mul_ps(i8lo_ps(lo), _mm256_loadu_ps(xs));
            te = _mm256_fmadd_ps(i8lo_ps(hi), _mm256_loadu_ps(xs + 8), te);
            __m256 to = _mm256_mul_ps(i8hi_ps(lo), _mm256_loadu_ps(xs + 16));
            to = _mm256_fmadd_ps(i8hi_ps(hi), _mm256_loadu_ps(xs + 24), to);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(g_ue4m3_half[b[i].d[2 * h]]), te, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(g_ue4m3_half[b[i].d[2 * h + 1]]), to, acc1);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}
#endif

static float dot_q2_0_avx2(const block_q2_0 *b, const float *x, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK2_0; i++) {
        __m128i e[4];
        q2_0_unpack_avx2(b[i].qs, e);
        const float *xp = x + i * QK2_0;
        __m256 t = _mm256_mul_ps(i8lo_ps(e[0]), _mm256_loadu_ps(xp));
        t = _mm256_fmadd_ps(i8hi_ps(e[0]), _mm256_loadu_ps(xp + 8),  t);
        t = _mm256_fmadd_ps(i8lo_ps(e[1]), _mm256_loadu_ps(xp + 16), t);
        t = _mm256_fmadd_ps(i8hi_ps(e[1]), _mm256_loadu_ps(xp + 24), t);
        t = _mm256_fmadd_ps(i8lo_ps(e[2]), _mm256_loadu_ps(xp + 32), t);
        t = _mm256_fmadd_ps(i8hi_ps(e[2]), _mm256_loadu_ps(xp + 40), t);
        t = _mm256_fmadd_ps(i8lo_ps(e[3]), _mm256_loadu_ps(xp + 48), t);
        t = _mm256_fmadd_ps(i8hi_ps(e[3]), _mm256_loadu_ps(xp + 56), t);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(b[i].d)), t, acc);
    }
    return hsum8(acc);
}

// IQ3_XXS fused dot: the same grid gathers and sign blend as dq_iq3_xxs_avx2,
// but the 16 signed codes go straight into the FMAs instead of through a
// 256-float scratch row (vec_dot's default path dequantizes a block, then
// dots it: two passes over the row and a store/reload per value). The
// routed experts of Qwen3.8-Flash-Next are IQ3_XXS gate/up; on the Linux CUDA host
// CPUs they were 45% of the token through the default path.
// (the weights come from the float grid since 2026-10-21: the same values in
// the same FMAs, so the same bits, without assembling and widening bytes)
static float dot_iq3_xxs_avx2(const block_iq3_xxs *b, const float *x, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *sas = b->qs + QK_K / 4;
        const float *xp = x + i * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            uint32_t aux32;
            memcpy(&aux32, sas + 4 * ib32, sizeof(uint32_t));
            float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            const float *xb = xp + 32 * ib32;
            __m256 t = _mm256_setzero_ps();
            for (int k = 0; k < 4; k++)
                t = _mm256_fmadd_ps(avx2_iq_w8(g_iq3xxs_gridf[qs[2 * k]], g_iq3xxs_gridf[qs[2 * k + 1]],
                                               ksigns_iq2xs[(aux32 >> (7 * k)) & 127]),
                                    _mm256_loadu_ps(xb + 8 * k), t);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(db), t, acc);
            qs += 8;
        }
    }
    return hsum8(acc);
}

// IQ3_S fused dot: the 32 signed weights of a sub-block, read from the float
// grid, go straight into the FMAs and the sub-block's scale multiplies their
// sum once (the IQ3_XXS kernel's construction). vec_dot's generic route
// decoded every block to a 256-float scratch row first, then dotted it, and
// multiplied each code by the scale on the way: IQ3_S was the slowest CPU
// format (9.1 G weights/s on one core of the Linux CUDA host, IQ3_XXS 12.9).
static float dot_iq3_s_avx2(const block_iq3_s *b, const float *x, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *signs = b->signs;
        const float *xp = x + i * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            float db = d * (1 + 2 * ((b->scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf));
            unsigned h = b->qh[ib32];
            const float *xb = xp + 32 * ib32;
            __m256 t = _mm256_setzero_ps();
            for (int k = 0; k < 4; k++)
                t = _mm256_fmadd_ps(avx2_iq_w8(iq3s_wf(qs, h, 2 * k), iq3s_wf(qs, h, 2 * k + 1),
                                               signs[k]),
                                    _mm256_loadu_ps(xb + 8 * k), t);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(db), t, acc);
            qs += 8;
            signs += 4;
        }
    }
    return hsum8(acc);
}

static float dot_iq4_xs_avx2(const block_iq4_xs *b, const float *x, int n) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i mF  = _mm_set1_epi8(0xF);
    float s = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs;
        const float *xp = x + i * QK_K;
        for (int ib = 0; ib < QK_K / 32; ib++) {
            int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                     (((b->scales_h >> 2 * ib) & 3) << 4);
            __m128i q  = _mm_loadu_si128((const __m128i *)qs);
            __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
            __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
            __m256 t = _mm256_mul_ps(i8lo_ps(lo), _mm256_loadu_ps(xp));
            t = _mm256_fmadd_ps(i8hi_ps(lo), _mm256_loadu_ps(xp + 8), t);
            t = _mm256_fmadd_ps(i8lo_ps(hi), _mm256_loadu_ps(xp + 16), t);
            t = _mm256_fmadd_ps(i8hi_ps(hi), _mm256_loadu_ps(xp + 24), t);
            s += d * (ls - 32) * hsum8(t);
            qs += 16; xp += 32;
        }
    }
    return s;
}
#endif // RUNNER_AVX2

// NEON dot kernels — the aarch64 mirror of the AVX2 set above. Helpers
// (i8_to_f32x4 / u8_to_f32x4 / fma16) live next to the NEON dequant kernels.
#if RUNNER_NEON

// F16, BF16, Q8_0 and Q4_K used to be left to the compiler here, on the
// grounds that their scalar reductions auto-vectorize. That stopped being true
// the day this file was pinned to -fno-fast-math (Makefile, test-makefile-sane):
// vectorizing `s += w[i] * x[i]` REQUIRES reassociating the additions, which is
// precisely what the pin forbids, so the loops became one serial FMA chain.
// Measured per 4096-element row on this M1, same source, only the flag moved:
//
//              -ffast-math   -fno-fast-math (shipped)
//   F16            415 ns          3732 ns
//   BF16           256 ns          3727 ns
//   Q8_0           314 ns          2100 ns
//   Q4_K           471 ns          1616 ns
//
// The formats that already had kernels were unaffected by the flag, which is
// how the regression stayed invisible. Kernels below; the reassociation is now
// explicit and confined to them, exactly as for every other type here.

static float dot_q8_0_neon(const block_q8_0 *b, const float *x, int n) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++)
        acc = vfmaq_n_f32(acc, dot32(vld1q_s8(b[i].qs), vld1q_s8(b[i].qs + 16),
                                     x + i * QK), f16_to_f32(b[i].d));
    return vaddvq_f32(acc);
}

// f16 weights: fcvtl widens four at a time, four accumulator chains. Guarded
// because float16x4_t only exists where the fp16 storage format is declared;
// aarch64 always declares it, but the fallback below stays correct if it does not.
#if defined(__ARM_FP16_FORMAT_IEEE)
#define RUNNER_NEON_F16 1
static float dot_f16_neon(const f16_t *w, const float *x, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x8_t h0 = vld1q_u16(w + i), h1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0))),
                       vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0))),
                       vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1))),
                       vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1))),
                       vld1q_f32(x + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; i++) s += (float)((const __fp16 *)w)[i] * x[i];
    return s;
}
#endif

// bf16 -> f32 is a 16-bit left shift with no rounding, so the widen is a shift
static float dot_bf16_neon(const uint16_t *w, const float *x, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x8_t h0 = vld1q_u16(w + i), h1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(
                 vshlq_n_u32(vmovl_u16(vget_low_u16(h0)), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(
                 vshlq_n_u32(vmovl_u16(vget_high_u16(h0)), 16)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(
                 vshlq_n_u32(vmovl_u16(vget_low_u16(h1)), 16)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(
                 vshlq_n_u32(vmovl_u16(vget_high_u16(h1)), 16)), vld1q_f32(x + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    return bf16_dot_tail(s, w, x, i, n);
}

// same shape as dot_q5_K_neon, minus the fifth bit plane. xs, when given,
// holds vaddvq_f32(sum32()) of every 32-element group of x (q4_K_xsums_neon):
// those sums are the same for every row of a matvec, so the decode matvec
// computes them once instead of once per row, and the dot is byte-equal
// either way (the same value enters the same expression).
// the AVX2 kernels' accumulation (dot_q4_K_avx2_core): one vector
// accumulator a row, the min term apart
static inline float dot_q4_K_neon_xs(const block_q4_K *b, const float *x,
                                     const float *xs, int n) {
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float32x4_t acc = vdupq_n_f32(0);
    float msum = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs;
        const float *xp = x + i * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
            float32x4_t t1 = dot32u(vandq_u8(q0, mF), vandq_u8(q1, mF), xp);
            float32x4_t t2 = dot32u(vshrq_n_u8(q0, 4), vshrq_n_u8(q1, 4), xp + 32);
            const int g = (i * QK_K + j) / 32;
            float sx1 = xs ? xs[g] : vaddvq_f32(sum32(xp));
            float sx2 = xs ? xs[g + 1] : vaddvq_f32(sum32(xp + 32));
            acc = vfmaq_n_f32(acc, t1, d1);
            acc = vfmaq_n_f32(acc, t2, d2);
            msum += m1 * sx1 + m2 * sx2;
            q += 32; is += 2; xp += 64;
        }
    }
    return vaddvq_f32(acc) - msum;
}
static float dot_q4_K_neon(const block_q4_K *b, const float *x, int n) {
    return dot_q4_K_neon_xs(b, x, NULL, n);
}

static float dot_q4_0_neon(const block_q4_0 *b, const float *x, int n) {
    const uint8x16_t mF = vdupq_n_u8(0xF);
    const int8x16_t m8 = vdupq_n_s8(8);
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        uint8x16_t q = vld1q_u8(b[i].qs);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mF)), m8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), m8);
        acc = vfmaq_n_f32(acc, dot32(lo, hi, x + i * QK), f16_to_f32(b[i].d));
    }
    return vaddvq_f32(acc);
}

// NVFP4 (R4.48.15): each sub-block's sixteen values against its sixteen x, times its halved scale; two
// accumulators, the even and the odd sub-blocks, summed at the end (the AVX2 kernel's order of operations).
static float dot_nvfp4_neon(const block_nvfp4 *b, const float *x, int n) {
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_NVFP4; i++) {
        const float *xp = x + i * QK_NVFP4;
        for (int h = 0; h < 2; h++) {
            int8x16_t e, o;
            nvfp4_subs_neon(b[i].qs + 16 * h, &e, &o);
            acc0 = vfmaq_n_f32(acc0, dot16(e, xp + 32 * h), g_ue4m3_half[b[i].d[2 * h]]);
            acc1 = vfmaq_n_f32(acc1, dot16(o, xp + 32 * h + 16), g_ue4m3_half[b[i].d[2 * h + 1]]);
        }
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

static float dot_mxfp4_neon(const block_mxfp4 *b, const float *x, int n) {
    const int8x16_t tbl = vld1q_s8(kvalues_mxfp4_i8);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        uint8x16_t q = vld1q_u8(b[i].qs);
        float32x4_t t = dot32(vqtbl1q_s8(tbl, vandq_u8(q, mF)),
                              vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), x + i * QK);
        acc = vfmaq_n_f32(acc, t, g_e8m0_half[b[i].e]);
    }
    return vaddvq_f32(acc);
}

static float dot_q2_0_neon(const block_q2_0 *b, const float *x, int n) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < n / QK2_0; i++) {
        int8x16_t e[4];
        q2_0_unpack_neon(b[i].qs, e);
        const float *xp = x + i * QK2_0;
        float32x4_t t = vaddq_f32(dot32(e[0], e[1], xp), dot32(e[2], e[3], xp + 32));
        acc = vfmaq_n_f32(acc, t, f16_to_f32(b[i].d));
    }
    return vaddvq_f32(acc);
}

// the eight 4-weight groups of an IQ3_XXS sub-block from the float grid, in
// dot32f's layout; sign byte k covers groups 2k and 2k+1
static inline void neon_iq3xxs_w32(const uint8_t *qs, uint32_t aux32,
                                   float32x4_t fa[4], float32x4_t fb[4]) {
    uint8_t sg[4];
    for (int k = 0; k < 4; k++) sg[k] = ksigns_iq2xs[(aux32 >> (7 * k)) & 127];
    for (int g = 0; g < 4; g++) {
        fa[g] = neon_iq_w4(g_iq3xxs_gridf[qs[g]], sg[g >> 1], g & 1);
        fb[g] = neon_iq_w4(g_iq3xxs_gridf[qs[4 + g]], sg[2 + (g >> 1)], g & 1);
    }
}

// IQ3_XXS fused dot on NEON: dot_iq3_xxs_avx2's construction, the weights
// from the float grid (the same bits as the byte decode it replaced)
static float dot_iq3_xxs_neon(const block_iq3_xxs *b, const float *x, int n) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *sas = b->qs + QK_K / 4;
        const float *xp = x + i * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            uint32_t aux32;
            memcpy(&aux32, sas + 4 * ib32, sizeof(uint32_t));
            float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            float32x4_t fa[4], fb[4];
            neon_iq3xxs_w32(qs, aux32, fa, fb);
            acc = vfmaq_n_f32(acc, dot32f(fa, fb, xp + 32 * ib32), db);
            qs += 8;
        }
    }
    return vaddvq_f32(acc);
}

// the eight 4-weight groups of an IQ3_S sub-block from the float grid, in
// dot32f's layout (groups 0-3 in fa, 4-7 in fb)
static inline void neon_iq3s_w32(const uint8_t *qs, unsigned h, const uint8_t *signs,
                                 float32x4_t fa[4], float32x4_t fb[4]) {
    for (int g = 0; g < 4; g++) {
        fa[g] = neon_iq_w4(iq3s_wf(qs, h, g), signs[g >> 1], g & 1);
        fb[g] = neon_iq_w4(iq3s_wf(qs, h, g + 4), signs[2 + (g >> 1)], g & 1);
    }
}

// IQ3_S fused dot on NEON (dot_iq3_s_avx2's construction)
static float dot_iq3_s_neon(const block_iq3_s *b, const float *x, int n) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *signs = b->signs;
        const float *xp = x + i * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            float db = d * (1 + 2 * ((b->scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf));
            float32x4_t fa[4], fb[4];
            neon_iq3s_w32(qs, b->qh[ib32], signs, fa, fb);
            acc = vfmaq_n_f32(acc, dot32f(fa, fb, xp + 32 * ib32), db);
            qs += 8;
            signs += 4;
        }
    }
    return vaddvq_f32(acc);
}

static inline float dot_q5_K_neon_xs(const block_q5_K *b, const float *x,
                                     const float *xs, int n) {
    const uint8x16_t mF = vdupq_n_u8(0xF), m16 = vdupq_n_u8(16);
    float32x4_t acc = vdupq_n_f32(0);
    float msum = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs, *qh = b->qh;
        const float *xp = x + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            uint8x16_t u1v = vdupq_n_u8(u1), u2v = vdupq_n_u8(u2);
            uint8x16_t q0 = vld1q_u8(q),  q1 = vld1q_u8(q + 16);
            uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
            uint8x16_t lo0 = vaddq_u8(vandq_u8(q0, mF),
                    vandq_u8(vtstq_u8(h0, u1v), m16));
            uint8x16_t lo1 = vaddq_u8(vandq_u8(q1, mF),
                    vandq_u8(vtstq_u8(h1, u1v), m16));
            uint8x16_t hi0 = vaddq_u8(vshrq_n_u8(q0, 4),
                    vandq_u8(vtstq_u8(h0, u2v), m16));
            uint8x16_t hi1 = vaddq_u8(vshrq_n_u8(q1, 4),
                    vandq_u8(vtstq_u8(h1, u2v), m16));
            float32x4_t t1 = dot32u(lo0, lo1, xp);
            float32x4_t t2 = dot32u(hi0, hi1, xp + 32);
            const int g = (i * QK_K + j) / 32;
            float sx1 = xs ? xs[g] : vaddvq_f32(sum32(xp));
            float sx2 = xs ? xs[g + 1] : vaddvq_f32(sum32(xp + 32));
            acc = vfmaq_n_f32(acc, t1, d1);
            acc = vfmaq_n_f32(acc, t2, d2);
            msum += m1 * sx1 + m2 * sx2;
            q += 32; is += 2; xp += 64; u1 <<= 2; u2 <<= 2;
        }
    }
    return vaddvq_f32(acc) - msum;
}
static float dot_q5_K_neon(const block_q5_K *b, const float *x, int n) {
    return dot_q5_K_neon_xs(b, x, NULL, n);
}

static inline int8x16_t q3k_sub16_neon(uint8x16_t qv, uint8x16_t hv, uint8_t m) {
    const uint8x16_t m3 = vdupq_n_u8(3), m4 = vdupq_n_u8(4), mv = vdupq_n_u8(m);
    return vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qv, m3)),
                    vreinterpretq_s8_u8(vandq_u8(vmvnq_u8(vtstq_u8(hv, mv)), m4)));
}

static float dot_q3_K_neon(const block_q3_K *b, const float *x, int n) {
    float32x4_t acc = vdupq_n_f32(0);
    int8_t sc[16];
    for (int i = 0; i < n / QK_K; i++, b++) {
        unpack_q3_K_scales(b->scales, sc);
        float d = f16_to_f32(b->d);
        uint8x16_t h0 = vld1q_u8(b->hmask), h1 = vld1q_u8(b->hmask + 16);
        const uint8_t *q = b->qs;
        const float *xp = x + i * QK_K;
        uint8_t m = 1;
        int is = 0;
        for (int half = 0; half < 2; half++) {
            uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
            uint8x16_t p0[4] = { q0, vshrq_n_u8(q0, 2), vshrq_n_u8(q0, 4), vshrq_n_u8(q0, 6) };
            uint8x16_t p1[4] = { q1, vshrq_n_u8(q1, 2), vshrq_n_u8(q1, 4), vshrq_n_u8(q1, 6) };
            for (int p = 0; p < 4; p++) {
                int8x16_t v0 = q3k_sub16_neon(p0[p], h0, m);
                int8x16_t v1 = q3k_sub16_neon(p1[p], h1, m);
                m <<= 1;
                acc = vfmaq_n_f32(acc, dot16(v0, xp + 32 * p), d * (float)(sc[is++] - 32));
                acc = vfmaq_n_f32(acc, dot16(v1, xp + 32 * p + 16), d * (float)(sc[is++] - 32));
            }
            q += 32;
            xp += 128;
        }
    }
    return vaddvq_f32(acc);
}

static float dot_q6_K_neon(const block_q6_K *b, const float *x, int n) {
    const uint8x16_t mF = vdupq_n_u8(0xF), m3 = vdupq_n_u8(3);
    const int8x16_t m32 = vdupq_n_s8(32);
    float32x4_t acc = vdupq_n_f32(0);   // as dot_q6_K_avx2
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *ql = b->ql, *qh = b->qh;
        const int8_t *sc = b->scales;
        const float *xp = x + i * QK_K;
        for (int half = 0; half < 2; half++) {
            for (int base = 0; base < 32; base += 16) {
                int is = base / 16;
                uint8x16_t l0 = vld1q_u8(ql + base);
                uint8x16_t l1 = vld1q_u8(ql + base + 32);
                uint8x16_t h  = vld1q_u8(qh + base);
                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(l0, mF),
                        vshlq_n_u8(vandq_u8(h, m3), 4))), m32);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(l1, mF),
                        vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4))), m32);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(l0, 4),
                        vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4))), m32);
                int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(l1, 4),
                        vshlq_n_u8(vshrq_n_u8(h, 6), 4))), m32);
                acc = vfmaq_n_f32(acc, dot16(q1, xp + base), d * sc[is]);
                acc = vfmaq_n_f32(acc, dot16(q2, xp + 32 + base), d * sc[2 + is]);
                acc = vfmaq_n_f32(acc, dot16(q3, xp + 64 + base), d * sc[4 + is]);
                acc = vfmaq_n_f32(acc, dot16(q4, xp + 96 + base), d * sc[6 + is]);
            }
            ql += 64; qh += 32; sc += 8; xp += 128;
        }
    }
    return vaddvq_f32(acc);
}

static float dot_iq4_nl_neon(const block_iq4_nl *b, const float *x, int n) {
    const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        uint8x16_t q = vld1q_u8(b[i].qs);
        float32x4_t t = dot32(vqtbl1q_s8(tbl, vandq_u8(q, mF)),
                              vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), x + i * QK);
        acc = vfmaq_n_f32(acc, t, f16_to_f32(b[i].d));
    }
    return vaddvq_f32(acc);
}

static float dot_iq4_xs_neon(const block_iq4_xs *b, const float *x, int n) {
    const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float s = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs;
        const float *xp = x + i * QK_K;
        for (int ib = 0; ib < QK_K / 32; ib++) {
            int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                     (((b->scales_h >> 2 * ib) & 3) << 4);
            uint8x16_t q = vld1q_u8(qs);
            float32x4_t t = dot32(vqtbl1q_s8(tbl, vandq_u8(q, mF)),
                                  vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), xp);
            s += d * (ls - 32) * vaddvq_f32(t);
            qs += 16; xp += 32;
        }
    }
    return s;
}
#endif // RUNNER_NEON

// Plain f32 dot, four accumulator chains. Written out because -fno-fast-math
// forbids the compiler from reassociating `s += w[i] * x[i]` and therefore from
// vectorizing it at all: the parallelism has to be explicit. Used by the F32
// case and by the generic dequantize-then-dot fallback below, where the 256-
// element serial sum -- not the block decode -- was the cost (a Q3_K row spent
// 5610 ns, of which only 1979 was the decode).
static inline float dot_f32_row(const float *w, const float *x, int n) {
#if RUNNER_NEON
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i),      vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4),  vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(w + i + 8),  vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif RUNNER_AVX2
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),      _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8),  _mm256_loadu_ps(x + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), _mm256_loadu_ps(x + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), _mm256_loadu_ps(x + i + 24), a3);
    }
    float s = hsum8(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
#else
    int i = 0;
    float s = 0;
#endif
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}

// ---------------------------------------------------------------------------
// Canonical-order kernels (RUNNER_CANON_KERNELS, the R12.1 experiment).
//
// The ISA-native kernels above are each correct on their own machine, but
// arm64 and x86-64 reduce in different orders (4-lane vs 8-lane chains,
// different horizontal sums), so the same model gives different last bits
// on the two. These kernels fix ONE reduction tree per format and implement
// that tree on every target: eight virtual lanes, lane i accumulating the
// elements congruent to i mod 8 within a 32-wide step with fused
// multiply-adds, then the tree ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)). The
// AVX2 kernels already have this shape (their hsum8 is that tree); the NEON
// versions mirror it with two 4-lane registers per virtual 8-lane vector;
// the scalar fallback mirrors it with fmaf, which is what a target without
// SIMD (riscv64 today) computes. Same tree, same fused operations, same
// bits, on every conforming IEEE-754 target, provided the file is compiled
// with -fno-fast-math -ffp-contract=off (see pmath.h for the libm half).
#ifdef RUNNER_CANON_KERNELS

// R12.1b: the k-quants and Q4_0, in the AVX2 kernels' shapes (the reference,
// as for Q8_0), each lane l of the eight taking the elements congruent to l
// mod 8 within its group:
//   Q4_0  Q8_0's tree with the nibbles less 8: per 32, t = q[l]x[l] then three
//         fmaf over l+8, l+16, l+24; acc[l] = fmaf(d, t, acc[l]).
//   Q4_K  per 64, two 32-weight sub-blocks: t1[l], t2[l] each four fmaf from
//         +0 over l, l+8, l+16, l+24 of its sub-block; acc[l] = fmaf(d*sc1,
//         t1[l], acc[l]) then fmaf(d*sc2, t2[l], ...). The min term apart: the
//         sub-block's sum sx = tree8 of s[l] = (+0 + (x[l]+x[l+8])) +
//         (x[l+16]+x[l+24]), and msum += (dmin*mn1)*sx1 + (dmin*mn2)*sx2.
//         The dot is tree8(acc) - msum.
//   Q5_K  Q4_K with the fifth bit (16 added where qh's bit is set).
//   Q6_K  per 16 weights, a[l] = q[l]x[l] then fmaf over l+8; per 128-weight
//         half, two 16-steps of four such sums, scaled into acc[l] in order by
//         d*sc[is], d*sc[2+is], d*sc[4+is], d*sc[6+is].
// Then tree8 below. Each mirror keeps its AVX2 kernel's zero starts (an fmaf
// onto +0, or a product): they differ only in the sign of an exactly zero lane
// sum, which the +0 accumulators then absorb, but the mirrors' lanes are meant
// to hold the kernel's own values, not merely end on its result.

// ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)), spelled out so no compiler or ISA
// picks another association
static inline float __attribute__((unused)) canon_tree8(const float l[8]) {
    float c0 = l[0] + l[4], c1 = l[1] + l[5], c2 = l[2] + l[6], c3 = l[3] + l[7];
    float d0 = c0 + c2, d1 = c1 + c3;
    return d0 + d1;
}

#if RUNNER_AVX2
// the native AVX2 kernels are the reference shape: mul, three fmadd, fmadd by
// the block scale into an 8-lane accumulator, hsum8 (which is canon_tree8)
static float canon_dot_q8_0(const block_q8_0 *b, const float *x, int n) { return dot_q8_0_avx2(b, x, n); }
static float canon_dot_f16(const f16_t *w, const float *x, int n)        { return dot_f16_avx2(w, x, n); }
static float canon_dot_f32(const float *w, const float *x, int n)        { return dot_f32_row(w, x, n); }
static float canon_dot_q4_0(const block_q4_0 *b, const float *x, int n) { return dot_q4_0_avx2(b, x, n); }
static float canon_dot_q4_K(const block_q4_K *b, const float *x, int n) { return dot_q4_K_avx2(b, x, n); }
static float canon_dot_q5_K(const block_q5_K *b, const float *x, int n) { return dot_q5_K_avx2(b, x, n); }
static float canon_dot_q6_K(const block_q6_K *b, const float *x, int n) { return dot_q6_K_avx2(b, x, n); }
#elif RUNNER_NEON
// lanes 0..3 in A, lanes 4..7 in B; c = A + B then (c0+c2)+(c1+c3) is hsum8's tree
static inline float canon_hsum8_neon(float32x4_t A, float32x4_t B) {
    float32x4_t c = vaddq_f32(A, B);
    float c0 = vgetq_lane_f32(c, 0), c1 = vgetq_lane_f32(c, 1);
    float c2 = vgetq_lane_f32(c, 2), c3 = vgetq_lane_f32(c, 3);
    float d0 = c0 + c2, d1 = c1 + c3;
    return d0 + d1;
}
static float canon_dot_q8_0(const block_q8_0 *b, const float *x, int n) {
    float32x4_t accA = vdupq_n_f32(0), accB = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        float32x4_t fa[4], fb[4];
        i8_to_f32x4(vld1q_s8(b[i].qs), fa);       // elements 0..15
        i8_to_f32x4(vld1q_s8(b[i].qs + 16), fb);  // elements 16..31
        const float *xp = x + i * QK;
        // virtual lane i (<8) takes elements i, 8+i, 16+i, 24+i in that order
        float32x4_t tA = vmulq_f32(fa[0], vld1q_f32(xp));           // 0..3
        float32x4_t tB = vmulq_f32(fa[1], vld1q_f32(xp + 4));       // 4..7
        tA = vfmaq_f32(tA, fa[2], vld1q_f32(xp + 8));               // 8..11
        tB = vfmaq_f32(tB, fa[3], vld1q_f32(xp + 12));              // 12..15
        tA = vfmaq_f32(tA, fb[0], vld1q_f32(xp + 16));              // 16..19
        tB = vfmaq_f32(tB, fb[1], vld1q_f32(xp + 20));              // 20..23
        tA = vfmaq_f32(tA, fb[2], vld1q_f32(xp + 24));              // 24..27
        tB = vfmaq_f32(tB, fb[3], vld1q_f32(xp + 28));              // 28..31
        float d = f16_to_f32(b[i].d);
        accA = vfmaq_n_f32(accA, tA, d);
        accB = vfmaq_n_f32(accB, tB, d);
    }
    return canon_hsum8_neon(accA, accB);
}
static float canon_dot_f16(const f16_t *w, const float *x, int n) {
    // AVX2 shape: a0 <- elements i..i+7, a1 <- i+8..i+15, hsum8(a0 + a1)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);   // a0 lanes 0..3, 4..7
    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);   // a1 lanes 0..3, 4..7
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x8_t h0 = vld1q_u16(w + i), h1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0))),  vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0))), vld1q_f32(x + i + 4));
        b0 = vfmaq_f32(b0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1))),  vld1q_f32(x + i + 8));
        b1 = vfmaq_f32(b1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1))), vld1q_f32(x + i + 12));
    }
    float s = canon_hsum8_neon(vaddq_f32(a0, b0), vaddq_f32(a1, b1));
    for (; i < n; i++) s += f16_to_f32(w[i]) * x[i];
    return s;
}
static float canon_dot_f32(const float *w, const float *x, int n) {
    // AVX2 shape: four 8-lane accumulators over 32-element steps,
    // hsum8((a0 + a1) + (a2 + a3))
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);
    float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i),      vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4),  vld1q_f32(x + i + 4));
        b0 = vfmaq_f32(b0, vld1q_f32(w + i + 8),  vld1q_f32(x + i + 8));
        b1 = vfmaq_f32(b1, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
        c0 = vfmaq_f32(c0, vld1q_f32(w + i + 16), vld1q_f32(x + i + 16));
        c1 = vfmaq_f32(c1, vld1q_f32(w + i + 20), vld1q_f32(x + i + 20));
        d0 = vfmaq_f32(d0, vld1q_f32(w + i + 24), vld1q_f32(x + i + 24));
        d1 = vfmaq_f32(d1, vld1q_f32(w + i + 28), vld1q_f32(x + i + 28));
    }
    float s = canon_hsum8_neon(vaddq_f32(vaddq_f32(a0, b0), vaddq_f32(c0, d0)),
                               vaddq_f32(vaddq_f32(a1, b1), vaddq_f32(c1, d1)));
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}
// nibbles and 6-bit values widened to the virtual lanes: f[0], f[1] are
// elements 0..7 (lanes 0..3, 4..7), f[2], f[3] elements 8..15
static float canon_dot_q4_0(const block_q4_0 *b, const float *x, int n) {
    const uint8x16_t mF = vdupq_n_u8(0xF);
    const int8x16_t m8 = vdupq_n_s8(8);
    float32x4_t accA = vdupq_n_f32(0), accB = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        uint8x16_t q = vld1q_u8(b[i].qs);
        float32x4_t fl[4], fh[4];
        i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mF)), m8), fl);   // elements 0..15
        i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), m8), fh);  // elements 16..31
        const float *xp = x + i * QK;
        float32x4_t tA = vmulq_f32(fl[0], vld1q_f32(xp));
        float32x4_t tB = vmulq_f32(fl[1], vld1q_f32(xp + 4));
        tA = vfmaq_f32(tA, fl[2], vld1q_f32(xp + 8));
        tB = vfmaq_f32(tB, fl[3], vld1q_f32(xp + 12));
        tA = vfmaq_f32(tA, fh[0], vld1q_f32(xp + 16));
        tB = vfmaq_f32(tB, fh[1], vld1q_f32(xp + 20));
        tA = vfmaq_f32(tA, fh[2], vld1q_f32(xp + 24));
        tB = vfmaq_f32(tB, fh[3], vld1q_f32(xp + 28));
        float d = f16_to_f32(b[i].d);
        accA = vfmaq_n_f32(accA, tA, d);
        accB = vfmaq_n_f32(accB, tB, d);
    }
    return canon_hsum8_neon(accA, accB);
}
// Q4_K and Q5_K share the shape; hb adds the fifth bit (Q5_K) or nothing
static float canon_dot_k4_neon(const uint8_t *qs0, const uint8_t *qh0, int sblk, const float *x, int n,
                               const void *b0, int is_q5) {
    const uint8x16_t mF = vdupq_n_u8(0xF), m16 = vdupq_n_u8(16);
    float32x4_t accA = vdupq_n_f32(0), accB = vdupq_n_f32(0);
    float msum = 0;
    for (int i = 0; i < n / QK_K; i++) {
        const uint8_t *blk = (const uint8_t *)b0 + (size_t)i * (size_t)sblk;
        float d = f16_to_f32(*(const f16_t *)blk), dmin = f16_to_f32(*(const f16_t *)(blk + 2));
        const uint8_t *scales = blk + 4;
        const uint8_t *q = qs0 + (size_t)i * (size_t)sblk;
        const uint8_t *qh = is_q5 ? qh0 + (size_t)i * (size_t)sblk : NULL;
        const float *xp = x + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            float32x4_t t1A = vdupq_n_f32(0), t1B = vdupq_n_f32(0), t2A = vdupq_n_f32(0), t2B = vdupq_n_f32(0);
            float32x4_t s1A = vdupq_n_f32(0), s1B = vdupq_n_f32(0), s2A = vdupq_n_f32(0), s2B = vdupq_n_f32(0);
            for (int l = 0; l < 32; l += 16) {
                uint8x16_t qv = vld1q_u8(q + l);
                uint8x16_t lo = vandq_u8(qv, mF), hi = vshrq_n_u8(qv, 4);
                if (qh) {
                    uint8x16_t hv = vld1q_u8(qh + l);
                    lo = vaddq_u8(lo, vandq_u8(vceqq_u8(vandq_u8(hv, vdupq_n_u8(u1)), vdupq_n_u8(u1)), m16));
                    hi = vaddq_u8(hi, vandq_u8(vceqq_u8(vandq_u8(hv, vdupq_n_u8(u2)), vdupq_n_u8(u2)), m16));
                }
                float32x4_t fl[4], fh[4];
                i8_to_f32x4(vreinterpretq_s8_u8(lo), fl);
                i8_to_f32x4(vreinterpretq_s8_u8(hi), fh);
                float32x4_t x0A = vld1q_f32(xp + l),          x0B = vld1q_f32(xp + l + 4);
                float32x4_t x1A = vld1q_f32(xp + l + 8),      x1B = vld1q_f32(xp + l + 12);
                float32x4_t x2A = vld1q_f32(xp + 32 + l),     x2B = vld1q_f32(xp + 32 + l + 4);
                float32x4_t x3A = vld1q_f32(xp + 32 + l + 8), x3B = vld1q_f32(xp + 32 + l + 12);
                t1A = vfmaq_f32(t1A, fl[0], x0A); t1B = vfmaq_f32(t1B, fl[1], x0B);
                t1A = vfmaq_f32(t1A, fl[2], x1A); t1B = vfmaq_f32(t1B, fl[3], x1B);
                t2A = vfmaq_f32(t2A, fh[0], x2A); t2B = vfmaq_f32(t2B, fh[1], x2B);
                t2A = vfmaq_f32(t2A, fh[2], x3A); t2B = vfmaq_f32(t2B, fh[3], x3B);
                s1A = vaddq_f32(s1A, vaddq_f32(x0A, x1A)); s1B = vaddq_f32(s1B, vaddq_f32(x0B, x1B));
                s2A = vaddq_f32(s2A, vaddq_f32(x2A, x3A)); s2B = vaddq_f32(s2B, vaddq_f32(x2B, x3B));
            }
            float sx1 = canon_hsum8_neon(s1A, s1B), sx2 = canon_hsum8_neon(s2A, s2B);
            accA = vfmaq_n_f32(accA, t1A, d1); accB = vfmaq_n_f32(accB, t1B, d1);
            accA = vfmaq_n_f32(accA, t2A, d2); accB = vfmaq_n_f32(accB, t2B, d2);
            msum += m1 * sx1 + m2 * sx2;
            q += 32; is += 2; xp += 64; u1 <<= 2; u2 <<= 2;
        }
    }
    return canon_hsum8_neon(accA, accB) - msum;
}
static float canon_dot_q4_K(const block_q4_K *b, const float *x, int n) {
    return canon_dot_k4_neon(b->qs, NULL, (int)sizeof(block_q4_K), x, n, b, 0);
}
static float canon_dot_q5_K(const block_q5_K *b, const float *x, int n) {
    return canon_dot_k4_neon(b->qs, b->qh, (int)sizeof(block_q5_K), x, n, b, 1);
}
static float canon_dot_q6_K(const block_q6_K *b, const float *x, int n) {
    const uint8x16_t mF = vdupq_n_u8(0xF), m3 = vdupq_n_u8(3);
    const int8x16_t m32 = vdupq_n_s8(32);
    float32x4_t accA = vdupq_n_f32(0), accB = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *ql = b->ql, *qh = b->qh;
        const int8_t *sc = b->scales;
        const float *xp = x + i * QK_K;
        for (int half = 0; half < 2; half++) {
            for (int base = 0; base < 32; base += 16) {
                int is = base / 16;
                uint8x16_t l0 = vld1q_u8(ql + base), l1 = vld1q_u8(ql + base + 32), h = vld1q_u8(qh + base);
                int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, mF),
                                   vshlq_n_u8(vandq_u8(h, m3), 4))), m32);
                int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, mF),
                                   vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4))), m32);
                int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4),
                                   vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4))), m32);
                int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4),
                                   vshlq_n_u8(vshrq_n_u8(h, 6), 4))), m32);
                float32x4_t f[4][4];
                i8_to_f32x4(q1, f[0]); i8_to_f32x4(q2, f[1]); i8_to_f32x4(q3, f[2]); i8_to_f32x4(q4, f[3]);
                for (int k = 0; k < 4; k++) {
                    const float *xk = xp + 32 * k + base;
                    float32x4_t aA = vmulq_f32(f[k][0], vld1q_f32(xk));
                    float32x4_t aB = vmulq_f32(f[k][1], vld1q_f32(xk + 4));
                    aA = vfmaq_f32(aA, f[k][2], vld1q_f32(xk + 8));
                    aB = vfmaq_f32(aB, f[k][3], vld1q_f32(xk + 12));
                    float ds = d * sc[2 * k + is];
                    accA = vfmaq_n_f32(accA, aA, ds);
                    accB = vfmaq_n_f32(accB, aB, ds);
                }
            }
            ql += 64; qh += 32; sc += 8; xp += 128;
        }
    }
    return canon_hsum8_neon(accA, accB);
}
#else
// no SIMD (riscv64, or RUNNER_NO_SIMD): the same eight-lane tree with fmaf
static float canon_dot_q8_0(const block_q8_0 *b, const float *x, int n) {
    float acc[8] = {0};
    for (int i = 0; i < n / QK; i++) {
        const int8_t *q = b[i].qs;
        const float *xp = x + i * QK;
        float d = f16_to_f32(b[i].d);
        for (int l = 0; l < 8; l++) {
            float t = (float)q[l] * xp[l];
            t = fmaf((float)q[8 + l],  xp[8 + l],  t);
            t = fmaf((float)q[16 + l], xp[16 + l], t);
            t = fmaf((float)q[24 + l], xp[24 + l], t);
            acc[l] = fmaf(d, t, acc[l]);
        }
    }
    return canon_tree8(acc);
}
static float canon_dot_f16(const f16_t *w, const float *x, int n) {
    float a[8] = {0}, b8[8] = {0};
    int i = 0;
    for (; i + 16 <= n; i += 16)
        for (int l = 0; l < 8; l++) {
            a[l]  = fmaf(f16_to_f32(w[i + l]),     x[i + l],     a[l]);
            b8[l] = fmaf(f16_to_f32(w[i + 8 + l]), x[i + 8 + l], b8[l]);
        }
    float v[8];
    for (int l = 0; l < 8; l++) v[l] = a[l] + b8[l];
    float s = canon_tree8(v);
    for (; i < n; i++) s += f16_to_f32(w[i]) * x[i];
    return s;
}
static float canon_dot_f32(const float *w, const float *x, int n) {
    float a[8] = {0}, b8[8] = {0}, c[8] = {0}, d[8] = {0};
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int l = 0; l < 8; l++) {
            a[l]  = fmaf(w[i + l],      x[i + l],      a[l]);
            b8[l] = fmaf(w[i + 8 + l],  x[i + 8 + l],  b8[l]);
            c[l]  = fmaf(w[i + 16 + l], x[i + 16 + l], c[l]);
            d[l]  = fmaf(w[i + 24 + l], x[i + 24 + l], d[l]);
        }
    float v[8];
    for (int l = 0; l < 8; l++) { float ab = a[l] + b8[l], cd = c[l] + d[l]; v[l] = ab + cd; }
    float s = canon_tree8(v);
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}
static float canon_dot_q4_0(const block_q4_0 *b, const float *x, int n) {
    float acc[8] = {0};
    for (int i = 0; i < n / QK; i++) {
        const uint8_t *q = b[i].qs;
        const float *xp = x + i * QK;
        float d = f16_to_f32(b[i].d);
        for (int l = 0; l < 8; l++) {
            // element j < 16 is the low nibble of qs[j], j >= 16 the high one of qs[j - 16]
            float t = (float)((q[l] & 0xF) - 8) * xp[l];
            t = fmaf((float)((q[8 + l] & 0xF) - 8), xp[8 + l],  t);
            t = fmaf((float)((q[l] >> 4) - 8),      xp[16 + l], t);
            t = fmaf((float)((q[8 + l] >> 4) - 8),  xp[24 + l], t);
            acc[l] = fmaf(d, t, acc[l]);
        }
    }
    return canon_tree8(acc);
}
// Q4_K and Q5_K: qh NULL for Q4_K
static float canon_dot_k4_scalar(const uint8_t *blk0, size_t sblk, size_t qs_off, size_t qh_off, int is_q5,
                                 const float *x, int n) {
    float acc[8] = {0}, msum = 0;
    for (int i = 0; i < n / QK_K; i++) {
        const uint8_t *blk = blk0 + (size_t)i * sblk;
        float d = f16_to_f32(*(const f16_t *)blk), dmin = f16_to_f32(*(const f16_t *)(blk + 2));
        const uint8_t *scales = blk + 4, *q = blk + qs_off, *qh = is_q5 ? blk + qh_off : NULL;
        const float *xp = x + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            float t1[8], t2[8], s1[8], s2[8];
            for (int l = 0; l < 8; l++) {
                t1[l] = t2[l] = s1[l] = s2[l] = 0.0f;
                for (int k = 0; k < 4; k++) {   // elements l, l+8, l+16, l+24 of each sub-block
                    int p = 8 * k + l;
                    int lo = q[p] & 0xF, hi = q[p] >> 4;
                    if (qh) { lo += (qh[p] & u1) ? 16 : 0; hi += (qh[p] & u2) ? 16 : 0; }
                    t1[l] = fmaf((float)lo, xp[p], t1[l]);
                    t2[l] = fmaf((float)hi, xp[32 + p], t2[l]);
                }
                s1[l] = s1[l] + (xp[l] + xp[8 + l]);
                s1[l] = s1[l] + (xp[16 + l] + xp[24 + l]);
                s2[l] = s2[l] + (xp[32 + l] + xp[40 + l]);
                s2[l] = s2[l] + (xp[48 + l] + xp[56 + l]);
            }
            float sx1 = canon_tree8(s1), sx2 = canon_tree8(s2);
            for (int l = 0; l < 8; l++) acc[l] = fmaf(d1, t1[l], acc[l]);
            for (int l = 0; l < 8; l++) acc[l] = fmaf(d2, t2[l], acc[l]);
            msum += m1 * sx1 + m2 * sx2;
            q += 32; is += 2; xp += 64; u1 <<= 2; u2 <<= 2;
        }
    }
    return canon_tree8(acc) - msum;
}
static float canon_dot_q4_K(const block_q4_K *b, const float *x, int n) {
    return canon_dot_k4_scalar((const uint8_t *)b, sizeof(block_q4_K),
                               (size_t)((const uint8_t *)b->qs - (const uint8_t *)b), 0, 0, x, n);
}
static float canon_dot_q5_K(const block_q5_K *b, const float *x, int n) {
    return canon_dot_k4_scalar((const uint8_t *)b, sizeof(block_q5_K),
                               (size_t)((const uint8_t *)b->qs - (const uint8_t *)b),
                               (size_t)((const uint8_t *)b->qh - (const uint8_t *)b), 1, x, n);
}
static float canon_dot_q6_K(const block_q6_K *b, const float *x, int n) {
    float acc[8] = {0};
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *ql = b->ql, *qh = b->qh;
        const int8_t *sc = b->scales;
        const float *xp = x + i * QK_K;
        for (int half = 0; half < 2; half++) {
            for (int base = 0; base < 32; base += 16) {
                int is = base / 16;
                for (int k = 0; k < 4; k++) {   // the four 32-apart quarters of the half
                    float a[8];
                    for (int l = 0; l < 8; l++) {
                        float v[2];
                        for (int e = 0; e < 2; e++) {
                            int p = base + 8 * e + l;
                            int lq = (k & 1) ? ql[p + 32] : ql[p];
                            int nib = (k < 2) ? (lq & 0xF) : (lq >> 4);
                            int hb = (qh[p] >> (2 * k)) & 3;
                            v[e] = (float)((nib | (hb << 4)) - 32);
                        }
                        a[l] = v[0] * xp[32 * k + base + l];
                        a[l] = fmaf(v[1], xp[32 * k + base + 8 + l], a[l]);
                    }
                    float ds = d * sc[2 * k + is];
                    for (int l = 0; l < 8; l++) acc[l] = fmaf(ds, a[l], acc[l]);
                }
            }
            ql += 64; qh += 32; sc += 8; xp += 128;
        }
    }
    return canon_tree8(acc);
}
#endif
#endif // RUNNER_CANON_KERNELS

// C3.4: the Q4_K/Q5_K dots subtract dmin * mn * sum(x) for every 32-element
// group, and that sum does not depend on the row. A decode matvec computes
// the n / 32 sums once (vec_dot_xsums, in the order the active kernel sums
// them) and every row's dot takes them (vec_dot_xs), byte-equal to vec_dot
// because the same float enters the same expression; only the repeated
// additions go. Measured on the arm64 kernel as about a quarter of its
// instructions. The canonical-order build keeps its own kernels.
bool vec_dot_canon_build(void) {
#ifdef RUNNER_CANON_KERNELS
    return true;
#else
    return false;
#endif
}
// the types vec_dot sends to a canon_dot_* kernel below, and no others
bool vec_dot_canonical(int type) {
#ifdef RUNNER_CANON_KERNELS
    return type == T_F32 || type == T_F16 || type == T_Q8_0 || type == T_Q4_0 ||
           type == T_Q4_K || type == T_Q5_K || type == T_Q6_K;
#else
    (void)type;
    return false;
#endif
}

bool vec_dot_xs_ok(int type) {
#if !defined(RUNNER_CANON_KERNELS) && (RUNNER_AVX2 || RUNNER_NEON)
    return type == T_Q4_K || type == T_Q5_K;
#else
    (void)type;
    return false;
#endif
}

bool vec_dot_simd(int type) {
#if RUNNER_AVX2 || RUNNER_NEON
    // the types whose vec_dot takes a dot_*_avx2 / dot_*_neon kernel (quants.c's vec_dot switch); NVFP4 is scalar
    switch (type) {
        case T_F32: case T_F16: case T_BF16: case T_Q8_0: return true;
#if RUNNER_AVX2 || RUNNER_NEON
        case T_NVFP4: return true;
#endif
        default: return false;
    }
#else
    (void)type;
    return false;
#endif
}

void vec_dot_xsums(const float *x, int n, float *xs) {
#if !defined(RUNNER_CANON_KERNELS) && RUNNER_AVX2
    for (int g = 0; g < n / 32; g++) {
        const float *xp = x + (size_t)g * 32;
        __m256 s1 = _mm256_setzero_ps();
        for (int l = 0; l < 32; l += 16)
            s1 = _mm256_add_ps(s1, _mm256_add_ps(_mm256_loadu_ps(xp + l),
                                                  _mm256_loadu_ps(xp + l + 8)));
        xs[g] = hsum8(s1);
    }
#elif !defined(RUNNER_CANON_KERNELS) && RUNNER_NEON
    for (int g = 0; g < n / 32; g++) xs[g] = vaddvq_f32(sum32(x + (size_t)g * 32));
#else
    (void)x; (void)n; (void)xs;
#endif
}

float vec_dot_xs(int type, const void *row, const float *x, const float *xs, int n) {
#if !defined(RUNNER_CANON_KERNELS) && RUNNER_AVX2
    if (type == T_Q4_K) return dot_q4_K_avx2_xs(row, x, xs, n);
    if (type == T_Q5_K) return dot_q5_K_avx2_xs(row, x, xs, n);
#elif !defined(RUNNER_CANON_KERNELS) && RUNNER_NEON
    if (type == T_Q4_K) return dot_q4_K_neon_xs(row, x, xs, n);
    if (type == T_Q5_K) return dot_q5_K_neon_xs(row, x, xs, n);
#endif
    (void)xs;
    return vec_dot(type, row, x, n);
}

#if RUNNER_AVX2 && defined(__AVX512F__)
static inline float hsum16(__m512 v) {
    const __m512 hi = _mm512_shuffle_f32x4(v, v, 0xEE);
    return hsum8(_mm256_add_ps(_mm512_castps512_ps256(v), _mm512_castps512_ps256(hi)));
}

// Tier B AVX-512 single+multi twins (NVFP4, BF16, Q8_0): each pair shares one 16-lane kernel so vec_dot and
// vec_dot_multi remain bit-identical across column counts.
static inline __attribute__((always_inline)) void dot_nvfp4_avx512_multi(const block_nvfp4 *b, const float *const *xs,
                                 int nc, int n, float *out) {
    const __m128i mF = _mm_set1_epi8(0xF);
    const __m512 tbl = _mm512_loadu_ps(kvalues_mxfp4);
    __m512 acc0[VEC_DOT_MULTI_MAX], acc1[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { acc0[c] = _mm512_setzero_ps(); acc1[c] = _mm512_setzero_ps(); }
    for (int i = 0; i < n / QK_NVFP4; i++) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *)b[i].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *)(b[i].qs + 16));
        const __m128i lo0 = _mm_and_si128(q0, mF), hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), mF);
        const __m128i lo1 = _mm_and_si128(q1, mF), hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), mF);
        const __m512 w0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(lo0, hi0)), tbl),
                                        _mm512_set1_ps(g_ue4m3[b[i].d[0]]));
        const __m512 w1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi64(lo0, hi0)), tbl),
                                        _mm512_set1_ps(g_ue4m3[b[i].d[1]]));
        const __m512 w2 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(lo1, hi1)), tbl),
                                        _mm512_set1_ps(g_ue4m3[b[i].d[2]]));
        const __m512 w3 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi64(lo1, hi1)), tbl),
                                        _mm512_set1_ps(g_ue4m3[b[i].d[3]]));
        const int xo = i * QK_NVFP4;
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + xo;
            acc0[c] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp),      acc0[c]);
            acc1[c] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc1[c]);
            acc0[c] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xp + 32), acc0[c]);
            acc1[c] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 48), acc1[c]);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum16(_mm512_add_ps(acc0[c], acc1[c]));
}
static float dot_nvfp4_avx512(const block_nvfp4 *b, const float *x, int n) {
    float s = 0.0f;
    dot_nvfp4_avx512_multi(b, &x, 1, n, &s);
    return s;
}

static inline __attribute__((always_inline)) void dot_bf16_avx512_multi(const uint16_t *w, const float *const *xs,
                                int nc, int n, float *out) {
    __m512 a0[VEC_DOT_MULTI_MAX], a1[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { a0[c] = _mm512_setzero_ps(); a1[c] = _mm512_setzero_ps(); }
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + i))), 16));
        const __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + i + 16))), 16));
        for (int c = 0; c < nc; c++) {
            a0[c] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xs[c] + i),      a0[c]);
            a1[c] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xs[c] + i + 16), a1[c]);
        }
    }
    if (i + 16 <= n) {
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + i))), 16));
        for (int c = 0; c < nc; c++) a0[c] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xs[c] + i), a0[c]);
        i += 16;
    }
    for (int c = 0; c < nc; c++) {
        float s = hsum16(_mm512_add_ps(a0[c], a1[c]));
        out[c] = bf16_dot_tail(s, w, xs[c], i, n);
    }
}
static float dot_bf16_avx512(const uint16_t *w, const float *x, int n) {
    float s = 0.0f;
    dot_bf16_avx512_multi(w, &x, 1, n, &s);
    return s;
}

static inline __attribute__((always_inline)) void dot_q8_0_avx512_multi(const block_q8_0 *b, const float *const *xs,
                                int nc, int n, float *out) {
    __m512 a0[VEC_DOT_MULTI_MAX], a1[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { a0[c] = _mm512_setzero_ps(); a1[c] = _mm512_setzero_ps(); }
    for (int i = 0; i < n / QK; i++) {
        const __m512 vd = _mm512_set1_ps(f16_to_f32(b[i].d));
        const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)b[i].qs))), vd);
        const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b[i].qs + 16)))), vd);
        const int off = i * QK;
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + off;
            a0[c] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp),      a0[c]);
            a1[c] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), a1[c]);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum16(_mm512_add_ps(a0[c], a1[c]));
}
static float dot_q8_0_avx512(const block_q8_0 *b, const float *x, int n) {
    float s = 0.0f;
    dot_q8_0_avx512_multi(b, &x, 1, n, &s);
    return s;
}
#endif

float vec_dot(int type, const void *row, const float *x, int n) {
#ifdef RUNNER_CANON_KERNELS
    if (type == T_F32)  return canon_dot_f32(row, x, n);
    if (type == T_F16)  return canon_dot_f16(row, x, n);
    if (type == T_Q8_0) return canon_dot_q8_0(row, x, n);
    if (type == T_Q4_0) return canon_dot_q4_0(row, x, n);
    if (type == T_Q4_K) return canon_dot_q4_K(row, x, n);
    if (type == T_Q5_K) return canon_dot_q5_K(row, x, n);
    if (type == T_Q6_K) return canon_dot_q6_K(row, x, n);
#endif
    switch (type) {
        case T_F32:
            return dot_f32_row(row, x, n);
        case T_F16: {
            const f16_t *w = row;
#if RUNNER_AVX2
            return dot_f16_avx2(w, x, n);
#elif RUNNER_NEON_F16
            return dot_f16_neon(w, x, n);
#else
            float s = 0;
            for (int i = 0; i < n; i++) s += f16_to_f32(w[i]) * x[i];
            return s;
#endif
        }
        case T_BF16: {
            const uint16_t *w = row;
#if RUNNER_AVX2
#if defined(__AVX512F__)
            return dot_bf16_avx512(w, x, n);
#else
            return dot_bf16_avx2(w, x, n);
#endif
#elif RUNNER_NEON
            return dot_bf16_neon(w, x, n);
#endif
            return bf16_dot_tail(0.0f, w, x, 0, n);
        }
        case T_Q8_0: {
#if RUNNER_AVX2
#if defined(__AVX512F__)
            return dot_q8_0_avx512(row, x, n);
#else
            return dot_q8_0_avx2(row, x, n);
#endif
#elif RUNNER_NEON
            return dot_q8_0_neon(row, x, n);
#endif
            const block_q8_0 *b = row;
            float s = 0;
            for (int i = 0; i < n / QK; i++) {
                const int8_t *q = b[i].qs;
                const float *xp = x + i * QK;
                float t = 0;
                for (int j = 0; j < QK; j++) t += q[j] * xp[j];
                s += f16_to_f32(b[i].d) * t;
            }
            return s;
        }
        case T_Q4_0: {
#if RUNNER_AVX2
            return dot_q4_0_avx2(row, x, n);
#elif RUNNER_NEON
            return dot_q4_0_neon(row, x, n);
#endif
            const block_q4_0 *b = row;
            float s = 0;
            for (int i = 0; i < n / QK; i++) {
                const uint8_t *q = b[i].qs;
                const float *xp = x + i * QK;
                float t = 0;
                for (int j = 0; j < 16; j++)
                    t += ((q[j] & 0xF) - 8) * xp[j] + ((q[j] >> 4) - 8) * xp[j + 16];
                s += f16_to_f32(b[i].d) * t;
            }
            return s;
        }
        case T_Q4_K: {
#if RUNNER_AVX2
            return dot_q4_K_avx2(row, x, n);
#elif RUNNER_NEON
            return dot_q4_K_neon(row, x, n);
#endif
            const block_q4_K *b = row;
            float s = 0;
            for (int i = 0; i < n / QK_K; i++, b++) {
                float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
                const uint8_t *q = b->qs;
                const float *xp = x + i * QK_K;
                int is = 0;
                for (int j = 0; j < QK_K; j += 64) {
                    uint8_t sc, mn;
                    get_scale_min_k4(is + 0, b->scales, &sc, &mn);
                    float d1 = d * sc, m1 = dmin * mn;
                    get_scale_min_k4(is + 1, b->scales, &sc, &mn);
                    float d2 = d * sc, m2 = dmin * mn;
                    float t1 = 0, t2 = 0, sx1 = 0, sx2 = 0;
                    for (int l = 0; l < 32; l++) {
                        t1 += (q[l] & 0xF) * xp[l];      sx1 += xp[l];
                        t2 += (q[l] >> 4)  * xp[l + 32]; sx2 += xp[l + 32];
                    }
                    s += d1 * t1 - m1 * sx1 + d2 * t2 - m2 * sx2;
                    q += 32; is += 2; xp += 64;
                }
            }
            return s;
        }
#if RUNNER_AVX2
        case T_Q3_K:
            return dot_q3_K_avx2(row, x, n);
        case T_Q5_K:
            return dot_q5_K_avx2(row, x, n);
        case T_IQ4_NL:
            return dot_iq4_nl_avx2(row, x, n);
        case T_IQ4_XS:
            return dot_iq4_xs_avx2(row, x, n);
#elif RUNNER_NEON
        case T_Q3_K:
            return dot_q3_K_neon(row, x, n);
        case T_Q5_K:
            return dot_q5_K_neon(row, x, n);
        case T_IQ4_NL:
            return dot_iq4_nl_neon(row, x, n);
        case T_IQ4_XS:
            return dot_iq4_xs_neon(row, x, n);
#endif
#if RUNNER_AVX2
        case T_Q2_0:
            return dot_q2_0_avx2(row, x, n);
        case T_IQ3_XXS:
            return dot_iq3_xxs_avx2(row, x, n);
        case T_IQ3_S:
            return dot_iq3_s_avx2(row, x, n);
#elif RUNNER_NEON
        case T_Q2_0:
            return dot_q2_0_neon(row, x, n);
        case T_IQ3_XXS:
            return dot_iq3_xxs_neon(row, x, n);
        case T_IQ3_S:
            return dot_iq3_s_neon(row, x, n);
#endif
        case T_MXFP4: {
#if RUNNER_AVX2
            return dot_mxfp4_avx2(row, x, n);
#elif RUNNER_NEON
            return dot_mxfp4_neon(row, x, n);
#endif
            const block_mxfp4 *b = row;
            float s = 0;
            for (int i = 0; i < n / QK; i++) {
                const uint8_t *q = b[i].qs;
                const float *xp = x + i * QK;
                float t = 0;
                for (int j = 0; j < 16; j++)
                    t += kvalues_mxfp4[q[j] & 0xF] * xp[j]
                       + kvalues_mxfp4[q[j] >> 4]  * xp[j + 16];
                s += g_e8m0[b[i].e] * t;
            }
            return s;
        }
        case T_NVFP4: {
#if RUNNER_AVX2
#if defined(__AVX512F__)
            return dot_nvfp4_avx512(row, x, n);
#else
            return dot_nvfp4_avx2(row, x, n);
#endif
#elif RUNNER_NEON
            return dot_nvfp4_neon(row, x, n);
#endif
            // the scalar loop, off AVX2 and NEON
            const block_nvfp4 *b = row;
            float s = 0;
            for (int i = 0; i < n / QK_NVFP4; i++) {
                for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; sub++) {
                    const uint8_t *q = b[i].qs + sub * (QK_NVFP4_SUB / 2);
                    const float *xp = x + i * QK_NVFP4 + sub * QK_NVFP4_SUB;
                    float t = 0;
                    for (int j = 0; j < QK_NVFP4_SUB / 2; j++)
                        t += kvalues_mxfp4[q[j] & 0xF] * xp[j]
                           + kvalues_mxfp4[q[j] >> 4]  * xp[j + 8];
                    s += ue4m3_to_fp32(b[i].d[sub]) * t;
                }
            }
            return s;
        }
        case T_Q6_K: {
#if RUNNER_AVX2
            return dot_q6_K_avx2(row, x, n);
#elif RUNNER_NEON
            return dot_q6_K_neon(row, x, n);
#endif
            const block_q6_K *b = row;
            float s = 0;
            for (int i = 0; i < n / QK_K; i++, b++) {
                float d = f16_to_f32(b->d);
                const uint8_t *ql = b->ql, *qh = b->qh;
                const int8_t *sc = b->scales;
                const float *xp = x + i * QK_K;
                for (int half = 0; half < 2; half++) {
                    float t[8] = {0};
                    for (int l = 0; l < 32; l++) {
                        int is = (l / 16) & 1;
                        int q1 = (int)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        t[is * 4 + 0] += q1 * xp[l];
                        t[is * 4 + 1] += q2 * xp[l + 32];
                        t[is * 4 + 2] += q3 * xp[l + 64];
                        t[is * 4 + 3] += q4 * xp[l + 96];
                    }
                    s += d * (sc[0] * t[0] + sc[2] * t[1] + sc[4] * t[2] + sc[6] * t[3] +
                              sc[1] * t[4] + sc[3] * t[5] + sc[5] * t[6] + sc[7] * t[7]);
                    ql += 64; qh += 32; sc += 8; xp += 128;
                }
            }
            return s;
        }
        default: {
            // generic: dequantize block by block
            int bs = ggml_block_size(type);
            size_t ts = ggml_type_size(type);
            const uint8_t *p = row;
            float buf[QK_K];
            float s = 0;
            for (int i = 0; i < n; i += bs, p += ts) {
                dequant_block(type, p, buf);
                s += dot_f32_row(buf, x + i, bs);
            }
            return s;
        }
    }
}

bool vec_dot_pair(int type, const void *row0, const void *row1, const float *x,
                  int n, float *out0, float *out1) {
#if !defined(RUNNER_CANON_KERNELS) && defined(F32_TILE_HAVE_AVX512)
    if (type == T_Q6_K && f32_tile_has_avx512()) {
        dot_q6_K_pair_avx512((const block_q6_K *)row0, (const block_q6_K *)row1,
                             x, n, out0, out1);
        return true;
    }
#endif
    (void)type; (void)row0; (void)row1; (void)x; (void)n; (void)out0; (void)out1;
    return false;
}

// ------------------------------------------------ multi-column dot (a tile)
//
// One weight row against several activation columns, each output BYTE-EQUAL
// to vec_dot(type, row, xs[c], n). The point is a small batch (a speculative
// verify tile, a few server slots): below MV_SMALL_BATCH mv_rows used to call
// vec_dot once per column, and for the codebook i-quants that dot is the
// codebook decode, redone per column, so a 5-row verify cost five solo rows
// (measured on Qwen3.8-Flash-Next IQ3_S, 2026-10-07: a 4.4-row tile took
// 4.6 rows' worth, experts 58% of it). Here each weight block is decoded ONCE
// and the per-column arithmetic is the single-column kernel's, op for op, in
// the same order; only the decode is hoisted. Formats without a hoisted
// twin fall back to vec_dot per column, so the contract holds for every type
// (test_quants_simd pins the equality on every format, both ISAs).
#if RUNNER_AVX2
static inline __attribute__((always_inline)) void dot_iq4_nl_avx2_multi(const block_iq4_nl *b, const float *const *xs,
                                  int nc, int n, float *out) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i mF  = _mm_set1_epi8(0xF);
    __m256 acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        __m128i q  = _mm_loadu_si128((const __m128i *)b[i].qs);
        __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
        __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
        __m256 w0 = i8lo_ps(lo), w1 = i8hi_ps(lo), w2 = i8lo_ps(hi), w3 = i8hi_ps(hi);
        __m256 d = _mm256_set1_ps(f16_to_f32(b[i].d));
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + i * QK;
            __m256 t = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
            t = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), t);
            t = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), t);
            t = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), t);
            acc[c] = _mm256_fmadd_ps(d, t, acc[c]);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}

static inline __attribute__((always_inline)) void dot_q2_0_avx2_multi(const block_q2_0 *b, const float *const *xs,
                                int nc, int n, float *out) {
    __m256 acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK2_0; i++) {
        __m128i e[4];
        q2_0_unpack_avx2(b[i].qs, e);
        __m256 w[8];
        for (int k = 0; k < 4; k++) { w[2 * k] = i8lo_ps(e[k]); w[2 * k + 1] = i8hi_ps(e[k]); }
        __m256 d = _mm256_set1_ps(f16_to_f32(b[i].d));
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + i * QK2_0;
            __m256 t = _mm256_mul_ps(w[0], _mm256_loadu_ps(xp));
            for (int k = 1; k < 8; k++)
                t = _mm256_fmadd_ps(w[k], _mm256_loadu_ps(xp + 8 * k), t);
            acc[c] = _mm256_fmadd_ps(d, t, acc[c]);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}

static inline __attribute__((always_inline)) void dot_iq3_xxs_avx2_multi(const block_iq3_xxs *b, const float *const *xs,
                                   int nc, int n, float *out) {
    __m256 acc[VEC_DOT_MULTI_MAX], t[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *sas = b->qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            uint32_t aux32;
            memcpy(&aux32, sas + 4 * ib32, sizeof(uint32_t));
            __m256 db = _mm256_set1_ps(d * (0.5f + (aux32 >> 28)) * 0.5f);
            int off = i * QK_K + 32 * ib32;
            for (int c = 0; c < nc; c++) t[c] = _mm256_setzero_ps();
            for (int k = 0; k < 4; k++) {
                __m256 w = avx2_iq_w8(g_iq3xxs_gridf[qs[2 * k]], g_iq3xxs_gridf[qs[2 * k + 1]],
                                      ksigns_iq2xs[(aux32 >> (7 * k)) & 127]);
                for (int c = 0; c < nc; c++)
                    t[c] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[c] + off + 8 * k), t[c]);
            }
            for (int c = 0; c < nc; c++) acc[c] = _mm256_fmadd_ps(db, t[c], acc[c]);
            qs += 8;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}

// Q8_0 / Q4_0 / MXFP4: each block widened once, every column the single
// kernel's mul + three fmadd and its fmadd by the block scale
#if !defined(__AVX512F__)
static inline __attribute__((always_inline)) void dot_q8_0_avx2_multi(const block_q8_0 *b, const float *const *xs,
                                int nc, int n, float *out) {
    __m256 acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *)b[i].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *)(b[i].qs + 16));
        __m256 w0 = i8lo_ps(q0), w1 = i8hi_ps(q0), w2 = i8lo_ps(q1), w3 = i8hi_ps(q1);
        __m256 d = _mm256_set1_ps(f16_to_f32(b[i].d));
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + i * QK;
            __m256 t = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
            t = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), t);
            t = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), t);
            t = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), t);
            acc[c] = _mm256_fmadd_ps(d, t, acc[c]);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}
#endif

static inline __attribute__((always_inline)) void dot_q4_0_avx2_multi(const block_q4_0 *b, const float *const *xs,
                                int nc, int n, float *out) {
    const __m128i mF = _mm_set1_epi8(0xF), m8 = _mm_set1_epi8(8);
    __m256 acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        __m128i q  = _mm_loadu_si128((const __m128i *)b[i].qs);
        __m128i lo = _mm_sub_epi8(_mm_and_si128(q, mF), m8);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mF), m8);
        __m256 w0 = i8lo_ps(lo), w1 = i8hi_ps(lo), w2 = i8lo_ps(hi), w3 = i8hi_ps(hi);
        __m256 d = _mm256_set1_ps(f16_to_f32(b[i].d));
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + i * QK;
            __m256 t = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
            t = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), t);
            t = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), t);
            t = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), t);
            acc[c] = _mm256_fmadd_ps(d, t, acc[c]);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}

static inline __attribute__((always_inline)) void dot_mxfp4_avx2_multi(const block_mxfp4 *b, const float *const *xs,
                                 int nc, int n, float *out) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_mxfp4_i8);
    const __m128i mF  = _mm_set1_epi8(0xF);
    __m256 acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        __m128i q  = _mm_loadu_si128((const __m128i *)b[i].qs);
        __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
        __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
        __m256 w0 = i8lo_ps(lo), w1 = i8hi_ps(lo), w2 = i8lo_ps(hi), w3 = i8hi_ps(hi);
        __m256 d = _mm256_set1_ps(g_e8m0_half[b[i].e]);
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + i * QK;
            __m256 t = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
            t = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), t);
            t = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), t);
            t = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), t);
            acc[c] = _mm256_fmadd_ps(d, t, acc[c]);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}

// NVFP4 (R4.48.20): each 32-element half decoded once (pshufb), even and odd sub-blocks run in separate column loops
// to keep accumulators in registers within 16 YMMs, using dot_nvfp4_avx2's exact FMAs and two-accumulator order.
#if !defined(__AVX512F__)
static inline __attribute__((always_inline)) void dot_nvfp4_avx2_multi(const block_nvfp4 *b, const float *const *xs,
                                 int nc, int n, float *out) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_mxfp4_i8);
    const __m128i mF  = _mm_set1_epi8(0xF);
    __m256 acc0[VEC_DOT_MULTI_MAX], acc1[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { acc0[c] = _mm256_setzero_ps(); acc1[c] = _mm256_setzero_ps(); }
    for (int i = 0; i < n / QK_NVFP4; i++) {
        const int xo = i * QK_NVFP4;
        for (int h = 0; h < 2; h++) {
            const __m128i q  = _mm_loadu_si128((const __m128i *)(b[i].qs + 16 * h));
            const __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
            const __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
            const int off = xo + 32 * h;
            const __m256 we0 = i8lo_ps(lo), we1 = i8lo_ps(hi);
            const __m256 d0 = _mm256_set1_ps(g_ue4m3_half[b[i].d[2 * h]]);
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + off;
                __m256 te = _mm256_mul_ps(we0, _mm256_loadu_ps(xp));
                te = _mm256_fmadd_ps(we1, _mm256_loadu_ps(xp + 8), te);
                acc0[c] = _mm256_fmadd_ps(d0, te, acc0[c]);
            }
            const __m256 wo0 = i8hi_ps(lo), wo1 = i8hi_ps(hi);
            const __m256 d1 = _mm256_set1_ps(g_ue4m3_half[b[i].d[2 * h + 1]]);
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + off + 16;
                __m256 to = _mm256_mul_ps(wo0, _mm256_loadu_ps(xp));
                to = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xp + 8), to);
                acc1[c] = _mm256_fmadd_ps(d1, to, acc1[c]);
            }
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(_mm256_add_ps(acc0[c], acc1[c]));
}
#endif

static inline __attribute__((always_inline)) void dot_iq3_s_avx2_multi(const block_iq3_s *b, const float *const *xs,
                                 int nc, int n, float *out) {
    __m256 acc[VEC_DOT_MULTI_MAX], t[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *signs = b->signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            __m256 db = _mm256_set1_ps(d * (1 + 2 * ((b->scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf)));
            unsigned h = b->qh[ib32];
            int off = i * QK_K + 32 * ib32;
            for (int c = 0; c < nc; c++) t[c] = _mm256_setzero_ps();
            for (int k = 0; k < 4; k++) {
                __m256 w = avx2_iq_w8(iq3s_wf(qs, h, 2 * k), iq3s_wf(qs, h, 2 * k + 1), signs[k]);
                for (int c = 0; c < nc; c++)
                    t[c] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[c] + off + 8 * k), t[c]);
            }
            for (int c = 0; c < nc; c++) acc[c] = _mm256_fmadd_ps(db, t[c], acc[c]);
            qs += 8;
            signs += 4;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}

static inline __attribute__((always_inline)) void dot_iq4_xs_avx2_multi(const block_iq4_xs *b, const float *const *xs,
                                  int nc, int n, float *out) {
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i mF  = _mm_set1_epi8(0xF);
    float s[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) s[c] = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs;
        for (int ib = 0; ib < QK_K / 32; ib++) {
            int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                     (((b->scales_h >> 2 * ib) & 3) << 4);
            __m128i q  = _mm_loadu_si128((const __m128i *)qs);
            __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, mF));
            __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), mF));
            __m256 w0 = i8lo_ps(lo), w1 = i8hi_ps(lo), w2 = i8lo_ps(hi), w3 = i8hi_ps(hi);
            float dl = d * (ls - 32);
            int off = i * QK_K + 32 * ib;
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + off;
                __m256 t = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
                t = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), t);
                t = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), t);
                t = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), t);
                s[c] += dl * hsum8(t);
            }
            qs += 16;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = s[c];
}

#if !defined(__AVX512F__)
static inline __attribute__((always_inline)) void dot_bf16_avx2_multi(const uint16_t *w, const float *const *xs, int nc,
                                int n, float *out) {
    __m256 acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i))), 16));
        for (int c = 0; c < nc; c++)
            acc[c] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[c] + i), acc[c]);
    }
    for (int c = 0; c < nc; c++) {
        float s = hsum8(acc[c]);
        out[c] = bf16_dot_tail(s, w, xs[c], i, n);
    }
}
#endif

static inline __attribute__((always_inline)) void dot_q3_K_avx2_multi(const block_q3_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    __m256 acc[VEC_DOT_MULTI_MAX];
    int8_t sc[16];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b++) {
        unpack_q3_K_scales(b->scales, sc);
        float d = f16_to_f32(b->d);
        __m128i h0 = _mm_loadu_si128((const __m128i *)b->hmask);
        __m128i h1 = _mm_loadu_si128((const __m128i *)(b->hmask + 16));
        const uint8_t *q = b->qs;
        uint8_t m = 1;
        int is = 0, xo = i * QK_K;
        for (int half = 0; half < 2; half++) {
            __m128i q0 = _mm_loadu_si128((const __m128i *)q);
            __m128i q1 = _mm_loadu_si128((const __m128i *)(q + 16));
            __m128i p0[4] = { q0, _mm_srli_epi16(q0, 2), _mm_srli_epi16(q0, 4), _mm_srli_epi16(q0, 6) };
            __m128i p1[4] = { q1, _mm_srli_epi16(q1, 2), _mm_srli_epi16(q1, 4), _mm_srli_epi16(q1, 6) };
            __m256 w[4][2][2];
            float ds[4][2];
            for (int p = 0; p < 4; p++) {
                __m128i v0 = q3k_sub16_avx2(p0[p], h0, m);
                __m128i v1 = q3k_sub16_avx2(p1[p], h1, m);
                m <<= 1;
                w[p][0][0] = i8lo_ps(v0); w[p][0][1] = i8hi_ps(v0);
                w[p][1][0] = i8lo_ps(v1); w[p][1][1] = i8hi_ps(v1);
                ds[p][0] = d * (float)(sc[is++] - 32);
                ds[p][1] = d * (float)(sc[is++] - 32);
            }
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + xo;
                for (int p = 0; p < 4; p++) {
                    __m256 a0 = _mm256_mul_ps(w[p][0][0], _mm256_loadu_ps(xp + 32 * p));
                    a0 = _mm256_fmadd_ps(w[p][0][1], _mm256_loadu_ps(xp + 32 * p + 8), a0);
                    acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(ds[p][0]), a0, acc[c]);
                    __m256 a1 = _mm256_mul_ps(w[p][1][0], _mm256_loadu_ps(xp + 32 * p + 16));
                    a1 = _mm256_fmadd_ps(w[p][1][1], _mm256_loadu_ps(xp + 32 * p + 24), a1);
                    acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(ds[p][1]), a1, acc[c]);
                }
            }
            q += 32;
            xo += 128;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}

static inline __attribute__((always_inline)) void dot_q4_K_avx2_multi(const block_q4_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    const __m128i mF = _mm_set1_epi8(0xF);
    __m256 acc[VEC_DOT_MULTI_MAX];
    float msum[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { acc[c] = _mm256_setzero_ps(); msum[c] = 0; }
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs;
        int is = 0, xo = i * QK_K;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            __m256 wl[4], wh[4];     // decoded once: [l/16][lo8, hi8] for lo and hi nibbles
            for (int l = 0; l < 32; l += 16) {
                __m128i qv = _mm_loadu_si128((const __m128i *)(q + l));
                __m128i lo = _mm_and_si128(qv, mF);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), mF);
                wl[l / 8] = i8lo_ps(lo); wl[l / 8 + 1] = i8hi_ps(lo);
                wh[l / 8] = i8lo_ps(hi); wh[l / 8 + 1] = i8hi_ps(hi);
            }
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + xo;
                __m256 t1 = _mm256_setzero_ps(), t2 = _mm256_setzero_ps();
                __m256 s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
                for (int l = 0; l < 32; l += 16) {
                    __m256 x0 = _mm256_loadu_ps(xp + l),      x1 = _mm256_loadu_ps(xp + l + 8);
                    __m256 x2 = _mm256_loadu_ps(xp + 32 + l), x3 = _mm256_loadu_ps(xp + 32 + l + 8);
                    t1 = _mm256_fmadd_ps(wl[l / 8], x0, t1);
                    t1 = _mm256_fmadd_ps(wl[l / 8 + 1], x1, t1);
                    t2 = _mm256_fmadd_ps(wh[l / 8], x2, t2);
                    t2 = _mm256_fmadd_ps(wh[l / 8 + 1], x3, t2);
                    s1 = _mm256_add_ps(s1, _mm256_add_ps(x0, x1));
                    s2 = _mm256_add_ps(s2, _mm256_add_ps(x2, x3));
                }
                float sx1 = hsum8(s1), sx2 = hsum8(s2);
                acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(d1), t1, acc[c]);
                acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(d2), t2, acc[c]);
                msum[c] = add_min2_avx2(msum[c], m1, sx1, m2, sx2);
            }
            q += 32; is += 2; xo += 64;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]) - msum[c];
}

static inline __attribute__((always_inline)) void dot_q5_K_avx2_multi(const block_q5_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    const __m128i mF = _mm_set1_epi8(0xF), m16 = _mm_set1_epi8(16);
    __m256 acc[VEC_DOT_MULTI_MAX];
    float msum[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { acc[c] = _mm256_setzero_ps(); msum[c] = 0; }
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs, *qh = b->qh;
        int is = 0, xo = i * QK_K;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            __m128i u1v = _mm_set1_epi8((char)u1), u2v = _mm_set1_epi8((char)u2);
            __m256 wl[4], wh[4];
            for (int l = 0; l < 32; l += 16) {
                __m128i qv  = _mm_loadu_si128((const __m128i *)(q + l));
                __m128i qhv = _mm_loadu_si128((const __m128i *)(qh + l));
                __m128i lo = _mm_and_si128(qv, mF);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), mF);
                lo = _mm_add_epi8(lo, _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(qhv, u1v), u1v), m16));
                hi = _mm_add_epi8(hi, _mm_and_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(qhv, u2v), u2v), m16));
                wl[l / 8] = i8lo_ps(lo); wl[l / 8 + 1] = i8hi_ps(lo);
                wh[l / 8] = i8lo_ps(hi); wh[l / 8 + 1] = i8hi_ps(hi);
            }
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + xo;
                __m256 t1 = _mm256_setzero_ps(), t2 = _mm256_setzero_ps();
                __m256 s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
                for (int l = 0; l < 32; l += 16) {
                    __m256 x0 = _mm256_loadu_ps(xp + l),      x1 = _mm256_loadu_ps(xp + l + 8);
                    __m256 x2 = _mm256_loadu_ps(xp + 32 + l), x3 = _mm256_loadu_ps(xp + 32 + l + 8);
                    t1 = _mm256_fmadd_ps(wl[l / 8], x0, t1);
                    t1 = _mm256_fmadd_ps(wl[l / 8 + 1], x1, t1);
                    t2 = _mm256_fmadd_ps(wh[l / 8], x2, t2);
                    t2 = _mm256_fmadd_ps(wh[l / 8 + 1], x3, t2);
                    s1 = _mm256_add_ps(s1, _mm256_add_ps(x0, x1));
                    s2 = _mm256_add_ps(s2, _mm256_add_ps(x2, x3));
                }
                float sx1 = hsum8(s1), sx2 = hsum8(s2);
                acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(d1), t1, acc[c]);
                acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(d2), t2, acc[c]);
                msum[c] = add_min2_avx2(msum[c], m1, sx1, m2, sx2);
            }
            q += 32; is += 2; xo += 64; u1 <<= 2; u2 <<= 2;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]) - msum[c];
}

static inline __attribute__((always_inline)) void dot_q6_K_avx2_multi(const block_q6_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    const __m128i mF = _mm_set1_epi8(0xF), m3 = _mm_set1_epi8(3), m32 = _mm_set1_epi8(32);
    __m256 acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *ql = b->ql, *qh = b->qh;
        const int8_t *sc = b->scales;
        int xo = i * QK_K;
        for (int half = 0; half < 2; half++) {
            // decoded once per half: [is][q1..q4][lo8, hi8]
            __m256 w[2][4][2];
            for (int base = 0; base < 32; base += 16) {
                int is = base / 16;
                __m128i l0 = _mm_loadu_si128((const __m128i *)(ql + base));
                __m128i l1 = _mm_loadu_si128((const __m128i *)(ql + base + 32));
                __m128i h  = _mm_loadu_si128((const __m128i *)(qh + base));
                __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l0, mF),
                        _mm_slli_epi16(_mm_and_si128(h, m3), 4)), m32);
                __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(l1, mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), m3), 4)), m32);
                __m128i q3 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l0, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), m3), 4)), m32);
                __m128i q4 = _mm_sub_epi8(_mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(l1, 4), mF),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), m3), 4)), m32);
                w[is][0][0] = i8lo_ps(q1); w[is][0][1] = i8hi_ps(q1);
                w[is][1][0] = i8lo_ps(q2); w[is][1][1] = i8hi_ps(q2);
                w[is][2][0] = i8lo_ps(q3); w[is][2][1] = i8hi_ps(q3);
                w[is][3][0] = i8lo_ps(q4); w[is][3][1] = i8hi_ps(q4);
            }
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + xo;
                for (int base = 0; base < 32; base += 16) {
                    int is = base / 16;
                    for (int k = 0; k < 4; k++) {
                        __m256 a = _mm256_mul_ps(w[is][k][0], _mm256_loadu_ps(xp + 32 * k + base));
                        a = _mm256_fmadd_ps(w[is][k][1], _mm256_loadu_ps(xp + 32 * k + base + 8), a);
                        acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(d * sc[2 * k + is]), a, acc[c]);
                    }
                }
            }
            ql += 64; qh += 32; sc += 8; xo += 128;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = hsum8(acc[c]);
}
#endif // RUNNER_AVX2

// vec_dot's generic route, decode hoisted: dequant_block once, the same
// dot_f32_row per column, the same per-block accumulation order.
#ifndef RUNNER_CANON_KERNELS
static void dot_generic_multi(int type, const void *row, const float *const *xs,
                              int nc, int n, float *out) {
    int bs = ggml_block_size(type);
    size_t ts = ggml_type_size(type);
    const uint8_t *p = row;
    float buf[QK_K];
    float s[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) s[c] = 0;
    for (int i = 0; i < n; i += bs, p += ts) {
        dequant_block(type, p, buf);
        for (int c = 0; c < nc; c++) s[c] += dot_f32_row(buf, xs[c] + i, bs);
    }
    for (int c = 0; c < nc; c++) out[c] = s[c];
}
#endif

#if !defined(RUNNER_CANON_KERNELS) && !RUNNER_AVX2 && RUNNER_NEON
// The arm64 multi-column K-quant dots: each weight block widened once, every
// column then the single dot's exact sequence (dot32f / dot16f, the same
// accumulator order as dot_q*_K_neon), so vec_dot_multi == vec_dot per column.
// Without them a verify round of eight columns re-widened every block eight
// times (the generic route is vec_dot per column).
static void dot_q3_K_neon_multi(const block_q3_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    int8_t sc[16];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_K; i++, b++) {
        unpack_q3_K_scales(b->scales, sc);
        float d = f16_to_f32(b->d);
        uint8x16_t h0 = vld1q_u8(b->hmask), h1 = vld1q_u8(b->hmask + 16);
        const uint8_t *q = b->qs;
        uint8_t m = 1;
        int is = 0, xo = i * QK_K;
        for (int half = 0; half < 2; half++) {
            uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
            uint8x16_t p0[4] = { q0, vshrq_n_u8(q0, 2), vshrq_n_u8(q0, 4), vshrq_n_u8(q0, 6) };
            uint8x16_t p1[4] = { q1, vshrq_n_u8(q1, 2), vshrq_n_u8(q1, 4), vshrq_n_u8(q1, 6) };
            float32x4_t f0[4][4], f1[4][4];
            float ds[4][2];
            for (int p = 0; p < 4; p++) {
                int8x16_t v0 = q3k_sub16_neon(p0[p], h0, m);
                int8x16_t v1 = q3k_sub16_neon(p1[p], h1, m);
                m <<= 1;
                i8_to_f32x4(v0, f0[p]);
                i8_to_f32x4(v1, f1[p]);
                ds[p][0] = d * (float)(sc[is++] - 32);
                ds[p][1] = d * (float)(sc[is++] - 32);
            }
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + xo;
                for (int p = 0; p < 4; p++) {
                    acc[c] = vfmaq_n_f32(acc[c], dot16f(f0[p], xp + 32 * p), ds[p][0]);
                    acc[c] = vfmaq_n_f32(acc[c], dot16f(f1[p], xp + 32 * p + 16), ds[p][1]);
                }
            }
            q += 32;
            xo += 128;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

static void dot_q4_K_neon_multi(const block_q4_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    float msum[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { acc[c] = vdupq_n_f32(0); msum[c] = 0; }
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs;
        int is = 0, xo = i * QK_K;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
            float32x4_t la[4], lb[4], ha[4], hb[4];
            u8_to_f32x4(vandq_u8(q0, mF), la);
            u8_to_f32x4(vandq_u8(q1, mF), lb);
            u8_to_f32x4(vshrq_n_u8(q0, 4), ha);
            u8_to_f32x4(vshrq_n_u8(q1, 4), hb);
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + xo;
                float32x4_t t1 = dot32f(la, lb, xp);
                float32x4_t t2 = dot32f(ha, hb, xp + 32);
                float sx1 = vaddvq_f32(sum32(xp));
                float sx2 = vaddvq_f32(sum32(xp + 32));
                acc[c] = vfmaq_n_f32(acc[c], t1, d1);
                acc[c] = vfmaq_n_f32(acc[c], t2, d2);
                msum[c] += m1 * sx1 + m2 * sx2;
            }
            q += 32; is += 2; xo += 64;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]) - msum[c];
}

static void dot_q5_K_neon_multi(const block_q5_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    const uint8x16_t mF = vdupq_n_u8(0xF), m16 = vdupq_n_u8(16);
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    float msum[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { acc[c] = vdupq_n_f32(0); msum[c] = 0; }
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d), dmin = f16_to_f32(b->dmin);
        const uint8_t *q = b->qs, *qh = b->qh;
        int is = 0, xo = i * QK_K;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, mn;
            get_scale_min_k4(is + 0, b->scales, &sc, &mn);
            float d1 = d * sc, m1 = dmin * mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * sc, m2 = dmin * mn;
            uint8x16_t u1v = vdupq_n_u8(u1), u2v = vdupq_n_u8(u2);
            uint8x16_t q0 = vld1q_u8(q),  q1 = vld1q_u8(q + 16);
            uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
            float32x4_t la[4], lb[4], ha[4], hb[4];
            u8_to_f32x4(vaddq_u8(vandq_u8(q0, mF), vandq_u8(vtstq_u8(h0, u1v), m16)), la);
            u8_to_f32x4(vaddq_u8(vandq_u8(q1, mF), vandq_u8(vtstq_u8(h1, u1v), m16)), lb);
            u8_to_f32x4(vaddq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(h0, u2v), m16)), ha);
            u8_to_f32x4(vaddq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(h1, u2v), m16)), hb);
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + xo;
                float32x4_t t1 = dot32f(la, lb, xp);
                float32x4_t t2 = dot32f(ha, hb, xp + 32);
                float sx1 = vaddvq_f32(sum32(xp));
                float sx2 = vaddvq_f32(sum32(xp + 32));
                acc[c] = vfmaq_n_f32(acc[c], t1, d1);
                acc[c] = vfmaq_n_f32(acc[c], t2, d2);
                msum[c] += m1 * sx1 + m2 * sx2;
            }
            q += 32; is += 2; xo += 64; u1 <<= 2; u2 <<= 2;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]) - msum[c];
}

static void dot_q6_K_neon_multi(const block_q6_K *b, const float *const *xs, int nc,
                                int n, float *out) {
    const uint8x16_t mF = vdupq_n_u8(0xF), m3 = vdupq_n_u8(3);
    const int8x16_t m32 = vdupq_n_s8(32);
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *ql = b->ql, *qh = b->qh;
        const int8_t *sc = b->scales;
        int xo = i * QK_K;
        for (int half = 0; half < 2; half++) {
            for (int base = 0; base < 32; base += 16) {
                int is = base / 16;
                uint8x16_t l0 = vld1q_u8(ql + base);
                uint8x16_t l1 = vld1q_u8(ql + base + 32);
                uint8x16_t h  = vld1q_u8(qh + base);
                float32x4_t f1[4], f2[4], f3[4], f4[4];
                i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(l0, mF), vshlq_n_u8(vandq_u8(h, m3), 4))), m32), f1);
                i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(l1, mF), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4))), m32), f2);
                i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4))), m32), f3);
                i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), m32), f4);
                for (int c = 0; c < nc; c++) {
                    const float *xp = xs[c] + xo;
                    acc[c] = vfmaq_n_f32(acc[c], dot16f(f1, xp + base), d * sc[is]);
                    acc[c] = vfmaq_n_f32(acc[c], dot16f(f2, xp + 32 + base), d * sc[2 + is]);
                    acc[c] = vfmaq_n_f32(acc[c], dot16f(f3, xp + 64 + base), d * sc[4 + is]);
                    acc[c] = vfmaq_n_f32(acc[c], dot16f(f4, xp + 96 + base), d * sc[6 + is]);
                }
            }
            ql += 64; qh += 32; sc += 8; xo += 128;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

// Q8_0 / Q4_0 / MXFP4 / IQ4_NL / IQ4_XS / Q2_0 / BF16 on NEON: the block
// widened once (i8_to_f32x4, the first half of dot32), every column dot32f,
// the second half, and the single kernel's scale step
static void dot_q8_0_neon_multi(const block_q8_0 *b, const float *const *xs, int nc,
                                int n, float *out) {
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        float32x4_t fa[4], fb[4];
        i8_to_f32x4(vld1q_s8(b[i].qs), fa);
        i8_to_f32x4(vld1q_s8(b[i].qs + 16), fb);
        float d = f16_to_f32(b[i].d);
        for (int c = 0; c < nc; c++)
            acc[c] = vfmaq_n_f32(acc[c], dot32f(fa, fb, xs[c] + i * QK), d);
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

static void dot_q4_0_neon_multi(const block_q4_0 *b, const float *const *xs, int nc,
                                int n, float *out) {
    const uint8x16_t mF = vdupq_n_u8(0xF);
    const int8x16_t m8 = vdupq_n_s8(8);
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        uint8x16_t q = vld1q_u8(b[i].qs);
        float32x4_t fa[4], fb[4];
        i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mF)), m8), fa);
        i8_to_f32x4(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), m8), fb);
        float d = f16_to_f32(b[i].d);
        for (int c = 0; c < nc; c++)
            acc[c] = vfmaq_n_f32(acc[c], dot32f(fa, fb, xs[c] + i * QK), d);
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

static void dot_mxfp4_neon_multi(const block_mxfp4 *b, const float *const *xs, int nc,
                                 int n, float *out) {
    const int8x16_t tbl = vld1q_s8(kvalues_mxfp4_i8);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        uint8x16_t q = vld1q_u8(b[i].qs);
        float32x4_t fa[4], fb[4];
        i8_to_f32x4(vqtbl1q_s8(tbl, vandq_u8(q, mF)), fa);
        i8_to_f32x4(vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), fb);
        float d = g_e8m0_half[b[i].e];
        for (int c = 0; c < nc; c++)
            acc[c] = vfmaq_n_f32(acc[c], dot32f(fa, fb, xs[c] + i * QK), d);
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

// NVFP4 (R4.48.20): decode each 32-element half once (nvfp4_subs_neon + i8_to_f32x4), then run dot_nvfp4_neon's exact
// dot16f + vfmaq_n_f32 per column in the even and odd accumulators so vec_dot_multi == vec_dot per column.
static void dot_nvfp4_neon_multi(const block_nvfp4 *b, const float *const *xs, int nc,
                                 int n, float *out) {
    float32x4_t acc0[VEC_DOT_MULTI_MAX], acc1[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) { acc0[c] = vdupq_n_f32(0); acc1[c] = vdupq_n_f32(0); }
    for (int i = 0; i < n / QK_NVFP4; i++) {
        const int xo = i * QK_NVFP4;
        for (int h = 0; h < 2; h++) {
            int8x16_t e, o;
            nvfp4_subs_neon(b[i].qs + 16 * h, &e, &o);
            float32x4_t fe[4], fo[4];
            i8_to_f32x4(e, fe);
            i8_to_f32x4(o, fo);
            const float d0 = g_ue4m3_half[b[i].d[2 * h]];
            const float d1 = g_ue4m3_half[b[i].d[2 * h + 1]];
            const int off = xo + 32 * h;
            for (int c = 0; c < nc; c++) {
                const float *xp = xs[c] + off;
                acc0[c] = vfmaq_n_f32(acc0[c], dot16f(fe, xp), d0);
                acc1[c] = vfmaq_n_f32(acc1[c], dot16f(fo, xp + 16), d1);
            }
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(vaddq_f32(acc0[c], acc1[c]));
}

static void dot_iq4_nl_neon_multi(const block_iq4_nl *b, const float *const *xs, int nc,
                                  int n, float *out) {
    const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK; i++) {
        uint8x16_t q = vld1q_u8(b[i].qs);
        float32x4_t fa[4], fb[4];
        i8_to_f32x4(vqtbl1q_s8(tbl, vandq_u8(q, mF)), fa);
        i8_to_f32x4(vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), fb);
        float d = f16_to_f32(b[i].d);
        for (int c = 0; c < nc; c++)
            acc[c] = vfmaq_n_f32(acc[c], dot32f(fa, fb, xs[c] + i * QK), d);
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

static void dot_iq4_xs_neon_multi(const block_iq4_xs *b, const float *const *xs, int nc,
                                  int n, float *out) {
    const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t mF = vdupq_n_u8(0xF);
    float s[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) s[c] = 0;
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs;
        for (int ib = 0; ib < QK_K / 32; ib++) {
            int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                     (((b->scales_h >> 2 * ib) & 3) << 4);
            uint8x16_t q = vld1q_u8(qs);
            float32x4_t fa[4], fb[4];
            i8_to_f32x4(vqtbl1q_s8(tbl, vandq_u8(q, mF)), fa);
            i8_to_f32x4(vqtbl1q_s8(tbl, vshrq_n_u8(q, 4)), fb);
            int off = i * QK_K + 32 * ib;
            for (int c = 0; c < nc; c++)
                s[c] += d * (ls - 32) * vaddvq_f32(dot32f(fa, fb, xs[c] + off));
            qs += 16;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = s[c];
}

static void dot_q2_0_neon_multi(const block_q2_0 *b, const float *const *xs, int nc,
                                int n, float *out) {
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK2_0; i++) {
        int8x16_t e[4];
        q2_0_unpack_neon(b[i].qs, e);
        float32x4_t f[4][4];
        for (int k = 0; k < 4; k++) i8_to_f32x4(e[k], f[k]);
        float d = f16_to_f32(b[i].d);
        for (int c = 0; c < nc; c++) {
            const float *xp = xs[c] + i * QK2_0;
            float32x4_t t = vaddq_f32(dot32f(f[0], f[1], xp), dot32f(f[2], f[3], xp + 32));
            acc[c] = vfmaq_n_f32(acc[c], t, d);
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

static void dot_bf16_neon_multi(const uint16_t *w, const float *const *xs, int nc,
                                int n, float *out) {
    float32x4_t a[VEC_DOT_MULTI_MAX][4];
    for (int c = 0; c < nc; c++)
        for (int k = 0; k < 4; k++) a[c][k] = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x8_t h0 = vld1q_u16(w + i), h1 = vld1q_u16(w + i + 8);
        float32x4_t wv[4] = {
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h0)), 16)),
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h0)), 16)),
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h1)), 16)),
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h1)), 16)),
        };
        for (int c = 0; c < nc; c++)
            for (int k = 0; k < 4; k++)
                a[c][k] = vfmaq_f32(a[c][k], wv[k], vld1q_f32(xs[c] + i + 4 * k));
    }
    for (int c = 0; c < nc; c++) {
        float s = vaddvq_f32(vaddq_f32(vaddq_f32(a[c][0], a[c][1]), vaddq_f32(a[c][2], a[c][3])));
        out[c] = bf16_dot_tail(s, w, xs[c], i, n);
    }
}

static void dot_iq3_xxs_neon_multi(const block_iq3_xxs *b, const float *const *xs,
                                   int nc, int n, float *out) {
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *sas = b->qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            uint32_t aux32;
            memcpy(&aux32, sas + 4 * ib32, sizeof(uint32_t));
            float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            float32x4_t fa[4], fb[4];
            neon_iq3xxs_w32(qs, aux32, fa, fb);
            int off = i * QK_K + 32 * ib32;
            for (int c = 0; c < nc; c++)
                acc[c] = vfmaq_n_f32(acc[c], dot32f(fa, fb, xs[c] + off), db);
            qs += 8;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}

static void dot_iq3_s_neon_multi(const block_iq3_s *b, const float *const *xs, int nc,
                                 int n, float *out) {
    float32x4_t acc[VEC_DOT_MULTI_MAX];
    for (int c = 0; c < nc; c++) acc[c] = vdupq_n_f32(0);
    for (int i = 0; i < n / QK_K; i++, b++) {
        float d = f16_to_f32(b->d);
        const uint8_t *qs = b->qs, *signs = b->signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            float db = d * (1 + 2 * ((b->scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf));
            float32x4_t fa[4], fb[4];
            neon_iq3s_w32(qs, b->qh[ib32], signs, fa, fb);
            int off = i * QK_K + 32 * ib32;
            for (int c = 0; c < nc; c++)
                acc[c] = vfmaq_n_f32(acc[c], dot32f(fa, fb, xs[c] + off), db);
            qs += 8;
            signs += 4;
        }
    }
    for (int c = 0; c < nc; c++) out[c] = vaddvq_f32(acc[c]);
}
#endif

// calls into vec_dot_multi, for the route gate (tests/test_dot_route.c): a
// one-row decode must never come here (1.1.1 sent it here and dense IQ3_S
// decode halved while every output stayed byte-identical)
static _Atomic unsigned long g_vdm_calls = 0;
static _Atomic unsigned long g_vdm_fallbacks = 0;
static _Atomic unsigned long g_vdet_cols = 0;
unsigned long vec_dot_multi_calls(void) {
    return atomic_load_explicit(&g_vdm_calls, memory_order_relaxed);
}
unsigned long vec_dot_multi_fallbacks(void) {
    return atomic_load_explicit(&g_vdm_fallbacks, memory_order_relaxed);
}
unsigned long vec_dot_exact_tile_cols(void) {
    return atomic_load_explicit(&g_vdet_cols, memory_order_relaxed);
}
static _Atomic unsigned long g_vdet_allocs = 0;
unsigned long vec_dot_exact_tile_allocs(void) {
    return atomic_load_explicit(&g_vdet_allocs, memory_order_relaxed);
}
// The tile's scratch, a thread's own and kept across calls (R4.48.20.4): the rows' decoded weights. A malloc and a
// free of it on every call (16 x n floats, 184 KB at K 2880) handed a block that large back to the system each time
// (Windows' heap decommits it on free; glibc maps one past its 128 KB mmap threshold), so every call faulted its
// pages in again: 45 demand-zero pages, about 0.03 ms on a bare-metal Zen 4 and several times that in a VM, where the
// CI canary read the tile at 1.96x the multi-8 loop. It grows when a call needs more and is freed when its thread
// exits (the key's destructor: a pool worker's goes with the pool), so it is never a leak.
typedef struct { float *p; size_t cap; } tile_scratch;
static pthread_key_t g_tile_key;
static pthread_once_t g_tile_once = PTHREAD_ONCE_INIT;
static int g_tile_key_ok = 0;
static _Atomic long g_tile_live = 0;   // threads holding a scratch (test-only: vec_dot_exact_tile_live)
static _Atomic int g_tile_fail_next = 0;   // test-only: make the next growth malloc fail
void vec_dot_exact_tile_fail_next_alloc(int n) {
    atomic_store_explicit(&g_tile_fail_next, n, memory_order_relaxed);
}
static void tile_scratch_free(void *v) {
    tile_scratch *s = v;
    if (s) { free(s->p); free(s); atomic_fetch_sub_explicit(&g_tile_live, 1, memory_order_relaxed); }
}
long vec_dot_exact_tile_live(void) { return atomic_load_explicit(&g_tile_live, memory_order_relaxed); }
static void tile_key_init(void) { g_tile_key_ok = pthread_key_create(&g_tile_key, tile_scratch_free) == 0; }
// n floats of this thread's scratch, or NULL (the caller then takes the multi-column path)
static float *tile_scratch_get(size_t n) {
    pthread_once(&g_tile_once, tile_key_init);
    if (!g_tile_key_ok) return NULL;
    tile_scratch *s = pthread_getspecific(g_tile_key);
    if (!s) {
        s = calloc(1, sizeof *s);
        if (!s) return NULL;
        if (pthread_setspecific(g_tile_key, s) != 0) { free(s); return NULL; }
        atomic_fetch_add_explicit(&g_tile_live, 1, memory_order_relaxed);
    }
    if (s->cap < n) {
        int f = atomic_load_explicit(&g_tile_fail_next, memory_order_relaxed);
        if (f > 0 && atomic_compare_exchange_strong_explicit(&g_tile_fail_next, &f, f - 1,
                                                             memory_order_relaxed, memory_order_relaxed))
            return NULL;
        float *p = malloc(sizeof(float) * n);
        if (!p) return NULL;
        free(s->p);
        s->p = p;
        s->cap = n;
        atomic_fetch_add_explicit(&g_vdet_allocs, 1, memory_order_relaxed);
    }
    return s->p;
}

// Tier C exact wide-batch tile buffer holds fully dequantized float32 weights from
// dequant_row(). Every enabled (ISA, type) executes op-for-op identical arithmetic to
// that ISA's single-column vec_dot (followed by * scale):
// - AVX-512 (NVFP4, BF16): dequant_row(NVFP4) stores the exact w0..w3 scaled values
//   dot_nvfp4_avx512 computes, and dequant_row(BF16) stores exact bf16_to_f32 floats;
//   both use two __m512 accumulators stepping 32 + optional 16 + hsum16 + scalar tail
//   (4x3x2 = 28/32 ZMMs).
// - AVX2+FMA (BF16 only): dot_bf16_avx2 uses one __m256 accumulator stepping 8 +
//   hsum8 + explicit fmaf tail (4x3x1 = 16/16 YMMs). NVFP4 keeps vec_dot_multi
//   (unscaled tile on AVX2 tripped its <= 0.85x throughput kill switch at 1.06-1.09x).
// - NEON (BF16 and unscaled NVFP4): dot_bf16_neon uses four float32x4_t accumulators
//   stepping 16 + vaddvq_f32 + explicit fmaf tail (2x3x4 = 29/32 V-regs); NVFP4 uses
//   unscaled E2M1 floats + g_ue4m3_half sub-block scales (2x4x2 = 31/32 V-regs, 0.68x).
#if !defined(RUNNER_CANON_KERNELS) && RUNNER_AVX2 && defined(__AVX512F__)
static inline __attribute__((always_inline)) void exact_tile_avx512_4x3(
        const float *w0, const float *w1, const float *w2, const float *w3,
        const float *x, size_t x_stride, int n, float scale,
        float *yc0, float *yc1, float *yc2) {
    __m512 a0[4][3], a1[4][3];
    for (int rr = 0; rr < 4; rr++)
        for (int cc = 0; cc < 3; cc++) {
            a0[rr][cc] = _mm512_setzero_ps();
            a1[rr][cc] = _mm512_setzero_ps();
        }
    const float *wptrs[4] = { w0, w1, w2, w3 };
    const float *xptrs[3] = { x, x + x_stride, x + 2 * x_stride };
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 xv0 = _mm512_loadu_ps(xptrs[0] + i);
        const __m512 xv1 = _mm512_loadu_ps(xptrs[1] + i);
        const __m512 xv2 = _mm512_loadu_ps(xptrs[2] + i);
        for (int rr = 0; rr < 4; rr++) {
            const __m512 wv = _mm512_loadu_ps(wptrs[rr] + i);
            a0[rr][0] = _mm512_fmadd_ps(wv, xv0, a0[rr][0]);
            a0[rr][1] = _mm512_fmadd_ps(wv, xv1, a0[rr][1]);
            a0[rr][2] = _mm512_fmadd_ps(wv, xv2, a0[rr][2]);
        }
        const __m512 yv0 = _mm512_loadu_ps(xptrs[0] + i + 16);
        const __m512 yv1 = _mm512_loadu_ps(xptrs[1] + i + 16);
        const __m512 yv2 = _mm512_loadu_ps(xptrs[2] + i + 16);
        for (int rr = 0; rr < 4; rr++) {
            const __m512 wv = _mm512_loadu_ps(wptrs[rr] + i + 16);
            a1[rr][0] = _mm512_fmadd_ps(wv, yv0, a1[rr][0]);
            a1[rr][1] = _mm512_fmadd_ps(wv, yv1, a1[rr][1]);
            a1[rr][2] = _mm512_fmadd_ps(wv, yv2, a1[rr][2]);
        }
    }
    if (i + 16 <= n) {
        const __m512 xv0 = _mm512_loadu_ps(xptrs[0] + i);
        const __m512 xv1 = _mm512_loadu_ps(xptrs[1] + i);
        const __m512 xv2 = _mm512_loadu_ps(xptrs[2] + i);
        for (int rr = 0; rr < 4; rr++) {
            const __m512 wv = _mm512_loadu_ps(wptrs[rr] + i);
            a0[rr][0] = _mm512_fmadd_ps(wv, xv0, a0[rr][0]);
            a0[rr][1] = _mm512_fmadd_ps(wv, xv1, a0[rr][1]);
            a0[rr][2] = _mm512_fmadd_ps(wv, xv2, a0[rr][2]);
        }
        i += 16;
    }
    float *yptrs[3] = { yc0, yc1, yc2 };
    for (int rr = 0; rr < 4; rr++)
        for (int cc = 0; cc < 3; cc++) {
            float s = f32_dot_tail(hsum16(_mm512_add_ps(a0[rr][cc], a1[rr][cc])), wptrs[rr], xptrs[cc], i, n);
            yptrs[cc][rr] = s * scale;
        }
}
static inline __attribute__((always_inline)) void exact_tile_avx512_1xK(
        const float *w, const float *x, size_t x_stride, int mc, int n,
        float scale, float *y_r, size_t y_stride) {
    __m512 a0[8], a1[8];
    for (int c = 0; c < mc; c++) { a0[c] = _mm512_setzero_ps(); a1[c] = _mm512_setzero_ps(); }
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 w0 = _mm512_loadu_ps(w + i);
        const __m512 w1 = _mm512_loadu_ps(w + i + 16);
        for (int c = 0; c < mc; c++) {
            const float *xp = x + (size_t)c * x_stride + i;
            a0[c] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp),      a0[c]);
            a1[c] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), a1[c]);
        }
    }
    if (i + 16 <= n) {
        const __m512 w0 = _mm512_loadu_ps(w + i);
        for (int c = 0; c < mc; c++)
            a0[c] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + (size_t)c * x_stride + i), a0[c]);
        i += 16;
    }
    for (int c = 0; c < mc; c++) {
        float s = f32_dot_tail(hsum16(_mm512_add_ps(a0[c], a1[c])), w, x + (size_t)c * x_stride, i, n);
        y_r[(size_t)c * y_stride] = s * scale;
    }
}
static void exact_tile_avx512_1row(const float *w, const float *x, size_t x_stride, int mc, int n,
                                   float scale, float *y_r, size_t y_stride) {
    switch (mc) {
        case 1: exact_tile_avx512_1xK(w, x, x_stride, 1, n, scale, y_r, y_stride); break;
        case 2: exact_tile_avx512_1xK(w, x, x_stride, 2, n, scale, y_r, y_stride); break;
        case 8: exact_tile_avx512_1xK(w, x, x_stride, 8, n, scale, y_r, y_stride); break;
        default: exact_tile_avx512_1xK(w, x, x_stride, mc, n, scale, y_r, y_stride); break;
    }
}
static void exact_tile_block(const float *tbuf, int ng, const float *x, size_t x_stride,
                             int nc, int n, float scale, float *y, size_t y_stride) {
    int r = 0;
    for (; r + 4 <= ng; r += 4) {
        const float *w0 = tbuf + (size_t)r * n;
        int c = 0;
        for (; c + 3 <= nc; c += 3) {
            float *yc0 = y + (size_t)c * y_stride + r;
            exact_tile_avx512_4x3(w0, w0 + n, w0 + 2 * (size_t)n, w0 + 3 * (size_t)n,
                                  x + (size_t)c * x_stride, x_stride, n, scale,
                                  yc0, yc0 + y_stride, yc0 + 2 * y_stride);
        }
        if (c < nc) {
            const int rem = nc - c;
            for (int rr = 0; rr < 4; rr++)
                exact_tile_avx512_1row(w0 + (size_t)rr * n, x + (size_t)c * x_stride, x_stride,
                                       rem, n, scale, y + (size_t)c * y_stride + r + rr, y_stride);
        }
    }
    for (; r < ng; r++) {
        const float *wr = tbuf + (size_t)r * n;
        for (int c = 0; c < nc; c += 8) {
            const int mc = nc - c < 8 ? nc - c : 8;
            exact_tile_avx512_1row(wr, x + (size_t)c * x_stride, x_stride,
                                   mc, n, scale, y + (size_t)c * y_stride + r, y_stride);
        }
    }
}
bool vec_dot_exact_tile_ok(int type, int n) {
    return (type == T_BF16 && n > 0) || (type == T_NVFP4 && n > 0 && (n % QK_NVFP4) == 0);
}
#elif !defined(RUNNER_CANON_KERNELS) && RUNNER_AVX2
static inline __attribute__((always_inline)) void exact_tile_avx2_4x3(
        const float *w0, const float *w1, const float *w2, const float *w3,
        const float *x, size_t x_stride, int n, float scale,
        float *yc0, float *yc1, float *yc2) {
    __m256 acc[4][3];
    for (int rr = 0; rr < 4; rr++)
        for (int cc = 0; cc < 3; cc++) acc[rr][cc] = _mm256_setzero_ps();
    const float *wptrs[4] = { w0, w1, w2, w3 };
    const float *xptrs[3] = { x, x + x_stride, x + 2 * x_stride };
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 xv0 = _mm256_loadu_ps(xptrs[0] + i);
        const __m256 xv1 = _mm256_loadu_ps(xptrs[1] + i);
        const __m256 xv2 = _mm256_loadu_ps(xptrs[2] + i);
        for (int rr = 0; rr < 4; rr++) {
            const __m256 wv = _mm256_loadu_ps(wptrs[rr] + i);
            acc[rr][0] = _mm256_fmadd_ps(wv, xv0, acc[rr][0]);
            acc[rr][1] = _mm256_fmadd_ps(wv, xv1, acc[rr][1]);
            acc[rr][2] = _mm256_fmadd_ps(wv, xv2, acc[rr][2]);
        }
    }
    float *yptrs[3] = { yc0, yc1, yc2 };
    for (int rr = 0; rr < 4; rr++)
        for (int cc = 0; cc < 3; cc++) {
            float s = f32_dot_tail(hsum8(acc[rr][cc]), wptrs[rr], xptrs[cc], i, n);
            yptrs[cc][rr] = s * scale;
        }
}
static inline __attribute__((always_inline)) void exact_tile_avx2_1xK(
        const float *w, const float *x, size_t x_stride, int mc, int n,
        float scale, float *y_r, size_t y_stride) {
    __m256 acc[6];
    for (int c = 0; c < mc; c++) acc[c] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 wv = _mm256_loadu_ps(w + i);
        for (int c = 0; c < mc; c++)
            acc[c] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + (size_t)c * x_stride + i), acc[c]);
    }
    for (int c = 0; c < mc; c++) {
        float s = f32_dot_tail(hsum8(acc[c]), w, x + (size_t)c * x_stride, i, n);
        y_r[(size_t)c * y_stride] = s * scale;
    }
}
static void exact_tile_avx2_1row(const float *w, const float *x, size_t x_stride, int mc, int n,
                                 float scale, float *y_r, size_t y_stride) {
    switch (mc) {
        case 1: exact_tile_avx2_1xK(w, x, x_stride, 1, n, scale, y_r, y_stride); break;
        case 2: exact_tile_avx2_1xK(w, x, x_stride, 2, n, scale, y_r, y_stride); break;
        case 6: exact_tile_avx2_1xK(w, x, x_stride, 6, n, scale, y_r, y_stride); break;
        default: exact_tile_avx2_1xK(w, x, x_stride, mc, n, scale, y_r, y_stride); break;
    }
}
static void exact_tile_block(const float *tbuf, int ng, const float *x, size_t x_stride,
                             int nc, int n, float scale, float *y, size_t y_stride) {
    int r = 0;
    for (; r + 4 <= ng; r += 4) {
        const float *w0 = tbuf + (size_t)r * n;
        int c = 0;
        for (; c + 3 <= nc; c += 3) {
            float *yc0 = y + (size_t)c * y_stride + r;
            exact_tile_avx2_4x3(w0, w0 + n, w0 + 2 * (size_t)n, w0 + 3 * (size_t)n,
                                x + (size_t)c * x_stride, x_stride, n, scale,
                                yc0, yc0 + y_stride, yc0 + 2 * y_stride);
        }
        if (c < nc) {
            const int rem = nc - c;
            for (int rr = 0; rr < 4; rr++)
                exact_tile_avx2_1row(w0 + (size_t)rr * n, x + (size_t)c * x_stride, x_stride,
                                     rem, n, scale, y + (size_t)c * y_stride + r + rr, y_stride);
        }
    }
    for (; r < ng; r++) {
        const float *wr = tbuf + (size_t)r * n;
        for (int c = 0; c < nc; c += 6) {
            const int mc = nc - c < 6 ? nc - c : 6;
            exact_tile_avx2_1row(wr, x + (size_t)c * x_stride, x_stride,
                                 mc, n, scale, y + (size_t)c * y_stride + r, y_stride);
        }
    }
}
bool vec_dot_exact_tile_ok(int type, int n) {
    return type == T_BF16 && n > 0;
}
#elif !defined(RUNNER_CANON_KERNELS) && RUNNER_NEON
static inline __attribute__((always_inline)) void exact_tile_neon_2x3(
        const float *w0, const float *w1, const float *x, size_t x_stride,
        int n, float scale, float *yc0, float *yc1, float *yc2) {
    float32x4_t a[2][3][4];
    for (int rr = 0; rr < 2; rr++)
        for (int cc = 0; cc < 3; cc++)
            for (int q = 0; q < 4; q++) a[rr][cc][q] = vdupq_n_f32(0);
    const float *wptrs[2] = { w0, w1 };
    const float *xptrs[3] = { x, x + x_stride, x + 2 * x_stride };
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        for (int q = 0; q < 4; q++) {
            const int off = i + 4 * q;
            const float32x4_t xv0 = vld1q_f32(xptrs[0] + off);
            const float32x4_t xv1 = vld1q_f32(xptrs[1] + off);
            const float32x4_t xv2 = vld1q_f32(xptrs[2] + off);
            const float32x4_t wv0 = vld1q_f32(w0 + off);
            const float32x4_t wv1 = vld1q_f32(w1 + off);
            a[0][0][q] = vfmaq_f32(a[0][0][q], wv0, xv0);
            a[0][1][q] = vfmaq_f32(a[0][1][q], wv0, xv1);
            a[0][2][q] = vfmaq_f32(a[0][2][q], wv0, xv2);
            a[1][0][q] = vfmaq_f32(a[1][0][q], wv1, xv0);
            a[1][1][q] = vfmaq_f32(a[1][1][q], wv1, xv1);
            a[1][2][q] = vfmaq_f32(a[1][2][q], wv1, xv2);
        }
    }
    float *yptrs[3] = { yc0, yc1, yc2 };
    for (int rr = 0; rr < 2; rr++)
        for (int cc = 0; cc < 3; cc++) {
            float s = f32_dot_tail(vaddvq_f32(vaddq_f32(vaddq_f32(a[rr][cc][0], a[rr][cc][1]),
                                                         vaddq_f32(a[rr][cc][2], a[rr][cc][3]))),
                                   wptrs[rr], xptrs[cc], i, n);
            yptrs[cc][rr] = s * scale;
        }
}
static inline __attribute__((always_inline)) void exact_tile_neon_1xK(
        const float *w, const float *x, size_t x_stride, int mc, int n,
        float scale, float *y_r, size_t y_stride) {
    float32x4_t a[4][4];
    for (int c = 0; c < mc; c++)
        for (int q = 0; q < 4; q++) a[c][q] = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t wv[4] = {
            vld1q_f32(w + i), vld1q_f32(w + i + 4), vld1q_f32(w + i + 8), vld1q_f32(w + i + 12)
        };
        for (int c = 0; c < mc; c++) {
            const float *xp = x + (size_t)c * x_stride + i;
            for (int q = 0; q < 4; q++)
                a[c][q] = vfmaq_f32(a[c][q], wv[q], vld1q_f32(xp + 4 * q));
        }
    }
    for (int c = 0; c < mc; c++) {
        float s = f32_dot_tail(vaddvq_f32(vaddq_f32(vaddq_f32(a[c][0], a[c][1]), vaddq_f32(a[c][2], a[c][3]))),
                               w, x + (size_t)c * x_stride, i, n);
        y_r[(size_t)c * y_stride] = s * scale;
    }
}
static void exact_tile_block(const float *tbuf, int ng, const float *x, size_t x_stride,
                             int nc, int n, float scale, float *y, size_t y_stride) {
    int r = 0;
    for (; r + 2 <= ng; r += 2) {
        const float *w0 = tbuf + (size_t)r * n;
        int c = 0;
        for (; c + 3 <= nc; c += 3) {
            float *yc0 = y + (size_t)c * y_stride + r;
            exact_tile_neon_2x3(w0, w0 + n, x + (size_t)c * x_stride, x_stride, n, scale,
                                yc0, yc0 + y_stride, yc0 + 2 * y_stride);
        }
        if (c < nc) {
            const int rem = nc - c;
            for (int rr = 0; rr < 2; rr++)
                exact_tile_neon_1xK(w0 + (size_t)rr * n, x + (size_t)c * x_stride, x_stride,
                                    rem, n, scale, y + (size_t)c * y_stride + r + rr, y_stride);
        }
    }
    for (; r < ng; r++) {
        const float *wr = tbuf + (size_t)r * n;
        for (int c = 0; c < nc; c += 4) {
            const int mc = nc - c < 4 ? nc - c : 4;
            exact_tile_neon_1xK(wr, x + (size_t)c * x_stride, x_stride,
                                mc, n, scale, y + (size_t)c * y_stride + r, y_stride);
        }
    }
}
bool vec_dot_exact_tile_ok(int type, int n) {
    return (type == T_BF16 && n > 0) || (type == T_NVFP4 && n > 0 && (n % QK_NVFP4) == 0);
}
static void dq_nvfp4_unscaled_row(const block_nvfp4 *b, int n, float *w, float *d) {
    for (int i = 0; i < n / QK_NVFP4; i++) {
        for (int h = 0; h < 2; h++) {
            int8x16_t e, o;
            nvfp4_subs_neon(b[i].qs + 16 * h, &e, &o);
            float32x4_t f[4];
            i8_to_f32x4(e, f);
            for (int q = 0; q < 4; q++) vst1q_f32(w + i * QK_NVFP4 + 32 * h + 4 * q, f[q]);
            i8_to_f32x4(o, f);
            for (int q = 0; q < 4; q++) vst1q_f32(w + i * QK_NVFP4 + 32 * h + 16 + 4 * q, f[q]);
            d[i * 4 + 2 * h]     = g_ue4m3_half[b[i].d[2 * h]];
            d[i * 4 + 2 * h + 1] = g_ue4m3_half[b[i].d[2 * h + 1]];
        }
    }
}
static inline __attribute__((always_inline)) void exact_tile_nvfp4_neon_2x4(
        const float *w0, const float *d0, const float *w1, const float *d1,
        const float *x, size_t x_stride, int n, float scale,
        float *yc0, float *yc1, float *yc2, float *yc3) {
    float32x4_t a0[2][4], a1[2][4];
    for (int rr = 0; rr < 2; rr++)
        for (int cc = 0; cc < 4; cc++) {
            a0[rr][cc] = vdupq_n_f32(0);
            a1[rr][cc] = vdupq_n_f32(0);
        }
    const float *xp[4] = { x, x + x_stride, x + 2 * x_stride, x + 3 * x_stride };
    for (int k = 0, s = 0; k < n; k += 32, s += 2) {
        const float de0 = d0[s], de1 = d1[s];
        const float32x4_t w0e[4] = { vld1q_f32(w0 + k), vld1q_f32(w0 + k + 4), vld1q_f32(w0 + k + 8), vld1q_f32(w0 + k + 12) };
        const float32x4_t w1e[4] = { vld1q_f32(w1 + k), vld1q_f32(w1 + k + 4), vld1q_f32(w1 + k + 8), vld1q_f32(w1 + k + 12) };
        for (int cc = 0; cc < 4; cc++) {
            const float32x4_t xv0 = vld1q_f32(xp[cc] + k), xv1 = vld1q_f32(xp[cc] + k + 4);
            const float32x4_t xv2 = vld1q_f32(xp[cc] + k + 8), xv3 = vld1q_f32(xp[cc] + k + 12);
            float32x4_t t0 = vmulq_f32(w0e[0], xv0), t1 = vmulq_f32(w0e[1], xv1);
            t0 = vfmaq_f32(t0, w0e[2], xv2); t1 = vfmaq_f32(t1, w0e[3], xv3);
            a0[0][cc] = vfmaq_n_f32(a0[0][cc], vaddq_f32(t0, t1), de0);
            t0 = vmulq_f32(w1e[0], xv0); t1 = vmulq_f32(w1e[1], xv1);
            t0 = vfmaq_f32(t0, w1e[2], xv2); t1 = vfmaq_f32(t1, w1e[3], xv3);
            a0[1][cc] = vfmaq_n_f32(a0[1][cc], vaddq_f32(t0, t1), de1);
        }
        const float do0 = d0[s + 1], do1 = d1[s + 1];
        const float32x4_t w0o[4] = { vld1q_f32(w0 + k + 16), vld1q_f32(w0 + k + 20), vld1q_f32(w0 + k + 24), vld1q_f32(w0 + k + 28) };
        const float32x4_t w1o[4] = { vld1q_f32(w1 + k + 16), vld1q_f32(w1 + k + 20), vld1q_f32(w1 + k + 24), vld1q_f32(w1 + k + 28) };
        for (int cc = 0; cc < 4; cc++) {
            const float32x4_t xv0 = vld1q_f32(xp[cc] + k + 16), xv1 = vld1q_f32(xp[cc] + k + 20);
            const float32x4_t xv2 = vld1q_f32(xp[cc] + k + 24), xv3 = vld1q_f32(xp[cc] + k + 28);
            float32x4_t t0 = vmulq_f32(w0o[0], xv0), t1 = vmulq_f32(w0o[1], xv1);
            t0 = vfmaq_f32(t0, w0o[2], xv2); t1 = vfmaq_f32(t1, w0o[3], xv3);
            a1[0][cc] = vfmaq_n_f32(a1[0][cc], vaddq_f32(t0, t1), do0);
            t0 = vmulq_f32(w1o[0], xv0); t1 = vmulq_f32(w1o[1], xv1);
            t0 = vfmaq_f32(t0, w1o[2], xv2); t1 = vfmaq_f32(t1, w1o[3], xv3);
            a1[1][cc] = vfmaq_n_f32(a1[1][cc], vaddq_f32(t0, t1), do1);
        }
    }
    float *yp[4] = { yc0, yc1, yc2, yc3 };
    for (int rr = 0; rr < 2; rr++)
        for (int cc = 0; cc < 4; cc++)
            yp[cc][rr] = vaddvq_f32(vaddq_f32(a0[rr][cc], a1[rr][cc])) * scale;
}
static inline __attribute__((always_inline)) void exact_tile_nvfp4_neon_1xK(
        const float *w, const float *d, const float *x, size_t x_stride, int mc,
        int n, float scale, float *y_r, size_t y_stride) {
    float32x4_t a0[4], a1[4];
    for (int c = 0; c < mc; c++) { a0[c] = vdupq_n_f32(0); a1[c] = vdupq_n_f32(0); }
    for (int k = 0, s = 0; k < n; k += 32, s += 2) {
        const float d0 = d[s], d1 = d[s + 1];
        const float32x4_t we[4] = { vld1q_f32(w + k), vld1q_f32(w + k + 4), vld1q_f32(w + k + 8), vld1q_f32(w + k + 12) };
        const float32x4_t wo[4] = { vld1q_f32(w + k + 16), vld1q_f32(w + k + 20), vld1q_f32(w + k + 24), vld1q_f32(w + k + 28) };
        for (int c = 0; c < mc; c++) {
            const float *xp = x + (size_t)c * x_stride + k;
            a0[c] = vfmaq_n_f32(a0[c], dot16f(we, xp),      d0);
            a1[c] = vfmaq_n_f32(a1[c], dot16f(wo, xp + 16), d1);
        }
    }
    for (int c = 0; c < mc; c++) y_r[(size_t)c * y_stride] = vaddvq_f32(vaddq_f32(a0[c], a1[c])) * scale;
}
static void exact_tile_nvfp4_block(const float *wbuf, const float *dbuf, int ng, const float *x,
                                   size_t x_stride, int nc, int n, float scale, float *y, size_t y_stride) {
    const int nsub = n / QK_NVFP4_SUB;
    int r = 0;
    for (; r + 2 <= ng; r += 2) {
        const float *w0 = wbuf + (size_t)r * n, *d0 = dbuf + (size_t)r * nsub;
        int c = 0;
        for (; c + 4 <= nc; c += 4) {
            float *yc0 = y + (size_t)c * y_stride + r;
            exact_tile_nvfp4_neon_2x4(w0, d0, w0 + n, d0 + nsub, x + (size_t)c * x_stride, x_stride,
                                      n, scale, yc0, yc0 + y_stride, yc0 + 2 * y_stride, yc0 + 3 * y_stride);
        }
        if (c < nc)
            for (int rr = 0; rr < 2; rr++)
                exact_tile_nvfp4_neon_1xK(w0 + (size_t)rr * n, d0 + (size_t)rr * nsub,
                                          x + (size_t)c * x_stride, x_stride, nc - c, n, scale,
                                          y + (size_t)c * y_stride + r + rr, y_stride);
    }
    for (; r < ng; r++) {
        const float *wr = wbuf + (size_t)r * n, *dr = dbuf + (size_t)r * nsub;
        for (int c = 0; c < nc; c += 4) {
            const int mc = nc - c < 4 ? nc - c : 4;
            exact_tile_nvfp4_neon_1xK(wr, dr, x + (size_t)c * x_stride, x_stride,
                                      mc, n, scale, y + (size_t)c * y_stride + r, y_stride);
        }
    }
}
#else
static void exact_tile_block(const float *tbuf, int ng, const float *x, size_t x_stride,
                             int nc, int n, float scale, float *y, size_t y_stride) {
    (void)tbuf; (void)ng; (void)x; (void)x_stride; (void)nc; (void)n; (void)scale; (void)y; (void)y_stride;
}
bool vec_dot_exact_tile_ok(int type, int n) {
    (void)type; (void)n;
    return false;
}
#endif

void vec_dot_exact_tile(int type, const void *row_base, size_t row_bytes, int nr,
                        const float *x, size_t x_stride, int nb, int n,
                        float scale, float *y, size_t y_stride) {
    const unsigned char *base = row_base;
    if (nb >= 1 && nr >= 1 && vec_dot_exact_tile_ok(type, n)) {
        const int r_grp = nr < VEC_DOT_EXACT_TILE_ROWS ? nr : VEC_DOT_EXACT_TILE_ROWS;
        const int tcols = n > 2048 ? 16 : 32;
#if !defined(RUNNER_CANON_KERNELS) && RUNNER_NEON
        if (type == T_NVFP4) {
            const int nsub = n / QK_NVFP4_SUB;
            float *tbuf = tile_scratch_get((size_t)r_grp * (size_t)(n + nsub));
            if (tbuf) {
                float *dbuf = tbuf + (size_t)r_grp * n;
                atomic_fetch_add_explicit(&g_vdet_cols, (unsigned long)nb, memory_order_relaxed);
                for (int r0 = 0; r0 < nr; r0 += r_grp) {
                    const int ng = nr - r0 < r_grp ? nr - r0 : r_grp;
                    for (int rr = 0; rr < ng; rr++)
                        dq_nvfp4_unscaled_row((const block_nvfp4 *)(base + (size_t)(r0 + rr) * row_bytes),
                                              n, tbuf + (size_t)rr * n, dbuf + (size_t)rr * nsub);
                    for (int c0 = 0; c0 < nb; c0 += tcols) {
                        const int nc = nb - c0 < tcols ? nb - c0 : tcols;
                        exact_tile_nvfp4_block(tbuf, dbuf, ng, x + (size_t)c0 * x_stride, x_stride,
                                               nc, n, scale, y + (size_t)c0 * y_stride + r0, y_stride);
                    }
                }
                return;
            }
        } else
#endif
        {
            float *tbuf = tile_scratch_get((size_t)r_grp * (size_t)n);
            if (tbuf) {
                atomic_fetch_add_explicit(&g_vdet_cols, (unsigned long)nb, memory_order_relaxed);
                for (int r0 = 0; r0 < nr; r0 += r_grp) {
                    const int ng = nr - r0 < r_grp ? nr - r0 : r_grp;
                    for (int rr = 0; rr < ng; rr++)
                        dequant_row(type, base + (size_t)(r0 + rr) * row_bytes,
                                    tbuf + (size_t)rr * n, n);
                    for (int c0 = 0; c0 < nb; c0 += tcols) {
                        const int nc = nb - c0 < tcols ? nb - c0 : tcols;
                        exact_tile_block(tbuf, ng, x + (size_t)c0 * x_stride, x_stride,
                                         nc, n, scale, y + (size_t)c0 * y_stride + r0, y_stride);
                    }
                }
                return;
            }
        }
    }
    for (int r = 0; r < nr; r++) {
        const void *row = base + (size_t)r * row_bytes;
        for (int c0 = 0; c0 < nb; c0 += VEC_DOT_MULTI_MAX) {
            int nc = nb - c0 < VEC_DOT_MULTI_MAX ? nb - c0 : VEC_DOT_MULTI_MAX;
            float out[VEC_DOT_MULTI_MAX];
            if (nc == 1) out[0] = vec_dot(type, row, x + (size_t)c0 * x_stride, n);
            else {
                const float *xs[VEC_DOT_MULTI_MAX];
                for (int k = 0; k < nc; k++) xs[k] = x + (size_t)(c0 + k) * x_stride;
                vec_dot_multi(type, row, xs, nc, n, out);
            }
            for (int k = 0; k < nc; k++) y[(size_t)(c0 + k) * y_stride + (size_t)r] = out[k] * scale;
        }
    }
}

// The AVX2 multi-column dots keep one accumulator per column in an array
// indexed by the column count; with the count a runtime value the compiler
// keeps that array in memory. Each count from two to seven gets its own
// inlined copy with the count a literal, so the loops unroll and the
// accumulators stay in registers: Q4_K, 256 rows of 4,096 on an i7-7700K
// (GCC 16, x86-64-v3) +13% at two columns, +27% at four, +2% at eight (left
// at the runtime count). The same operations per column either way. NEON
// measured no consistent gain (an M1: +5% at two, -4% at four) and keeps the
// runtime count.
#define AVX2_MULTI(fn, row, xs, nc, n, out) do { switch (nc) {                 \
    case 2: fn(row, xs, 2, n, out); break; case 3: fn(row, xs, 3, n, out); break; \
    case 4: fn(row, xs, 4, n, out); break; case 5: fn(row, xs, 5, n, out); break; \
    case 6: fn(row, xs, 6, n, out); break; case 7: fn(row, xs, 7, n, out); break; \
    default: fn(row, xs, nc, n, out); } } while (0)

void vec_dot_multi(int type, const void *row, const float *const *xs, int nc,
                   int n, float *out) {
    if (nc < 1) return;
    atomic_fetch_add_explicit(&g_vdm_calls, 1, memory_order_relaxed);
    if (nc > VEC_DOT_MULTI_MAX) {
        // never asked for (mv_rows caps its columns at this); stay correct anyway
        for (int c = 0; c < nc; c++) out[c] = vec_dot(type, row, xs[c], n);
        return;
    }
#ifndef RUNNER_CANON_KERNELS
    switch (type) {
#if RUNNER_AVX2
#if defined(__AVX512F__)
        case T_Q8_0:    if (nc == 8) { dot_q8_0_avx512_multi(row, xs, 8, n, out); return; }
                        AVX2_MULTI(dot_q8_0_avx512_multi, row, xs, nc, n, out);  return;
#else
        case T_Q8_0:    AVX2_MULTI(dot_q8_0_avx2_multi, row, xs, nc, n, out);    return;
#endif
        case T_Q4_0:    AVX2_MULTI(dot_q4_0_avx2_multi, row, xs, nc, n, out);    return;
        case T_MXFP4:   AVX2_MULTI(dot_mxfp4_avx2_multi, row, xs, nc, n, out);   return;
        case T_NVFP4:
#if defined(__AVX512F__)
            if (nc == 1) { out[0] = dot_nvfp4_avx512(row, xs[0], n); return; }
            if (nc == 8) { dot_nvfp4_avx512_multi(row, xs, 8, n, out); return; }
            AVX2_MULTI(dot_nvfp4_avx512_multi, row, xs, nc, n, out);
#else
            if (nc == 1) { out[0] = dot_nvfp4_avx2(row, xs[0], n); return; }
            if (nc == 8) { dot_nvfp4_avx2_multi(row, xs, 8, n, out); return; }
            AVX2_MULTI(dot_nvfp4_avx2_multi, row, xs, nc, n, out);
#endif
            return;
        case T_IQ4_NL:  AVX2_MULTI(dot_iq4_nl_avx2_multi, row, xs, nc, n, out);  return;
        case T_IQ4_XS:  AVX2_MULTI(dot_iq4_xs_avx2_multi, row, xs, nc, n, out);  return;
        case T_Q2_0:    AVX2_MULTI(dot_q2_0_avx2_multi, row, xs, nc, n, out);    return;
        case T_IQ3_XXS: AVX2_MULTI(dot_iq3_xxs_avx2_multi, row, xs, nc, n, out); return;
        case T_IQ3_S:   AVX2_MULTI(dot_iq3_s_avx2_multi, row, xs, nc, n, out);   return;
#if defined(__AVX512F__)
        case T_BF16:    if (nc == 8) { dot_bf16_avx512_multi(row, xs, 8, n, out); return; }
                        AVX2_MULTI(dot_bf16_avx512_multi, row, xs, nc, n, out);  return;
#else
        case T_BF16:    AVX2_MULTI(dot_bf16_avx2_multi, row, xs, nc, n, out);    return;
#endif
        case T_Q3_K:    AVX2_MULTI(dot_q3_K_avx2_multi, row, xs, nc, n, out);    return;
        case T_Q4_K:    AVX2_MULTI(dot_q4_K_avx2_multi, row, xs, nc, n, out);    return;
        case T_Q5_K:    AVX2_MULTI(dot_q5_K_avx2_multi, row, xs, nc, n, out);    return;
        case T_Q6_K:    AVX2_MULTI(dot_q6_K_avx2_multi, row, xs, nc, n, out);    return;
#elif RUNNER_NEON
        case T_Q8_0:    dot_q8_0_neon_multi(row, xs, nc, n, out);    return;
        case T_Q4_0:    dot_q4_0_neon_multi(row, xs, nc, n, out);    return;
        case T_MXFP4:   dot_mxfp4_neon_multi(row, xs, nc, n, out);   return;
        case T_NVFP4:
            if (nc == 1) { out[0] = dot_nvfp4_neon(row, xs[0], n); return; }
            dot_nvfp4_neon_multi(row, xs, nc, n, out);
            return;
        case T_IQ4_NL:  dot_iq4_nl_neon_multi(row, xs, nc, n, out);  return;
        case T_IQ4_XS:  dot_iq4_xs_neon_multi(row, xs, nc, n, out);  return;
        case T_Q2_0:    dot_q2_0_neon_multi(row, xs, nc, n, out);    return;
        case T_BF16:    dot_bf16_neon_multi(row, xs, nc, n, out);    return;
        case T_Q3_K:    dot_q3_K_neon_multi(row, xs, nc, n, out);    return;
        case T_Q4_K:    dot_q4_K_neon_multi(row, xs, nc, n, out);    return;
        case T_Q5_K:    dot_q5_K_neon_multi(row, xs, nc, n, out);    return;
        case T_Q6_K:    dot_q6_K_neon_multi(row, xs, nc, n, out);    return;
        case T_IQ3_XXS: dot_iq3_xxs_neon_multi(row, xs, nc, n, out); return;
        case T_IQ3_S:   dot_iq3_s_neon_multi(row, xs, nc, n, out);   return;
#endif
        // the types vec_dot sends down its generic dequant-per-block route
        case T_Q2_K:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
        case T_IQ1_S: case T_IQ1_M:
#if !RUNNER_AVX2 && !RUNNER_NEON
        case T_Q3_K:
        case T_IQ4_NL: case T_IQ4_XS: case T_Q2_0: case T_IQ3_XXS: case T_IQ3_S:
#endif
            dot_generic_multi(type, row, xs, nc, n, out);
            return;
        default:
            break;
    }
#endif
    atomic_fetch_add_explicit(&g_vdm_fallbacks, (unsigned long)nc, memory_order_relaxed);
    for (int c = 0; c < nc; c++) out[c] = vec_dot(type, row, xs[c], n);
}

// --------------------------------------------------- fused int8 dot (lever 1)
//
// 16-element int8 activation blocks (scale + quant sum per block), shared by
// the opt-in int8 prefill tiles (RUNNER_CPU_I8_PREFILL, R3.1.5 B). Quantizing
// activations cannot be bit-identical to f32 vec_dot, so prefill tiles stay
// opt-in. (The decode int8 dot route RUNNER_CPU_I8 was retired in R3.84.)

#define I8A_QK 16
typedef struct { float d; int32_t s; int8_t qs[I8A_QK]; } block_i8a;

// arm64 with the dot-product extension (Armv8.4, every Apple M-series core):
// SDOT multiplies 16 signed byte pairs into four int32 lanes for the int8
// prefill tiles below.
#if RUNNER_NEON && defined(__ARM_FEATURE_DOTPROD) && !defined(RUNNER_CANON_KERNELS)
#define RUNNER_I8_NEON 1
#endif

size_t i8_act_size(int n) {
    return (size_t)(n / I8A_QK) * sizeof(block_i8a);
}

// RUNNER_CPU_I8_PREFILL (R3.1.5 B): batches of MV_SMALL_BATCH or more columns
// (prefill, chunked scoring) take the int8 tiles, activations quantized once
// a matvec. Off by default because activation rounding moves logits away from
// the f32 route.
static _Atomic int g_i8p_env = -1;

// Only where the vector kernel exists (arm64 with the dot-product extension):
// elsewhere the flag is ignored with one notice, since the scalar twin is a
// test oracle, not a prefill route. An x86 kernel is the follow-up.
bool i8_prefill_enabled(void) {
    if (g_i8p_env < 0) {
        const char *e = getenv("RUNNER_CPU_I8_PREFILL");
        int on = e && *e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
#if !RUNNER_I8_NEON
        if (on)
            fprintf(stderr, "RUNNER_CPU_I8_PREFILL: no int8 prefill kernel on this "
                    "build (arm64 with the dot-product extension only); ignored\n");
        on = 0;
#endif
        g_i8p_env = on;
    }
    return g_i8p_env != 0;
}

// Counted where the activations are quantized: once per matvec, never in the
// per-row hot loop. It is still shared across threads — `--parallel N` runs N
// slot threads and each calls matvec_b for its own request — so the increment
// is atomic. Relaxed: nothing orders anything against this counter, it is read
// once by the tolerance gate to prove the fused route was actually taken.
static _Atomic unsigned long g_i8_dispatches = 0;
unsigned long i8_dot_dispatches(void) {
    return atomic_load_explicit(&g_i8_dispatches, memory_order_relaxed);
}

// Quantize an activation row into 16-element int8 blocks, carrying each
// block's quant sum. The rounding is defined as
//     trunc(fma(x, 1/d, copysign(0.5, x)))
// — round-half-away-from-zero, computed with a SINGLE rounding — so the
// vectorized and scalar bodies below are byte-identical block for block
// (test_quants_simd asserts it). The single-rounding form is what makes that
// hold: `roundf(x * id)` rounds twice and a fused multiply-add cannot
// reproduce it near a tie, and a route whose activation rounding shifted with
// the build's vector width would not be reproducible.
void i8_quant_act(const float *x, void *dst, int n) {
    block_i8a *b = dst;
    atomic_fetch_add_explicit(&g_i8_dispatches, 1, memory_order_relaxed);
#if RUNNER_AVX2
    // trunc(v + copysign(0.5, v)) is round-half-away-from-zero — the exact
    // semantics of the scalar roundf below, ties included, so the two paths
    // produce identical blocks and the route is reproducible across builds.
    const __m256 sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x80000000));
    const __m256 half = _mm256_set1_ps(0.5f);
    for (int i = 0; i < n / I8A_QK; i++, b++, x += I8A_QK) {
        __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8);
        __m256 mx = _mm256_max_ps(_mm256_andnot_ps(sign, v0),
                                  _mm256_andnot_ps(sign, v1));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx),
                               _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float d = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        b->d = d;
        __m256 sc = _mm256_set1_ps(id);
        __m256i q0 = _mm256_cvttps_epi32(_mm256_fmadd_ps(v0, sc,
                        _mm256_or_ps(_mm256_and_ps(v0, sign), half)));
        __m256i q1 = _mm256_cvttps_epi32(_mm256_fmadd_ps(v1, sc,
                        _mm256_or_ps(_mm256_and_ps(v1, sign), half)));
        // sum before the narrowing packs: int32 lanes are already the quants
        __m256i sv = _mm256_add_epi32(q0, q1);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sv),
                                   _mm256_extracti128_si256(sv, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        b->s = _mm_cvtsi128_si32(s4);
        // packs are lane-wise: restore q0[0..7],q1[0..7] after narrowing.
        __m256i p01 = _mm256_packs_epi32(q0, q1);
        __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p01),
                                     _mm256_extracti128_si256(p01, 1));
        p8 = _mm_shuffle_epi32(p8, 0xD8);
        _mm_storeu_si128((__m128i *)b->qs, p8);
    }
#elif RUNNER_NEON
    // the scalar body's arithmetic lane for lane: max |x| (exact in any
    // order), one fused x * id + copysign(0.5, x), truncation toward zero
    const uint32x4_t sign = vdupq_n_u32(0x80000000u);
    const float32x4_t half = vdupq_n_f32(0.5f);
    for (int i = 0; i < n / I8A_QK; i++, b++, x += I8A_QK) {
        float32x4_t v[4] = { vld1q_f32(x), vld1q_f32(x + 4), vld1q_f32(x + 8), vld1q_f32(x + 12) };
        float32x4_t mx = vmaxq_f32(vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])),
                                   vmaxq_f32(vabsq_f32(v[2]), vabsq_f32(v[3])));
        float amax = vmaxvq_f32(mx);
        float d = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        b->d = d;
        const float32x4_t idv = vdupq_n_f32(id);
        int32x4_t q[4], sum = vdupq_n_s32(0);
        for (int k = 0; k < 4; k++) {
            float32x4_t hs = vbslq_f32(sign, v[k], half);   // copysign(0.5, v)
            q[k] = vcvtq_s32_f32(vfmaq_f32(hs, v[k], idv));
            sum = vaddq_s32(sum, q[k]);
        }
        b->s = vaddvq_s32(sum);
        int16x8_t p0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
        int16x8_t p1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
        vst1q_s8(b->qs, vcombine_s8(vmovn_s16(p0), vmovn_s16(p1)));
    }
#else
    for (int i = 0; i < n / I8A_QK; i++, b++, x += I8A_QK) {
        float amax = 0;
        for (int j = 0; j < I8A_QK; j++) {
            float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        b->d = d;
        int32_t s = 0;
        for (int j = 0; j < I8A_QK; j++) {
            int8_t q = (int8_t)fmaf(x[j], id, copysignf(0.5f, x[j]));
            b->qs[j] = q;
            s += q;
        }
        b->s = s;
    }
#endif
}

// ------------------------------------------- int8 prefill tiles (R3.1.5 B)
//
// Batches of MV_SMALL_BATCH or more columns under RUNNER_CPU_I8_PREFILL. Four
// weight rows are repacked once into int8 codes with one scale d and one
// offset m per 16 elements and row, which every type taken here reduces to:
//     Q8_0  w = q * d                 Q4_0  w = (nib - 8) * d
//     Q4_K  w = nib * d*sc - dmin*mn  Q6_K  w = q6 * d*sc   (q6 in -32..31)
// so a row's dot against one 16-element activation block b is
//     d[r] * dx_b * isum(r, b)  +  m[r] * dx_b * sx_b
// with isum the int8 dot of the codes with the block's quants and sx_b their
// sum (i8_quant_act's s). The interleave
// stores four rows' four consecutive codes in each 4-byte group of a 16-byte
// vector, so SDOT by lane computes four rows against one activation block in
// four instructions. The scale companion of a tensor folds into d and m.
//
// Pack layout for n elements, nb = n / 16 blocks:
//   int8  q[nb][4][16]   q[b][v][4r + t] = code of row r, element 16b + 4v + t
//   float d[nb][4], m[nb][4]
//   int   has_min        (0 when every m is zero: Q8_0, Q4_0, Q6_K)
typedef struct { int32_t has_min; int32_t pad[3]; } i8t_head;

bool i8_tile_ok(int type, int n) {
    switch (type) {
        case T_Q8_0:
        case T_Q4_0: return n % QK == 0;
        case T_Q4_K:
        case T_Q6_K: return n % QK_K == 0;
        default:     return false;
    }
}

// the pack, then the scratch one row decodes into (n codes, 2 x n / 16 floats)
size_t i8_tile_size(int n) {
    size_t nb = (size_t)(n / 16);
    return sizeof(i8t_head) + nb * (64 + 2 * 4 * sizeof(float)) +
           (size_t)n + 2 * nb * sizeof(float);
}

// One row as int8 codes and per-16 scales and offsets.
static void i8t_row(int type, const void *row, int n, float scale,
                    int8_t *c, float *d16, float *m16) {
    switch (type) {
    case T_Q8_0: {
        const block_q8_0 *b = row;
        for (int i = 0; i < n / QK; i++, b++) {
            memcpy(c + i * QK, b->qs, QK);
            d16[2 * i] = d16[2 * i + 1] = f16_to_f32(b->d) * scale;
            m16[2 * i] = m16[2 * i + 1] = 0.0f;
        }
        break;
    }
    case T_Q4_0: {
        const block_q4_0 *b = row;
        for (int i = 0; i < n / QK; i++, b++) {
            for (int j = 0; j < 16; j++) {
                c[i * QK + j]      = (int8_t)((b->qs[j] & 0xF) - 8);
                c[i * QK + j + 16] = (int8_t)((b->qs[j] >> 4) - 8);
            }
            d16[2 * i] = d16[2 * i + 1] = f16_to_f32(b->d) * scale;
            m16[2 * i] = m16[2 * i + 1] = 0.0f;
        }
        break;
    }
    case T_Q4_K: {
        const block_q4_K *b = row;
        for (int i = 0; i < n / QK_K; i++, b++) {
            float d = f16_to_f32(b->d) * scale, dmin = f16_to_f32(b->dmin) * scale;
            const uint8_t *q = b->qs;
            int8_t *cc = c + i * QK_K;
            float *dd = d16 + i * (QK_K / 16), *mm = m16 + i * (QK_K / 16);
            for (int j = 0, is = 0; j < QK_K / 64; j++, is += 2, q += 32) {
                uint8_t sc, mn;
                get_scale_min_k4(is, b->scales, &sc, &mn);
                dd[4 * j] = dd[4 * j + 1] = d * sc;
                mm[4 * j] = mm[4 * j + 1] = -dmin * mn;
                get_scale_min_k4(is + 1, b->scales, &sc, &mn);
                dd[4 * j + 2] = dd[4 * j + 3] = d * sc;
                mm[4 * j + 2] = mm[4 * j + 3] = -dmin * mn;
                for (int l = 0; l < 32; l++) {
                    cc[64 * j + l]      = (int8_t)(q[l] & 0xF);
                    cc[64 * j + l + 32] = (int8_t)(q[l] >> 4);
                }
            }
        }
        break;
    }
    case T_Q6_K: {
        const block_q6_K *b = row;
        for (int i = 0; i < n / QK_K; i++, b++) {
            float d = f16_to_f32(b->d) * scale;
            const uint8_t *ql = b->ql, *qh = b->qh;
            int8_t *cc = c + i * QK_K;
            for (int k = 0; k < QK_K / 16; k++) {
                d16[i * (QK_K / 16) + k] = d * b->scales[k];
                m16[i * (QK_K / 16) + k] = 0.0f;
            }
            for (int half = 0; half < 2; half++, cc += 128, ql += 64, qh += 32)
                for (int l = 0; l < 32; l++) {
                    cc[l]      = (int8_t)(((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    cc[l + 32] = (int8_t)(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    cc[l + 64] = (int8_t)(((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                    cc[l + 96] = (int8_t)(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
        }
        break;
    }
    default: break;
    }
}

bool i8_tile_pack(int type, const void *const *rows, int n, float scale, void *pack) {
    if (!i8_tile_ok(type, n)) return false;
    int nb = n / 16;
    i8t_head *h = pack;
    int8_t *q = (int8_t *)(h + 1);
    float *d = (float *)(q + (size_t)nb * 64), *m = d + (size_t)nb * 4;
    float *d16 = m + (size_t)nb * 4, *m16 = d16 + nb;
    int8_t *c = (int8_t *)(m16 + nb);
    h->has_min = 0;
    for (int r = 0; r < I8_TILE_ROWS; r++) {
        i8t_row(type, rows[r], n, scale, c, d16, m16);
        // four codes a word: q[b][v][r] takes the row's word 4b + v (the
        // pack and its scratch are 4-byte aligned: a 16-byte head, then
        // multiples of 16 bytes and floats)
        uint32_t *qw = (uint32_t *)q;
        const uint32_t *cw = (const uint32_t *)c;
        for (int b = 0; b < nb; b++) {
            for (int v = 0; v < 4; v++)
                qw[(size_t)b * 16 + v * 4 + r] = cw[b * 4 + v];
            d[b * 4 + r] = d16[b];
            m[b * 4 + r] = m16[b];
            if (m16[b] != 0.0f) h->has_min = 1;
        }
    }
    return true;
}

// The reference kernel: per row, an exact int32 dot per block, then
//   acc = fma((float)isum, d * dx, acc);  acc = fma(m, dx * sx, acc)
// in block order. The NEON kernel is these operations lane for lane.
void i8_tile_dot_scalar(const void *pack, int n, const void *xq, size_t xq_stride,
                        int ncol, float *out, int ldo) {
    int nb = n / 16;
    const i8t_head *h = pack;
    const int8_t *q = (const int8_t *)(h + 1);
    const float *d = (const float *)(q + (size_t)nb * 64), *m = d + (size_t)nb * 4;
    for (int c = 0; c < ncol; c++) {
        const block_i8a *xb = (const block_i8a *)((const uint8_t *)xq + (size_t)c * xq_stride);
        for (int r = 0; r < I8_TILE_ROWS; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (int v = 0; v < 4; v++)
                    for (int t = 0; t < 4; t++)
                        isum += q[(size_t)b * 64 + v * 16 + r * 4 + t] * xb[b].qs[v * 4 + t];
                acc = fmaf((float)isum, d[b * 4 + r] * xb[b].d, acc);
                if (h->has_min)
                    acc = fmaf(m[b * 4 + r], xb[b].d * (float)xb[b].s, acc);
            }
            out[(size_t)r * ldo + c] = acc;
        }
    }
}

#if RUNNER_I8_NEON
// four rows against one activation block: four SDOTs by lane, then the
// block's scale (and offset) folded into the four rows' float accumulators
#define I8T_BLOCK(acc, xb)                                                       \
    do {                                                                         \
        int8x16_t xv = vld1q_s8((xb)->qs);                                       \
        int32x4_t s = vdotq_laneq_s32(vdupq_n_s32(0), w0, xv, 0);                \
        s = vdotq_laneq_s32(s, w1, xv, 1);                                       \
        s = vdotq_laneq_s32(s, w2, xv, 2);                                       \
        s = vdotq_laneq_s32(s, w3, xv, 3);                                       \
        acc = vfmaq_f32(acc, vcvtq_f32_s32(s), vmulq_n_f32(dv, (xb)->d));        \
        if (has_min)                                                             \
            acc = vfmaq_f32(acc, mv, vdupq_n_f32((xb)->d * (float)(xb)->s));     \
    } while (0)

void i8_tile_dot(const void *pack, int n, const void *xq, size_t xq_stride,
                 int ncol, float *out, int ldo) {
    int nb = n / 16;
    const i8t_head *h = pack;
    const int8_t *q = (const int8_t *)(h + 1);
    const float *d = (const float *)(q + (size_t)nb * 64), *m = d + (size_t)nb * 4;
    const bool has_min = h->has_min != 0;
    const float32x4_t zero = vdupq_n_f32(0);
    int c = 0;
    // four columns a pass share each block's weight loads
    for (; c + 4 <= ncol; c += 4) {
        const block_i8a *x0 = (const block_i8a *)((const uint8_t *)xq + (size_t)c * xq_stride);
        const block_i8a *x1 = (const block_i8a *)((const uint8_t *)x0 + xq_stride);
        const block_i8a *x2 = (const block_i8a *)((const uint8_t *)x1 + xq_stride);
        const block_i8a *x3 = (const block_i8a *)((const uint8_t *)x2 + xq_stride);
        float32x4_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        for (int b = 0; b < nb; b++) {
            const int8_t *qb = q + (size_t)b * 64;
            int8x16_t w0 = vld1q_s8(qb), w1 = vld1q_s8(qb + 16);
            int8x16_t w2 = vld1q_s8(qb + 32), w3 = vld1q_s8(qb + 48);
            float32x4_t dv = vld1q_f32(d + b * 4);
            float32x4_t mv = has_min ? vld1q_f32(m + b * 4) : zero;
            I8T_BLOCK(a0, &x0[b]);
            I8T_BLOCK(a1, &x1[b]);
            I8T_BLOCK(a2, &x2[b]);
            I8T_BLOCK(a3, &x3[b]);
        }
        float t[4][4];
        vst1q_f32(t[0], a0); vst1q_f32(t[1], a1); vst1q_f32(t[2], a2); vst1q_f32(t[3], a3);
        for (int r = 0; r < 4; r++)
            for (int k = 0; k < 4; k++) out[(size_t)r * ldo + c + k] = t[k][r];
    }
    for (; c < ncol; c++) {
        const block_i8a *x0 = (const block_i8a *)((const uint8_t *)xq + (size_t)c * xq_stride);
        float32x4_t a0 = zero;
        for (int b = 0; b < nb; b++) {
            const int8_t *qb = q + (size_t)b * 64;
            int8x16_t w0 = vld1q_s8(qb), w1 = vld1q_s8(qb + 16);
            int8x16_t w2 = vld1q_s8(qb + 32), w3 = vld1q_s8(qb + 48);
            float32x4_t dv = vld1q_f32(d + b * 4);
            float32x4_t mv = has_min ? vld1q_f32(m + b * 4) : zero;
            I8T_BLOCK(a0, &x0[b]);
        }
        float t[4];
        vst1q_f32(t, a0);
        for (int r = 0; r < 4; r++) out[(size_t)r * ldo + c] = t[r];
    }
}
#undef I8T_BLOCK
#else
void i8_tile_dot(const void *pack, int n, const void *xq, size_t xq_stride,
                 int ncol, float *out, int ldo) {
    i8_tile_dot_scalar(pack, n, xq, xq_stride, ncol, out, ldo);
}
#endif

// ---- K-quant int8 decode dot (R3.1.4) ----
// The decode matvec of Q4_K and Q6_K rows against activations quantized once
// per matvec into 256-element blocks: one float scale, the int8 values, and
// the sum of every 16 (block_i8k, llama.cpp's q8_K layout). Shape taken from
// llama.cpp b11748's ggml_vec_dot_q4_K_q8_K / ggml_vec_dot_q6_K_q8_K (AVX2):
// the weight block's scales and mins are unpacked ONCE per 256 into int16
// lanes; the products run maddubs (u8 weight x s8 activation, pairs to int16)
// then madd against the scales (pairs to int32), and the whole superblock
// accumulates in int32; a Q4_K block's mins and a Q6_K block's -32 offset
// come off the activation group sums. The existing int8 route
// (dot_q4_K_i8) takes 16-element activation blocks with a float scale each,
// so it converts and multiplies every 32 weights and unpacks scales in scalar
// code; on the i7-7700K it read 1.00x the float route on Qwen3-0.6B Q4_K_M.
// One difference from llama.cpp: each superblock's int32 sum is reduced
// exactly to a scalar before its single float multiply-add, in block order,
// so the AVX2 kernel and the scalar one below give the same bytes. That
// multiply-add is an explicit fmaf (i8k_acc) on both sides: written as
// acc += d * s, GCC at x86-64-v3 contracted the two functions' chains
// differently (-ffp-contract=fast is its default) and they parted in the last
// bit (CI, 2026-11-04); an fmaf rounds once wherever it compiles. The
// activations round as i8_quant_act does (single rounding, half away from
// zero), clamped to +-127 by the scale.
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; } block_i8k;

// resolved once, whichever thread asks first: the server's request threads
// all reach the matvec (a lazy -1 cache raced under TSan, test-decide-race)
static pthread_once_t g_i8k_once = PTHREAD_ONCE_INIT;
static int g_i8k_env;
static void i8k_env_init(void) {
    const char *e = getenv("RUNNER_CPU_I8K");
    g_i8k_env = e && *e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
#if !RUNNER_AVX2
    if (g_i8k_env)
        fprintf(stderr, "RUNNER_CPU_I8K: no K-quant int8 decode kernel on this build "
                "(AVX2 only); ignored\n");
    g_i8k_env = 0;
#endif
}
bool i8k_dot_enabled(void) {
    pthread_once(&g_i8k_once, i8k_env_init);
    return g_i8k_env != 0;
}

bool i8k_dot_ok(int type, int n) {
    return (type == T_Q4_K || type == T_Q6_K) && n % QK_K == 0;
}

size_t i8k_act_size(int n) { return (size_t)(n / QK_K) * sizeof(block_i8k); }

void i8k_quant_act(const float *x, void *dst, int n) {
    block_i8k *b = dst;
    for (int i = 0; i < n / QK_K; i++, b++, x += QK_K) {
        float amax = 0;
        for (int k = 0; k < QK_K; k++) {
            float a = fabsf(x[k]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
        b->d = d;
        for (int g = 0; g < QK_K / 16; g++) {
            int s = 0;
            for (int k = g * 16; k < g * 16 + 16; k++) {
                int v = (int)fmaf(x[k], id, copysignf(0.5f, x[k]));
                v = v > 127 ? 127 : v < -127 ? -127 : v;
                b->qs[k] = (int8_t)v;
                s += v;
            }
            b->bsums[g] = (int16_t)s;
        }
    }
}

// Q4_K's 12 scale bytes as eight 6-bit scales then eight 6-bit mins
static inline void q4k_unpack_scales(const uint8_t *s12, uint8_t out[16]) {
    uint32_t u[4];
    memcpy(u, s12, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
    uint32_t aux = u[1] & k1;
    u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
    u[2] = aux;
    u[0] &= k1;
    memcpy(out, u, 16);
}

// one superblock's contribution: d times the exact integer sum, rounded once
static inline float i8k_acc(float acc, float d, int32_t s) { return fmaf(d, (float)s, acc); }

static float dot_q4_K_i8k_scalar(const block_q4_K *b, const block_i8k *y, int n) {
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++, b++, y++) {
        uint8_t sm[16];
        q4k_unpack_scales(b->scales, sm);
        int32_t sumi = 0, summ = 0;
        for (int j = 0; j < QK_K / 64; j++) {
            int32_t lo = 0, hi = 0;
            for (int l = 0; l < 32; l++) {
                lo += (b->qs[32 * j + l] & 0xF) * y->qs[64 * j + l];
                hi += (b->qs[32 * j + l] >> 4) * y->qs[64 * j + 32 + l];
            }
            sumi += sm[2 * j] * lo + sm[2 * j + 1] * hi;
        }
        for (int g = 0; g < 8; g++) summ += sm[8 + g] * (y->bsums[2 * g] + y->bsums[2 * g + 1]);
        acc = i8k_acc(acc, y->d * f16_to_f32(b->d), sumi);
        acc = i8k_acc(acc, -(y->d * f16_to_f32(b->dmin)), summ);
    }
    return acc;
}

static float dot_q6_K_i8k_scalar(const block_q6_K *b, const block_i8k *y, int n) {
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++, b++, y++) {
        int32_t sumi = 0;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = b->ql + 64 * half, *qh = b->qh + 32 * half;
            const int8_t *sc = b->scales + 8 * half, *q8 = y->qs + 128 * half;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (ql[l] & 0xF) | ((qh[l] & 3) << 4);
                int q2 = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
                int q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                int q4 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                sumi += sc[is] * q1 * q8[l] + sc[is + 2] * q2 * q8[l + 32] +
                        sc[is + 4] * q3 * q8[l + 64] + sc[is + 6] * q4 * q8[l + 96];
            }
        }
        int32_t off = 0;
        for (int g = 0; g < 16; g++) off += b->scales[g] * y->bsums[g];
        sumi -= 32 * off;
        acc = i8k_acc(acc, y->d * f16_to_f32(b->d), sumi);
    }
    return acc;
}

#if RUNNER_AVX2
static inline int32_t hsum_i32x8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static float dot_q4_K_i8k(const block_q4_K *b, const block_i8k *y, int n) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++, b++, y++) {
        uint8_t sm[16];
        q4k_unpack_scales(b->scales, sm);
        const __m256i ms = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)sm));
        // the mins against the 32-element activation sums
        const __m256i bs = _mm256_loadu_si256((const __m256i *)y->bsums);
        const __m128i b32 = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
        __m128i m4s = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), b32);
        m4s = _mm_add_epi32(m4s, _mm_shuffle_epi32(m4s, 0x4E));
        m4s = _mm_add_epi32(m4s, _mm_shuffle_epi32(m4s, 0xB1));
        const int32_t summ = _mm_cvtsi128_si32(m4s);
        const __m128i sc128 = _mm256_castsi256_si128(ms);
        const __m256i scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        const uint8_t *q4 = b->qs;
        const int8_t *q8 = y->qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 64; j++) {
            // scale 2j for the low nibbles, 2j+1 for the high ones, every lane
            const __m256i sl = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short)(((4 * j + 1) << 8) | (4 * j))));
            const __m256i sh = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short)(((4 * j + 3) << 8) | (4 * j + 2))));
            const __m256i qb = _mm256_loadu_si256((const __m256i *)q4); q4 += 32;
            const __m256i ql = _mm256_and_si256(qb, m4);
            const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            __m256i pl = _mm256_maddubs_epi16(ql, _mm256_loadu_si256((const __m256i *)q8)); q8 += 32;
            __m256i ph = _mm256_maddubs_epi16(qh, _mm256_loadu_si256((const __m256i *)q8)); q8 += 32;
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_madd_epi16(sl, pl),
                                                           _mm256_madd_epi16(sh, ph)));
        }
        acc = i8k_acc(acc, y->d * f16_to_f32(b->d), hsum_i32x8(sumi));
        acc = i8k_acc(acc, -(y->d * f16_to_f32(b->dmin)), summ);
    }
    return acc;
}

static float dot_q6_K_i8k(const block_q6_K *b, const block_i8k *y, int n) {
    const __m256i m3 = _mm256_set1_epi8(3), m15 = _mm256_set1_epi8(15);
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++, b++, y++) {
        const __m128i sc8 = _mm_loadu_si128((const __m128i *)b->scales);
        const __m256i sc16 = _mm256_cvtepi8_epi16(sc8);
        const __m256i bs = _mm256_loadu_si256((const __m256i *)y->bsums);
        const int32_t off = hsum_i32x8(_mm256_madd_epi16(bs, sc16));
        const uint8_t *ql = b->ql, *qh = b->qh;
        const int8_t *q8 = y->qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 128; j++) {
            const __m256i l1 = _mm256_loadu_si256((const __m256i *)ql); ql += 32;
            const __m256i l2 = _mm256_loadu_si256((const __m256i *)ql); ql += 32;
            const __m256i h = _mm256_loadu_si256((const __m256i *)qh); qh += 32;
            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(h, m3), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(12)), 2);
            const __m256i h2 = _mm256_and_si256(h, _mm256_set1_epi8(48));
            const __m256i h3 = _mm256_srli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(-64)), 2);
            const __m256i w0 = _mm256_or_si256(_mm256_and_si256(l1, m15), h0);
            const __m256i w1 = _mm256_or_si256(_mm256_and_si256(l2, m15), h1);
            const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m15), h2);
            const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l2, 4), m15), h3);
            const __m256i w[4] = { w0, w1, w2, w3 };
            for (int k = 0; k < 4; k++) {
                // elements 0-15 of this 32 take scale 8j+2k, 16-31 take 8j+2k+1
                const __m256i s = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(b->scales[8 * j + 2 * k])),
                    _mm_set1_epi16(b->scales[8 * j + 2 * k + 1]), 1);
                __m256i p = _mm256_maddubs_epi16(w[k], _mm256_loadu_si256((const __m256i *)q8)); q8 += 32;
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s, p));
            }
        }
        acc = i8k_acc(acc, y->d * f16_to_f32(b->d), hsum_i32x8(sumi) - 32 * off);
    }
    return acc;
}
#endif

float vec_dot_i8k(int type, const void *row, const void *xk, int n) {
#if RUNNER_AVX2
    if (type == T_Q4_K) return dot_q4_K_i8k(row, xk, n);
    if (type == T_Q6_K) return dot_q6_K_i8k(row, xk, n);
#endif
    if (type == T_Q4_K) return dot_q4_K_i8k_scalar(row, xk, n);
    return dot_q6_K_i8k_scalar(row, xk, n);
}

float vec_dot_i8k_scalar(int type, const void *row, const void *xk, int n) {
    if (type == T_Q4_K) return dot_q4_K_i8k_scalar(row, xk, n);
    return dot_q6_K_i8k_scalar(row, xk, n);
}

// ---------------------------------------------------------------- threadpool

#define TP_MAX 64

// ---- RUNNER_CPU_PROF=1 (R3.1.4): where a CPU decode step goes ----
// Counts only the steps between tprof_step_begin/end (model_forward: one
// token). Per pool run, the calling thread's wall time and each thread's time
// inside fn, keyed by (fn, tag), the tag being the caller's (a matvec's weight
// types); serial regions are named by their caller. The report at exit gives
// per step: wall, the slowest thread's busy time (wall minus it is the pool's
// handoff), and the mean busy time (max minus mean is the imbalance).
enum { TPROF_MAX = 256, TPROF_REGIONS = 8 };
typedef struct { tp_fn fn; uint64_t tag; long n; double wall, bmax, bsum; int nthr; } tprof_ent;
// Several threads forward at once in the server (one per slot): the step
// flag and the tag are each thread's own, so a pool run records only for the
// thread inside a profiled step, and profiled steps hold tprof_mu, so the
// tables below have one writer at a time.
static pthread_once_t tprof_once = PTHREAD_ONCE_INIT;
static int tprof_env;
static pthread_mutex_t tprof_mu = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int tprof_live;   // inside a profiled step
static _Thread_local uint64_t tprof_cur_tag;
static tprof_ent tprof_tab[TPROF_MAX];
static int tprof_n;
static const char *tprof_rname[TPROF_REGIONS];
static double tprof_rt[TPROF_REGIONS];
static long tprof_rn[TPROF_REGIONS];
static int tprof_nr;
static double tprof_steps_s, tprof_t0;
static long tprof_steps;

double tprof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void tprof_report(void);
static void tprof_env_init(void) {
    const char *e = getenv("RUNNER_CPU_PROF");
    tprof_env = e && *e && strcmp(e, "0") != 0;
    if (tprof_env) atexit(tprof_report);
}
bool tprof_enabled(void) {
    pthread_once(&tprof_once, tprof_env_init);
    return tprof_env;
}

void tprof_step_begin(void) {
    pthread_mutex_lock(&tprof_mu);
    tprof_live = 1;
    tprof_t0 = tprof_now();
}
void tprof_step_end(void) {
    tprof_steps_s += tprof_now() - tprof_t0;
    tprof_steps++;
    tprof_live = 0;
    pthread_mutex_unlock(&tprof_mu);
}
void tprof_set_tag(uint64_t tag) { tprof_cur_tag = tag; }

void tprof_region(const char *name, double s) {
    if (!tprof_live) return;
    int i = 0;
    while (i < tprof_nr && tprof_rname[i] != name) i++;
    if (i == tprof_nr) {
        if (tprof_nr == TPROF_REGIONS) return;
        tprof_rname[tprof_nr++] = name;
    }
    tprof_rt[i] += s;
    tprof_rn[i]++;
}

static void tprof_add(tp_fn fn, double wall, const double *busy, int nthr) {
    uint64_t tag = tprof_cur_tag;
    int i = 0;
    while (i < tprof_n && !(tprof_tab[i].fn == fn && tprof_tab[i].tag == tag)) i++;
    if (i == tprof_n) {
        if (tprof_n == TPROF_MAX) return;
        tprof_tab[tprof_n++] = (tprof_ent){ .fn = fn, .tag = tag, .nthr = nthr };
    }
    double mx = 0, sum = 0;
    for (int t = 0; t < nthr; t++) {
        if (busy[t] > mx) mx = busy[t];
        sum += busy[t];
    }
    tprof_ent *e = &tprof_tab[i];
    e->n++;
    e->wall += wall;
    e->bmax += mx;
    e->bsum += sum / nthr;
}

void tpool_run(tpool *tp, tp_fn fn, void *ctx, int n_items);
static void tprof_report(void) {
    if (!tprof_steps) return;
    double st = tprof_steps_s / tprof_steps;
    fprintf(stderr, "cpu-prof: %ld steps, %.3f ms a step; fn addresses against tpool_run at %p\n",
            tprof_steps, st * 1e3, (void *)tpool_run);
    fprintf(stderr, "cpu-prof: fn tag runs/step wall_ms bmax_ms bmean_ms share\n");
    double acc = 0;
    for (int i = 0; i < tprof_n; i++) {
        tprof_ent *e = &tprof_tab[i];
        double k = 1.0 / tprof_steps;
        acc += e->wall * k;
        fprintf(stderr, "cpu-prof: run %p %016llx %.2f %.4f %.4f %.4f %.4f\n", (void *)e->fn,
                (unsigned long long)e->tag, e->n * k, e->wall * k * 1e3, e->bmax * k * 1e3,
                e->bsum * k * 1e3, e->wall * k / st);
    }
    for (int i = 0; i < tprof_nr; i++) {
        double k = 1.0 / tprof_steps;
        acc += tprof_rt[i] * k;
        fprintf(stderr, "cpu-prof: region %s %.2f %.4f %.4f\n", tprof_rname[i], tprof_rn[i] * k,
                tprof_rt[i] * k * 1e3, tprof_rt[i] * k / st);
    }
    fprintf(stderr, "cpu-prof: unaccounted %.4f ms %.4f\n", (st - acc) * 1e3, (st - acc) / st);
}

// Decode issues one tpool_run per matvec — around 200 per token on a 3B dense
// model — so the pool's handoff cost is multiplied by 200 before it reaches
// tok/s. A condvar-only pool pays two kernel round trips per worker per run;
// measured on this 64-core Zen 5 box (tpbench, 2026-08-13) that was 65 us per
// run at 32 threads and 138 us at 64, i.e. 13 ms and 28 ms of pure handoff per
// token — the reason decode got SLOWER above 32 threads while llama.cpp kept
// scaling. Workers now spin on the generation counter for a bounded window
// before parking, so a busy pool never enters the kernel and an idle one still
// sleeps. The partitioning (tp_slice) is untouched: this changes when threads
// wake, never which rows they compute, so every output byte is unchanged.
struct tpool {
    pthread_t th[TP_MAX];
    int n_threads;          // total workers incl. calling thread
    pthread_mutex_t mu;
    pthread_cond_t cv_work, cv_done;
    tp_fn fn;
    void *ctx;
    int n_items;
    _Atomic uint64_t gen;
    _Atomic int n_done;
    _Atomic int n_sleeping;   // workers parked on cv_work
    _Atomic int caller_parked;
    _Atomic int stop;
    _Atomic int fwd_active;       // active tpool_forward_begin/end scopes
    _Atomic uint64_t parks;       // worker condvar park transitions
    _Atomic uint64_t spin_wakes;  // worker wakeups served from intra-forward spin
    int spin;                     // relax iterations inside active forward scope
    pthread_mutex_t run_mu;   // one run at a time: shared pools serialize their holders
    fpenv_t fpenv;            // the creator's FP control state, for the workers (fpenv.h)
    _Atomic int refs;         // holders (tpool_retain / tpool_destroy)
    void *scratch;
    size_t scratch_stride;
    void (*scratch_release)(void *);
    int prof;                 // this run is profiled (RUNNER_CPU_PROF)
    double busy[TP_MAX];      // each thread's seconds inside fn, this run
};

// One spin iteration is a pause plus an atomic load: ~15 ns on this class of
// core, so the default is roughly 50 us of spinning before a worker parks.
// That covers the serial gaps inside a token (norms, rope, sampling setup)
// without leaving a --serve pool spinning between requests.
#define TP_SPIN_DEFAULT 3000

// RUNNER_TPOOL_SPIN overrides the budget: 0 restores the pure condvar pool
// (the pre-2026-08-13 behaviour, kept as an escape hatch for a box where
// spinning threads are unwelcome). Parsed here rather than through compat.c's
// env_i64 so quants.c keeps linking standalone into the kernel tests.
static int tp_spin_budget(void) {
    const char *e = getenv("RUNNER_TPOOL_SPIN");
    if (!e || !*e) return TP_SPIN_DEFAULT;
    char *end;
    long v = strtol(e, &end, 10);
    if (*end || v < 0 || v > 10000000) {
        fprintf(stderr, "warning: RUNNER_TPOOL_SPIN='%s' is not an integer in "
                        "[0, 10000000] — ignoring\n", e);
        return TP_SPIN_DEFAULT;
    }
    return (int)v;
}

static inline void tp_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

typedef struct { tpool *tp; int idx; } tp_arg;

static void tp_slice(int idx, int n_threads, int n_items, int *i0, int *i1) {
    int per = (n_items + n_threads - 1) / n_threads;
    *i0 = idx * per;
    *i1 = *i0 + per;
    if (*i0 > n_items) *i0 = n_items;
    if (*i1 > n_items) *i1 = n_items;
}

// The callback's participant ID is stable even when a fused matvec splits
// its local row interval into several tensors. A caller must not infer its
// slot from the tensor-local row number. The caller restores TLS on return
// (including a synchronous nested dispatch on another pool).
static _Thread_local tpool *tp_current;
static _Thread_local int tp_current_idx;
void tpool_set_scratch(tpool *tp, void *memory, size_t stride, void (*release)(void *)) {
    if (!tp) return;
    tp->scratch = memory; tp->scratch_stride = stride; tp->scratch_release = release;
}
size_t tpool_scratch_bytes(const tpool *tp) {
    return tp && tp->scratch ? tp->scratch_stride * (size_t)tp->n_threads : 0;
}
void *tpool_worker_scratch(size_t bytes) {
    tpool *tp = tp_current;
    if (!tp || !tp->scratch || bytes > tp->scratch_stride) return NULL;
    return (unsigned char *)tp->scratch + (size_t)tp_current_idx * tp->scratch_stride;
}
static void tp_call(tpool *tp, int idx, tp_fn fn, void *ctx, int i0, int i1) {
    tpool *old = tp_current; int old_idx = tp_current_idx;
    tp_current = tp; tp_current_idx = idx;
    fn(ctx, i0, i1);
    tp_current = old; tp_current_idx = old_idx;
}

static void *tp_worker(void *argp) {
    tp_arg *a = argp;
    tpool *tp = a->tp;
    int idx = a->idx; // 1..n_threads-1 (0 is the calling thread)
    free(a);
    fpenv_set(tp->fpenv);
    uint64_t seen = 0;
    for (;;) {
        // Wait for work: spin on the generation counter, then park. The
        // sleeping count is what lets tpool_run skip the broadcast entirely
        // while the pool is hot.
        uint64_t g;
        const int spin_cap = tp->spin;
        for (int spins = 0;; spins++) {
            g = atomic_load_explicit(&tp->gen, memory_order_acquire);
            if (g != seen) {
                if (spins > 0)
                    atomic_fetch_add_explicit(&tp->spin_wakes, 1, memory_order_relaxed);
                break;
            }
            if (atomic_load_explicit(&tp->stop, memory_order_acquire)) return NULL;
            if (spins < spin_cap &&
                atomic_load_explicit(&tp->fwd_active, memory_order_acquire) > 0) {
                tp_relax();
                continue;
            }
            pthread_mutex_lock(&tp->mu);
            atomic_fetch_add(&tp->n_sleeping, 1);
            atomic_fetch_add_explicit(&tp->parks, 1, memory_order_relaxed);
            // The increment is published BEFORE this re-read of gen, and
            // tpool_run publishes gen before reading n_sleeping — so a
            // publisher that misses the sleeper is one this thread has
            // already seen. Nobody sleeps through a wakeup.
            while ((g = atomic_load(&tp->gen)) == seen &&
                   !atomic_load(&tp->stop))
                pthread_cond_wait(&tp->cv_work, &tp->mu);
            atomic_fetch_sub(&tp->n_sleeping, 1);
            pthread_mutex_unlock(&tp->mu);
            break;
        }
        if (atomic_load_explicit(&tp->stop, memory_order_acquire)) return NULL;
        seen = g;
        // published by the seq_cst gen store in tpool_run
        tp_fn fn = tp->fn; void *ctx = tp->ctx; int n = tp->n_items;

        int i0, i1;
        tp_slice(idx, tp->n_threads, n, &i0, &i1);
        if (tp->prof) {
            double t0 = tprof_now();
            if (i0 < i1) tp_call(tp, idx, fn, ctx, i0, i1);
            tp->busy[idx] = tprof_now() - t0;
        } else if (i0 < i1) tp_call(tp, idx, fn, ctx, i0, i1);

        if (atomic_fetch_add(&tp->n_done, 1) + 1 == tp->n_threads - 1 &&
            atomic_load(&tp->caller_parked)) {
            pthread_mutex_lock(&tp->mu);
            pthread_cond_broadcast(&tp->cv_done);
            pthread_mutex_unlock(&tp->mu);
        }
    }
}

int tpool_size(const tpool *tp) { return tp ? tp->n_threads : 0; }

void tpool_forward_begin(tpool *tp) {
    if (!tp || tp->n_threads <= 1 || tp->spin <= 0) return;
    atomic_fetch_add_explicit(&tp->fwd_active, 1, memory_order_release);
}

void tpool_forward_end(tpool *tp) {
    if (!tp || tp->n_threads <= 1 || tp->spin <= 0) return;
    int cur = atomic_load_explicit(&tp->fwd_active, memory_order_relaxed);
    while (cur > 0 && !atomic_compare_exchange_weak_explicit(
               &tp->fwd_active, &cur, cur - 1,
               memory_order_release, memory_order_relaxed)) {}
}

uint64_t tpool_park_count(const tpool *tp) {
    return tp ? atomic_load_explicit(&tp->parks, memory_order_relaxed) : 0;
}

uint64_t tpool_spin_wake_count(const tpool *tp) {
    return tp ? atomic_load_explicit(&tp->spin_wakes, memory_order_relaxed) : 0;
}

tpool *tpool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    // Say so. Silently discarding an explicit -t value is the wrong failure
    // mode: the caller asked for N, got TP_MAX, and had no way to find out.
    // Reported by the Syntetik-MoE run, which lost time to `-t 128` behaving
    // exactly like `-t 64`. Once per process — this is called per instance and
    // a --parallel server would otherwise repeat it per slot.
    if (n_threads > TP_MAX) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "warning: %d threads requested, using %d "
                            "(compile-time TP_MAX)\n", n_threads, TP_MAX);
        }
        n_threads = TP_MAX;
    }
    tpool *tp = calloc(1, sizeof(tpool));
    if (!tp) return NULL;
    tp->n_threads = n_threads;
    tp->spin = tp_spin_budget();
    tp->fpenv = fpenv_get();
    atomic_store(&tp->refs, 1);
    if (pthread_mutex_init(&tp->run_mu, NULL) != 0) { free(tp); return NULL; }
    if (pthread_mutex_init(&tp->mu, NULL) != 0) { pthread_mutex_destroy(&tp->run_mu); free(tp); return NULL; }
    if (pthread_cond_init(&tp->cv_work, NULL) != 0) {
        pthread_mutex_destroy(&tp->mu);
        pthread_mutex_destroy(&tp->run_mu);
        free(tp);
        return NULL;
    }
    if (pthread_cond_init(&tp->cv_done, NULL) != 0) {
        pthread_cond_destroy(&tp->cv_work);
        pthread_mutex_destroy(&tp->mu);
        pthread_mutex_destroy(&tp->run_mu);
        free(tp);
        return NULL;
    }
    int created = 0;
    for (int i = 1; i < n_threads; i++) {
        tp_arg *a = malloc(sizeof(tp_arg));
        if (!a) goto fail;
        a->tp = tp; a->idx = i;
        if (pthread_create(&tp->th[i], NULL, tp_worker, a) != 0) {
            free(a);
            goto fail;
        }
        created++;
    }
    return tp;

fail:
    pthread_mutex_lock(&tp->mu);
    atomic_store_explicit(&tp->fwd_active, 0, memory_order_release);
    atomic_store(&tp->stop, 1);
    pthread_cond_broadcast(&tp->cv_work);
    pthread_mutex_unlock(&tp->mu);
    for (int i = 1; i <= created; i++) pthread_join(tp->th[i], NULL);
    pthread_cond_destroy(&tp->cv_done);
    pthread_cond_destroy(&tp->cv_work);
    pthread_mutex_destroy(&tp->mu);
    pthread_mutex_destroy(&tp->run_mu);
    free(tp);
    return NULL;
}

int tpool_shared_threads(int n_threads, int parallel, int cpus, int floor) {
    int n = n_threads > floor ? n_threads : floor;
    if (n < 1) n = 1;
    if (parallel > 1 && cpus > 1 && n >= cpus) n = cpus - 1;
    return n;
}

void tpool_retain(tpool *tp) {
    if (tp) atomic_fetch_add(&tp->refs, 1);
}

void tpool_destroy(tpool *tp) {
    if (!tp) return;
    if (atomic_fetch_sub(&tp->refs, 1) > 1) return;   // another holder keeps it
    pthread_mutex_lock(&tp->mu);
    atomic_store_explicit(&tp->fwd_active, 0, memory_order_release);
    atomic_store(&tp->stop, 1);
    pthread_cond_broadcast(&tp->cv_work);
    pthread_mutex_unlock(&tp->mu);
    for (int i = 1; i < tp->n_threads; i++) pthread_join(tp->th[i], NULL);
    pthread_mutex_destroy(&tp->mu);
    pthread_cond_destroy(&tp->cv_work);
    pthread_cond_destroy(&tp->cv_done);
    pthread_mutex_destroy(&tp->run_mu);
    if (tp->scratch && tp->scratch_release) tp->scratch_release(tp->scratch);
    free(tp);
}

static void tpool_run_locked(tpool *tp, tp_fn fn, void *ctx, int n_items);

void tpool_run(tpool *tp, tp_fn fn, void *ctx, int n_items) {
    if (n_items <= 0) return;
    if (!tp || tp->n_threads <= 1 || n_items < 2) {
        // Participant zero now has pool-owned scratch, too. Synchronous
        // jobs on a shared pool must serialize with its other dispatches.
        if (tp && tp->scratch) pthread_mutex_lock(&tp->run_mu);
        tp_call(tp, 0, fn, ctx, 0, n_items);
        if (tp && tp->scratch) pthread_mutex_unlock(&tp->run_mu);
        return;
    }
    // Serialized: a pool shared by several slots (server --parallel) runs one
    // job at a time, so two slots' forwards interleave one matvec at a time
    // instead of two pools of half the threads fighting for the same cores
    // (measured 2026-10-07: 6 tok/s total against 9.3 for one slot). For a
    // pool with one holder the lock is uncontended, ~50 ns per run.
    pthread_mutex_lock(&tp->run_mu);
    if (tprof_live) {
        tp->prof = 1;
        double t0 = tprof_now();
        tpool_run_locked(tp, fn, ctx, n_items);
        tprof_add(fn, tprof_now() - t0, tp->busy, tp->n_threads);
        tp->prof = 0;
    } else {
        tpool_run_locked(tp, fn, ctx, n_items);
    }
    pthread_mutex_unlock(&tp->run_mu);
}

static void tpool_run_locked(tpool *tp, tp_fn fn, void *ctx, int n_items) {
    tp->fn = fn; tp->ctx = ctx; tp->n_items = n_items;
    atomic_store_explicit(&tp->n_done, 0, memory_order_relaxed);
    atomic_store_explicit(&tp->caller_parked, 0, memory_order_relaxed);
    // seq_cst: publishes fn/ctx/n_items to the spinning workers AND orders
    // against the n_sleeping read below
    atomic_fetch_add(&tp->gen, 1);
    if (atomic_load(&tp->n_sleeping) > 0) {
        pthread_mutex_lock(&tp->mu);
        pthread_cond_broadcast(&tp->cv_work);
        pthread_mutex_unlock(&tp->mu);
    }

    int i0, i1;
    tp_slice(0, tp->n_threads, n_items, &i0, &i1);
    if (tp->prof) {
        double t0 = tprof_now();
        if (i0 < i1) tp_call(tp, 0, fn, ctx, i0, i1);
        tp->busy[0] = tprof_now() - t0;
    } else if (i0 < i1) tp_call(tp, 0, fn, ctx, i0, i1);

    int target = tp->n_threads - 1;
    const int caller_spin_cap =
        atomic_load_explicit(&tp->fwd_active, memory_order_acquire) > 0 ? tp->spin : 0;
    for (int spins = 0;; spins++) {
        if (atomic_load_explicit(&tp->n_done, memory_order_acquire) >= target)
            return;
        if (spins < caller_spin_cap) { tp_relax(); continue; }
        pthread_mutex_lock(&tp->mu);
        atomic_store(&tp->caller_parked, 1);
        // same handshake as the worker side, mirrored: the flag is published
        // before this read of n_done, and a worker increments n_done before
        // reading the flag
        while (atomic_load(&tp->n_done) < target)
            pthread_cond_wait(&tp->cv_done, &tp->mu);
        atomic_store(&tp->caller_parked, 0);
        pthread_mutex_unlock(&tp->mu);
        return;
    }
}
