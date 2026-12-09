// Reference harness for unmodified ggml-quants.c at llama.cpp b12642
// (5bacb7c868a2bc98682de15f447fc1ce17c9c49c). Generates known-answer
// dequantization vectors (raw encoded blocks + reference float32 outputs) for
// all 14 types covered by the i-quant / K-quant / legacy-quant test suite:
//   IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ4_XS, IQ4_NL,
//   Q2_K, Q4_1, Q5_0, Q5_K, Q5_1.
//
// No Runner code participates in generating these vectors. See README.md for
// the build command.
#include "ggml-quants.h"

#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ggml_abort(const char *file, int line, const char *fmt, ...) {
    fprintf(stderr, "%s:%d: ", file, line);
    va_list args; va_start(args, fmt); vfprintf(stderr, fmt, args); va_end(args);
    abort();
}

const char *ggml_type_name(enum ggml_type type) { (void)type; return "kat-only"; }

size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_1:    return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0:    return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1:    return sizeof(block_q5_1);
        case GGML_TYPE_Q2_K:    return sizeof(block_q2_K);
        case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
        case GGML_TYPE_IQ4_NL:  return sizeof(block_iq4_nl);
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
        default: abort();
    }
}

size_t ggml_row_size(enum ggml_type type, int64_t n) {
    int64_t bs = (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
                  type == GGML_TYPE_Q5_1 || type == GGML_TYPE_IQ4_NL) ? 32 : 256;
    return (size_t)(n / bs) * ggml_type_size(type);
}

enum { N_BLOCKS = 8 };

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint16_t rnd_f16(uint64_t *st) {
    uint64_t r = splitmix64(st);
    unsigned sign = (unsigned)(r & 1u) << 15;
    unsigned exp  = 5u + (unsigned)((r >> 1) % 20u); // 2^-10 .. 2^9
    unsigned mant = (unsigned)((r >> 16) & 0x3ffu);
    return (uint16_t)(sign | (exp << 10) | mant);
}

static void fill_rand_bytes(uint8_t *dst, size_t n, uint64_t *st) {
    for (size_t i = 0; i < n; i++) dst[i] = (uint8_t)(splitmix64(st) & 0xffu);
}

static void put_u16(void *p, uint16_t v) { memcpy(p, &v, 2); }
static void put_u32(void *p, uint32_t v) { memcpy(p, &v, 4); }

static void iq1_m_set_d(block_iq1_m *b, uint16_t d_bits) {
    uint16_t sc[4];
    memcpy(sc, b->scales, 8);
    sc[0] = (uint16_t)((sc[0] & 0x0fffu) | ((d_bits & 0x000fu) << 12));
    sc[1] = (uint16_t)((sc[1] & 0x0fffu) | ((d_bits & 0x00f0u) << 8));
    sc[2] = (uint16_t)((sc[2] & 0x0fffu) | ((d_bits & 0x0f00u) << 4));
    sc[3] = (uint16_t)((sc[3] & 0x0fffu) | (d_bits & 0xf000u));
    memcpy(b->scales, sc, 8);
}

// ------------------------------------------------------------------ builders
// Every type builds 8 blocks covering:
//   [0] zero scale (+0.0) with non-zero payload and negative sign bits
//   [1] largest finite fp16 scale (0x7BFF = 65504.0), first & last grid/code
//   [2] first & last grid/code entries with negative scale (-1.0) & extremes
//   [3..6] complete sign-pattern / high-bit / sub-scale / subnormal sweeps
//          (for IQ2_XXS/IQ2_XS/IQ3_XXS: all 128 ksigns_iq2xs indices 0..127)
//   [7] deterministic pseudo-random block with valid finite fp16 scale(s)

static void build_iq2_xxs(block_iq2_xxs b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq2_xxs) * N_BLOCKS);
    // [0] zero scale, non-zero grid & signs
    b[0].d = ds[0];
    for (int ib = 0; ib < 8; ib++) {
        uint8_t g[4] = {0, 255, (uint8_t)(ib * 31 + 1), (uint8_t)(254 - ib * 17)};
        uint32_t aux0; memcpy(&aux0, g, 4);
        uint32_t aux1 = (15u << 28) | (127u) | (0u << 7) | (85u << 14) | (42u << 21);
        put_u32(b[0].qs + 4 * ib,     aux0);
        put_u32(b[0].qs + 4 * ib + 2, aux1);
    }
    // [1] max finite scale, first & last grid entries, max sub-scale, all signs 0 and 127
    b[1].d = ds[1];
    for (int ib = 0; ib < 8; ib++) {
        uint8_t g[4] = {0, 255, 255, 0};
        uint32_t aux0; memcpy(&aux0, g, 4);
        uint32_t sc = (ib & 1) ? 15u : 0u;
        uint32_t aux1 = (sc << 28) | (0u) | (127u << 7) | (1u << 14) | (126u << 21);
        put_u32(b[1].qs + 4 * ib,     aux0);
        put_u32(b[1].qs + 4 * ib + 2, aux1);
    }
    // [2] negative scale, first & last grid, alternating sign patterns
    b[2].d = ds[2];
    for (int ib = 0; ib < 8; ib++) {
        uint8_t g[4] = {255, 0, 1, 254};
        uint32_t aux0; memcpy(&aux0, g, 4);
        uint32_t sc = (uint32_t)(ib * 2 + 1);
        uint32_t aux1 = (sc << 28) | (0x55u) | (0x2au << 7) | (0x7fu << 14) | (0x00u << 21);
        put_u32(b[2].qs + 4 * ib,     aux0);
        put_u32(b[2].qs + 4 * ib + 2, aux1);
    }
    // [3..6] all 128 ksigns_iq2xs indices (0..127) + all 16 sub-scales + grid sweep
    for (int k = 0; k < 4; k++) {
        b[3 + k].d = ds[3 + k];
        for (int ib = 0; ib < 8; ib++) {
            int base = k * 32 + ib * 4;
            uint8_t g[4];
            for (int l = 0; l < 4; l++) g[l] = (uint8_t)((base + l) * 2 + (k & 1));
            uint32_t aux0; memcpy(&aux0, g, 4);
            uint32_t sc = (uint32_t)((k * 4 + ib) & 15);
            uint32_t aux1 = (sc << 28)
                | ((uint32_t)(base + 0) & 127u)
                | (((uint32_t)(base + 1) & 127u) << 7)
                | (((uint32_t)(base + 2) & 127u) << 14)
                | (((uint32_t)(base + 3) & 127u) << 21);
            put_u32(b[3 + k].qs + 4 * ib,     aux0);
            put_u32(b[3 + k].qs + 4 * ib + 2, aux1);
        }
    }
    // [7] deterministic pseudo-random
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ2_XXS;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq2_xxs), &st);
    b[7].d = rnd_f16(&st);
}

static void build_iq2_xs(block_iq2_xs b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq2_xs) * N_BLOCKS);
    // [0] zero scale
    b[0].d = ds[0];
    for (int ib = 0; ib < 8; ib++) {
        b[0].scales[ib] = (uint8_t)((15 << 4) | 7);
        b[0].qs[4 * ib + 0] = (uint16_t)(0   | (127u << 9));
        b[0].qs[4 * ib + 1] = (uint16_t)(511 | (0u   << 9));
        b[0].qs[4 * ib + 2] = (uint16_t)(255 | (85u  << 9));
        b[0].qs[4 * ib + 3] = (uint16_t)(256 | (42u  << 9));
    }
    // [1] max finite scale, first & last grid (0 and 511)
    b[1].d = ds[1];
    for (int ib = 0; ib < 8; ib++) {
        b[1].scales[ib] = (uint8_t)((15 << 4) | (ib & 1 ? 15 : 0));
        b[1].qs[4 * ib + 0] = (uint16_t)(0   | (0u   << 9));
        b[1].qs[4 * ib + 1] = (uint16_t)(511 | (127u << 9));
        b[1].qs[4 * ib + 2] = (uint16_t)(511 | (1u   << 9));
        b[1].qs[4 * ib + 3] = (uint16_t)(0   | (126u << 9));
    }
    // [2] negative scale, boundary grid indices
    b[2].d = ds[2];
    for (int ib = 0; ib < 8; ib++) {
        b[2].scales[ib] = (uint8_t)(((ib * 2) << 4) | (15 - ib));
        b[2].qs[4 * ib + 0] = (uint16_t)(511 | (0x55u << 9));
        b[2].qs[4 * ib + 1] = (uint16_t)(0   | (0x2au << 9));
        b[2].qs[4 * ib + 2] = (uint16_t)(1   | (0x7fu << 9));
        b[2].qs[4 * ib + 3] = (uint16_t)(510 | (0x00u << 9));
    }
    // [3..6] all 128 ksigns_iq2xs indices (0..127) + grid & scale sweep
    for (int k = 0; k < 4; k++) {
        b[3 + k].d = ds[3 + k];
        for (int ib = 0; ib < 8; ib++) {
            b[3 + k].scales[ib] = (uint8_t)((((k * 4 + ib) & 15) << 4) | ((15 - ib) & 15));
            for (int l = 0; l < 4; l++) {
                unsigned sidx = (unsigned)(k * 32 + ib * 4 + l);
                unsigned gidx = (sidx * 4 + (unsigned)k) & 511u;
                b[3 + k].qs[4 * ib + l] = (uint16_t)(gidx | (sidx << 9));
            }
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ2_XS;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq2_xs), &st);
    b[7].d = rnd_f16(&st);
}

static void iq2_s_set_group(block_iq2_s *b, int ib, int l, unsigned gidx, uint8_t sign) {
    assert(gidx < 1024u);
    b->qs[4 * ib + l] = (uint8_t)(gidx & 0xffu);
    b->qs[32 + 4 * ib + l] = sign;
    unsigned hi = (gidx >> 8) & 3u;
    b->qh[ib] = (uint8_t)((b->qh[ib] & ~(3u << (2 * l))) | (hi << (2 * l)));
}

static void build_iq2_s(block_iq2_s b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq2_s) * N_BLOCKS);
    // [0] zero scale
    b[0].d = ds[0];
    for (int ib = 0; ib < 8; ib++) {
        b[0].scales[ib] = 0xf7;
        iq2_s_set_group(&b[0], ib, 0, 0,    0xff);
        iq2_s_set_group(&b[0], ib, 1, 1023, 0x00);
        iq2_s_set_group(&b[0], ib, 2, 512,  0xaa);
        iq2_s_set_group(&b[0], ib, 3, 511,  0x55);
    }
    // [1] max finite scale, first & last grid (0 and 1023)
    b[1].d = ds[1];
    for (int ib = 0; ib < 8; ib++) {
        b[1].scales[ib] = (uint8_t)((15 << 4) | (ib & 1 ? 15 : 0));
        iq2_s_set_group(&b[1], ib, 0, 0,    0x00);
        iq2_s_set_group(&b[1], ib, 1, 1023, 0xff);
        iq2_s_set_group(&b[1], ib, 2, 1023, 0x01);
        iq2_s_set_group(&b[1], ib, 3, 0,    0x80);
    }
    // [2] negative scale, all 4 high-bit quadrants (0, 256, 512, 768, 1023)
    b[2].d = ds[2];
    for (int ib = 0; ib < 8; ib++) {
        b[2].scales[ib] = (uint8_t)(((ib * 2) << 4) | (15 - ib));
        iq2_s_set_group(&b[2], ib, 0, 0,    0x55);
        iq2_s_set_group(&b[2], ib, 1, 256,  0xaa);
        iq2_s_set_group(&b[2], ib, 2, 767,  0xff);
        iq2_s_set_group(&b[2], ib, 3, 1023, 0x00);
    }
    // [3..6] full sign-byte class sweep (even/odd, all single bits, pairs, 0..255 strided)
    for (int k = 0; k < 4; k++) {
        b[3 + k].d = ds[3 + k];
        for (int ib = 0; ib < 8; ib++) {
            b[3 + k].scales[ib] = (uint8_t)((((k * 4 + ib) & 15) << 4) | ((ib + k) & 15));
            for (int l = 0; l < 4; l++) {
                int slot = k * 32 + ib * 4 + l; // 0..127
                uint8_t sign = (uint8_t)(slot < 8 ? (1u << slot) :
                                         slot < 16 ? ~(1u << (slot - 8)) :
                                         (slot * 2 + (k & 1)));
                unsigned gidx = (unsigned)((slot * 8 + k * 2 + l) & 1023);
                iq2_s_set_group(&b[3 + k], ib, l, gidx, sign);
            }
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ2_S;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq2_s), &st);
    b[7].d = rnd_f16(&st);
}

static void build_iq3_xxs(block_iq3_xxs b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq3_xxs) * N_BLOCKS);
    // [0] zero scale
    b[0].d = ds[0];
    for (int ib = 0; ib < 8; ib++) {
        for (int g = 0; g < 8; g++) b[0].qs[8 * ib + g] = (uint8_t)((g & 1) ? 255 : 0);
        uint32_t aux = (15u << 28) | 127u | (0u << 7) | (85u << 14) | (42u << 21);
        put_u32(b[0].qs + 64 + 4 * ib, aux);
    }
    // [1] max finite scale, first & last grid (0 and 255)
    b[1].d = ds[1];
    for (int ib = 0; ib < 8; ib++) {
        for (int g = 0; g < 8; g++) b[1].qs[8 * ib + g] = (uint8_t)(g < 4 ? 0 : 255);
        uint32_t sc = (ib & 1) ? 15u : 0u;
        uint32_t aux = (sc << 28) | 0u | (127u << 7) | (1u << 14) | (126u << 21);
        put_u32(b[1].qs + 64 + 4 * ib, aux);
    }
    // [2] negative scale, alternating 0 and 255
    b[2].d = ds[2];
    for (int ib = 0; ib < 8; ib++) {
        for (int g = 0; g < 8; g++) b[2].qs[8 * ib + g] = (uint8_t)(g == 0 ? 0 : g == 7 ? 255 : (g * 37) & 255);
        uint32_t sc = (uint32_t)(ib * 2 + 1);
        uint32_t aux = (sc << 28) | 0x55u | (0x2au << 7) | (0x7fu << 14) | (0x00u << 21);
        put_u32(b[2].qs + 64 + 4 * ib, aux);
    }
    // [3..6] all 128 ksigns_iq2xs indices (0..127) + all 256 grid entries!
    for (int k = 0; k < 4; k++) {
        b[3 + k].d = ds[3 + k];
        for (int ib = 0; ib < 8; ib++) {
            int base = k * 32 + ib * 4;
            for (int g = 0; g < 8; g++)
                b[3 + k].qs[8 * ib + g] = (uint8_t)((k * 64 + ib * 8 + g) & 255);
            uint32_t sc = (uint32_t)((k * 4 + ib) & 15);
            uint32_t aux = (sc << 28)
                | ((uint32_t)(base + 0) & 127u)
                | (((uint32_t)(base + 1) & 127u) << 7)
                | (((uint32_t)(base + 2) & 127u) << 14)
                | (((uint32_t)(base + 3) & 127u) << 21);
            put_u32(b[3 + k].qs + 64 + 4 * ib, aux);
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ3_XXS;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq3_xxs), &st);
    b[7].d = rnd_f16(&st);
}

static void iq3_s_set_grid(block_iq3_s *b, int ib, int g, unsigned gidx) {
    assert(gidx < 512u);
    b->qs[8 * ib + g] = (uint8_t)(gidx & 0xffu);
    if (gidx & 256u) b->qh[ib] |= (uint8_t)(1u << g);
    else             b->qh[ib] &= (uint8_t)~(1u << g);
}

static void build_iq3_s(block_iq3_s b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq3_s) * N_BLOCKS);
    // [0] zero scale
    b[0].d = ds[0];
    for (int i = 0; i < 4; i++) b[0].scales[i] = 0xf7;
    for (int ib = 0; ib < 8; ib++) {
        for (int g = 0; g < 8; g++) iq3_s_set_grid(&b[0], ib, g, (g & 1) ? 511u : 0u);
        b[0].signs[4 * ib + 0] = 0xff;
        b[0].signs[4 * ib + 1] = 0x00;
        b[0].signs[4 * ib + 2] = 0xaa;
        b[0].signs[4 * ib + 3] = 0x55;
    }
    // [1] max finite scale, first & last grid (0 and 511)
    b[1].d = ds[1];
    for (int i = 0; i < 4; i++) b[1].scales[i] = (uint8_t)((15 << 4) | (i & 1 ? 15 : 0));
    for (int ib = 0; ib < 8; ib++) {
        for (int g = 0; g < 8; g++) iq3_s_set_grid(&b[1], ib, g, g < 4 ? 0u : 511u);
        b[1].signs[4 * ib + 0] = 0x00;
        b[1].signs[4 * ib + 1] = 0xff;
        b[1].signs[4 * ib + 2] = 0x01;
        b[1].signs[4 * ib + 3] = 0x80;
    }
    // [2] negative scale, qh boundaries (0, 255, 256, 511)
    b[2].d = ds[2];
    for (int i = 0; i < 4; i++) b[2].scales[i] = (uint8_t)(((i * 4 + 3) << 4) | (15 - i * 3));
    for (int ib = 0; ib < 8; ib++) {
        static const unsigned pat[8] = {0, 1, 254, 255, 256, 257, 510, 511};
        for (int g = 0; g < 8; g++) iq3_s_set_grid(&b[2], ib, g, pat[(g + ib) & 7]);
        b[2].signs[4 * ib + 0] = 0x55;
        b[2].signs[4 * ib + 1] = 0xaa;
        b[2].signs[4 * ib + 2] = 0x0f;
        b[2].signs[4 * ib + 3] = 0xf0;
    }
    // [3..6] sweep sign-byte classes + every 9-bit grid entry class
    for (int k = 0; k < 4; k++) {
        b[3 + k].d = ds[3 + k];
        for (int i = 0; i < 4; i++)
            b[3 + k].scales[i] = (uint8_t)((((k * 4 + i) & 15) << 4) | ((15 - k * 3 - i) & 15));
        for (int ib = 0; ib < 8; ib++) {
            for (int g = 0; g < 8; g++)
                iq3_s_set_grid(&b[3 + k], ib, g, (unsigned)((k * 128 + ib * 16 + g * 2 + (k & 1)) & 511));
            for (int l = 0; l < 4; l++) {
                int slot = k * 32 + ib * 4 + l;
                b[3 + k].signs[4 * ib + l] = (uint8_t)(slot < 8 ? (1u << slot) :
                                                       slot < 16 ? ~(1u << (slot - 8)) :
                                                       (slot * 2 + (k & 1)));
            }
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ3_S;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq3_s), &st);
    b[7].d = rnd_f16(&st);
}

static void iq1_s_set_ib(block_iq1_s *b, int ib, unsigned sc3, int neg_delta, const unsigned g[4]) {
    uint16_t h = (uint16_t)(((neg_delta ? 1u : 0u) << 15) | ((sc3 & 7u) << 12));
    for (int l = 0; l < 4; l++) {
        assert(g[l] < 2048u);
        b->qs[4 * ib + l] = (uint8_t)(g[l] & 0xffu);
        h |= (uint16_t)(((g[l] >> 8) & 7u) << (3 * l));
    }
    b->qh[ib] = h;
}

static void build_iq1_s(block_iq1_s b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq1_s) * N_BLOCKS);
    // [0] zero scale
    b[0].d = ds[0];
    for (int ib = 0; ib < 8; ib++) {
        unsigned g[4] = {0, 2047, 1024, 511};
        iq1_s_set_ib(&b[0], ib, 7, ib & 1, g);
    }
    // [1] max finite scale, first & last grid (0 and 2047), both delta signs
    b[1].d = ds[1];
    for (int ib = 0; ib < 8; ib++) {
        unsigned g[4] = {0, 2047, 2047, 0};
        iq1_s_set_ib(&b[1], ib, (ib & 1) ? 7u : 0u, ib & 1, g);
    }
    // [2] negative scale, all 8 high-3-bit planes (0..7) and extremes
    b[2].d = ds[2];
    for (int ib = 0; ib < 8; ib++) {
        unsigned g[4] = {
            (unsigned)(ib * 256),
            (unsigned)(ib * 256 + 255),
            (unsigned)(2047 - ib * 256),
            (unsigned)(ib == 7 ? 2047 : ib * 256 + 1)
        };
        iq1_s_set_ib(&b[2], ib, (unsigned)ib, (ib >> 1) & 1, g);
    }
    // [3..6] sweep scales 0..7, delta +/-, grid indices across 0..2047
    for (int k = 0; k < 4; k++) {
        b[3 + k].d = ds[3 + k];
        for (int ib = 0; ib < 8; ib++) {
            unsigned g[4];
            for (int l = 0; l < 4; l++)
                g[l] = (unsigned)(((k * 32 + ib * 4 + l) * 16 + k * 3 + l) & 2047);
            iq1_s_set_ib(&b[3 + k], ib, (unsigned)((ib + k) & 7), (ib + k) & 1, g);
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ1_S;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq1_s), &st);
    b[7].d = rnd_f16(&st);
}

static void iq1_m_set_ib(block_iq1_m *b, int ib, unsigned sc0, unsigned sc1,
                         const unsigned g[4], const int neg[4]) {
    uint16_t sc[4];
    memcpy(sc, b->scales, 8);
    int shift = 6 * (ib % 2);
    sc[ib / 2] = (uint16_t)((sc[ib / 2] & ~(0x3fu << shift)) |
                            (((sc0 & 7u) | ((sc1 & 7u) << 3)) << shift));
    memcpy(b->scales, sc, 8);
    for (int l = 0; l < 4; l++) {
        assert(g[l] < 2048u);
        b->qs[4 * ib + l] = (uint8_t)(g[l] & 0xffu);
    }
    b->qh[2 * ib + 0] = (uint8_t)(((g[0] >> 8) & 7u) | (neg[0] ? 0x08u : 0u) |
                                  (((g[1] >> 8) & 7u) << 4) | (neg[1] ? 0x80u : 0u));
    b->qh[2 * ib + 1] = (uint8_t)(((g[2] >> 8) & 7u) | (neg[2] ? 0x08u : 0u) |
                                  (((g[3] >> 8) & 7u) << 4) | (neg[3] ? 0x80u : 0u));
}

static void build_iq1_m(block_iq1_m b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x5234
    };
    memset(b, 0, sizeof(block_iq1_m) * N_BLOCKS);
    // [0] zero scale
    for (int ib = 0; ib < 8; ib++) {
        unsigned g[4] = {0, 2047, 1024, 511};
        int neg[4] = {0, 1, 1, 0};
        iq1_m_set_ib(&b[0], ib, 7, 7, g, neg);
    }
    iq1_m_set_d(&b[0], ds[0]);
    // [1] max finite scale (scattered 0x7BFF across all 4 top nibbles)
    for (int ib = 0; ib < 8; ib++) {
        unsigned g[4] = {0, 2047, 2047, 0};
        int neg[4] = {0, 0, 1, 1};
        iq1_m_set_ib(&b[1], ib, 0, 7, g, neg);
    }
    iq1_m_set_d(&b[1], ds[1]);
    // [2] negative scale, all 4 delta combinations (++, +-, -+, --)
    for (int ib = 0; ib < 8; ib++) {
        unsigned g[4] = {
            (unsigned)(ib * 256), (unsigned)(ib * 256 + 255),
            (unsigned)(2047 - ib * 256), (unsigned)(ib == 7 ? 2047 : ib * 256 + 1)
        };
        int neg[4] = {(ib >> 0) & 1, (ib >> 1) & 1, (ib >> 2) & 1, ((ib + 1) >> 1) & 1};
        iq1_m_set_ib(&b[2], ib, (unsigned)ib, (unsigned)(7 - ib), g, neg);
    }
    iq1_m_set_d(&b[2], ds[2]);
    // [3..6] subnormal/normal/negative scales + full sub-scale/delta/grid sweep
    for (int k = 0; k < 4; k++) {
        for (int ib = 0; ib < 8; ib++) {
            unsigned g[4];
            int neg[4];
            for (int l = 0; l < 4; l++) {
                g[l] = (unsigned)(((k * 32 + ib * 4 + l) * 16 + k * 5 + l) & 2047);
                neg[l] = ((ib + k + l) >> (l & 1)) & 1;
            }
            iq1_m_set_ib(&b[3 + k], ib, (unsigned)((ib + k) & 7), (unsigned)((7 - ib + k) & 7), g, neg);
        }
        iq1_m_set_d(&b[3 + k], ds[3 + k]);
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ1_M;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq1_m), &st);
    iq1_m_set_d(&b[7], rnd_f16(&st));
}

static void iq4_xs_set_ls(block_iq4_xs *b, int ib, unsigned ls) {
    assert(ls < 64u);
    uint8_t lo = (uint8_t)(ls & 0xfu);
    uint8_t hi = (uint8_t)((ls >> 4) & 3u);
    if (ib % 2 == 0) b->scales_l[ib / 2] = (uint8_t)((b->scales_l[ib / 2] & 0xf0u) | lo);
    else             b->scales_l[ib / 2] = (uint8_t)((b->scales_l[ib / 2] & 0x0fu) | (lo << 4));
    b->scales_h = (uint16_t)((b->scales_h & ~(3u << (2 * ib))) | (hi << (2 * ib)));
}

static void build_iq4_xs(block_iq4_xs b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq4_xs) * N_BLOCKS);
    // [0] zero scale
    b[0].d = ds[0];
    for (int ib = 0; ib < 8; ib++) {
        iq4_xs_set_ls(&b[0], ib, (ib & 1) ? 63u : 0u);
        for (int j = 0; j < 16; j++) b[0].qs[16 * ib + j] = (uint8_t)((j & 15) | (((15 - j) & 15) << 4));
    }
    // [1] max finite scale, extreme ls (0 -> -32, 63 -> +31) and grid endpoints (0 and 15)
    b[1].d = ds[1];
    static const unsigned ls1[8] = {0, 63, 31, 32, 33, 1, 62, 48};
    for (int ib = 0; ib < 8; ib++) {
        iq4_xs_set_ls(&b[1], ib, ls1[ib]);
        for (int j = 0; j < 16; j++)
            b[1].qs[16 * ib + j] = (uint8_t)(j < 8 ? 0xf0 : 0x0f);
    }
    // [2] negative scale, all 16 kvalues_iq4nl entries in both low & high nibbles
    b[2].d = ds[2];
    static const unsigned ls2[8] = {0, 15, 31, 32, 33, 47, 62, 63};
    for (int ib = 0; ib < 8; ib++) {
        iq4_xs_set_ls(&b[2], ib, ls2[ib]);
        for (int j = 0; j < 16; j++)
            b[2].qs[16 * ib + j] = (uint8_t)(j | (((15 - j) & 15) << 4));
    }
    // [3..6] sweep scales 0..63 across subnormal/small/normal/negative d
    for (int k = 0; k < 4; k++) {
        b[3 + k].d = ds[3 + k];
        for (int ib = 0; ib < 8; ib++) {
            iq4_xs_set_ls(&b[3 + k], ib, (unsigned)((k * 16 + ib * 2 + (k & 1)) & 63));
            for (int j = 0; j < 16; j++) {
                unsigned q0 = (unsigned)((j + ib + k) & 15);
                unsigned q1 = (unsigned)((15 - j + ib * 3 + k) & 15);
                b[3 + k].qs[16 * ib + j] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ4_XS;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq4_xs), &st);
    b[7].d = rnd_f16(&st);
}

static void build_iq4_nl(block_iq4_nl b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {
        0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945
    };
    memset(b, 0, sizeof(block_iq4_nl) * N_BLOCKS);
    for (int k = 0; k < 7; k++) {
        b[k].d = ds[k];
        for (int j = 0; j < 16; j++) {
            unsigned q0 = (k == 1) ? 0u : (unsigned)((j + k) & 15);
            unsigned q1 = (k == 1) ? 15u : (unsigned)((15 - j + k * 3) & 15);
            b[k].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_IQ4_NL;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_iq4_nl), &st);
    b[7].d = rnd_f16(&st);
}

static void build_q2_k(block_q2_K b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS]    = {0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945};
    static const uint16_t dmins[N_BLOCKS] = {0x0000, 0x7bff, 0x3c00, 0x0001, 0x3400, 0xbf00, 0x3800, 0x3611};
    memset(b, 0, sizeof(block_q2_K) * N_BLOCKS);
    for (int k = 0; k < 7; k++) {
        b[k].d = ds[k];
        b[k].dmin = dmins[k];
        for (int is = 0; is < 16; is++) {
            unsigned sc = (k == 1) ? ((is & 1) ? 15u : 0u) : (unsigned)((is + k * 3) & 15);
            unsigned mn = (k == 1) ? ((is & 1) ? 0u : 15u) : (unsigned)((15 - is + k * 5) & 15);
            b[k].scales[is] = (uint8_t)(sc | (mn << 4));
        }
        for (int i = 0; i < 64; i++) {
            if (k == 1) b[k].qs[i] = (uint8_t)((i & 1) ? 0xff : 0x00);
            else if (k == 2) b[k].qs[i] = (uint8_t)((i & 1) ? 0xe4 : 0x1b); // 0,1,2,3 and 3,2,1,0
            else b[k].qs[i] = (uint8_t)(((i * 37 + k * 53) & 0xff));
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_Q2_K;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_q2_K), &st);
    b[7].d = rnd_f16(&st);
    b[7].dmin = rnd_f16(&st);
}

static void build_q4_1(block_q4_1 b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS] = {0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945};
    static const uint16_t ms[N_BLOCKS] = {0x0000, 0xfbff, 0x3c00, 0x8001, 0xbc00, 0xc000, 0x4200, 0xb511};
    memset(b, 0, sizeof(block_q4_1) * N_BLOCKS);
    for (int k = 0; k < 7; k++) {
        b[k].d = ds[k];
        b[k].m = ms[k];
        for (int j = 0; j < 16; j++) {
            unsigned q0 = (k == 1) ? 0u : (unsigned)((j + k) & 15);
            unsigned q1 = (k == 1) ? 15u : (unsigned)((15 - j + k * 3) & 15);
            b[k].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_Q4_1;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_q4_1), &st);
    b[7].d = rnd_f16(&st);
    b[7].m = rnd_f16(&st);
}

static void build_q5_0(block_q5_0 b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS]  = {0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945};
    static const uint32_t qhs[N_BLOCKS] = {0xffffffffu, 0xffff0000u, 0x5555aaaau, 0x0000ffffu, 0xaaaaaaaa, 0x55555555, 0x0f0ff0f0u, 0};
    memset(b, 0, sizeof(block_q5_0) * N_BLOCKS);
    for (int k = 0; k < 7; k++) {
        b[k].d = ds[k];
        put_u32(b[k].qh, qhs[k]);
        for (int j = 0; j < 16; j++) {
            unsigned q0 = (k == 1) ? 0u : (unsigned)((j + k) & 15);
            unsigned q1 = (k == 1) ? 15u : (unsigned)((15 - j + k * 3) & 15);
            b[k].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_Q5_0;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_q5_0), &st);
    b[7].d = rnd_f16(&st);
}

static void build_q5_1(block_q5_1 b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS]  = {0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945};
    static const uint16_t ms[N_BLOCKS]  = {0x0000, 0xfbff, 0x3c00, 0x8001, 0xbc00, 0xc000, 0x4200, 0xb511};
    static const uint32_t qhs[N_BLOCKS] = {0xffffffffu, 0xffff0000u, 0x5555aaaau, 0x0000ffffu, 0xaaaaaaaa, 0x55555555, 0x0f0ff0f0u, 0};
    memset(b, 0, sizeof(block_q5_1) * N_BLOCKS);
    for (int k = 0; k < 7; k++) {
        b[k].d = ds[k];
        b[k].m = ms[k];
        put_u32(b[k].qh, qhs[k]);
        for (int j = 0; j < 16; j++) {
            unsigned q0 = (k == 1) ? 0u : (unsigned)((j + k) & 15);
            unsigned q1 = (k == 1) ? 15u : (unsigned)((15 - j + k * 3) & 15);
            b[k].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_Q5_1;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_q5_1), &st);
    b[7].d = rnd_f16(&st);
    b[7].m = rnd_f16(&st);
}

static void q5_k_set_sc(block_q5_K *b, const uint8_t sc[8], const uint8_t mn[8]) {
    memset(b->scales, 0, 12);
    for (int j = 0; j < 4; j++) {
        b->scales[j]     = (uint8_t)((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        b->scales[j + 4] = (uint8_t)((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        b->scales[j + 8] = (uint8_t)((sc[j + 4] & 15u) | ((mn[j + 4] & 15u) << 4));
    }
}

static void build_q5_k(block_q5_K b[N_BLOCKS]) {
    static const uint16_t ds[N_BLOCKS]    = {0x0000, 0x7bff, 0xbc00, 0x0001, 0x2c00, 0x3e00, 0xc100, 0x3945};
    static const uint16_t dmins[N_BLOCKS] = {0x0000, 0x7bff, 0x3c00, 0x0001, 0x3400, 0xbf00, 0x3800, 0x3611};
    memset(b, 0, sizeof(block_q5_K) * N_BLOCKS);
    for (int k = 0; k < 7; k++) {
        b[k].d = ds[k];
        b[k].dmin = dmins[k];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) {
            if (k == 1) { sc[j] = (j & 1) ? 63 : 0; mn[j] = (j & 1) ? 0 : 63; }
            else {
                sc[j] = (uint8_t)((j * 9 + k * 7) & 63);
                mn[j] = (uint8_t)((63 - j * 7 + k * 11) & 63);
            }
        }
        q5_k_set_sc(&b[k], sc, mn);
        for (int l = 0; l < 32; l++)
            b[k].qh[l] = (uint8_t)(k == 1 ? 0xaa : k == 2 ? 0x55 : ((l * 29 + k * 61) & 0xff));
        for (int i = 0; i < 128; i++)
            b[k].qs[i] = (uint8_t)(k == 1 ? 0xf0 : ((i * 19 + k * 41) & 0xff));
    }
    uint64_t st = 0x10000000ULL + GGML_TYPE_Q5_K;
    fill_rand_bytes((uint8_t *)&b[7], sizeof(block_q5_K), &st);
    b[7].d = rnd_f16(&st);
    b[7].dmin = rnd_f16(&st);
}

// ------------------------------------------------------------------ emit

static void write_u32(FILE *f, uint32_t v) {
    assert(fwrite(&v, 4, 1, f) == 1);
}

static void emit_type(FILE *f, enum ggml_type type, const char *name,
                      uint32_t block_elems, uint32_t block_bytes,
                      const void *blocks,
                      void (*dq)(const void *, float *, int64_t)) {
    uint32_t raw_bytes  = N_BLOCKS * block_bytes;
    uint32_t out_floats = N_BLOCKS * block_elems;
    float *out = calloc(out_floats, sizeof(float));
    assert(out);
    dq(blocks, out, (int64_t)out_floats);

    uint32_t neg_zeros = 0;
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < out_floats; i++) {
        assert(isfinite(out[i]));
        uint32_t bits; memcpy(&bits, &out[i], 4);
        if (bits == 0x80000000u) neg_zeros++;
        float a = fabsf(out[i]);
        if (a > max_abs) max_abs = a;
    }

    write_u32(f, (uint32_t)type);
    write_u32(f, block_elems);
    write_u32(f, block_bytes);
    write_u32(f, N_BLOCKS);
    write_u32(f, raw_bytes);
    write_u32(f, out_floats);
    assert(fwrite(blocks, 1, raw_bytes, f) == raw_bytes);
    assert(fwrite(out, 4, out_floats, f) == out_floats);

    printf("  %-8s type=%2d  blocks=%u  elems=%4u  raw=%4uB  max_abs=%.4g  neg0=%u\n",
           name, (int)type, (unsigned)N_BLOCKS, out_floats, raw_bytes, max_abs, neg_zeros);
    free(out);
}

static void dq_wrap_iq3_xxs(const void *x, float *y, int64_t k) { dequantize_row_iq3_xxs(x, y, k); }
static void dq_wrap_iq3_s  (const void *x, float *y, int64_t k) { dequantize_row_iq3_s  (x, y, k); }
static void dq_wrap_iq2_xxs(const void *x, float *y, int64_t k) { dequantize_row_iq2_xxs(x, y, k); }
static void dq_wrap_iq2_xs (const void *x, float *y, int64_t k) { dequantize_row_iq2_xs (x, y, k); }
static void dq_wrap_iq2_s  (const void *x, float *y, int64_t k) { dequantize_row_iq2_s  (x, y, k); }
static void dq_wrap_iq1_s  (const void *x, float *y, int64_t k) { dequantize_row_iq1_s  (x, y, k); }
static void dq_wrap_iq1_m  (const void *x, float *y, int64_t k) { dequantize_row_iq1_m  (x, y, k); }
static void dq_wrap_iq4_xs (const void *x, float *y, int64_t k) { dequantize_row_iq4_xs (x, y, k); }
static void dq_wrap_iq4_nl (const void *x, float *y, int64_t k) { dequantize_row_iq4_nl (x, y, k); }
static void dq_wrap_q2_k   (const void *x, float *y, int64_t k) { dequantize_row_q2_K   (x, y, k); }
static void dq_wrap_q4_1   (const void *x, float *y, int64_t k) { dequantize_row_q4_1   (x, y, k); }
static void dq_wrap_q5_0   (const void *x, float *y, int64_t k) { dequantize_row_q5_0   (x, y, k); }
static void dq_wrap_q5_k   (const void *x, float *y, int64_t k) { dequantize_row_q5_K   (x, y, k); }
static void dq_wrap_q5_1   (const void *x, float *y, int64_t k) { dequantize_row_q5_1   (x, y, k); }

int main(int argc, char **argv) {
    assert(argc == 2);
    uint16_t endian = 1; assert(*(uint8_t *)&endian == 1);

    FILE *f = fopen(argv[1], "wb");
    assert(f);
    static const char magic[8] = "RKAT0001";
    assert(fwrite(magic, 1, 8, f) == 8);
    write_u32(f, 1u);   // format version
    write_u32(f, 14u);  // number of types

    block_iq3_xxs b_iq3_xxs[N_BLOCKS]; build_iq3_xxs(b_iq3_xxs);
    block_iq3_s   b_iq3_s  [N_BLOCKS]; build_iq3_s  (b_iq3_s);
    block_iq2_xxs b_iq2_xxs[N_BLOCKS]; build_iq2_xxs(b_iq2_xxs);
    block_iq2_xs  b_iq2_xs [N_BLOCKS]; build_iq2_xs (b_iq2_xs);
    block_iq2_s   b_iq2_s  [N_BLOCKS]; build_iq2_s  (b_iq2_s);
    block_iq1_s   b_iq1_s  [N_BLOCKS]; build_iq1_s  (b_iq1_s);
    block_iq1_m   b_iq1_m  [N_BLOCKS]; build_iq1_m  (b_iq1_m);
    block_iq4_xs  b_iq4_xs [N_BLOCKS]; build_iq4_xs (b_iq4_xs);
    block_iq4_nl  b_iq4_nl [N_BLOCKS]; build_iq4_nl (b_iq4_nl);
    block_q2_K    b_q2_k   [N_BLOCKS]; build_q2_k   (b_q2_k);
    block_q4_1    b_q4_1   [N_BLOCKS]; build_q4_1   (b_q4_1);
    block_q5_0    b_q5_0   [N_BLOCKS]; build_q5_0   (b_q5_0);
    block_q5_K    b_q5_k   [N_BLOCKS]; build_q5_k   (b_q5_k);
    block_q5_1    b_q5_1   [N_BLOCKS]; build_q5_1   (b_q5_1);

    emit_type(f, GGML_TYPE_IQ3_XXS, "IQ3_XXS", 256, sizeof(block_iq3_xxs), b_iq3_xxs, dq_wrap_iq3_xxs);
    emit_type(f, GGML_TYPE_IQ3_S,   "IQ3_S",   256, sizeof(block_iq3_s),   b_iq3_s,   dq_wrap_iq3_s);
    emit_type(f, GGML_TYPE_IQ2_XXS, "IQ2_XXS", 256, sizeof(block_iq2_xxs), b_iq2_xxs, dq_wrap_iq2_xxs);
    emit_type(f, GGML_TYPE_IQ2_XS,  "IQ2_XS",  256, sizeof(block_iq2_xs),  b_iq2_xs,  dq_wrap_iq2_xs);
    emit_type(f, GGML_TYPE_IQ2_S,   "IQ2_S",   256, sizeof(block_iq2_s),   b_iq2_s,   dq_wrap_iq2_s);
    emit_type(f, GGML_TYPE_IQ1_S,   "IQ1_S",   256, sizeof(block_iq1_s),   b_iq1_s,   dq_wrap_iq1_s);
    emit_type(f, GGML_TYPE_IQ1_M,   "IQ1_M",   256, sizeof(block_iq1_m),   b_iq1_m,   dq_wrap_iq1_m);
    emit_type(f, GGML_TYPE_IQ4_XS,  "IQ4_XS",  256, sizeof(block_iq4_xs),  b_iq4_xs,  dq_wrap_iq4_xs);
    emit_type(f, GGML_TYPE_IQ4_NL,  "IQ4_NL",   32, sizeof(block_iq4_nl),  b_iq4_nl,  dq_wrap_iq4_nl);
    emit_type(f, GGML_TYPE_Q2_K,    "Q2_K",    256, sizeof(block_q2_K),    b_q2_k,    dq_wrap_q2_k);
    emit_type(f, GGML_TYPE_Q4_1,    "Q4_1",     32, sizeof(block_q4_1),    b_q4_1,    dq_wrap_q4_1);
    emit_type(f, GGML_TYPE_Q5_0,    "Q5_0",     32, sizeof(block_q5_0),    b_q5_0,    dq_wrap_q5_0);
    emit_type(f, GGML_TYPE_Q5_K,    "Q5_K",    256, sizeof(block_q5_K),    b_q5_k,    dq_wrap_q5_k);
    emit_type(f, GGML_TYPE_Q5_1,    "Q5_1",     32, sizeof(block_q5_1),    b_q5_1,    dq_wrap_q5_1);

    assert(fclose(f) == 0);
    puts("ggml b12642: 14-type dequantization KAT vectors written");
    return 0;
}
