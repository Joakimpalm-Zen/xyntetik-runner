// The CUDA codebook decode primitives, executed on the host.
//
// src/iq_decode.h is the arithmetic the device runs for the sign expansion
// and the grid-byte magnitudes of the seven codebook i-quant kernels. nvcc
// compiles it into kernels.cu; this test compiles the same file with the C
// compiler and holds every function to the host tables in
// quants_iq_grids.h, exhaustively over its inputs. Until 2026-09-14 the
// only test in this area compared the host table to a Python formula and
// never touched the device code: the v0.5.3 review changed the helper's
// parity term to a constant and all tests stayed green.
//
//     ./test-iq-decode
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iq_decode.h"
#include "quants.h"
#include "fp16.h"
#include "quants_iq_grids.h"

static int g_fail = 0;
#define CK(cond, ...) do { if (!(cond)) { \
    fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); g_fail = 1; } } while (0)

static uint32_t g_rng = 0x9e3779b9u;
static unsigned rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return g_rng;
}

// A random half that is finite and not tiny: the block scale of a real
// file. Subnormal and zero scales are covered by the explicit cases.
static void put_f16(iq_byte *p, unsigned bits) { p[0] = bits & 0xFF; p[1] = bits >> 8; }
static unsigned rnd_f16_scale(void) {
    unsigned e = 1 + rnd() % 29;              // exponents 1..29: 2^-14 .. 2^14
    return (rnd() & 0x8000u) | (e << 10) | (rnd() & 0x3ffu);
}

static int f32_bits_equal(float a, float b) {
    uint32_t x, y;
    memcpy(&x, &a, 4); memcpy(&y, &b, 4);
    return x == y;
}

// The tensor-core staging decoder of one 256-weight block, all four
// segments, against the host decoder the CUDA kernels are twins of.
// Bitwise: both compute d * scale * (+/- magnitude) in f32 in the same order.
typedef void (*stage64_fn)(float *dst, const iq_byte *blk, int seg);
static int stage_block_matches(int type, const iq_byte *blk, stage64_fn stage,
                               const char *what) {
    float want[256], got[256];
    dequant_row(type, blk, want, 256);
    for (int seg = 0; seg < 4; seg++) stage(got + 64 * seg, blk, seg);
    for (int i = 0; i < 256; i++)
        if (!f32_bits_equal(want[i], got[i])) {
            fprintf(stderr, "FAIL: %s element %d: staged %.9g, dequant_row %.9g\n",
                    what, i, (double)got[i], (double)want[i]);
            g_fail = 1;
            return 0;
        }
    return 1;
}

static void stage_iq3s(float *dst, const iq_byte *blk, int seg) {
    iq3s_stage64(dst, blk, seg, iq3s_grid);
}

// IQ3_S hand-built block: every field set to a value whose decoded weight
// is computed here from the format's definition, not from any decoder.
//   d = 2.0 (0x4000); scales[0] = 0x21 (sub-block 0 scale 1 -> 3, sub-block
//   1 scale 2 -> 5); scales[1..3] = 0x00 (scale 1 each); every index byte
//   0, qh[0] bit 0 set (index 0 of sub-block 0 becomes 256 -> grid entry
//   256), signs[0] = 0x81 (weight 0 and weight 7 of the first octet
//   negative), all other signs 0.
//   grid[0] = 0x01010101 (magnitudes 1,1,1,1), grid[256] is the table's
//   own entry: its byte j is the magnitude of weight j.
static void iq3s_known_block(void) {
    iq_byte blk[110];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);              // d = 2.0
    blk[106] = 0x21;                   // scales: sub-block 0 -> 1+2*1, sub-block 1 -> 1+2*2
    blk[66] = 0x01;                    // qh[0] bit 0: index 0 of sub-block 0 gets +256
    blk[74] = 0x81;                    // signs[0]: weights 0 and 7 of octet 0 negative
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq3s(got + 64 * seg, blk, seg);
    unsigned g256 = iq3s_grid[256], g0 = iq3s_grid[0];
    CK(g0 == 0x01010101u, "iq3s_grid[0] is the all-ones entry (%08x)", g0);
    // octet 0 of sub-block 0: first four from grid[256] (index 0 | 256),
    // scale 3, d 2 -> 6 * mag; weight 0 negative
    for (int j = 0; j < 4; j++) {
        float mag = (float)((g256 >> (8 * j)) & 0xFF);
        float want = 6.0f * (j == 0 ? -mag : mag);
        CK(got[j] == want, "IQ3_S known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    // next four from grid[0] (index 0, qh bit 1 clear): 6 * 1, weight 7 negative
    for (int j = 4; j < 8; j++) {
        float want = j == 7 ? -6.0f : 6.0f;
        CK(got[j] == want, "IQ3_S known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    // the rest of sub-block 0: 6 * 1, positive
    for (int j = 8; j < 32; j++) CK(got[j] == 6.0f, "IQ3_S known block: weight %d = %g", j, (double)got[j]);
    // sub-block 1: scale 5 -> 10 * 1
    for (int j = 32; j < 64; j++) CK(got[j] == 10.0f, "IQ3_S known block: weight %d = %g", j, (double)got[j]);
    // sub-blocks 2..7: scale 1 -> 2 * 1
    for (int j = 64; j < 256; j++) CK(got[j] == 2.0f, "IQ3_S known block: weight %d = %g", j, (double)got[j]);
    // and the same block through dequant_row, bit for bit
    stage_block_matches(T_IQ3_S, blk, stage_iq3s, "IQ3_S known block");
}

// 500 random blocks of a format plus the scale corners (zero, the smallest
// subnormal, the largest half, both signs), each held to dequant_row
static void random_blocks(int type, size_t nbytes, stage64_fn stage, const char *name) {
    iq_byte blk[160];
    char what[64];
    snprintf(what, sizeof what, "%s random block", name);
    for (int n = 0; n < 500; n++) {
        for (size_t i = 0; i < nbytes; i++) blk[i] = (iq_byte)rnd();
        put_f16(blk, rnd_f16_scale());
        if (!stage_block_matches(type, blk, stage, what)) return;
    }
    static const unsigned corners[] = { 0x0000, 0x0001, 0x7bff, 0x8001, 0xfbff };
    snprintf(what, sizeof what, "%s scale corner", name);
    for (size_t c = 0; c < sizeof corners / sizeof *corners; c++) {
        for (size_t i = 0; i < nbytes; i++) blk[i] = (iq_byte)rnd();
        put_f16(blk, corners[c]);
        if (!stage_block_matches(type, blk, stage, what)) return;
    }
}

// the host tables are uint64_t, which glibc spells unsigned long; the
// device header's iq_u64 is unsigned long long. Same width, same bytes.
_Static_assert(sizeof(iq_u64) == sizeof(uint64_t), "iq_u64 is a 64-bit word");
#define G64(t) ((const iq_u64 *)(t))
static void stage_iq3xxs(float *dst, const iq_byte *blk, int seg) { iq3xxs_stage64(dst, blk, seg, iq3xxs_grid); }
static void stage_iq2s(float *dst, const iq_byte *blk, int seg)   { iq2s_stage64(dst, blk, seg, G64(iq2s_grid)); }
static void stage_iq2xs(float *dst, const iq_byte *blk, int seg)  { iq2xs_stage64(dst, blk, seg, G64(iq2xs_grid)); }
static void stage_iq2xxs(float *dst, const iq_byte *blk, int seg) { iq2xxs_stage64(dst, blk, seg, G64(iq2xxs_grid)); }

static float mag8(iq_u64 g, int j) { return (float)((g >> (8 * j)) & 0xFF); }
static float mag4(unsigned g, int j) { return (float)((g >> (8 * j)) & 0xFF); }

// IQ3_XXS hand-built block, d = 2.0. Sub-block 0's word at byte 66 is
// 0x30000001: scale nibble 3 in the TOP of a field that is only 2-byte
// aligned (db = 2 * 3.5 / 2 = 3.5), sign index 1 for octet 0 (expands to
// 0x81: weight 0 of the first grid, weight 3 of the second, negative). Every
// index is 0, grid[0] = 0x04040404. Sub-blocks 1..7 have a zero word:
// scale nibble 0, db = 2 * 0.5 / 2 = 0.5.
static void iq3xxs_known_block(void) {
    iq_byte blk[98];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);
    blk[66] = 0x01; blk[69] = 0x30;
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq3xxs(got + 64 * seg, blk, seg);
    CK(iq3xxs_grid[0] == 0x04040404u, "iq3xxs_grid[0] (%08x)", iq3xxs_grid[0]);
    for (int j = 0; j < 8; j++) {
        float want = 3.5f * 4.0f * ((j == 0 || j == 7) ? -1.0f : 1.0f);
        CK(got[j] == want, "IQ3_XXS known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    for (int j = 8; j < 32; j++) CK(got[j] == 14.0f, "IQ3_XXS known block: weight %d = %g", j, (double)got[j]);
    for (int j = 32; j < 256; j++) CK(got[j] == 2.0f, "IQ3_XXS known block: weight %d = %g", j, (double)got[j]);
    stage_block_matches(T_IQ3_XXS, blk, stage_iq3xxs, "IQ3_XXS known block");
}

// IQ2_S hand-built block, d = 2.0. Sub-block 0: scale byte 0x21 (weights
// 0..15 scale (0.5+1)/4 -> db 0.75, weights 16..31 (0.5+2)/4 -> 1.25),
// high-bit byte 0x01 (index 0 of octet 0 becomes 256: the ten-bit index),
// direct sign byte 0x81 on octet 0, every index byte 0. grid[0] is the
// all-8 entry; sub-blocks 1..7 have scale byte 0 -> db 0.25.
static void iq2s_known_block(void) {
    iq_byte blk[82];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);
    blk[74] = 0x21; blk[66] = 0x01; blk[34] = 0x81;
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq2s(got + 64 * seg, blk, seg);
    CK(iq2s_grid[0] == 0x0808080808080808ull, "iq2s_grid[0]");
    iq_u64 g256 = iq2s_grid[256];
    for (int j = 0; j < 8; j++) {
        float want = 0.75f * mag8(g256, j) * ((j == 0 || j == 7) ? -1.0f : 1.0f);
        CK(got[j] == want, "IQ2_S known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    for (int j = 8; j < 16; j++) CK(got[j] == 6.0f, "IQ2_S known block: weight %d = %g", j, (double)got[j]);
    for (int j = 16; j < 32; j++) CK(got[j] == 10.0f, "IQ2_S known block: weight %d = %g", j, (double)got[j]);
    for (int j = 32; j < 256; j++) CK(got[j] == 2.0f, "IQ2_S known block: weight %d = %g", j, (double)got[j]);
    stage_block_matches(T_IQ2_S, blk, stage_iq2s, "IQ2_S known block");
}

// IQ2_XS hand-built block, d = 2.0. Sub-block 0's first word is 0x0201:
// nine-bit index 1 and seven-bit sign index 1 sharing the 16 bits (grid[1]
// has 0x2b in byte 0 and 8 elsewhere; the sign expands to 0x81). Scale byte
// 0x21 as in IQ2_S. Other words 0 (grid[0], signs 0); sub-blocks 1..7 scale
// byte 0 -> db 0.25.
static void iq2xs_known_block(void) {
    iq_byte blk[74];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);
    blk[2] = 0x01; blk[3] = 0x02; blk[66] = 0x21;
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq2xs(got + 64 * seg, blk, seg);
    iq_u64 g1 = iq2xs_grid[1];
    CK((g1 & 0xFF) == 0x2b && ((g1 >> 8) & 0xFF) == 8, "iq2xs_grid[1] (%016llx)", g1);
    for (int j = 0; j < 8; j++) {
        float want = 0.75f * mag8(g1, j) * ((j == 0 || j == 7) ? -1.0f : 1.0f);
        CK(got[j] == want, "IQ2_XS known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    for (int j = 8; j < 16; j++) CK(got[j] == 6.0f, "IQ2_XS known block: weight %d = %g", j, (double)got[j]);
    for (int j = 16; j < 32; j++) CK(got[j] == 10.0f, "IQ2_XS known block: weight %d = %g", j, (double)got[j]);
    for (int j = 32; j < 256; j++) CK(got[j] == 2.0f, "IQ2_XS known block: weight %d = %g", j, (double)got[j]);
    stage_block_matches(T_IQ2_XS, blk, stage_iq2xs, "IQ2_XS known block");
}

static void stage_iq1s(float *dst, const iq_byte *blk, int seg) { iq1s_stage64(dst, blk, seg, G64(iq1s_grid)); }
static void stage_iq1m(float *dst, const iq_byte *blk, int seg) { iq1m_stage64(dst, blk, seg, G64(iq1s_grid)); }
static float sbyte8(iq_u64 g, int j) { return (float)(int8_t)((g >> (8 * j)) & 0xFF); }

// IQ1_S hand-built block, d = 2.0. Sub-block 0's word is 0xB001: scale 3
// in bits 12-14 (dl = 2 * 7 = 14), the delta sign in bit 15 (negative), and
// high index bits 1 for octet 0 (index 256). Every index byte 0;
// grid[0] is all -1. Sub-blocks 1..7 have a zero word: dl 2, delta +1/8.
static void iq1s_known_block(void) {
    iq_byte blk[50];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);
    blk[34] = 0x01; blk[35] = 0xB0;
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq1s(got + 64 * seg, blk, seg);
    CK(iq1s_grid[0] == 0xffffffffffffffffull, "iq1s_grid[0]");
    iq_u64 g256 = iq1s_grid[256];
    for (int j = 0; j < 8; j++) {
        float want = 14.0f * (sbyte8(g256, j) - 0.125f);
        CK(got[j] == want, "IQ1_S known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    for (int j = 8; j < 32; j++) CK(got[j] == -15.75f, "IQ1_S known block: weight %d = %g", j, (double)got[j]);
    for (int j = 32; j < 256; j++) CK(got[j] == -1.75f, "IQ1_S known block: weight %d = %g", j, (double)got[j]);
    stage_block_matches(T_IQ1_S, blk, stage_iq1s, "IQ1_S known block");
}

// IQ1_M hand-built block. The half scale 2.0 (0x4000) is scattered: its top
// nibble 4 sits in the top nibble of the fourth scale word, the other three
// nibbles are 0. The first scale word's low 12 bits are 0x00B: sub-block 0
// has scale 3 for weights 0..15 (dl 14) and 1 for weights 16..31 (dl 6),
// sub-block 1 zero (dl 2). High-bit byte 0 is 0x09: index 256 and a
// negative delta for octet 0, index 0 and a positive delta for octet 1.
// Every index byte 0; grid[0] is all -1.
static void iq1m_known_block(void) {
    iq_byte blk[56];
    memset(blk, 0, sizeof blk);
    blk[48] = 0x0B; blk[49] = 0x00;      // scale word 0
    blk[54] = 0x00; blk[55] = 0x40;      // scale word 3: top nibble of d
    blk[32] = 0x09;
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq1m(got + 64 * seg, blk, seg);
    iq_u64 g256 = iq1s_grid[256];
    for (int j = 0; j < 8; j++) {
        float want = 14.0f * (sbyte8(g256, j) - 0.125f);
        CK(got[j] == want, "IQ1_M known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    for (int j = 8; j < 16; j++) CK(got[j] == -12.25f, "IQ1_M known block: weight %d = %g", j, (double)got[j]);
    for (int j = 16; j < 32; j++) CK(got[j] == -5.25f, "IQ1_M known block: weight %d = %g", j, (double)got[j]);
    for (int j = 32; j < 256; j++) CK(got[j] == -1.75f, "IQ1_M known block: weight %d = %g", j, (double)got[j]);
    stage_block_matches(T_IQ1_M, blk, stage_iq1m, "IQ1_M known block");
}

// IQ1_M random blocks: the half scale is reassembled from four nibbles, so
// the corner scales are planted nibble by nibble
static void iq1m_random_blocks(void) {
    iq_byte blk[56];
    static const unsigned corners[] = { 0x0000, 0x0001, 0x7bff, 0x8001, 0xfbff, 0x4000 };
    for (int n = 0; n < 500 + 6; n++) {
        for (size_t i = 0; i < sizeof blk; i++) blk[i] = (iq_byte)rnd();
        unsigned sd = n < 500 ? rnd_f16_scale() : corners[n - 500];
        // nibble k of sd into the top nibble of scale word k
        for (int k = 0; k < 4; k++) {
            unsigned w = blk[48 + 2 * k] | (blk[49 + 2 * k] << 8);
            w = (w & 0x0fff) | (((sd >> (4 * k)) & 0xf) << 12);
            blk[48 + 2 * k] = w & 0xff; blk[49 + 2 * k] = w >> 8;
        }
        if (!stage_block_matches(T_IQ1_M, blk, stage_iq1m, n < 500 ? "IQ1_M random block" : "IQ1_M scale corner")) return;
    }
}

// the IQ4 codebook, the format's values (quants.c keeps its own copy)
static const signed char KV_IQ4[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};
static void stage_iq4xs(float *dst, const iq_byte *blk, int seg) { iq4xs_stage64(dst, blk, seg, KV_IQ4); }

// IQ4_XS hand-built block, d = 2.0. Sub-block 0's scale is 6 bits: low
// nibble 0xF from scales_l[0] and high bits 1 from bits 0-1 of scales_h,
// ls = 31, dl = 2 * (31 - 32) = -2; sub-block 1's low nibble is 0 and its
// high bits (bits 2-3 of scales_h) 2, ls = 32, dl = 0; the rest ls = 0,
// dl = -64. Nibble bytes: the first byte of sub-block 0 is 0xF0 (weight 0
// takes codebook[0] = -127, weight 16 takes codebook[15] = 113), all
// other bytes 0 (codebook[0] twice).
static void iq4xs_known_block(void) {
    iq_byte blk[136];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);
    blk[2] = 0x09; blk[3] = 0x00;    // scales_h: sub-block 0 -> 1, sub-block 1 -> 2
    blk[4] = 0x0F;                   // scales_l: sub-block 0 low nibble 0xF, sub-block 1 0
    blk[8] = 0xF0;
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq4xs(got + 64 * seg, blk, seg);
    CK(got[0] == -2.0f * -127.0f, "IQ4_XS known block: weight 0 = %g", (double)got[0]);
    CK(got[16] == -2.0f * 113.0f, "IQ4_XS known block: weight 16 = %g", (double)got[16]);
    for (int j = 1; j < 32; j++) if (j != 16)
        CK(got[j] == 254.0f, "IQ4_XS known block: weight %d = %g", j, (double)got[j]);
    for (int j = 32; j < 64; j++) CK(got[j] == 0.0f, "IQ4_XS known block: weight %d = %g", j, (double)got[j]);
    for (int j = 64; j < 256; j++) CK(got[j] == 8128.0f, "IQ4_XS known block: weight %d = %g", j, (double)got[j]);
    stage_block_matches(T_IQ4_XS, blk, stage_iq4xs, "IQ4_XS known block");
}

// IQ4_NL: 32-weight blocks, held to dequant_row one block at a time; the
// hand-built block has d = 2.0 and a first byte of 0xF0
static void iq4nl_blocks(void) {
    iq_byte blk[18];
    float want[32], got[32];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);
    blk[2] = 0xF0;
    iq4nl_stage32(got, blk, KV_IQ4);
    CK(got[0] == -254.0f && got[16] == 226.0f && got[1] == -254.0f && got[17] == -254.0f,
       "IQ4_NL known block: %g %g %g %g", (double)got[0], (double)got[16], (double)got[1], (double)got[17]);
    static const unsigned corners[] = { 0x0000, 0x0001, 0x7bff, 0x8001, 0xfbff };
    for (int n = 0; n < 505; n++) {
        for (size_t i = 0; i < sizeof blk; i++) blk[i] = (iq_byte)rnd();
        put_f16(blk, n < 500 ? rnd_f16_scale() : corners[n - 500]);
        dequant_row(T_IQ4_NL, blk, want, 32);
        iq4nl_stage32(got, blk, KV_IQ4);
        for (int i = 0; i < 32; i++)
            if (!f32_bits_equal(want[i], got[i])) {
                CK(0, "IQ4_NL block %d element %d: staged %.9g, dequant_row %.9g", n, i, (double)got[i], (double)want[i]);
                return;
            }
    }
}

// IQ2_XXS hand-built block, d = 2.0. Sub-block 0: index bytes 1,0,0,0 and
// the word 0x30000001 at byte 6 (scale 3 -> db = 2 * 3.5 / 4 = 1.75, sign
// index 1 for octet 0), read from a 2-byte aligned address in a 66-byte
// block. Sub-blocks 1..7 zero: db 0.25 on grid[0].
static void iq2xxs_known_block(void) {
    iq_byte blk[66];
    memset(blk, 0, sizeof blk);
    put_f16(blk, 0x4000);
    blk[2] = 0x01; blk[6] = 0x01; blk[9] = 0x30;
    float got[256];
    for (int seg = 0; seg < 4; seg++) stage_iq2xxs(got + 64 * seg, blk, seg);
    iq_u64 g1 = iq2xxs_grid[1];
    CK(iq2xxs_grid[0] == 0x0808080808080808ull, "iq2xxs_grid[0]");
    for (int j = 0; j < 8; j++) {
        float want = 1.75f * mag8(g1, j) * ((j == 0 || j == 7) ? -1.0f : 1.0f);
        CK(got[j] == want, "IQ2_XXS known block: weight %d = %g, want %g", j, (double)got[j], (double)want);
    }
    for (int j = 8; j < 32; j++) CK(got[j] == 14.0f, "IQ2_XXS known block: weight %d = %g", j, (double)got[j]);
    for (int j = 32; j < 256; j++) CK(got[j] == 2.0f, "IQ2_XXS known block: weight %d = %g", j, (double)got[j]);
    stage_block_matches(T_IQ2_XXS, blk, stage_iq2xxs, "IQ2_XXS known block");
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    f16_init();
    // 1. the 7-bit sign index expands to the table entry, all 128
    for (unsigned i = 0; i < 128; i++)
        CK(iq_signs7(i) == ksigns_iq2xs[i],
           "iq_signs7(%u) = %u, ksigns_iq2xs = %u", i, iq_signs7(i), ksigns_iq2xs[i]);
    // and the expansion is closed: bit 7 is the only bit it may add
    for (unsigned i = 0; i < 128; i++)
        CK((iq_signs7(i) & 0x7F) == i, "iq_signs7(%u) changed the low bits", i);

    // 2. an 8-magnitude grid entry: byte j is weight j, sign bit j (the host
    //    decoders test signs & kmask_iq2xs[j]) negates it. Every sign byte.
    const iq_u64 g8 = 0x0807060504030201ull;
    for (unsigned signs = 0; signs < 256; signs++)
        for (int j = 0; j < 8; j++) {
            float mag = (float)(j + 1);
            float want = (signs & kmask_iq2xs[j]) ? -mag : mag;
            CK(iq_w8(g8, j, signs) == want, "iq_w8 signs %u j %d: %g, want %g",
               signs, j, (double)iq_w8(g8, j, signs), (double)want);
        }
    // the 0 and 255 magnitudes survive the byte extraction
    CK(iq_w8(0x00ull, 3, 0) == 0.0f, "iq_w8 zero magnitude");
    CK(iq_w8(0xFF00000000000000ull, 7, 0) == 255.0f, "iq_w8 byte 7");
    CK(iq_w8(0xFF00000000000000ull, 7, 0x80) == -255.0f, "iq_w8 byte 7 negated");

    // 3. a 4-magnitude entry, and the kernels' second half convention: the
    //    upper four sign bits reach iq_w4 as (signs >> 4)
    const unsigned g4 = 0x04030201u;
    for (unsigned signs = 0; signs < 256; signs++)
        for (int j = 0; j < 4; j++) {
            float mag = (float)(j + 1);
            float want_lo = (signs & kmask_iq2xs[j]) ? -mag : mag;
            float want_hi = (signs & kmask_iq2xs[j + 4]) ? -mag : mag;
            CK(iq_w4(g4, j, signs) == want_lo, "iq_w4 low signs %u j %d", signs, j);
            CK(iq_w4(g4, j, signs >> 4) == want_hi, "iq_w4 high signs %u j %d", signs, j);
        }

    // 4. IQ1 grid bytes are signed and carry the delta: every byte value,
    //    both delta signs, every byte position
    for (unsigned b = 0; b < 256; b++)
        for (int j = 0; j < 8; j++) {
            iq_u64 g = (iq_u64)b << (8 * j);
            float sb = (float)(int8_t)b;
            CK(iq1_w(g, j, IQ1_DELTA) == sb + 0.125f, "iq1_w byte %u j %d +delta", b, j);
            CK(iq1_w(g, j, -IQ1_DELTA) == sb - 0.125f, "iq1_w byte %u j %d -delta", b, j);
        }
    // the grid values the format actually stores
    CK(iq1_w(0xffull, 0, IQ1_DELTA) == -0.875f, "iq1_w -1 + delta");
    CK(iq1_w(0x01ull, 0, -IQ1_DELTA) == 0.875f, "iq1_w 1 - delta");

    // 5. the 2-byte aligned field reads are little-endian, matching the
    //    host decoders' memcpy of the same bytes
    iq_byte buf[6] = { 0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a };
    CK(iq_ld16(buf) == 0x1234u, "iq_ld16");
    CK(iq_ld16(buf + 2) == 0x5678u, "iq_ld16 offset 2");
    CK(iq_ld32a2(buf) == 0x56781234u, "iq_ld32a2");
    CK(iq_ld32a2(buf + 2) == 0x9abc5678u, "iq_ld32a2 offset 2");

    // 6. the half conversion the host stager reads block scales with, against
    //    the engine's own table, every one of the 65536 bit patterns
    for (unsigned h = 0; h < 0x10000; h++) {
        iq_byte p[2] = { (iq_byte)(h & 0xFF), (iq_byte)(h >> 8) };
        float a = iq_f16(p), b = f16_to_f32((uint16_t)h);
        if (!f32_bits_equal(a, b) && !(a != a && b != b)) {
            CK(0, "iq_f16(%04x) = %.9g, f16_to_f32 = %.9g", h, (double)a, (double)b);
            break;
        }
    }

    // 7. the tensor-core staging decoders, block by block: a hand-built
    //    block per format from the format's definition, then 500 random
    //    blocks and the scale corners against dequant_row
    iq3s_known_block();
    random_blocks(T_IQ3_S, 110, stage_iq3s, "IQ3_S");
    iq3xxs_known_block();
    random_blocks(T_IQ3_XXS, 98, stage_iq3xxs, "IQ3_XXS");
    iq2s_known_block();
    random_blocks(T_IQ2_S, 82, stage_iq2s, "IQ2_S");
    iq2xs_known_block();
    random_blocks(T_IQ2_XS, 74, stage_iq2xs, "IQ2_XS");
    iq2xxs_known_block();
    random_blocks(T_IQ2_XXS, 66, stage_iq2xxs, "IQ2_XXS");
    iq1s_known_block();
    random_blocks(T_IQ1_S, 50, stage_iq1s, "IQ1_S");
    iq1m_known_block();
    iq1m_random_blocks();
    iq4xs_known_block();
    random_blocks(T_IQ4_XS, 136, stage_iq4xs, "IQ4_XS");
    iq4nl_blocks();
    (void)mag4;

    printf(g_fail ? "iq-decode: FAILED\n"
                  : "iq-decode: ok (128 sign expansions, 2048+2048 grid signs, "
                    "4096 IQ1 values, field reads, 65536 halves; staging of "
                    "IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, IQ4_XS, IQ4_NL: 1 known + 500 random "
                    "+ 5 corner blocks each, bitwise)\n");
    return g_fail;
}
