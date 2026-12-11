// R4.48.47 stage B: the NVFP4 expert tile's order (src/nvfp4_segt.h) against the decode body's, on the host.
//
// k_mvseg_nvfp4, the decode body of Inkling's NVFP4 expert stacks, gives lane l of a warp the 64-value blocks l,
// l + 32, ... of a row. Each block's four 16-value sub-blocks chain t = fma(w, x, t) over (element j, element j + 8)
// for j ascending, then fold s = fma(d, t, s) (its PTX: 16 fma.rn.f32 a sub-block, one for the fold, one in ue4m3f).
// Then warp_sum's shfl_down tree (offsets 16, 8, 4, 2, 1) and one multiply by the expert's factor. The re-blocked tile
// (k_mvsegt_nvfp4) has a THREAD compute all 32 lane partials of its outputs, walking them in that tree's post-order
// (nvt_leaf) and folding each into the pending subtrees as the shuffles pair them (nvt_fold); a lane with no block
// is the +0.0 an idle lane holds. This test emulates both on the host, the decode body lane by lane and shuffle by
// shuffle, and holds every output of the tile's order to it bit for bit: the widths of Inkling's two NVFP4 stacks
// (1152 and 2304) and the round edges around them, random rows and R4.48.33's hard inputs (nibble 8, which this
// codebook decodes to +0.0; all-zero blocks; the scale codes 0x00 and 0x7F, both 0; the subnormal scales; zero, signed
// zero, huge and subnormal activations). The device itself is held to k_mvseg_nvfp4 by test-inkling2-cuda.
//
// Built -ffp-contract=off: the host adds and multiplies exactly what the kernels' explicit operations do.
//
//     ./test-nvfp4-segt
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvfp4_segt.h"

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); g_fail++; } } while (0)

static uint32_t g_rng = 0x6d2b79f5u;
static unsigned rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return g_rng;
}

// kernels.cu's kv_mxfp4 and ue4m3f, written out again here (the test is the second reading, not a copy of a header)
static const float KV[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
static float ue4m3(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF, m = x & 0x7;
    if (e == 0) return ldexpf((float)m, -9);
    return ldexpf(1.0f + (float)m / 8.0f, e - 7);
}

// the decode body for one output: 32 lanes, each its blocks in order, then shfl_down's tree on the warp's values
// (an out-of-range source returns the lane's own value, as __shfl_down_sync does), lane 0's result times the factor
static float decode_body(const unsigned char *row, const float *x, int n_in, float scale) {
    const int nb = n_in / 64;
    float v[32];
    for (int l = 0; l < 32; l++) {
        float s = 0.0f;
        for (int b = l; b < nb; b += 32) {
            const unsigned char *blk = row + (size_t)b * 36;
            for (int sub = 0; sub < 4; sub++) {
                const float d = ue4m3(blk[sub]);
                const unsigned char *q = blk + 4 + sub * 8;
                const float *xp = x + (size_t)b * 64 + sub * 16;
                float t = 0.0f;
                for (int j = 0; j < 8; j++) {
                    t = fmaf(KV[q[j] & 0xF], xp[j], t);
                    t = fmaf(KV[q[j] >> 4], xp[j + 8], t);
                }
                s = fmaf(d, t, s);
            }
        }
        v[l] = s;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float nv[32];
        for (int l = 0; l < 32; l++) nv[l] = v[l] + (l + off < 32 ? v[l + off] : v[l]);
        memcpy(v, nv, sizeof v);
    }
    return v[0] * scale;
}

// the tile's order for one output, from the header's pieces
static float tile_order(const unsigned char *row, const float *x, int n_in, float scale) {
    const int nb = n_in / 64;
    nvt_tree tr;
    memset(&tr, 0, sizeof tr);
    for (int j = 0; j < 32; j++) {
        const int l = nvt_leaf(j);
        float s = 0.0f;
        for (int b = l; b < nb; b += 32) {
            const unsigned char *blk = row + (size_t)b * 36;
            for (int sub = 0; sub < 4; sub++) {
                const unsigned char *q = blk + 4 + sub * 8;
                float w[16];
                for (int k = 0; k < 8; k++) { w[k] = KV[q[k] & 0xF]; w[8 + k] = KV[q[k] >> 4]; }
                s = nvt_sub(s, ue4m3(blk[sub]), w, x + (size_t)b * 64 + sub * 16);
            }
        }
        nvt_fold(&tr, j, s);
    }
    return tr.root * scale;
}

static int same_bits(float a, float b) { uint32_t u, v; memcpy(&u, &a, 4); memcpy(&v, &b, 4); return u == v; }

// rows: 0 random (any scale byte, the 0x00 / 0x7F / subnormal codes among them), 1 every nibble 8 (+0.0), 2 every
// other block all zero bytes, 3 subnormal scales only (exponent field 0), 4 and 5 random with sane scales
#define NR 6
static void fill_rows(unsigned char *w, int nb) {
    const size_t rb = (size_t)nb * 36;
    for (int r = 0; r < NR; r++)
        for (int b = 0; b < nb; b++) {
            unsigned char *blk = w + r * rb + (size_t)b * 36;
            for (int k = 0; k < 36; k++) blk[k] = (unsigned char)rnd();
            if (r == 1) for (int k = 4; k < 36; k++) blk[k] = 0x88;
            if (r == 2 && (b & 1)) memset(blk, 0, 36);
            if (r == 3) for (int k = 0; k < 4; k++) blk[k] = (unsigned char)(rnd() % 8);   // e = 0, m 0..7
            if (r >= 4) for (int k = 0; k < 4; k++) blk[k] = (unsigned char)(0x30 + rnd() % 16);
        }
    w[0] = 0x00; w[1] = 0x7F;   // row 0's first scales: the two zero codes
}
// columns: 0 random, 1 all zero, 2 all -0.0, 3 huge and subnormal mixed (overflow and underflow in the chains), 4 random
#define NC 5
static void fill_cols(float *x, int n_in) {
    for (int c = 0; c < NC; c++)
        for (int i = 0; i < n_in; i++) {
            float v = (float)((int)(rnd() % 2001u) - 1000) / 250.0f;
            if (c == 1) v = 0.0f;
            if (c == 2) v = -0.0f;
            if (c == 3) v = (i % 3 == 0) ? 3.0e37f * v : (i % 3 == 1 ? 1.0e-39f * v : v);
            x[(size_t)c * n_in + i] = v;
        }
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    // the leaf order: a permutation of the 32 lanes, the 5-bit reversal (0, 16, 8, 24, 4, ...)
    {
        int seen[32] = { 0 }, ok = 1;
        for (int j = 0; j < 32; j++) {
            const int l = nvt_leaf(j);
            if (l < 0 || l > 31 || seen[l]++) ok = 0;
        }
        CHECK(ok && nvt_leaf(0) == 0 && nvt_leaf(1) == 16 && nvt_leaf(2) == 8 && nvt_leaf(3) == 24 && nvt_leaf(31) == 31,
              "nvt_leaf is the 5-bit reversal of the step, a permutation of the 32 lanes");
    }
    // the outputs: the decode body's bits at every width, row and column
    static const int widths[] = { 64, 128, 1152, 1984, 2048, 2112, 2304, 4096, 4160 };
    for (size_t k = 0; k < sizeof widths / sizeof *widths; k++) {
        const int n_in = widths[k], nb = n_in / 64;
        unsigned char *w = malloc((size_t)NR * nb * 36);
        float *x = malloc(sizeof(float) * NC * (size_t)n_in);
        if (!w || !x) { printf("FAIL: out of memory\n"); return 1; }
        fill_rows(w, nb);
        fill_cols(x, n_in);
        static const float scales[] = { 1.0f, 0.75f, 3.0e-3f };
        long nd = 0, nv = 0;
        for (int r = 0; r < NR; r++)
            for (int c = 0; c < NC; c++)
                for (size_t si = 0; si < sizeof scales / sizeof *scales; si++) {
                    const unsigned char *row = w + (size_t)r * nb * 36;
                    const float *xc = x + (size_t)c * n_in;
                    nd += !same_bits(decode_body(row, xc, n_in, scales[si]), tile_order(row, xc, n_in, scales[si]));
                    nv++;
                }
        CHECK(nd == 0, "n_in %d (%d blocks, %d rounds of the decode's 32 lanes): %ld of %ld outputs of the tile's order "
              "differ in their bits from the decode body's (want 0)", n_in, nb, (nb + 31) / 32, nd, nv);
        free(w);
        free(x);
    }
    if (g_fail) { printf("test-nvfp4-segt: %d FAILED\n", g_fail); return 1; }
    printf("test-nvfp4-segt: PASS\n");
    return 0;
}
