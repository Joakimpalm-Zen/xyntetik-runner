// NemoChonk's Metal device interface refuses a launch whose arguments do not hold what the kernel reads and writes
// (metal.m nc_launch_contract and gpu_nc_launch's span resolution). Each case is a real kernel through gpu.h's
// public calls: a launch that fits runs and its output is the
// product a host loop computes (the anchor); then the same launch with a slice truncated by one row, a handle a few
// bytes from its buffer's end, a size past any buffer, a ring stride whose extent wraps 64 bits (it would wrap to a
// small, accepted size unchecked), a ring one slot short of a verify chunk, a ring slot outside 0..4, a negative size,
// the wrong threadgroup shape, a grid that does not cover the work, group memory below the kernel's need or past the
// device's, a router wider than the kernel's tables, token ids past the embedding table and expert tasks past their
// slices, an argument slot with no value, a zero size under a non-empty grid, a second grid row for a one-row kernel,
// token ids at an unaligned address: each is refused before anything is encoded, and the handle stays usable (a
// fitting launch after them still runs, to the same bits). Then the data only the device sees: a sparse attention's
// selected key past its causal window and a router token with no expert above -1e38 are read as row 0 / expert 0,
// reported in the handle's error word, and the next drain voids the work and fails the handle (each on its own).
// Without a Metal device route on this build or machine it says so and passes.
#include "compat.h"
#include "gpu.h"
#include "test_stdout.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef RUNNER_GPU_METAL
static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); failures++; } } while (0)

static uint16_t f16_bits(float v) {   // a finite, normal-range value as IEEE half (round toward zero is enough here)
    uint32_t u; memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int ex = (int)((u >> 23) & 0xFF) - 127 + 15;
    if (ex <= 0) return (uint16_t)sign;
    return (uint16_t)(sign | ((uint32_t)ex << 10) | ((u >> 13) & 0x3FFu));
}
static float f16_val(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, ex = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t u = ex ? (sign | ((ex + 112u) << 23) | (m << 13)) : sign;
    float f; memcpy(&f, &u, 4); return f;
}

// matvec_q8_0: W [n_out rows of n_in/32 blocks of 34 bytes], X [T][n_in], Y [T][n_out]
static bool mv(gpu_nc *g, uint64_t W, uint64_t X, uint64_t Y, int n_in, int n_out, int T, unsigned bx, unsigned gx) {
    void *a[] = { &W, &X, &Y, &n_in, &n_out, &T };
    return gpu_nc_launch(g, GPU_NC_K_MV_Q8, gx ? gx : (unsigned)((n_out + 31) / 32), (unsigned)((T + 7) / 8), 1,
                         bx, 1, 1, 0, 0, a);
}

// A[k,i] = k + 1 and B[j,k] = 1 + j%3. With constant input row t+1
// the sum over rank is triangular. All products and partial sums fit
// exactly in binary32, even at rank 512, so no tolerance is needed.
static bool adapter_ranks(gpu_nc *g) {
    enum { IN = 11, OUT = 33, ROWS = 2, MAX_R = 512 };
    const int ranks[] = { 1, 31, 32, 33, 511, MAX_R };
    float x[ROWS * IN], y[ROWS * OUT], a[MAX_R * IN], b[MAX_R * OUT];
    uint64_t X = 0, Y = 0, A = 0, B = 0, tmp = 0;
    bool ok = false;
    if (!gpu_nc_alloc(g, &X, sizeof x) || !gpu_nc_alloc(g, &Y, sizeof y) ||
        !gpu_nc_alloc(g, &A, sizeof a) || !gpu_nc_alloc(g, &B, sizeof b) ||
        !gpu_nc_alloc(g, &tmp, sizeof(float) * ROWS * MAX_R)) goto done;
    for (int i = 0; i < ROWS * IN; i++) x[i] = (float)(1 + i / IN);
    for (int i = 0; i < MAX_R * IN; i++) a[i] = (float)(1 + i / IN);
    if (!gpu_nc_htod(g, X, x, sizeof x) || !gpu_nc_htod(g, A, a, sizeof a)) goto done;
    for (size_t z = 0; z < sizeof ranks / sizeof *ranks; z++) {
        const int r = ranks[z];
        for (int i = 0; i < r * OUT; i++) b[i] = (float)(1 + (i / r) % 3);
        for (int i = 0; i < ROWS * OUT; i++) y[i] = (float)i;
        if (!gpu_nc_htod(g, B, b, sizeof(float) * (size_t)r * OUT) || !gpu_nc_htod(g, Y, y, sizeof y) ||
            !gpu_nc_lora_apply(g, X, Y, A, B, tmp, r, IN, OUT, ROWS, -0.5f) ||
            !gpu_nc_sync(g) || !gpu_nc_dtoh(g, y, Y, sizeof y)) goto done;
        for (int i = 0; i < ROWS * OUT; i++) {
            const int sum = IN * (1 + i / OUT) * (1 + (i % OUT) % 3) * r * (r + 1) / 2;
            if (y[i] != (float)i - 0.5f * (float)sum) goto done;
        }
    }
    ok = true;
done:
    gpu_nc_free_ptr(g, X); gpu_nc_free_ptr(g, Y); gpu_nc_free_ptr(g, A);
    gpu_nc_free_ptr(g, B); gpu_nc_free_ptr(g, tmp);
    return ok;
}

#endif

int main(void) {
    test_stdout_by_line();
#ifndef RUNNER_GPU_METAL
    printf("nc metal spans: skipped (not a Metal build)\n");
    return 0;
#else
    gpu_nc *g = gpu_nc_open();
    if (!g) {
        printf("nc metal spans: skipped (no NemoChonk Metal device route on this build or machine)\n");
        return 0;
    }
    const long live0 = gpu_live_buffers();
    CHECK(live0 == 2, "expected the zero and error buffers after open, found %ld", live0);
    enum { NI = 64, NO = 64, T = 2 };
    const size_t row_b = (size_t)(NI / 32) * 34, w_b = (size_t)NO * row_b;
    uint8_t *w = calloc(1, w_b);
    float x[T * NI], y[T * NO], ref[T * NO];
    for (int r = 0; r < NO; r++)
        for (int b = 0; b < NI / 32; b++) {
            uint8_t *blk = w + (size_t)r * row_b + (size_t)b * 34;
            const uint16_t d = f16_bits(0.03125f * (float)(1 + (r + b) % 5));
            memcpy(blk, &d, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((r * 7 + j * 3 + b) % 15 - 7);
        }
    for (int i = 0; i < T * NI; i++) x[i] = (float)((i % 9) - 4) * 0.25f;
    for (int t = 0; t < T; t++)   // the host's product, in the kernel's order (exact here: small dyadic values)
        for (int r = 0; r < NO; r++) {
            double acc = 0;
            for (int b = 0; b < NI / 32; b++) {
                const uint8_t *blk = w + (size_t)r * row_b + (size_t)b * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                double s = 0;
                for (int j = 0; j < 32; j++) s += (double)(int8_t)blk[2 + j] * x[t * NI + b * 32 + j];
                acc += (double)f16_val(dh) * s;
            }
            ref[t * NO + r] = (float)acc;
        }
    uint64_t W = 0, Wshort = 0, X = 0, Y = 0;
    CHECK(gpu_nc_alloc(g, &W, w_b) && gpu_nc_alloc(g, &Wshort, w_b - row_b) && gpu_nc_alloc(g, &X, sizeof x) &&
          gpu_nc_alloc(g, &Y, sizeof y), "allocations");
    CHECK(gpu_nc_htod(g, W, w, w_b) && gpu_nc_htod(g, Wshort, w, w_b - row_b) && gpu_nc_htod(g, X, x, sizeof x),
          "uploads");

    // the fitting launch runs, and gives the host's product
    CHECK(mv(g, W, X, Y, NI, NO, T, 256, 0) && gpu_nc_sync(g) && gpu_nc_dtoh(g, y, Y, sizeof y), "a fitting matvec");
    CHECK(memcmp(y, ref, sizeof y) == 0, "the fitting matvec is not the host's product");

    CHECK(!mv(g, Wshort, X, Y, NI, NO, T, 256, 0), "a weight slice one row short was taken");
    CHECK(!mv(g, W + w_b - 8, X, Y, NI, NO, T, 256, 0), "a weight handle 8 bytes from its buffer's end was taken");
    CHECK(!mv(g, W, X + 4, Y, NI, NO, T, 256, 0), "an input one float short was taken");
    CHECK(!mv(g, W, X, Y + 4, NI, NO, T, 256, 0), "an output one float short was taken");
    CHECK(!mv(g, W, X, Y, 1 << 30, 1 << 30, T, 256, 0), "an extent past any buffer was taken");
    CHECK(!mv(g, W, X, Y, NI, -1, T, 256, 1), "a negative size was taken");   // (an empty grid launches nothing, as on CUDA)
    CHECK(!mv(g, W, X, Y, NI + 16, NO, T, 256, 0), "an input width not in 32-blocks was taken");
    CHECK(!mv(g, W, X, Y, NI, NO, T, 128, 0), "a threadgroup of 128 for a 256-lane kernel was taken");
    CHECK(!mv(g, W, X, Y, NI, NO, T, 256, 1), "a grid covering half the rows was taken");
    CHECK(!mv(g, W, X, Y, NI, NO, T, 256, 3), "a grid larger than the matrix was taken");

    // the GDP conv ring: 5 slots of 3 x cdim floats at a stride, a verify chunk writing the slots after slot_in
    {
        int qd = 32, kd = 32, vd = 32, tt = 4, slot = 0, verify = 1, reset = 0;
        const int cd = qd + kd + vd;
        uint64_t stride = 3u * (uint64_t)cd * 4u;
        uint64_t q = 0, k = 0, v = 0, cw = 0, ring = 0, ring4 = 0, out = 0;
        CHECK(gpu_nc_alloc(g, &q, 4u * 32 * 4) && gpu_nc_alloc(g, &k, 4u * 32 * 4) && gpu_nc_alloc(g, &v, 4u * 32 * 4) &&
              gpu_nc_alloc(g, &cw, (size_t)cd * 4 * 2) && gpu_nc_alloc(g, &ring, 5 * (size_t)stride) &&
              gpu_nc_alloc(g, &ring4, 4 * (size_t)stride) && gpu_nc_alloc(g, &out, 4u * (size_t)tt * cd), "ring allocations");
        void *a[] = { &q, &k, &v, &cw, &ring, &stride, &slot, &verify, &out, &qd, &kd, &vd, &tt, &reset };
        CHECK(gpu_nc_launch(g, GPU_NC_K_GDP_CONV, 1, 1, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(g),
              "a fitting verify chunk on a 5-slot ring");
        uint64_t keep = stride;
        stride = 1ull << 62;   // 4 x stride wraps to 0: unchecked, the ring's need would be one slot
        CHECK(!gpu_nc_launch(g, GPU_NC_K_GDP_CONV, 1, 1, 1, 256, 1, 1, 0, 0, a), "a ring stride wrapping 64 bits was taken");
        stride = 0;   // one slot in use (slot 0, no verify): the stride is never applied, as the recurrence's own check uses
        verify = 0;
        CHECK(gpu_nc_launch(g, GPU_NC_K_GDP_CONV, 1, 1, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(g),
              "a single-slot ring with stride 0 was refused");
        verify = 1;   // a verify chunk at stride 0 would write every slot over slot 0
        CHECK(!gpu_nc_launch(g, GPU_NC_K_GDP_CONV, 1, 1, 1, 256, 1, 1, 0, 0, a), "a verify chunk at stride 0 was taken");
        stride = keep;
        a[4] = &ring4;
        CHECK(!gpu_nc_launch(g, GPU_NC_K_GDP_CONV, 1, 1, 1, 256, 1, 1, 0, 0, a), "a verify chunk on a 4-slot ring was taken");
        a[4] = &ring;
        slot = 5;
        CHECK(!gpu_nc_launch(g, GPU_NC_K_GDP_CONV, 1, 1, 1, 256, 1, 1, 0, 0, a), "ring slot 5 was taken");
        gpu_nc_free_ptr(g, q); gpu_nc_free_ptr(g, k); gpu_nc_free_ptr(g, v); gpu_nc_free_ptr(g, cw);
        gpu_nc_free_ptr(g, ring); gpu_nc_free_ptr(g, ring4); gpu_nc_free_ptr(g, out);
    }

    // group memory: the sparse attention's scores (min(topk, pos + T) floats) and the device's limit
    {
        int nh = 1, hd = 32, topk = 64, pos = 0, tt = 1;
        uint64_t q = 0, k8 = 0, v8 = 0, sc = 0, sel = 0, out = 0;
        CHECK(gpu_nc_alloc(g, &q, 4u * 32) && gpu_nc_alloc(g, &k8, 32) && gpu_nc_alloc(g, &v8, 32) &&
              gpu_nc_alloc(g, &sc, 16) && gpu_nc_alloc(g, &sel, 4u * 64) && gpu_nc_alloc(g, &out, 4u * 32),
              "attention allocations");
        void *a[] = { &q, &k8, &v8, &sc, &sel, &out, &nh, &hd, &topk, &pos, &tt };
        CHECK(gpu_nc_launch(g, GPU_NC_K_MQA_SPARSE, 1, 1, 1, 256, 1, 1, 4, 0, a) && gpu_nc_sync(g),
              "a fitting sparse attention");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MQA_SPARSE, 1, 1, 1, 256, 1, 1, 0, 0, a),
              "a sparse attention without group memory for its scores was taken");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MQA_SPARSE, 1, 1, 1, 256, 1, 1, 1u << 20, 0, a),
              "group memory past the device's limit was taken");
        pos = 3;   // the caches now hold 4 rows: the 1-row caches above are short
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MQA_SPARSE, 1, 1, 1, 256, 1, 1, 16, 0, a),
              "an attention past its caches' rows was taken");
        gpu_nc_free_ptr(g, q); gpu_nc_free_ptr(g, k8); gpu_nc_free_ptr(g, v8);
        gpu_nc_free_ptr(g, sc); gpu_nc_free_ptr(g, sel); gpu_nc_free_ptr(g, out);
    }

    // the router: wider than its tables is refused; within them a NULL bias binds the zeroed stand-in
    {
        int E = 600, K = 4, L = 32, tt = 1;
        float scale = 1.0f;
        uint64_t gl = 0, bias = 0, perm = 0, z = 0, slots = 0, wts = 0, zq = 0;
        CHECK(gpu_nc_alloc(g, &gl, 4u * 600) && gpu_nc_alloc(g, &perm, 2u * 600) && gpu_nc_alloc(g, &z, 4u * 32) &&
              gpu_nc_alloc(g, &slots, 2u * 4) && gpu_nc_alloc(g, &wts, 4u * 4) && gpu_nc_alloc(g, &zq, 40),
              "router allocations");
        // The extra error buffer belongs to Metal. The binder must never read
        // another caller argument to obtain it. Use a null guard after the last.
        void *a[] = { &gl, &bias, &perm, &z, &slots, &wts, &zq, &scale, &E, &K, &L, &tt, NULL };
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MOE_ROUTE, 1, 1, 1, 256, 1, 1, 0, 0, a),
              "a 600-expert router (past the kernel's 512) was taken");
        E = 512;
        CHECK(gpu_nc_launch(g, GPU_NC_K_MOE_ROUTE, 1, 1, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(g),
              "a 512-expert router with a NULL bias (the zeroed stand-in) was refused");
        gpu_nc_free_ptr(g, gl); gpu_nc_free_ptr(g, perm); gpu_nc_free_ptr(g, z);
        gpu_nc_free_ptr(g, slots); gpu_nc_free_ptr(g, wts); gpu_nc_free_ptr(g, zq);
    }

    // data-dependent extents: the token ids an embedding gathers, the slots and rows an expert task names
    {
        int et = 0, D = 32, tt = 2, vocab = 4;
        uint64_t tok = 0, emb = 0, H = 0;
        CHECK(gpu_nc_alloc(g, &tok, 8) && gpu_nc_alloc(g, &emb, 4u * 32 * 4) && gpu_nc_alloc(g, &H, 4u * 3 * 32 * 2),
              "embedding allocations");
        int32_t ids[2] = { 1, 3 };
        CHECK(gpu_nc_htod(g, tok, ids, sizeof ids), "token upload");
        void *a[] = { &tok, &emb, &et, &H, &D, &tt };
        CHECK(gpu_nc_launch(g, GPU_NC_K_EMBED, 1, 2, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(g), "a fitting embedding");
        et = 1;   // F16 would otherwise be read as F32
        CHECK(!gpu_nc_launch(g, GPU_NC_K_EMBED, 1, 2, 1, 256, 1, 1, 0, 0, a), "F16 accepted as F32 in embedding");
        et = 0;
        ids[1] = vocab;   // one past the 4-row table
        CHECK(gpu_nc_htod(g, tok, ids, sizeof ids), "token upload");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_EMBED, 1, 2, 1, 256, 1, 1, 0, 0, a), "a token id past the table was taken");
        ids[1] = -1;
        CHECK(gpu_nc_htod(g, tok, ids, sizeof ids), "token upload");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_EMBED, 1, 2, 1, 256, 1, 1, 0, 0, a), "a negative token id was taken");
        gpu_nc_free_ptr(g, tok); gpu_nc_free_ptr(g, emb); gpu_nc_free_ptr(g, H);
    }
    const bool experts = true, mtp_k = true;   // the device set is whole (gpu_nc_open requires it)
    if (experts) {
        int lat = 32, nff = 32, nt = 1;
        uint64_t w1 = 0, zq = 0, tasks = 0, h = 0;
        const size_t slice = (size_t)nff * 17;   // one 32-wide block per row
        CHECK(gpu_nc_alloc(g, &w1, 2 * slice) && gpu_nc_alloc(g, &zq, 40) && gpu_nc_alloc(g, &tasks, 16) &&
              gpu_nc_alloc(g, &h, 4u * 32), "expert allocations");
        int32_t tk[4] = { 0, 0, 1, 0 };   // token 0, pick 0, slot 1 of the 2 uploaded
        CHECK(gpu_nc_htod(g, tasks, tk, sizeof tk), "task upload");
        void *a[] = { &w1, &zq, &tasks, &h, &lat, &nff, &nt };
        CHECK(gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, 1, 1, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(g), "a fitting expert");
        tk[2] = 2;   // a slot past the two slices
        CHECK(gpu_nc_htod(g, tasks, tk, sizeof tk), "task upload");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, 1, 1, 1, 256, 1, 1, 0, 0, a), "an expert slot past its slices was taken");
        tk[2] = 0; tk[0] = 1;   // a token row past the one quantized row
        CHECK(gpu_nc_htod(g, tasks, tk, sizeof tk), "task upload");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MXFP4_W1, 1, 1, 1, 256, 1, 1, 0, 0, a), "an expert token row past its rows was taken");
        gpu_nc_free_ptr(g, w1); gpu_nc_free_ptr(g, zq); gpu_nc_free_ptr(g, tasks); gpu_nc_free_ptr(g, h);
    }

    // an argument slot with no value, a zero size under a non-empty grid, a second grid row for a one-row kernel
    {
        int ni = NI, no = NO, tt = T, zero = 0, n = 16;
        void *a_null[] = { &W, &X, NULL, &ni, &no, &tt };
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MV_Q8, 2, 1, 1, 256, 1, 1, 0, 0, a_null), "an argument slot with no value was taken");
        void *a_zero[] = { &W, &X, &Y, &ni, &no, &zero };
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MV_Q8, 2, 1, 1, 256, 1, 1, 0, 0, a_zero), "T = 0 under a non-empty grid was taken");
        void *a_add[] = { &Y, &X, &n };
        CHECK(!gpu_nc_launch(g, GPU_NC_K_ADD, 1, 2, 1, 256, 1, 1, 0, 0, a_add), "two grid rows for a one-row kernel were taken");
        CHECK(gpu_nc_launch(g, GPU_NC_K_ADD, 1, 1, 1, 256, 1, 1, 0, 0, a_add) && gpu_nc_sync(g), "a fitting add");
    }
    {
        int et = 0, D = 32, tt = 1;
        uint64_t tok = 0, emb = 0, H = 0;
        CHECK(gpu_nc_alloc(g, &tok, 16) && gpu_nc_alloc(g, &emb, 4u * 32 * 4) && gpu_nc_alloc(g, &H, 4u * 3 * 32),
              "embedding allocations");
        uint64_t tok_odd = tok + 2;
        void *a[] = { &tok_odd, &emb, &et, &H, &D, &tt };
        CHECK(!gpu_nc_launch(g, GPU_NC_K_EMBED, 1, 1, 1, 256, 1, 1, 0, 0, a), "token ids at an unaligned address were taken");
        gpu_nc_free_ptr(g, tok); gpu_nc_free_ptr(g, emb); gpu_nc_free_ptr(g, H);
    }

    // the MTP block: the hidden rows its prep reads (a target row, -1 the pending hidden, below -1 the chain's) and the
    // token ids, as the host wrote them; its caches' rows; the indexer key's width
    if (mtp_k) {
        int et = 0, D = 32, tt = 2;
        float eps = 1e-5f;
        uint64_t tok = 0, hr = 0, emb = 0, th = 0, ph = 0, ch = 0, en = 0, hn = 0, cat = 0;
        CHECK(gpu_nc_alloc(g, &tok, 8) && gpu_nc_alloc(g, &hr, 8) && gpu_nc_alloc(g, &emb, 4u * 32 * 4) &&
              gpu_nc_alloc(g, &th, 4u * 32) && gpu_nc_alloc(g, &ph, 4u * 32) && gpu_nc_alloc(g, &ch, 4u * 32) &&
              gpu_nc_alloc(g, &en, 2u * 32) && gpu_nc_alloc(g, &hn, 2u * 32) && gpu_nc_alloc(g, &cat, 4u * 2 * 2 * 32),
              "MTP prep allocations");
        int32_t ids[2] = { 1, 3 }, rows[2] = { 0, -1 };   // one target row, then the pending hidden
        CHECK(gpu_nc_htod(g, tok, ids, sizeof ids) && gpu_nc_htod(g, hr, rows, sizeof rows), "MTP prep uploads");
        void *a[] = { &tok, &hr, &emb, &et, &th, &ph, &ch, &en, &hn, &cat, &eps, &D, &tt };
        CHECK(gpu_nc_launch(g, GPU_NC_K_MTP_PREP, 2, 1, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(g), "a fitting MTP prep");
        et = 1;
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MTP_PREP, 2, 1, 1, 256, 1, 1, 0, 0, a), "F16 accepted as F32 in MTP prep");
        et = 0;
        rows[1] = 1;   // a second target row the one-row buffer does not hold
        CHECK(gpu_nc_htod(g, hr, rows, sizeof rows), "MTP prep upload");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MTP_PREP, 2, 1, 1, 256, 1, 1, 0, 0, a), "a hidden row past the target rows was taken");
        rows[1] = -2; ids[1] = 4;   // the chain's hidden (fine), a token past the 4-row table
        CHECK(gpu_nc_htod(g, hr, rows, sizeof rows) && gpu_nc_htod(g, tok, ids, sizeof ids), "MTP prep uploads");
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MTP_PREP, 2, 1, 1, 256, 1, 1, 0, 0, a), "an MTP token past the table was taken");
        gpu_nc_free_ptr(g, tok); gpu_nc_free_ptr(g, hr); gpu_nc_free_ptr(g, emb); gpu_nc_free_ptr(g, th);
        gpu_nc_free_ptr(g, ph); gpu_nc_free_ptr(g, ch); gpu_nc_free_ptr(g, en); gpu_nc_free_ptr(g, hn);
        gpu_nc_free_ptr(g, cat);

        int hd = 32, idd = 32, pos = 0, t1 = 1;
        uint64_t k = 0, v = 0, ik = 0, kc = 0, vc = 0, i8 = 0, isc = 0;
        CHECK(gpu_nc_alloc(g, &k, 128) && gpu_nc_alloc(g, &v, 128) && gpu_nc_alloc(g, &ik, 4u * 300) &&
              gpu_nc_alloc(g, &kc, 2u * 32 * 4) && gpu_nc_alloc(g, &vc, 2u * 32 * 4) && gpu_nc_alloc(g, &i8, 300 * 4) &&
              gpu_nc_alloc(g, &isc, 16), "MTP store allocations");
        void *b[] = { &k, &v, &ik, &kc, &vc, &i8, &isc, &hd, &idd, &pos, &t1 };
        CHECK(gpu_nc_launch(g, GPU_NC_K_MTP_STORE_BF16, 1, 1, 1, 256, 1, 1, 0, 0, b) && gpu_nc_sync(g), "a fitting MTP store");
        pos = 4;   // a fifth row of a 4-row cache
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MTP_STORE_BF16, 1, 1, 1, 256, 1, 1, 0, 0, b), "an MTP store past its cache was taken");
        pos = 0; idd = 300;   // wider than the kernel's 256 lanes
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MTP_STORE_BF16, 1, 1, 1, 256, 1, 1, 0, 0, b), "a 300-wide indexer key was taken");
        gpu_nc_free_ptr(g, k); gpu_nc_free_ptr(g, v); gpu_nc_free_ptr(g, ik); gpu_nc_free_ptr(g, kc);
        gpu_nc_free_ptr(g, vc); gpu_nc_free_ptr(g, i8); gpu_nc_free_ptr(g, isc);
    }

    CHECK(adapter_ranks(g), "adapter rank boundaries or partial output tile");

    // Each adapter operand has its own extent, including the temporary.
    {
        enum { R = 3 };
        uint64_t args[] = { X, Y, 0, 0, 0 };
        CHECK(gpu_nc_alloc(g, &args[2], 4 * NI * R) && gpu_nc_alloc(g, &args[3], 4 * NO * R) &&
              gpu_nc_alloc(g, &args[4], 4 * T * R), "adapter allocations");
        for (int i = 0; i < 5; i++) {
            args[i] += 4;
            CHECK(!gpu_nc_lora_apply(g, args[0], args[1], args[2], args[3], args[4], R, NI, NO, T, 1.0f),
                  "adapter operand %d one float short was accepted", i);
            args[i] -= 4;
        }
        CHECK(gpu_nc_lora_apply(g, X, Y, args[2], args[3], args[4], R, NI, NO, T, 1.0f) &&
              gpu_nc_sync(g), "fitting adapter operands");
        for (int i = 2; i < 5; i++) gpu_nc_free_ptr(g, args[i]);
    }

    // the handle is still usable after every refusal: the fitting matvec runs again, to the same bits
    memset(y, 0, sizeof y);
    CHECK(gpu_nc_htod(g, Y, y, sizeof y) && mv(g, W, X, Y, NI, NO, T, 256, 0) && gpu_nc_sync(g) &&
          gpu_nc_dtoh(g, y, Y, sizeof y) && memcmp(y, ref, sizeof y) == 0, "the handle after the refusals");
    gpu_nc_free_ptr(g, W); gpu_nc_free_ptr(g, Wshort); gpu_nc_free_ptr(g, X); gpu_nc_free_ptr(g, Y);
    CHECK(gpu_live_buffers() == live0, "device buffers left alive (%ld, %ld at the start)", gpu_live_buffers(), live0);
    gpu_nc_close(g);
    CHECK(gpu_live_buffers() == 0, "device buffers left after closing the first handle");
    free(w);

    // data only the device sees, each on a fresh handle (a report fails the handle it happens on)
    for (int which = 0; which < 3; which++) {
        if (which == 2 && !mtp_k) break;
        gpu_nc *h = gpu_nc_open();
        CHECK(h != NULL, "a second handle");
        if (!h) break;
        bool good = false, bad = true;
        if (which == 0 || which == 2) {   // sparse attention (FP8 caches, or the MTP block's BF16): 4 rows, top-2
            int nh = 1, hd = 32, topk = 2, pos = 3, tt = 1;
            uint64_t q = 0, k8 = 0, v8 = 0, sc = 0, sel = 0, out = 0;
            CHECK(gpu_nc_alloc(h, &q, 4u * 32) && gpu_nc_alloc(h, &k8, 4u * 2 * 32) && gpu_nc_alloc(h, &v8, 4u * 2 * 32) &&
                  gpu_nc_alloc(h, &sc, 4u * 16) && gpu_nc_alloc(h, &sel, 8) && gpu_nc_alloc(h, &out, 4u * 32),
                  "attention allocations");
            void *a[] = { &q, &k8, &v8, &sc, &sel, &out, &nh, &hd, &topk, &pos, &tt };
            void *am[] = { &q, &k8, &v8, &sel, &out, &nh, &hd, &topk, &pos, &tt };   // the MTP block's: no scales
            const int kid = which == 0 ? GPU_NC_K_MQA_SPARSE : GPU_NC_K_MTP_ATTN_BF16;
            void **args = which == 0 ? a : am;
            int32_t keys[2] = { 1, 3 };
            good = gpu_nc_htod(h, sel, keys, sizeof keys) &&
                   gpu_nc_launch(h, kid, 1, 1, 1, 256, 1, 1, 8, 0, args) && gpu_nc_sync(h);
            keys[1] = 7;   // past the window of 4
            bad = gpu_nc_htod(h, sel, keys, sizeof keys) &&
                  gpu_nc_launch(h, kid, 1, 1, 1, 256, 1, 1, 8, 0, args) && gpu_nc_sync(h);
            gpu_nc_free_ptr(h, q); gpu_nc_free_ptr(h, k8); gpu_nc_free_ptr(h, v8);
            gpu_nc_free_ptr(h, sc); gpu_nc_free_ptr(h, sel); gpu_nc_free_ptr(h, out);
        } else if (which == 1) {   // router: 8 experts, top 2; a selection bias of -inf leaves no expert above -1e38
            int E = 8, K = 2, L = 32, tt = 1;
            float scale = 1.0f, bias[8];
            uint64_t gl = 0, b = 0, perm = 0, z = 0, slots = 0, wts = 0, zq = 0;
            CHECK(gpu_nc_alloc(h, &gl, 32) && gpu_nc_alloc(h, &b, 32) && gpu_nc_alloc(h, &perm, 16) &&
                  gpu_nc_alloc(h, &z, 128) && gpu_nc_alloc(h, &slots, 4) && gpu_nc_alloc(h, &wts, 8) &&
                  gpu_nc_alloc(h, &zq, 40), "router allocations");
            void *a[] = { &gl, &b, &perm, &z, &slots, &wts, &zq, &scale, &E, &K, &L, &tt };
            for (int e = 0; e < 8; e++) bias[e] = 0.0f;
            good = gpu_nc_htod(h, b, bias, sizeof bias) &&
                   gpu_nc_launch(h, GPU_NC_K_MOE_ROUTE, 1, 1, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(h);
            const uint32_t minus_inf = 0xFF800000u;   // as bits: the build's fast math has no infinity literal
            for (int e = 0; e < 8; e++) memcpy(&bias[e], &minus_inf, 4);
            bad = gpu_nc_htod(h, b, bias, sizeof bias) &&
                  gpu_nc_launch(h, GPU_NC_K_MOE_ROUTE, 1, 1, 1, 256, 1, 1, 0, 0, a) && gpu_nc_sync(h);
            gpu_nc_free_ptr(h, gl); gpu_nc_free_ptr(h, b); gpu_nc_free_ptr(h, perm); gpu_nc_free_ptr(h, z);
            gpu_nc_free_ptr(h, slots); gpu_nc_free_ptr(h, wts); gpu_nc_free_ptr(h, zq);
        }
        static const char *what[3] = { "sparse attention", "router", "MTP attention" };
        CHECK(good, "%s: the in-range launch did not complete", what[which]);
        CHECK(!bad, "%s: data outside its range completed without a report", what[which]);
        gpu_nc_close(h);
    }
    CHECK(gpu_live_buffers() == 0, "device buffers left alive after close (%ld)", gpu_live_buffers());
    if (failures) {
        fprintf(stderr, "nc metal spans: %d failures\n", failures);
        return 1;
    }
    printf("nc metal spans: every launch that does not fit (truncated slice, end handle, wrapped extent, short ring, "
           "ring slot, negative size, shape, grid, group memory, router width, token ids%s, empty slot, zero size, "
           "grid rows, unaligned ids%s) refused; fitting launches run; device-seen keys and routes outside range "
           "reported and voided\n", experts ? ", expert tasks" : "",
           mtp_k ? ", MTP hidden rows, tokens, cache rows, key width" : "");
    return 0;
#endif
}
