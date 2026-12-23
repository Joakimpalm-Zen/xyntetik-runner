// Failure-path + correctness tests for the GGUF requantizer (RNR-002/015).
//
// Two properties the July 2026 review flagged:
//   RNR-002  the writer must honor the file's declared general.alignment, not
//            a hardcoded 32 — otherwise every tensor offset past the first
//            misaligned one is read at the wrong address (silent corruption).
//   RNR-015  a failed/interrupted requant must never destroy the destination,
//            and an in-place requant must not truncate its own input.
//
// The fixtures are built here in-process (a minimal GGUF v3 writer) so the test
// is hermetic and pins the exact alignment that triggers the bug: tensor 0 is a
// 32-byte F32 tensor, so tensor 1's offset is 64 under a correct writer but 32
// under the old hardcoded-32 writer — and 32 is not 64-aligned, which the
// offset assertion below catches directly.
#include "runner.h"
#include "compat.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#define ALIGN 64

// ---- tiny little-endian GGUF writer ------------------------------------
typedef struct { uint8_t *b; size_t n, cap; } buf;

static void bput(buf *w, const void *p, size_t n) {
    if (w->n + n > w->cap) {
        w->cap = (w->n + n) * 2 + 64;
        w->b = realloc(w->b, w->cap);
        assert(w->b);
    }
    memcpy(w->b + w->n, p, n);
    w->n += n;
}
static void bu32(buf *w, uint32_t v) { bput(w, &v, 4); }
static void bu64(buf *w, uint64_t v) { bput(w, &v, 8); }
static void bstr(buf *w, const char *s) { uint64_t n = strlen(s); bu64(w, n); bput(w, s, n); }
static void bpad(buf *w, size_t align) {
    while (w->n % align) { uint8_t z = 0; bput(w, &z, 1); }
}

// `type` is T_F32 (0) unless set; T_BF16 stores the top 16 bits of each float,
// which is exactly what a bf16 conversion does and is all this writer needs to
// build a fixture with a type that is neither f32 nor f16.
typedef struct { const char *name; uint64_t ne[2]; int n_dims; float *data;
                 uint64_t n_elem; int type; } tdesc;

static size_t tdesc_bytes(const tdesc *t) {
    return (size_t)t->n_elem * (t->type == T_BF16 ? 2 : sizeof(float));
}

// Write a GGUF v3 with one general.alignment=ALIGN KV and the given tensors,
// laid out at ALIGN. If bad_type is set, tensor 0's stored type is corrupted to
// an unsupported value to exercise the pre-write rejection path.
static void write_gguf(const char *path, tdesc *ts, int nt, int bad_type) {
    // offsets: cumulative payload sizes, ALIGN-padded
    uint64_t *off = calloc(nt, sizeof(uint64_t));
    uint64_t cur = 0;
    for (int i = 0; i < nt; i++) {
        off[i] = cur;
        cur += tdesc_bytes(&ts[i]);
        cur = (cur + (ALIGN - 1)) & ~(uint64_t)(ALIGN - 1);
    }
    buf w = {0};
    bu32(&w, 0x46554747); bu32(&w, 3);
    bu64(&w, nt); bu64(&w, 1);            // n_tensors, n_kv
    bstr(&w, "general.alignment"); bu32(&w, GGUF_T_U32); bu32(&w, ALIGN);
    for (int i = 0; i < nt; i++) {
        bstr(&w, ts[i].name);
        bu32(&w, ts[i].n_dims);
        for (int d = 0; d < ts[i].n_dims; d++) bu64(&w, ts[i].ne[d]);
        bu32(&w, (i == 0 && bad_type) ? 999u : (uint32_t)ts[i].type);
        bu64(&w, off[i]);
    }
    bpad(&w, ALIGN);
    for (int i = 0; i < nt; i++) {
        // pad the data region so each tensor lands exactly at header_pad+off[i]
        // (header is already ALIGN-padded, and off[] is ALIGN-cumulative)
        if (ts[i].type == T_BF16) {
            for (uint64_t j = 0; j < ts[i].n_elem; j++) {
                uint32_t u;
                memcpy(&u, &ts[i].data[j], 4);
                uint16_t h = (uint16_t)(u >> 16);
                bput(&w, &h, 2);
            }
        } else {
            bput(&w, ts[i].data, (size_t)ts[i].n_elem * sizeof(float));
        }
        bpad(&w, ALIGN);
    }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(w.b); free(off);
}

static float ramp(uint64_t i) { return ((float)(int)(i % 64) - 32.0f) * 0.01f; }

// build the standard 3-tensor fixture; tensor 0 is 32 bytes so tensor 1's
// offset diverges between a 32- and 64-aligned writer
static void make_fixture(const char *path, int bad_type) {
    static float t0[8], t1[64 * 32], t2[64 * 16];
    for (int i = 0; i < 8; i++) t0[i] = 1.0f;
    for (uint64_t i = 0; i < 64 * 32; i++) t1[i] = ramp(i);
    for (uint64_t i = 0; i < 64 * 16; i++) t2[i] = ramp(i);
    tdesc ts[3] = {
        { "output_norm.weight",  {8, 1},     1, t0, 8, T_F32 },
        { "blk.0.attn_q.weight", {64, 32},   2, t1, 64 * 32, T_F32 },
        { "blk.0.ffn_gate.weight", {64, 16}, 2, t2, 64 * 16, T_F32 },
    };
    write_gguf(path, ts, 3, bad_type);
}

static bool exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return true; } return false; }

static void env_set(const char *k, const char *v) {
#ifdef _WIN32
    assert(_putenv_s(k, v) == 0);
#else
    assert(setenv(k, v, 1) == 0);
#endif
}

static void env_unset(const char *k) {
#ifdef _WIN32
    assert(_putenv_s(k, "") == 0);
#else
    assert(unsetenv(k) == 0);
#endif
}

static void check_bytes(const char *path, const void *want, size_t n) {
    FILE *rf = fopen(path, "rb");
    assert(rf);
    unsigned char back[128];
    assert(n <= sizeof(back));
    size_t rn = fread(back, 1, sizeof(back), rf);
    fclose(rf);
    assert(rn == n && memcmp(back, want, n) == 0);
}

static void check_valid_q8(const char *path) {
    gguf_file g;
    assert(gguf_open(&g, path));
    assert(g.n_tensors == 3);
    // every tensor's data must sit on the declared alignment
    for (uint64_t i = 0; i < g.n_tensors; i++) {
        size_t rel = (uint8_t *)g.tensors[i].data - (uint8_t *)g.map;
        if (rel % ALIGN != 0) {
            fprintf(stderr, "tensor %s data at offset %zu is not %d-aligned "
                    "(alignment not honored)\n", g.tensors[i].name, rel, ALIGN);
            abort();
        }
    }
    gguf_tensor *q = gguf_find_tensor(&g, "blk.0.attn_q.weight");
    assert(q && q->type == T_Q8_0);
    gguf_tensor *nrm = gguf_find_tensor(&g, "output_norm.weight");
    assert(nrm && nrm->type == T_F32);            // 1-D norm stays F32
    // dequantize the first row and compare to the known ramp
    float row[64];
    dequant_row(q->type, q->data, row, 64);
    for (int c = 0; c < 64; c++) {
        float want = ramp((uint64_t)c);
        if (fabsf(row[c] - want) > 0.02f) {
            fprintf(stderr, "round-trip mismatch at col %d: got %f want %f "
                    "(data read from wrong offset?)\n", c, row[c], want);
            abort();
        }
    }
    gguf_close(&g);
}

static bool files_equal(const char *pa, const char *pb) {
    FILE *a = fopen(pa, "rb"), *b = fopen(pb, "rb");
    assert(a && b);
    bool eq = true;
    for (;;) {
        char ba[4096], bb[4096];
        size_t na = fread(ba, 1, sizeof(ba), a);
        size_t nb = fread(bb, 1, sizeof(bb), b);
        if (na != nb || memcmp(ba, bb, na) != 0) { eq = false; break; }
        if (na == 0) break;
    }
    fclose(a); fclose(b);
    return eq;
}

// tiny adapter-GGUF writer (the shape model_lora_save emits): v3 header,
// general.type=adapter / adapter.type=lora / adapter.lora.alpha, F32
// lora_a/lora_b tensors. `arch` NULL omits general.architecture, matching
// the base fixtures here (which carry none either — both read back "").
typedef struct {
    const char *name;
    uint64_t ne[3];
    const float *data;
    uint32_t n_dims;  // zero means the normal 2-D adapter matrix
} adesc;
// ttype: T_F32 writes the floats verbatim; T_F16 rounds them to half —
// the format llama.cpp's converter emits, which the merge must accept
static void write_adapter(const char *path, float alpha, const char *arch,
                          const adesc *ts, int nt, int ttype) {
    buf w = {0};
    bu32(&w, 0x46554747); bu32(&w, 3);
    bu64(&w, (uint64_t)nt); bu64(&w, 4 + (arch != NULL));
    bstr(&w, "general.alignment"); bu32(&w, GGUF_T_U32); bu32(&w, ALIGN);
    bstr(&w, "general.type"); bu32(&w, GGUF_T_STR); bstr(&w, "adapter");
    bstr(&w, "adapter.type"); bu32(&w, GGUF_T_STR); bstr(&w, "lora");
    bstr(&w, "adapter.lora.alpha"); bu32(&w, GGUF_T_F32); bput(&w, &alpha, 4);
    if (arch) {
        bstr(&w, "general.architecture");
        bu32(&w, GGUF_T_STR);
        bstr(&w, arch);
    }
    uint64_t off = 0;
    size_t esz = ttype == T_F16 ? 2 : 4;
    for (int i = 0; i < nt; i++) {
        uint32_t nd = ts[i].n_dims ? ts[i].n_dims : 2;
        bstr(&w, ts[i].name);
        bu32(&w, nd);
        uint64_t n = 1;
        for (uint32_t d = 0; d < nd; d++) {
            bu64(&w, ts[i].ne[d]);
            n *= ts[i].ne[d];
        }
        bu32(&w, (uint32_t)ttype);
        bu64(&w, off);
        off += n * esz;
        off = (off + (ALIGN - 1)) & ~(uint64_t)(ALIGN - 1);
    }
    bpad(&w, ALIGN);
    for (int i = 0; i < nt; i++) {
        uint32_t nd = ts[i].n_dims ? ts[i].n_dims : 2;
        uint64_t n = 1;
        for (uint32_t d = 0; d < nd; d++) n *= ts[i].ne[d];
        if (ttype == T_F16) {
            for (uint64_t j = 0; j < n; j++) {
                f16_t h = f32_to_f16(ts[i].data[j]);
                bput(&w, &h, 2);
            }
        } else {
            bput(&w, ts[i].data, (size_t)(n * 4));
        }
        bpad(&w, ALIGN);
    }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(w.b);
}

static void cp(const char *from, const char *to) {
    FILE *a = fopen(from, "rb"), *b = fopen(to, "wb");
    assert(a && b);
    char buf2[4096]; size_t n;
    while ((n = fread(buf2, 1, sizeof(buf2), a)) > 0) assert(fwrite(buf2, 1, n, b) == n);
    fclose(a); fclose(b);
}

// MXFP4 read support: a hand-built OCP microscaling FP4 block must dequantize
// to (E8M0 block scale) x (E2M1 code). The expected magnitudes come from the
// spec, an independent oracle — not a copy of the runner's internal table.
static void check_mxfp4_dequant(void) {
    const float mag[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6,
                           0, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    unsigned char blk[17];
    blk[0] = 129;  // E8M0 exponent byte -> 2^(129-127) = 4.0
    for (int j = 0; j < 16; j++) {
        int lo = j % 8;         // element j     -> positive magnitudes
        int hi = 8 + (j % 8);   // element j+16  -> negative magnitudes
        blk[1 + j] = (unsigned char)((hi << 4) | lo);
    }
    float out[32];
    dequant_row(T_MXFP4, blk, out, 32);
    for (int j = 0; j < 16; j++) {
        assert(fabsf(out[j]      - mag[j % 8]       * 4.0f) < 1e-6f);
        assert(fabsf(out[j + 16] - mag[8 + (j % 8)] * 4.0f) < 1e-6f);
    }
    assert(ggml_type_size(T_MXFP4) == 17);
    assert(ggml_block_size(T_MXFP4) == 32);
    assert(ggml_type_supported(T_MXFP4));
    printf("ok: MXFP4 block dequantizes to spec (E8M0 scale x E2M1 code)\n");
}

// finding B (2026-08-11 external evaluation): general.file_type must
// describe the OUTPUT, not the parent. The published gemma artifact carried
// its Q4_K_M parent's declaration over a mixed Q4_0/Q4_K result, and
// llama.cpp printed the stale label in its own model line.
static void check_file_type(const char *path, uint32_t want) {
    gguf_file g;
    assert(gguf_open(&g, path));
    uint32_t got = gguf_get_u32(&g, "general.file_type", 9999);
    if (got != want) {
        fprintf(stderr, "file_type: got %u want %u for %s\n", got, want, path);
        assert(0);
    }
    gguf_close(&g);
}


// ---- QAT grid-exact repack -----------------------------------------------
//
// A quantization-aware-trained checkpoint's weights ALREADY sit on the q4_0
// grid: every value is d*(q-8) for one per-block scale d and integer q in
// [0,15]. Requantizing such a block should therefore be LOSSLESS -- the answer
// is already there to be read off.
//
// The stock quantizer does not read it off. It derives d from the value of
// largest magnitude, `d = vmax / -8`, which recovers the true scale only when
// the block actually contains q == 0. A QAT block whose codes never reach 0
// yields a scale that is too small, and the values at the other end of the
// range then saturate at q == 15 and come back WRONG -- a pure repack that
// loses information the source had already committed to.
//
// This fixture is that case, built so the arithmetic is checkable by eye:
// d = 0.5 (exact in fp16), codes 1..15 and no 0, so the extreme values are
// -3.5 and +3.5. `vmax` is whichever of those the scan meets first, giving
// d = 3.5/8 = 0.4375, and +3.5 then needs q = 16 -- clamped to 15, i.e.
// 3.0625. Off by 0.4375 on a repack that should have been exact.
#define QAT_D 0.5f
static void fill_qat_grid(float *dst, int n_blocks) {
    for (int b = 0; b < n_blocks; b++)
        for (int j = 0; j < 32; j++) {
            // codes 1..15, never 0, so `vmax / -8` cannot see the true scale
            int code = 1 + ((b * 32 + j) % 15);
            dst[b * 32 + j] = QAT_D * (float)(code - 8);
        }
}

// Every value must come back bit-for-bit. Not "close": the source was already
// on the grid, so any difference at all is information destroyed by a repack.
static void check_qat_exact(const char *path, const float *want, size_t n) {
    gguf_file g;
    assert(gguf_open(&g, path));
    const gguf_tensor *t = NULL;
    for (uint64_t i = 0; i < g.n_tensors; i++)
        if (!strcmp(g.tensors[i].name, "blk.0.attn_q.weight")) t = &g.tensors[i];
    assert(t && t->type == T_Q4_0);
    float *got = malloc(sizeof(float) * n);
    assert(got);
    dequant_row(t->type, t->data, got, (int)n);
    size_t bad = 0;
    double worst = 0;
    size_t first = 0;
    for (size_t i = 0; i < n; i++) {
        if (got[i] == want[i]) continue;
        if (!bad) first = i;
        bad++;
        double d = fabs((double)got[i] - (double)want[i]);
        if (d > worst) worst = d;
    }
    if (bad) {
        fprintf(stderr, "QAT grid repack lost %zu/%zu values; first at %zu "
                "(want %.6f got %.6f), worst |delta| %.6f\n",
                bad, n, first, (double)want[first], (double)got[first], worst);
        assert(0);
    }
    free(got);
    gguf_close(&g);
}

// Q3_K writer tracer bullet: a hermetic expert tensor already on a simple
// Q3_K grid must survive the writer -> existing reader round trip exactly,
// including zero.  The attention tensor is outside the type-plan rule and
// must retain both its type and its source bytes.
static void check_q3_plan_exact(const char *path, const float *want,
                                const float *kept, size_t n) {
    gguf_file g;
    assert(gguf_open(&g, path));
    gguf_tensor *q = gguf_find_tensor(&g, "blk.0.ffn_down_exps.weight");
    gguf_tensor *k = gguf_find_tensor(&g, "blk.0.attn_q.weight");
    assert(q && q->type == T_Q3_K);
    assert(k && k->type == T_F32);
    assert(memcmp(k->data, kept, n * sizeof(float)) == 0);
    float *got = malloc(n * sizeof(float));
    assert(got);
    dequant_row(q->type, q->data, got, (int)n);
    for (size_t i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            fprintf(stderr, "Q3_K exact round-trip mismatch at %zu: got %.9g want %.9g\n",
                    i, (double)got[i], (double)want[i]);
            assert(0);
        }
        if (want[i] == 0.0f)
            assert(memcmp(&got[i], &want[i], sizeof(float)) == 0);
    }
    free(got);
    gguf_close(&g);
}

// ---- R4.7.2: importance-weighted q3_k / q4_0 -------------------------------
static void write_imatrix_dat(const char *path, const char *name, const float *v,
                              int32_t nval, float scale) {
    FILE *f = fopen(path, "wb");
    assert(f);
    int32_t one = 1, len = (int32_t)strlen(name), ncall = 10;
    fwrite(&one, 4, 1, f);
    fwrite(&len, 4, 1, f);
    fwrite(name, 1, (size_t)len, f);
    fwrite(&ncall, 4, 1, f);
    fwrite(&nval, 4, 1, f);
    for (int32_t i = 0; i < nval; i++) {
        float x = v[i] * scale;
        fwrite(&x, 4, 1, f);
    }
    fclose(f);
}

static unsigned char *slurp_tensor(const char *path, const char *name, size_t *n) {
    gguf_file g;
    assert(gguf_open(&g, path));
    gguf_tensor *t = gguf_find_tensor(&g, name);
    assert(t);
    unsigned char *b = malloc(t->nbytes);
    assert(b);
    memcpy(b, t->data, t->nbytes);
    *n = t->nbytes;
    gguf_close(&g);
    return b;
}

// sum over the tensor of imx[col] * (x - dequant(x))^2
static double weighted_err(const char *path, const char *name, const float *x,
                           const float *imx, int ncol, int nrow) {
    gguf_file g;
    assert(gguf_open(&g, path));
    gguf_tensor *t = gguf_find_tensor(&g, name);
    assert(t);
    size_t rs = t->nbytes / (size_t)nrow;
    float *row = malloc(sizeof(float) * (size_t)ncol);
    double e = 0;
    for (int r = 0; r < nrow; r++) {
        dequant_row(t->type, (const uint8_t *)t->data + (size_t)r * rs, row, ncol);
        for (int c = 0; c < ncol; c++) {
            double d = (double)x[r * ncol + c] - row[c];
            e += imx[c] * d * d;
        }
    }
    free(row);
    gguf_close(&g);
    return e;
}

// The reference writers checked against ggml's on a real tensor: 16 rows of a
// published BF16 weight (tests/fixtures/quant-golden, README there), written
// by each writer and compared byte for byte with what ggml b10353's writers
// emit for the same rows, compiled without floating-point contraction. It
// checks that the ports follow ggml's algorithms on these rows; it is not a
// promise of identical bytes on every input (check_q4k_near_ties pins where
// Runner's own order differs). The rows are ones a build that fuses
// multiply-adds writes differently for q4_0, q4_k and q6_k, which is why
// quantize.o is compiled -ffp-contract=off.
static void check_ggml_golden(void) {
    enum { ROWS = 16, COLS = 1536, N = ROWS * COLS };
    const char *dir = "tests/fixtures/quant-golden/";
    char path[256];
    snprintf(path, sizeof path, "%ssmollm2-135m-l0-ffn_down-16rows.bf16", dir);
    FILE *f = fopen(path, "rb");
    assert(f);
    static uint16_t bf[N];
    static float x[N];
    assert(fread(bf, 2, N, f) == N);
    fclose(f);
    for (int i = 0; i < N; i++) {
        uint32_t u = (uint32_t)bf[i] << 16;
        memcpy(&x[i], &u, 4);
    }
    static const struct { const char *name; int type; } T[] = {
        { "q8_0", T_Q8_0 }, { "q4_0", T_Q4_0 }, { "q3_k", T_Q3_K },
        { "q4_k", T_Q4_K }, { "q6_k", T_Q6_K }, { "mxfp4", T_MXFP4 },
    };
    const char *in = "q_golden_in.gguf", *out = "q_golden_out.gguf";
    tdesc ts[1] = { { "blk.0.ffn_down.weight", {COLS, ROWS}, 2, x, N, T_F32 } };
    write_gguf(in, ts, 1, 0);
    for (size_t k = 0; k < sizeof T / sizeof T[0]; k++) {
        assert(quantize_gguf(in, out, T[k].type, NULL) == 0);
        size_t n;
        unsigned char *mine = slurp_tensor(out, "blk.0.ffn_down.weight", &n);
        snprintf(path, sizeof path, "%sggml-b10353-%s.bin", dir, T[k].name);
        f = fopen(path, "rb");
        assert(f);
        unsigned char *ref = malloc(n + 1);
        size_t got = fread(ref, 1, n + 1, f);
        fclose(f);
        size_t first = 0;
        while (first < n && first < got && mine[first] == ref[first]) first++;
        if (got != n || first != n) {
            fprintf(stderr, "FAIL: %s writer differs from ggml b10353 at byte %zu of %zu "
                    "(ggml file %zu bytes); is quantize.o built with -ffp-contract=off?\n",
                    T[k].name, first, n, got);
            assert(0);
        }
        free(mine); free(ref);
    }
    // q5_0, the Q4_K target's 32-block fallback, and the R4.33 writers q5_1,
    // q5_k and iq4_nl: against ggml c1d0e7a's writers without an importance
    // matrix, the functions quantize_q5_0, quantize_q5_1, quantize_q5_K and
    // quantize_iq4_nl run (the README has how the files were made)
    static const struct { const char *name; int type; } C[] = {
        { "q5_0", T_Q5_0 }, { "q5_1", T_Q5_1 }, { "q5_k", T_Q5_K }, { "iq4_nl", T_IQ4_NL },
    };
    for (size_t k = 0; k < sizeof C / sizeof C[0]; k++) {
        assert(quantize_gguf(in, out, C[k].type, NULL) == 0);
        size_t n;
        unsigned char *mine = slurp_tensor(out, "blk.0.ffn_down.weight", &n);
        snprintf(path, sizeof path, "%sggml-c1d0e7a-%s.bin", dir, C[k].name);
        f = fopen(path, "rb");
        assert(f);
        unsigned char *ref = malloc(n + 1);
        size_t got = fread(ref, 1, n + 1, f);
        fclose(f);
        size_t first = 0;
        while (first < n && first < got && mine[first] == ref[first]) first++;
        if (got != n || first != n) {
            fprintf(stderr, "FAIL: %s writer differs from ggml c1d0e7a at byte %zu of %zu "
                    "(ggml file %zu bytes)\n", C[k].name, first, n, got);
            assert(0);
        }
        free(mine); free(ref);
    }
    remove(in); remove(out);
    printf("ok: q8_0, q4_0, q3_k, q4_k, q6_k and mxfp4 writers agree with ggml b10353, and "
           "q5_0, q5_1, q5_k and iq4_nl with ggml c1d0e7a, on the golden slice\n");
}

static void check_weighted_bytes(const char *out, const char *type, bool edges) {
    size_t n;
    unsigned char *mine = slurp_tensor(out, "blk.0.ffn_down.weight", &n);
    char path[256];
    snprintf(path, sizeof path, "tests/fixtures/quant-golden/ggml-c1d0e7a-weighted-%s%s.bin",
             type, edges ? "-edges" : "");
    FILE *f = fopen(path, "rb"); assert(f);
    unsigned char *ref = malloc(n + 1); assert(ref);
    size_t got = fread(ref, 1, n + 1, f); fclose(f);
    size_t first = 0;
    while (first < n && first < got && mine[first] == ref[first]) first++;
    if (got != n || first != n) {
        fprintf(stderr, "FAIL: weighted %s %s differs from ggml c1d0e7a at byte %zu/%zu\n",
                type, edges ? "boundaries" : "real slice", first, n);
        assert(0);
    }
    free(mine); free(ref);
}

// External check: unmodified ggml at the pinned revision, not another Runner
// build, on these inputs (agreement on them, not an identity promise). Boundary inputs include zero groups, signed endpoints,
// constant rows, tiny/large scales and exact half steps (fixture README).
static void check_ggml_weighted_golden(void) {
    enum { COLS = 1536, REAL_ROWS = 16, EDGE_ROWS = 8 };
    static float real[COLS * REAL_ROWS], edges[COLS * EDGE_ROWS];
    static uint16_t bf[COLS * REAL_ROWS];
    static float weights[COLS], zero[COLS], sums[COLS], count[1];
    FILE *f = fopen("tests/fixtures/quant-golden/smollm2-135m-l0-ffn_down-16rows.bf16", "rb");
    assert(f && fread(bf, 2, COLS * REAL_ROWS, f) == COLS * REAL_ROWS); fclose(f);
    for (int i = 0; i < COLS * REAL_ROWS; i++) {
        uint32_t bits = (uint32_t)bf[i] << 16; memcpy(&real[i], &bits, 4);
    }
    f = fopen("tests/fixtures/quant-golden/weighted-edges.f32", "rb");
    assert(f && fread(edges, 4, COLS * EDGE_ROWS, f) == COLS * EDGE_ROWS); fclose(f);
    for (int c = 0; c < COLS; c++) {
        weights[c] = c % 64 < 16 ? 0.0f : (c + 5 * (c / 256)) % 16 < 3 ? 50.0f : 1.0f;
        sums[c] = 3 * weights[c];
    }
    count[0] = 3;
    const char *in = "q_weighted_in.gguf", *out = "q_weighted_out.gguf";
    const char *plain = "q_weighted_plain.gguf", *dat = "q_weighted.dat";
    const char *zdat = "q_weighted_zero.dat", *bad = "q_weighted_bad.dat";
    const char *gg = "q_weighted_imatrix.gguf", *tn = "blk.0.ffn_down.weight";
    write_imatrix_dat(dat, tn, weights, COLS, 1);
    write_imatrix_dat(zdat, tn, zero, COLS, 1);
    write_imatrix_dat(bad, tn, weights, COLS / 2, 1);
    tdesc imx[2] = {
        {"blk.0.ffn_down.weight.in_sum2", {COLS, 1}, 2, sums, COLS, T_F32},
        {"blk.0.ffn_down.weight.counts", {1, 1}, 2, count, 1, T_F32},
    };
    write_gguf(gg, imx, 2, 0);
    static const struct { const char *name; int type; } types[] = {
        {"q5_1", T_Q5_1},
        {"q4_k", T_Q4_K},
        {"q5_k", T_Q5_K},
        {"q6_k", T_Q6_K},
        {"iq4_nl", T_IQ4_NL},
    };
    for (size_t k = 0; k < sizeof types / sizeof *types; k++) {
        for (int edge = 0; edge < 2; edge++) {
            int rows = edge ? EDGE_ROWS : REAL_ROWS;
            tdesc tensor = {tn, {COLS, rows}, 2, edge ? edges : real, COLS * rows, T_F32};
            write_gguf(in, &tensor, 1, 0);
            assert(quantize_set_imatrix(dat));
            assert(quantize_gguf(in, out, types[k].type, NULL) == 0);
            check_weighted_bytes(out, types[k].name, edge != 0);
            if (!edge) {
                // Same calibrated values in the other supported file format.
                assert(quantize_set_imatrix(gg));
                assert(quantize_gguf(in, out, types[k].type, NULL) == 0);
                check_weighted_bytes(out, types[k].name, false);
                // An uncalibrated matrix still uses the unchanged reference writer.
                assert(quantize_set_imatrix(zdat));
                assert(quantize_gguf(in, out, types[k].type, NULL) == 0);
                assert(quantize_set_imatrix(NULL));
                assert(quantize_gguf(in, plain, types[k].type, NULL) == 0);
                size_t a, b;
                unsigned char *x = slurp_tensor(out, tn, &a), *y = slurp_tensor(plain, tn, &b);
                assert(a == b && !memcmp(x, y, a)); free(x); free(y);
                assert(quantize_set_imatrix(bad));
                assert(quantize_gguf(in, out, types[k].type, NULL) != 0);
            }
        }
        printf("ok: weighted %s agrees with ggml c1d0e7a on the real slice and boundaries\n", types[k].name);
    }
    assert(quantize_set_imatrix(NULL));
    const char *paths[] = {in, out, plain, dat, zdat, bad, gg};
    for (size_t i = 0; i < sizeof paths / sizeof *paths; i++) remove(paths[i]);
}

// One hex field of a block in the near-tie fixture: the text between the
// quotes after "field": inside the block's object (no nested objects).
static void neartie_hex(const char *json, const char *block, const char *field,
                        uint8_t *out, size_t nbytes) {
    char key[96];
    snprintf(key, sizeof key, "\"%s\": {", block);
    const char *b = strstr(json, key);
    assert(b);
    const char *end = strchr(b + strlen(key), '}');
    snprintf(key, sizeof key, "\"%s\": \"", field);
    const char *v = strstr(b, key);
    assert(v && v < end);
    v += strlen(key);
    for (size_t i = 0; i < nbytes; i++) {
        unsigned byte;
        assert(sscanf(v + 2 * i, "%2x", &byte) == 1);
        out[i] = (uint8_t)byte;
    }
    assert(v[2 * nbytes] == '"');
}

static void neartie_floats(const char *json, const char *block, const char *field, float *x) {
    uint8_t be[256 * 4];
    neartie_hex(json, block, field, be, sizeof be);
    for (int i = 0; i < 256; i++) {
        uint32_t u = (uint32_t)be[4 * i] << 24 | (uint32_t)be[4 * i + 1] << 16 |
                     (uint32_t)be[4 * i + 2] << 8 | be[4 * i + 3];
        memcpy(&x[i], &u, 4);
    }
}

// R4.56: a regression pin of Runner's own Q4_K bytes at two OLMo-3-7B-Think
// super-blocks where make_qkx2_quants' search meets a float32 near tie
// (tests/fixtures/quant-golden, README there). Runner sums each error term as
// (w * diff) * diff; ggml writes w * (diff * diff), and at these ties the last
// bit decides which candidate the strict '<' keeps. a1 is Runner's bytes and
// is what this pins; c1, llama.cpp's for the same block, is kept beside it to
// name the order a failure moved to. One block takes the reference writer (no
// imatrix), the other the weighted writer (its imatrix weights).
static void check_q4k_near_ties(void) {
    FILE *f = fopen("tests/fixtures/quant-golden/olmo3-7b-think-q4_k-near-ties.json", "rb");
    assert(f);
    static char json[16384];
    size_t n = fread(json, 1, sizeof json - 1, f);
    fclose(f);
    assert(n > 0 && n < sizeof json - 1);
    json[n] = '\0';
    static const struct { const char *block; bool weighted; } B[] = {
        { "token_embd.weight", false }, { "blk.12.attn_q.weight", true },
    };
    const char *in = "q_neartie_in.gguf", *out = "q_neartie_out.gguf";
    const char *dat = "q_neartie.dat", *tn = "blk.0.ffn_down.weight";
    int fails = 0;
    for (size_t k = 0; k < sizeof B / sizeof *B; k++) {
        float x[256], qw[256];
        uint8_t c1[144], a1[144];
        neartie_floats(json, B[k].block, "x", x);
        neartie_hex(json, B[k].block, "c1", c1, sizeof c1);
        neartie_hex(json, B[k].block, "a1", a1, sizeof a1);
        tdesc t = { tn, {256, 1}, 2, x, 256, T_F32 };
        write_gguf(in, &t, 1, 0);
        if (B[k].weighted) {
            neartie_floats(json, B[k].block, "qw", qw);
            write_imatrix_dat(dat, tn, qw, 256, 1.0f);
            assert(quantize_set_imatrix(dat));
        }
        assert(quantize_gguf(in, out, T_Q4_K, NULL) == 0);
        assert(quantize_set_imatrix(NULL));
        size_t got;
        unsigned char *mine = slurp_tensor(out, tn, &got);
        assert(got == sizeof c1);
        if (memcmp(mine, a1, sizeof a1)) {
            size_t first = 0;
            while (mine[first] == a1[first]) first++;
            fprintf(stderr, "FAIL: %s block's Q4_K differs from Runner's pinned bytes at byte %zu%s\n",
                    B[k].block, first, memcmp(mine, c1, sizeof c1) ? "" :
                    " (it is ggml's w*(diff*diff) order's bytes)");
            fails++;
        }
        free(mine);
    }
    remove(in); remove(out); remove(dat);
    assert(fails == 0);
    printf("ok: Q4_K writes Runner's pinned bytes on both OLMo 3 near-tie blocks "
           "(reference and imatrix)\n");
}

// R4.57: the scale search must round every input to its nearest level, even
// far outside the block's range. Each 32-value block here holds four large
// negative inputs with no importance weight beside 28 tiny weighted positives.
// Where a candidate fit to the positives wins (block 2), v = iscale * (x - min)
// for the four lies far outside nearest_int's range (|v| > 2^22), where its
// rounding trick returns a wrapped value, not a rounding. Weighted Q5_1 writes
// the search's codes, so each of the four must take the code nearest its value
// in the block's own d and m (within one step, for their f16 rounding).
static void check_q5_1_out_of_range_codes(void) {
    float x[256], qw[256];
    for (int g = 0; g < 8; g++)
        for (int p = 0; p < 32; p++) {
            int i = 32 * g + p;
            x[i] = p < 4 ? -(0.5f + 0.1f * (float)p + 0.01f * (float)g)
                         : 1e-6f * (0.2f + 0.03f * (float)p + 0.01f * (float)g);
            qw[i] = p < 4 ? 0.0f : 1.0f + (float)(p % 5);
        }
    const char *in = "q_oor_in.gguf", *out = "q_oor_out.gguf", *dat = "q_oor.dat";
    const char *tn = "blk.0.ffn_down.weight";
    tdesc t = { tn, {256, 1}, 2, x, 256, T_F32 };
    write_gguf(in, &t, 1, 0);
    write_imatrix_dat(dat, tn, qw, 256, 1.0f);
    assert(quantize_set_imatrix(dat));
    assert(quantize_gguf(in, out, T_Q5_1, NULL) == 0);
    assert(quantize_set_imatrix(NULL));
    size_t n;
    unsigned char *q = slurp_tensor(out, tn, &n);
    assert(n == 8 * 24);
    int bad = 0;
    for (int g = 0; g < 8; g++) {
        const unsigned char *b = q + 24 * g;   // f16 d, f16 m, qh[4], qs[16]
        f16_t dh, mh;
        uint32_t qh;
        memcpy(&dh, b, 2);
        memcpy(&mh, b + 2, 2);
        memcpy(&qh, b + 4, 4);
        float d = f16_to_f32(dh), m = f16_to_f32(mh);
        assert(d > 0.0f);
        for (int p = 0; p < 4; p++) {
            int code = (b[8 + p] & 15) | (int)((qh >> p) & 1) << 4;
            float v = (x[32 * g + p] - m) / d;
            int nearest = v <= 0.0f ? 0 : v >= 31.0f ? 31 : (int)lrintf(v);
            if (abs(code - nearest) > 1) {
                fprintf(stderr, "FAIL: weighted q5_1 block %d input %d (%g, no weight) took code %d; "
                        "its nearest is %d\n", g, p, (double)x[32 * g + p], code, nearest);
                bad++;
            }
        }
    }
    free(q);
    remove(in); remove(out); remove(dat);
    assert(bad == 0);
    printf("ok: weighted q5_1 rounds inputs far outside the search's range to their nearest code\n");
}

// A row that divides by 32 but not 256 cannot take a 256-block K-quant; the
// quantizer writes the 32-block type of the nearest bit budget. Each such
// fallback must be a type this file writes: from v0.5.7 to 1.12.0 a Q4_K
// target fell back to Q5_0, which had no writer, and the tensor came out as
// float bytes under a Q5_0 header (SmolLM2-135M, 576 wide: NaN logits). For
// every writable K-quant target on a 64-wide tensor: the fallback type is
// the expected one, its bytes are what that type's own writer makes of the
// same rows, and they dequantize to the source within the type's error.
static void check_width_fallback(void) {
    enum { COLS = 64, ROWS = 16, N = COLS * ROWS };
    static float x[N];
    for (int i = 0; i < N; i++) x[i] = sinf(0.37f * (float)i) * (0.5f + (float)(i % 7) * 0.1f);
    const char *in = "q_fb_in.gguf", *out = "q_fb_out.gguf", *direct = "q_fb_direct.gguf";
    tdesc ts[1] = { { "blk.0.ffn_up.weight", {COLS, ROWS}, 2, x, N, T_F32 } };
    write_gguf(in, ts, 1, 0);
    // bounds: about one quantization step of a 1.1-amplitude block (q4_0 1/8,
    // q5_0 1/16, q8_0 1/128 of the block maximum); the float bytes the old
    // fallback wrote dequantize to values of order 1e5 and fail them all
    static const struct { int want, got; double tol; } F[] = {
        { T_Q3_K, T_Q4_0, 0.15 }, { T_Q4_K, T_Q5_0, 0.075 }, { T_Q6_K, T_Q8_0, 0.01 },
    };
    for (size_t k = 0; k < sizeof F / sizeof F[0]; k++) {
        assert(quantize_gguf(in, out, F[k].want, NULL) == 0);
        assert(quantize_gguf(in, direct, F[k].got, NULL) == 0);
        gguf_file g;
        assert(gguf_open(&g, out));
        gguf_tensor *t = gguf_find_tensor(&g, "blk.0.ffn_up.weight");
        assert(t);
        if ((int)t->type != F[k].got) {
            fprintf(stderr, "FAIL: %s on a 64-wide row fell back to %s, not %s\n",
                    ggml_type_name(F[k].want), ggml_type_name((int)t->type),
                    ggml_type_name(F[k].got));
            assert(0);
        }
        size_t rs = t->nbytes / ROWS;
        float row[COLS];
        double worst = 0;
        for (int r = 0; r < ROWS; r++) {
            dequant_row((int)t->type, (const uint8_t *)t->data + (size_t)r * rs, row, COLS);
            for (int c = 0; c < COLS; c++) {
                assert(isfinite(row[c]));
                double d = fabs((double)row[c] - x[r * COLS + c]);
                if (d > worst) worst = d;
            }
        }
        if (worst > F[k].tol) {
            fprintf(stderr, "FAIL: %s fallback (%s) dequantizes %.4g from its source "
                    "(bound %.4g)\n", ggml_type_name(F[k].want), ggml_type_name(F[k].got),
                    worst, F[k].tol);
            assert(0);
        }
        size_t n1, n2;
        unsigned char *a = slurp_tensor(out, "blk.0.ffn_up.weight", &n1);
        unsigned char *b = slurp_tensor(direct, "blk.0.ffn_up.weight", &n2);
        assert(n1 == n2 && memcmp(a, b, n1) == 0);
        free(a); free(b);
        gguf_close(&g);
    }
    remove(in); remove(out); remove(direct);
    printf("ok: q3_k, q4_k and q6_k on a 64-wide row fall back to q4_0, q5_0 and q8_0, "
           "each written by its own writer and within its error\n");
}

// R4.7.3: --quant-error. The report's error for a type is the writer's own:
// it equals the weighted squared difference between the source rows and
// what quantize_gguf writes for them, read back; the errors order q8_0 <
// q4_0 < q3_k on random data; an imatrix reweights them; a row width a type
// cannot describe is costed at the 32-block type the writer falls back to
// (width_fallback), named in written_as. A row the report lists is a
// multiple of 32 wide (should_quantize), so every asked type has a costed
// entry; null is kept for a type with no 32-block cousin.
static double report_error(const char *path, const char *tensor, const char *type) {
    FILE *f = fopen(path, "r");
    assert(f);
    char line[4096], key[64];
    double e = -1.0;
    snprintf(key, sizeof key, "\"%s\":{\"bytes\":", type);
    while (fgets(line, sizeof line, f)) {
        char tk[160];
        snprintf(tk, sizeof tk, "\"tensor\":\"%s\"", tensor);
        if (!strstr(line, tk)) continue;
        const char *p = strstr(line, key);
        if (!p) { e = -2.0; break; }          // the type's entry is null
        p = strstr(p, "\"error\":");
        assert(p && sscanf(p + 8, "%lf", &e) == 1);
        break;
    }
    fclose(f);
    return e;
}

// the entry's written_as type for a tensor, or "" when the entry has none
static const char *report_written_as(const char *path, const char *tensor, const char *type) {
    static char got[32];
    FILE *f = fopen(path, "r");
    assert(f);
    char line[4096], key[64], tk[160];
    got[0] = '\0';
    snprintf(key, sizeof key, "\"%s\":{", type);
    snprintf(tk, sizeof tk, "\"tensor\":\"%s\"", tensor);
    while (fgets(line, sizeof line, f)) {
        if (!strstr(line, tk)) continue;
        const char *p = strstr(line, key);
        const char *end = p ? strchr(p, '}') : NULL;
        const char *w = p ? strstr(p, "\"written_as\":\"") : NULL;
        if (w && end && w < end) sscanf(w + 14, "%31[^\"]", got);
        break;
    }
    fclose(f);
    return got;
}

// R4.48.51: the Q5_0 fallback takes the imatrix. A Q4_K target on a row 256
// does not divide (Inkling's 1,152-wide expert down rows, its 64-wide loop
// gates) is written as Q5_0, and Q5_0 took no imatrix: with and without one
// the bytes were the same. With one, the rows now carry ggml's weighted Q5_0
// scale search (quantize_row_q5_0_impl), so the imatrix-weighted squared error
// falls. Without one the bytes stay the reference writer's (the golden test).
static void check_q5_0_imatrix(void) {
    enum { NR = 8 };
    static const int widths[2] = { 1152, 64 };
    for (int k = 0; k < 2; k++) {
        const int NC = widths[k];
        float *x = malloc(sizeof(float) * (size_t)NC * NR), *imx = malloc(sizeof(float) * (size_t)NC),
              *back = malloc(sizeof(float) * (size_t)NC);
        assert(x && imx && back);
        uint32_t st = 4851u + (uint32_t)k;
        for (int i = 0; i < NC * NR; i++) {
            st = st * 1664525u + 1013904223u;
            x[i] = (float)(st >> 8) / 16777216.0f - 0.5f;
        }
        for (int c = 0; c < NC; c++) imx[c] = c % 16 < 3 ? 50.0f : 1.0f;
        const char *in = "q50_imx_in.gguf", *o0 = "q50_imx_0.gguf", *o1 = "q50_imx_1.gguf", *dat = "q50_imx.dat",
                   *name = "blk.0.ffn_down.weight";
        tdesc ts[1] = { { name, {NC, NR}, 2, x, (size_t)NC * NR, T_F32 } };
        write_gguf(in, ts, 1, 0);
        write_imatrix_dat(dat, name, imx, NC, 1.0f);
        assert(quantize_set_imatrix(NULL));
        assert(quantize_gguf(in, o0, T_Q4_K, NULL) == 0);
        assert(quantize_set_imatrix(dat));
        assert(quantize_gguf(in, o1, T_Q4_K, NULL) == 0);
        assert(quantize_set_imatrix(NULL));
        size_t n0, n1;
        unsigned char *b0 = slurp_tensor(o0, name, &n0), *b1 = slurp_tensor(o1, name, &n1);
        const size_t rs = ggml_row_size(T_Q5_0, NC);
        assert(n0 == rs * NR && n1 == rs * NR);   // written as the Q5_0 fallback
        double e[2] = { 0, 0 };
        for (int v = 0; v < 2; v++)
            for (int r = 0; r < NR; r++) {
                dequant_row(T_Q5_0, (v ? b1 : b0) + (size_t)r * rs, back, NC);
                for (int c = 0; c < NC; c++) {
                    double d = (double)x[r * NC + c] - back[c];
                    e[v] += imx[c] * d * d;
                }
            }
        const bool differ = memcmp(b0, b1, n0) != 0;
        printf("  q5_0 fallback, %d wide: imatrix-weighted error without / with the imatrix %.4fx, bytes %s\n", NC,
               e[0] / e[1], differ ? "differ" : "identical");
        assert(differ && e[1] < 0.99 * e[0]);
        free(b0); free(b1); free(x); free(imx); free(back);
        const char *rm[] = { in, o0, o1, dat };
        for (size_t i = 0; i < sizeof rm / sizeof rm[0]; i++) remove(rm[i]);
    }
    printf("ok: the q5_0 fallback (1152- and 64-wide rows) takes the imatrix\n");
}

static void check_error_report(void) {
    enum { NC = 256, NR = 8, NN = 96 };
    static float x[NC * NR], y[NN * NR], imx[NC];
    uint32_t st = 777u;
    for (int i = 0; i < NC * NR; i++) {
        st = st * 1664525u + 1013904223u;
        x[i] = (float)(st >> 8) / 16777216.0f - 0.5f;
    }
    for (int i = 0; i < NN * NR; i++) y[i] = x[i] * 0.5f;
    for (int c = 0; c < NC; c++) imx[c] = c % 16 < 3 ? 50.0f : 1.0f;
    const char *in = "q_err_in.gguf", *rep = "q_err.jsonl", *repw = "q_err_w.jsonl",
               *q4 = "q_err_q4.gguf", *dat = "q_err.dat";
    tdesc ts[2] = { { "blk.0.attn_q.weight", {NC, NR}, 2, x, NC * NR, T_F32 },
                    { "blk.0.attn_k.weight", {NN, NR}, 2, y, NN * NR, T_F32 } };
    write_gguf(in, ts, 2, 0);
    const int types[3] = { T_Q8_0, T_Q4_0, T_Q3_K };
    assert(quantize_set_imatrix(NULL));
    assert(quantize_error_report(in, types, 3, rep) == 0);
    double e8 = report_error(rep, "blk.0.attn_q.weight", "q8_0");
    double e4 = report_error(rep, "blk.0.attn_q.weight", "q4_0");
    double e3 = report_error(rep, "blk.0.attn_q.weight", "q3_k");
    assert(e8 > 0 && e8 < e4 && e4 < e3);
    // a 96-wide row: no 256-block for q3_k, so it is costed as the q4_0 the
    // writer falls back to, says so, and carries q4_0's own error; the
    // 256-wide row's q3_k entry names no fallback
    double k4 = report_error(rep, "blk.0.attn_k.weight", "q4_0");
    double k3 = report_error(rep, "blk.0.attn_k.weight", "q3_k");
    assert(k4 > 0 && k3 == k4);
    assert(!strcmp(report_written_as(rep, "blk.0.attn_k.weight", "q3_k"), "q4_0"));
    assert(!strcmp(report_written_as(rep, "blk.0.attn_k.weight", "q4_0"), ""));
    assert(!strcmp(report_written_as(rep, "blk.0.attn_q.weight", "q3_k"), ""));
    // the writer's own error: quantize to q4_0 and read the rows back
    assert(quantize_gguf(in, q4, T_Q4_0, NULL) == 0);
    size_t n;
    unsigned char *b = slurp_tensor(q4, "blk.0.attn_q.weight", &n);
    double want = 0;
    float back[NC];
    for (int r = 0; r < NR; r++) {
        dequant_row(T_Q4_0, b + (size_t)r * ggml_row_size(T_Q4_0, NC), back, NC);
        for (int j = 0; j < NC; j++) {
            double d = (double)x[r * NC + j] - back[j];
            want += d * d;
        }
    }
    free(b);
    assert(fabs(e4 - want) <= 1e-6 * want);
    // an imatrix reweights the error (and the q4_0/q3_k writers)
    write_imatrix_dat(dat, "blk.0.attn_q.weight", imx, NC, 1.0f);
    assert(quantize_set_imatrix(dat));
    assert(quantize_error_report(in, types, 3, repw) == 0);
    assert(quantize_set_imatrix(NULL));
    double w4 = report_error(repw, "blk.0.attn_q.weight", "q4_0");
    assert(w4 > 0 && fabs(w4 - e4) > 1e-3 * e4);
    const char *rm[] = { in, rep, repw, q4, dat };
    for (size_t i = 0; i < sizeof rm / sizeof rm[0]; i++) remove(rm[i]);
    printf("ok: --quant-error reports the writer's own error, ordered q8_0 < q4_0 < "
           "q3_k, imatrix-weighted, null where a type cannot describe the row\n");
}

static void remove_partials_for(const char *target) {
    char pfx[512];
    snprintf(pfx, sizeof pfx, "%s.partial", plat_path_base(target));
    size_t pn = strlen(pfx);
    for (;;) {
        plat_dir *dp = plat_opendir(".");
        if (!dp) break;
        char victim[512] = "";
        for (const char *nm; (nm = plat_readdir(dp)) != NULL; ) {
            if (strncmp(nm, pfx, pn) == 0 && strlen(nm) < sizeof victim) {
                snprintf(victim, sizeof victim, "%s", nm);
                break;
            }
        }
        plat_closedir(dp);
        if (!victim[0]) break;
        plat_remove(victim);
    }
}

static bool has_partial_for(const char *target) {
    char pfx[512];
    snprintf(pfx, sizeof pfx, "%s.partial", plat_path_base(target));
    size_t pn = strlen(pfx);
    plat_dir *dp = plat_opendir(".");
    if (!dp) return false;
    bool found = false;
    for (const char *nm; (nm = plat_readdir(dp)) != NULL; ) {
        if (strncmp(nm, pfx, pn) == 0) { found = true; break; }
    }
    plat_closedir(dp);
    return found;
}

static int pub_mock_lock_rc = PLAT_LOCK_OK;
static int pub_mock_install_rc = 0;
static int pub_mock_replace_fail_on = 0;   // 0=none, 1=first replace (Step A), 2=second replace (rollback)
static int pub_mock_replace_calls = 0;
static const char *pub_mock_sidecar_path = NULL;
static bool pub_mock_remove_sidecar_ok = true;

static int pub_mock_lock(const char *path, void **lock_out) {
    (void)path;
    *lock_out = pub_mock_lock_rc == PLAT_LOCK_OK ? (void *)1 : NULL;
    return pub_mock_lock_rc;
}
static void pub_mock_unlock(void *lock) { (void)lock; }
static int pub_mock_install(const char *tmp, const char *out) {
    if (pub_mock_install_rc != 0) return pub_mock_install_rc;
    return plat_replace_file(tmp, out) ? 0 : -1;
}
static bool pub_mock_replace(const char *tmp, const char *out) {
    pub_mock_replace_calls++;
    if (pub_mock_replace_fail_on == pub_mock_replace_calls) return false;
    return plat_replace_file(tmp, out);
}
static int pub_mock_remove(const char *path) {
    if (!pub_mock_remove_sidecar_ok && pub_mock_sidecar_path &&
        strcmp(path, pub_mock_sidecar_path) == 0)
        return -1;
    return plat_remove(path);
}

static void write_str_file(const char *path, const char *s) {
    FILE *f = fopen(path, "wb"); assert(f);
    assert(fwrite(s, 1, strlen(s), f) == strlen(s));
    assert(fclose(f) == 0);
}

static bool has_bak_for(const char *target) {
    char pfx[512];
    snprintf(pfx, sizeof pfx, "%s.bak", plat_path_base(target));
    size_t pn = strlen(pfx);
    plat_dir *dp = plat_opendir(".");
    if (!dp) return false;
    bool found = false;
    for (const char *nm; (nm = plat_readdir(dp)) != NULL; ) {
        if (strncmp(nm, pfx, pn) == 0) { found = true; break; }
    }
    plat_closedir(dp);
    return found;
}

static void check_and_remove_bak(const char *target, const char *want, size_t want_n) {
    char pfx[512];
    snprintf(pfx, sizeof pfx, "%s.bak", plat_path_base(target));
    size_t pn = strlen(pfx);
    char bak_name[512] = "";
    int count = 0;
    plat_dir *dp = plat_opendir(".");
    assert(dp != NULL);
    for (const char *nm; (nm = plat_readdir(dp)) != NULL; ) {
        if (strncmp(nm, pfx, pn) == 0) {
            if (strlen(nm) < sizeof bak_name) snprintf(bak_name, sizeof bak_name, "%s", nm);
            count++;
        }
    }
    plat_closedir(dp);
    assert(count == 1 && bak_name[0] != 0);
    check_bytes(bak_name, want, want_n);
    assert(plat_remove(bak_name) == 0);
}

static void check_publish_pair_recovery_and_locks(void) {
    const char *out_t = "q_pub_out.partial-a";
    const char *out_f = "q_pub_out.gguf";
    const char *sid_t = "q_pub_out.gguf.quant.json.partial-a";
    const char *sid_f = "q_pub_out.gguf.quant.json";
    const char *lck_f = "q_pub_out.gguf.publish.lock";
    pub_mock_sidecar_path = sid_f;
    plat_publish_ops ops = {
        .install_out     = pub_mock_install,
        .replace_sidecar = pub_mock_replace,
        .remove_file     = pub_mock_remove,
        .lock_pub        = pub_mock_lock,
        .unlock_pub      = pub_mock_unlock,
    };

    // Outcome 1: Step A (sidecar replace) fails -> OLD pair intact, out_tmp kept,
    // backup and staged sidecar removed.
    remove(out_t); remove(out_f); remove(sid_t); remove(sid_f); remove(lck_f);
    write_str_file(out_f, "OLD_GGUF");
    write_str_file(sid_f, "OLD_JSON");
    write_str_file(out_t, "NEW_GGUF");
    write_str_file(sid_t, "NEW_JSON");
    pub_mock_lock_rc = PLAT_LOCK_OK;
    pub_mock_install_rc = 0;
    pub_mock_replace_fail_on = 1;
    pub_mock_replace_calls = 0;
    pub_mock_remove_sidecar_ok = true;
    bool kept_tmp = false;
    assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, &ops) != 0);
    assert(kept_tmp && exists(out_t) && !exists(sid_t) && !has_bak_for(sid_f));
    check_bytes(out_f, "OLD_GGUF", 8);
    check_bytes(sid_f, "OLD_JSON", 8);

    // Outcome 2: Step A succeeds, Step B (output install) fails -> rollback restores
    // OLD sidecar via ONE replace of staged backup, OLD pair intact, out_tmp kept.
    remove(out_t); remove(out_f); remove(sid_t); remove(sid_f);
    write_str_file(out_f, "OLD_GGUF2");
    write_str_file(sid_f, "OLD_JSON2");
    write_str_file(out_t, "NEW_GGUF2");
    write_str_file(sid_t, "NEW_JSON2");
    pub_mock_install_rc = -1;
    pub_mock_replace_fail_on = 0;
    pub_mock_replace_calls = 0;
    kept_tmp = false;
    assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, &ops) != 0);
    assert(kept_tmp && exists(out_t) && !exists(sid_t) && !has_bak_for(sid_f));
    assert(pub_mock_replace_calls == 2);   // Step A + atomic backup restore
    check_bytes(out_f, "OLD_GGUF2", 9);
    check_bytes(sid_f, "OLD_JSON2", 9);

    // Outcome 3: Step A succeeds on fresh target (no prior sidecar), Step B fails ->
    // new sidecar unlinked, out_tmp kept, no stale files left.
    remove(out_t); remove(out_f); remove(sid_t); remove(sid_f);
    write_str_file(out_t, "NEW_GGUF3");
    write_str_file(sid_t, "NEW_JSON3");
    pub_mock_install_rc = -1;
    pub_mock_replace_fail_on = 0;
    pub_mock_replace_calls = 0;
    kept_tmp = false;
    assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, &ops) != 0);
    assert(kept_tmp && exists(out_t) && !exists(out_f) && !exists(sid_f) && !exists(sid_t));

    // Outcome 4a: Step B fails AND rollback replace fails, removal of new record succeeds ->
    // new sidecar cleared so old output has no mismatched record, AND backup stays intact.
    remove(out_t); remove(out_f); remove(sid_t); remove(sid_f);
    write_str_file(out_f, "OLD_GGUF4");
    write_str_file(sid_f, "OLD_JSON4");
    write_str_file(out_t, "NEW_GGUF4");
    write_str_file(sid_t, "NEW_JSON4");
    pub_mock_install_rc = -1;
    pub_mock_replace_fail_on = 2;   // Step A ok, restore replace fails
    pub_mock_replace_calls = 0;
    pub_mock_remove_sidecar_ok = true;
    kept_tmp = false;
    assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, &ops) != 0);
    assert(kept_tmp && exists(out_t) && !exists(sid_f));
    check_bytes(out_f, "OLD_GGUF4", 9);
    check_and_remove_bak(sid_f, "OLD_JSON4", 9);

    // Outcome 4b: Step B fails, rollback replace fails, AND removal of new record fails ->
    // old output remains beside NEW record, AND backup of OLD record stays intact on disk.
    remove(out_t); remove(out_f); remove(sid_t); remove(sid_f);
    write_str_file(out_f, "OLD_GGUF5");
    write_str_file(sid_f, "OLD_JSON5");
    write_str_file(out_t, "NEW_GGUF5");
    write_str_file(sid_t, "NEW_JSON5");
    pub_mock_install_rc = -1;
    pub_mock_replace_fail_on = 2;
    pub_mock_replace_calls = 0;
    pub_mock_remove_sidecar_ok = false;
    kept_tmp = false;
    assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, &ops) != 0);
    assert(kept_tmp && exists(out_t) && exists(sid_f));
    check_bytes(out_f, "OLD_GGUF5", 9);
    check_bytes(sid_f, "NEW_JSON5", 9);
    check_and_remove_bak(sid_f, "OLD_JSON5", 9);
    pub_mock_remove_sidecar_ok = true;

    // Lock UNSUPPORTED: warns once across 2 calls and installs cleanly
    remove(out_t); remove(out_f); remove(sid_t); remove(sid_f);
    pub_mock_lock_rc = PLAT_LOCK_UNSUPPORTED;
    pub_mock_install_rc = 0;
    pub_mock_replace_fail_on = 0;
    for (int i = 0; i < 2; i++) {
        write_str_file(out_t, "UNSUP_GGUF");
        write_str_file(sid_t, "UNSUP_JSON");
        kept_tmp = false;
        assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, &ops) == 0);
        assert(!kept_tmp && exists(out_f) && exists(sid_f));
    }

    // Lock ERROR: refuses cleanly before touching destinations and cleans up temps
    write_str_file(out_t, "SHOULD_NOT_LAND");
    write_str_file(sid_t, "SHOULD_NOT_LAND_JSON");
    pub_mock_lock_rc = PLAT_LOCK_ERROR;
    kept_tmp = false;
    assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, &ops) != 0);
    assert(!kept_tmp && !exists(out_t) && !exists(sid_t));
    check_bytes(out_f, "UNSUP_GGUF", 10);
    check_bytes(sid_f, "UNSUP_JSON", 10);

#ifndef _WIN32
    // Real POSIX lock file symlink refusal (`O_NOFOLLOW`)
    const char *victim = "q_pub_lock_victim.txt";
    remove(lck_f); remove(victim);
    write_str_file(victim, "untouched");
    if (symlink(victim, lck_f) == 0) {
        write_str_file(out_t, "NO_SYMLOCK");
        write_str_file(sid_t, "NO_SYMLOCK_J");
        kept_tmp = false;
        assert(plat_publish_pair(out_t, out_f, sid_t, sid_f, false, &kept_tmp, NULL) != 0);
        assert(!kept_tmp && !exists(out_t) && !exists(sid_t));
        check_bytes(victim, "untouched", 9);
        remove(lck_f);
    }
    remove(victim);
#endif

    remove(out_t); remove(out_f); remove(sid_t); remove(sid_f); remove(lck_f);
    printf("ok: publish pair backup/rollback (all outcomes) and lock fallback/refusal\n");
}

static float test_ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF, man = x & 7;
    return exp == 0 ? ldexpf((float)man, -9) : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
}

// R4.48.8.6: IQ3_XXS and two-level NVFP4 writers round-trip through Runner's own decoders.
static void check_device_writers(void) {
    // 1. Exhaustive 127 UE4M3 codes (0x00..0x7E, never 0x7F) through quantize_gguf + dequant_row(T_NVFP4).
    {
        const char *fin = "q_nv127_in.gguf", *fout = "q_nv127_out.gguf";
        enum { COLS = 256, ROWS = 8, N = COLS * ROWS };
        static float w[N], norm[COLS];
        memset(w, 0, sizeof w);
        for (int i = 0; i < COLS; i++) norm[i] = 1.0f;
        const float f_target = 0.01f;
        for (int u = 0; u < 127; u++) {
            float du = test_ue4m3_to_f32((uint8_t)u);
            w[u * 16 + 0] = 6.0f * du * f_target;
            w[u * 16 + 1] = -3.0f * du * f_target;
            w[u * 16 + 8] = 1.5f * du * f_target;
        }
        tdesc ts[2] = {
            { "output_norm.weight",    {COLS, 1},    1, norm, COLS, T_F32 },
            { "blk.0.ffn_gate.weight", {COLS, ROWS}, 2, w,    N,    T_F32 },
        };
        write_gguf(fin, ts, 2, 0);
        assert(quantize_gguf(fin, fout, T_NVFP4, NULL) == 0);
        check_file_type(fout, 39);
        gguf_file g;
        assert(gguf_open(&g, fout));
        gguf_tensor *tw = gguf_find_tensor(&g, "blk.0.ffn_gate.weight");
        gguf_tensor *ts_sc = gguf_find_tensor(&g, "blk.0.ffn_gate.scale");
        assert(tw && tw->type == T_NVFP4 && ts_sc && ts_sc->type == T_F32 && ts_sc->ne[0] == 1);
        assert(fabsf(tw->scale - f_target) <= 1e-6f * f_target);
        const uint8_t *raw = (const uint8_t *)tw->data;
        for (int u = 0; u < 127; u++) {
            uint8_t got_u = raw[(u / 4) * 36 + (u % 4)];
            assert(got_u == (uint8_t)u && got_u != 0x7F);
        }
        float dec[COLS];
        size_t rs = ggml_row_size(T_NVFP4, COLS);
        for (int r = 0; r < ROWS; r++) {
            dequant_row(T_NVFP4, raw + (size_t)r * rs, dec, COLS);
            for (int c = 0; c < COLS; c++) {
                float got = dec[c] * tw->scale;
                float want = w[r * COLS + c];
                assert(fabsf(got - want) <= 1e-5f * (fabsf(want) + 1e-6f));
            }
        }
        gguf_close(&g);
        remove(fin); remove(fout);
        printf("ok: NVFP4 encodes and decodes all 127 UE4M3 codes (0x00..0x7E) through Runner's decoder\n");
    }

    // 1b. R4.48.8.12: 8-candidate UE4M3 block-scale scan (ue_6 + [-1..+6]) through Runner's own decoder.
    {
        const char *fin = "q_nvscan_in.gguf", *fout = "q_nvscan_out.gguf";
        enum { COLS = 64 };
        float w[COLS], norm[COLS];
        for (int i = 0; i < COLS; i++) { w[i] = 0.0f; norm[i] = 1.0f; }
        // Sub-block 0: [6, 5*15] -> static-6 (d=1.0) MSE=15.0; scan picks d=1.625 (ue_6+5, code 61) MSE=0.484375.
        w[0] = 6.0f; for (int j = 1; j < 16; j++) w[j] = 5.0f;
        // Sub-block 1: [6, 4.5*15] -> Four Over Six d_4=1.5 (ue_6+4) gives 0.0 MSE.
        w[16] = 6.0f; for (int j = 1; j < 16; j++) w[16 + j] = 4.5f;
        // Sub-block 2: [6, 3, 1.5, 0*13] -> tie (0.0 MSE at d=1.0 and d=1.5) stays at static-6 (d=1.0).
        w[32] = 6.0f; w[33] = 3.0f; w[34] = 1.5f;
        // Sub-block 3: [2688, 0*15] -> fixes outer scale f = 2688 / (6*448) = 1.0 exactly.
        w[48] = 2688.0f;
        tdesc ts[2] = {
            { "output_norm.weight",    {COLS, 1}, 1, norm, COLS, T_F32 },
            { "blk.0.ffn_gate.weight", {COLS, 1}, 2, w,    COLS, T_F32 },
        };
        write_gguf(fin, ts, 2, 0);
        assert(quantize_gguf(fin, fout, T_NVFP4, NULL) == 0);
        gguf_file g;
        assert(gguf_open(&g, fout));
        gguf_tensor *tw = gguf_find_tensor(&g, "blk.0.ffn_gate.weight");
        assert(tw && tw->type == T_NVFP4 && fabsf(tw->scale - 1.0f) <= 1e-6f);
        const uint8_t *raw = (const uint8_t *)tw->data;
        assert(raw[0] == 61);   // d=1.625 (ue_6 + 5)
        assert(raw[1] == 60);   // d=1.50 (ue_4 = ue_6 + 4)
        assert(raw[2] == 56);   // d=1.00 (static-6 wins tie)
        float dec[COLS];
        dequant_row(T_NVFP4, raw, dec, COLS);
        double mse0 = 0.0, mse1 = 0.0, mse2 = 0.0;
        for (int j = 0; j < 16; j++) {
            double d0 = (double)(dec[j] * tw->scale) - (double)w[j];
            double d1 = (double)(dec[16 + j] * tw->scale) - (double)w[16 + j];
            double d2 = (double)(dec[32 + j] * tw->scale) - (double)w[32 + j];
            mse0 += d0 * d0; mse1 += d1 * d1; mse2 += d2 * d2;
        }
        assert(fabs(mse0 - 0.484375) <= 1e-5 && mse1 == 0.0 && mse2 == 0.0);
        gguf_close(&g);
        remove(fin); remove(fout);
        printf("ok: NVFP4 8-scale scan (ue_6 + [-1..+6]) beats static-6, includes 4/6, and breaks ties to ue_6\n");
    }

    // 2. IQ3_XXS round-trip through Runner's own dequant_row(T_IQ3_XXS) + MOSTLY_IQ3_XXS file_type.
    {
        const char *fin = "q_iq3_in.gguf", *fout = "q_iq3_out.gguf";
        enum { COLS = 256, ROWS = 6, N = COLS * ROWS };
        static float w[N], norm[COLS];
        for (int i = 0; i < COLS; i++) norm[i] = 1.0f;
        uint64_t rng = 0x20261126ULL;
        for (int i = 0; i < N; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = (float)((int32_t)(rng >> 33)) / 1073741824.0f - 1.0f;
            w[i] = (i >= COLS && i < 2 * COLS) ? 0.0f : u * 0.3f;
        }
        tdesc ts[2] = {
            { "output_norm.weight",    {COLS, 1},    1, norm, COLS, T_F32 },
            { "blk.0.ffn_gate.weight", {COLS, ROWS}, 2, w,    N,    T_F32 },
        };
        write_gguf(fin, ts, 2, 0);
        assert(quantize_gguf(fin, fout, T_IQ3_XXS, NULL) == 0);
        check_file_type(fout, 23);
        gguf_file g;
        assert(gguf_open(&g, fout));
        gguf_tensor *tw = gguf_find_tensor(&g, "blk.0.ffn_gate.weight");
        assert(tw && tw->type == T_IQ3_XXS && tw->nbytes == (size_t)ROWS * 98);
        float dec[COLS];
        double sq_err = 0.0, sq_ref = 0.0;
        for (int r = 0; r < ROWS; r++) {
            dequant_row(T_IQ3_XXS, (const uint8_t *)tw->data + (size_t)r * 98, dec, COLS);
            for (int c = 0; c < COLS; c++) {
                assert(isfinite(dec[c]));
                if (r == 1) assert(dec[c] == 0.0f);
                double d = (double)dec[c] - (double)w[r * COLS + c];
                sq_err += d * d;
                sq_ref += (double)w[r * COLS + c] * (double)w[r * COLS + c];
            }
        }
        double rel_rmse = sqrt(sq_err / sq_ref);
        assert(rel_rmse < 0.20);
        gguf_close(&g);
        remove(fin); remove(fout);
        printf("ok: IQ3_XXS round-trips through Runner's decoder (rel_rmse=%.4f)\n", rel_rmse);
    }

    // 3. IQ4_XS exact on-grid boundary codes (ls in {0,1,16,31,32,33,47,63} x all 16 kvalues_iq4nl),
    //    all-zero row, random rows round-trip + MOSTLY_IQ4_XS (30), and --imatrix WLS shaping.
    {
        const char *fin = "q_iq4xs_in.gguf", *fout0 = "q_iq4xs_0.gguf",
                   *fout1 = "q_iq4xs_1.gguf", *fdat = "q_iq4xs.dat",
                   *tname = "blk.0.ffn_gate.weight";
        enum { COLS = 256, ROWS = 8, N = COLS * ROWS };
        static const int8_t kv[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        static const int ls_grid[8] = { 0, 1, 16, 31, 32, 33, 47, 63 };
        static float w[N], norm[COLS], imx[COLS];
        for (int i = 0; i < COLS; i++) {
            norm[i] = 1.0f;
            imx[i] = (i % 32 < 2) ? 64.0f : 1.0f;
        }
        // Row 0: exact on-grid with super-scale d = -0.125f (f16-exact) and all 8 boundary ls codes
        for (int ib = 0; ib < 8; ib++) {
            float dl = -0.125f * (float)(ls_grid[ib] - 32);
            for (int j = 0; j < 16; j++) {
                w[32 * ib + j]      = dl * (float)kv[j];
                w[32 * ib + 16 + j] = dl * (float)kv[15 - j];
            }
        }
        // Row 1: all zeros
        for (int c = 0; c < COLS; c++) w[COLS + c] = 0.0f;
        // Rows 2..7: deterministic pseudo-random with heavy outliers on imatrix-weighted columns
        uint64_t rng = 0x20261223ULL;
        for (int i = 2 * COLS; i < N; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = (float)((int32_t)(rng >> 33)) / 1073741824.0f - 1.0f;
            w[i] = ((i % 32) < 2 ? 1.8f : 0.35f) * u;
        }
        tdesc ts[2] = {
            { "output_norm.weight", {COLS, 1},    1, norm, COLS, T_F32 },
            { tname,                {COLS, ROWS}, 2, w,    N,    T_F32 },
        };
        write_gguf(fin, ts, 2, 0);
        write_imatrix_dat(fdat, tname, imx, COLS, 1.0f);
        assert(quantize_set_imatrix(NULL));
        assert(quantize_gguf(fin, fout0, T_IQ4_XS, NULL) == 0);
        check_file_type(fout0, 30);
        assert(quantize_set_imatrix(fdat));
        assert(quantize_gguf(fin, fout1, T_IQ4_XS, NULL) == 0);
        assert(quantize_set_imatrix(NULL));

        size_t nb0 = 0, nb1 = 0;
        unsigned char *b0 = slurp_tensor(fout0, tname, &nb0);
        unsigned char *b1 = slurp_tensor(fout1, tname, &nb1);
        assert(nb0 == (size_t)ROWS * 136 && nb1 == (size_t)ROWS * 136);
        assert(memcmp(b0, b1, nb0) != 0);

        float dec[COLS];
        // Row 0 on-grid exactness (unweighted) & Row 1 all-zero exactness
        dequant_row(T_IQ4_XS, b0, dec, COLS);
        for (int c = 0; c < COLS; c++) assert(dec[c] == w[c]);
        dequant_row(T_IQ4_XS, b0 + 136, dec, COLS);
        for (int c = 0; c < COLS; c++) assert(dec[c] == 0.0f);
        dequant_row(T_IQ4_XS, b1 + 136, dec, COLS);
        for (int c = 0; c < COLS; c++) assert(dec[c] == 0.0f);

        double sq_err = 0.0, sq_ref = 0.0, werr0 = 0.0, werr1 = 0.0;
        for (int r = 2; r < ROWS; r++) {
            float dec1[COLS];
            dequant_row(T_IQ4_XS, b0 + (size_t)r * 136, dec, COLS);
            dequant_row(T_IQ4_XS, b1 + (size_t)r * 136, dec1, COLS);
            for (int c = 0; c < COLS; c++) {
                double ref = (double)w[r * COLS + c];
                double d0 = (double)dec[c] - ref;
                double d1 = (double)dec1[c] - ref;
                sq_err += d0 * d0;
                sq_ref += ref * ref;
                werr0 += (double)imx[c] * d0 * d0;
                werr1 += (double)imx[c] * d1 * d1;
            }
        }
        double rel_rmse = sqrt(sq_err / sq_ref);
        assert(rel_rmse < 0.12);
        assert(werr1 < werr0);
        free(b0); free(b1);
        remove(fin); remove(fout0); remove(fout1); remove(fdat);
        printf("ok: IQ4_XS exact on-grid (8 boundary ls codes x 16 levels), round-trip (rel_rmse=%.4f), and --imatrix WLS (%.4f < %.4f)\n",
               rel_rmse, werr1, werr0);
    }
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    f16_init();   // dequant_row's scale lookup table (unused by the quantizer
                  // itself, but the round-trip check below dequantizes)
    const char *in = "q_in.gguf", *out = "q_out.gguf";

    // RNR-002: alignment honored end-to-end + round-trip
    make_fixture(in, 0);
    assert(quantize_gguf(in, out, T_Q8_0, NULL) == 0);
    check_valid_q8(out);
    assert(!has_partial_for("q_out.gguf"));       // temp cleaned up on success
    printf("ok: alignment honored, round-trips, no leftover .partial\n");

    // finding B: the declared file_type follows the OUTPUT histogram.
    // f32 fixture -> q8_0: MOSTLY_Q8_0 (7). That file -> q4_0: every
    // quantized tensor converts, so MOSTLY_Q4_0 (2) — the evaluator's exact
    // local repro, which used to keep MOSTLY_Q8_0. And q4_0 -> q8_0: the
    // never-grow retention rule keeps every tensor at Q4_0, so the honest
    // declaration STAYS MOSTLY_Q4_0 (2), not the requested target's 7.
    check_file_type(out, 7);
    const char *q40 = "q_ft40.gguf", *q80back = "q_ft80.gguf";
    assert(quantize_gguf(out, q40, T_Q4_0, NULL) == 0);
    check_file_type(q40, 2);
    assert(quantize_gguf(q40, q80back, T_Q8_0, NULL) == 0);
    check_file_type(q80back, 2);
    remove(q40); remove(q80back);   // left in the root, the fit test read them as models
    printf("ok: general.file_type follows the output histogram\n");

    // QAT grid-exact repack: a source already on the q4_0 grid must survive
    // a q4_0 repack bit-for-bit.
    {
        const char *qat = "q_qat_in.gguf", *qat_out = "q_qat_out.gguf";
        enum { QAT_BLOCKS = 64, QAT_N = QAT_BLOCKS * 32 };
        static float qw[QAT_N], qn[8];
        fill_qat_grid(qw, QAT_BLOCKS);
        for (int i = 0; i < 8; i++) qn[i] = 1.0f;
        tdesc qts[2] = {
            { "output_norm.weight",  {8, 1},  1, qn, 8, T_F32 },
            { "blk.0.attn_q.weight", {32, QAT_BLOCKS}, 2, qw, QAT_N, T_F32 },
        };
        write_gguf(qat, qts, 2, 0);
        assert(quantize_gguf(qat, qat_out, T_Q4_0, NULL) == 0);
        check_qat_exact(qat_out, qw, QAT_N);
        remove(qat); remove(qat_out);
        printf("ok: a QAT-grid source repacks to q4_0 bit-exactly\n");
    }


    // Q3_K selective writer: only the expert tensor changes precision.
    {
        const char *q3in = "q_q3_in.gguf", *q3out = "q_q3_out.gguf";
        const char *plan = "q_q3_plan.json";
        enum { Q3_N = 256 };
        static float expert[Q3_N], attention[Q3_N];
        for (int i = 0; i < Q3_N; i++) {
            expert[i] = 0.25f * (float)((i % 8) - 4);
            attention[i] = (float)i * 0.001f + 1.0f;
        }
        tdesc q3ts[2] = {
            { "blk.0.ffn_down_exps.weight", {Q3_N, 1}, 2, expert, Q3_N, T_F32 },
            { "blk.0.attn_q.weight",        {Q3_N, 1}, 2, attention, Q3_N, T_F32 },
        };
        write_gguf(q3in, q3ts, 2, 0);
        FILE *pf = fopen(plan, "wb");
        assert(pf);
        const char plan_json[] =
            "{\"default\":\"keep\",\"rules\":[{\"match\":\"_exps.weight\",\"type\":\"q3_k\"}]}";
        assert(fwrite(plan_json, 1, sizeof(plan_json) - 1, pf) == sizeof(plan_json) - 1);
        fclose(pf);
        assert(quantize_gguf_plan(q3in, q3out, T_KEEP, NULL, plan, NULL) == 0);
        check_q3_plan_exact(q3out, expert, attention, Q3_N);
        remove(q3in); remove(q3out); remove(plan);
        printf("ok: Q3_K plan round-trips exactly and preserves unselected bytes\n");
    }

    // R4.7.1: the MXFP4 writer. Values on the grid its scale choice implies
    // (each block's largest magnitude 6 * 2^s, every value a signed E2M1
    // level times 2^s) come back bit-exactly through the reader; off-grid
    // values come back as the nearest level at that scale; an all-zero block
    // is scale byte 0 and zeros.
    {
        enum { NB = 8, N = 32 * NB };
        static const float lv[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
        static float grid[N], ramp_x[N];
        for (int b = 0; b < NB; b++) {
            float sc = ldexpf(1.0f, b - 4);
            for (int j = 0; j < 32; j++) {
                float v = lv[(j * 5 + b) % 8] * sc;
                grid[32 * b + j] = (j + b) % 3 == 0 ? -v : v;
            }
            grid[32 * b + 7] = 6.0f * sc;               // fixes the block's scale
            if (b == NB - 1)
                for (int j = 0; j < 32; j++) grid[32 * b + j] = 0.0f;
        }
        for (int i = 0; i < N; i++) ramp_x[i] = ramp((uint64_t)i * 7) * 1.37f;
        const char *mx_in = "q_mx_in.gguf", *mx_out = "q_mx_out.gguf";
        for (int pass = 0; pass < 2; pass++) {
            const float *x = pass ? ramp_x : grid;
            tdesc ts[1] = { { "blk.0.ffn_down_exps.weight", {32, NB}, 2, (float *)x, N, T_F32 } };
            write_gguf(mx_in, ts, 1, 0);
            assert(quantize_gguf(mx_in, mx_out, T_MXFP4, NULL) == 0);
            gguf_file g;
            assert(gguf_open(&g, mx_out));
            gguf_tensor *t = gguf_find_tensor(&g, "blk.0.ffn_down_exps.weight");
            assert(t && t->type == T_MXFP4 && t->nbytes == 17u * NB);
            float back[32];
            for (int b = 0; b < NB; b++) {
                const uint8_t *blk = (const uint8_t *)t->data + 17u * (unsigned)b;
                dequant_row(T_MXFP4, blk, back, 32);
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) if (fabsf(x[32 * b + j]) > amax) amax = fabsf(x[32 * b + j]);
                int ex = 0;
                if (amax > 0.0f) frexpf(amax, &ex);
                float d = amax > 0.0f ? ldexpf(1.0f, ex - 3) : ldexpf(1.0f, -127);
                assert(amax > 0.0f ? blk[0] == ex - 3 + 127 : blk[0] == 0);
                for (int j = 0; j < 32; j++) {
                    float v = x[32 * b + j];
                    if (!pass) { assert(back[j] == v); continue; }
                    // the nearest level at scale d (ties to the first)
                    float best = 0.0f, err = fabsf(v);
                    for (int k = 0; k < 8; k++)
                        for (int sg = 1; sg >= -1; sg -= 2) {
                            float c = sg * lv[k] * d, e = fabsf(c - v);
                            if (e < err) { err = e; best = c; }
                        }
                    assert(fabsf(back[j] - v) == err || back[j] == best);
                }
            }
            gguf_close(&g);
        }
        remove(mx_in); remove(mx_out);
        printf("ok: mxfp4 writer: grid values round-trip exactly, others take the nearest level\n");
    }

    // R4.7.2 / R4.53: --imatrix. A skewed importance matrix moves the rounding
    // toward the heavy columns (lower weighted error than the reference
    // writer). Identical quantized bytes hold by construction for power-of-two
    // rescalings (exponent-only shift in float32); non-power-of-two rescalings
    // can flip near-ties in the weighted candidate-scale float searches (ggml
    // shares this), while the .dat and GGUF readers return the same matrix up
    // to the factor. A matrix with no calibration data writes the reference
    // bytes, and an entry that does not fit its tensor fails the rewrite.
    {
        enum { NC = 256, NR = 8 };
        static float x[NC * NR], imx[NC], zero[NC], s2[NC], cnt[1];
        uint32_t st = 12345u;
        for (int i = 0; i < NC * NR; i++) {
            st = st * 1664525u + 1013904223u;
            x[i] = ((float)(st >> 8) / 16777216.0f - 0.5f) * (i % 7 == 0 ? 3.0f : 1.0f);
        }
        for (int c = 0; c < NC; c++) imx[c] = c % 16 < 3 ? 50.0f : 1.0f;
        const char *imx_in = "q_imx_in.gguf", *ref = "q_imx_ref.gguf", *w1 = "q_imx_w1.gguf",
                   *w2 = "q_imx_w2.gguf", *w3 = "q_imx_w3.gguf", *z = "q_imx_z.gguf",
                   *dat = "q_imx.dat", *dat4 = "q_imx4.dat", *gg = "q_imx.gguf",
                   *zdat = "q_imx_zero.dat", *bad = "q_imx_bad.dat", *bo = "q_imx_bo.gguf";
        const char *tn = "blk.0.attn_q.weight";
        tdesc ts[1] = { { tn, {NC, NR}, 2, x, NC * NR, T_F32 } };
        write_gguf(imx_in, ts, 1, 0);
        for (int q = 0; q < 2; q++) {
            int type = q ? T_Q4_0 : T_Q3_K;
            assert(quantize_set_imatrix(NULL));
            assert(quantize_gguf(imx_in, ref, type, NULL) == 0);
            write_imatrix_dat(dat, tn, imx, NC, 1.0f);
            assert(quantize_set_imatrix(dat));
            assert(quantize_gguf(imx_in, w1, type, NULL) == 0);
            double er = weighted_err(ref, tn, x, imx, NC, NR);
            double ew = weighted_err(w1, tn, x, imx, NC, NR);
            assert(ew < er);
            size_t n1, n2, n3, nr;
            unsigned char *b1 = slurp_tensor(w1, tn, &n1), *br = slurp_tensor(ref, tn, &nr);
            assert(n1 == nr && memcmp(b1, br, n1) != 0);
            // Power-of-two rescaling (x4) in .dat and exact power-of-two GGUF
            // normalisation (in_sum2 = 4*imx, counts = 4) give identical bytes
            // by construction in IEEE-754 float32.
            write_imatrix_dat(dat4, tn, imx, NC, 4.0f);
            assert(quantize_set_imatrix(dat4));
            assert(quantize_gguf(imx_in, w2, type, NULL) == 0);
            for (int c = 0; c < NC; c++) s2[c] = 4.0f * imx[c];
            cnt[0] = 4.0f;
            tdesc its[2] = {
                { "blk.0.attn_q.weight.in_sum2", {NC, 1}, 2, s2, NC, T_F32 },
                { "blk.0.attn_q.weight.counts", {1, 1}, 2, cnt, 1, T_F32 },
            };
            write_gguf(gg, its, 2, 0);
            assert(quantize_set_imatrix(gg));
            assert(quantize_gguf(imx_in, w3, type, NULL) == 0);
            unsigned char *b2 = slurp_tensor(w2, tn, &n2), *b3 = slurp_tensor(w3, tn, &n3);
            assert(n2 == n1 && n3 == n1 && !memcmp(b1, b2, n1) && !memcmp(b1, b3, n1));
            // no calibration data: the reference bytes
            write_imatrix_dat(zdat, tn, zero, NC, 1.0f);
            assert(quantize_set_imatrix(zdat));
            assert(quantize_gguf(imx_in, z, type, NULL) == 0);
            unsigned char *bz = slurp_tensor(z, tn, &n3);
            assert(n3 == nr && !memcmp(bz, br, nr));
            // an entry that does not fit the tensor
            write_imatrix_dat(bad, tn, imx, NC / 2, 1.0f);
            assert(quantize_set_imatrix(bad));
            assert(quantize_gguf(imx_in, bo, type, NULL) != 0);
            free(b1); free(b2); free(b3); free(br); free(bz);
            printf("ok: --imatrix %s: weighted error %.4g -> %.4g, power-of-two scale "
                   "and GGUF/dat agree, no-data rows unweighted, misfit refused\n",
                   q ? "q4_0" : "q3_k", er, ew);
        }

        // R4.53: reader value-level check (.dat vs GGUF up to a non-power-of-two
        // factor) AND 256x256 fixture asserting x4 (power-of-two) byte equality
        // while reporting x7 byte diffs without asserting them (whether a
        // near-tie flips depends on float summation order / FMA contraction).
        {
            enum { NT_NR = 256 };
            static float ntx[NC * NT_NR], ntimx[NC], nts2[NC];
            uint32_t st2 = 12345u;
            for (int i = 0; i < NC * NT_NR; i++) {
                st2 = st2 * 1664525u + 1013904223u;
                ntx[i] = ((float)(st2 >> 8) / 16777216.0f - 0.5f) * (i % 7 == 0 ? 3.0f : 1.0f);
            }
            for (int c = 0; c < NC; c++)
                ntimx[c] = 0.7f + (float)((c * 13 + 5) % 19) * 0.37f;

            const char *nt_in = "q_imx_nt_in.gguf", *nt_d1 = "q_imx_nt1.dat",
                       *nt_d4 = "q_imx_nt4.dat", *nt_d7 = "q_imx_nt7.dat",
                       *nt_gg = "q_imx_nt.gguf", *nt_o1 = "q_imx_nt_o1.gguf",
                       *nt_o4 = "q_imx_nt_o4.gguf", *nt_o7 = "q_imx_nt_o7.gguf";
            tdesc ntts[1] = { { tn, {NC, NT_NR}, 2, ntx, NC * NT_NR, T_F32 } };
            write_gguf(nt_in, ntts, 1, 0);
            write_imatrix_dat(nt_d1, tn, ntimx, NC, 1.0f);
            write_imatrix_dat(nt_d4, tn, ntimx, NC, 4.0f);
            write_imatrix_dat(nt_d7, tn, ntimx, NC, 7.0f);
            for (int c = 0; c < NC; c++) nts2[c] = 3.0f * ntimx[c];
            cnt[0] = 3.0f;
            tdesc ntits[2] = {
                { "blk.0.attn_q.weight.in_sum2", {NC, 1}, 2, nts2, NC, T_F32 },
                { "blk.0.attn_q.weight.counts", {1, 1}, 2, cnt, 1, T_F32 },
            };
            write_gguf(nt_gg, ntits, 2, 0);

            // Reader value check: .dat (x1, x4, x7) and GGUF (3*w / 3) return
            // the same matrix up to the scale factor.
            int64_t npr = 0, nmat = 0;
            float v_dat1[NC], v_dat7[NC];
            assert(quantize_set_imatrix(nt_d1));
            const float *p = quantize_imatrix_entry(tn, &npr, &nmat);
            assert(p && npr == NC && nmat == 1);
            memcpy(v_dat1, p, sizeof v_dat1);
            assert(quantize_set_imatrix(nt_d7));
            p = quantize_imatrix_entry(tn, &npr, &nmat);
            assert(p && npr == NC && nmat == 1);
            memcpy(v_dat7, p, sizeof v_dat7);
            assert(quantize_set_imatrix(nt_gg));
            p = quantize_imatrix_entry(tn, &npr, &nmat);
            assert(p && npr == NC && nmat == 1);
            for (int c = 0; c < NC; c++) {
                assert(v_dat1[c] == ntimx[c]);
                assert(v_dat7[c] == 7.0f * ntimx[c]);
                assert(fabsf(p[c] - v_dat1[c]) <= 1e-6f * fabsf(v_dat1[c]));
            }

            // Byte check: x4 (power of two) must give 0 differing bytes in any
            // IEEE-754 arithmetic; x7 byte diffs are reported, not asserted.
            const int nt_types[] = { T_Q4_0, T_Q4_K, T_IQ4_NL, T_IQ3_XXS };
            const char *nt_names[] = { "q4_0", "q4_k", "iq4_nl", "iq3_xxs" };
            size_t nt_diff7[4] = { 0, 0, 0, 0 };
            for (size_t k = 0; k < sizeof nt_types / sizeof *nt_types; k++) {
                assert(quantize_set_imatrix(nt_d1));
                assert(quantize_gguf(nt_in, nt_o1, nt_types[k], NULL) == 0);
                assert(quantize_set_imatrix(nt_d4));
                assert(quantize_gguf(nt_in, nt_o4, nt_types[k], NULL) == 0);
                assert(quantize_set_imatrix(nt_d7));
                assert(quantize_gguf(nt_in, nt_o7, nt_types[k], NULL) == 0);
                size_t l1, l4, l7;
                unsigned char *m1 = slurp_tensor(nt_o1, tn, &l1);
                unsigned char *m4 = slurp_tensor(nt_o4, tn, &l4);
                unsigned char *m7 = slurp_tensor(nt_o7, tn, &l7);
                assert(l1 == l4 && l1 == l7);
                assert(memcmp(m1, m4, l1) == 0);
                size_t d7 = 0;
                for (size_t i = 0; i < l1; i++)
                    if (m1[i] != m7[i]) d7++;
                nt_diff7[k] = d7;
                free(m1); free(m4); free(m7);
            }
            const char *nt_rm[] = { nt_in, nt_d1, nt_d4, nt_d7, nt_gg, nt_o1, nt_o4, nt_o7 };
            for (size_t i = 0; i < sizeof nt_rm / sizeof *nt_rm; i++) remove(nt_rm[i]);
            printf("ok: R4.53 imatrix readers match up to factor; x4 is byte-identical "
                   "(x7 differing bytes reported: %s=%lu %s=%lu %s=%lu %s=%lu)\n",
                   nt_names[0], (unsigned long)nt_diff7[0],
                   nt_names[1], (unsigned long)nt_diff7[1],
                   nt_names[2], (unsigned long)nt_diff7[2],
                   nt_names[3], (unsigned long)nt_diff7[3]);
        }
        assert(quantize_set_imatrix(NULL));
        const char *rm[] = { imx_in, ref, w1, w2, w3, z, dat, dat4, gg, zdat, bad, bo };
        for (size_t i = 0; i < sizeof(rm) / sizeof(rm[0]); i++) remove(rm[i]);
    }

    // A type plan naming a K-quant for a row the K-quant cannot describe.
    // should_quantize only demands ne[0] % 32 == 0, but Q3_K's super-block is
    // 256 wide: a 288-wide row has no whole number of Q3_K blocks, so the
    // writer would emit one block (256 values, 32 dropped) under a header that
    // still says 288 -- and gguf.c rejects ne[0] % block_size != 0 at load, so
    // the requant "succeeds" and produces a file nothing can open. Such a
    // tensor takes the 32-block fallback of the nearest bit budget (Q4_0 for
    // Q3_K) instead of keeping its own type: a Q4_K_M of a model with
    // 5760-wide rows used to come out two-thirds BF16 (2026-09-23).
    {
        const char *win = "q_width_in.gguf", *wout = "q_width_out.gguf";
        const char *plan = "q_width_plan.json";
        enum { W_N = 288 };                 // 9 * 32, not a multiple of 256
        static float wide[W_N], narrow[256];
        for (int i = 0; i < W_N; i++) wide[i] = 0.25f * (float)((i % 8) - 4);
        for (int i = 0; i < 256; i++) narrow[i] = 0.25f * (float)((i % 8) - 4);
        tdesc wts[2] = {
            { "blk.0.ffn_down_exps.weight", {W_N, 1}, 2, wide, W_N, T_F32 },
            { "blk.1.ffn_down_exps.weight", {256, 1}, 2, narrow, 256, T_F32 },
        };
        write_gguf(win, wts, 2, 0);
        FILE *pf = fopen(plan, "wb");
        assert(pf);
        const char plan_json[] =
            "{\"default\":\"keep\",\"rules\":[{\"match\":\"_exps.weight\",\"type\":\"q3_k\"}]}";
        assert(fwrite(plan_json, 1, sizeof(plan_json) - 1, pf) == sizeof(plan_json) - 1);
        fclose(pf);
        assert(quantize_gguf_plan(win, wout, T_KEEP, NULL, plan, NULL) == 0);
        gguf_file g;
        assert(gguf_open(&g, wout));        // the whole point: it must load
        gguf_tensor *w288 = gguf_find_tensor(&g, "blk.0.ffn_down_exps.weight");
        gguf_tensor *w256 = gguf_find_tensor(&g, "blk.1.ffn_down_exps.weight");
        assert(w288 && w288->type == T_Q4_0);   // the 32-block fallback, 9 whole blocks
        assert(w288->ne[0] == W_N);
        assert(w256 && w256->type == T_Q3_K);   // the representable row still converts
        gguf_close(&g);
        remove(win); remove(wout); remove(plan);
        printf("ok: a row too narrow for the plan's block takes the 32-block fallback\n");
    }

    // The MoE router decides WHICH expert runs. Quantizing it turns a small
    // weight error into a swapped FFN, and it is the one weight matrix whose
    // cost of staying exact is negligible -- which is why every reference MoE
    // GGUF ships ffn_gate_inp.weight at F32 beside 4-bit experts. A whole-file
    // --quant must leave it alone; the experts beside it must still convert.
    {
        const char *rin = "q_router_in.gguf", *rout = "q_router_out.gguf";
        enum { R_EMB = 32, R_EXP = 4, R_FF = 64 };
        static float router[R_EMB * R_EXP], shexp[R_EMB], experts[R_EMB * R_FF * R_EXP];
        for (int i = 0; i < R_EMB * R_EXP; i++) router[i] = ramp((uint64_t)i);
        for (int i = 0; i < R_EMB; i++) shexp[i] = ramp((uint64_t)i + 7);
        for (int i = 0; i < R_EMB * R_FF * R_EXP; i++) experts[i] = ramp((uint64_t)i);
        tdesc rts[3] = {
            { "blk.0.ffn_gate_inp.weight",       {R_EMB, R_EXP}, 2, router,
              R_EMB * R_EXP, T_F32 },
            { "blk.0.ffn_gate_inp_shexp.weight", {R_EMB, 1},     2, shexp, R_EMB, T_F32 },
            { "blk.0.ffn_gate_exps.weight",      {R_EMB, R_FF * R_EXP}, 2, experts,
              R_EMB * R_FF * R_EXP, T_F32 },
        };
        write_gguf(rin, rts, 3, 0);
        assert(quantize_gguf(rin, rout, T_Q4_0, NULL) == 0);
        gguf_file g;
        assert(gguf_open(&g, rout));
        gguf_tensor *r = gguf_find_tensor(&g, "blk.0.ffn_gate_inp.weight");
        gguf_tensor *s = gguf_find_tensor(&g, "blk.0.ffn_gate_inp_shexp.weight");
        gguf_tensor *e = gguf_find_tensor(&g, "blk.0.ffn_gate_exps.weight");
        assert(r && r->type == T_F32 && memcmp(r->data, router, sizeof(router)) == 0);
        assert(s && s->type == T_F32 && memcmp(s->data, shexp, sizeof(shexp)) == 0);
        assert(e && e->type == T_Q4_0);
        gguf_close(&g);
        remove(rin); remove(rout);
        printf("ok: the MoE router survives a q4_0 requant untouched\n");
    }

    // "keep" in a --type-plan is documented (quants.h) as "leave this tensor
    // exactly as it is". It did that only for tensors should_quantize accepts;
    // everything else fell through to the whole-file rule that pushes a
    // non-f16 tensor to F32, so a bf16 norm under {"default":"keep"} came out
    // F32 -- a converted, grown tensor in a plan that converts nothing.
    {
        const char *kin = "q_keeptype_in.gguf", *kout = "q_keeptype_out.gguf";
        const char *plan = "q_keeptype_plan.json";
        static float norm[8], wgt[64 * 4];
        for (int i = 0; i < 8; i++) norm[i] = 0.5f + (float)i;
        for (int i = 0; i < 64 * 4; i++) wgt[i] = ramp((uint64_t)i);
        tdesc kts[2] = {
            { "output_norm.weight",  {8, 1},   1, norm, 8, T_BF16 },
            { "blk.0.attn_q.weight", {64, 4},  2, wgt, 64 * 4, T_BF16 },
        };
        write_gguf(kin, kts, 2, 0);
        FILE *pf = fopen(plan, "wb");
        assert(pf);
        const char plan_json[] = "{\"default\":\"keep\"}";
        assert(fwrite(plan_json, 1, sizeof(plan_json) - 1, pf) == sizeof(plan_json) - 1);
        fclose(pf);
        assert(quantize_gguf_plan(kin, kout, T_KEEP, NULL, plan, NULL) == 0);
        gguf_file g;
        assert(gguf_open(&g, kout));
        gguf_tensor *n1 = gguf_find_tensor(&g, "output_norm.weight");
        gguf_tensor *w1 = gguf_find_tensor(&g, "blk.0.attn_q.weight");
        assert(n1 && n1->type == T_BF16 && n1->nbytes == 8 * 2);
        assert(w1 && w1->type == T_BF16);
        gguf_close(&g);
        remove(kin); remove(kout); remove(plan);
        printf("ok: a type plan's \"keep\" keeps a type this tool cannot write\n");
    }

    // Q4_K / Q6_K writers, and R4.33's Q5_K, Q5_1 and IQ4_NL: round-trip
    // through the production dq_ readers within each type's grid
    // resolution, and byte-deterministic across runs. A layout disagreement
    // with quants.c cannot pass the error bound; a nondeterministic search
    // cannot pass the byte compare. The values span [-0.48, 0.49]: Q5_K's and
    // Q5_1's 31 steps put half a step near 0.016, and IQ4_NL's widest gap (104
    // to 127 of 127) is half 0.044 at that scale.
    {
        const char *kin = "q_kq_in.gguf", *k1 = "q_kq1.gguf", *k2 = "q_kq2.gguf";
        enum { K_N = 256, K_ROWS = 4 };
        static float kw[K_N * K_ROWS], kn[8];
        for (int i = 0; i < K_N * K_ROWS; i++)
            kw[i] = 0.01f * (float)((i * 7 % 96) - 48) + 0.003f * (float)(i % 5);
        for (int i = 0; i < 8; i++) kn[i] = 1.0f;
        tdesc kts[2] = {
            { "output_norm.weight",  {8, 1},        1, kn, 8, T_F32 },
            { "blk.0.attn_q.weight", {K_N, K_ROWS}, 2, kw, K_N * K_ROWS, T_F32 },
        };
        write_gguf(kin, kts, 2, 0);
        const struct { int t; float bound; } KQ[] = {
            { T_Q4_K, 0.04f }, { T_Q6_K, 0.02f },
            { T_Q5_K, 0.025f }, { T_Q5_1, 0.025f }, { T_IQ4_NL, 0.05f },
        };
        for (size_t k = 0; k < sizeof(KQ) / sizeof(*KQ); k++) {
            assert(quantize_gguf(kin, k1, KQ[k].t, NULL) == 0);
            assert(quantize_gguf(kin, k2, KQ[k].t, NULL) == 0);
            assert(files_equal(k1, k2));
            gguf_file g;
            assert(gguf_open(&g, k1));
            gguf_tensor *q = gguf_find_tensor(&g, "blk.0.attn_q.weight");
            assert(q && (int)q->type == KQ[k].t);
            size_t rs = ggml_row_size(q->type, K_N);
            for (int r = 0; r < K_ROWS; r++) {
                float row[K_N];
                dequant_row(q->type, (const uint8_t *)q->data + (size_t)r * rs,
                            row, K_N);
                for (int c = 0; c < K_N; c++) {
                    float want = kw[r * K_N + c];
                    if (fabsf(row[c] - want) > KQ[k].bound) {
                        fprintf(stderr, "%s round-trip: row %d col %d got %f "
                                "want %f\n", ggml_type_name(KQ[k].t), r, c,
                                row[c], want);
                        abort();
                    }
                }
            }
            gguf_close(&g);
        }
        remove(kin); remove(k1); remove(k2);
        printf("ok: q4_k/q6_k/q5_k/q5_1/iq4_nl round-trip within grid "
               "resolution, deterministically\n");
    }

    // --merge-lora: fold scale*B·A into the base weights through the writer.
    // On an F32 base the merged floats are asserted BYTE-EXACTLY against the
    // documented fmaf chain; untouched tensors copy verbatim; a zero adapter
    // yields the identical file a keep-type requant yields; hostile adapters
    // (wrong shape, half a pair, unhooked projection, wrong arch) refuse.
    {
        const char *base = "q_mrg_base.gguf", *ad = "q_mrg_ad.gguf";
        const char *out1 = "q_mrg1.gguf", *out2 = "q_mrg2.gguf";
        enum { M_IN = 64, M_OUT = 32, M_R = 2 };
        const float alpha = 4.0f;             // scale = alpha/r = 2.0
        static float mw[M_IN * M_OUT], mg[M_IN * 16], mn[8];
        static float ma[M_R * M_IN], ma3[2 * M_R * M_IN];
        static float mb[M_OUT * M_R], mz[M_OUT * M_R];
        for (int i = 0; i < M_IN * M_OUT; i++) mw[i] = ramp((uint64_t)i);
        for (int i = 0; i < M_IN * 16; i++) mg[i] = ramp((uint64_t)i + 3);
        for (int i = 0; i < 8; i++) mn[i] = 1.0f;
        for (int k = 0; k < M_R; k++)
            for (int i = 0; i < M_IN; i++)
                ma[k * M_IN + i] = 0.001f * (float)(i + 17 * k);
        for (size_t i = 0; i < sizeof(ma3) / sizeof(*ma3); i++)
            ma3[i] = ma[i % (M_R * M_IN)];
        for (int j = 0; j < M_OUT; j++)
            for (int k = 0; k < M_R; k++)
                mb[j * M_R + k] = 0.01f * (float)((j % 5) - 2) +
                                  0.005f * (float)k;
        memset(mz, 0, sizeof(mz));
        tdesc bts[3] = {
            { "output_norm.weight",    {8, 1},         1, mn, 8, T_F32 },
            { "blk.0.attn_q.weight",   {M_IN, M_OUT},  2, mw, M_IN * M_OUT, T_F32 },
            { "blk.0.ffn_gate.weight", {M_IN, 16},     2, mg, M_IN * 16, T_F32 },
        };
        write_gguf(base, bts, 3, 0);
        adesc ats[2] = {
            { "blk.0.attn_q.weight.lora_a", {M_IN, M_R},  ma, 2 },
            { "blk.0.attn_q.weight.lora_b", {M_R, M_OUT}, mb, 2 },
        };
        write_adapter(ad, alpha, NULL, ats, 2, T_F32);
        assert(merge_lora_gguf(base, ad, 1.0f, out1, T_KEEP, -1.0f, NULL) == 0);
        assert(merge_lora_gguf(base, ad, 1.0f, out2, T_KEEP, -1.0f, NULL) == 0);
        assert(files_equal(out1, out2));      // byte-deterministic
        gguf_file g;
        assert(gguf_open(&g, out1));
        gguf_tensor *q = gguf_find_tensor(&g, "blk.0.attn_q.weight");
        gguf_tensor *fg = gguf_find_tensor(&g, "blk.0.ffn_gate.weight");
        assert(q && q->type == T_F32);
        assert(fg && fg->type == T_F32 && memcmp(fg->data, mg, sizeof(mg)) == 0);
        const float *got = (const float *)q->data;
        for (int j = 0; j < M_OUT; j++)
            for (int i = 0; i < M_IN; i++) {
                float acc = 0.0f;
                for (int k = 0; k < M_R; k++)
                    acc = fmaf(mb[j * M_R + k], ma[k * M_IN + i], acc);
                float want = fmaf(alpha / (float)M_R, acc, mw[j * M_IN + i]);
                assert(memcmp(&got[j * M_IN + i], &want, 4) == 0);
            }
        gguf_close(&g);
        // zero delta: the merge is byte-identical to a keep-type requant —
        // untouched weights are copied, not churned through dequant/requant
        const char *keep = "q_mrg_keep.gguf", *zad = "q_mrg_zad.gguf";
        const char *zout = "q_mrg_zout.gguf";
        adesc zts[2] = {
            { "blk.0.attn_q.weight.lora_a", {M_IN, M_R},  ma, 2 },
            { "blk.0.attn_q.weight.lora_b", {M_R, M_OUT}, mz, 2 },
        };
        write_adapter(zad, alpha, NULL, zts, 2, T_F32);
        assert(quantize_gguf(base, keep, T_KEEP, NULL) == 0);
        assert(merge_lora_gguf(base, zad, 1.0f, zout, T_KEEP, -1.0f, NULL) == 0);
        assert(files_equal(zout, keep));
        // merging into a quantized base: the delta rides the dequant->
        // requant path; the merged row decodes to base row + delta within
        // the type's grid resolution
        const char *q8b = "q_mrg_q8.gguf", *q8m = "q_mrg_q8m.gguf";
        assert(quantize_gguf(base, q8b, T_Q8_0, NULL) == 0);
        assert(merge_lora_gguf(q8b, ad, 1.0f, q8m, T_KEEP, -1.0f, NULL) == 0);
        {
            gguf_file gb, gm;
            assert(gguf_open(&gb, q8b) && gguf_open(&gm, q8m));
            gguf_tensor *tb = gguf_find_tensor(&gb, "blk.0.attn_q.weight");
            gguf_tensor *tm = gguf_find_tensor(&gm, "blk.0.attn_q.weight");
            assert(tb && tm && tm->type == T_Q8_0);
            size_t rs = ggml_row_size(T_Q8_0, M_IN);
            for (int j = 0; j < M_OUT; j++) {
                float rb[M_IN], rm[M_IN];
                dequant_row(T_Q8_0, (const uint8_t *)tb->data + (size_t)j * rs,
                            rb, M_IN);
                dequant_row(T_Q8_0, (const uint8_t *)tm->data + (size_t)j * rs,
                            rm, M_IN);
                for (int i = 0; i < M_IN; i++) {
                    float acc = 0.0f;
                    for (int k = 0; k < M_R; k++)
                        acc = fmaf(mb[j * M_R + k], ma[k * M_IN + i], acc);
                    float want = fmaf(alpha / (float)M_R, acc, rb[i]);
                    assert(fabsf(rm[i] - want) < 0.01f);
                }
            }
            gguf_close(&gb); gguf_close(&gm);
        }
        // an F16 adapter (the llama.cpp-converter format) merges too, and
        // lands within half-precision rounding of the F32 merge
        {
            const char *fad = "q_mrg_f16ad.gguf", *fout = "q_mrg_f16.gguf";
            write_adapter(fad, alpha, NULL, ats, 2, T_F16);
            assert(merge_lora_gguf(base, fad, 1.0f, fout, T_KEEP, -1.0f, NULL) == 0);
            gguf_file gf;
            assert(gguf_open(&gf, fout));
            gguf_tensor *qf = gguf_find_tensor(&gf, "blk.0.attn_q.weight");
            assert(qf && qf->type == T_F32);
            const float *gotf = (const float *)qf->data;
            for (int j = 0; j < M_OUT; j++)
                for (int i = 0; i < M_IN; i++) {
                    float acc = 0.0f;
                    for (int k = 0; k < M_R; k++)
                        acc = fmaf(mb[j * M_R + k], ma[k * M_IN + i], acc);
                    float want = fmaf(alpha / (float)M_R, acc,
                                      mw[j * M_IN + i]);
                    assert(fabsf(gotf[j * M_IN + i] - want) < 1e-3f);
                }
            gguf_close(&gf);
            remove(fad); remove(fout);
        }
        // What the output grid kept of the delta (2026-10-09). An exact
        // output type keeps all of it: F32 stores base + delta as computed,
        // so the merged-minus-base-alone difference IS the delta and the
        // projection is exactly 1.
        {
            merge_survival sv;
            assert(merge_lora_gguf(base, ad, 1.0f, out1, T_KEEP, 0.5f, &sv) == 0);
            assert(sv.ret_den > 0 && sv.ret_num == sv.ret_den);
            assert(sv.bytes == (uint64_t)M_OUT * M_IN * sizeof(float));
            // A Q4_0 requant of Q4_0 codes is the identity (each block's
            // extreme decodes to -8d and gives the same d back), so a delta
            // far under half a step and under the fp16 scale's resolution
            // leaves every byte where the base alone puts it: nothing kept.
            const char *q4b = "q_mrg_q4.gguf", *q4m = "q_mrg_q4m.gguf";
            assert(quantize_gguf(base, q4b, T_Q4_0, NULL) == 0);
            assert(merge_lora_gguf(q4b, ad, 1e-6f, q4m, T_KEEP, -1.0f, &sv) == 0);
            assert(sv.bytes > 0 && sv.bytes_changed == 0);
            assert(sv.ret_den > 0 && sv.ret_num == 0.0);
            // under a floor that merge is refused: the existing destination
            // stays byte-for-byte, and no partial file is left behind
            FILE *fp = fopen(q4m, "wb");
            assert(fp && fputs("previous model", fp) >= 0 && fclose(fp) == 0);
            assert(merge_lora_gguf(q4b, ad, 1e-6f, q4m, T_KEEP, 0.5f, &sv) != 0);
            char got_text[32] = {0};
            fp = fopen(q4m, "rb");
            assert(fp && fread(got_text, 1, sizeof(got_text) - 1, fp) == 14);
            fclose(fp);
            assert(!strcmp(got_text, "previous model"));
            assert(!has_partial_for("q_mrg_q4m.gguf"));
            // the override (a negative floor) writes it anyway
            assert(merge_lora_gguf(q4b, ad, 1e-6f, q4m, T_KEEP, -1.0f, NULL) == 0);
            gguf_file gq;
            assert(gguf_open(&gq, q4m));
            gguf_close(&gq);
            remove(q4b); remove(q4m);
        }
        // hostile adapters refuse the whole merge
        const char *hout = "q_mrg_h.gguf";
        adesc half[1] = {
            { "blk.0.attn_q.weight.lora_a", {M_IN, M_R}, ma, 2 },
        };
        write_adapter(ad, alpha, NULL, half, 1, T_F32);
        assert(merge_lora_gguf(base, ad, 1.0f, hout, T_KEEP, -1.0f, NULL) != 0);
        adesc badshape[2] = {
            { "blk.0.attn_q.weight.lora_a", {32, M_R},  ma, 2 },
            { "blk.0.attn_q.weight.lora_b", {M_R, M_OUT}, mb, 2 },
        };
        write_adapter(ad, alpha, NULL, badshape, 2, T_F32);
        assert(merge_lora_gguf(base, ad, 1.0f, hout, T_KEEP, -1.0f, NULL) != 0);
        adesc extradim[2] = {
            { "blk.0.attn_q.weight.lora_a", {M_IN, M_R, 2}, ma3, 3 },
            { "blk.0.attn_q.weight.lora_b", {M_R, M_OUT}, mb, 2 },
        };
        write_adapter(ad, alpha, NULL, extradim, 2, T_F32);
        assert(merge_lora_gguf(base, ad, 1.0f, hout, T_KEEP, -1.0f, NULL) != 0);
        adesc unhooked[2] = {
            { "blk.0.attn_qkv.weight.lora_a", {M_IN, M_R},  ma, 2 },
            { "blk.0.attn_qkv.weight.lora_b", {M_R, M_OUT}, mb, 2 },
        };
        write_adapter(ad, alpha, NULL, unhooked, 2, T_F32);
        assert(merge_lora_gguf(base, ad, 1.0f, hout, T_KEEP, -1.0f, NULL) != 0);
        write_adapter(ad, alpha, "llama", ats, 2, T_F32);   // base carries no arch
        assert(merge_lora_gguf(base, ad, 1.0f, hout, T_KEEP, -1.0f, NULL) != 0);
        assert(!exists(hout));                       // nothing was installed
        remove(base); remove(ad); remove(out1); remove(out2);
        remove(keep); remove(zad); remove(zout); remove(q8b); remove(q8m);
        printf("ok: --merge-lora folds the exact fmaf chain, copies "
               "untouched tensors verbatim, and refuses hostile adapters\n");
    }

    // RNR-015: in-place requant must not truncate its own input
    const char *inplace = "q_inplace.gguf";
    cp(in, inplace);
    assert(quantize_gguf(inplace, inplace, T_Q8_0, NULL) == 0);
    check_valid_q8(inplace);
    printf("ok: in-place requant preserved and converted the model\n");

    // RNR-015: a failing requant must not destroy an existing destination
    const char *dest = "q_keep.gguf";
    const char sentinel[] = "DO NOT DESTROY THIS FILE";
    FILE *df = fopen(dest, "wb"); assert(df);
    assert(fwrite(sentinel, 1, sizeof(sentinel), df) == sizeof(sentinel));
    fclose(df);
    const char *bad = "q_bad.gguf";
    make_fixture(bad, 1);                          // unsupported tensor type
    assert(quantize_gguf(bad, dest, T_Q8_0, NULL) != 0); // must reject
    check_bytes(dest, sentinel, sizeof(sentinel));
    printf("ok: failed requant left the destination untouched\n");

    // A type plan is parsed before the input GGUF is opened. If that open
    // fails, the already-owned rules must still be released (ASan/LSan gate).
    const char *missing_plan = "q_missing_plan.json";
    FILE *mpf = fopen(missing_plan, "wb"); assert(mpf);
    const char missing_plan_json[] =
        "{\"default\":\"keep\",\"rules\":[{\"match\":\"weight\",\"type\":\"q8_0\"}]}";
    assert(fwrite(missing_plan_json, 1, sizeof(missing_plan_json) - 1, mpf) ==
           sizeof(missing_plan_json) - 1);
    fclose(mpf);
    assert(quantize_gguf_plan("q_does_not_exist.gguf", dest, T_KEEP, NULL,
                              missing_plan, NULL) != 0);
    remove(missing_plan);
    printf("ok: a missing input releases its parsed type plan\n");

    // RNR-015 on the late install path: the temp file is complete, and only
    // replacing the destination fails. This is the Windows destroy-destination
    // window in a platform-independent smoke.
    FILE *late = fopen(dest, "wb"); assert(late);
    assert(fwrite(sentinel, 1, sizeof(sentinel), late) == sizeof(sentinel));
    fclose(late);
    env_set("RUNNER_QUANTIZE_INSTALL_FAIL", "1");
    assert(quantize_gguf(in, dest, T_Q8_0, NULL) != 0);
    env_unset("RUNNER_QUANTIZE_INSTALL_FAIL");
    check_bytes(dest, sentinel, sizeof(sentinel));
    assert(has_partial_for("q_keep.gguf"));
    remove_partials_for("q_keep.gguf");
    printf("ok: failed install left the destination untouched and kept partial\n");

    check_mxfp4_dequant();
    check_device_writers();
    check_error_report();
    check_q5_0_imatrix();
    check_ggml_golden();
    check_ggml_weighted_golden();
    check_q4k_near_ties();
    check_q5_1_out_of_range_codes();
    check_width_fallback();
    check_publish_pair_recovery_and_locks();

    remove(in); remove(out); remove(inplace); remove(dest); remove(bad);
    printf("all quantize tests passed\n");
    return 0;
}
