// A microbatch column's place moves no bits on the device (R4.40.3).
//
// gpu_batch_decode orders a step's columns by LongRoPE factor set so that each
// set's columns rotate in one launch. That moves sequences to other columns of
// every batched matrix product, not only of the rope, so this gate checks the
// premise the ordering rests on: on a batch whose columns are all on one set,
// RUNNER_TEST_BATCH_REVERSE=1 reverses the column order, and every sequence
// must decode the same bits as in the caller's order, at widths 2 to 8.
//
//   test-batch-columns-cuda FILE CTX   (make test-cuda-batch-columns)
//
// Anti-vacuity: the batch must engage on the device, and the reversed run,
// on the same batch object, must hand sequence i the logits buffer the plain
// run handed sequence w-1-i (column c's logits live at a fixed place), so a
// seam that reverses nothing fails here instead of passing.
#include "runner.h"
#include "gate_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define env_set(k, v) _putenv_s(k, v)
#define env_unset(k)  _putenv_s(k, "")
#else
#define env_set(k, v) setenv(k, v, 1)
#define env_unset(k)  unsetenv(k)
#endif

enum { NS = 8, STEPS = 5 };   // widths 2 to 8: the exact twins at 5 to 7 and the class kernels at 8
static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        fprintf(stderr, "ok: %s\n", what);
}

static const int32_t PROMPT[NS][6] = { { 5, 9, 12 }, { 7, 3, 20, 11, 6 }, { 4, 4, 8, 15 }, { 2, 30, 17, 9, 1, 13 },
                                        { 6, 14, 3, 22 }, { 9, 1, 27, 5, 18, 2 }, { 11, 23 }, { 16, 8, 4, 29, 7 } };
static const int PLEN[NS] = { 3, 5, 4, 6, 4, 6, 2, 5 };

static bool prefill(model_t *m, int nv) {
    for (int i = 0; i < NS; i++) {
        int32_t t[6];
        for (int j = 0; j < PLEN[i]; j++) t[j] = PROMPT[i][j] % nv;
        if (!model_forward_batch(&m[i], t, PLEN[i], 0, true)) return false;   // NULL without logits
    }
    return true;
}

// STEPS steps of a w-wide batch over sequences 0..w-1, fixed tokens; logits
// copied to cap[s][i], the buffers each step returned in ptr[s][i]
static bool run(model_batch *mb, model_t *m, int w, int nv, float *cap, const float **ptr) {
    if (!prefill(m, nv)) return false;
    for (int s = 0; s < STEPS; s++) {
        int idx[NS], pos[NS];
        int32_t tok[NS];
        float *out[NS] = { NULL };
        for (int i = 0; i < w; i++) {
            idx[i] = i; pos[i] = PLEN[i] + s;
            tok[i] = (int32_t)(3 + (s * 7 + i * 5) % (nv - 4));
        }
        if (!model_batch_decode(mb, idx, tok, pos, w, out)) return false;
        for (int i = 0; i < w; i++) {
            if (!out[i]) return false;
            memcpy(cap + ((size_t)s * NS + i) * nv, out[i], sizeof(float) * (size_t)nv);
            ptr[s * NS + i] = out[i];
        }
    }
    return true;
}

// Hold the adapter on every projection to the same identity contract as the
// base kernels. Compare actual decode steps, including the width-one shortcut,
// rather than accepting a batch context that falls back at every step.
static bool lora_walk(model_batch *mb, model_t *m, int w, int nv,
                      float *cap, bool compare, bool batched) {
    if (!prefill(m, nv)) return false;
    int32_t tok[NS];
    for (int i = 0; i < w; i++) tok[i] = (int32_t)(3 + i);
    for (int s = 0; s < STEPS; s++) {
        int idx[NS], pos[NS];
        float *out[NS] = { NULL };
        // Change membership order even when a graph of this width is warm.
        for (int i = 0; i < w; i++) {
            idx[i] = (i + s) % w;
            pos[i] = PLEN[idx[i]] + s;
        }
        int32_t input[NS];
        for (int i = 0; i < w; i++) input[i] = tok[idx[i]];
        if (mb) {
            if (!model_batch_decode(mb, idx, input, pos, w, out)) return false;
            unsigned long long steps, seqs, solo;
            model_batch_last_counts(mb, &steps, &seqs, &solo);
            if (steps != (batched && w > 1 ? 1u : 0u) ||
                seqs != (batched && w > 1 ? (unsigned long long)w : 0u) ||
                solo != (batched && w > 1 ? 0u : (unsigned long long)w)) {
                fprintf(stderr, "unexpected step counts at width %d: %llu/%llu/%llu\n",
                        w, steps, seqs, solo);
                return false;
            }
        } else {
            for (int i = 0; i < w; i++)
                out[i] = model_forward(&m[idx[i]], input[i], pos[i]);
        }
        for (int i = 0; i < w; i++) {
            if (!out[i]) return false;
            float *row = cap + ((size_t)s * NS + idx[i]) * nv;
            if (compare && memcmp(row, out[i], sizeof(float) * (size_t)nv)) {
                fprintf(stderr, "LoRA logits differ at width %d step %d slot %d\n",
                        w, s, idx[i]);
                return false;
            }
            if (!compare) memcpy(row, out[i], sizeof(float) * (size_t)nv);
            int best = 0;
            for (int j = 1; j < nv; j++)
                if (out[i][j] > out[i][best]) best = j;
            tok[idx[i]] = best;
        }
    }
    return true;
}

static int lora_identity(const char *path, int ctx, const char *adapter, bool engage) {
    static model_t m[NS];
    model_t *seqs[NS];
    for (int i = 0; i < NS; i++) {
        model_params p = {0};
        p.gpu_mode = GPU_AUTO;
        p.n_ctx = ctx;
        p.lora_path = adapter;
        p.lora_scale = 1.25f;
        if (!model_load(&m[i], path, &p) || !m[i].gpu || !m[i].lora) {
            fprintf(stderr, "LoRA identity requires fully offloaded adapted slots\n");
            return 1;
        }
        seqs[i] = &m[i];
    }
    int nv = m[0].n_vocab;
    size_t row_bytes = sizeof(float) * (size_t)nv;
    float *ref = malloc(row_bytes * STEPS * NS);
    if (!ref) return 1;
    model_batch *mb = model_batch_create(seqs, NS);
    ck(mb && model_batch_engaged(mb) == engage, "expected LoRA batch admission");
    if (!engage)
        ck(mb && strstr(model_batch_decline_reason(mb), "disabled by RUNNER_BATCH_QWEN35=0"),
           "adapted Qwen3.5 kill switch declines explicitly");
    for (int w = 1; mb && !g_fail && w <= NS; w *= 2) {
        ck(lora_walk(NULL, m, w, nv, ref, false, false), "adapted solo reference");
        ck(lora_walk(mb, m, w, nv, ref, true, engage), "adapted decode exact logits and step counts");
        fprintf(stderr, "LoRA width %d: %s\n", w, g_fail ? "FAIL" : "ok");
    }
    // A one-ULP scale change can share the prefix-cache adapter ID. The
    // batch must compare effective scales exactly, not just that ID.
    if (engage && !g_fail) {
        ck(model_lora_load(&m[1], adapter, nextafterf(1.25f, 2.0f)), "reload with different scale");
        model_batch *mixed = model_batch_create(seqs, NS);
        ck(mixed && !model_batch_engaged(mixed) &&
           strstr(model_batch_decline_reason(mixed), "LoRA"),
           "different LoRA scales decline explicitly");
        model_batch_free(mixed);
        ck(lora_walk(NULL, m, 2, nv, ref, false, false), "mixed-scale solo reference");
        ck(lora_walk(mb, m, 2, nv, ref, true, false), "changed member falls back exactly");
        ck(model_lora_load(&m[1], adapter, 1.25f), "restore member adapter");
    }
    if (engage && !g_fail) {
        // A captured graph names the original adapter device buffers. Even
        // an identical rebind must not replay that old graph.
        model_batch_free(mb);
        mb = model_batch_create(seqs, NS);
        ck(mb && model_batch_engaged(mb), "recreate batch");
        ck(lora_walk(NULL, m, 2, nv, ref, false, false), "solo before lead rebind");
        ck(lora_walk(mb, m, 2, nv, ref, true, true), "warm adapted batch");
        ck(model_lora_load(&m[0], adapter, 1.25f), "rebind lead to identical adapter");
        ck(lora_walk(mb, m, 2, nv, ref, true, false), "lead rebind does not replay stale graph");
        // A fresh unadapted row must differ from the adapted reference.
        model_lora_free(&m[0]);
        ck(prefill(m, nv), "unadapted negative control prefill");
        float *row = model_forward(&m[0], 3, PLEN[0]);
        ck(row && memcmp(row, ref, row_bytes), "adapter changed the logits");
    }
    model_batch_free(mb);
    free(ref);
    for (int i = 0; i < NS; i++) model_free(&m[i]);
    return g_fail;
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc < 3) { fprintf(stderr, "usage: test-batch-columns-cuda FILE CTX [ADAPTER [decline]]\n"); return 2; }
    const char *path = argv[1];
    int ctx = atoi(argv[2]);
    if (argc >= 4) return lora_identity(path, ctx, argv[3], argc != 5 || strcmp(argv[4], "decline"));
    env_unset("RUNNER_TEST_BATCH_REVERSE");
    model_t m[NS];
    for (int i = 0; i < NS; i++) {
        model_params p;
        memset(&p, 0, sizeof p);
        p.gpu_mode = GPU_AUTO;
        p.n_ctx = ctx;
        if (!model_load(&m[i], path, &p)) { fprintf(stderr, "cannot load %s\n", path); return 1; }
        if (!m[i].gpu && gate_no_device("test-cuda-batch-columns")) return 1;
        if (!m[i].gpu) { fprintf(stderr, "test-cuda-batch-columns: skipped (no CUDA device took %s)\n", path); return 1; }
    }
    int nv = m[0].n_vocab;
    float *a = malloc(sizeof(float) * (size_t)STEPS * NS * nv), *r = malloc(sizeof(float) * (size_t)STEPS * NS * nv);
    if (!a || !r) return 1;
    for (int w = 2; w <= NS; w++) {
        model_t *seqs[NS];
        for (int i = 0; i < w; i++) seqs[i] = &m[i];
        model_batch *mb = model_batch_create(seqs, w);
        char what[200];
        snprintf(what, sizeof what, "%s, width %d: the microbatch engages on the device", path, w);
        ck(mb && model_batch_engaged(mb), what);
        const float *pa[STEPS * NS], *pr[STEPS * NS];
        bool ok_a = mb && run(mb, m, w, nv, a, pa);
        env_set("RUNNER_TEST_BATCH_REVERSE", "1");
        bool ok_r = mb && run(mb, m, w, nv, r, pr);
        env_unset("RUNNER_TEST_BATCH_REVERSE");
        int moved = 0, diff = 0;
        for (int s = 0; ok_a && ok_r && s < STEPS; s++)
            for (int i = 0; i < w; i++) {
                moved += pr[s * NS + i] == pa[s * NS + (w - 1 - i)];
                diff += memcmp(a + ((size_t)s * NS + i) * nv, r + ((size_t)s * NS + i) * nv,
                               sizeof(float) * (size_t)nv) != 0;
            }
        fprintf(stderr, "%s, width %d: %d of %d steps' columns reversed, %d of %d sequence steps differ\n",
                path, w, moved, STEPS * w, diff, STEPS * w);
        snprintf(what, sizeof what, "%s, width %d: the reversed run put every sequence in the mirrored column", path, w);
        ck(ok_a && ok_r && moved == STEPS * w, what);
        snprintf(what, sizeof what, "%s, width %d: every sequence decodes the same bits in either column order", path, w);
        ck(ok_a && ok_r && diff == 0, what);
        if (mb) model_batch_free(mb);
    }
    free(a); free(r);
    for (int i = 0; i < NS; i++) model_free(&m[i]);
    return g_fail;
}
