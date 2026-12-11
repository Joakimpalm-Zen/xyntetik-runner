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

// The MoE decode identity gate: every row is compared with the same
// fully-offloaded model decoding alone, not with another batch. This
// is a route-equivalence gate (the existing CUDA/CPU MoE gates anchor
// the solo kernels). Distinct prompt lengths cross the sliding window
// at different times; columns move on each round, including graph replay.
static int moe_identity(const char *path, int ctx, int steps, const char *kv) {
    if (steps < 1 || steps > 256 || ctx < steps + 6 ||
        (strcmp(kv, "f16") && strcmp(kv, "q8") &&
         strcmp(kv, "k8v4") && strcmp(kv, "fp4"))) return 2;
    static model_t m[NS];
    model_t *seqs[NS];
    for (int i = 0; i < NS; i++) {
        model_params p = {0};
        p.gpu_mode = GPU_AUTO;
        p.n_ctx = ctx;
        p.n_batch = 64;
        p.n_seq = NS;
        p.kv_q8 = !strcmp(kv, "q8");
        p.kv_split = !strcmp(kv, "k8v4");
        p.kv_fp4 = !strcmp(kv, "fp4");
        if (!model_load(&m[i], path, &p) || !m[i].gpu ||
            m[i].gpu_layers != m[i].n_layer || m[i].n_expert <= 0 ||
            m[i].n_ctx != ctx || m[i].n_batch != 64 ||
            strcmp(model_kv_name(&m[i]), kv)) {
            fprintf(stderr, "MoE identity requires fully offloaded sparse slots\n");
            return 1;
        }
        seqs[i] = &m[i];
    }
    int nv = m[0].n_vocab;
    size_t row_bytes = sizeof(float) * (size_t)nv;
    float *ref = malloc(row_bytes * (size_t)steps * NS);
    if (!ref) return 1;
    model_batch *mb = model_batch_create(seqs, NS);
    ck(mb && model_batch_engaged(mb), "MoE microbatch engages");
    if (g_fail) {
        if (mb) fprintf(stderr, "decline: %s\n", model_batch_decline_reason(mb));
        goto done;
    }
    if (!prefill(m, nv)) { g_fail = 1; goto done; }
    int32_t first[NS], next[NS];
    for (int i = 0; i < NS; i++) first[i] = next[i] = (i * 5 + 3) % nv;
    // Store the actual logits, not only sampled tokens or a hash.
    // The real 256-step gate needs host memory, never extra device scratch.
    for (int i = 0; i < NS; i++)
        for (int t = 0; t < steps; t++) {
            float *lg = model_forward(&m[i], next[i], PLEN[i] + t);
            if (!lg || !m[i].gpu) { g_fail = 1; goto done; }
            memcpy(ref + ((size_t)t * NS + i) * nv, lg, row_bytes);
            int best = 0;
            for (int j = 1; j < nv; j++) if (lg[j] > lg[best]) best = j;
            next[i] = best;
        }
    unsigned long grouped_before = gpu_moe_twin_tiles();
    const int widths[] = {1, 2, 4, 6, 7, 8};
    // The large real-file gate compares all 8 sequences for 256 steps;
    // the synthetic runs also hold every narrower width to that contract.
    size_t wi0 = steps == 256 ? 5 : 0;
    for (size_t wi = wi0; wi < sizeof widths / sizeof widths[0]; wi++) {
        int w = widths[wi];
        if (!prefill(m, nv)) { g_fail = 1; break; }
        memcpy(next, first, sizeof next);
        for (int t = 0; t < steps; t++) {
            int idx[NS], pos[NS];
            int32_t tok[NS];
            float *out[NS] = { NULL };
            for (int c = 0; c < w; c++) {
                idx[c] = (c + t) % w;
                pos[c] = PLEN[idx[c]] + t;
                tok[c] = next[idx[c]];
            }
            if (!model_batch_decode(mb, idx, tok, pos, w, out)) { g_fail = 1; break; }
            unsigned long long nstep, nseq, solo;
            model_batch_last_counts(mb, &nstep, &nseq, &solo);
            if (nstep != (w > 1 ? 1u : 0u) ||
                nseq != (w > 1 ? (unsigned long long)w : 0u) ||
                solo != (w == 1 ? 1u : 0u)) {
                fprintf(stderr, "width %d step %d: batch/sequence/solo = %llu/%llu/%llu\n",
                        w, t, nstep, nseq, solo);
                g_fail = 1; break;
            }
            for (int c = 0; c < w; c++) {
                int i = idx[c];
                const float *want = ref + ((size_t)t * NS + i) * nv;
                if (!out[c] || memcmp(want, out[c], row_bytes)) {
                    int j = 0;
                    while (out[c] && j < nv &&
                           !memcmp(want + j, out[c] + j, sizeof(float))) j++;
                    fprintf(stderr, "MoE differs: width %d step %d slot %d logit %d\n",
                            w, t, i, j);
                    g_fail = 1; break;
                }
                int best = 0;
                for (int j = 1; j < nv; j++) if (out[c][j] > out[c][best]) best = j;
                next[i] = best;
            }
            if (g_fail) break;
        }
        fprintf(stderr, "MoE width %d, %d decode steps: %s\n",
                w, steps, g_fail ? "FAIL" : "all logits and greedy tokens identical");
        if (g_fail) break;
    }
    if (!g_fail && steps != 256) {
        const char *twin = getenv("RUNNER_MOE_TWIN");
        bool grouped = (twin && *twin ? strcmp(twin, "0") != 0 :
                         m[0].moe_gemma || !strcmp(m[0].arch, "gpt-oss")) &&
                       NS * m[0].n_expert_used >= 4 * m[0].n_expert;
        for (int l = 0; l < m[0].n_layer; l++) {
            const layer_t *ly = &m[0].layers[l];
            if (!ly->is_moe) continue;
            const gguf_tensor *weights[] = {
                ly->moe_gemma ? ly->ffn_gate_up_exps : ly->ffn_gate_exps,
                ly->moe_gemma ? NULL : ly->ffn_up_exps, ly->ffn_down_exps,
            };
            for (size_t k = 0; k < sizeof(weights)/sizeof(*weights); k++) {
                if (!weights[k]) continue;
                int type = weights[k]->type;
                grouped &= type == T_Q4_0 || type == T_Q8_0 ||
                           type == T_Q4_K || type == T_Q5_K || type == T_Q6_K ||
                           type == T_MXFP4;
            }
        }
        ck((gpu_moe_twin_tiles() > grouped_before) == grouped,
           "quantized high-reuse fixtures exercise grouped experts; other runs use indirect slots");
    }
done:
    model_batch_free(mb);
    free(ref);
    for (int i = 0; i < NS; i++) model_free(&m[i]);
    return g_fail;
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc < 3) { fprintf(stderr, "usage: test-batch-columns-cuda FILE CTX [ADAPTER [decline] | moe STEPS [f16|q8|k8v4|fp4]]\n"); return 2; }
    const char *path = argv[1];
    int ctx = atoi(argv[2]);
    if ((argc == 5 || argc == 6) && !strcmp(argv[3], "moe"))
        return moe_identity(path, ctx, atoi(argv[4]), argc == 6 ? argv[5] : "f16");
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
