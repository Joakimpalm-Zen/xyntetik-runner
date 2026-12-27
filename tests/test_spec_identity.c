// A speculative verify round's rows are the plain path's bits.
//
// The speculative walk decides every token from the verify rows' logits, so
// it is the plain path only if row r of a verify round (model_forward_verify
// at pos) is BYTE for byte what a solo decode step at pos + r computes after
// the same history. Two instances of one model follow the same token stream:
//
//   V verifies a round of n rows, then rewinds to the round's accepted prefix
//     (pos + a + 1) as the walk does, so the next round overwrites the rows
//     it did not keep; on CUDA its device mirror keeps the rows it already
//     holds (kv_rows) instead of taking the whole prefix from the host again.
//   R decodes the same rows one solo step at a time, and before each round
//     marks its whole cache as written by the host (model_kv_host_wrote), so
//     its device reads the authoritative host rows every round. Since R18.12.2
//     a CUDA prefill on a fully resident dense f32/f16 cache defers its host
//     copy-back, so R's host rows may lag its device: host_wrote(0) says the
//     host HAS WRITTEN every row, so R first brings its device-only rows back
//     (model_kv_sync_host). Without that, R's device re-read rows the deferred
//     copy never returned and the reference, not the verify, was wrong
//     (R18.12.2.1: the 1.24.0 pin's CUDA gate, test.gguf and OLMo's file).
//
// Every row of every round must match. Round widths run 2..16 (the walk's
// widest is SPEC_DRAFT_MAX = 16), acceptance runs from 0 to every draft, and
// the drafted tokens are arbitrary ids: the contract does not depend on them
// being good drafts. A recurrent model rolls its fold back after a round as
// the walk does (spec_fold_sync: the per-row checkpoint, else the round-start
// snapshot and an exact re-fold of the kept rows), and R reloads its fold
// as it stood at the round's start and re-runs the kept rows one solo step
// at a time, so the next round starts both from the fold plain decoding
// would hold. R saves that fold as a blob (model_recurrent_blob_save, the
// prefix cache's copy): the snapshot the walk uses is, on CUDA, a mark on
// the device's pre-forward copy, valid for the one verify forward after it,
// and R runs several forwards before it rolls back.
//
// Anti-vacuity: on a CUDA build with a device, the exact verify tiles must
// have run (gpu_exact_verify_tiles), or the rows came from some other path,
// and a Mamba-2 hybrid there must have restored some partial rounds from its
// per-row checkpoints (rounds of up to 8 rows file them; wider ones re-fold).
// On the host, a qwen35 or Mamba-2 model files them on every verify forward,
// so it must have restored some partial rounds too.
//
//   test-spec-identity MODEL.gguf [cpu|lazy|gpu|mtp|cpumoe|mtp-cpumoe] [q8|k8v4|fp4]
//
// mtp / mtp-cpumoe: load with p.mtp = true (and optionally p.cpu_moe = true)
// so a qwen35/qwen4exp model allocates its per-row verify checkpoints on CUDA
// and exercises gpu_recurrent_restore_row + PLE4 conv1d history restore.
//
// lazy (R18.12.2.1, the kv-lazy gate step): the reference's prefill must have
// deferred its host copy-back (a dirty span after it, gpu_kv_dirty_range), so
// this caller's shape meets every change to the deferred copy-back.
#include "runner.h"
#include "gate_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ROUNDS = 24, PROMPT = 9, ROWS_MAX = 16 };

static int argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

// the KV cache format, from an optional third argument (q8, k8v4 or fp4; f16 when absent): R4.51 pins the verify
// round's solo bits under each quantized cache on the CPU, the property the chunked score route no longer has
static const char *g_kv;
static bool g_mtp;
static bool g_cpu_moe;
static bool load(model_t *m, const char *path, bool cpu) {
    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode = cpu ? GPU_OFF : GPU_AUTO;
    p.n_ctx = 256;
    const char *ctx_env = getenv("RUNNER_TEST_SPEC_CTX");
    if (ctx_env && atoi(ctx_env) >= 256) p.n_ctx = atoi(ctx_env);
    else if (getenv("RUNNER_TEST_QSA_CROSS") && strcmp(getenv("RUNNER_TEST_QSA_CROSS"), "0") != 0)
        p.n_ctx = 2304;
    p.mtp = g_mtp;
    p.cpu_moe = g_cpu_moe;
    p.cpu_moe_layers = g_cpu_moe ? -1 : 0;
    p.kv_q8 = g_kv && !strcmp(g_kv, "q8");
    p.kv_split = g_kv && !strcmp(g_kv, "k8v4");
    p.kv_fp4 = g_kv && !strcmp(g_kv, "fp4");
    if (!model_load(m, path, &p)) {
        fprintf(stderr, "cannot load %s\n", path);
        return false;
    }
    return true;
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    const char *path = argc > 1 ? argv[1] : "test.gguf";
    const char *mode = argc > 2 ? argv[2] : "";
    bool cpu = strcmp(mode, "cpu") == 0 || strcmp(mode, "tree-cpu") == 0;
    bool tree = strcmp(mode, "tree") == 0 || strcmp(mode, "tree-cpu") == 0;
    bool lazy = strcmp(mode, "lazy") == 0;
    g_mtp = strcmp(mode, "mtp") == 0 || strcmp(mode, "mtp-cpumoe") == 0;
    g_cpu_moe = strcmp(mode, "cpumoe") == 0 || strcmp(mode, "mtp-cpumoe") == 0;
    g_kv = argc > 3 ? argv[3] : NULL;
    if (g_kv && strcmp(g_kv, "q8") && strcmp(g_kv, "k8v4") && strcmp(g_kv, "fp4")) {
        fprintf(stderr, "spec-identity: unknown cache format %s (q8, k8v4 or fp4)\n", g_kv);
        return 2;
    }
    f16_init();

    model_t V, R;
    if (!load(&V, path, cpu) || !load(&R, path, cpu)) return 1;
    // a device run that fell back to the CPU for want of its kernel module
    // would compare the CPU against itself
    const bool on_dev = V.gpu != NULL
#ifdef RUNNER_GPU_METAL
                        || V.metal_products != NULL
#endif
                        ;
    if (!cpu && !on_dev && gate_no_device("spec-identity")) { model_free(&V); model_free(&R); return 1; }
    const char *where = on_dev ? "gpu" : "cpu";
    // the asked format must engage on both instances, not fall back to f16 with a note
    if (g_kv && (strcmp(model_kv_name(&V), g_kv) || strcmp(model_kv_name(&R), g_kv))) {
        fprintf(stderr, "spec-identity: FAIL: asked for a %s cache, the models kept %s and %s\n", g_kv,
                model_kv_name(&V), model_kv_name(&R));
        model_free(&V); model_free(&R);
        return 1;
    }
    if (!model_spec_verify_ok(&V)) {
        printf("spec-identity: ok (skipped: %s cannot serve the verify walk for %s)\n",
               where, path);
        model_free(&V); model_free(&R);
        return 0;
    }
    int nv = V.n_vocab;
    if (tree) {
        if (model_spec_tree_max_rows(&V) < 7) {
            fprintf(stderr, "spec-identity(tree): FAIL: tree verification declined on %s (%s)\n",
                    path, where);
            model_free(&V); model_free(&R);
            return 1;
        }
        int32_t tprompt[PROMPT];
        for (int i = 0; i < PROMPT; i++) tprompt[i] = (int32_t)((2 + 2 * i) % nv);
        float *lv_t = model_forward_batch(&V, tprompt, PROMPT, 0, true);
        float *lr_t = model_forward_batch(&R, tprompt, PROMPT, 0, true);
        if (!lv_t || !lr_t || memcmp(lv_t, lr_t, sizeof(float) * (size_t)nv) != 0) {
            fprintf(stderr, "spec-identity(tree): FAIL: prefill mismatch on %s\n", path);
            model_free(&V); model_free(&R);
            return 1;
        }
        int tpos = PROMPT;
        const int idx[4] = { 0, 4, 5, 6 };
        const uint32_t tmask[7] = { 1u, 3u, 7u, 15u, 17u, 49u, 113u };
        int tchecked = 0;
        for (int round = 0; round < 12; round++) {
            if (tpos + 7 >= V.n_ctx) break;
            int32_t toks[7] = {
                (int32_t)((1 + round) % nv), (int32_t)(3 % nv), (int32_t)(4 % nv), (int32_t)(5 % nv),
                (int32_t)((7 + round) % nv), (int32_t)(8 % nv), (int32_t)(9 % nv)
            };
            int32_t po[7] = { tpos, tpos + 1, tpos + 2, tpos + 3, tpos + 1, tpos + 2, tpos + 3 };
            if (!model_forward_verify_tree(&V, toks, 7, tpos, po, tmask)) {
                fprintf(stderr, "spec-identity(tree): FAIL: model_forward_verify_tree failed at round %d\n", round);
                model_free(&V); model_free(&R);
                return 1;
            }
            for (int i = 0; i < 4; i++) {
                float *lg = model_spec_row_logits(&V, idx[i]);
                float *rr = model_forward(&R, toks[idx[i]], tpos + i);
                if (!lg || !rr) {
                    fprintf(stderr, "spec-identity(tree): FAIL: NULL logits at round %d row %d\n", round, i);
                    model_free(&V); model_free(&R);
                    return 1;
                }
                if (memcmp(lg, rr, sizeof(float) * (size_t)nv) != 0) {
                    float mx = 0.0f;
                    for (int j = 0; j < nv; j++) {
                        float d = fabsf(lg[j] - rr[j]);
                        if (d > mx) mx = d;
                    }
                    fprintf(stderr, "spec-identity(tree): FAIL round %d sibling-row %d max_abs=%g\n",
                            round, i, (double)mx);
                    model_free(&V); model_free(&R);
                    return 1;
                }
                tchecked++;
            }
            if (!model_kv_compact_tree(&V, tpos, idx, 4)) {
                fprintf(stderr, "spec-identity(tree): FAIL: model_kv_compact_tree failed at round %d\n", round);
                model_free(&V); model_free(&R);
                return 1;
            }
            tpos += 4;
        }
        model_free(&V); model_free(&R);
        printf("spec-identity: ok (%s, %s cache, tree [0,4,5,6] %d full logit rows byte-identical to solo steps)\n",
               where, g_kv ? g_kv : "f16", tchecked);
        return 0;
    }
    float *rows = malloc(sizeof(float) * (size_t)ROWS_MAX * nv);
    if (!rows) return 1;
    unsigned long tiles0 = gpu_exact_verify_tiles();
#ifdef RUNNER_GPU_METAL
    unsigned long qsa_disp0 = gpu_metal_qwen4_qsa_dispatches();
#endif
    size_t blob_n = model_recurrent_blob_bytes(&R);
    uint8_t *blob = blob_n ? malloc(blob_n) : NULL;
    if (blob_n && !blob) return 1;

    // seq[0, pos): the sequence both instances hold, which R names when it
    // reloads its fold (qwen4exp's PLE hashes each token with its predecessors)
    const char *qb_env = getenv("RUNNER_TEST_QSA_BUDGET");
    if (qb_env && *qb_env && V.qsa_budget > 0 && V.qsa_ratio > 0) {
        int qb = atoi(qb_env);
        if (qb >= V.qsa_ratio && qb < V.qsa_budget) {
            V.qsa_budget = qb;
            R.qsa_budget = qb;
        }
    }
    bool qsa_cross = getenv("RUNNER_TEST_QSA_CROSS") && strcmp(getenv("RUNNER_TEST_QSA_CROSS"), "0") != 0;
    if (qsa_cross) {
        if (V.qsa_budget <= 0 || !V.qsa_kraw || !R.qsa_kraw) {
            fprintf(stderr, "FAIL: RUNNER_TEST_QSA_CROSS requested, but qsa_kraw was not allocated (n_ctx=%d, budget=%d)\n",
                    V.n_ctx, V.qsa_budget);
            return 1;
        }
    }
    int init_prompt = PROMPT;
    if (qsa_cross && V.qsa_budget > 3 && V.qsa_budget + 64 <= V.n_ctx)
        init_prompt = V.qsa_budget - 3;
    int32_t *seq = malloc(sizeof(int32_t) * (size_t)V.n_ctx);
    if (!seq) return 1;
    int32_t *prompt = seq;
    for (int i = 0; i < init_prompt; i++) prompt[i] = (int32_t)((5 + 7 * i) % nv);
    float *lv = NULL, *lr = NULL;
    int max_step = qsa_cross ? 64 : V.n_batch;
    if (max_step > V.n_batch) max_step = V.n_batch;
    for (int off = 0; off < init_prompt; ) {
        int step = init_prompt - off;
        if (step > max_step) step = max_step;
        bool last = (off + step == init_prompt);
        lv = model_forward_batch(&V, prompt + off, step, off, last);
        lr = model_forward_batch(&R, prompt + off, step, off, last);
        if (model_forward_failed(&V) || model_forward_failed(&R) || (last && (!lv || !lr))) {
            lv = lr = NULL;
            break;
        }
        off += step;
    }
    if (!lv || !lr || memcmp(lv, lr, sizeof(float) * (size_t)nv) != 0) {
        fprintf(stderr, "FAIL: the two instances' prefills differ\n");
        return 1;
    }
    int dlo = 0, dhi = 0;   // the rows the reference's prefill left on its device only
    gpu_kv_dirty_range(&R, &dlo, &dhi);
    const int deferred = dhi > dlo ? dhi - dlo : 0;
    int32_t cur = argmax(lv, nv);
    int pos = init_prompt;
    uint32_t lcg = 12345u;
    int fails = 0, checked = 0, restored = 0;
    for (int round = 0; round < ROUNDS && !fails; round++) {
        int n = 2 + round % (ROWS_MAX - 1);
        if (n > V.spec_batch) n = V.spec_batch;
        if (pos + n >= V.n_ctx) break;
        int32_t b[ROWS_MAX];
        b[0] = cur;
        for (int r = 1; r < n; r++) {
            lcg = lcg * 1664525u + 1013904223u;
            b[r] = (int32_t)((lcg >> 8) % (uint32_t)nv);
        }
        bool recur = model_has_recurrent(&V);
        if (recur && (!model_recurrent_snapshot(&V, pos) || !model_recurrent_blob_save(&R, blob))) {
            fprintf(stderr, "FAIL: no round-start snapshot at %d\n", pos);
            return 1;
        }
        if (!model_forward_verify(&V, b, n, pos)) {
            fprintf(stderr, "FAIL: model_forward_verify refused a %d-row round at %d\n", n, pos);
            return 1;
        }
        for (int r = 0; r < n; r++) {
            float *lg = model_spec_row_logits(&V, r);
            if (!lg) { fprintf(stderr, "FAIL: no row %d\n", r); return 1; }
            memcpy(rows + (size_t)r * nv, lg, sizeof(float) * (size_t)nv);
        }
        if (!model_kv_sync_host(&R, -1)) {
            fprintf(stderr, "FAIL: the reference cannot bring its device rows back at %d\n", pos);
            return 1;
        }
        model_kv_host_wrote(&R, 0);
        for (int r = 0; r < n; r++) {
            float *ls = model_forward(&R, b[r], pos + r);
            if (!ls) { fprintf(stderr, "FAIL: solo step at %d\n", pos + r); return 1; }
            const float *want = rows + (size_t)r * nv;
            checked++;
            if (memcmp(ls, want, sizeof(float) * (size_t)nv) != 0) {
                for (int k = 0; k < nv; k++)
                    if (ls[k] != want[k]) {
                        fprintf(stderr, "FAIL: round %d (%d rows at %d) row %d elem %d: "
                                "solo=%.9g verify=%.9g\n", round, n, pos, r, k, ls[k], want[k]);
                        break;
                    }
                fails++;
                break;
            }
        }
        // the walk keeps a drafts and the token row a samples: the next
        // round starts after them, over the rows it did not keep
        int a = round % n;
        int acc = a + 1;
        if (recur && acc < n) {
            if (model_recurrent_restore_row(&V, acc - 1)) {
                restored++;
            } else {
                if (!model_recurrent_restore(&V, pos)) {
                    fprintf(stderr, "FAIL: no fold to roll back to at %d\n", pos);
                    return 1;
                }
                model_forward_refold(&V, b, acc, pos);
            }
            // R4.48.22.1: a fold named without its tokens cannot continue a
            // model whose next tokens hash their predecessors; refused whole
            if (R.ple4_prev && model_recurrent_blob_load(&R, blob, NULL, 0)) {
                fprintf(stderr, "FAIL: a qwen4exp fold was installed with no tokens named at %d\n", pos);
                return 1;
            }
            if (!model_recurrent_blob_load(&R, blob, seq, pos)) {
                fprintf(stderr, "FAIL: the reference cannot reload its fold at %d\n", pos);
                return 1;
            }
            for (int r = 0; r < acc; r++)
                if (!model_forward(&R, b[r], pos + r)) {
                    fprintf(stderr, "FAIL: re-run step at %d\n", pos + r);
                    return 1;
                }
        }
        cur = argmax(rows + (size_t)a * nv, nv);
        memcpy(seq + pos, b, sizeof(int32_t) * (size_t)acc);
        pos += acc;
    }
    unsigned long tiles = gpu_exact_verify_tiles() - tiles0;
#ifdef RUNNER_GPU_METAL
    unsigned long qsa_disp = gpu_metal_qwen4_qsa_dispatches() - qsa_disp0;
#endif
    const bool mamba2 = V.granite_hybrid || V.nemotron_h;
#ifndef __APPLE__
    const bool dev_snap = mamba2 || (V.qwen35 && V.mtp_ready);
#else
    const bool apple_q4 = V.hyper_conn && V.ple4_prev != NULL;
    const bool apple_q4_keep = apple_q4 && V.ssm.state == 128 && V.ssm.v_heads > 0 &&
                               (V.ssm.inner / V.ssm.v_heads) % 16 == 0;
#endif
    // the host files a per-row checkpoint for these families on every
    // verify forward (model_recurrent_restore_row's CPU branch)
    const bool host_rows = V.qwen35 || mamba2;
    free(rows);
    free(blob);
    free(seq);
    model_free(&V);
    model_free(&R);
    if (fails) {
        printf("spec-identity: FAILED (%s, %s)\n", where, path);
        return 1;
    }
    if (lazy && deferred == 0) {
        printf("FAIL: the reference's %d-token prefill deferred no host rows: the lazy case did not "
               "run\nspec-identity: FAILED\n", PROMPT);
        return 1;
    }
    if (strcmp(where, "cpu") == 0 && host_rows && restored == 0) {
        printf("FAIL: no partial round restored a per-row checkpoint on the "
               "host: every rollback re-folded (the verify forward did not "
               "file them)\nspec-identity: FAILED\n");
        return 1;
    }
#ifdef __APPLE__
    char gname[64] = "";
    if (!cpu && gpu_available(gname, (int)sizeof gname) && apple_q4 &&
        (tiles == 0 || (apple_q4_keep && restored == 0) || (!apple_q4_keep && restored != 0))) {
        printf("FAIL: qwen4exp Metal verify tiles=%lu restored=%d (want_keep=%d)\n"
               "spec-identity: FAILED\n", tiles, restored, (int)apple_q4_keep);
        return 1;
    }
    if (!cpu && gpu_available(gname, (int)sizeof gname) && qsa_cross && qsa_disp == 0) {
        printf("FAIL: qwen4exp Metal verify did not dispatch sparse QSA attention across boundary\n"
               "spec-identity: FAILED\n");
        return 1;
    }
#else
    if (!cpu && strcmp(where, "gpu") == 0 && tiles == 0) {
        printf("FAIL: no exact verify tile ran on the device: the rows came from "
               "another path\nspec-identity: FAILED\n");
        return 1;
    }
    if (!cpu && strcmp(where, "gpu") == 0 && dev_snap && restored == 0) {
        printf("FAIL: no partial round restored a per-row checkpoint on the "
               "device: every rollback re-folded (the filing path did not run, "
               "or the slots did not fit: see a 'no room for the verify "
               "checkpoints' line above)\nspec-identity: FAILED\n");
        return 1;
    }
#endif
    printf("spec-identity: ok (%s, %s cache, %d rows byte-identical to solo steps, %lu exact tiles, "
           "%d rounds restored a row, %d prefill rows deferred)\n", where, g_kv ? g_kv : "f16", checked, tiles,
           restored, deferred);
    return 0;
}
