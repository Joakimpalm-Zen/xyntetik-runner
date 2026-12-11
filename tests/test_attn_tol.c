// The cooperative-KV attention read (arc B; the fix implied by the
// 2026-08-15 decode KV-traffic measurement, archived in Shade under
// research/runner-engine/archive/runner-docs-2026-10-13b/).
//
// That measurement found decode's KV read running at 1.52 GB/s, ~18x worse per
// byte than the weight read in the same forward, because k_attn gives each
// THREAD a whole KV row: adjacent lanes address memory row_b apart -- 1024 B
// on e2b -- so one simdgroup load touches 32 distinct cache lines.
//
// k_attn_coop gives one SIMDGROUP a row and splits head_dim across its lanes,
// so a load covers 32 consecutive elements. The per-row dot then finishes with
// a simd_sum over 32 lane partials, which is NOT the sequential accumulation
// k_attn performs -- so the route is not bit-identical by construction and a
// gate demanding identity would be a gate that gets disabled.
//
// This follows test_mv_tol.c exactly, including its determinism control and
// its zero-flip promotion bar: a combo that cannot hold 0/64 is not promoted,
// and the bar is not widened to fit a lever.
//
//     ./test-attn-tol models/e2b-q40.gguf
//     ./test-attn-tol models/SmolLM2-135M-Instruct-Q8_0.gguf
//
// Default model is test.gguf (F32 toy): it runs and self-skips only if the
// route never dispatches.
//
// --arm (R6.149) picks which Metal decode attention kernel the fast arm runs,
// through the existing route switches, set before the first load:
//   coop   k_attn_coop, the single-pass cooperative kernel (the default):
//          RUNNER_METAL_ATTN_CHUNK=0 keeps decode off the chunked split
//   chunk  k_attn_chunk_coop: RUNNER_METAL_ATTN_CHUNK=64 splits the history
//          into chunks of 64, RUNNER_METAL_ATTN_GQA=0 keeps the grouped kernel off
//   gqa    k_attn_chunk_gqa, the grouped-head kernel: the same split with the
//          grouped kernel on; it takes a 16-bit cache and a model with
//          grouped heads (2 to 8 query heads per KV head)
// Before R6.149 a 16-bit run on a model with grouped heads took the grouped
// kernel while the count credited the cooperative one, so this gate's 16-bit
// arm had never run the kernels it named. Each arm now asserts that the
// kernel it names ran in its fast arm and that no other fast attention kernel
// did. --require-abs: the file must have an absolute bound in ATTN_ABS below.
//
//     ./test-attn-tol test-q4k.gguf --arm coop q8 --require-abs
#include "runner.h"
#include "gate_gpu.h"
#include "tol_bound.h"
#include "compat.h"   // plat_setenv: setenv is not in the MinGW-w64 CRT

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { STEPS = 64, MAX_TOK = 192, N_BATCH = 64 };

#define DISAGREE_MAX 0        // promotion bar: zero top-1 flips in STEPS
#define COOP_DEV_FRAC 0.005    // mean|dlogit| bound, fraction of mean range

static int g_fail = 0;
static int g_gpu_layers = 0;
static bool g_kv_q8 = false;   // exercise kv_dot_coop's q8 branch
static const char *g_arm = "coop";   // --arm: coop, chunk or gqa
static bool g_require_abs = false;

// The fast decode attention kernels; each arm names one of them.
static const char *const FAST_ATTN[] = { "k_attn_coop", "k_attn_chunk_coop", "k_attn_chunk_gqa" };
enum { N_FAST_ATTN = 3 };

// Absolute bounds per arm (tests/tol_bound.h says how each was derived).
static const tol_abs_bound ATTN_ABS[] = {
    // file                             vocab  kernel               cache  clean max  headroom
    // The nearest proven fault on each arm (its largest |dlogit|), which the
    // bound must sit under: test-q4k coop/f16 0.00832 and coop/q8 0.00823 (the
    // first row of the window read from the next row), chunk/f16 and gqa/f16
    // 0.0120 (the same in the chunked and grouped kernels); SmolLM2-135M Q8_0
    // coop/f16 16.5 and chunk/f16 16.5 (one term of the cooperative dot
    // dropped), coop/q8 2.25 (the same), gqa/f16 19.5 (wrong first row).
    // Every arm has room for the full 100 but one: coop/q8 on SmolLM2, where
    // the clean 8-bit route already moves a logit by 0.147 and the dropped
    // term lands at 2.25, 15 times that; its headroom is 10.
    { "test-q4k.gguf",                   259,   "k_attn_coop",       "f16", 2.03e-06, 1e2 },
    { "test-q4k.gguf",                   259,   "k_attn_coop",       "q8",  1.17e-06, 1e2 },
    { "test-q4k.gguf",                   259,   "k_attn_chunk_coop", "f16", 1.47e-06, 1e2 },
    { "test-q4k.gguf",                   259,   "k_attn_chunk_gqa",  "f16", 1.47e-06, 1e2 },
    // the release checklist's real small file
    { "SmolLM2-135M-Instruct-Q8_0.gguf", 49152, "k_attn_coop",       "f16", 7.98e-03, 1e2 },
    { "SmolLM2-135M-Instruct-Q8_0.gguf", 49152, "k_attn_coop",       "q8",  1.48e-01, 1e1 },
    { "SmolLM2-135M-Instruct-Q8_0.gguf", 49152, "k_attn_chunk_coop", "f16", 4.06e-03, 1e2 },
    { "SmolLM2-135M-Instruct-Q8_0.gguf", 49152, "k_attn_chunk_gqa",  "f16", 4.06e-03, 1e2 },
};
enum { N_ATTN_ABS = (int)(sizeof(ATTN_ABS) / sizeof(ATTN_ABS[0])) };

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
}

// Same text as test_i8_tol.c / test_tc_tol.c and for the same reason: real
// text has the near-tie structure production sees; random ids make everything
// a near-tie.
static const char *TEXT =
    "The city of Lisbon sits on seven hills above the Tagus estuary, and its "
    "oldest quarter survived the 1755 earthquake largely intact because the "
    "bedrock there is firmer than the reclaimed ground downriver. Rebuilding "
    "the lower town took decades, and the grid of streets laid out afterwards "
    "was among the first in Europe designed with seismic loads in mind. "
    "def parse_header(buf, size):\n"
    "    if size < 8:\n"
    "        raise ValueError('short header')\n"
    "    magic, version = struct.unpack('<II', buf[:8])\n"
    "    return magic, version\n"
    "In 1929 the observatory published a revised catalogue listing 4218 "
    "objects, of which roughly one in nine turned out on later inspection to "
    "be a duplicate entry under a second designation. The correction was not "
    "issued until 1934, by which time three separate groups had independently "
    "noticed the discrepancy and written to the editors about it.";

typedef struct {
    const char *name;
    int         mv;          // gpu_attn_coop_force argument while this config runs
    bool        available;
    float      *logits;      // [STEPS][n_vocab], owned
    int32_t    *top1;        // [STEPS], owned
} config;

static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

static float top2_gap(const float *v, int n, int best) {
    float second = -FLT_MAX;
    for (int i = 0; i < n; i++)
        if (i != best && v[i] > second) second = v[i];
    return v[best] - second;
}

// Range over REAL logits only: some archs suppress vocabulary entries with a
// large negative sentinel, which would make every fraction-of-range bound
// vacuously true.
#define SUPPRESSED_BELOW (-1e29f)

static float logit_range(const float *v, int n) {
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        if (v[i] <= SUPPRESSED_BELOW) continue;
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    return hi > lo ? hi - lo : 0.0f;
}

static bool run_config(config *c, const char *path, const int32_t *toks,
                       int n_tok, int n_vocab) {
    gpu_attn_coop_force(c->mv);

    model_t m;
    memset(&m, 0, sizeof(m));
    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode = GPU_AUTO;          // this is a GPU route; the CPU would hide it
    p.n_ctx    = n_tok + 8;
    p.n_batch  = N_BATCH;
    p.gpu_layers_override = g_gpu_layers;
    p.kv_q8 = g_kv_q8;

    if (!model_load(&m, path, &p)) {
        fprintf(stderr, "  %-12s load failed\n", c->name);
        return false;
    }

    if (g_kv_q8 && !m.kv_q8) {
        fprintf(stderr, "FAIL: requested q8 KV was not activated for %s\n", c->name);
        g_fail = 1;
        model_free(&m);
        return false;
    }
    if (g_kv_q8) printf("  %s: actual KV q8\n", c->name);

    c->logits = malloc(sizeof(float) * (size_t)STEPS * (size_t)n_vocab);
    c->top1   = malloc(sizeof(int32_t) * STEPS);
    if (!c->logits || !c->top1) { model_free(&m); return false; }

    int prefill = n_tok - STEPS;
    float *lg = NULL;
    for (int off = 0; off < prefill; off += N_BATCH) {
        int n = prefill - off < N_BATCH ? prefill - off : N_BATCH;
        lg = model_forward_batch(&m, toks + off, n, off, off + n == prefill);
        if (off + n == prefill && !lg) { model_free(&m); return false; }
    }
    if (!lg) { model_free(&m); return false; }
    memcpy(c->logits, lg, sizeof(float) * (size_t)n_vocab);
    c->top1[0] = (int32_t)argmax(lg, n_vocab);

    for (int s = 1; s < STEPS; s++) {
        // feed the REAL token, never this configuration's own prediction
        lg = model_forward(&m, toks[prefill + s - 1], prefill + s - 1);
        if (!lg) { model_free(&m); return false; }
        memcpy(c->logits + (size_t)s * n_vocab, lg,
               sizeof(float) * (size_t)n_vocab);
        c->top1[s] = (int32_t)argmax(lg, n_vocab);
    }
    model_free(&m);

    // anti-vacuity: a run that produced no logits proves nothing
    double absmax = 0;
    for (size_t i = 0; i < (size_t)STEPS * (size_t)n_vocab; i++) {
        double a = fabs((double)c->logits[i]);
        if (a > absmax) absmax = a;
    }
    if (absmax < 1e-6) {
        fprintf(stderr, "FAIL: %s produced all-zero logits\n", c->name);
        g_fail = 1;
        return false;
    }
    c->available = true;
    return true;
}

static double mean_abs_diff(const config *a, const config *b, int n_vocab) {
    double sum = 0;
    size_t n = (size_t)STEPS * (size_t)n_vocab;
    for (size_t i = 0; i < n; i++)
        sum += fabs((double)a->logits[i] - (double)b->logits[i]);
    return sum / (double)n;
}

static double mean_range(const config *a, int n_vocab) {
    double sum = 0;
    for (int s = 0; s < STEPS; s++)
        sum += (double)logit_range(a->logits + (size_t)s * n_vocab, n_vocab);
    return sum / STEPS;
}

static void top1_stats(const config *a, const config *b, int n_vocab,
                       int *n_diff, double *worst_frac) {
    *n_diff = 0;
    *worst_frac = 0.0;
    for (int s = 0; s < STEPS; s++) {
        if (a->top1[s] == b->top1[s]) continue;
        (*n_diff)++;
        const float *row = a->logits + (size_t)s * n_vocab;
        float gap   = top2_gap(row, n_vocab, a->top1[s]);
        float range = logit_range(row, n_vocab);
        double frac = range > 0 ? (double)gap / (double)range : 0.0;
        if (frac > *worst_frac) *worst_frac = frac;
    }
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    const char *path = argc > 1 ? argv[1] : "test.gguf";
    // argv[2]: GPU layers, or "q8" to store the KV cache quantized. The q8
    // cache is not a variant of the same code -- kv_dot_coop has a separate
    // branch for it (one 32-element block per lane step against a per-block
    // scale), and without this the cooperative route's q8 path would be
    // promoted having never executed.
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "q8")) g_kv_q8 = true;
        else if (!strcmp(argv[i], "--arm") && i + 1 < argc) g_arm = argv[++i];
        else if (!strcmp(argv[i], "--require-abs")) g_require_abs = true;
        else g_gpu_layers = atoi(argv[i]);
    }
    // The arm's route switches, before anything reads them (each is read once).
    const char *named;
    if (!strcmp(g_arm, "coop")) {
        named = "k_attn_coop";
        plat_setenv("RUNNER_METAL_ATTN_CHUNK", "0");
        plat_setenv("RUNNER_METAL_ATTN_GQA", "0");
    } else if (!strcmp(g_arm, "chunk")) {
        named = "k_attn_chunk_coop";
        plat_setenv("RUNNER_METAL_ATTN_CHUNK", "64");
        plat_setenv("RUNNER_METAL_ATTN_GQA", "0");
    } else if (!strcmp(g_arm, "gqa")) {
        named = "k_attn_chunk_gqa";
        plat_setenv("RUNNER_METAL_ATTN_CHUNK", "64");
        plat_setenv("RUNNER_METAL_ATTN_GQA", "1");
        if (g_kv_q8) {
            fprintf(stderr, "FAIL: --arm gqa takes a 16-bit cache: the grouped kernel never reads q8\n");
            return 1;
        }
    } else {
        fprintf(stderr, "FAIL: --arm %s: coop, chunk or gqa\n", g_arm);
        return 1;
    }

    f16_init();

    gguf_file gf;
    if (!gguf_open(&gf, path)) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    // Cooperative attention is independent of the model's weight type.
    // An explicit q8 request must actually bind q8 KV in run_config below.

    tokenizer tk;
    if (!tokenizer_init(&tk, &gf)) {
        fprintf(stderr, "cannot init tokenizer for %s\n", path);
        gguf_close(&gf);
        return 1;
    }
    static int32_t toks[MAX_TOK];
    int n_tok = tok_encode(&tk, TEXT, toks, MAX_TOK, true, false);
    tokenizer_free(&tk);
    gguf_close(&gf);

    if (n_tok < 16) {
        fprintf(stderr, "text tokenized to only %d tokens\n", n_tok);
        return 1;
    }
    for (int i = n_tok; i < MAX_TOK; i++) toks[i] = toks[i - n_tok + 1];
    n_tok = MAX_TOK;

    printf("attn-tol: %s | %d tokens, %d teacher-forced positions%s | arm %s (%s)\n",
           path, n_tok, STEPS, g_kv_q8 ? " | kv q8" : "", g_arm, named);
    enum { N_CFG = 3 };
    config cfgs[N_CFG] = {
        { "scalar",       0, false, NULL, NULL },
        { "scalar-rerun", 0, false, NULL, NULL },
        { "attn-coop",    1, false, NULL, NULL },
    };

    int n_vocab = 0;
    {
        model_t probe;
        memset(&probe, 0, sizeof(probe));
        model_params p;
        memset(&p, 0, sizeof(p));
        p.gpu_mode = GPU_AUTO;
        p.n_ctx = n_tok + 8;
        p.n_batch = N_BATCH;
        p.gpu_layers_override = g_gpu_layers;
        if (!model_load(&probe, path, &p)) {
            fprintf(stderr, "cannot load %s\n", path);
            return 1;
        }
        n_vocab = probe.n_vocab;
        model_free(&probe);
    }

    unsigned long before = gpu_attn_coop_dispatches() + gpu_attn_gqa_dispatches();
    unsigned long kd[N_CFG][N_FAST_ATTN];   // per-kernel dispatches, per config
    for (int i = 0; i < N_CFG; i++) {
        unsigned long k0[N_FAST_ATTN];
        for (int k = 0; k < N_FAST_ATTN; k++) k0[k] = gpu_kernel_dispatches(FAST_ATTN[k]);
        run_config(&cfgs[i], path, toks, n_tok, n_vocab);
        for (int k = 0; k < N_FAST_ATTN; k++) kd[i][k] = gpu_kernel_dispatches(FAST_ATTN[k]) - k0[k];
    }
    unsigned long fired = gpu_attn_coop_dispatches() + gpu_attn_gqa_dispatches() - before;
    gpu_attn_coop_force(-1);

    config *ref = &cfgs[0], *ctrl = &cfgs[1], *fast = &cfgs[2];

    if (!ref->available || !fast->available) {
#ifdef RUNNER_GPU_METAL
        if (argc > 1) {
            ck(false, "named Metal fixture could not run both configurations");
            return g_fail;
        }
#endif
        if (gate_no_device("attn-tol")) return 1;
        printf("  mv tolerance gate  : skipped (config unavailable)\n"
               "attn-tol: %s\n", g_fail ? "FAILED" : "ok (skipped)");
        return g_fail;
    }

    if (fired == 0) {
#ifdef RUNNER_GPU_METAL
        if (argc > 1) {
            ck(false, "named Metal fixture dispatched no cooperative attention");
            return g_fail;
        }
#endif
        if (gate_no_device("attn-tol")) return 1;
        printf("  mv-fast vs scalar : the fast route never dispatched: the "
               "cooperative attention read is Metal's (on CUDA and the CPU it "
               "never runs), or a CPU fallback. Skipping, not passing.\n"
               "attn-tol: ok (skipped)\n");
        return g_fail;
    }

    if (ctrl->available) {
        double floor_ = mean_abs_diff(ctrl, ref, n_vocab);
        int cd; double cw;
        top1_stats(ref, ctrl, n_vocab, &cd, &cw);
        printf("  scalar-rerun vs scalar : mean|dlogit| %.3g, top1 diff %d/%d  "
               "(determinism control; the GPU decode route is reproducible)\n",
               floor_, cd, STEPS);
        ck(floor_ == 0.0 && cd == 0,
           "the scalar GPU decode route is run-to-run deterministic");
    }

    double impl = mean_abs_diff(fast, ref, n_vocab);
    double range = mean_range(ref, n_vocab);
    double frac_of_range = range > 0 ? impl / range : DBL_MAX;

    int n_diff;
    double worst;
    top1_stats(ref, fast, n_vocab, &n_diff, &worst);

    printf("  attn-coop vs scalar : %lu fast matvecs, mean|dlogit| %.3g = "
           "%.3g of mean logit range %.2f (limit %.3f)\n",
           fired, impl, frac_of_range, range, COOP_DEV_FRAC);
    printf("  attn-coop vs scalar : top1 diff %d/%d (limit %d), worst flip "
           "margin %.3g of range\n", n_diff, STEPS, DISAGREE_MAX, worst);

    ck(frac_of_range <= COOP_DEV_FRAC,
       "fast-matvec logits stay within the deviation bound of the scalar path");

    // R6.149: the kernel the arm names ran in its fast arm, alone; the scalar
    // arms ran none of the fast kernels
    printf("  fast kernels run    :");
    for (int k = 0; k < N_FAST_ATTN; k++) printf(" %s %lu", FAST_ATTN[k], kd[2][k]);
    printf("\n");
    for (int k = 0; k < N_FAST_ATTN; k++) {
        ck(kd[0][k] == 0 && kd[1][k] == 0,
           "a scalar arm ran a fast attention kernel: the reference is not the identity route");
        if (!strcmp(FAST_ATTN[k], named)) ck(kd[2][k] > 0, "the kernel this arm names never ran in its fast arm");
        else ck(kd[2][k] == 0, "the fast arm ran a fast attention kernel other than the one it names");
    }

    // R6.149: the absolute bound (tests/tol_bound.h)
    bool same = false;
    double mx = tol_max_abs_diff(fast->logits, ref->logits, (size_t)STEPS * (size_t)n_vocab, &same);
    printf("  max|dlogit|         : %.6g, %s\n", mx,
           same ? "bit-identical to scalar" : "not bit-identical to scalar");
    const tol_abs_bound *ab = tol_abs_find(ATTN_ABS, N_ATTN_ABS, path, n_vocab, named, g_kv_q8 ? "q8" : "f16");
    if (ab) {
        double bound = ab->clean_max * ab->headroom;
        printf("  absolute bound      : %.3g = clean max %.3g x %g (limit)\n", bound, ab->clean_max, ab->headroom);
        ck(mx <= bound, "the fast attention moved a logit by more than the absolute bound for this file");
    } else {
        printf("  absolute bound      : none for this file, kernel and cache\n");
        ck(!g_require_abs, "--require-abs: this file, kernel and cache have no absolute bound in ATTN_ABS");
    }
    ck(n_diff <= DISAGREE_MAX,
       "this (format, model) combo is NOT promotable: the fast matvec and the "
       "scalar route disagree on at least one teacher-forced token");

    for (int i = 0; i < N_CFG; i++) { free(cfgs[i].logits); free(cfgs[i].top1); }
    printf(g_fail ? "attn-tol: FAILED\n" : "attn-tol: ok\n");
    return g_fail;
}
