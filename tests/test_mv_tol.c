// The tolerance-gated Metal decode matvec (suite plan arc B, "a second,
// tolerance-gated Metal matvec"; the conclusion of
// docs/negative-result-metal-multirow-matvec.md).
//
// The shipped decode matvec is the CPU<->GPU byte-identity contract: each
// output row accumulates over `for (i = tiisg; i < n; i += 32)` into one
// scalar and finishes with one simd_sum, which pins which lane owns which
// block. The 2026-08-12 sweep measured that route at its ceiling — the only
// levers it admits are load width (neutral) and row assignment (zero-sum) —
// and concluded that closing the roofline gap needs the REASSOCIATING
// transformations, on a second kernel promoted by teacher-forced tolerance
// the way the tiled prefill GEMM already is. (2026-10-22: the two-row Q6_K
// kernel, k_mv2_q6_K, which shares each lane's activation loads between two
// rows, keeps the identity and measured +3 to +16% decode on an M1.)
//
// This is that gate. The fast route factors the q4_0 zero-point out of the
// inner loop (sum(q-8)*y*d becomes d*sum(q*y) - 8d*sum(y)) and accumulates in
// float4 lanes, so it is NOT bit-identical by construction and a gate
// demanding identity would be a gate that gets disabled.
//
// This follows test_i8_tol.c, with the differences that come from where the
// route lives:
//
//   * it is GPU-only and DECODE-only: the fast kernel is selected at
//     n_col == 1, so every configuration's PREFILL is bit-identical and only
//     the teacher-forced decode positions can move. That is exactly how the
//     route reaches production.
//   * the negative control is a re-run of the reference rather than a
//     thread-count change. It pins a property the rest of this file depends
//     on: Metal decode is run-to-run deterministic, so a difference the gate
//     reports is attributable to the kernel and not to the GPU.
//   * the top-1 bar is ZERO flips. The promotion bar for this lever is 0/64,
//     matching what the TC prefill path had to clear before it was defaulted
//     on. A combo that cannot hold it is not promoted; it is not a combo
//     whose bar gets widened.
//
//     ./test-mv-tol models/e2b-q40.gguf
//     ./test-mv-tol models/granite-4.1-8b-Q4_0.gguf 8   # force 8 GPU layers
//     ./test-mv-tol test-q8.gguf --kernel k_mvf_q8_0 --require-abs
//     RUNNER_METAL_MVG=0 ./test-mv-tol test-q4k.gguf --batch 2 --kernel k_mvfc_q4_K --require-abs
//
// --kernel NAME (R6.149): the fast arm must have run that kernel and the
// scalar arms must not have, read from the per-kernel count; a route count
// alone cannot tell which kernel ran. --batch N (R6.158): every config decodes
// N sequences of the file together (model_batch_decode), so a decode matvec
// carries N columns in one dispatch; that is the only way k_mvfc_q4_K, the
// column-tile twin of k_mvf_q4_K, is reached. The sequences are fed different
// token streams (sequence i starts BATCH_SHIFT * i tokens further into the
// text), so a column that read another column's input would show. Every
// sequence's logits are compared. --require-abs: the file must have an
// absolute bound in MV_ABS below (every committed fixture does), so a fixture
// added without one fails instead of running under the range bound alone.
// --expect-refusals N (R6.160, default 0): the twin matvecs refused at load
// in this process (0 off Metal, where the option asks nothing); --dump FILE
// writes the fast arm's logits as raw floats, so two runs can be compared bit
// for bit (tests/test_metal_twin_refuse.py runs one under
// RUNNER_TEST_TWIN_REFUSE).
//
// Default model is test.gguf (F32 toy): the harness runs and self-skips,
// because F32 has no fast kernel. A NAMED fixture without a suitable tensor
// is an error, as is a named Metal fixture whose route never dispatches.
#include "runner.h"
#include "gate_gpu.h"
#include "tol_bound.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { STEPS = 64, MAX_TOK = 192, N_BATCH = 64 };

#define DISAGREE_MAX 0        // promotion bar: zero top-1 flips in STEPS
#define MV_DEV_FRAC  0.005    // mean|dlogit| bound, fraction of mean range

static int g_fail = 0;
static int g_gpu_layers = 0;
static const char *g_kernel = NULL;   // --kernel: the fast kernel the arm names
static int g_batch = 1;               // --batch N: sequences decoded together
static int g_rows = STEPS;            // logit rows compared: STEPS per sequence
enum { BATCH_MAX = 8, BATCH_SHIFT = 11 };
static bool g_require_abs = false;    // --require-abs
static int g_expect_refusals = 0;     // --expect-refusals N
static const char *g_dump = NULL;     // --dump FILE

// The fast decode matvecs a load can take (src/metal.m, metal_mv_fast_for and
// the narrow-slice routes); each fast arm reports which of them ran.
static const char *const FAST_MV[] = {
    "k_mvf_q4_0", "k_mvf_q8_0", "k_mvf_q4_K", "k_mvfc_q4_K", "k_mvg_q4_K", "k_mvg_q6_K",
    "k_mvg_q5_K", "k_mvg_q8_0", "k_mvg_q4_0", "k_mvg_q2_K", "k_mvg_q3_K",
    "k_mvg_iq4_nl", "k_mvg_iq4_xs", "k_mvg_iq2_xxs", "k_mvg_iq2_xs", "k_mvg_iq2_s",
    "k_mvg_iq3_xxs", "k_mvg_iq3_s", "k_mvg_mxfp4", "k_mvg_nvfp4", "k_mvg_bf16", "k_mvg_f16",
};
enum { N_FAST_MV = (int)(sizeof(FAST_MV) / sizeof(FAST_MV[0])) };

// Absolute bounds per arm (tests/tol_bound.h says how each was derived):
// clean_max is the largest |dlogit| of the clean fast route against scalar
// on this file; the bound is clean_max * headroom.
static const tol_abs_bound MV_ABS[] = {
    // file                             vocab  kernel        cache  clean max  headroom
    // Every arm here has room for the full 100: its nearest proven fault
    // (largest |dlogit|) is test-q8 0.0471, test-q40 0.778, test-q4k 0.775
    // (k_mvg_q4_K) and 0.775 (k_mvf_q4_K), test-q6k 0.982, and
    // SmolLM2-135M Q8_0 8.70, each above 100 times its clean maximum.
    { "test-q8.gguf",                    259,   "k_mvf_q8_0", "-",   4.10e-07, 1e2 },
    { "test-q40.gguf",                   259,   "k_mvf_q4_0", "-",   1.88e-06, 1e2 },
    { "test-q4k.gguf",                   259,   "k_mvg_q4_K", "-",   2.51e-06, 1e2 },
    // k_mvf_q4_K is reached with RUNNER_METAL_MVG=0 (the narrow-slice kernel off)
    { "test-q4k.gguf",                   259,   "k_mvf_q4_K", "-",   1.55e-06, 1e2 },
    { "test-q6k.gguf",                   259,   "k_mvg_q6_K", "-",   1.38e-06, 1e2 },
    // --batch 2 under RUNNER_METAL_MVG=0: the column-tile twin k_mvfc_q4_K (R6.158)
    { "test-q4k.gguf",                   259,   "k_mvfc_q4_K", "batch", 1.91e-06, 1e2 },
    // the release checklist's real small file (its Mac step runs this arm)
    { "SmolLM2-135M-Instruct-Q8_0.gguf", 49152, "k_mvf_q8_0", "-",   6.08e-03, 1e2 },
};
enum { N_MV_ABS = (int)(sizeof(MV_ABS) / sizeof(MV_ABS[0])) };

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
    int         mv;          // gpu_mv_force argument while this config runs
    bool        available;
    float      *logits;      // [g_rows][n_vocab], owned: sequence-major
    int32_t    *top1;        // [g_rows], owned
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
    gpu_mv_force(c->mv);

    static model_t ms[BATCH_MAX];
    memset(ms, 0, sizeof(ms));
    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode = GPU_AUTO;          // this is a GPU route; the CPU would hide it
    p.n_ctx    = n_tok + 8;
    p.n_batch  = N_BATCH;
    p.gpu_layers_override = g_gpu_layers;

    int loaded = 0;
    for (; loaded < g_batch; loaded++)
        if (!model_load(&ms[loaded], path, &p)) {
            fprintf(stderr, "  %-12s load failed\n", c->name);
            for (int j = 0; j < loaded; j++) model_free(&ms[j]);
            return false;
        }
#define FREE_ALL() do { for (int j_ = 0; j_ < loaded; j_++) model_free(&ms[j_]); } while (0)

    c->logits = malloc(sizeof(float) * (size_t)g_rows * (size_t)n_vocab);
    c->top1   = malloc(sizeof(int32_t) * (size_t)g_rows);
    if (!c->logits || !c->top1) { FREE_ALL(); return false; }

    // sequence q's token stream: the text, BATCH_SHIFT * q tokens further in
    #define TOK(q, k) toks[((k) + BATCH_SHIFT * (q)) % n_tok]
    int prefill = n_tok - STEPS;
    static int32_t seq_toks[MAX_TOK];
    for (int q = 0; q < g_batch; q++) {
        for (int k = 0; k < n_tok; k++) seq_toks[k] = TOK(q, k);
        float *lg = NULL;
        for (int off = 0; off < prefill; off += N_BATCH) {
            int n = prefill - off < N_BATCH ? prefill - off : N_BATCH;
            lg = model_forward_batch(&ms[q], seq_toks + off, n, off, off + n == prefill);
            if (off + n == prefill && !lg) { FREE_ALL(); return false; }
        }
        if (!lg) { FREE_ALL(); return false; }
        size_t row = (size_t)q * STEPS;
        memcpy(c->logits + row * n_vocab, lg, sizeof(float) * (size_t)n_vocab);
        c->top1[row] = (int32_t)argmax(lg, n_vocab);
    }

    model_t *sp[BATCH_MAX];
    for (int q = 0; q < g_batch; q++) sp[q] = &ms[q];
    model_batch *mb = g_batch > 1 ? model_batch_create(sp, g_batch) : NULL;
    if (g_batch > 1 && !model_batch_engaged(mb)) {
        // a batch that falls back to one sequence at a time never puts several
        // columns in one dispatch: the arm would not test what it names. On
        // Metal that is a failure (the fixture is eligible); without a device
        // microbatch (the CPU) the config is unavailable and the gate skips.
#ifdef RUNNER_GPU_METAL
        fprintf(stderr, "FAIL: %s: the Metal microbatch did not engage for this file\n", c->name);
        g_fail = 1;
#else
        printf("  %s: no device microbatch here\n", c->name);
#endif
        model_batch_free(mb);
        FREE_ALL();
        return false;
    }
    for (int s = 1; s < STEPS; s++) {
        // feed the REAL token, never this configuration's own prediction
        int32_t tk[BATCH_MAX];
        int idx[BATCH_MAX], pos[BATCH_MAX];
        float *out[BATCH_MAX] = { 0 };
        for (int q = 0; q < g_batch; q++) {
            idx[q] = q;
            tk[q] = TOK(q, prefill + s - 1);
            pos[q] = prefill + s - 1;
        }
        if (mb) {
            if (!model_batch_decode(mb, idx, tk, pos, g_batch, out)) {
                model_batch_free(mb); FREE_ALL(); return false;
            }
        } else {
            out[0] = model_forward(&ms[0], tk[0], pos[0]);
        }
        for (int q = 0; q < g_batch; q++) {
            if (!out[q]) { model_batch_free(mb); FREE_ALL(); return false; }
            size_t row = (size_t)q * STEPS + (size_t)s;
            memcpy(c->logits + row * n_vocab, out[q], sizeof(float) * (size_t)n_vocab);
            c->top1[row] = (int32_t)argmax(out[q], n_vocab);
        }
    }
    #undef TOK
    model_batch_free(mb);
    FREE_ALL();
#undef FREE_ALL

    // anti-vacuity: a run that produced no logits proves nothing
    double absmax = 0;
    for (size_t i = 0; i < (size_t)g_rows * (size_t)n_vocab; i++) {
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
    size_t n = (size_t)g_rows * (size_t)n_vocab;
    for (size_t i = 0; i < n; i++)
        sum += fabs((double)a->logits[i] - (double)b->logits[i]);
    return sum / (double)n;
}

static double mean_range(const config *a, int n_vocab) {
    double sum = 0;
    for (int s = 0; s < g_rows; s++)
        sum += (double)logit_range(a->logits + (size_t)s * n_vocab, n_vocab);
    return sum / g_rows;
}

static void top1_stats(const config *a, const config *b, int n_vocab,
                       int *n_diff, double *worst_frac) {
    *n_diff = 0;
    *worst_frac = 0.0;
    for (int s = 0; s < g_rows; s++) {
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
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--kernel") && i + 1 < argc) g_kernel = argv[++i];
        else if (!strcmp(argv[i], "--require-abs")) g_require_abs = true;
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) g_batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--expect-refusals") && i + 1 < argc) g_expect_refusals = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) g_dump = argv[++i];
        else g_gpu_layers = atoi(argv[i]);
    }
    if (g_batch < 1 || g_batch > BATCH_MAX) {
        fprintf(stderr, "FAIL: --batch takes 1 to %d sequences\n", BATCH_MAX);
        return 1;
    }
    g_rows = STEPS * g_batch;

    f16_init();

    gguf_file gf;
    if (!gguf_open(&gf, path)) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    // The fast kernels exist for Q4_0, Q8_0, Q4_K and Q6_K. Without one of those
    // types the two configurations run the same code and the gate measures
    // nothing.
    bool has_mv_type = false;
    for (uint64_t i = 0; i < gf.n_tensors; i++)
        if (gf.tensors[i].type == T_Q4_0 || gf.tensors[i].type == T_Q8_0 ||
            gf.tensors[i].type == T_Q4_K || gf.tensors[i].type == T_Q6_K)
            has_mv_type = true;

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

    printf("mv-tol: %s | %d tokens, %d teacher-forced positions\n",
           path, n_tok, STEPS);
    if (g_batch > 1)
        printf("  batch               : %d sequences decoded together, %d logit rows compared\n", g_batch, g_rows);
    if (!has_mv_type) {
        if (argc > 1) {
            fprintf(stderr, "FAIL: named fixture %s has no fast-capable tensor "
                    "(Q4_0/Q8_0/Q4_K/Q6_K)\n", path);
            return 1;
        }
        printf("  skipped: no fast-capable tensor in this model (kernels: "
               "Q4_0/Q8_0/Q4_K/Q6_K)\n" "mv-tol: ok (skipped)\n");
        return 0;
    }

    enum { N_CFG = 3 };
    config cfgs[N_CFG] = {
        { "scalar",       0, false, NULL, NULL },
        { "scalar-rerun", 0, false, NULL, NULL },
        { "mv-fast",      1, false, NULL, NULL },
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

    unsigned long before = gpu_mv_dispatches();
    unsigned long kd[N_CFG][N_FAST_MV];   // per-kernel dispatches, per config
    for (int i = 0; i < N_CFG; i++) {
        unsigned long k0[N_FAST_MV];
        for (int k = 0; k < N_FAST_MV; k++) k0[k] = gpu_kernel_dispatches(FAST_MV[k]);
        run_config(&cfgs[i], path, toks, n_tok, n_vocab);
        for (int k = 0; k < N_FAST_MV; k++) kd[i][k] = gpu_kernel_dispatches(FAST_MV[k]) - k0[k];
    }
    unsigned long fired = gpu_mv_dispatches() - before;
    gpu_mv_force(-1);

    // R6.160: every twin kernel admitted at each load above, by the synthetic
    // probe and by the probe over every row of each shape the file sends it.
    // A refusal keeps the bits (the base kernel serves) but is a kernel or
    // driver fault on this device, so the gate fails instead of passing slowly.
    int want_refusals = g_expect_refusals;
#ifndef RUNNER_GPU_METAL
    want_refusals = 0;   // no load-time twin admission off Metal
#endif
    printf("  twin refusals       : %d (load probes; 0 off Metal; expected %d)\n",
           gpu_twin_refusals(), want_refusals);
    ck(gpu_twin_refusals() == want_refusals,
       "twin matvecs refused at load on this device differ from the expected count (stderr names each twin and shape)");
    if (g_dump && cfgs[2].available && cfgs[2].logits) {
        FILE *df = fopen(g_dump, "wb");
        size_t nf = (size_t)g_rows * (size_t)n_vocab;
        ck(df && fwrite(cfgs[2].logits, sizeof(float), nf, df) == nf, "--dump: the fast arm's logits were written");
        if (df) fclose(df);
    }

    config *ref = &cfgs[0], *ctrl = &cfgs[1], *fast = &cfgs[2];

    if (!ref->available || !fast->available) {
#ifdef RUNNER_GPU_METAL
        if (argc > 1) {
            ck(false, "named Metal fixture could not run both configurations");
            return g_fail;
        }
#endif
        printf("  mv tolerance gate  : skipped (config unavailable)\n"
               "mv-tol: %s\n", g_fail ? "FAILED" : "ok (skipped)");
        return g_fail;
    }

    if (fired == 0) {
#ifdef RUNNER_GPU_METAL
        if (argc > 1) {
            ck(false, "named Metal fixture dispatched no fast matvecs");
            return g_fail;
        }
#endif
        if (gate_no_device("mv-tol")) return 1;
        printf("  mv-fast vs scalar : the fast route never dispatched: it is "
               "Metal's (on CUDA and the CPU it never runs), or no offloaded "
               "tensor of a fast-capable type, or a CPU fallback. Skipping, not "
               "passing.\nmv-tol: ok (skipped)\n");
        return g_fail;
    }

    if (ctrl->available) {
        double floor_ = mean_abs_diff(ctrl, ref, n_vocab);
        int cd; double cw;
        top1_stats(ref, ctrl, n_vocab, &cd, &cw);
        printf("  scalar-rerun vs scalar : mean|dlogit| %.3g, top1 diff %d/%d  "
               "(determinism control; the GPU decode route is reproducible)\n",
               floor_, cd, g_rows);
        ck(floor_ == 0.0 && cd == 0,
           "the scalar GPU decode route is run-to-run deterministic");
    }

    double impl = mean_abs_diff(fast, ref, n_vocab);
    double range = mean_range(ref, n_vocab);
    double frac_of_range = range > 0 ? impl / range : DBL_MAX;

    int n_diff;
    double worst;
    top1_stats(ref, fast, n_vocab, &n_diff, &worst);

    printf("  mv-fast   vs scalar : %lu fast matvecs, mean|dlogit| %.3g = "
           "%.3g of mean logit range %.2f (limit %.3f)\n",
           fired, impl, frac_of_range, range, MV_DEV_FRAC);
    printf("  mv-fast   vs scalar : top1 diff %d/%d (limit %d), worst flip "
           "margin %.3g of range\n", n_diff, g_rows, DISAGREE_MAX, worst);

    ck(frac_of_range <= MV_DEV_FRAC,
       "fast-matvec logits stay within the deviation bound of the scalar path");

    // R6.149: which fast kernels each arm ran, and the named one's check
    printf("  fast kernels run    :");
    for (int k = 0; k < N_FAST_MV; k++)
        if (kd[2][k]) printf(" %s %lu", FAST_MV[k], kd[2][k]);
    printf("\n");
    for (int k = 0; k < N_FAST_MV; k++)
        ck(kd[0][k] == 0 && kd[1][k] == 0,
           "a scalar arm ran a fast matvec kernel: the reference is not the identity route");
    if (g_kernel) {
        int nk = -1;
        for (int k = 0; k < N_FAST_MV; k++) if (!strcmp(FAST_MV[k], g_kernel)) nk = k;
        ck(nk >= 0, "--kernel names no fast matvec kernel this gate knows");
        if (nk >= 0) {
            printf("  named kernel        : %s, %lu dispatches in the fast arm\n", g_kernel, kd[2][nk]);
            ck(kd[2][nk] > 0, "the kernel this arm names never ran in its fast arm");
        }
    }

    // R6.149: the absolute bound (tests/tol_bound.h)
    bool same = false;
    double mx = tol_max_abs_diff(fast->logits, ref->logits, (size_t)g_rows * (size_t)n_vocab, &same);
    printf("  max|dlogit|         : %.6g, %s\n", mx,
           same ? "bit-identical to scalar" : "not bit-identical to scalar");
    const tol_abs_bound *ab = g_kernel ? tol_abs_find(MV_ABS, N_MV_ABS, path, n_vocab, g_kernel,
                                                      g_batch > 1 ? "batch" : "-") : NULL;
    if (ab) {
        double bound = ab->clean_max * ab->headroom;
        printf("  absolute bound      : %.3g = clean max %.3g x %g (limit)\n", bound, ab->clean_max, ab->headroom);
        ck(mx <= bound, "the fast matvec moved a logit by more than the absolute bound for this file");
    } else {
        printf("  absolute bound      : none for this file and kernel\n");
        ck(!g_require_abs, "--require-abs: this file and kernel have no absolute bound in MV_ABS");
    }
    ck(n_diff <= DISAGREE_MAX,
       "this (format, model) combo is NOT promotable: the fast matvec and the "
       "scalar route disagree on at least one teacher-forced token");

    for (int i = 0; i < N_CFG; i++) { free(cfgs[i].logits); free(cfgs[i].top1); }
    printf(g_fail ? "mv-tol: FAILED\n" : "mv-tol: ok\n");
    return g_fail;
}
