// The tensor-core GEMM tolerance gate (suite plan "TC promotion + coverage";
// spec docs/specs/2026-07-22-tensor-core-gemm-scope.md §constraints).
//
// The TC prefill GEMM computes with fp16 weight/activation tiles and fp32
// accumulation. That is NOT bit-identical to the scalar-fp32 kernels and never
// will be, so — exactly as with the q8 KV cache (test_kv_tol.c, whose design
// this follows) — a gate demanding free-running token identity would be a gate
// that gets disabled. What a correct TC kernel genuinely has is TEACHER-FORCED
// agreement: feed every configuration the same fixed tokens at every position
// and the per-position logit difference is purely arithmetic, not drift.
//
// Configurations:
//   scalar-b64   the reference: scalar GEMMs, prompt batch 64
//   scalar-b16   the negative control: same scalar kernels, batch 16 — prompt
//                chunking only reassociates the same fp32 sums, so this is
//                legal-reassociation noise, reported as the floor
//   tc-b64       the measure: RUNNER_CUDA_TC path forced on
//
// TC engages at batch>1 only, so the perturbation under test enters through
// the PREFILL (and flows to the gated positions through the KV cache and
// residual stream) — which is exactly how it reaches production decode.
//
// The gate:
//   1. top-1 agreement at every teacher-forced position, with the kv_tol
//      near-tie escape: at most DISAGREE_MAX of positions may flip, and every
//      flip must be a genuine near-tie (margin ≤ TIE_FRAC of the logit range).
//      A flip with a decisive margin is a bug no matter what the averages say.
//   2. mean|dlogit| bounded as a fraction of the mean logit range (TC_DEV_FRAC).
//      Unlike q8-KV, the reassociation floor is NOT the yardstick here: fp16
//      activation rounding (~2^-11 relative) sits orders of magnitude above
//      fp32 reassociation noise (~2^-23), so a ratio-to-floor gate would need
//      a slack constant so large it gated nothing. The floor is still printed
//      as context; the bound is absolute, calibrated on real Q4_K models
//      (dense measured ~1e-3 of range; a layout/scale bug lands orders of
//      magnitude out, and top-1 catches everything decisive anyway).
//
// Skips (not passes) when: no GPU, no TC-capable tensor in the model, or the TC
// logits are bit-identical to scalar — bit-identity means the TC kernel never
// engaged (unresolved symbol, older PTX), and concluding "tolerant" from a
// comparison of a path with itself would be the vacuity kv_tol warns about.
//
//     ./test-tc-tol models/Llama-3.2-3B-Instruct-Q4_K_M.gguf
//     ./test-tc-tol models/Qwen3-30B-A3B-Q4_K_M.gguf 20   # cap VRAM at 20%
//
// Default model is test.gguf (F32 toy): the harness runs and self-skips.
#include "runner.h"
#include "finite_check.h"
#include "gate_gpu.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { STEPS = 64, MAX_TOK = 192, N_BATCH = 64, N_BATCH_CTRL = 16 };

#define DISAGREE_MAX 0.05   // flips allowed, as a fraction of STEPS
#define TIE_FRAC     0.02   // a flip must be within this fraction of range
#define TC_DEV_FRAC  0.005  // mean|dlogit| bound, fraction of mean range

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
}

// Same text as test_kv_tol.c and for the same reason: real text has the
// near-tie structure production sees; random ids make everything a near-tie.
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

static int g_reserve_vram_pct = 0;

// Every ggml type id the loader admits is below this; the backend answers 0
// for anything outside its own table.
enum { TYPE_N = 64 };

typedef struct {
    const char *name;
    int         tc;          // gpu_tc_force argument while this config runs
    int         n_batch;
    bool        available;
    float      *logits;      // [STEPS][n_vocab], owned
    int32_t    *top1;        // [STEPS], owned
    unsigned long disp[TYPE_N];   // TC dispatches per weight type, this run
    unsigned long disp2;          // of those, the pipelined TC2 kernels' (RUNNER_CUDA_TC2)
    unsigned long disp80;         // of those, the compute_80 kernels' (a CC >= 8.0 device)
    unsigned long dispw;          // of those, the 128-column tile's (a GEMM over 64 columns)
    unsigned long dispi8;         // of those, the int8 route's (RUNNER_CUDA_I8, R3.14)
} config;

// Which weight types the model carries in its blocks (blk.*), and which
// only elsewhere (token_embd, output). The engagement check below requires
// a dispatch for every TC-capable BLOCK type: the embedding is a host
// gather on every backend, and the output projection runs at one column
// during this gate's prefill, so neither can be required to dispatch.
static unsigned long g_block_tensors[TYPE_N];
static unsigned long g_other_tensors[TYPE_N];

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

// Range over REAL logits only: some archs (gemma4) suppress vocabulary
// entries by writing a large negative sentinel; including it makes the range
// ~1e30 and every fraction-of-range bound vacuously true.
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
    gpu_tc_force(c->tc);
    unsigned long before[TYPE_N];
    for (int t = 0; t < TYPE_N; t++) before[t] = gpu_tc_dispatches_type(t);
    unsigned long before2 = gpu_tc2_dispatches(), before80 = gpu_tc2_80_dispatches(),
                  beforew = gpu_tc2_wide_dispatches(), beforei8 = gpu_i8_dispatches();

    model_t m;
    memset(&m, 0, sizeof(m));
    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode  = GPU_AUTO;
    p.n_threads = 4;
    p.n_ctx     = n_tok + 8;
    p.n_batch   = c->n_batch;
    p.reserve_vram_pct = g_reserve_vram_pct;
    // Real-model tolerance runs share the certification GPU with other jobs.
    // Queue through the same registry contract as `--wait-for-vram 300`
    // instead of turning transient contention into a misleading skip.
    p.vram_wait_secs = 300;

    if (!model_load(&m, path, &p)) {
        fprintf(stderr, "  %-12s load failed\n", c->name);
        return false;
    }
    // The comparison is between GPU code paths; a CPU fallback would compare
    // the scalar CPU path with itself and pass vacuously.
    if (!m.gpu || m.gpu_layers < m.n_layer) {
        fprintf(stderr, "  %-12s skipped (no full GPU offload: %d/%d layers)\n",
                c->name, m.gpu_layers, m.n_layer);
        model_free(&m);
        return false;
    }

    c->logits = malloc(sizeof(float) * (size_t)STEPS * (size_t)n_vocab);
    c->top1   = malloc(sizeof(int32_t) * STEPS);
    if (!c->logits || !c->top1) { model_free(&m); return false; }

    int prefill = n_tok - STEPS;
    float *lg = NULL;
    for (int off = 0; off < prefill; off += c->n_batch) {
        int n = prefill - off < c->n_batch ? prefill - off : c->n_batch;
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
    // the offload check above is at load; a device fault mid-run releases
    // the backend and the rest of the run happens on the CPU, which would
    // compare the CPU with itself (test-gpu-identity's g_fell_back)
    if (!m.gpu) {
        fprintf(stderr, "FAIL: %s lost its GPU backend part-way (a device fault; "
                "see the gpu: lines above)\n", c->name);
        g_fail = 1;
    }
    model_free(&m);
    for (int t = 0; t < TYPE_N; t++)
        c->disp[t] = gpu_tc_dispatches_type(t) - before[t];
    c->disp2 = gpu_tc2_dispatches() - before2;
    c->disp80 = gpu_tc2_80_dispatches() - before80;
    c->dispw = gpu_tc2_wide_dispatches() - beforew;
    c->dispi8 = gpu_i8_dispatches() - beforei8;

    // anti-vacuity: a run that produced no logits proves nothing, and a
    // NaN or Inf is a defect that no tolerance may absorb (the detection
    // lives in a fast-math-free TU; see tests/finite_check.c)
    size_t n_logits = (size_t)STEPS * (size_t)n_vocab, first_bad = 0;
    size_t n_bad = count_nonfinite_f32(c->logits, n_logits, &first_bad);
    if (n_bad) {
        fprintf(stderr, "FAIL: %s produced %zu non-finite logits (first at "
                "position %zu, vocab %zu)\n", c->name, n_bad,
                first_bad / (size_t)n_vocab, first_bad % (size_t)n_vocab);
        g_fail = 1;
        return false;
    }
    double absmax = 0;
    for (size_t i = 0; i < n_logits; i++) {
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

// The engagement contract, checked before any number is compared and
// regardless of what the numbers say: the forced-off arms must not have
// dispatched the batched GEMM for any type, and the forced-on arm must
// have dispatched it for EVERY TC-capable type the model's blocks carry.
// Until 2026-09-14 engagement was one total, consulted only when the
// outputs were bit-identical: a mixed file could show TC activity that was
// entirely one format's while another format's kernel never ran, and a
// pure Q6_K model was skipped as "no TC-capable tensor" by a hand-kept
// list that had never learned the type (the v0.5.3 review's P2).
static void engagement_check(const config *cfgs, int n_cfg) {
    for (int i = 0; i < n_cfg; i++) {
        const config *c = &cfgs[i];
        if (!c->available) continue;
        unsigned long total = 0;
        for (int t = 0; t < TYPE_N; t++) total += c->disp[t];
        printf("  %-12s TC dispatches:", c->name);
        if (!total) printf(" none");
        for (int t = 0; t < TYPE_N; t++)
            if (c->disp[t]) printf(" %s=%lu", ggml_type_name(t), c->disp[t]);
        if (c->disp2) printf(" (TC2 %lu, compute_80 %lu, 128-column %lu)", c->disp2, c->disp80, c->dispw);
        if (c->dispi8) printf(" (int8 %lu)", c->dispi8);
        printf("\n");
        if (!c->tc) {
            ck(total == 0, "a forced-off arm dispatched the batched GEMM");
            continue;
        }
        for (int t = 0; t < TYPE_N; t++) {
            if (!g_block_tensors[t] || !gpu_tc_type_has_kernel(t)) continue;
            if (c->disp[t]) continue;
            fprintf(stderr, "FAIL: %s: %lu block tensors are %s, which has a "
                    "batched GEMM, and none dispatched it in the forced-on "
                    "arm\n", c->name, g_block_tensors[t], ggml_type_name(t));
            g_fail = 1;
        }
        // RUNNER_CUDA_I8=1 measures the int8 route: an arm that never ran it
        // measured the fp16 one instead
        const char *i8 = getenv("RUNNER_CUDA_I8");
        if (i8 && *i8 && strcmp(i8, "0") != 0)
            ck(c->dispi8 > 0, "RUNNER_CUDA_I8 is set and the int8 route never ran");
    }
}

// ------------------------------------------------------- the free-running arm
//
// Added 2026-08-13 after the teacher-forced arm was PROVEN insufficient. The
// TC_GEMM_32B bug (Q8_0/Q4_0 computing 16 of 64 token columns) reached this
// gate and passed it: on Phi-4-mini-instruct-q4_0, the pre-fix binary reported
// "logits BIT-IDENTICAL over 448 TC dispatches — EXACT" while the SAME binary
// on the SAME model produced different greedy text at `-b 64` and identical
// text at `-b 16`. gemma4-31B-q4_0 was promoted on exactly such a verdict.
//
// Why the teacher-forced arm can miss it: 63 of its 64 compared positions come
// from single-token forwards, which never touch the prefill GEMM, and it runs
// at a small context (n_tok + 8) rather than a production one. This arm closes
// both gaps — a long prompt through a production-sized context and batch, then
// free-running greedy decode where any prefill corruption compounds instead of
// being teacher-forced back onto the reference path.
//
// The bar is token identity. The scalar and TC prefill paths have matched
// exactly in every free-running check this project has recorded, so a
// divergence here is a finding either way: a real kernel defect, or the first
// legitimate near-tie flip, which deserves to stop a promotion and be looked at.
enum { FR_CTX = 4096, FR_GEN = 32 };

// keep: when non-NULL, the logits of every greedy step (n_gen rows of
// n_vocab, allocated here), so a divergence can be read as a margin
static int free_run(int tc, const char *path, const int32_t *toks, int n_tok,
                    int32_t *out, int n_gen, float **keep, int *n_vocab_out) {
    gpu_tc_force(tc);
    model_t m;
    memset(&m, 0, sizeof(m));
    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode  = GPU_AUTO;
    p.n_threads = 4;
    p.n_ctx     = FR_CTX;
    p.n_batch   = N_BATCH;
    p.reserve_vram_pct = g_reserve_vram_pct;
    p.vram_wait_secs = 300;
    if (!model_load(&m, path, &p)) return -1;
    if (!m.gpu || m.gpu_layers < m.n_layer) { model_free(&m); return -1; }

    float *lg = NULL;
    for (int off = 0; off < n_tok; off += N_BATCH) {
        int n = n_tok - off < N_BATCH ? n_tok - off : N_BATCH;
        lg = model_forward_batch(&m, toks + off, n, off, off + n == n_tok);
        if (off + n == n_tok && !lg) { model_free(&m); return -1; }
    }
    if (!lg) { model_free(&m); return -1; }
    int pos = n_tok;
    if (keep) {
        *keep = malloc(sizeof(float) * (size_t)n_gen * m.n_vocab);
        if (n_vocab_out) *n_vocab_out = m.n_vocab;
    }
    for (int i = 0; i < n_gen; i++) {
        int32_t t = (int32_t)argmax(lg, m.n_vocab);
        out[i] = t;
        if (keep && *keep)
            memcpy(*keep + (size_t)i * m.n_vocab, lg, sizeof(float) * m.n_vocab);
        if (i + 1 < n_gen) {
            lg = model_forward(&m, t, pos++);
            if (!lg) { model_free(&m); return -1; }
        }
    }
    model_free(&m);
    return n_gen;
}

// Runs on EVERY path that reaches a verdict, including the bit-identical one:
// that is the path the pre-fix kernel took on phi3 and gemma4, so an arm that
// skipped it would skip the case it exists for.
static void free_running_arm(const char *path, const int32_t *toks, int n_tok) {
    static int32_t fr_scalar[FR_GEN], fr_tc[FR_GEN];
    int prompt_n = n_tok - STEPS;   // a long prefill at a production ctx
    float *rows = NULL;
    int nv = 0;
    int a_ok = free_run(0, path, toks, prompt_n, fr_scalar, FR_GEN, &rows, &nv);
    int b_ok = free_run(1, path, toks, prompt_n, fr_tc, FR_GEN, NULL, NULL);
    gpu_tc_force(-1);
    if (a_ok != FR_GEN || b_ok != FR_GEN) {
        printf("  free-running   : skipped (model would not load at ctx %d)\n",
               FR_CTX);
        return;
    }
    int at = -1;
    for (int i = 0; i < FR_GEN; i++)
        if (fr_scalar[i] != fr_tc[i]) { at = i; break; }
    printf("  free-running   : %d prompt tokens, %d greedy tokens at batch %d "
           "/ ctx %d -> %s\n", prompt_n, FR_GEN, N_BATCH, FR_CTX,
           at < 0 ? "token-identical" : "DIVERGED");
    if (at >= 0) {
        printf("                   first divergence at token %d "
               "(scalar %d, tc %d)", at, fr_scalar[at], fr_tc[at]);
        // where the scalar run chose: how far its pick led the TC run's
        // pick, as a fraction of that step's logit range (the teacher-forced
        // arm's near-tie measure); the verdict stays token identity
        if (rows && nv > 0) {
            const float *r = rows + (size_t)at * nv;
            float lo = r[0], hi = r[0];
            for (int v = 1; v < nv; v++) { if (r[v] < lo) lo = r[v]; if (r[v] > hi) hi = r[v]; }
            double gap = (double)r[fr_scalar[at]] - r[fr_tc[at]];
            printf(", scalar margin %.3g = %.3g of range %.2f", gap,
                   hi > lo ? gap / (hi - lo) : 0.0, (double)(hi - lo));
        }
        printf("\n");
    }
    free(rows);
    ck(at < 0, "TC and scalar free-running greedy output agree at the "
               "production batch and context");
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

// Which tensors reach a GEMM: a matrix, two or more dimensions above 1. A converter may pad a vector out to four
// dimensions -- Unsloth's Muse-Glimmer-1.5 GGUFs store every norm as [6656,1,1,1] or [128,1,1,1] -- and n_dims
// alone counted those 312 F32 vectors as block GEMMs that could never dispatch. A matrix padded the same way
// ([K,N,1,1]) and an expert stack ([K,N,E], padded or not) are still matrices.
static bool tc_is_matrix(const gguf_tensor *t) {
    int wide = 0;
    for (uint32_t d = 0; d < t->n_dims && d < 4; d++)
        if (t->ne[d] > 1) wide++;
    return wide >= 2;
}

// Which matrices are a product at all. A gated-DeltaNet (or Mamba) block's ssm_conv1d.weight, [kernel, channels]
// ([4,10240] on Qwen 3.8 27B's dense trunk), holds depthwise convolution taps: the recurrence's short convolution
// applies them channel by channel and never as a GEMM, so counting them read as 48 F32 block matrices that never
// dispatched while every numeric criterion passed. Only that tensor, by its own name: the shape alone is a matrix's
// (a [4,N] projection is still one), and a name that merely shares the prefix is not the convolution's.
static bool tc_reaches_gemm(const gguf_tensor *t) {
    static const char conv[] = ".ssm_conv1d.weight";
    const size_t n = strnlen(t->name, sizeof t->name), k = sizeof conv - 1;
    if (n >= k && !memcmp(t->name + n - k, conv, k)) return false;
    return tc_is_matrix(t);
}

// The engagement check's denominators: the matrices per type that reach a GEMM, in a block or outside one. True when
// a block holds one of a type the backend has a batched GEMM for (the gate measures nothing otherwise).
static bool tc_count_tensors(const gguf_tensor *ts, uint64_t n, unsigned long *block, unsigned long *other) {
    bool has_tc_type = false;
    for (uint64_t i = 0; i < n; i++) {
        int t = (int)ts[i].type;
        if (t < 0 || t >= TYPE_N) continue;
        bool in_block = strncmp(ts[i].name, "blk.", 4) == 0;
        // Only matrices reach a GEMM: a block's norm vectors are F32 on
        // every fixture, and Metal has an F32 tiled kernel, so counting them
        // here read as "F32 block tensors never dispatched" on that backend
        // (found 2026-09-17 when the leg first ran on a Mac). A vector padded
        // with singleton dimensions is still a vector (tc_is_matrix), and a
        // block's depthwise convolution taps are no product (tc_reaches_gemm).
        if (!tc_reaches_gemm(&ts[i])) continue;
        if (in_block) block[t]++; else other[t]++;
        if (in_block && gpu_tc_type_has_kernel(t)) has_tc_type = true;
    }
    return has_tc_type;
}

// `--self-test`: the rules above on the shapes and names the published files carry; no GPU, no model
static int tc_matrix_self_test(void) {
    static const struct { const char *name; uint32_t n_dims; uint64_t ne[4]; bool matrix, gemm; const char *what; } C[] = {
        { "blk.0.attn_norm.weight", 1, { 6656, 1, 1, 1 },     false, false, "a norm vector" },
        { "blk.0.attn_norm.weight", 4, { 6656, 1, 1, 1 },     false, false, "a norm vector padded to four dimensions (Unsloth)" },
        { "blk.0.attn_q_norm.weight", 4, { 128, 1, 1, 1 },    false, false, "a QK-norm vector padded to four dimensions (Unsloth)" },
        { "blk.0.attn_norm.weight", 2, { 1, 6656, 1, 1 },     false, false, "a vector stored as a column" },
        { "blk.0.ffn_up.weight", 2, { 6656, 19968, 1, 1 },    true,  true,  "a matrix" },
        { "blk.0.ffn_up.weight", 4, { 6656, 19968, 1, 1 },    true,  true,  "a matrix padded to four dimensions" },
        { "blk.0.ffn_up_exps.weight", 3, { 2048, 768, 128, 1 }, true, true, "an expert stack" },
        { "blk.0.ffn_up_exps.weight", 4, { 2048, 768, 1, 128 }, true, true, "an expert stack padded inside" },
        { "blk.7.ssm_conv1d.weight", 2, { 4, 10240, 1, 1 },   true,  false, "depthwise convolution taps (Qwen 3.8 27B)" },
        { "blk.7.ssm_conv1d.weight", 4, { 4, 10240, 1, 1 },   true,  false, "the taps padded to four dimensions" },
        // near matches: the taps' shape under a product's name, and names that only share part of the taps'
        { "blk.7.attn_qkv.weight", 2, { 4, 10240, 1, 1 },     true,  true,  "a [4,N] matrix under a product's name" },
        { "blk.7.ssm_conv1d_proj.weight", 2, { 4, 10240, 1, 1 }, true, true, "a name extending the taps' prefix" },
        { "blk.7.ssm_conv1d.weight_x", 2, { 4, 10240, 1, 1 }, true,  true,  "a name extending the taps' suffix" },
        { "blk.7.ssm_in.weight", 2, { 5120, 10240, 1, 1 },    true,  true,  "the block's input projection" },
        { "blk.7.ssm_conv1d.bias", 1, { 10240, 1, 1, 1 },     false, false, "the taps' bias, a vector" },
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof C / sizeof *C; i++) {
        gguf_tensor t = { .n_dims = C[i].n_dims };
        memcpy(t.ne, C[i].ne, sizeof t.ne);
        snprintf(t.name, sizeof t.name, "%s", C[i].name);
        const bool matrix = tc_is_matrix(&t), gemm = tc_reaches_gemm(&t);
        printf("  %-52s %s%s\n", C[i].what, matrix ? "matrix" : "vector", gemm ? ", a GEMM" : "");
        if (matrix != C[i].matrix) {
            fprintf(stderr, "FAIL: %s read as a %s\n", C[i].what, matrix ? "matrix" : "vector");
            bad++;
        }
        if (gemm != C[i].gemm) {
            fprintf(stderr, "FAIL: %s read as %s\n", C[i].what, gemm ? "a GEMM" : "no GEMM");
            bad++;
        }
    }
    // the rule this replaced (n_dims >= 2) read the padded vector as a matrix
    gguf_tensor padded = { .n_dims = 4, .ne = { 6656, 1, 1, 1 } };
    if (!(padded.n_dims >= 2) || tc_is_matrix(&padded)) { fprintf(stderr, "FAIL: padded vector control\n"); bad++; }
    // and the matrix rule alone counts the taps as a GEMM, which this rule exists to stop
    gguf_tensor taps = { .n_dims = 2, .ne = { 4, 10240, 1, 1 }, .name = "blk.7.ssm_conv1d.weight" };
    if (!tc_is_matrix(&taps) || tc_reaches_gemm(&taps)) { fprintf(stderr, "FAIL: convolution taps control\n"); bad++; }
    // the counts the engagement check holds, on one gated-DeltaNet block as Qwen 3.8 27B lays it out: the F32 taps
    // and norm stay out, the block's projections and the output head go in
    gguf_tensor block[] = {
        { .name = "blk.0.ssm_conv1d.weight", .type = T_F32,  .n_dims = 2, .ne = { 4, 10240, 1, 1 } },
        { .name = "blk.0.ssm_conv1d.bias",   .type = T_F32,  .n_dims = 1, .ne = { 10240, 1, 1, 1 } },
        { .name = "blk.0.attn_norm.weight",  .type = T_F32,  .n_dims = 1, .ne = { 5120, 1, 1, 1 } },
        { .name = "blk.0.ssm_in.weight",     .type = T_Q4_K, .n_dims = 2, .ne = { 5120, 10240, 1, 1 } },
        { .name = "blk.0.ssm_out.weight",    .type = T_Q4_K, .n_dims = 2, .ne = { 4096, 5120, 1, 1 } },
        { .name = "blk.0.attn_qkv.weight",   .type = T_F32,  .n_dims = 2, .ne = { 4, 10240, 1, 1 } },
        { .name = "output.weight",           .type = T_Q6_K, .n_dims = 2, .ne = { 5120, 248320, 1, 1 } },
    };
    unsigned long nb[TYPE_N] = { 0 }, no[TYPE_N] = { 0 };
    tc_count_tensors(block, sizeof block / sizeof *block, nb, no);
    printf("  one DeltaNet block: F32 %lu, Q4_K %lu block matrices; Q6_K %lu outside\n", nb[T_F32], nb[T_Q4_K],
           no[T_Q6_K]);
    if (nb[T_F32] != 1 || nb[T_Q4_K] != 2 || no[T_Q6_K] != 1) {
        fprintf(stderr, "FAIL: the block's counts (want F32 1: the [4,N] projection, not the taps; Q4_K 2; Q6_K 1)\n");
        bad++;
    }
    printf(bad ? "tc-tol self-test: FAILED\n" : "tc-tol self-test: ok\n");
    return bad ? 1 : 0;
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    // `--types`: the weight types this backend carries a batched GEMM for,
    // straight from its kernel table, so a test can hold the list to what
    // the promotion story claims (Q6_K went missing from the gate's own
    // list for five weeks).
    if (argc > 1 && strcmp(argv[1], "--types") == 0) {
        printf("tc-types:");
        for (int t = 0; t < TYPE_N; t++)
            if (gpu_tc_type_has_kernel(t)) printf(" %s", ggml_type_name(t));
        printf("\n");
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--self-test") == 0) return tc_matrix_self_test();
    const char *path = argc > 1 ? argv[1] : "test.gguf";
    if (argc > 2) g_reserve_vram_pct = atoi(argv[2]);

    f16_init();

    gguf_file gf;
    if (!gguf_open(&gf, path)) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    // Without at least one BLOCK tensor of a type the backend has a batched
    // GEMM for, the TC and scalar paths are the same code and the gate would
    // measure nothing. The backend answers which types those are.
    bool has_tc_type = tc_count_tensors(gf.tensors, gf.n_tensors, g_block_tensors, g_other_tensors);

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

    printf("tc-tol: %s | %d tokens, %d teacher-forced positions\n",
           path, n_tok, STEPS);
    if (!has_tc_type) {
        printf("  skipped: no block tensor of a type this backend has a "
               "batched GEMM for (");
        for (int t = 0, n = 0; t < TYPE_N; t++)
            if (gpu_tc_type_has_kernel(t)) printf("%s%s", n++ ? "/" : "", ggml_type_name(t));
        printf(")\n" "tc-tol: ok (skipped)\n");
        return 0;
    }

    enum { N_CFG = 3 };
    config cfgs[N_CFG] = {
        { "scalar-b64", 0, N_BATCH,      false, NULL, NULL, {0}, 0, 0, 0, 0 },
        { "scalar-b16", 0, N_BATCH_CTRL, false, NULL, NULL, {0}, 0, 0, 0, 0 },
        { "tc-b64",     1, N_BATCH,      false, NULL, NULL, {0}, 0, 0, 0, 0 },
    };

    int n_vocab = 0;
    {
        model_t probe;
        memset(&probe, 0, sizeof(probe));
        model_params p;
        memset(&p, 0, sizeof(p));
        p.gpu_mode = GPU_OFF;
        p.n_threads = 4;
        p.n_ctx = n_tok + 8;
        p.n_batch = N_BATCH;
        if (!model_load(&probe, path, &p)) {
            fprintf(stderr, "cannot load %s\n", path);
            return 1;
        }
        n_vocab = probe.n_vocab;
        model_free(&probe);
    }

    for (int i = 0; i < N_CFG; i++)
        run_config(&cfgs[i], path, toks, n_tok, n_vocab);
    gpu_tc_force(-1);

    config *ref = &cfgs[0], *ctrl = &cfgs[1], *tc = &cfgs[2];

    if (!ref->available || !tc->available) {
        printf("  tc tolerance gate  : skipped (GPU or config unavailable)\n"
               "tc-tol: %s\n", g_fail ? "FAILED" : "ok (skipped)");
        return g_fail;
    }
    engagement_check(cfgs, N_CFG);

    double impl = mean_abs_diff(tc, ref, n_vocab);

    // Bit-identity has TWO causes and they demand opposite verdicts:
    //   (a) the TC kernel never launched (unresolved symbol, older PTX) —
    //       comparing a path with itself must not read as tolerance; or
    //   (b) it launched and matched the scalar path EXACTLY, which is the
    //       strongest result this gate can produce.
    // Until 2026-08-09 both were reported as (a), because engagement was
    // inferred from "the outputs differ". Q8_0 is case (b): on
    // Qwen3-4B-Q8_0 the TC GEMM dispatches and the logits are bit-identical,
    // so a genuine perfect score was being recorded as "skipped, not passing".
    // Ask the engine how many times it dispatched instead of guessing.
    if (impl == 0.0) {
        unsigned long fired = 0;
        for (int t = 0; t < TYPE_N; t++) fired += tc->disp[t];
        if (fired == 0) {
            if (gate_no_device("tc-tol")) return 1;
            printf("  tc-b64 vs scalar-b64 : logits BIT-IDENTICAL and the TC "
                   "GEMM never dispatched — skipping, not passing\n"
                   "tc-tol: ok (skipped)\n");
            return g_fail;
        }
        printf("  tc-b64 vs scalar-b64 : logits BIT-IDENTICAL over %lu TC "
               "dispatches — EXACT, 0 top-1 flips by construction\n", fired);
        // Bit-identity here is NOT sufficient on its own — proven 2026-08-13.
        free_running_arm(path, toks, n_tok);
        printf(g_fail ? "tc-tol: FAILED\n" : "tc-tol: ok (exact)\n");
        return g_fail;
    }

    double range = mean_range(ref, n_vocab);
    double frac_of_range = range > 0 ? impl / range : DBL_MAX;
    if (ctrl->available) {
        double floor_ = mean_abs_diff(ctrl, ref, n_vocab);
        printf("  scalar-b16 vs scalar-b64 : mean|dlogit| %.3g   "
               "(fp32 reassociation floor; context, not the gate)\n", floor_);
    }

    int n_diff;
    double worst;
    top1_stats(ref, tc, n_vocab, &n_diff, &worst);
    double flip_frac = (double)n_diff / STEPS;

    // %.3g, not fixed decimals: a clean run's fraction is ~6e-05, which %.3g
    // printed as 0.00006 (one digit), too coarse to compare runs by (R6.157)
    printf("  tc-b64     vs scalar-b64 : mean|dlogit| %.3g = %.3g of mean "
           "logit range %.3g (limit %.3g)\n", impl, frac_of_range, range,
           TC_DEV_FRAC);
    printf("  tc-b64     vs scalar-b64 : top1 diff %d/%d (%.1f%%, limit "
           "%.0f%%), worst margin %.3g of range (limit %.3g)\n",
           n_diff, STEPS, 100.0 * flip_frac, 100.0 * DISAGREE_MAX,
           worst, TIE_FRAC);

    ck(frac_of_range <= TC_DEV_FRAC,
       "TC logits stay within the deviation bound of the scalar path");
    ck(flip_frac <= DISAGREE_MAX,
       "TC and scalar pick the same token at nearly every position");
    ck(worst <= TIE_FRAC,
       "every TC/scalar token disagreement is a near-tie, not a decision");

    free_running_arm(path, toks, n_tok);

    for (int i = 0; i < N_CFG; i++) { free(cfgs[i].logits); free(cfgs[i].top1); }
    printf(g_fail ? "tc-tol: FAILED\n" : "tc-tol: ok\n");
    return g_fail;
}
