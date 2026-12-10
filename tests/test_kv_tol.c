// Phase 8: a SOUND correctness gate for the q8_0 KV cache on the GPU.
//
// The gate this replaces asserted that a free-running greedy generation with
// a q8 cache produced token-identical text on GPU and CPU. That gate cannot
// be made to pass, and — more importantly — it was never measuring what it
// claimed to measure:
//
//   * Free-running generation feeds its own argmax back in. One last-ulp
//     difference at one near-tie changes the next token, which changes every
//     token after it. So the metric is not "how wrong is the kernel" but
//     "how many near-ties did this prompt happen to contain", which is a
//     property of the prompt and the model, not of the code under test.
//   * q8_0's step is amax/127 per 32-value block, roughly 15x coarser than
//     fp16 near the same magnitude. Reassociation noise that fp16 absorbs
//     silently can move a q8 value by a whole quantization level. This is
//     not hypothetical: on gemma-3-4b the same divergence reproduces with no
//     GPU involved at all, CPU-only, purely by changing -b 64 to -b 1.
//
// So token identity under q8 is not a property the implementation can have,
// and a gate that demands it is a gate that will be disabled.
//
// What this test measures instead is TEACHER-FORCED agreement. Every
// configuration is fed the *same* fixed token sequence at every position, so
// no configuration is ever reacting to its own earlier divergence, and the
// difference between two logit vectors at a given position is purely numeric.
//
// The tolerance is not a magic constant, and it is not a guess about how
// close two q8 implementations "ought" to be. It is calibrated against a
// NEGATIVE CONTROL: the CPU q8 path compared against *itself*, run with a
// different prompt batch size.
//
//     reassoc = mean|q8_cpu(b=1) - q8_cpu(b=64)|    no GPU involved at all
//     impl    = mean|q8_gpu      - q8_cpu(b=64)|
//
// Changing the batch size only reassociates the same sums — it is a
// mathematically equivalent computation, so `reassoc` is pure floating-point
// noise passed through the quantizer. It is the floor: no faithful q8
// implementation can do better, because q8's step is ~15x coarser than fp16
// and last-ulp input differences therefore reach the logits amplified.
//
// The gate is that the GPU differs from the CPU by no more than a small
// multiple of what the CPU already differs from itself. That is a property a
// correct implementation genuinely has, it needs no per-model tuning, and a
// layout bug, a wrong scale, or a mis-sliced head cannot satisfy it — those
// produce differences orders of magnitude above the reassociation floor.
//
// mean|q8_cpu - f16_cpu| (the inherent cost of the format) is reported too,
// as context for how large all of these numbers are, but it is deliberately
// NOT the gate: the GPU/CPU gap is a sizeable fraction of it for exactly the
// amplification reason above, and a gate demanding otherwise would be the
// same mistake as demanding token identity, one level down.
//
// The f16 invariant is checked the strict way, unchanged: f16 GPU must be
// token-identical to f16 CPU. That one IS a property the implementation has
// and must keep.
//
//     ./test-kv-tol models/Qwen3-4B-Q4_K_M.gguf
//     ./test-kv-tol models/Qwen3-4B-Q4_K_M.gguf 20   # cap VRAM at 20%
//     ./test-kv-tol models/Qwen3-4B-Q4_K_M.gguf --windows 8   # a real file's form
//                                                  (see WINDOWS below)
//
// Default model is test.gguf, whose head_dim is not a multiple of 32, so the
// q8 half self-skips there and `make test` still exercises the harness.
#include "runner.h"
#include "gate_gpu.h"
#include "kv_straddle.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// 192 tokens keeps the toy test.gguf (256 training positions) off the YaRN
// path, so `make test` measures the plain rope. N_BATCH must divide the
// prefill the same way for every configuration, or the comparison would be
// measuring batch reassociation instead of the cache format.
enum { STEPS = 64, MAX_TOK = 192, N_BATCH = 64 };

// How many times the reassociation floor the GPU is allowed to sit at. The
// GPU reorders far more than a batch-size change does (different thread
// counts, different accumulation trees, fused multiply-adds in different
// places), so demanding 1.0x would be wrong; but a real layout or scale bug
// lands orders of magnitude out, not at 3x.
#define REASSOC_SLACK  3.0
// FLOOR_EPS: the reassociation floor is measured, and on a model whose head
// is a single cache block (the 2-layer fixture: head_dim 16, one fp4 block)
// the CPU's batch-1 and batch-N runs are numerically IDENTICAL, so the floor
// is 0 and any rounding-level GPU difference divides to infinity. A mean
// |dlogit| below this is the two runs agreeing to fp32 rounding, and the
// ratio is taken against it rather than against zero.
#define FLOOR_EPS      1e-5
// Every ratio below divides by max(floor, FLOOR_EPS). When the clamp is in
// force the measured floor is not the denominator, so "x the floor" would be
// untrue (a floor of 3.2e-10 and a device of 3.8e-8 read "0.00x the floor"):
// the line then names the clamp and prints the measured floor beside it.
static const char *ratio_text(char *buf, size_t n, double ratio, double floor) {
    if (floor > FLOOR_EPS) snprintf(buf, n, "%.2fx the floor", ratio);
    else snprintf(buf, n, "%.2fx the clamp %g (the measured floor %.3g is below it)", ratio, FLOOR_EPS, floor);
    return buf;
}
// TIE_FRAC: a top-1 disagreement is only excusable if the two candidates were
// within this fraction of the logit range of each other — i.e. a genuine
// near-tie. A disagreement with a decisive margin is a bug no matter what the
// average error looks like.
#define TIE_FRAC       0.02
// and near-ties must stay rare even so
#define DISAGREE_MAX   0.05
// TOP1_SLACK: the two limits above are the bar for a well-behaved format. On a
// format that is chaotic for a given model (fp4 on Qwen2.5-1.5B moves 61 of 64
// decisions against f16; on Llama-3.2-1B the CPU flips 5 of 64 against ITSELF
// under a batch-size change with a worst margin of 0.0305) the fixed numbers
// sit below the CPU's own flip rate, and a GPU that agrees with the CPU as
// well as the CPU agrees with itself would fail them for no reason. So, as
// the magnitude criterion already does, the GPU-vs-CPU top-1 checks are also
// taken against the measured CPU-vs-CPU floor: the limit is the larger of the
// fixed bar and TOP1_SLACK times the floor's own flip rate / worst margin. A
// well-behaved format (q8: 2 of 64, 0.0020) never sees the relaxation. The
// q8-vs-f16 tie check is the FORMAT's contract and stays fixed.
//
// The top-1 COUNT is gated only while the CPU never flips against itself
// (nd_b1 == 0): then a GPU that flips more than the fixed bar is showing a
// systematic bias. Once the CPU itself flips under reassociation the count of
// 64 coin flips is a noisy statistic (measured: CUDA fp4 on Qwen2.5-1.5B
// flipped 11 of 64 against a CPU that flipped 4 against itself, while the
// mean KL sat at 1.07x the floor), so the mean-KL ratio and the worst-margin
// check carry the gate and the count is reported.
#define TOP1_SLACK     2.0
// WINDOWS (--windows N, default 1; R6.156): the near-tie check compares the
// device's worst margin with twice the CPU floor's worst margin, and on one
// window that floor is ONE draw of a worst-of-64: batch widths 1, 2 and 4 give
// the same bits, batch 8 equals the batch-64 reference, and the thread count
// changes nothing, so no other floor sample exists. On a real file the floor's
// single draw failed a tier-1 row whose device sat at 0.9 to 1.7x the CPU's
// distance from itself. Over eight windows the device flipped about as often
// as the CPU does against itself (303 against 307 flips on five files), and
// that row's fp4 worst lay below the CPU's own.
// With N windows every configuration runs the text N times, window w rotated
// by w/N of its length after BOS (window 0 is the text as before), and every
// figure is taken over all N x 64 positions: the means, the counts and both
// worst margins. The formula and its constants do not change, and nothing is
// fitted. One check keeps window 0 as its sample: the q8 CPU format check
// below compares a fixed bar with a worst margin and has no floor term, so
// pooling would tighten that bar in effect; its pooled figure is printed, not
// gated. A real file runs --windows 8; the toy fixture stays at one window,
// where its absolute bounds were measured. The windows are rotations of one
// short text: they share its content and differ in context and position.
static int g_windows = 1;
static int g_npos = STEPS;   // teacher-forced positions over all windows
// FIX_*: absolute bounds on mean |dlogit| for the CUDA f16 and fp4 arms on the
// default fixture (test.gguf), each a headroom times the arm's clean maximum;
// the derivation is at the check, below the fp4 arms (R6.157).
#define FIX_F16_CLEAN_MAX  1.65938636e-07
#define FIX_F16_HEADROOM   10.0
#define FIX_F16_BOUND      1.66e-06
#define FIX_FP4_CLEAN_MAX  3.17363787e-08
#define FIX_FP4_HEADROOM   100.0
#define FIX_FP4_BOUND      3.18e-06

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
}

// Natural text, not random ids: the near-tie structure of a real logit
// distribution is what production actually sees, and random token ids produce
// a flat confused distribution where everything is a near-tie.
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

// Percent of total VRAM the GPU configs may use (0 = take all free VRAM,
// the normal behavior). Settable so the gate can run on a shared GPU without
// starving whatever else is on it.
static int g_reserve_vram_pct = 0;

typedef struct {
    const char *name;
    bool        kv_q8;
    bool        kv_fp4;
    bool        kv_split;    // --kv k8v4: K q8_0, V fp4
    bool        kv_f32;      // --kv f32: K and V rows unrounded (R6.33 on the GPU)
    int         gpu_mode;
    int         n_batch;     // prompt batch size; varying it only reassociates
    bool        available;   // config actually ran as requested
    float      *logits;      // [g_npos][n_vocab], owned (window w at w * STEPS)
    int32_t    *top1;        // [g_npos], owned
    unsigned long tiled, gqa, mla;   // attention route dispatches during this config's run
} config;

// R6.161.1: the KV tap of the configuration being run (NULL: none); see the
// straddle stage in main
static kvs_capture *g_run_cap;

static model_params params_for(const config *c, int n_ctx) {
    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode  = c->gpu_mode;
    p.n_threads = 4;
    p.n_ctx     = n_ctx;
    p.n_batch   = c->n_batch;
    p.kv_q8     = c->kv_q8;
    p.kv_fp4    = c->kv_fp4;
    p.kv_split  = c->kv_split;
    p.kv_f32    = c->kv_f32;
    p.reserve_vram_pct = g_reserve_vram_pct;
    if (g_run_cap) p.kv_tap = &g_run_cap->tap;
    return p;
}

static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

// Second-best value, used to size the margin at a disagreement.
static float top2_gap(const float *v, int n, int best) {
    float second = -FLT_MAX;
    for (int i = 0; i < n; i++)
        if (i != best && v[i] > second) second = v[i];
    return v[best] - second;
}

static float logit_range(const float *v, int n) {
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    return hi - lo;
}

// Teacher-forced sweep: position i always sees the real token i, never this
// configuration's own prediction. That is what makes the per-position logit
// comparison below a comparison of arithmetic rather than of drift.
// --windows: window w of g_windows, the text (n_text tokens, BOS first) rotated
// by w / g_windows of its length after BOS; window 0 is base unchanged
static void window_tokens(const int32_t *base, int n_text, int w, int32_t *out) {
    int per = (n_text < MAX_TOK ? n_text : MAX_TOK) - 1;
    int shift = per > 1 ? (w * per) / g_windows : 0;
    out[0] = base[0];
    for (int i = 1; i < MAX_TOK; i++)
        out[i] = shift ? base[1 + ((i - 1 + shift) % per)] : base[i];
}

// A configuration that could not run as asked on this host is a skip (the
// asked/got check below); one that loaded and then failed is a FAILURE. Until
// R6.152.8 both read "skipped" in the checks below, so a load or forward that
// failed passed the gate (named in R6.156's read).
static bool config_failed(config *c, model_t *m, const char *what) {
    fprintf(stderr, "FAIL: %s: %s\n", c->name, what);
    g_fail = 1;
    if (m) model_free(m);
    return false;
}

// One window (win) of a configuration: its STEPS rows land at win * STEPS.
static bool run_config(config *c, const char *path, const int32_t *toks,
                       int n_tok, int n_vocab, int win) {
    model_t m;
    memset(&m, 0, sizeof(m));
    model_params p = params_for(c, n_tok + 8);
    if (!model_load(&m, path, &p)) return config_failed(c, NULL, "the load failed");
    // Did we get the configuration we asked for? q8 silently falls back to
    // f16 when head_dim is not block-aligned or the backend lacks kernels,
    // and asking for a GPU on a CPU-only build is not an error either.
    bool got_q8  = m.kv_q8;
    bool got_fp4 = m.kv_fp4;
    bool got_split = m.kv_split;
    bool got_f32 = m.kv_f32;
    bool got_gpu = m.gpu != NULL && m.gpu_layers > 0;

    // Cross-platform safety invariant, checked on every platform including
    // the ones whose backend cannot do q8 at all. A backend that reports no
    // q8 attention kernels must never end up with a q8 cache while it is
    // running layers: those kernels would read q8_0 blocks as fp16 and return
    // fluent, plausible, wrong text — the one failure mode no downstream test
    // would catch. This is the assertion that makes metal.m's
    // gpu_kv_q8_ok()==false a guarantee rather than a stub nobody checks.
    ck(!(got_q8 && got_gpu && !gpu_kv_q8_ok()),
       "a backend without q8 attention kernels never runs a q8 KV cache");
    ck(!(got_fp4 && got_gpu && !gpu_kv_fp4_ok()),
       "a backend without fp4 attention kernels never runs an fp4 KV cache");
    ck(!(got_split && got_gpu && !(gpu_kv_q8_ok() && gpu_kv_fp4_ok())),
       "a backend without both q8 and fp4 kernels never runs a k8v4 KV cache");
    ck(!(got_split && (got_q8 || got_fp4)),
       "the k8v4 split is its own layout, never combined with q8 or fp4");
    // the f32 twin: before R6.33 the CUDA kernels and cuda.c's row-width
    // sites read a kind 3 as q8_0, and only the refusals kept one away
    ck(!(got_f32 && got_gpu && !gpu_kv_f32_ok()),
       "a backend without f32 attention kernels never runs an f32 KV cache");
    ck(!(got_f32 && (got_q8 || got_fp4 || got_split)),
       "the f32 cache is its own layout, never combined with q8, fp4 or k8v4");

    if (c->kv_q8 != got_q8 || c->kv_fp4 != got_fp4 || c->kv_split != got_split ||
        c->kv_f32 != got_f32 || (c->gpu_mode == GPU_AUTO) != got_gpu) {
        if (c->gpu_mode == GPU_AUTO && !got_gpu && gate_no_device("kv-tol"))
            ck(false, "a GPU config fell back to the CPU: its kernel module did not load");
        fprintf(stderr, "  %-12s skipped (asked kv_q8=%d kv_fp4=%d k8v4=%d f32=%d gpu=%d, got "
                "kv_q8=%d kv_fp4=%d k8v4=%d f32=%d gpu=%d/%d layers)\n", c->name, (int)c->kv_q8,
                (int)c->kv_fp4, (int)c->kv_split, (int)c->kv_f32, c->gpu_mode == GPU_AUTO,
                (int)got_q8, (int)got_fp4, (int)got_split, (int)got_f32,
                m.gpu_layers, m.n_layer);
        model_free(&m);
        return false;
    }

    if (win == 0) {
        c->logits = malloc(sizeof(float) * (size_t)g_npos * (size_t)n_vocab);
        c->top1   = malloc(sizeof(int32_t) * (size_t)g_npos);
    }
    if (!c->logits || !c->top1) return config_failed(c, &m, "out of memory for its logits");
    float   *wl  = c->logits + (size_t)win * STEPS * (size_t)n_vocab;   // this window's rows
    int32_t *wt1 = c->top1 + (size_t)win * STEPS;

    unsigned long tiled0 = gpu_attn_tiled_dispatches(), gqa0 = gpu_attn_dec_gqa_dispatches(),
                  mla0 = gpu_attn_dec_mla_dispatches();
    // Prefill in n_batch-sized chunks: model_forward_batch processes at most
    // n_batch tokens per call, and only the final chunk needs logits.
    int prefill = n_tok - STEPS;
    float *lg = NULL;
    for (int off = 0; off < prefill; off += c->n_batch) {
        int n = prefill - off < c->n_batch ? prefill - off : c->n_batch;
        lg = model_forward_batch(&m, toks + off, n, off, off + n == prefill);
        if (off + n == prefill && !lg) return config_failed(c, &m, "the prefill returned no logits");
    }
    if (!lg) return config_failed(c, &m, "the prefill returned no logits");
    memcpy(wl, lg, sizeof(float) * (size_t)n_vocab);
    wt1[0] = (int32_t)argmax(lg, n_vocab);

    for (int s = 1; s < STEPS; s++) {
        // feed the REAL token at prefill+s-1, not our own argmax
        lg = model_forward(&m, toks[prefill + s - 1], prefill + s - 1);
        if (!lg) return config_failed(c, &m, "a decode step returned no logits");
        memcpy(wl + (size_t)s * n_vocab, lg,
               sizeof(float) * (size_t)n_vocab);
        wt1[s] = (int32_t)argmax(lg, n_vocab);
    }
    c->tiled += gpu_attn_tiled_dispatches() - tiled0;
    c->gqa += gpu_attn_dec_gqa_dispatches() - gqa0;
    c->mla += gpu_attn_dec_mla_dispatches() - mla0;
    // A device forward that fails releases the backend and the sweep goes on
    // on the CPU, so a GPU arm can end as a CPU arm and agree with the CPU
    // perfectly. It came up on the GPU at load; it must still be there.
    // (R6.33: an f32 cache on deepseek2 launched a zero-block store grid and
    // passed every check this way.)
    if (c->gpu_mode == GPU_AUTO && (m.gpu_lost || m.gpu == NULL)) {
        fprintf(stderr, "FAIL: %s lost the GPU during its sweep and finished on the CPU (%s)\n",
                c->name, m.route_fallback[0] ? m.route_fallback : "no reason recorded");
        g_fail = 1;
        model_free(&m);
        return false;
    }
    if (g_run_cap && !kvs_capture_take(g_run_cap, &m)) {
        fprintf(stderr, "FAIL: %s: the KV tap's stored rows could not be captured\n", c->name);
        g_fail = 1;
        model_free(&m);
        return false;
    }
    model_free(&m);

    // Anti-vacuity guard. Every comparison below is a *difference* between two
    // configurations, and differences between two degenerate runs are zero —
    // which reads as a perfect pass. So refuse to draw any conclusion from a
    // configuration that did not actually produce logits.
    double absmax = 0;
    for (size_t i = 0; i < (size_t)STEPS * (size_t)n_vocab; i++) {
        double a = fabs((double)wl[i]);
        if (a > absmax) absmax = a;
    }
    if (absmax < 1e-6) {
        fprintf(stderr, "FAIL: %s produced all-zero logits — this "
                "configuration measured nothing\n", c->name);
        g_fail = 1;
        return false;
    }

    c->available = true;
    return true;
}

// mean absolute logit difference over every position and every vocab entry
// mean KL(a || b) over the teacher-forced positions, softmax in double: the
// distribution-level twin of mean_abs_diff. A top-1 count over 64 positions is
// a noisy statistic on a chaotic format; the KL between two implementations
// against the KL between the CPU and itself under reassociation is not.
static double mean_kld(const config *a, const config *b, int n_vocab) {
    double tot = 0;
    for (int s = 0; s < g_npos; s++) {
        const float *la = a->logits + (size_t)s * n_vocab, *lb = b->logits + (size_t)s * n_vocab;
        double ma = -1e300, mb = -1e300;
        for (int i = 0; i < n_vocab; i++) { if (la[i] > ma) ma = la[i]; if (lb[i] > mb) mb = lb[i]; }
        double za = 0, zb = 0;
        for (int i = 0; i < n_vocab; i++) { za += exp((double)la[i] - ma); zb += exp((double)lb[i] - mb); }
        double kl = 0;
        for (int i = 0; i < n_vocab; i++) {
            double lpa = (double)la[i] - ma - log(za), lpb = (double)lb[i] - mb - log(zb);
            kl += exp(lpa) * (lpa - lpb);
        }
        tot += kl;
    }
    return tot / g_npos;
}

static double mean_abs_diff(const config *a, const config *b, int n_vocab) {
    double sum = 0;
    size_t n = (size_t)g_npos * (size_t)n_vocab;
    for (size_t i = 0; i < n; i++)
        sum += fabs((double)a->logits[i] - (double)b->logits[i]);
    return sum / (double)n;
}

// how often the two configs' argmax differs, and the worst margin at which
// they disagreed (as a fraction of the logit range at that position)
// over the first npos positions (STEPS: window 0 alone; g_npos: every window)
static void top1_stats_n(const config *a, const config *b, int n_vocab,
                         int npos, int *n_diff, double *worst_frac) {
    *n_diff = 0;
    *worst_frac = 0.0;
    for (int s = 0; s < npos; s++) {
        if (a->top1[s] == b->top1[s]) continue;
        (*n_diff)++;
        const float *row = a->logits + (size_t)s * n_vocab;
        float gap   = top2_gap(row, n_vocab, a->top1[s]);
        float range = logit_range(row, n_vocab);
        double frac = range > 0 ? (double)gap / (double)range : 0.0;
        if (frac > *worst_frac) *worst_frac = frac;
    }
}

static void top1_stats(const config *a, const config *b, int n_vocab,
                       int *n_diff, double *worst_frac) {
    top1_stats_n(a, b, n_vocab, g_npos, n_diff, worst_frac);
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    // [MODEL] [VRAM_PCT], and --windows N anywhere (WINDOWS above)
    const char *arg[2] = { NULL, NULL };
    int n_arg = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--windows") == 0) {
            g_windows = i + 1 < argc ? atoi(argv[++i]) : 0;
            continue;
        }
        if (n_arg < 2) arg[n_arg++] = argv[i];
    }
    if (g_windows < 1 || g_windows > 64) {
        fprintf(stderr, "--windows takes a count from 1 to 64\n");
        return 2;
    }
    g_npos = g_windows * STEPS;
    char rtxt[192];   // ratio_text's line part
    const char *path = arg[0] ? arg[0] : "test.gguf";
    if (arg[1]) g_reserve_vram_pct = atoi(arg[1]);

    // Builds the fp16 -> fp32 lookup table. Without it every f16_to_f32 call
    // returns 0, so the whole CPU forward pass — embeddings, KV reads, logits
    // — silently evaluates to zeros, and any test comparing two such runs
    // passes because 0 == 0. The all-zero guard below is what catches this
    // class of mistake rather than trusting the call to stay here.
    f16_init();

    // Instrument isolation: this gate measures the KV CACHE FORMAT, and its
    // strict half asserts f16-GPU == f16-CPU token identity. The tensor-core
    // GEMM is promoted by default on some (type, arch) combos and is NOT
    // bit-identical to the scalar CPU GEMM, so left free it would leak into
    // exactly that comparison. Pin the GEMM path scalar; the TC path has its
    // own tolerance gate (test_tc_tol.c).
    gpu_tc_force(0);

    // tokenize the fixed text with the model's own tokenizer
    gguf_file gf;
    if (!gguf_open(&gf, path)) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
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
    // A byte-level toy vocab needs far more tokens for this text than a real
    // BPE vocab does; a real vocab may need fewer than MAX_TOK. Tile to a
    // fixed length either way, so every model is gated over the same number
    // of KV rows.
    for (int i = n_tok; i < MAX_TOK; i++) toks[i] = toks[i - n_tok + 1];
    int n_text = n_tok;   // the text's own tokens, before the tiling (--windows rotates within them)
    // N windows are N distinct rotations of the text after BOS: with fewer
    // tokens than windows two windows would be the same rotation, and the
    // pooled figures would count one sample twice (R6.156)
    if (g_windows > n_text - 1) {
        fprintf(stderr, "--windows %d: the text has only %d tokens after BOS on this file's tokenizer, "
                "fewer than the windows asked\n", g_windows, n_text - 1);
        return 2;
    }
    n_tok = MAX_TOK;

    if (g_windows == 1)
        printf("kv-tol: %s | %d tokens, %d teacher-forced positions\n",
               path, n_tok, STEPS);
    else
        printf("kv-tol: %s | %d tokens, %d teacher-forced positions: %d windows of %d, "
               "every figure over all of them\n", path, n_tok, g_npos, g_windows, STEPS);

    enum { N_CFG = 17 };
    config cfgs[N_CFG] = {
        { "f16-cpu",   false, false, false, false, GPU_OFF,  N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "f16-gpu",   false, false, false, false, GPU_AUTO, N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "q8-cpu",    true,  false, false, false, GPU_OFF,  N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "q8-gpu",    true,  false, false, false, GPU_AUTO, N_BATCH, false, NULL, NULL, 0, 0, 0 },
        // the negative control: same code, same device, same cache format,
        // only the prompt batching differs, so every difference it shows is
        // pure reassociation noise amplified by the q8 quantizer
        { "q8-cpu-b1", true,  false, false, false, GPU_OFF,  1,       false, NULL, NULL, 0, 0, 0 },
        // the same three arms for the fp4 cache (2026-09-18)
        { "fp4-cpu",   false, true,  false, false, GPU_OFF,  N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "fp4-gpu",   false, true,  false, false, GPU_AUTO, N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "fp4-cpu-b1", false, true, false, false, GPU_OFF,  1,       false, NULL, NULL, 0, 0, 0 },
        // and for the k8v4 split (K q8_0, V fp4): the one layout where the K
        // and V caches have different row geometry, so every offset/stride
        // site that once assumed one row size is exercised here
        { "k8v4-cpu",   false, false, true, false, GPU_OFF,  N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "k8v4-gpu",   false, false, true, false, GPU_AUTO, N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "k8v4-cpu-b1", false, false, true, false, GPU_OFF, 1,       false, NULL, NULL, 0, 0, 0 },
        // and the unrounded cache (R6.33): the CPU's f32 rows, the device's,
        // and the CPU's own reassociation floor at prompt batch 1
        { "f32-cpu",    false, false, false, true, GPU_OFF,  N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "f32-gpu",    false, false, false, true, GPU_AUTO, N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "f32-cpu-b1", false, false, false, true, GPU_OFF,  1,       false, NULL, NULL, 0, 0, 0 },
        // R6.161.1: the CPU arm of each quantised cache run again, its store
        // hook taking the device's block wherever the two differ by a rounding
        // straddle (the straddle stage below); the device arm is judged
        // against this replay, the direct figure printed beside it
        { "q8-replay",   true,  false, false, false, GPU_OFF, N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "fp4-replay",  false, true,  false, false, GPU_OFF, N_BATCH, false, NULL, NULL, 0, 0, 0 },
        { "k8v4-replay", false, false, true,  false, GPU_OFF, N_BATCH, false, NULL, NULL, 0, 0, 0 },
    };

    // n_vocab is a property of the file; read it from the first load
    // n_vocab is a property of the file, and so are the KV tap's sizes
    int n_vocab = 0, tap_layers = 0, tap_stride = 0;
    {
        model_t probe;
        memset(&probe, 0, sizeof(probe));
        model_params p = params_for(&cfgs[0], n_tok + 8);
        if (!model_load(&probe, path, &p)) {
            fprintf(stderr, "cannot load %s\n", path);
            return 1;
        }
        n_vocab = probe.n_vocab;
        tap_layers = probe.n_layer;
        for (int l = 0; l < probe.n_layer; l++)
            if (model_kv_dim(&probe, l) > tap_stride) tap_stride = model_kv_dim(&probe, l);
        model_free(&probe);
    }

    // THE STRADDLE STAGE (R6.161.1). A q8 or fp4 code is a rounding of a
    // float, and two backends whose floats differ in the last bit store a
    // value on a rounding boundary one code apart; every later position then
    // reads a changed cache. Per window: the f16 arms are tapped for the
    // bound (4x their largest pre-quantisation difference, in ulps of the
    // block amax), each quantised cache's CPU and device arms are tapped and
    // compared at the codes (rule 1, each side's codes are the CPU
    // quantiser's on its own floats, gates; the rest is printed), and the
    // replay arm runs the CPU again with a store hook that adopts the
    // device's block at each straddle and fails on any other difference
    // (kv_straddle.h). The device's ratios below are taken against the replay.
    // Windows are the outer loop so that each window's captures are freed in
    // it; every configuration is still all its windows or none.
    enum { CF16 = 0, GF16 = 1 };
    static const int kq_cpu[3] = { 2, 5, 8 }, kq_gpu[3] = { 3, 6, 9 }, kq_rep[3] = { 14, 15, 16 };
    static const int kq_k[3] = { KVS_Q8, KVS_FP4, KVS_Q8 }, kq_v[3] = { KVS_Q8, KVS_FP4, KVS_FP4 };
    static const char *kq_name[3] = { "q8", "fp4", "k8v4" };
    static kvs_capture caps[N_CFG];
    kvs_stats direct[3];
    kvs_replay rps[3];
    double bound_max[3] = { 0, 0, 0 };
    bool alive[N_CFG];
    for (int k = 0; k < 3; k++) {
        kvs_init(&direct[k]);
        memset(&rps[k], 0, sizeof rps[k]);
        kvs_init(&rps[k].st);
    }
    for (int i = 0; i < N_CFG; i++) alive[i] = true;

    for (int w = 0; w < g_windows; w++) {
        static int32_t wtoks[MAX_TOK];
        window_tokens(toks, n_text, w, wtoks);
        double bound[3] = { 0, 0, 0 };
        bool have_bound = false;
        for (int i = 0; i < N_CFG; i++) {
            if (!alive[i]) continue;
            int kr = i == kq_rep[0] ? 0 : i == kq_rep[1] ? 1 : i == kq_rep[2] ? 2 : -1;
            bool tapped = i == CF16 || i == GF16 || i == kq_cpu[0] || i == kq_gpu[0] || i == kq_cpu[1] ||
                          i == kq_gpu[1] || i == kq_cpu[2] || i == kq_gpu[2];
            if (kr >= 0 && (!have_bound || !caps[kq_gpu[kr]].taken)) {
                // no device arm (or no bound) this window: nothing to replay against
                alive[i] = false;
                cfgs[i].available = false;
                continue;
            }
            g_run_cap = NULL;
            if (tapped || kr >= 0) {
                if (!kvs_capture_init(&caps[i], tap_layers, n_tok - 1, tap_stride)) {
                    fprintf(stderr, "FAIL: the KV tap could not be allocated\n");
                    return 1;
                }
                g_run_cap = &caps[i];
                if (kr >= 0) {
                    rps[kr].dev = &caps[kq_gpu[kr]];
                    rps[kr].bound = bound[kr];
                    caps[i].tap.hook = kvs_replay_hook;
                    caps[i].tap.ctx = &rps[kr];
                }
            }
            bool ran = run_config(&cfgs[i], path, wtoks, n_tok, n_vocab, w);
            g_run_cap = NULL;
            if (!ran) {
                alive[i] = false;
                cfgs[i].available = false;   // a config is all its windows or none
                kvs_capture_free(&caps[i]);
                // window 0 ran, so the configuration exists here: a later
                // window that fails (a load, a NULL forward) is a failure,
                // never the 'skipped' a configuration this host lacks prints
                if (w > 0) {
                    fprintf(stderr, "FAIL: %s ran window 0 and failed at window %d of %d\n",
                            cfgs[i].name, w, g_windows);
                    g_fail = 1;
                }
                continue;
            }
            if (i == GF16 && caps[CF16].taken) {
                for (int k = 0; k < 3; k++) {
                    bound[k] = 4.0 * kvs_max_au(&caps[CF16], &caps[GF16], kq_k[k], kq_v[k]);
                    if (bound[k] > bound_max[k]) bound_max[k] = bound[k];
                }
                have_bound = true;
            }
            if (i == GF16) {
                kvs_capture_free(&caps[CF16]);
                kvs_capture_free(&caps[GF16]);
            }
            for (int k = 0; k < 3; k++)
                if (i == kq_gpu[k]) {
                    if (have_bound && caps[kq_cpu[k]].taken)
                        kvs_compare(&direct[k], &caps[kq_cpu[k]], &caps[i], bound[k], false);
                    kvs_capture_free(&caps[kq_cpu[k]]);
                }
            if (kr >= 0) {
                kvs_capture_free(&caps[i]);
                kvs_capture_free(&caps[kq_gpu[kr]]);
            }
        }
        for (int i = 0; i < N_CFG; i++) kvs_capture_free(&caps[i]);   // a window's leftovers
    }

    config *f16c = &cfgs[0], *f16g = &cfgs[1], *q8c = &cfgs[2],
           *q8g  = &cfgs[3], *q8b1 = &cfgs[4],
           *fp4c = &cfgs[5], *fp4g = &cfgs[6], *fp4b1 = &cfgs[7],
           *k84c = &cfgs[8], *k84g = &cfgs[9], *k84b1 = &cfgs[10],
           *f32c = &cfgs[11], *f32g = &cfgs[12], *f32b1 = &cfgs[13];
    // the device arms' references: the replay where it ran (the straddle stage), else the CPU arm
    config *q8r  = cfgs[14].available ? &cfgs[14] : q8c,
           *fp4r = cfgs[15].available ? &cfgs[15] : fp4c,
           *k84r = cfgs[16].available ? &cfgs[16] : k84c;

    // ------------------------------------------------------ the straddle stage's verdicts
    for (int k = 0; k < 3; k++) {
        config *g = &cfgs[kq_gpu[k]], *r = &cfgs[kq_rep[k]];
        printf("  %-5s ref          : %s (the device arm's reference below)\n", kq_name[k],
               r->available ? r->name : cfgs[kq_cpu[k]].name);
        if (!g->available || !r->available) {
            printf("  %-5s straddles    : skipped (no device arm to judge)\n", kq_name[k]);
            continue;
        }
        printf("  %-5s straddles    : the f16 arm's bound %.3g ulps of the block amax (the largest over %d window%s)\n",
               kq_name[k], bound_max[k], g_windows, g_windows == 1 ? "" : "s");
        kvs_report(&direct[k], "direct", bound_max[k]);
        ck(direct[k].rule1_cpu == 0 && direct[k].rule1_dev == 0,
           "each side's stored KV codes are the CPU quantiser's on that side's own floats");
        bool rok = kvs_report(&rps[k].st, "replay", bound_max[k]);
        ck(rok, "the device's stored KV codes differ from the CPU's only by rounding straddles, within their limits");
        printf("  %-5s before replay: gpu vs cpu mean|dlogit| %.6g, mean KL %.6g (printed; the ratios below are "
               "against the replay)\n", kq_name[k], mean_abs_diff(g, &cfgs[kq_cpu[k]], n_vocab),
               mean_kld(&cfgs[kq_cpu[k]], g, n_vocab));
    }

    // ---------------------------------------------------------- invariant
    // fp16 GPU is token-identical to fp16 CPU. Strict, and staying strict:
    // this one the implementation genuinely has.
    if (f16c->available && f16g->available) {
        int n_diff;
        double worst;
        top1_stats(f16c, f16g, n_vocab, &n_diff, &worst);
        printf("  f16-cpu vs f16-gpu : top1 diff %d/%d\n", n_diff, g_npos);
        ck(n_diff == 0, "fp16 GPU is token-identical to fp16 CPU "
                        "(teacher-forced)");
    } else {
        printf("  f16-cpu vs f16-gpu : skipped (no GPU)\n");
    }

    // ------------------------------------------- q8 on the CPU, no GPU needed
    //
    // The GPU gate below cannot see a defect in the CPU q8 path itself, and
    // that is where a field report landed: gemma-4-26B under --kv q8 on CPU
    // produced deterministic garbage on an M2 Pro while its f16 control was
    // coherent, with a Llama-3.2-3B q8 control clean on the same machine
    // (workmac issue 6, 2026-08-07). The whole q8 half of this harness used
    // to skip without a GPU, so a CPU-only box -- or any model too large for
    // the device working set, which is exactly the class that needs q8 --
    // exercised none of it.
    //
    // These two arms need no GPU: the reassociation floor is CPU-vs-CPU by
    // construction, and the format cost is CPU q8 vs CPU f16. Gating the
    // second against the first catches a CPU q8 path that has stopped
    // agreeing with fp16 beyond what the quantiser explains.
    if (q8c->available && q8b1->available && f16c->available) {
        double quant_err = mean_abs_diff(q8c, f16c, n_vocab);
        double reassoc   = mean_abs_diff(q8b1, q8c, n_vocab);
        int n_diff;
        double worst;
        // The gate's sample is window 0 alone, as with one window: this is a
        // fixed bar against a worst-of-positions, so pooling N windows would
        // raise the expected worst genuine flip and so tighten the bar in
        // effect. The pooled figure is printed beside it, not gated.
        top1_stats_n(q8c, f16c, n_vocab, STEPS, &n_diff, &worst);
        if (g_windows == 1) {
            printf("  q8-cpu    vs f16-cpu : mean|dlogit| %.3g, top1 diff %d/%d, "
                   "worst margin %.3g (reassoc floor %.3g)\n",
                   quant_err, n_diff, STEPS, worst, reassoc);
        } else {
            int n_all;
            double worst_all;
            top1_stats(q8c, f16c, n_vocab, &n_all, &worst_all);
            printf("  q8-cpu    vs f16-cpu : mean|dlogit| %.3g, top1 diff %d/%d, "
                   "worst margin %.3g (reassoc floor %.3g; all %d windows; "
                   "reported, not gated)\n",
                   quant_err, n_all, g_npos, worst_all, reassoc, g_windows);
            printf("  q8-cpu    vs f16-cpu : window 0: top1 diff %d/%d, "
                   "worst margin %.3g (the gate's sample, limit %.3f)\n",
                   n_diff, STEPS, worst, TIE_FRAC);
        }
        // q8 is a lossy cache, so f16 disagreement is expected -- but every
        // disagreement must be a near-tie. A real q8 bug moves a decision,
        // not a coin flip, which is what the field report described.
        ck(worst <= TIE_FRAC,
           "every q8-CPU/f16-CPU token disagreement is a near-tie, not a "
           "decision");
    } else {
        printf("  q8 cpu gate        : skipped (q8 unavailable)\n");
    }

    // -------------------------------------------------------- q8 vs the GPU
    if (q8c->available && q8g->available && q8b1->available &&
        f16c->available) {
        double quant_err  = mean_abs_diff(q8c, f16c, n_vocab);  // context only
        double reassoc    = mean_abs_diff(q8b1, q8c, n_vocab);  // the floor
        double impl_err   = mean_abs_diff(q8g, q8r, n_vocab);   // the measure
        double ratio = impl_err / (reassoc > FLOOR_EPS ? reassoc : FLOOR_EPS);

        int n_diff;
        double worst;
        top1_stats(q8r, q8g, n_vocab, &n_diff, &worst);
        double frac = (double)n_diff / g_npos;

        printf("  q8-cpu    vs f16-cpu : mean|dlogit| %.3g   (what the format "
               "costs; context, not the gate)\n", quant_err);
        printf("  q8-cpu-b1 vs q8-cpu  : mean|dlogit| %.3g   (reassociation "
               "floor, CPU only)\n", reassoc);
        // how often the CPU flips a token against ITSELF under legal
        // reassociation: the floor the GPU top-1 checks are taken against
        int nd_b1; double w_b1;
        top1_stats(q8c, q8b1, n_vocab, &nd_b1, &w_b1);
        printf("  q8-cpu-b1 vs q8-cpu  : top1 diff %d/%d, worst margin %.3g "
               "(the floor's own flip rate)\n", nd_b1, g_npos, w_b1);
        double lim_frac  = fmax(DISAGREE_MAX, TOP1_SLACK * (double)nd_b1 / g_npos);
        double lim_worst = fmax(TIE_FRAC, TOP1_SLACK * w_b1);
        double kld_floor = mean_kld(q8c, q8b1, n_vocab), kld_impl = mean_kld(q8r, q8g, n_vocab);
        double kld_ratio = kld_impl / (kld_floor > FLOOR_EPS ? kld_floor : FLOOR_EPS);
        printf("  q8 kld floor / impl   : cpu-b1 vs cpu %.3g, gpu vs ref %.3g, %s (limit %.1fx)\n",
               kld_floor, kld_impl, ratio_text(rtxt, sizeof rtxt, kld_ratio, kld_floor), REASSOC_SLACK);
        printf("  q8-gpu    vs q8-ref  : mean|dlogit| %.3g   %s "
               "(limit %.1fx)\n", impl_err, ratio_text(rtxt, sizeof rtxt, ratio, reassoc), REASSOC_SLACK);
        printf("  q8-gpu    vs q8-ref  : top1 diff %d/%d (%.1f%%, limit %.0f%%)"
               ", worst margin %.3g of range (limit %.3f)\n",
               n_diff, g_npos, 100.0 * frac, 100.0 * DISAGREE_MAX,
               worst, TIE_FRAC);

        ck(kld_ratio <= REASSOC_SLACK,
           "q8 GPU distribution differs from q8 CPU no more than the CPU differs from "
           "itself under legal reassociation (mean KL)");
        ck(ratio <= REASSOC_SLACK,
           "q8 GPU differs from q8 CPU no more than q8 CPU differs from "
           "itself under legal reassociation");
        printf("  q8 parity limits used: top1 %.1f%%, worst margin %.3g (the fixed bar or "
               "%.1fx the floor's own, whichever is larger)\n", 100.0 * lim_frac, lim_worst, TOP1_SLACK);
        if (nd_b1 == 0)
            ck(frac <= lim_frac,
               "q8 GPU and q8 CPU disagree on a token no more often than the "
               "fixed bar (the CPU never flips against itself here)");
        else
            printf("  q8 top-1 count      : reported, not gated (the CPU flips against itself; "
                   "the mean-KL ratio and the worst margin carry the gate)\n");
        ck(worst <= lim_worst,
           "every q8 GPU/CPU token disagreement is a near-tie by the CPU's own "
           "standard (or the fixed bar)");
    } else {
        printf("  q8 tolerance gate  : skipped (q8 or GPU unavailable)\n");
    }

    // ------------------------------------------------------------ fp4 arms
    // fp4 is a 4-bit cache and may legitimately move a decision, so its
    // f16 disagreement is REPORTED as the format's cost and not gated (the
    // fidelity protocol, kld-compare-raw against the f16 cache, is where
    // the format answers for itself). What IS gated is implementation
    // parity: the GPU fp4 path may differ from the CPU fp4 path by no more
    // than the CPU differs from itself under legal reassociation: the
    // backends store the same codes for the same values, and where a value on
    // a rounding boundary does not, the replay takes the device's (R6.161.1).
    if (fp4c->available && f16c->available) {
        double quant_err = mean_abs_diff(fp4c, f16c, n_vocab);
        int n_diff;
        double worst;
        top1_stats(fp4c, f16c, n_vocab, &n_diff, &worst);
        printf("  fp4-cpu   vs f16-cpu : mean|dlogit| %.3g, top1 diff %d/%d, "
               "worst margin %.3g (the format's cost; reported, not gated)\n",
               quant_err, n_diff, g_npos, worst);
    } else {
        printf("  fp4 cpu report     : skipped (fp4 unavailable)\n");
    }
    if (fp4c->available && fp4g->available && fp4b1->available) {
        double reassoc  = mean_abs_diff(fp4b1, fp4c, n_vocab);
        double impl_err = mean_abs_diff(fp4g, fp4r, n_vocab);
        double ratio = impl_err / (reassoc > FLOOR_EPS ? reassoc : FLOOR_EPS);
        int n_diff;
        double worst;
        top1_stats(fp4r, fp4g, n_vocab, &n_diff, &worst);
        double frac = (double)n_diff / g_npos;
        printf("  fp4-cpu-b1 vs fp4-cpu: mean|dlogit| %.3g   (reassociation "
               "floor, CPU only)\n", reassoc);
        // how often the CPU flips a token against ITSELF under legal
        // reassociation: the floor the GPU top-1 checks are taken against
        int nd_b1; double w_b1;
        top1_stats(fp4c, fp4b1, n_vocab, &nd_b1, &w_b1);
        printf("  fp4-cpu-b1 vs fp4-cpu: top1 diff %d/%d, worst margin %.3g "
               "(the floor's own flip rate)\n", nd_b1, g_npos, w_b1);
        double lim_frac  = fmax(DISAGREE_MAX, TOP1_SLACK * (double)nd_b1 / g_npos);
        double lim_worst = fmax(TIE_FRAC, TOP1_SLACK * w_b1);
        double kld_floor = mean_kld(fp4c, fp4b1, n_vocab), kld_impl = mean_kld(fp4r, fp4g, n_vocab);
        double kld_ratio = kld_impl / (kld_floor > FLOOR_EPS ? kld_floor : FLOOR_EPS);
        printf("  fp4 kld floor / impl   : cpu-b1 vs cpu %.3g, gpu vs ref %.3g, %s (limit %.1fx)\n",
               kld_floor, kld_impl, ratio_text(rtxt, sizeof rtxt, kld_ratio, kld_floor), REASSOC_SLACK);
        printf("  fp4-gpu   vs fp4-ref : mean|dlogit| %.3g   %s "
               "(limit %.1fx)\n", impl_err, ratio_text(rtxt, sizeof rtxt, ratio, reassoc), REASSOC_SLACK);
        printf("  fp4-gpu   vs fp4-ref : top1 diff %d/%d (%.1f%%, limit %.0f%%)"
               ", worst margin %.3g of range (limit %.3f)\n",
               n_diff, g_npos, 100.0 * frac, 100.0 * DISAGREE_MAX,
               worst, TIE_FRAC);
        ck(kld_ratio <= REASSOC_SLACK,
           "fp4 GPU distribution differs from fp4 CPU no more than the CPU differs from "
           "itself under legal reassociation (mean KL)");
        ck(ratio <= REASSOC_SLACK,
           "fp4 GPU differs from fp4 CPU no more than fp4 CPU differs from "
           "itself under legal reassociation");
        printf("  fp4 parity limits used: top1 %.1f%%, worst margin %.3g (the fixed bar or "
               "%.1fx the floor's own, whichever is larger)\n", 100.0 * lim_frac, lim_worst, TOP1_SLACK);
        if (nd_b1 == 0)
            ck(frac <= lim_frac,
               "fp4 GPU and fp4 CPU disagree on a token no more often than the "
               "fixed bar (the CPU never flips against itself here)");
        else
            printf("  fp4 top-1 count      : reported, not gated (the CPU flips against itself; "
                   "the mean-KL ratio and the worst margin carry the gate)\n");
        ck(worst <= lim_worst,
           "every fp4 GPU/CPU token disagreement is a near-tie by the CPU's own "
           "standard (or the fixed bar)");
    } else {
        printf("  fp4 tolerance gate : skipped (fp4 or GPU unavailable)\n");
    }

    // ------------------------------- absolute bounds on the fixture (CUDA)
    // Every check above is RELATIVE: the device against the CPU's distance
    // from itself under reassociation, or, for f16, token identity. On the
    // default fixture (test.gguf: 2 layers, head_dim 16, one fp4 block a head)
    // the CPU's batch-1 and batch-64 runs agree to fp32 rounding, so the
    // ratios divide by FLOOR_EPS, and f16 has only its token count. A wrong
    // row in an attention kernel then passed on CUDA (R6.153, faults built on
    // a device and run against this test):
    //   F1: k_attn_dec_gqa, query row 0 of each KV group reading row 1's Q
    //       (the decode carries 63 of the 64 gated positions);
    //   F2: k_attn_tc and k_attn_tile, tile row 0 reading row 1's Q (the
    //       prefill; it reaches the gated positions through layer 1's K/V).
    // Both changed the f16 arm's logits and flipped no token; both fail at
    // once on a real file (Qwen3-0.6B Q8_0: f16 55/64 and 1/64 flips). So on
    // the fixture each CUDA arm also answers to an ABSOLUTE bound on its
    // mean |dlogit| against the CPU, from its clean maximum:
    //
    //   bound = headroom x clean maximum, rounded up to 3 significant digits;
    //   headroom 100, or 10 where a proven fault lies under 100x the clean
    //   maximum.
    //
    //   clean, release recipe:  f16 1.65938636e-07   fp4 3.1648393e-08
    //   clean, STRICT build:    f16 1.49694372e-07   fp4 3.17363787e-08
    //   (repeated runs of each build identical to the last digit)
    //
    //   arm  clean maximum   F1 (x clean)              F2 (x clean)             headroom  bound
    //   f16  1.65938636e-07  1.8202994e-03  (10969.7)  1.5958025e-05  (96.2)    10        1.66e-06
    //   fp4  3.17363787e-08  1.89768795e-03 (59795.4)  1.17494666e-04 (3702.2)  100       3.18e-06
    //
    // (fault figures from the release recipe; the STRICT build's are within
    // 0.3% of them.) F2, the closest fault, sits 9.6x above the f16 bound
    // and 37x above fp4's.
    //
    // Clean maximum: the larger of the two builds' figures on an NVIDIA
    // GeForce RTX 5070 (sm_120), driver 610.88, Windows, main 0d877645. F1 and F2 ran on PTX regenerated by
    // the pinned toolchain (tools/ptx-toolchain), which reproduces the
    // committed headers byte for byte, so each fault arm differed from the
    // clean arm by the fault alone; per-config logit hashes showed the CPU
    // arms unchanged and the GPU arms moved, so each faulted kernel ran. The
    // third fault, a wrong weight row in the compute_80 Q4_K TC2 GEMM, is
    // test-tc-tol's: it fails there already (0.0131 of range against 0.005).
    // A clean run on another device that exceeds a bound is a finding,
    // reported with its figures, never a reason to raise the bound. Only the
    // default fixture is bounded: the maxima are its own, and on a real file
    // the distance is the model's and the format's, which the relative checks
    // are for.
    // The fixture is matched by its base name, so ./test.gguf or a full path
    // to it is bounded too, and one line always says whether the bounds
    // applied: a check that silently does not apply must not read as a pass.
#ifdef RUNNER_GPU_CUDA
    const char *fix_base = path;
    for (const char *p = path; *p; p++)
        if (*p == '/' || *p == '\\') fix_base = p + 1;
    bool fixture = strcmp(fix_base, "test.gguf") == 0 && g_windows == 1;
    printf("  fixture bounds     : %s\n", fixture
           ? "applied (the default fixture test.gguf, CUDA build)"
           : g_windows > 1 ? "not applied (--windows: the bounds are one window's)"
                           : "not applied (not test.gguf: the bounds are that fixture's own)");
    if (fixture) {
        if (f16c->available && f16g->available) {
            double e = mean_abs_diff(f16g, f16c, n_vocab);
            printf("  f16-gpu   vs f16-cpu : mean|dlogit| %.3g, fixture bound %.3g (%.0fx the clean "
                   "maximum %.3g)\n", e, FIX_F16_BOUND, FIX_F16_HEADROOM, FIX_F16_CLEAN_MAX);
            ck(e <= FIX_F16_BOUND, "f16 GPU stays within its absolute bound on the fixture");
        }
        if (fp4c->available && fp4g->available) {
            double e = mean_abs_diff(fp4g, fp4r, n_vocab);
            printf("  fp4-gpu   vs fp4-ref : mean|dlogit| %.3g, fixture bound %.3g (%.0fx the clean "
                   "maximum %.3g)\n", e, FIX_FP4_BOUND, FIX_FP4_HEADROOM, FIX_FP4_CLEAN_MAX);
            ck(e <= FIX_FP4_BOUND, "fp4 GPU stays within its absolute bound on the fixture");
        }
    }
#else
    printf("  fixture bounds     : not applied (not a CUDA build)\n");
#endif

    // ----------------------------------------------------------- k8v4 arms
    // Same contract as fp4: the f16 disagreement is the format's cost and is
    // reported; GPU-vs-CPU parity is gated at the reassociation floor. This
    // is the arm that catches a K/V geometry mix-up (a V row read at a K
    // stride, or the V cache sized from the K format), which no single-kind
    // arm can see because there the two geometries coincide.
    if (k84c->available && f16c->available) {
        double quant_err = mean_abs_diff(k84c, f16c, n_vocab);
        int n_diff;
        double worst;
        top1_stats(k84c, f16c, n_vocab, &n_diff, &worst);
        printf("  k8v4-cpu  vs f16-cpu : mean|dlogit| %.3g, top1 diff %d/%d, "
               "worst margin %.3g (the format's cost; reported, not gated)\n",
               quant_err, n_diff, g_npos, worst);
    } else {
        printf("  k8v4 cpu report    : skipped (k8v4 unavailable)\n");
    }
    if (k84c->available && k84g->available && k84b1->available) {
        double reassoc  = mean_abs_diff(k84b1, k84c, n_vocab);
        double impl_err = mean_abs_diff(k84g, k84r, n_vocab);
        double ratio = impl_err / (reassoc > FLOOR_EPS ? reassoc : FLOOR_EPS);
        int n_diff;
        double worst;
        top1_stats(k84r, k84g, n_vocab, &n_diff, &worst);
        double frac = (double)n_diff / g_npos;
        printf("  k8v4-cpu-b1 vs k8v4-cpu: mean|dlogit| %.3g   (reassociation "
               "floor, CPU only)\n", reassoc);
        // how often the CPU flips a token against ITSELF under legal
        // reassociation: the floor the GPU top-1 checks are taken against
        int nd_b1; double w_b1;
        top1_stats(k84c, k84b1, n_vocab, &nd_b1, &w_b1);
        printf("  k8v4-cpu-b1 vs k8v4-cpu: top1 diff %d/%d, worst margin %.3g "
               "(the floor's own flip rate)\n", nd_b1, g_npos, w_b1);
        double lim_frac  = fmax(DISAGREE_MAX, TOP1_SLACK * (double)nd_b1 / g_npos);
        double lim_worst = fmax(TIE_FRAC, TOP1_SLACK * w_b1);
        double kld_floor = mean_kld(k84c, k84b1, n_vocab), kld_impl = mean_kld(k84r, k84g, n_vocab);
        double kld_ratio = kld_impl / (kld_floor > FLOOR_EPS ? kld_floor : FLOOR_EPS);
        printf("  k8v4 kld floor / impl   : cpu-b1 vs cpu %.3g, gpu vs ref %.3g, %s (limit %.1fx)\n",
               kld_floor, kld_impl, ratio_text(rtxt, sizeof rtxt, kld_ratio, kld_floor), REASSOC_SLACK);
        printf("  k8v4-gpu  vs k8v4-ref: mean|dlogit| %.3g   %s "
               "(limit %.1fx)\n", impl_err, ratio_text(rtxt, sizeof rtxt, ratio, reassoc), REASSOC_SLACK);
        printf("  k8v4-gpu  vs k8v4-ref: top1 diff %d/%d (%.1f%%, limit %.0f%%)"
               ", worst margin %.3g of range (limit %.3f)\n",
               n_diff, g_npos, 100.0 * frac, 100.0 * DISAGREE_MAX,
               worst, TIE_FRAC);
        ck(kld_ratio <= REASSOC_SLACK,
           "k8v4 GPU distribution differs from k8v4 CPU no more than the CPU differs from "
           "itself under legal reassociation (mean KL)");
        ck(ratio <= REASSOC_SLACK,
           "k8v4 GPU differs from k8v4 CPU no more than k8v4 CPU differs from "
           "itself under legal reassociation");
        printf("  k8v4 parity limits used: top1 %.1f%%, worst margin %.3g (the fixed bar or "
               "%.1fx the floor's own, whichever is larger)\n", 100.0 * lim_frac, lim_worst, TOP1_SLACK);
        if (nd_b1 == 0)
            ck(frac <= lim_frac,
               "k8v4 GPU and k8v4 CPU disagree on a token no more often than the "
               "fixed bar (the CPU never flips against itself here)");
        else
            printf("  k8v4 top-1 count      : reported, not gated (the CPU flips against itself; "
                   "the mean-KL ratio and the worst margin carry the gate)\n");
        ck(worst <= lim_worst,
           "every k8v4 GPU/CPU token disagreement is a near-tie by the CPU's own "
           "standard (or the fixed bar)");
    } else {
        printf("  k8v4 tolerance gate: skipped (k8v4 or GPU unavailable)\n");
    }

    // ------------------------------------------------------------ f32 arms
    // The unrounded cache is not lossy, so it answers to f16's contracts, not
    // the lossy formats' (R6.33): top-1 identity with the CPU, as f16 has; a
    // distance from the CPU's f32 no larger (x REASSOC_SLACK) than the
    // device's f16 distance from the CPU's f16, since the projections and the
    // attention reduce in the same device order under both; and closer to the
    // CPU's f32 than the device's f16 cache is, which is what the option is
    // for. A misread kind 3 (q8_0 blocks under an f32 label, or rows sized at
    // another width) lands at q8's distance or worse and fails the second and
    // third. The routes are counted, so a pass says which kernels it covered.
    for (int i = 0; i < N_CFG; i++)
        if (cfgs[i].available && cfgs[i].gpu_mode == GPU_AUTO)
            printf("  %-12s routes  : tiled prefill %lu, grouped decode %lu, MLA decode %lu\n",
                   cfgs[i].name, cfgs[i].tiled, cfgs[i].gqa, cfgs[i].mla);
    if (f16g->available && gpu_kv_f32_ok())
        ck(f32g->available, "a backend whose attention reads f32 rows runs an f32 KV cache on the "
                            "GPU when asked (it came up as something else)");
    if (f32c->available && f32b1->available) {
        int nd_b1; double w_b1;
        top1_stats(f32c, f32b1, n_vocab, &nd_b1, &w_b1);
        printf("  f32-cpu-b1 vs f32-cpu: mean|dlogit| %.3g, top1 diff %d/%d   (reassociation floor, "
               "CPU only; reported)\n", mean_abs_diff(f32b1, f32c, n_vocab), nd_b1, g_npos);
    }
    if (f32c->available && f32g->available && f16c->available && f16g->available) {
        double f32_impl = mean_abs_diff(f32g, f32c, n_vocab);
        double f16_impl = mean_abs_diff(f16g, f16c, n_vocab);
        double f16_vs_f32 = mean_abs_diff(f16g, f32c, n_vocab);
        double ratio = f32_impl / (f16_impl > FLOOR_EPS ? f16_impl : FLOOR_EPS);
        int n_diff; double worst;
        top1_stats(f32c, f32g, n_vocab, &n_diff, &worst);
        if (f16_impl > FLOOR_EPS)
            printf("  f32-gpu   vs f32-cpu : mean|dlogit| %.3g, top1 diff %d/%d, %.2fx the f16 pair's "
                   "%.3g (limit %.1fx)\n", f32_impl, n_diff, g_npos, ratio, f16_impl, REASSOC_SLACK);
        else
            printf("  f32-gpu   vs f32-cpu : mean|dlogit| %.3g, top1 diff %d/%d, %.2fx the clamp %g (the f16 "
                   "pair's %.3g is below it) (limit %.1fx)\n", f32_impl, n_diff, g_npos, ratio, FLOOR_EPS,
                   f16_impl, REASSOC_SLACK);
        printf("  f16-gpu   vs f32-cpu : mean|dlogit| %.3g   (the device's f16 cache against the "
               "CPU's f32; the f32 cache must sit closer)\n", f16_vs_f32);
        printf("  f32 kld             : gpu vs cpu %.3e, f16-gpu vs f32-cpu %.3e\n",
               mean_kld(f32c, f32g, n_vocab), mean_kld(f32c, f16g, n_vocab));
        ck(n_diff == 0, "f32 GPU is token-identical to f32 CPU (teacher-forced), as f16 is");
        ck(ratio <= REASSOC_SLACK,
           "f32 GPU differs from f32 CPU no more than f16 GPU differs from f16 CPU");
        ck(f32_impl < f16_vs_f32,
           "the device's f32 cache is closer to the CPU's f32 than its f16 cache is");
        // KV_TOL_F32_ROUTES: the attention routes this fixture's f32 run must
        // reach (the make target names them per fixture), so a green f32 gate
        // cannot come from a route that never sized an f32 row
        const char *want = getenv("KV_TOL_F32_ROUTES");
        if (want) {
            if (strstr(want, "tiled"))
                ck(f32g->tiled > 0, "the f32 GPU run dispatched the tiled prefill attention");
            if (strstr(want, "gqa"))
                ck(f32g->gqa > 0, "the f32 GPU run dispatched the grouped decode attention");
            if (strstr(want, "mla"))
                ck(f32g->mla > 0, "the f32 GPU run dispatched the absorbed MLA decode attention");
        }
    } else {
        printf("  f32 tolerance gate : skipped (f32 or GPU unavailable)\n");
    }

    for (int i = 0; i < N_CFG; i++) { free(cfgs[i].logits); free(cfgs[i].top1); }
    printf(g_fail ? "kv-tol: FAILED\n" : "kv-tol: ok\n");
    return g_fail;
}
