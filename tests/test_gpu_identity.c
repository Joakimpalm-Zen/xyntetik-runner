// CPU vs GPU agreement on the scalar route, at LOGIT precision.
//
// What the project's CPU/GPU contract actually is, stated precisely because
// this gate was first written against a stronger reading of it and failed
// everywhere, including on code nobody had touched: the scalar route is
// TOKEN-identical, and that is what `make test-metal-kquant` and friends
// verify by comparing two runs' generated text. It is NOT logit-bit-identical.
// The CPU sums a row with SIMD lanes, the GPU with a 32-lane simd_sum
// reduction tree; those round differently, and the measured residue is around
// 1e-7 of a logit on an F32 toy and 1e-3 on a real Q8_0 model -- far below
// anything argmax can see, which is exactly why token identity holds.
//
// So why add this at all? Because token identity is BLIND at fixture scale.
// tests/test_attn_knobs says so in its own docstring: on a toy random-weight
// model every variant emits byte-identical text. Scaling every Q by up to 9x
// on the llama-4 temperature fixture changes not one emitted token. A
// fixture-scale backend feature -- exactly the kind a backend grows one knob
// at a time -- could therefore be implemented WRONG on the GPU and pass every
// gate in the tree.
//
// This closes that gap by measuring the CPU/GPU logit deviation as a fraction
// of the logit range and bounding it. The bound sits far above the reduction
// residue and far below a real mistake: a backend that silently ignores the
// attention temperature lands orders of magnitude out, because it is not a
// rounding difference, it is a missing multiply.
//
//     ./test-gpu-identity test-attn/k_temp_live.gguf
//     ./test-gpu-identity models/granite-4.1-8b-Q4_0.gguf 8   # 8 GPU layers
//     ./test-gpu-identity test-muse.gguf 0 1   # every forward a single token
//
// Skips (never passes quietly) when there is no GPU on the machine, or when
// the model fell back to the CPU -- comparing the CPU against itself is the
// vacuity every tolerance gate here is written to avoid.
//
// A MoE file runs a third arm (R3.25.1): the device again, with the CPU run's
// expert choices replayed at every routing (model_moe_pin_*, the
// RUNNER_MOE_REPLAY switch fed from memory). A top-8-of-128 router turns any
// cross-backend rounding into another expert wherever two gates nearly tie,
// so the pinned arm, which measures the arithmetic alone, is the verdict, at
// GPU_DEV_FRAC like a dense file. The free-routing arm is reported against
// GPU_DEV_FRAC_ROUTED and never fails by itself: on Qwen3.8-Flash-Next three
// tipped slots of 45,600 moved its logits past that bound with a kernel that
// matched a float64 reference to 1.7e-6 (R1.25). What the pin removed is
// bounded instead: a share of tipped slots above GPU_TIP_FRAC is a router
// that computes something else, which the pin alone would hide.
#include "runner.h"
#include "finite_check.h"
#include "gate_gpu.h"
#include "kv_straddle.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// MinGW has no setenv; the two-argument shim is the usual idiom for it.
// Without it this file does not compile on
// Windows, which is where the CUDA gates run (CI builds Windows but does not
// run `make test` there, so it went unseen).
#ifdef _WIN32
#include <stdlib.h>
#define setenv_compat(k, v) _putenv_s(k, v)
#else
#include <stdlib.h>
#define setenv_compat(k, v) setenv(k, v, 1)
#endif


enum { LOGIT_WINDOW = 24, MAX_TOK = 1024, N_TOK = 96, N_BATCH = 32 };

// An optional fifth argument extends decode without moving the prefill
// boundary when the prompt grows by the same amount.
static int g_steps = LOGIT_WINDOW;

// Prompt length, settable (fourth argument) for a route that only a wide
// prefill reaches: the context is the prompt plus eight, and the device's
// prompt window cannot exceed it, so the default 96 tokens never give a GEMM
// more than 64 columns (the 128-column TC2 tile needs more).
static int g_n_tok = N_TOK;

// Prefill batch. Settable because "every forward this backend ever sees is a
// single token" is a distinct backend STATE, not just a slower schedule: a
// backend that sizes scratch lazily on the first multi-token batch is in a
// different configuration for the whole run, and at N_BATCH = 32 nothing in
// this tree ever looks at it. Two Metal buffers were reached nil that way.
static int g_n_batch = N_BATCH;

// Mean |dlogit| as a fraction of the mean logit range. Measured residue:
// Metal/M1 2.3e-8 (F32 toy), 1.9e-7 (llama-4 temperature fixture), 5.4e-5
// (SmolLM2 Q8_0 -- quantized weights dequantize slightly differently on the
// two sides, which dominates). CUDA on the datacenter MIG slice measured 8.02e-4 on the
// k_temp_live fixture, which a 5e-4 bound calibrated on Metal failed (the
// 2026-08-16 Linux CUDA host run), and the bound below was sized for it. That
// was not rounding: the CUDA decode graph replayed the temperature of the
// position it was captured at (R3.25, fixed 2026-11-02; 1.0e-7 since).
// The bound is one cross-backend constant on purpose, sized ~2.5x above that
// measurement and still 10x BELOW the smallest real mistake: dropping the
// attention temperature measures 2.05e-2. It stays at 2e-3 on real files'
// evidence (R3.25, CUDA sm_120): dense ones measure 3.5e-6 to 7.3e-5, the
// 1-bit codebooks up to 4.0e-4 (Qwen3-0.6B IQ1_S), and a top-8 MoE 1.5e-3,
// where a router near a tie picks another expert on the device (Qwen3-30B-A3B;
// 2.1e-4 with the CPU's routing replayed). A toy fixture takes GPU_ID_LIMIT.
// R3.25.1 pinned the MoE routing (the third arm above) and took the bound to
// 1e-3 for dense and pinned-MoE runs: 2.5x over IQ1_S, 13.8x over the
// k-quants and 2.05x under the attention scale x1.05 on real files (2.05e-3).
// A MoE run with free routing keeps 2e-3, where Qwen3-30B-A3B had 1.37x of
// room on the audit's prompt.
#define GPU_DEV_FRAC 1e-3
#define GPU_DEV_FRAC_ROUTED 2e-3
// The share of a MoE file's expert slots where the device's own router may
// choose another expert than the CPU's before the gate calls it a router
// defect, not near-ties tipped by rounding. Where 1e-2 comes from (R1.25,
// 2026-11-04): the most a real file has tipped is 1.75e-4 of its slots
// (Qwen3.8-Flash-Next, 8 of 45,600; 3 at RUNNER_CUDA_ATTN_TC_WIDE=1), 57x
// below the bound; a Metal router with its bias dropped tips 0.2 to 0.4 of
// the gptoss fixtures' slots, 20x to 40x above it; the healthy toy fixtures
// tip none.
#define GPU_TIP_FRAC 1e-2

// GPU_ID_LIMIT=F: a tighter bound for one fixture, never a looser one (a
// value above GPU_DEV_FRAC is refused). The cross-backend constant is sized
// for real files' residue; on a toy whose honest residue is a millionth of
// that, a whole wrong term can hide under it: the Mamba-2 scan with its D
// skip dropped moved a toy hybrid's logits by 4.9e-4 of range, inside 2e-3,
// where the healthy kernels sit at 1.4e-8 (R4.10, 2026-10-31). Unset, the
// arm's own bound applies: GPU_DEV_FRAC, or GPU_DEV_FRAC_ROUTED for a MoE
// file's free routing (a min() against GPU_DEV_FRAC held that arm to 1e-3).
static double gpu_dev_limit(double dflt) {
    const char *e = getenv("GPU_ID_LIMIT");
    if (!e || !*e) return dflt;
    double v = strtod(e, NULL);
    if (!(v > 0) || v > GPU_DEV_FRAC) {
        fprintf(stderr, "GPU_ID_LIMIT=%s: a fixture's bound must be in (0, %g]\n",
                e, GPU_DEV_FRAC);
        exit(2);
    }
    return v;
}

static int g_gpu_layers = 0;

// set by run(): the model's routed experts a token, 0 for a dense model
static int g_expert_used;
static bool g_ink2;

// Inkling owns its device handle outside m->gpu. Other architectures still
// require the ordinary backend here, even if they can offload a few products.
static bool identity_device(const model_t *m) {
    return m->ink2 ? model_uses_gpu(m) : m->gpu != NULL;
}

// Deliberately not the tolerance-gate corpus: this runs on toy fixtures whose
// vocabularies are tiny, so the text only has to tokenize, not to be prose.
static const char *TEXT =
    "The quick brown fox jumps over the lazy dog while the observatory "
    "published a revised catalogue listing four thousand objects in 1929.";

// set by run() when a device run lost its backend part-way (see run())
static bool g_fell_back;
// set by run() when a load did not take the cache GPU_ID_KV asked for
static bool g_kv_dropped;
// R6.161.1: under a quantised GPU_ID_KV, run() taps the KV stores into g_cap
// and captures the stored rows (kv_straddle.h); g_kv_force names the cache
// for one run instead of GPU_ID_KV ("" = f16, the bound's arm)
static kvs_capture *g_cap;
static const char *g_kv_force;

// Select the adapter before binding weights so the geometry probe and
// every run use the serving layout. MLA has a different cache for LoRA.
static void identity_adapter(model_params *p) {
    const char *path = getenv("GPU_ID_LORA");
    if (path && *path) {
        p->lora_path = path;
        p->lora_scale = 1.0f;
    }
}

static float *run(const char *path, int gpu_mode, int *n_vocab_out,
                  bool *used_gpu, const int32_t *toks, int n_tok) {
    model_t m;
    memset(&m, 0, sizeof(m));
    model_params p;
    memset(&p, 0, sizeof(p));
    identity_adapter(&p);
    p.gpu_mode = gpu_mode;
    p.n_ctx    = n_tok + 8;
    p.n_batch  = g_n_batch;
    p.gpu_layers_override = gpu_mode == GPU_OFF ? 0 : g_gpu_layers;
    // GPU_ID_KV=q8|fp4|k8v4: both arms keep that cache format, so the bound
    // also covers the device kernels that read compact rows (the tiled and
    // grouped attention stage them as raw bytes: a row whose length is not
    // a whole number of words, fp4 at head width 48, was once left short).
    // The bound holds for fp4 V rows on the fixtures, not on real files: the
    // E2M1 codes have 15 levels, so each backend's own rounding of K and V
    // flips some codes by a whole step, and the flips add up over the layers
    // (Llama-3.2-3B Q4_K_M: 0.0047-0.0076 of range for fp4, 0.0022-0.0024
    // for k8v4, the same before and after the 2026-10 CUDA work and with
    // every route on the reference arithmetic; q8 0.0003). Measured against
    // the publisher's float32 model instead (Qwen3-4B Q4_K_M, 2,000
    // positions), the device's fp4 cache reads as close as the CPU's: mean
    // KL 0.2500 against 0.2552, paired p 0.82, top-1 1315 against 1314.
    const char *kv = g_kv_force ? g_kv_force : getenv("GPU_ID_KV");
    if (g_cap) p.kv_tap = &g_cap->tap;
    if (kv && !strcmp(kv, "q8")) p.kv_q8 = true;
    else if (kv && !strcmp(kv, "fp4")) p.kv_fp4 = true;
    else if (kv && !strcmp(kv, "k8v4")) p.kv_split = true;
    // GPU_ID_KV=f32 (R4.50.5): both arms keep an f32 cache, so the bound sees
    // the arithmetic without the f16 rows' rounding: two values a few ulps
    // apart that round to neighbouring f16 values move olmo2's toys by 7.9e-6
    // of range against 7.9e-8 with f32 rows
    else if (kv && !strcmp(kv, "f32")) p.kv_f32 = true;
    // GPU_ID_CPU_MOE=1: the device arm keeps every expert bank on the host
    // (--cpu-moe), the shape a router with no device kernel runs in (R3.43a:
    // nemotron_h_moe routes on the host while the trunk runs on the device).
    // The CPU arm is unchanged.
    const char *cm = getenv("GPU_ID_CPU_MOE");
    if (gpu_mode != GPU_OFF && cm && *cm && strcmp(cm, "0") != 0) {
        p.cpu_moe = true;
        p.cpu_moe_layers = CPU_MOE_ALL;
    }

    if (!model_load(&m, path, &p)) {
        fprintf(stderr, "cannot load %s\n", path);
        return NULL;
    }
    g_ink2 = m.ink2 != NULL;
    *used_gpu = identity_device(&m);
    *n_vocab_out = m.n_vocab;
    g_expert_used = m.n_expert > 0 ? m.n_expert_used : 0;
    const bool loaded_on_gpu = *used_gpu;
    // R4.50.5: a GPU_ID_KV cache the load did not take (it keeps f16 with a
    // note: a head width the format's blocks do not divide, or a backend
    // without its kernels) would compare f16 rows under that cache's name
    if ((p.kv_q8 && !m.kv_q8) || (p.kv_fp4 && !m.kv_fp4) || (p.kv_split && !m.kv_split) ||
        (p.kv_f32 && !m.kv_f32))
        g_kv_dropped = true;

    float *out = malloc(sizeof(float) * (size_t)g_steps * (size_t)m.n_vocab);
    if (!out) { model_free(&m); return NULL; }

    int prefill = n_tok - g_steps;
    float *lg = NULL;
    for (int off = 0; off < prefill; off += g_n_batch) {
        int n = prefill - off < g_n_batch ? prefill - off : g_n_batch;
        lg = model_forward_batch(&m, toks + off, n, off, off + n == prefill);
    }
    if (!lg) { model_free(&m); free(out); return NULL; }
    memcpy(out, lg, sizeof(float) * (size_t)m.n_vocab);

    for (int s = 1; s < g_steps; s++) {
        lg = model_forward(&m, toks[prefill + s - 1], prefill + s - 1);
        if (!lg) { model_free(&m); free(out); return NULL; }
        memcpy(out + (size_t)s * m.n_vocab, lg,
               sizeof(float) * (size_t)m.n_vocab);
    }
    // A device fault mid-run releases the backend and the forward continues
    // on the CPU (model.c), so a run that loaded on the GPU and ends without
    // it compared the CPU with itself for the rest of the steps. That is a
    // failure of the device route, not a skip: the Q3_K decode GEMV faulted
    // on every misaligned block this way and the comparison still read ok.
    if (loaded_on_gpu && !identity_device(&m)) g_fell_back = true;
    if (g_cap && !kvs_capture_take(g_cap, &m)) {
        fprintf(stderr, "kv tap: the stored rows could not be captured\n");
        model_free(&m);
        free(out);
        return NULL;
    }
    model_free(&m);
    return out;
}

// The verdict on two [steps][nv] logit sets. 0 = ok, 1 = FAILED, printed as
// the gate's last line either way (an ok only when `last`: a MoE file's free
// arm is followed by the pinned one). Kept apart from the model runs so that
// `--self-test` can drive it with synthetic inputs under the release flags.
// report_only: over the limit prints the numbers and returns 2 instead of
// failing (a MoE file's free-routing arm); a non-finite or all-zero run still
// fails, since neither is a routing outcome.
static int compare_logit_window(const float *cpu, const float *gpu, int nv, int steps,
                                double limit, bool last, bool report_only) {
    size_t n = (size_t)steps * (size_t)nv;

    // Non-finite logits on EITHER side fail before any reduction. Until
    // 2026-09-14 a single GPU NaN passed this gate: |cpu - NaN| is NaN, the
    // sum and the fraction of range became NaN, and "NaN > limit" is false,
    // so the gate printed ok (reproduced by the v0.5.3 review with clang -O2
    // and -O3 -ffast-math; the released kernels were not producing NaNs, the
    // instrument was blind to them). +/-Inf reached the limit check and
    // failed, but only by accident of the comparison's direction. The masked
    // vocabulary sentinel (-1e30 and below) is finite and stays admitted.
    // The detection lives in tests/finite_check.c, a fast-math-free TU: in
    // this one the compiler folds any NaN test, bit pattern included, to
    // false (see that file).
    size_t first_cpu = n, first_gpu = n;
    size_t n_nonfinite_cpu = count_nonfinite_f32(cpu, n, &first_cpu);
    size_t n_nonfinite_gpu = count_nonfinite_f32(gpu, n, &first_gpu);
    if (n_nonfinite_cpu || n_nonfinite_gpu) {
        size_t first_bad = first_cpu < first_gpu ? first_cpu : first_gpu;
        printf("FAIL: non-finite logits (cpu %zu, gpu %zu of %zu; first at "
               "position %zu vocab %d: cpu %g, gpu %g) — a NaN or Inf is a "
               "defect, never a rounding difference\ngpu-identity: FAILED\n",
               n_nonfinite_cpu, n_nonfinite_gpu, n, first_bad / (size_t)nv,
               (int)(first_bad % (size_t)nv), (double)cpu[first_bad],
               (double)gpu[first_bad]);
        return 1;
    }

    size_t n_diff = 0;
    double worst = 0, sum = 0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)cpu[i] - (double)gpu[i]);
        sum += d;
        if (d > worst) worst = d;
        if (memcmp(&cpu[i], &gpu[i], sizeof(float)) != 0) n_diff++;
    }
    double mean_dev = sum / (double)n;

    // Range over REAL logits only: some archs suppress vocabulary entries with
    // a large negative sentinel, which would make a fraction-of-range bound
    // vacuously true.
    double range_sum = 0;
    for (int s2 = 0; s2 < steps; s2++) {
        double lo = 1e300, hi = -1e300;
        for (int v = 0; v < nv; v++) {
            double x = (double)cpu[(size_t)s2 * nv + v];
            if (x <= -1e29) continue;
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        if (hi > lo) range_sum += hi - lo;
    }
    double range = range_sum / steps;
    double frac = range > 0 ? mean_dev / range : 1e9;

    // Anti-vacuity: all-zero logits would compare equal and prove nothing.
    double absmax = 0;
    for (size_t i = 0; i < n; i++) {
        double a = fabs((double)cpu[i]);
        if (a > absmax) absmax = a;
    }
    if (absmax < 1e-6) {
        printf("FAIL: the CPU run produced all-zero logits\n"
               "gpu-identity: FAILED\n");
        return 1;
    }

    printf("  %zu logits over %d positions | %zu differ, mean|dlogit| %.3g "
           "= %.3g of mean range %.3g (limit %g), worst %.3g\n",
           n, steps, n_diff, mean_dev, frac, range, limit, worst);

    if (frac > limit && report_only) return 2;
    if (frac > limit) {
        printf("FAIL: CPU and GPU disagree by more than reduction-order "
               "rounding — this is a missing or wrong operation on one side, "
               "not a rounding difference\ngpu-identity: FAILED\n");
        return 1;
    }
    // The figure goes on the pass line too (R6.123): the make targets print
    // only the last line of a passing run, and a gate that shows its number
    // only when it fails cannot show a drift toward its limit.
    if (last) printf("gpu-identity: ok (mean|dlogit| %.3g = %.3g of mean range, limit %g, worst %.3g)\n",
                     mean_dev, frac, limit, worst);
    return 0;
}

static int compare_logits(const float *cpu, const float *gpu, int nv, int steps,
                          double limit, bool last, bool report_only) {
    // Keep the original 24-position test intact. A longer run must pass
    // every following window independently, including a partial last one.
    int result = 0;
    for (int i = 0; i < steps; i += LOGIT_WINDOW) {
        int count = steps - i < LOGIT_WINDOW ? steps - i : LOGIT_WINDOW;
        size_t off = (size_t)i * nv;
        int rc = compare_logit_window(cpu + off, gpu + off, nv, count, limit, last && i + count == steps, report_only);
        if (rc == 1) return 1;
        if (rc == 2) result = 2;
    }
    return result;
}

// `--self-test`: the verdict function under the flags this binary was built
// with, on inputs a model run cannot be asked to produce on demand. Each
// case is one deliberate defect class or one legitimate agreement; the
// expected verdict is stated beside it. Exit 0 only when every case reads
// as it should.
static float make_bits(uint32_t b) {
    float x;
    memcpy(&x, &b, sizeof x);
    return x;
}

static int self_test(void) {
    enum { NV = 7, ST = 3, N = NV * ST };
    static float cpu[N], gpu[N];
    int fail = 0;
    struct { const char *name; size_t at; int expect; } cases[] = {
        { "equal finite logits",             (size_t)-1, 0 },
        { "one GPU NaN",                     9,          1 },
        { "one GPU +Inf",                    9,          1 },
        { "one GPU -Inf",                    9,          1 },
        { "one CPU NaN",                     9,          1 },
        { "a decisive finite disagreement",  9,          1 },
        { "a reduction-sized disagreement",  9,          0 },
        { "the masked-vocabulary sentinel",  9,          0 },
    };
    for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
        for (int i = 0; i < N; i++) {
            // a real-looking spread: range about 6 per position
            cpu[i] = (float)((i * 7) % 13) * 0.5f - 3.0f;
            gpu[i] = cpu[i];
        }
        size_t at = cases[c].at;
        switch (c) {
            case 1: gpu[at] = make_bits(0x7fc00000u); break;         // NaN
            case 2: gpu[at] = make_bits(0x7f800000u); break;         // +Inf
            case 3: gpu[at] = make_bits(0xff800000u); break;         // -Inf
            case 4: cpu[at] = make_bits(0x7fc00000u); break;         // NaN
            case 5: gpu[at] = cpu[at] + 3.0f; break;                  // missing op
            case 6: gpu[at] = cpu[at] + 1e-4f; break;                 // rounding
            case 7: cpu[at] = -1e30f; gpu[at] = -1e30f; break;        // sentinel
            default: break;
        }
        printf("self-test: %s (expect %s)\n", cases[c].name,
               cases[c].expect ? "FAILED" : "ok");
        int rc = compare_logits(cpu, gpu, NV, ST, GPU_DEV_FRAC, true, false);
        if (rc != cases[c].expect) {
            printf("SELF-TEST FAIL: '%s' read as %s, expected %s\n",
                   cases[c].name, rc ? "FAILED" : "ok",
                   cases[c].expect ? "FAILED" : "ok");
            fail = 1;
        }
    }
    // A bad tail position would pass averaged over all 25 positions.
    float x[2 * (LOGIT_WINDOW + 1)], y[2 * (LOGIT_WINDOW + 1)];
    for (int i = 0; i < 2 * (LOGIT_WINDOW + 1); i++) x[i] = y[i] = (float)(i % 2);
    y[2 * LOGIT_WINDOW] = 0.01f;
    if (compare_logits(x, y, 2, LOGIT_WINDOW + 1, GPU_DEV_FRAC, false, true) != 2) {
        printf("SELF-TEST FAIL: a bad partial window was lost\n");
        fail = 1;
    }
    printf(fail ? "gpu-identity self-test: FAILED\n"
                : "gpu-identity self-test: ok (%zu cases)\n",
           1 + sizeof cases / sizeof *cases);
    return fail;
}

// GPU_ID_F16_REPLAY=1: the default f16 cache's device arm against the CPU, at the codes (kv_straddle.h, rules
// F1-F5), for a backend that holds no f32 rows (gpu_kv_f32_ok false: Metal), where GPU_ID_KV=f32 cannot take
// the f16 rounding away. Opt-in, for the fixture lines that name it (make test-metal-gemma4-identity); the CPU is run
// again adopting the device's code at each adjacent f16 straddle, and the logits limit is taken against that
// replay, the direct figure printed beside it.
//
// GPU_ID_F16_REPLAY_PERTURB (negative controls, each must FAIL): float (one device value moved 128 ulps of its
// row's amax, its code re-rounded: F2), code (one device code two f16 steps off its float: F1, not adopted),
// step (one device code ONE step off its float, an adjacent difference the device did not round: F1, not
// adopted), nan (one device code a NaN: F1 and nonfinite), nanfloat (one device pre-store float a NaN, its code
// kept: the bit test of fpclass.h, which -ffast-math cannot fold away), partial (the replay skips one position's
// rows: F5).
static bool kv_f16_perturb(kvs_capture *cd, const char *how) {
    int l = -1;
    for (int k = cd->n_layer / 2; k < cd->n_layer && l < 0; k++) if (cd->owns[k]) l = k;
    for (int k = 0; k < cd->n_layer && l < 0; k++) if (cd->owns[k]) l = k;
    if (l < 0) return false;
    int p = cd->n_pos / 2, kd = cd->kv_dim[l];
    float *x = (float *)kvs_cap_x(cd, l, p, 0);
    uint16_t *c = (uint16_t *)kvs_cap_codes(cd, l, p, 0);
    int j = 0;
    float amax = 0;
    for (int k = 0; k < kd; k++) {
        if (fabsf(x[k]) > fabsf(x[j])) j = k;
        amax = fmaxf(amax, fabsf(x[k]));
    }
    if (!strcmp(how, "float")) {
        x[j] += (float)(128.0 * ((double)nextafterf(amax, FLT_MAX) - (double)amax)) * (x[j] < 0 ? -1.0f : 1.0f);
        c[j] = f32_to_f16(x[j]);
    } else if (!strcmp(how, "code")) {
        c[j] = (uint16_t)(c[j] + 2);
    } else if (!strcmp(how, "step")) {
        c[j] = (uint16_t)(c[j] + 1);
    } else if (!strcmp(how, "nan")) {
        c[j] = 0x7e00;
    } else if (!strcmp(how, "nanfloat")) {
        uint32_t qnan = 0x7fc00000u;
        memcpy(&x[j], &qnan, sizeof qnan);
    } else {
        printf("  perturbation %s: unknown (float, code, step, nan, nanfloat, partial)\n", how);
        return false;
    }
    printf("  perturbation %s: device layer %d pos %d K[%d]\n", how, l, p, j);
    return true;
}

static int kv_f16_stage(const char *path, const int32_t *toks, int n_tok, int nv,
                        const kvs_capture *cc, kvs_capture *cd, float **replay) {
    long rows, elems;
    if (cc->kind_k != KVS_F16 || cc->kind_v != KVS_F16 || cd->kind_k != KVS_F16 || cd->kind_v != KVS_F16 ||
        !kvs_f16_coverage(cc, cd, &rows, &elems) || rows == 0) {
        printf("FAIL: the f16 replay needs two f16 captures of one geometry (kinds %d/%d against %d/%d)\n",
               cc->kind_k, cc->kind_v, cd->kind_k, cd->kind_v);
        return 1;
    }
    const char *how = getenv("GPU_ID_F16_REPLAY_PERTURB");
    bool partial = how && !strcmp(how, "partial");
    if (how && *how && !partial && !kv_f16_perturb(cd, how)) return 1;
    int fail = 0;
    kvs_f16_stats d;
    kvs_f16_init(&d);
    d.want_rows = rows;
    d.want_elems = elems;
    kvs_f16_compare(&d, cc, cd);
    // direct: F1, the finite codes and the coverage gate here; the counts are printed (the replay judges them)
    kvs_f16_report(&d, "direct", false);
    if (d.rule1_cpu || d.rule1_dev || d.nonfinite || d.rows != rows || d.elems != elems) {
        printf("FAIL: the direct comparison: stored codes not their own floats' f16 (CPU %ld, device %ld), "
               "%ld nonfinite, or partial coverage\n", d.rule1_cpu, d.rule1_dev, d.nonfinite);
        fail = 1;
    }
    kvs_f16_replay rp;
    memset(&rp, 0, sizeof rp);
    kvs_f16_init(&rp.st);
    rp.st.want_rows = rows;
    rp.st.want_elems = elems;
    rp.dev = cd;
    rp.drop_pos = partial ? cd->n_pos / 2 : -1;
    if (partial) printf("  perturbation partial: the replay skips position %d\n", rp.drop_pos);
    kvs_capture cr;
    if (!kvs_capture_init(&cr, cc->n_layer, cc->n_pos, cc->tap.stride)) {
        printf("FAIL: f16 replay tap allocation\n");
        return 1;
    }
    cr.tap.hook = kvs_f16_replay_hook;
    cr.tap.ctx = &rp;
    g_cap = &cr;
    int nvr = 0;
    bool ur = false;
    *replay = run(path, GPU_OFF, &nvr, &ur, toks, n_tok);
    g_cap = NULL;
    kvs_capture_free(&cr);
    if (!*replay || nvr != nv) {
        printf("FAIL: the f16 replay did not run\n");
        return 1;
    }
    if (!kvs_f16_report(&rp.st, "replay", true)) {
        printf("FAIL: the device's stored f16 rows differ from the CPU's by more than adjacent rounding straddles "
               "within the bounds, or the replay did not judge every stored row (see the f16 replay line)\n");
        fail = 1;
    }
    return fail;
}

// R6.161.1: a quantised cache's device arm against the CPU, at the codes.
// A q8 or fp4 code is a rounding of a float; two backends whose floats differ
// by an ulp put a value that sits on a rounding boundary on either side of it,
// and every later position reads the changed cache (on olmo2 at head 32 one
// element at 98.499992 against 98.500000 moved an Apple GPU's q8 case from
// 5.8e-08 to 3.96e-05 of range). So the CPU is run again with a store hook that takes
// the device's block wherever the two differ by a STRADDLE (kv_straddle.h's
// rules), fails on any other difference, and the logits limit is then taken
// against that replay. The direct CPU-device figure is printed beside it.
// cc and cd: the CPU and device arms' captures, taken in their runs.
static int kv_straddle_stage(const char *path, const int32_t *toks, int n_tok, int nv,
                             const kvs_capture *cc, const kvs_capture *cd, float **replay) {
    // the bound: 4x the f16 arm's largest pre-quantisation difference, same tap
    kvs_capture f[2];
    int fail = 0;
    for (int a = 0; a < 2; a++) {
        int nvx = 0;
        bool ux = false;
        kvs_capture_init(&f[a], cc->n_layer, cc->n_pos, cc->tap.stride);
        g_cap = &f[a];
        g_kv_force = "";
        float *o = run(path, a ? GPU_AUTO : GPU_OFF, &nvx, &ux, toks, n_tok);
        g_cap = NULL;
        g_kv_force = NULL;
        if (!o) fail = 1;
        free(o);
    }
    if (fail) {
        printf("FAIL: the f16 arm the straddle bound is taken from did not run\n");
        kvs_capture_free(&f[0]);
        kvs_capture_free(&f[1]);
        return 1;
    }
    double f16max = kvs_max_au(&f[0], &f[1], cd->kind_k, cd->kind_v), bound = 4 * f16max;
    kvs_capture_free(&f[0]);
    kvs_capture_free(&f[1]);
    printf("  kv straddles : the f16 arm's largest pre-quantisation difference %.3g ulps of the block amax, "
           "bound %.3g\n", f16max, bound);

    // direct: each side's codes against its own floats (rule 1) gates; the rest is printed
    kvs_stats d;
    kvs_init(&d);
    kvs_compare(&d, cc, cd, bound, false);
    kvs_report(&d, "direct", bound);
    if (d.rule1_cpu || d.rule1_dev) {
        printf("FAIL: a side's stored codes are not the CPU quantiser's on that side's own floats (CPU %ld, "
               "device %ld blocks)\n", d.rule1_cpu, d.rule1_dev);
        fail = 1;
    }

    // the live replay
    kvs_replay rp;
    memset(&rp, 0, sizeof rp);
    kvs_init(&rp.st);
    rp.dev = cd;
    rp.bound = bound;
    kvs_capture cr;
    kvs_capture_init(&cr, cc->n_layer, cc->n_pos, cc->tap.stride);
    cr.tap.hook = kvs_replay_hook;
    cr.tap.ctx = &rp;
    g_cap = &cr;
    int nvr = 0;
    bool ur = false;
    *replay = run(path, GPU_OFF, &nvr, &ur, toks, n_tok);
    g_cap = NULL;
    kvs_capture_free(&cr);
    if (!*replay || nvr != nv) {
        printf("FAIL: the straddle replay did not run\n");
        return 1;
    }
    if (!kvs_report(&rp.st, "replay", bound)) {
        printf("FAIL: the device's stored codes differ from the CPU's by more than rounding straddles "
               "(see the replay lines)\n");
        fail = 1;
    }
    return fail;
}

#include "test_stdout.h"
// Target log probabilities for a full single-row scoring window. This
// lets the CLI test verify it is comparing the very same rows on each
// backend before judging the scores after f16 replay.
static double target_score(const float *row, int n, int target) {
    double max = row[0];
    for (int i = 1; i < n; i++) if (row[i] > max) max = row[i];
    double den = 0;
    for (int i = 0; i < n; i++) den += exp(row[i] - max);
    return row[target] - max - log(den);
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    (void)gpu_dev_limit(GPU_DEV_FRAC);   // a bad GPU_ID_LIMIT stops before any run
    if (argc > 1 && strcmp(argv[1], "--self-test") == 0) return self_test();
    const char *path = argc > 1 ? argv[1] : "test.gguf";
    if (argc > 2) g_gpu_layers = atoi(argv[2]);
    if (argc > 3) g_n_batch = atoi(argv[3]) > 0 ? atoi(argv[3]) : N_BATCH;
    if (argc > 4) {
        int n = atoi(argv[4]);
        g_n_tok = n < g_steps + 8 ? g_steps + 8 : n > MAX_TOK ? MAX_TOK : n;
    }

    if (argc > 5) {
        char *end;
        long n = strtol(argv[5], &end, 10);
        if (*end || n < LOGIT_WINDOW || n > g_n_tok - 8) {
            fprintf(stderr, "teacher-forced positions must be in [%d, %d]\n", LOGIT_WINDOW, g_n_tok - 8);
            return 1;
        }
        g_steps = (int)n;
    }

    f16_init();
    // Pin the identity route. The tiled prefill GEMM (RUNNER_METAL_MM), the
    // reassociating decode matvec (RUNNER_METAL_MV), and the grouped-MMA MoE
    // prefill (RUNNER_METAL_MOE_MM, default on since the 2026-09-01
    // ratification) are deliberately NOT byte-identical -- they answer to
    // test_tc_tol.c, test_mv_tol.c, and test_moe_mm_ab.c respectively. This
    // gate is about the contract they are exceptions to, so it forces all
    // off; leaving them at their defaults would make it fail by design.
    gpu_tc_force(0);
    gpu_mv_force(0);
    setenv_compat("RUNNER_METAL_MOE_MM", "0");

    gguf_file gf;
    if (!gguf_open(&gf, path)) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    tokenizer tk;
    if (!tokenizer_init(&tk, &gf)) {
        fprintf(stderr, "cannot init tokenizer for %s\n", path);
        gguf_close(&gf); return 1;
    }
    static int32_t toks[MAX_TOK];
    const char *score_text = getenv("GPU_ID_SCORE_TEXT");
    int n_tok = tok_encode(&tk, score_text ? score_text : TEXT, toks, g_n_tok, true, false);
    tokenizer_free(&tk);
    gguf_close(&gf);
    if (score_text) {
        if (n_tok != LOGIT_WINDOW + 1 || g_n_batch != 1 || g_steps != LOGIT_WINDOW ||
            !getenv("GPU_ID_F16_REPLAY") || strcmp(getenv("GPU_ID_F16_REPLAY"), "1")) {
            fprintf(stderr, "GPU_ID_SCORE_TEXT needs one complete window, batch 1 and f16 replay\n");
            return 1;
        }
        g_n_tok = n_tok;
    }
    if (n_tok < 8) { fprintf(stderr, "text tokenized to %d tokens\n", n_tok); return 1; }
    for (int i = n_tok; i < g_n_tok; i++) toks[i] = toks[i - n_tok + 1];
    n_tok = g_n_tok;

    printf("gpu-identity: %s | %d tokens, %d teacher-forced positions, "
           "prefill batch %d\n", path, n_tok, g_steps, g_n_batch);

    int nv_cpu = 0, nv_gpu = 0;
    bool cpu_used_gpu = false, gpu_used_gpu = false;
    // R6.161.1: a quantised cache's arms are tapped (kv_straddle_stage, below)
    const char *kvq = getenv("GPU_ID_KV");
    const char *f16e = getenv("GPU_ID_F16_REPLAY");
    bool f16rep = f16e && *f16e && strcmp(f16e, "0") != 0;
    const char *perturb = getenv("GPU_ID_F16_REPLAY_PERTURB");
    if (perturb && *perturb && !f16rep) {
        printf("FAIL: an f16 perturbation requires GPU_ID_F16_REPLAY=1\ngpu-identity: FAILED\n");
        return 1;
    }
    if (f16rep && kvq && *kvq) {
        printf("FAIL: GPU_ID_F16_REPLAY replays the f16 cache; it takes no GPU_ID_KV (%s)\ngpu-identity: FAILED\n", kvq);
        return 1;
    }
    if (f16rep && gpu_kv_f32_ok()) {
        printf("FAIL: GPU_ID_F16_REPLAY is for a backend without f32 KV rows; this one holds them: use "
               "GPU_ID_KV=f32, which takes the f16 rounding away\ngpu-identity: FAILED\n");
        return 1;
    }
    bool straddles = f16rep || (kvq && (!strcmp(kvq, "q8") || !strcmp(kvq, "fp4") || !strcmp(kvq, "k8v4")));
    static kvs_capture cap_cpu, cap_dev;
    if (straddles) {
        // the geometry the taps are sized by, from a CPU load of the file
        model_t pr;
        memset(&pr, 0, sizeof pr);
        model_params pp;
        memset(&pp, 0, sizeof pp);
        identity_adapter(&pp);
        pp.gpu_mode = GPU_OFF;
        pp.n_ctx = n_tok + 8;
        pp.n_batch = g_n_batch;
        if (!model_load(&pr, path, &pp)) { printf("gpu-identity: FAILED (probe load)\n"); return 1; }
        int stride = 0;
        for (int l = 0; l < pr.n_layer; l++)
            if (model_kv_dim(&pr, l) > stride) stride = model_kv_dim(&pr, l);
        int nl = pr.n_layer;
        model_free(&pr);
        // the last token is never fed: n_tok - 1 positions are stored
        if (!kvs_capture_init(&cap_cpu, nl, n_tok - 1, stride) ||
            !kvs_capture_init(&cap_dev, nl, n_tok - 1, stride)) {
            printf("gpu-identity: FAILED (kv tap allocation)\n");
            return 1;
        }
    }
    model_moe_pin_record(true);   // a MoE file's routing, for the pinned arm
    g_cap = straddles ? &cap_cpu : NULL;
    float *cpu = run(path, GPU_OFF, &nv_cpu, &cpu_used_gpu, toks, n_tok);
    model_moe_pin_record(false);
    if (!cpu) { printf("gpu-identity: FAILED (cpu run)\n"); return 1; }
    if (cpu_used_gpu) {
        printf("FAIL: the CPU comparison ran on the device\ngpu-identity: FAILED\n");
        free(cpu);
        return 1;
    }
    g_cap = straddles ? &cap_dev : NULL;
    float *gpu = run(path, GPU_AUTO, &nv_gpu, &gpu_used_gpu, toks, n_tok);
    g_cap = NULL;
    if (!gpu) { free(cpu); printf("gpu-identity: FAILED (gpu run)\n"); return 1; }
    if (g_kv_dropped) {
        printf("FAIL: GPU_ID_KV=%s did not engage (the load kept the f16 cache, see its kv: line): the "
               "comparison would hold f16 rows under that cache's name\ngpu-identity: FAILED\n",
               getenv("GPU_ID_KV"));
        free(cpu); free(gpu);
        return 1;
    }
    if (g_fell_back) {
        printf("FAIL: the device run lost its backend part-way and finished on the CPU "
               "(a device fault; see the gpu: lines above)\ngpu-identity: FAILED\n");
        free(cpu); free(gpu);
        return 1;
    }

    // GPU_ID_REQUIRE_SPLITK=1 (make test-cuda-qwen4exp, on a fixture built to
    // reach it): CUDA's BF16 split-K decode GEMV reduces in its own fixed tree,
    // so it answers to the CPU bound below like every device route, and it
    // must also be deterministic within the route, which a second device run
    // compared byte for byte checks. A run that fell back to the CPU or never
    // launched the kernel fails instead of skipping: the subject has to run.
    const char *req = getenv("GPU_ID_REQUIRE_SPLITK");
    bool want_splitk = req && *req && strcmp(req, "0") != 0;
    if (!gpu_used_gpu) {
        if (f16rep) {
            printf("FAIL: f16 replay requires a device run\ngpu-identity: FAILED\n");
            kvs_capture_free(&cap_cpu);
            kvs_capture_free(&cap_dev);
            free(cpu); free(gpu);
            return 1;
        }
        if (want_splitk) {
            printf("FAIL: GPU_ID_REQUIRE_SPLITK is set but the model ran on the CPU\n"
                   "gpu-identity: FAILED\n");
            free(cpu); free(gpu);
            return 1;
        }
        if (gate_no_device("gpu-identity")) { free(cpu); free(gpu); return 1; }
        printf("  skipped: no GPU, or this model fell back to the CPU — a "
               "comparison of the CPU against itself proves nothing\n"
               "gpu-identity: ok (skipped)\n");
        free(cpu); free(gpu);
        return 0;
    }
    if (f16rep) {
        // Keep the normal device bound on the unmodified logits. The replay
        // also has to meet the stricter fixture limit below.
        printf("  before the replay: direct f16 logits\n");
        float *replay = NULL;
        int rc = nv_cpu != nv_gpu || compare_logits(cpu, gpu, nv_cpu, g_steps, GPU_DEV_FRAC, false, false) ||
                 kv_f16_stage(path, toks, n_tok, nv_cpu, &cap_cpu, &cap_dev, &replay);
        if (score_text && !rc) {
            for (int i = 0; i < g_steps; i++) {
                int k = i * nv_cpu;
                double before = target_score(cpu + k, nv_cpu, toks[i + 1]);
                double after = target_score(replay + k, nv_cpu, toks[i + 1]);
                double device = target_score(gpu + k, nv_cpu, toks[i + 1]);
                printf("target-score %d %.12g %.12g %.12g\n", i, before, device, after);
            }
        }
        kvs_capture_free(&cap_cpu);
        kvs_capture_free(&cap_dev);
        free(cpu);
        if (rc) { free(gpu); free(replay); printf("gpu-identity: FAILED\n"); return 1; }
        cpu = replay;
    } else if (straddles) {
        // the direct figure, before the replay (printed, not gated)
        double sum = 0, rsum = 0;
        for (size_t i = 0; i < (size_t)g_steps * (size_t)nv_cpu; i++) sum += fabs((double)cpu[i] - (double)gpu[i]);
        for (int s2 = 0; s2 < g_steps; s2++) {
            double lo = 1e300, hi = -1e300;
            for (int v = 0; v < nv_cpu; v++) {
                double x = (double)cpu[(size_t)s2 * nv_cpu + v];
                if (x <= -1e29) continue;
                if (x < lo) lo = x;
                if (x > hi) hi = x;
            }
            if (hi > lo) rsum += hi - lo;
        }
        double before = rsum > 0 ? (sum / ((double)g_steps * nv_cpu)) / (rsum / g_steps) : 0;
        float *replay = NULL;
        int rc = kv_straddle_stage(path, toks, n_tok, nv_cpu, &cap_cpu, &cap_dev, &replay);
        kvs_capture_free(&cap_cpu);
        kvs_capture_free(&cap_dev);
        if (rc) { free(cpu); free(gpu); free(replay); printf("gpu-identity: FAILED\n"); return 1; }
        printf("  before the replay: %.3g of mean range (printed, not gated); below, the device "
               "against the CPU's replay\n", before);
        free(cpu);
        cpu = replay;
    }
    if (want_splitk) {
        unsigned long launched = gpu_splitk_dispatches();
        printf("  split-K decode launches: %lu\n", launched);
        int nv_again = 0;
        bool again_used = false;
        float *again = launched ? run(path, GPU_AUTO, &nv_again, &again_used, toks, n_tok) : NULL;
        bool same = again && again_used && nv_again == nv_gpu &&
                    memcmp(again, gpu, sizeof(float) * (size_t)g_steps * (size_t)nv_gpu) == 0;
        free(again);
        if (!launched || !same) {
            printf("FAIL: %s\ngpu-identity: FAILED\n", !launched
                   ? "the split-K decode kernel never ran on this fixture"
                   : "two device runs of the split-K route differ");
            free(cpu); free(gpu);
            return 1;
        }
        printf("  split-K route: two device runs byte-identical\n");
    }
    // GPU_ID_RECUR=1: a CUDA route that keeps the arithmetic of the route it
    // replaces (the whole-tile recurrent prefill kernels) must give device
    // logits equal to
    // the forced-off run byte for byte, and must have run: a file without the
    // format or the layer kind would compare the old route with itself.
    // This pair has no absolute anchor of its own: it proves the new route is
    // the old one, whose anchor is the CPU bound below and the publisher
    // reference gates (scripts/gold-logits.py) that route already answers to.
    //
    // GPU_ID_TC2_WIDE=1 (with RUNNER_CUDA_TC2=1 and a prefill batch over 64,
    // the third argument): TC2's 128-column tile against its 64-column one.
    // Both arms run the tensor-core route (tc), which the CPU bound below
    // switches off; the pair compares the two widths with each other.
    //
    // `quiet` names a switch held at 0 for both arms of a pair: one that
    // would otherwise take the pair's tiles from both routes, so a gate run
    // with every opt-in on still compares what the pair names. A route pin
    // (--gpu-route or RUNNER_CUDA_ROUTE naming moe-grouped) decides before
    // the switch; a run that pins it gets "never ran on this file".
    struct { const char *env, *what; void (*force)(int); unsigned long (*count)(void); bool tc;
             const char *quiet; } pairs[] = {
        { "GPU_ID_RECUR", "whole-tile recurrent prefill", gpu_recur_seq_force, gpu_recur_seq_dispatches, false, NULL },
        { "GPU_ID_TC2_WIDE", "128-column TC2 tile", gpu_tc2_wide_force, gpu_tc2_wide_dispatches, true, NULL },
        // GPU_ID_MOE_TWIN=1: the by-expert MoE prefill against the fused
        // per-token path it reproduces (a prefill tile averaging four or more
        // tokens an expert, experts of a type with GEMV twins). The grouped
        // prefill, where on, takes the tile ahead of both.
        { "GPU_ID_MOE_TWIN", "by-expert MoE prefill", gpu_moe_twin_force, gpu_moe_twin_tiles, false,
          "RUNNER_MOE_GROUPED" },
    };
    for (size_t pi = 0; pi < sizeof pairs / sizeof *pairs; pi++) {
        const char *ev = getenv(pairs[pi].env);
        if (!ev || !*ev || strcmp(ev, "0") == 0) continue;
        int nv_off = 0, nv_on = 0;
        bool off_used = false, on_used = false;
        char quiet_was[64] = "";
        if (pairs[pi].quiet) {
            const char *q = getenv(pairs[pi].quiet);
            snprintf(quiet_was, sizeof quiet_was, "%s", q ? q : "");
            setenv_compat(pairs[pi].quiet, "0");
        }
        if (pairs[pi].tc) gpu_tc_force(1);
        pairs[pi].force(0);
        unsigned long d0 = pairs[pi].count();
        float *off = run(path, GPU_AUTO, &nv_off, &off_used, toks, n_tok);
        unsigned long d1 = pairs[pi].count();
        pairs[pi].force(1);
        float *on = off ? run(path, GPU_AUTO, &nv_on, &on_used, toks, n_tok) : NULL;
        unsigned long d2 = pairs[pi].count();
        pairs[pi].force(-1);
        if (pairs[pi].tc) gpu_tc_force(0);
        if (pairs[pi].quiet) setenv_compat(pairs[pi].quiet, quiet_was);   // "" reads as unset
        bool same = off && on && off_used && on_used && nv_off == nv_on &&
                    memcmp(off, on, sizeof(float) * (size_t)g_steps * (size_t)nv_on) == 0;
        free(off); free(on);
        printf("  %s: %lu launches (forced-off arm %lu), %s\n", pairs[pi].what,
               d2 - d1, d1 - d0, same ? "byte-identical to the route it replaces" : "DIFFERENT");
        if (d2 == d1 || d1 != d0 || !same) {
            printf("FAIL: the %s %s\ngpu-identity: FAILED\n", pairs[pi].what,
                   d2 == d1 ? "never ran on this file"
                   : d1 != d0 ? "ran in the forced-off arm"
                   : "changed the logits");
            free(cpu); free(gpu);
            return 1;
        }
    }
    if (g_fell_back) {
        printf("FAIL: a device run of the pair checks lost its backend part-way\n"
               "gpu-identity: FAILED\n");
        free(cpu); free(gpu);
        return 1;
    }
    if (nv_cpu != nv_gpu) {
        printf("FAIL: vocab size differs (%d vs %d)\n", nv_cpu, nv_gpu);
        free(cpu); free(gpu);
        return 1;
    }

    // Inkling routes inside its own loop. The generic MoE recorder has
    // no choices to replay. Hold the actual routed output to the stricter
    // direct limit and fail on a miss, even when an expert choice changes.
    if (!g_expert_used || g_ink2) {
        if (g_ink2) printf("  inkling2_loop: direct comparison with free routing\n");
        int rc = compare_logits(cpu, gpu, nv_cpu, g_steps, gpu_dev_limit(GPU_DEV_FRAC), true, false);
        free(cpu); free(gpu);
        return rc;
    }

    // A MoE file: free routing at the routed bound, then the pinned arm.
    printf("  free routing (the device's own expert choices):\n");
    int rc_free = compare_logits(cpu, gpu, nv_cpu, g_steps,
                                 gpu_dev_limit(GPU_DEV_FRAC_ROUTED), false, true);
    free(gpu);
    if (rc_free == 1) { free(cpu); return 1; }
    if (rc_free == 2)
        printf("  free routing is over the routed bound: expert choices tipped, "
               "counted below; the pinned arm is the verdict\n");
    const char *why = NULL;
    size_t routings = model_moe_pin_replay(true, &why);
    if (!routings) {
        printf("FAIL: the routing pin has nothing to replay (%s)\ngpu-identity: FAILED\n",
               why ? why : "no cause given");
        free(cpu);
        return 1;
    }
    int nv_pin = 0;
    bool pin_used = false;
    float *pin = run(path, GPU_AUTO, &nv_pin, &pin_used, toks, n_tok);
    model_moe_pin_replay(false, NULL);
    unsigned long forced, differed, missing;
    model_moe_pin_counts(&forced, &differed, &missing);
    unsigned long slots = (unsigned long)routings * (unsigned long)g_expert_used;
    printf("  routing pin: %zu routings from the CPU run, %lu of %lu expert slots "
           "forced, %lu of them (%.3g) differed from the device's own choice\n",
           routings, forced, slots, differed, forced ? (double)differed / (double)forced : 0.0);
    // Every routing forced exactly once: a router the pin does not reach
    // would measure free routing again under the tighter bound.
    if (!pin || !pin_used || g_fell_back || nv_pin != nv_cpu || forced != slots || missing) {
        printf("FAIL: %s\ngpu-identity: FAILED\n",
               !pin ? "the pinned device run failed"
               : !pin_used || g_fell_back ? "the pinned run did not stay on the device"
               : nv_pin != nv_cpu ? "vocab size differs in the pinned run"
               : "the pin did not reach every routing of the device run (a router "
                 "RUNNER_MOE_REPLAY does not pin on this backend)");
        free(cpu); free(pin);
        return 1;
    }
    double tipped = forced ? (double)differed / (double)forced : 0.0;
    if (tipped > GPU_TIP_FRAC) {
        printf("FAIL: the device's router chose another expert at %lu of %lu slots "
               "(%.3g, bound %g): more than near-ties tipped by rounding, a router "
               "that computes something else\ngpu-identity: FAILED\n",
               differed, forced, tipped, GPU_TIP_FRAC);
        free(cpu); free(pin);
        return 1;
    }
    printf("  pinned routing (the CPU run's expert choices):\n");
    int rc = compare_logits(cpu, pin, nv_cpu, g_steps, gpu_dev_limit(GPU_DEV_FRAC), true, false);
    free(cpu); free(pin);
    return rc;
}
