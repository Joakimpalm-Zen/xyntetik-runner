// R4.48.9: Inkling 2 Mini on CUDA, G1 (the weights on the device) and G2 (the forward's pieces) on the tiny
// inkling2_loop files (tests/inkling2_tiny.py: the dense projections F32, BF16 and Q8_0; the experts NVFP4 with their
// per-expert .scale on both stacks). Needs the CUDA backend and a CUDA device; without either it says so and exits 77
// (skipped), never a pass. The backend is the build's (RUNNER_GPU_CUDA): a Metal build has a device but no CUDA route.
//
// TOLERANCES, fixed before the first run (the supervisor's G2 rule):
//   - rows: the CUDA rows within 1e-4 of the reference route's rows, relative to the largest reference logit (the
//     fast CPU route's T1 bound), and NOT byte-identical to them (a different order of sums);
//   - invariance: byte-identical at -b 64 and -b 8, and across two loads (one fixed order per op);
//   - finite: a value that is not finite (counted by its bits) fails (c), (d) and (e), whatever the distance says;
//   - control: the expert factor left out on the device (RUNNER_INKLING2_CUDA_TEST_NO_FACTOR=1, test-only) is at least
//     10 times further from the reference than the CUDA route.
//
// The reference here is the CPU's reference route (RUNNER_INKLING2_ROUTE=reference: the serial float32 engine).
//  G1 (a) the route: loaded with the GPU allowed, the instance runs on CUDA (model_inkling2_cuda true; GPU off: false);
//     (b) every matrix on the device (projections, head) and both expert stacks, read back from the device through the
//         test-only accessor model_inkling2_cuda_readback, equal the host decode (dequant_row; for the stacks the
//         stored rows, the factor separate) bit for bit;
//  G2 (c) rows near the reference and not equal (above); (d) invariance (above); (e) the control (above).
//     (f) a failed upload (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PUT_FAIL=k: the k-th device tensor's put fails) after a
//         successful bind in the same process: the instance falls back to the CPU and gives the fast CPU route's rows
//         byte for byte, or refuses; never a row that is not finite (the second read's P0).
//     (g) what goes up is what the device computes (the second read's P1): the token embedding (read on the host)
//         stays on the host and the head goes up; on the F16 file (a type the device products do not take) the F16
//         projections stay on the host and the rows are the (c) rows' kind; a --cpu-moe load keeps every expert
//         stack on the host, and its rows too are within 1e-4 of the reference and finite.
//     (h) a device product that fails (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_LIN_FAIL=k: the k-th product fails) refuses
//         that forward and every later one on the instance, never a row (the second read's P2).
//     (i) each device kernel the products take (F32, BF16, Q8_0, NVFP4 with and without its factor, IQ3_XXS: the
//         tiny file's 64-value rows cannot hold IQ3_XXS's 256-value blocks) through gpu.h's gpu_ink2_put and
//         gpu_ink2_lin, from row 5 of a stored matrix, 3 columns, within 1e-4 of float64 sums over dequant_row's
//         decode (relative to the largest), finite. (d) and (e) run on all three files.
//  G2b step 1 (the expert body on the device, the router on the host):
//     (j) a forward runs each application's expert body as ONE device call (model_inkling2_cuda_calls: n_app calls
//         for a one-chunk forward), on F32, BF16 and Q8_0; the rows still pass (c), (d), (e);
//     (k) gpu_ink2_experts on a synthetic NVFP4 layer at the real model's widths (H 2304, F 1152: more than one block
//         in x for every kernel; E 5, one expert with no positions; 6 positions, 2 experts each) against float64 on the
//         host (dequant_row's decode; Inkling's SwiGLU in double), within 1e-4 of each position's largest value
//         (itself above 1e-6), finite. x is one-hot, so each gate value is one decoded weight times the expert's
//         factor: random codes (all 16 E2M1 values), the largest (448) and the smallest UE4M3 scale and all-zero
//         blocks, gate rows unlike their up rows, and the factors 1e-3, 1, 10, 0.05 put gates near 0, in range, beyond
//         +-10. A launch's position list with a repeat (test-only RUNNER_INKLING2_CUDA_TEST_DUP_IDX) refuses;
//     (l) a --cpu-moe load runs no device expert body (its stacks are on the host).
//  G2b step 2's B (one device copy per file and placement; the server's slots are its own instances):
//     (p) two loads of the BF16 file share ONE device copy (the placement accessor's handle) and give the same rows;
//         two instances forwarding at once on it give the sequential rows; the first freed, the second's rows do
//         not move; both freed, the device's free memory is back within 2 MiB of the figure before the first bind.
//         With the free memory capped (test-only RUNNER_INKLING2_CUDA_TEST_FREE) between the --cpu-moe need and
//         the whole need, both loads take the expert stacks on the host (M) and share; below both, both run on the
//         CPU (C). Never one instance on the device beside another on the CPU.
//  LoRA on the CUDA route (the supervisor's check C, before G2b step 2): the adapter's term is added on the host after
//  each attention product returns (ink2_lora_apply after ink2_lin_rows), on either route. Bars fixed before the run:
//     (q) the BF16 file with tests/inkling2_tiny.py --lora's adapter (all four attention slots of every layer): the
//         CUDA rows within 1e-4 of the CPU fast route's rows with the same adapter, finite; the adapter moves the CUDA
//         rows at least 10 times further than that distance; at scale 0 the CUDA rows equal the base CUDA rows byte
//         for byte.
//  R4.48.9.2, an operation-level gate (tests/test_inkling2_vmath.c's SwiGLU case, on the device):
//     (sw) the expert body's own SwiGLU, k_ink2_swiglu and the fused body's k_ink2_swiglu_n, against pmath.h's double
//         forms within 20 u (u = 2^-24), over g and u at every sign and 41 magnitudes from 1e-6 to 1e4 and 0, every
//         pair, at Inkling's caps 4 / 25 and the tiny files' 1 / 2, F 64 and 67. The rule is the host gate's, and its
//         anchor the CUDA C Programming Guide's maximum errors (tanhf and expf 2 ulp, at most 4 u); its live control,
//         the kernel's statements with the cancelling float32 tanh, must exceed the bound.
//
// usage: test_inkling2_cuda TINY_F32.gguf TINY_BF16.gguf TINY_Q8_0.gguf TINY_F16.gguf TINY_LORA.gguf
#include "model.h"
#include "gpu.h"
#include "inkling2_model.h"
#include "inkling2.h"
#include "compat.h"
#include "quants.h"
#include "fp16.h"
#include "pmath.h"   // (sw): pm_exp_d, the SwiGLU's double reference
#include <float.h>
#include <math.h>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>   // D1a's tanh check: the reference with the FTZ / DAZ modes off (_mm_getcsr / _mm_setcsr)
#endif
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_TOK = 24 };
static const int32_t PROMPT[N_TOK] = { 1, 5, 9, 2, 7, 3, 8, 4, 6, 0, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61 };
static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); fails++; } else { printf("ok: " __VA_ARGS__); printf("\n"); } } while (0)
// R4.48.71: one source for the CUDA and the Metal backends. A check whose piece this backend does not run yet prints
// SKIP and is counted apart: never a pass, never a fail
static int skips;
#define SKIPC(...) do { printf("SKIP: " __VA_ARGS__); printf("\n"); skips++; } while (0)

// R4.48.64.22.6.1: a case that sets a switch for its own arms keeps the value it found, and puts it back when it ends
// (empty when it was unset: since R4.48.64.22.6 unset and empty both give a switch's default, on; "0" turns it off),
// so the suite keeps the environment's switches for the cases after it
static char *env_keep(const char *name) {
    const char *v = getenv(name);
    return v ? strdup(v) : NULL;
}
static void env_put_back(const char *name, char *kept) {
    plat_setenv(name, kept ? kept : "");
    free(kept);
}

static bool cpu_moe;   // the next loads' --cpu-moe
static int n_seq;      // the next loads' slot count (model_params.n_seq: a server's --parallel)
static int ctx_len;    // the next loads' -c (0: 64)
static bool kv_q8_on;  // R4.48.8.5: the next loads' --kv q8
// R4.48.64.20: core_case's and core_case_q8's heads and K/V heads (4 on 2 unless a case sets them: Inkling 2 Mini has
// 3 heads a K/V head)
static int core_nh = 4, core_nkv = 2;
static float *rows(model_t *m);
// (p): forwards on two instances at once, each on its own thread, over one shared device copy
typedef struct { model_t *m; float *out[4]; } par_job;
static void *par_run(void *a) {
    par_job *j = a;
    for (int k = 0; k < 4; k++) j->out[k] = rows(j->m);
    return NULL;
}
// the selection observer's C check: calls, positions, positions without exactly n_used experts, negative margins,
// and the distinct experts summed over calls (each distinct expert of a call is two products on the per-product path)
static struct { long calls, positions, bad_count, bad_margin, distinct; int want_used; } obs;
static void obs_fn(void *ctx, int block, int T, int E, const unsigned char *chosen, const float *margin) {
    (void)ctx; (void)block;
    obs.calls++;
    for (int e = 0; e < E; e++) {
        int any = 0;
        for (int t = 0; t < T; t++) any |= chosen[(size_t)t * E + e];
        obs.distinct += any;
    }
    for (int t = 0; t < T; t++) {
        int k = 0;
        for (int e = 0; e < E; e++) k += chosen[(size_t)t * E + e] != 0;
        obs.positions++;
        obs.bad_count += k != obs.want_used;
        obs.bad_margin += !(margin[t] >= 0.0f);
    }
}
static model_t *load_route(const char *path, bool gpu, bool no_factor, int n_batch, const char *route) {
    plat_setenv("RUNNER_INKLING2_ROUTE", route);
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_FACTOR", no_factor ? "1" : "");
#ifdef RUNNER_GPU_CUDA
    plat_setenv("RUNNER_INKLING2_CUDA", gpu ? "1" : "");
#endif
    model_params p;
    memset(&p, 0, sizeof p);
    p.gpu_mode = gpu ? GPU_AUTO : GPU_OFF;
    p.n_threads = 2;
    p.n_ctx = ctx_len > 0 ? ctx_len : 64;
    p.n_batch = n_batch;
    p.cpu_moe = cpu_moe;
    p.n_seq = n_seq;
    p.kv_q8 = kv_q8_on;
    model_t *m = calloc(1, sizeof *m);
    if (!m || !model_load(m, path, &p)) { free(m); return NULL; }
    return m;
}
static model_t *load(const char *path, bool gpu, bool no_factor, int n_batch) {
    // the CPU side is the reference route (the serial float32 engine), not the CPU's default fast route
    return load_route(path, gpu, no_factor, n_batch, gpu ? "" : "reference");
}
// NaN and infinity by their bits (all exponent bits set): this file builds with -ffast-math, under which isfinite()
// may fold to true
static size_t n_nonfinite(const float *a, size_t n) {
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, a + i, sizeof u);
        k += (u & 0x7f800000u) == 0x7f800000u;
    }
    return k;
}
static float *rows_n(model_t *m, const int32_t *prompt, int n_tok) {
    float *r = malloc(sizeof(float) * (size_t)n_tok * (size_t)m->n_vocab);
    for (int pos = 0; r && pos < n_tok;) {
        const int n = n_tok - pos < m->n_batch ? n_tok - pos : m->n_batch;
        if (!model_inkling2_forward(m, prompt + pos, n, pos, true, true)) { free(r); return NULL; }
        for (int b = 0; b < n; b++)
            memcpy(r + (size_t)(pos + b) * (size_t)m->n_vocab, model_inkling2_row(m, b), sizeof(float) * (size_t)m->n_vocab);
        pos += n;
    }
    return r;
}
static float *rows_p(model_t *m, const int32_t *prompt) { return rows_n(m, prompt, N_TOK); }
// D1d.3b (ak2): the prompt one position a call whatever the instance's -b (each a resident step when the step is on)
static float *rows_steps(model_t *m) {
    float *r = malloc(sizeof(float) * (size_t)N_TOK * (size_t)m->n_vocab);
    for (int pos = 0; r && pos < N_TOK; pos++) {
        if (!model_inkling2_forward(m, PROMPT + pos, 1, pos, true, true)) { free(r); return NULL; }
        memcpy(r + (size_t)pos * (size_t)m->n_vocab, model_inkling2_row(m, 0), sizeof(float) * (size_t)m->n_vocab);
    }
    return r;
}
static void *par_run_steps(void *a) {
    par_job *j = a;
    for (int k = 0; k < 4; k++) j->out[k] = rows_steps(j->m);
    return NULL;
}
static float *rows(model_t *m) { return rows_p(m, PROMPT); }
static void drop(model_t *m) { if (m) { model_free(m); free(m); } }
// R4.48.47 stage A: an instance with the resident prompt on (pd) or off, the TEST-ONLY width cap, head pieces and poison
// set for its load only (each in the share key, so no two variants share a program)
static model_t *load_pd(const char *path, int n_batch, bool pd, const char *cap, const char *hc, const char *poison) {
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV", pd ? "" : "1");
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_T", cap ? cap : "");
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_HEAD_COLS", hc ? hc : "");
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_POISON", poison ? poison : "");
    model_t *m = load(path, true, false, n_batch);
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV", "1");
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_T", "");
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_HEAD_COLS", "");
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_POISON", "");
    return m;
}
// a longer prompt for the chunk boundaries (ar): 40 byte-level ids
static const int32_t PROMPT_L[40] = { 1, 5, 9, 2, 7, 3, 8, 4, 6, 0, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
                                      47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139 };
// the first n_prompt ids as a prompt (chunks of the instance's -b, every row kept), then the rest of PROMPT one
// position a call (each a decode: the resident step when it is on, else the per-op route); every row of the N_TOK
static float *prompt_then_steps(model_t *m, int n_prompt) {
    const size_t V = (size_t)m->n_vocab;
    float *r = malloc(sizeof(float) * (size_t)N_TOK * V);
    for (int pos = 0; r && pos < N_TOK;) {
        const int n = pos >= n_prompt ? 1 : n_prompt - pos < m->n_batch ? n_prompt - pos : m->n_batch;
        if (!model_inkling2_forward(m, PROMPT + pos, n, pos, true, true)) { free(r); return NULL; }
        for (int b = 0; b < n; b++) memcpy(r + (size_t)(pos + b) * V, model_inkling2_row(m, b), sizeof(float) * V);
        pos += n;
    }
    return r;
}
// a prompt of n ids with only its last row wanted (INK2_LOGITS_LAST on its last chunk): that row
static float *last_row(model_t *m, const int32_t *prompt, int n) {
    const size_t V = (size_t)m->n_vocab;
    float *r = malloc(sizeof(float) * V);
    const float *lg = r ? model_inkling2_forward(m, prompt, n, 0, true, false) : NULL;
    if (!lg) { free(r); return NULL; }
    memcpy(r, lg, sizeof(float) * V);
    return r;
}
// a value that is not finite on either side scores as a failure (1e30), whatever the compiler makes of a NaN compare
// (an IEEE compare with NaN is false, so a plain maximum would skip it; the second read's P1)
static double rel_diff(const float *a, const float *ref, size_t n) {
    if (n_nonfinite(a, n) || n_nonfinite(ref, n)) return 1e30;
    double d = 0, top = 0;
    for (size_t i = 0; i < n; i++) {
        if (fabs((double)a[i] - ref[i]) > d) d = fabs((double)a[i] - ref[i]);
        if (fabs((double)ref[i]) > top) top = fabs((double)ref[i]);
    }
    return top > 0 ? d / top : d;
}

// G2b 2a (n): the device core over a K/V ring through the given chunks (consecutive positions from 0), each chunk's
// output against float64 on the host over the same keys (4 heads on 2 K/V heads, ext 16, the sinks varied). The
// largest difference relative to the largest value; *nf the values not finite, *cmp the values compared; 1 if the
// device did not run.
// *ndiff: the output values whose bits differ from the TEST-ONLY reference kernel's (k_ink2_attn_ref, the core before
// the decode fix) run on its own ring over the same chunks (want 0: the fix changes no bit).
// (ae), the second read's P2 3: what the helpers below observed of their last device call (gpu_ink2_test_stats): the
// batched dispatches it ran, the handle's buffer capacities after it (caps: x, attention output, gathered x,
// activations, stored logits), an expert call's columns and experts of 16+ columns, the attention's largest logits
// buffer and its smallest attention-output buffer short of T + 16 columns ((size_t)-1: none short)
static struct {
    long nb;
    size_t caps[5];
    long nall, nbig;
    int Q;
    bool core_unreserved;
    size_t alg_max, aatt_min;
    int dense_rb;      // (drb): lin_identity sets the row-blocked dense Q6_K twin for its batched call: 1 on, 2 off
    long nrb;          // (drb): that call's row-blocked dispatches (-1: the kernel did not load)
} g_obs;

// R4.48.8.5 (n8): the device core over a q8 ring against the same core over a float32 ring holding the q8 round trip
// of every K and V row (quants.c q8_quant_row, then (float)q * d), through the given chunks: the q8 twins read each
// value exactly, so every output bit must be the float32 kernels' (*nd_prod the production pair's differing values,
// *nd_ref the reference kernels'). The q8 ring is application 1 of two packed into one allocation (its ring at an
// offset), the float32 one its own. *cmp the values compared; false if the device did not run.
static void q8_round_trip(const float *x, float *y, int n_rows, int C) {
    unsigned char *b = malloc((size_t)(C / 32) * 34);
    for (int r = 0; b && r < n_rows; r++) {
        q8_quant_row(x + (size_t)r * C, b, C);
        for (int k = 0; k < C / 32; k++) {
            uint16_t d;
            memcpy(&d, b + (size_t)k * 34, 2);
            const float df = f16_to_f32(d);
            for (int j = 0; j < 32; j++) y[(size_t)r * C + 32 * k + j] = (float)(int8_t)b[(size_t)k * 34 + 2 + j] * df;
        }
    }
    free(b);
}
static bool core_case_q8(int hd, int global, int window, int R, const int *chunks, int n_chunks, long *nd_prod,
                         long *nd_ref, long *cmp, long *nd_pr) {
    const int NH = core_nh, NKV = core_nkv;
    enum { EXT = 16 };
    const int C = NKV * hd, Q = NH * hd;
    int NP = 0, Tmax = 0;
    for (int c = 0; c < n_chunks; c++) { NP += chunks[c]; if (chunks[c] > Tmax) Tmax = chunks[c]; }
    const float scale = 1.0f / sqrtf((float)hd);
    uint32_t seed = 9191u + (uint32_t)hd;
#define RND() ((float)((int)((seed = seed * 1664525u + 1013904223u) >> 9) % 2001 - 1000) / 1000.0f)
    float *q = malloc(sizeof(float) * (size_t)NP * Q), *k = malloc(sizeof(float) * (size_t)NP * C);
    float *v = malloc(sizeof(float) * (size_t)NP * C), *kq = malloc(sizeof(float) * (size_t)NP * C);
    float *vq = malloc(sizeof(float) * (size_t)NP * C), *rl = malloc(sizeof(float) * (size_t)NP * NH * EXT);
    float *sk = malloc(sizeof(float) * (size_t)NP * NH), *a8 = malloc(sizeof(float) * (size_t)Tmax * Q);
    float *af = malloc(sizeof(float) * (size_t)Tmax * Q), *ap = malloc(sizeof(float) * (size_t)Tmax * Q);
    int *pos = malloc(sizeof(int) * (size_t)NP);
    bool ran = q && k && v && kq && vq && rl && sk && a8 && af && ap && pos;
    for (int i = 0; ran && i < NP * Q; i++) q[i] = RND();
    for (int i = 0; ran && i < NP * C; i++) { k[i] = RND(); v[i] = RND(); }
    for (int i = 0; ran && i < NP * NH * EXT; i++) rl[i] = 2.0f * RND();
    for (int i = 0; ran && i < NP * NH; i++) sk[i] = i % 7 == 0 ? -20.0f : i % 11 == 0 ? 5.0f : RND();
    for (int i = 0; ran && i < NP; i++) pos[i] = i;
#undef RND
    if (ran) { q8_round_trip(k, kq, NP, C); q8_round_trip(v, vq, NP, C); }
    gpu_ink2 *h = ran ? gpu_ink2_bind() : NULL;
    const int rows2[2] = { R / 2 + 1, R }, cw2[2] = { C, C }, rows1[1] = { R }, cw1[1] = { C };
    static const unsigned char pk[2] = { 1, 1 };
    gpu_ink2_kv *k8 = h ? gpu_ink2_kv_new(h, 2, rows2, cw2, 0, 1, pk) : NULL, *kf = h ? gpu_ink2_kv_new(h, 1, rows1, cw1, 0, 0, NULL) : NULL;
    gpu_ink2_kv *k8r = h ? gpu_ink2_kv_new(h, 2, rows2, cw2, 0, 1, pk) : NULL, *kfr = h ? gpu_ink2_kv_new(h, 1, rows1, cw1, 0, 0, NULL) : NULL;
    ran = ran && k8 && kf && k8r && kfr && gpu_ink2_reserve_attn(h, Tmax, Q, NH, EXT, NP);
    for (int c = 0, p0 = 0; ran && c < n_chunks; p0 += chunks[c], c++) {
        const int T = chunks[c];
        for (int ref = 0; ran && ref < 2; ref++) {
            gpu_ink2_test_attn_ref(h, ref);
            ran = gpu_ink2_attn(h, ref ? k8r : k8, 1, T, pos + p0, q + (size_t)p0 * Q, k + (size_t)p0 * C, v + (size_t)p0 * C,
                                rl + (size_t)p0 * NH * EXT, sk + (size_t)p0 * NH, a8, NH, NKV, hd, window, global, EXT, scale) &&
                  gpu_ink2_attn(h, ref ? kfr : kf, 0, T, pos + p0, q + (size_t)p0 * Q, kq + (size_t)p0 * C, vq + (size_t)p0 * C,
                                rl + (size_t)p0 * NH * EXT, sk + (size_t)p0 * NH, af, NH, NKV, hd, window, global, EXT, scale);
            gpu_ink2_test_attn_ref(h, 0);
            for (size_t x = 0; ran && x < (size_t)T * Q; x++) {
                uint32_t ua, ub, up;
                memcpy(&ua, a8 + x, sizeof ua);
                memcpy(&ub, af + x, sizeof ub);
                *(ref ? nd_ref : nd_prod) += ua != ub;
                if (!ref) (*cmp)++;
                // R4.48.64.20: the production q8 core against the reference q8 kernel, the same q8 ring's values
                if (!ref) ap[x] = a8[x];
                else { memcpy(&up, ap + x, sizeof up); *nd_pr += ua != up; }
            }
        }
    }
    gpu_ink2_kv_free(k8); gpu_ink2_kv_free(kf); gpu_ink2_kv_free(k8r); gpu_ink2_kv_free(kfr);
    if (h) gpu_ink2_free(h);
    free(q); free(k); free(v); free(kq); free(vq); free(rl); free(sk); free(a8); free(af); free(ap); free(pos);
    return ran;
}
// R4.48.64.20 (n10), the review's deep case: one query of a full layer over nk keys (32,768 and 98,304) at Inkling 2 Mini's
// shape (24 heads on 8 K/V heads, head_dim 128), a float32 or a q8 ring of nk rows, the one-query core by K/V head
// against the reference kernel on the same ring, byte for byte (the 64-bit offsets at real size too). The ring is
// filled cheaply: the positions before the query run in chunks as a sliding call of window 1 (each query reads only
// its own key), which stores every K/V row as a full layer's call does; the query then runs global over every key, the
// production core first, then the reference kernel (the call stores the query's own row again, the same bytes).
// R4.48.64.21 (pc10): the last call a chunk of tq queries (the two-pass core at tq > 1) at positions nk - tq .. nk - 1.
// pair: the handle bound with TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1 (the pair over the stored logits, the
// path where the two-pass core cannot run); *alg (if given) the stored-logits buffer's bytes after the last call.
// *nd the output values whose bits differ, *cmp the values compared; false if the device did not run.
static bool deep_case_x(bool q8, int nk, int tq, bool pair, long *nd, long *cmp, size_t *alg) {
    enum { NH = 24, NKV = 8, HD = 128, EXT = 16, TC = 4096 };
    const int C = NKV * HD, Q = NH * HD;
    const float scale = 1.0f / sqrtf((float)HD);
    float *q = calloc((size_t)TC * Q, sizeof(float)), *k = malloc(sizeof(float) * (size_t)TC * C);
    float *v = malloc(sizeof(float) * (size_t)TC * C), *rl = malloc(sizeof(float) * (size_t)TC * NH * EXT);
    float *sk = malloc(sizeof(float) * (size_t)TC * NH), *ap = malloc(sizeof(float) * (size_t)TC * Q);
    float *ar = malloc(sizeof(float) * (size_t)TC * Q);   // the fill's outputs too (not compared)
    int *pos = malloc(sizeof(int) * (size_t)TC);
    bool ran = q && k && v && rl && sk && ap && ar && pos;
    uint32_t seed = 31337u + (uint32_t)nk + (q8 ? 7u : 0u) + 101u * (uint32_t)(tq - 1);
#define RND() ((float)((int)((seed = seed * 1664525u + 1013904223u) >> 9) % 2001 - 1000) / 1000.0f)
    char keep[8] = "";
    if (pair) {
        const char *ev = getenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE");
        snprintf(keep, sizeof keep, "%s", ev ? ev : "");
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE", "1");   // read when the handle binds
    }
    gpu_ink2 *h = ran ? gpu_ink2_bind() : NULL;
    if (pair) plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE", keep);
    const int rows[1] = { nk }, cw[1] = { C };
    gpu_ink2_kv *kv = h ? gpu_ink2_kv_new(h, 1, rows, cw, 0, q8 ? 1 : 0, NULL) : NULL;
    ran = ran && kv && gpu_ink2_reserve_attn(h, TC, Q, NH, EXT, nk);
    for (int p0 = 0; ran && p0 < nk;) {
        const bool last = p0 == nk - tq;
        const int T = last ? tq : (nk - tq - p0 < TC ? nk - tq - p0 : TC);
        if (last)
            for (int i = 0; i < T * Q; i++) q[i] = RND();
        for (int i = 0; i < T * C; i++) { k[i] = RND(); v[i] = RND(); }
        for (int i = 0; i < T * NH * EXT; i++) rl[i] = 2.0f * RND();
        for (int i = 0; i < T * NH; i++) sk[i] = i % 7 == 0 ? -20.0f : i % 11 == 0 ? 5.0f : RND();
        for (int t = 0; t < T; t++) pos[t] = p0 + t;
        if (!last) {
            ran = gpu_ink2_attn(h, kv, 0, T, pos, q, k, v, rl, sk, ar, NH, NKV, HD, 1, 0, EXT, scale);
        } else {
            ran = gpu_ink2_attn(h, kv, 0, T, pos, q, k, v, rl, sk, ap, NH, NKV, HD, nk, 1, EXT, scale);
            gpu_ink2_test_attn_ref(h, 1);
            ran = ran && gpu_ink2_attn(h, kv, 0, T, pos, q, k, v, rl, sk, ar, NH, NKV, HD, nk, 1, EXT, scale);
            gpu_ink2_test_attn_ref(h, 0);
            for (int x = 0; ran && x < T * Q; x++) {
                uint32_t ua, ub;
                memcpy(&ua, ap + x, sizeof ua);
                memcpy(&ub, ar + x, sizeof ub);
                *nd += ua != ub;
                (*cmp)++;
            }
        }
        p0 += T;
    }
#undef RND
    if (alg && h) { size_t cp[5]; *alg = gpu_ink2_test_stats(h, cp) >= 0 ? cp[4] : 0; }
    gpu_ink2_kv_free(kv);
    if (h) gpu_ink2_free(h);
    free(q); free(k); free(v); free(rl); free(sk); free(ap); free(ar); free(pos);
    return ran;
}
static bool deep_case(bool q8, int nk, int tq, long *nd, long *cmp) { return deep_case_x(q8, nk, tq, false, nd, cmp, NULL); }
// R4.48.64.22.7 (dc8): the wide q8 core (k_ink2_attn_dcore_w_q8) on BOUNDARY rows at Inkling 2 Mini's shape (24 heads on
// 8 K/V heads, head_dim 128): every V block one of five scales (zero, the largest half 65504, the smallest subnormal
// 2^-24, the smallest normal 2^-14, 1; the block's largest magnitude 127 times it, so the q8 store keeps it exactly) and
// four code patterns (all -127, all 127, +-127 between zeros, a ramp -127 .. 119), cycling by position and block; the
// keys random. A ring of R rows filled as deep_case_x fills it (window 1 calls), then ONE query at position nk - 1, a
// full layer (global) or a sliding one of the given window (its keys across the ring's wrap when nk > R): the wide core
// (gpu_ink2_test_attn_wide_dcore on) against the old core (off, k_ink2_attn_dcore_q8) and against the reference kernel,
// byte for byte. *nd_old, *nd_ref the values whose bits differ, *cmp the values compared; false if the device did not run.
// (The q8 store rounds v / d, so -128 never reaches a ring: the codes here are the store's extremes.)
static bool dcw_case(int nk, int R, int window, int global, long *nd_old, long *nd_ref, long *cmp) {
    enum { NH = 24, NKV = 8, HD = 128, EXT = 16, TCMAX = 4096 };
    const int C = NKV * HD, Q = NH * HD, TC = R < TCMAX ? R : TCMAX;
    const float scale = 1.0f / sqrtf((float)HD), sc[5] = { 0.0f, 65504.0f, 5.9604645e-8f, 6.1035156e-5f, 1.0f };
    float *q = calloc((size_t)TC * Q, sizeof(float)), *k = malloc(sizeof(float) * (size_t)TC * C);
    float *v = malloc(sizeof(float) * (size_t)TC * C), *rl = malloc(sizeof(float) * (size_t)TC * NH * EXT);
    float *sk = malloc(sizeof(float) * (size_t)TC * NH), *aw = malloc(sizeof(float) * (size_t)Q);
    float *ao = malloc(sizeof(float) * (size_t)Q), *ar = malloc(sizeof(float) * (size_t)TC * Q);
    int *pos = malloc(sizeof(int) * (size_t)TC);
    bool ran = q && k && v && rl && sk && aw && ao && ar && pos;
    uint32_t seed = 4242u + (uint32_t)nk + 13u * (uint32_t)R;
#define RND() ((float)((int)((seed = seed * 1664525u + 1013904223u) >> 9) % 2001 - 1000) / 1000.0f)
    gpu_ink2 *h = ran ? gpu_ink2_bind() : NULL;
    const int rows[1] = { R }, cw[1] = { C };
    gpu_ink2_kv *kv = h ? gpu_ink2_kv_new(h, 1, rows, cw, 0, 1, NULL) : NULL;
    ran = ran && kv && gpu_ink2_reserve_attn(h, TC, Q, NH, EXT, global ? nk : window);
    for (int p0 = 0; ran && p0 < nk;) {
        const bool last = p0 == nk - 1;
        const int T = last ? 1 : (nk - 1 - p0 < TC ? nk - 1 - p0 : TC);
        if (last)
            for (int x = 0; x < Q; x++) q[x] = RND();
        for (int t = 0; t < T; t++)
            for (int b = 0; b < C / 32; b++) {
                const int z = ((p0 + t) * 7 + b) % 20, cd = z % 4;
                const float am = 127.0f * sc[z / 4];
                for (int j = 0; j < 32; j++) {
                    const float x = cd == 0 ? -am : cd == 1 ? am : cd == 2 ? (j % 2 ? 0.0f : (j % 4 ? -am : am))
                                                                            : am * (float)(j - 16) / 16.0f;
                    v[(size_t)t * C + b * 32 + j] = x;
                    k[(size_t)t * C + b * 32 + j] = RND();
                }
            }
        for (int x = 0; x < T * NH * EXT; x++) rl[x] = 2.0f * RND();
        for (int x = 0; x < T * NH; x++) sk[x] = x % 7 == 0 ? -20.0f : x % 11 == 0 ? 5.0f : RND();
        for (int t = 0; t < T; t++) pos[t] = p0 + t;
        if (!last) {
            ran = gpu_ink2_attn(h, kv, 0, T, pos, q, k, v, rl, sk, ar, NH, NKV, HD, 1, 0, EXT, scale);
        } else {
            const int W = global ? nk : window;
            gpu_ink2_test_attn_wide_dcore(h, 1);
            ran = gpu_ink2_attn(h, kv, 0, 1, pos, q, k, v, rl, sk, aw, NH, NKV, HD, W, global, EXT, scale);
            gpu_ink2_test_attn_wide_dcore(h, 0);
            ran = ran && gpu_ink2_attn(h, kv, 0, 1, pos, q, k, v, rl, sk, ao, NH, NKV, HD, W, global, EXT, scale);
            gpu_ink2_test_attn_ref(h, 1);
            ran = ran && gpu_ink2_attn(h, kv, 0, 1, pos, q, k, v, rl, sk, ar, NH, NKV, HD, W, global, EXT, scale);
            gpu_ink2_test_attn_ref(h, 0);
            for (int x = 0; ran && x < Q; x++) {
                uint32_t uw, uo, ur;
                memcpy(&uw, aw + x, sizeof uw); memcpy(&uo, ao + x, sizeof uo); memcpy(&ur, ar + x, sizeof ur);
                *nd_old += uw != uo;
                *nd_ref += uw != ur;
                (*cmp)++;
            }
        }
        p0 += T;
    }
#undef RND
    gpu_ink2_kv_free(kv);
    if (h) gpu_ink2_free(h);
    free(q); free(k); free(v); free(rl); free(sk); free(aw); free(ao); free(ar); free(pos);
    return ran;
}
// mean |a - b| over n values (gate (c)'s distance, test_kv_tol.c's)
static double mean_abs(const float *a, const float *b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += fabs((double)a[i] - (double)b[i]);
    return n ? s / (double)n : 0;
}
static double core_case(int hd, int global, int window, int R, const int *chunks, int n_chunks, size_t *nf, long *cmp,
                        long *ndiff) {
    const int NH = core_nh, NKV = core_nkv;
    enum { EXT = 16 };
    const int C = NKV * hd, Q = NH * hd;
    int NP = 0, Tmax = 0;
    for (int c = 0; c < n_chunks; c++) { NP += chunks[c]; if (chunks[c] > Tmax) Tmax = chunks[c]; }
    const float scale = 1.0f / sqrtf((float)hd);
    uint32_t seed = 4242u + (uint32_t)hd;
#define RND() ((float)((int)((seed = seed * 1664525u + 1013904223u) >> 9) % 2001 - 1000) / 1000.0f)
    float *q = malloc(sizeof(float) * (size_t)NP * Q), *k = malloc(sizeof(float) * (size_t)NP * C);
    float *v = malloc(sizeof(float) * (size_t)NP * C), *rl = malloc(sizeof(float) * (size_t)NP * NH * EXT);
    float *sk = malloc(sizeof(float) * (size_t)NP * NH), *att = malloc(sizeof(float) * (size_t)Tmax * Q);
    float *att_ref = malloc(sizeof(float) * (size_t)Tmax * Q);
    double *lg = malloc(sizeof(double) * (size_t)NP), *o = malloc(sizeof(double) * (size_t)hd);
    int *pos = malloc(sizeof(int) * (size_t)NP);
    for (int i = 0; i < NP * Q; i++) q[i] = RND();
    for (int i = 0; i < NP * C; i++) { k[i] = RND(); v[i] = RND(); }
    for (int i = 0; i < NP * NH * EXT; i++) rl[i] = 2.0f * RND();
    for (int i = 0; i < NP * NH; i++) sk[i] = i % 7 == 0 ? -20.0f : i % 11 == 0 ? 5.0f : RND();
    for (int i = 0; i < NP; i++) pos[i] = i;
#undef RND
    gpu_ink2 *h = gpu_ink2_bind();
    const int rows[1] = { R }, cw[1] = { C };
    gpu_ink2_kv *kv = h ? gpu_ink2_kv_new(h, 1, rows, cw, 0, 0, NULL) : NULL, *kvr = h ? gpu_ink2_kv_new(h, 1, rows, cw, 0, 0, NULL) : NULL;
    double worst = 0, top = 0;
    // reserved as the fit does (the stored logits at most 16 MiB): 1040 queries x 4 heads x 1040 keys then run as two
    // groups of queries, so the grouping is under the byte identity too
    // (ae) g_obs.core_unreserved: no reservation (a direct caller); the stored logits must still stay within 16 MiB
    bool ran = kv != NULL && kvr != NULL && att_ref != NULL &&
               (g_obs.core_unreserved || gpu_ink2_reserve_attn(h, Tmax, Q, NH, EXT, NP));
    g_obs.Q = Q;
    g_obs.alg_max = 0;
    g_obs.aatt_min = (size_t)-1;
    for (int c = 0, p0 = 0; ran && c < n_chunks; p0 += chunks[c], c++) {
        const int T = chunks[c];
        ran = gpu_ink2_attn(h, kv, 0, T, pos + p0, q + (size_t)p0 * Q, k + (size_t)p0 * C, v + (size_t)p0 * C,
                            rl + (size_t)p0 * NH * EXT, sk + (size_t)p0 * NH, att, NH, NKV, hd, window, global, EXT, scale);
        gpu_ink2_test_attn_ref(h, 1);
        ran = ran && gpu_ink2_attn(h, kvr, 0, T, pos + p0, q + (size_t)p0 * Q, k + (size_t)p0 * C, v + (size_t)p0 * C,
                                   rl + (size_t)p0 * NH * EXT, sk + (size_t)p0 * NH, att_ref, NH, NKV, hd, window, global,
                                   EXT, scale);
        gpu_ink2_test_attn_ref(h, 0);
        if (!ran) break;
        {
            size_t cp[5];
            if (gpu_ink2_test_stats(h, cp) >= 0) {
                if (cp[4] > g_obs.alg_max) g_obs.alg_max = cp[4];
                const size_t want = sizeof(float) * ((size_t)T + 16) * (size_t)Q;   // the output, padded by INK2_XPAD
                if (cp[1] < want && cp[1] < g_obs.aatt_min) g_obs.aatt_min = cp[1];
            }
        }
        for (size_t x = 0; x < (size_t)T * Q; x++) {
            uint32_t ua, ub;
            memcpy(&ua, att + x, sizeof ua);
            memcpy(&ub, att_ref + x, sizeof ub);
            *ndiff += ua != ub;
        }
        *nf += n_nonfinite(att, (size_t)T * Q);
        for (int t = p0; t < p0 + T; t++)
            for (int hh = 0; hh < NH; hh++) {
                const int kh = hh / (NH / NKV), lo = global ? 0 : (t - window + 1 > 0 ? t - window + 1 : 0);
                double mx = sk[t * NH + hh];
                for (int j = lo; j <= t; j++) {
                    double sdot = 0;
                    for (int e = 0; e < hd; e++) sdot += (double)q[(size_t)t * Q + hh * hd + e] * k[(size_t)j * C + kh * hd + e];
                    lg[j] = sdot * scale + (t - j < EXT ? rl[((size_t)t * NH + hh) * EXT + (t - j)] : 0.0);
                    if (lg[j] > mx) mx = lg[j];
                }
                double sum = exp(sk[t * NH + hh] - mx);
                for (int d = 0; d < hd; d++) o[d] = 0;
                for (int j = lo; j <= t; j++) {
                    const double e = exp(lg[j] - mx);
                    sum += e;
                    for (int d = 0; d < hd; d++) o[d] += e * v[(size_t)j * C + kh * hd + d];
                }
                for (int d = 0; d < hd; d++) {
                    const double rr = o[d] / sum, g = att[(size_t)(t - p0) * Q + hh * hd + d];
                    if (fabs(rr) > top) top = fabs(rr);
                    if (fabs(g - rr) > worst) worst = fabs(g - rr);
                    (*cmp)++;
                }
            }
    }
    gpu_ink2_kv_free(kv);
    gpu_ink2_kv_free(kvr);
    gpu_ink2_free(h);
    free(q); free(k); free(v); free(rl); free(sk); free(att); free(att_ref); free(lg); free(o); free(pos);
    return ran && top > 0 ? worst / top : 1;
}

// D2 (x2): the fused expert body against the former per-expert launches (TEST-ONLY gpu_ink2_test_experts_ref) on the
// same inputs, bit for bit. Dense random x (the one-hot x of (k) makes most sums trivial); a stack of E experts of
// `type` (NVFP4: random codes and scales, the factors given; BF16: random values, no factors); chosen: position t takes
// `used` experts starting at (t * 5 + 1) % E stepping 3 (so experts repeat across positions), plus expert `all` at
// every position (-1: none) and expert `none` never. *nval the values compared; returns the values whose bits differ,
// -1 if a call did not run.
// R4.48.47 stage B: the sized expert body tiles an NVFP4 expert of at least 2 columns (k_mvsegt_nvfp4, the decode
// body's rows). One column stays on the decode body's per-column launch, so a decode step (T = 1) is unchanged; the
// bounded body (the resident step's) keeps 16.
#define INK2_TEST_SEGT_MIN 2
// a stack row's bytes: NVFP4 36 a 64-value block, BF16 2 a value, the IQ types by their block (IQ3_XXS 98 a 256,
// IQ3_S 110 a 256, IQ4_NL 18 a 32, IQ4_XS 136 a 256; R4.48.39 (4) and (5): Q4_K 144 a 256, Q5_0 22 a 32)
static size_t ei_rb(int type, int n) {
    if (type == T_IQ3_XXS || type == T_IQ3_S || type == T_IQ4_NL || type == T_IQ4_XS || type == T_Q4_K || type == T_Q5_0)
        return (size_t)n / (size_t)ggml_block_size(type) * (size_t)ggml_type_size(type);
    return type == T_NVFP4 ? (size_t)n / 64 * 36 : (size_t)n * 2;
}
// R4.48.47 stage C: the two stacks' types apart (A0's mix: IQ3_XXS gate_up, NVFP4 down); type13 == type2 as before
static long exp_identity2(int type13, int type2, int H, int F, int E, int T, int used, int all, int none, long *nval);
static long exp_identity(int type, int H, int F, int E, int T, int used, int all, int none, long *nval) {
    return exp_identity2(type, type, H, F, E, T, used, all, none, nval);
}
static long exp_identity2(int type13, int type2, int H, int F, int E, int T, int used, int all, int none, long *nval) {
    const int type = type13;   // the seed's
    const size_t rb13 = ei_rb(type13, H), rb2 = ei_rb(type2, F);
    unsigned char *w13 = malloc((size_t)E * 2 * F * rb13), *w2 = malloc((size_t)E * H * rb2);
    float *x = malloc(sizeof(float) * (size_t)T * H), *o1 = malloc(sizeof(float) * (size_t)T * H);
    float *o2 = malloc(sizeof(float) * (size_t)T * H), *wt = calloc((size_t)T * E, sizeof(float));
    float *s13 = malloc(sizeof(float) * (size_t)E), *s2 = malloc(sizeof(float) * (size_t)E);
    unsigned char *ch = calloc((size_t)T * E, 1);
    long diff = -1;
    *nval = 0;
    if (!w13 || !w2 || !x || !o1 || !o2 || !wt || !s13 || !s2 || !ch) goto done;
    uint32_t seed = 991u + (uint32_t)type * 7u + (uint32_t)T;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
#define RNDF() ((float)((int)(RNDU() % 2001u) - 1000) / 1000.0f)
    for (int st = 0; st < 2; st++) {   // the two stacks, each by its type
        const int ty = st ? type2 : type13;
        unsigned char *w = st ? w2 : w13;
        const size_t rows = st ? (size_t)E * H : (size_t)E * 2 * F, rb = st ? rb2 : rb13, nv = st ? (size_t)F : (size_t)H;
        if (ty == T_NVFP4) {
            for (size_t i = 0; i < rows * rb; i++) w[i] = (unsigned char)RNDU();
            for (size_t r = 0; r < rows; r++)   // scale bytes in a sane range (no NaN code 0x7F)
                for (size_t b = 0; b < rb; b += 36) for (int k = 0; k < 4; k++) w[r * rb + b + k] = (unsigned char)(0x30 + RNDU() % 16);
        } else if (ty == T_IQ3_XXS || ty == T_IQ3_S || ty == T_IQ4_NL || ty == T_IQ4_XS || ty == T_Q4_K || ty == T_Q5_0) {
            // random codes and scales; d near 0.01 (and Q4_K's dmin, the block's second f16, the same)
            const size_t bs = (size_t)ggml_type_size(ty);
            for (size_t i = 0; i < rows * rb; i++) w[i] = (unsigned char)RNDU();
            for (size_t r = 0; r < rows; r++)
                for (size_t b = 0; b < rb; b += bs) {
                    w[r * rb + b] = (unsigned char)RNDU(); w[r * rb + b + 1] = (unsigned char)(0x1c + RNDU() % 8);
                    if (ty == T_Q4_K) { w[r * rb + b + 2] = (unsigned char)RNDU(); w[r * rb + b + 3] = (unsigned char)(0x1c + RNDU() % 8); }
                }
        } else {   // BF16: a float's top half
            for (size_t i = 0; i < rows * nv; i++) { const float f = 0.05f * RNDF(); uint32_t u; memcpy(&u, &f, 4); ((uint16_t *)w)[i] = (uint16_t)(u >> 16); }
        }
    }
    for (size_t i = 0; i < (size_t)T * H; i++) x[i] = RNDF();
    for (int e = 0; e < E; e++) { s13[e] = 0.5f + 0.25f * (float)(e % 5); s2[e] = 1.5f - 0.125f * (float)(e % 7); }
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < used; k++) {
            const int e = ((t * 5 + 1) % E + 3 * k) % E;
            if (e == none) continue;
            ch[(size_t)t * E + e] = 1; wt[(size_t)t * E + e] = 0.1f + 0.05f * (float)k + 0.001f * (float)t;
        }
        if (all >= 0) { ch[(size_t)t * E + all] = 1; wt[(size_t)t * E + all] = 0.3f; }
    }
#undef RNDU
#undef RNDF
    {
        gpu_ink2 *h = gpu_ink2_bind();
        const float *f13 = type13 == T_NVFP4 ? s13 : NULL, *f2 = type2 == T_NVFP4 ? s2 : NULL;
        const int i13 = h ? gpu_ink2_put(h, w13, (size_t)E * 2 * F * rb13, f13, f13 ? E : 0) : -1;
        const int i2 = h ? gpu_ink2_put(h, w2, (size_t)E * H * rb2, f2, f2 ? E : 0) : -1;
        const long nb0 = gpu_ink2_test_stats(h, NULL);
        bool ran = i13 >= 0 && i2 >= 0 &&
                   gpu_ink2_experts(h, i13, i2, type13, type2, rb13, rb2, H, F, E, T, x, ch, wt, f13, f2, 4.0f, 8.0f, o1);
        g_obs.nb = gpu_ink2_test_stats(h, g_obs.caps) - nb0;   // (ae): the tiled products, the gathered buffers
        g_obs.nall = 0;
        g_obs.nbig = 0;
        for (int e = 0; e < E; e++) {
            int n = 0;
            for (int t = 0; t < T; t++) n += ch[(size_t)t * E + e];
            g_obs.nall += n;
            g_obs.nbig += n >= INK2_TEST_SEGT_MIN;   // the sized body's NVFP4 tile threshold (R4.48.47 stage B)
        }
        gpu_ink2_test_experts_ref(h, 1);   // the reference: the former per-expert launches, each product per column
        gpu_ink2_test_mv_ref(h, 1);
        ran = ran && gpu_ink2_experts(h, i13, i2, type13, type2, rb13, rb2, H, F, E, T, x, ch, wt, f13, f2, 4.0f, 8.0f, o2);
        gpu_ink2_test_experts_ref(h, 0);
        gpu_ink2_test_mv_ref(h, 0);
        if (ran) {
            diff = 0;
            for (size_t i = 0; i < (size_t)T * H; i++) {
                uint32_t a, b;
                memcpy(&a, o1 + i, 4); memcpy(&b, o2 + i, 4);
                diff += a != b;
            }
            *nval = (long)T * H;
        }
        gpu_ink2_free(h);
    }
done:
    free(w13); free(w2); free(x); free(o1); free(o2); free(wt); free(s13); free(s2); free(ch);
    return diff;
}
// D1d.3a (ai): the device-routed expert body (gpu_ink2_route_experts: the device router, its tables, the body) on its
// SIZED launches (the counts read back to the host) and on its BOUNDED ones (gpu_ink2_test_bounded: each launch sized
// by its bound, the live counts read on the device), same inputs, one handle: the rows, the choices and the margins
// compared bit for bit; *rb_sized / *rb_bounded the body's count readbacks each call made (want 1 / 0); *ntiled the
// experts with 16+ columns (the tiled launches live). Returns the differing values, -1 if a call failed.
static long body_bounded_identity(int type, int H, int F, int E, int K, int T, long *nval, long *rb_sized, long *rb_bounded,
                           int *ntiled) {
    const size_t rb13 = type == T_NVFP4 ? (size_t)H / 64 * 36 : (size_t)H * 2, rb2 = type == T_NVFP4 ? (size_t)F / 64 * 36 : (size_t)F * 2;
    unsigned char *w13 = malloc((size_t)E * 2 * F * rb13), *w2 = malloc((size_t)E * H * rb2);
    float *wr = malloc(sizeof(float) * (size_t)E * H), *br = malloc(sizeof(float) * (size_t)E);
    float *x = malloc(sizeof(float) * (size_t)T * H), *o1 = malloc(sizeof(float) * (size_t)T * H);
    float *o2 = malloc(sizeof(float) * (size_t)T * H), *m1 = malloc(sizeof(float) * (size_t)T), *m2 = malloc(sizeof(float) * (size_t)T);
    float *s13 = malloc(sizeof(float) * (size_t)E), *s2 = malloc(sizeof(float) * (size_t)E);
    unsigned char *c1 = malloc((size_t)T * E), *c2 = malloc((size_t)T * E);
    long diff = -1;
    *nval = 0; *rb_sized = *rb_bounded = -1; *ntiled = 0;
    if (!w13 || !w2 || !wr || !br || !x || !o1 || !o2 || !m1 || !m2 || !s13 || !s2 || !c1 || !c2) goto done;
    uint32_t seed = 4441u + (uint32_t)type * 7u + (uint32_t)T * 13u + (uint32_t)E;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
#define RNDF() ((float)((int)(RNDU() % 2001u) - 1000) / 1000.0f)
    if (type == T_NVFP4) {
        for (size_t i = 0; i < (size_t)E * 2 * F * rb13; i++) w13[i] = (unsigned char)RNDU();
        for (size_t i = 0; i < (size_t)E * H * rb2; i++) w2[i] = (unsigned char)RNDU();
        for (size_t r = 0; r < (size_t)E * 2 * F; r++)   // scale bytes in a sane range (no NaN code 0x7F)
            for (size_t b = 0; b < rb13; b += 36) for (int k = 0; k < 4; k++) w13[r * rb13 + b + k] = (unsigned char)(0x30 + RNDU() % 16);
        for (size_t r = 0; r < (size_t)E * H; r++)
            for (size_t b = 0; b < rb2; b += 36) for (int k = 0; k < 4; k++) w2[r * rb2 + b + k] = (unsigned char)(0x30 + RNDU() % 16);
    } else {
        for (size_t i = 0; i < (size_t)E * 2 * F * (size_t)H; i++) { const float f = 0.05f * RNDF(); uint32_t u; memcpy(&u, &f, 4); ((uint16_t *)w13)[i] = (uint16_t)(u >> 16); }
        for (size_t i = 0; i < (size_t)E * H * (size_t)F; i++) { const float f = 0.05f * RNDF(); uint32_t u; memcpy(&u, &f, 4); ((uint16_t *)w2)[i] = (uint16_t)(u >> 16); }
    }
    for (size_t i = 0; i < (size_t)E * H; i++) wr[i] = 0.05f * RNDF();
    for (int e = 0; e < E; e++) { br[e] = 0.01f * RNDF(); s13[e] = 0.5f + 0.25f * (float)(e % 5); s2[e] = 1.5f - 0.125f * (float)(e % 7); }
    for (size_t i = 0; i < (size_t)T * H; i++) x[i] = RNDF();
    for (int e = 0; e < 2 && e < E; e++) br[e] = 5.0f;   // two experts chosen everywhere (the bias picks): at T >= 16
                                                         // they reach a tile's 16 columns
#undef RNDU
#undef RNDF
    {
        gpu_ink2 *h = gpu_ink2_bind();
        const float *f13 = type == T_NVFP4 ? s13 : NULL, *f2 = type == T_NVFP4 ? s2 : NULL;
        const int i13 = h ? gpu_ink2_put(h, w13, (size_t)E * 2 * F * rb13, f13, f13 ? E : 0) : -1;
        const int i2 = h ? gpu_ink2_put(h, w2, (size_t)E * H * rb2, f2, f2 ? E : 0) : -1;
        const int ir = h ? gpu_ink2_put(h, wr, sizeof(float) * (size_t)E * H, NULL, 0) : -1;
        const long r0 = gpu_ink2_test_body_readbacks(h);
        bool ran = i13 >= 0 && i2 >= 0 && ir >= 0 &&
                   gpu_ink2_route_experts(h, ir, br, 2.5f, K, i13, i2, type, type, rb13, rb2, H, F, E, T, x, f13, f2,
                                          4.0f, 8.0f, o1, c1, m1);
        const long r1 = gpu_ink2_test_body_readbacks(h);
        ran = ran && gpu_ink2_test_poison_body(h);   // the second call cannot reuse the first's scratch
        gpu_ink2_test_bounded(h, 1);
        ran = ran && gpu_ink2_route_experts(h, ir, br, 2.5f, K, i13, i2, type, type, rb13, rb2, H, F, E, T, x, f13, f2,
                                            4.0f, 8.0f, o2, c2, m2);
        gpu_ink2_test_bounded(h, 0);
        const long r2 = gpu_ink2_test_body_readbacks(h);
        *rb_sized = r1 - r0; *rb_bounded = r2 - r1;
        if (ran) {
            diff = 0;
            for (size_t i = 0; i < (size_t)T * H; i++) { uint32_t a, b; memcpy(&a, o1 + i, 4); memcpy(&b, o2 + i, 4); diff += a != b; }
            for (size_t i = 0; i < (size_t)T; i++) { uint32_t a, b; memcpy(&a, m1 + i, 4); memcpy(&b, m2 + i, 4); diff += a != b; }
            for (size_t i = 0; i < (size_t)T * E; i++) diff += c1[i] != c2[i];
            *nval = (long)T * H + T + (long)T * E;
            for (int e = 0; e < E; e++) {
                int n = 0;
                for (int t = 0; t < T; t++) n += c1[(size_t)t * E + e] != 0;
                *ntiled += n >= 16;
            }
        }
        gpu_ink2_free(h);
    }
done:
    free(w13); free(w2); free(wr); free(br); free(x); free(o1); free(o2); free(m1); free(m2); free(s13); free(s2);
    free(c1); free(c2);
    return diff;
}

// P1a/P1b (i2): a BF16 or NVFP4 product through gpu_ink2_lin at T columns, batched (k_mv_bf16_b / k_ink2_mv_nvfp4_b from 16
// columns) against every column its own batch-1 launch (TEST-ONLY gpu_ink2_test_mv_ref), bit for bit; random weights
// (BF16: exponents kept sane; NVFP4: random codes, scale bytes in a sane range, the factor 0.75) and dense random x.
// *nval the values compared; returns the values whose bits differ, -1 if a call did not run.
// R4.48.39 stage 2: a product's row bytes in any type the route takes (a block type's blocks; BF16 2 bytes a value)
static size_t qs_row_bytes(int type, int n) {
    return type == T_BF16 ? (size_t)n * 2 : (size_t)n / (size_t)ggml_block_size(type) * (size_t)ggml_type_size(type);
}
// R4.48.39 stage 2: a block-quantized tensor of `rows` rows of rb bytes. Random code bytes; each f16 scale (d, and Q4_K /
// Q5_K's dmin) positive and finite, from 2^-7 to 2^-5. Every 7th block from the k-th is a boundary: (0) its scales 0,
// the zero block; (1) every other byte 0x00; (2) every other byte 0xFF (the K-quants' 6-bit scales at their top code).
static void qs_fill(int type, unsigned char *w, size_t rows, size_t rb, uint32_t *seed) {
    int at[2] = { 0, -1 };   // the f16 scales' byte offsets in a block: d first for Q8_0
    if (type == T_Q4_K || type == T_Q5_K) at[1] = 2;
    if (type == T_Q6_K) at[0] = 208;   // Q6_K's d is its last two bytes
    const size_t bs = (size_t)ggml_type_size(type);
    for (size_t i = 0; i < rows * rb; i++) { *seed = *seed * 1664525u + 1013904223u; w[i] = (unsigned char)(*seed >> 8); }
    size_t kb = 0;
    for (size_t r = 0; r < rows; r++)
        for (size_t b = 0; b + bs <= rb; b += bs, kb++) {
            unsigned char *blk = w + r * rb + b;
            const int kind = (int)(kb % 7);
            if (kind == 1 || kind == 2) memset(blk, kind == 1 ? 0x00 : 0xFF, bs);
            for (int k = 0; k < 2; k++) {
                if (at[k] < 0) continue;
                if (kind == 0) blk[at[k]] = blk[at[k] + 1] = 0;
                else blk[at[k] + 1] = (unsigned char)(0x20 + blk[at[k] + 1] % 8);
            }
        }
}
static long lin_identity(int type, int n_in, int n_out, int T, long *nval) {
    const size_t rb = type == T_NVFP4 ? (size_t)n_in / 64 * 36 : qs_row_bytes(type, n_in);
    unsigned char *w = malloc(rb * (size_t)n_out);
    float *x = malloc(sizeof(float) * (size_t)T * n_in), *y1 = malloc(sizeof(float) * (size_t)T * n_out);
    float *y2 = malloc(sizeof(float) * (size_t)T * n_out);
    const float fac = type == T_NVFP4 ? 0.75f : 1.0f;
    long diff = -1;
    *nval = 0;
    if (w && x && y1 && y2) {
        uint32_t seed = 555u + (uint32_t)T + 31u * (uint32_t)type;
        if (type == T_NVFP4) {
            for (size_t i = 0; i < rb * (size_t)n_out; i++) { seed = seed * 1664525u + 1013904223u; w[i] = (unsigned char)(seed >> 24); }
            for (size_t r = 0; r < (size_t)n_out; r++)
                for (size_t b = 0; b < rb; b += 36)
                    for (int k = 0; k < 4; k++) { seed = seed * 1664525u + 1013904223u; w[r * rb + b + k] = (unsigned char)(0x30 + (seed >> 28)); }
        } else if (type == T_F32) {   // R4.48.39.1: float32 weights in a sane range
            for (size_t i = 0; i < (size_t)n_in * n_out; i++) {
                seed = seed * 1664525u + 1013904223u;
                ((float *)w)[i] = 0.05f * (float)((int)(seed >> 9) % 2001 - 1000) / 1000.0f;
            }
        } else if (type != T_BF16) {   // R4.48.39 stage 2: Q8_0 and the K rungs, sane scales and boundary blocks
            qs_fill(type, w, (size_t)n_out, rb, &seed);
        } else {
            for (size_t i = 0; i < (size_t)n_in * n_out; i++) {
                seed = seed * 1664525u + 1013904223u;
                const float f = 0.05f * (float)((int)(seed >> 9) % 2001 - 1000) / 1000.0f;
                uint32_t u;
                memcpy(&u, &f, 4);
                ((uint16_t *)w)[i] = (uint16_t)(u >> 16);
            }
        }
        for (size_t i = 0; i < (size_t)T * n_in; i++) {
            seed = seed * 1664525u + 1013904223u;
            x[i] = (float)((int)(seed >> 9) % 2001 - 1000) / 1000.0f;
        }
        gpu_ink2 *h = gpu_ink2_bind();
        const int i0 = h ? gpu_ink2_put(h, w, rb * (size_t)n_out, NULL, 0) : -1;
        const long nb0 = gpu_ink2_test_stats(h, NULL);
        const long rb0 = g_obs.dense_rb && h ? gpu_ink2_test_dense_rb(h, g_obs.dense_rb == 1) : 0;   // (drb)
        bool ran = i0 >= 0 && gpu_ink2_lin(h, i0, type, rb, 0, n_out, n_in, T, x, y1, fac);
        g_obs.nb = gpu_ink2_test_stats(h, g_obs.caps) - nb0;   // (ae): the batched dispatches of the call, its x buffer
        g_obs.nrb = g_obs.dense_rb && h ? (rb0 < 0 ? -1 : gpu_ink2_test_dense_rb(h, -1) - rb0) : 0;
        gpu_ink2_test_mv_ref(h, 1);
        ran = ran && gpu_ink2_lin(h, i0, type, rb, 0, n_out, n_in, T, x, y2, fac);
        gpu_ink2_test_mv_ref(h, 0);
        if (ran) {
            diff = 0;
            for (size_t i = 0; i < (size_t)T * n_out; i++) diff += memcmp(y1 + i, y2 + i, 4) != 0;
            *nval = (long)T * n_out;
        }
        gpu_ink2_free(h);
    }
    free(w); free(x); free(y1); free(y2);
    return diff;
}

// D1a (y2): the reference for the device message step is the host's ink2_message_steps_c AS THE CUDA ROUTE RUNS IT:
// its norms and combination on the host, its products on the device through the view's lin op. This test instance's
// lin op runs a product on the device as the route's dev_lin does (gpu_ink2_lin on the view's device index).
static gpu_ink2 *g_mh;
static int t_lin(const ink2_tensor *W, int64_t row0, int n_out, int n_in, int T, const float *x, size_t xs, float *y,
                 size_t ys, float scale) {
    float *xc = (float *)x, *yc = y;
    if (xs != (size_t)n_in) {
        xc = malloc(sizeof(float) * (size_t)T * n_in);
        for (int t = 0; t < T; t++) memcpy(xc + (size_t)t * n_in, x + (size_t)t * xs, sizeof(float) * (size_t)n_in);
    }
    if (ys != (size_t)n_out) yc = malloc(sizeof(float) * (size_t)T * n_out);
    const bool ok = gpu_ink2_lin(g_mh, W->dev_i, W->qtype, W->q_row_bytes, row0, n_out, n_in, T, xc, yc, scale);
    if (ok && yc != y) for (int t = 0; t < T; t++) memcpy(y + (size_t)t * ys, yc + (size_t)t * n_out, sizeof(float) * (size_t)n_out);
    if (xc != x) free(xc);
    if (yc != y) free(yc);
    return ok ? 0 : -1;
}
static const ink2_dev_ops g_mops = { .lin = t_lin };
static ink2_dev_hdr g_minst = { &g_mops };
static ink2_tensor g_mt[9];
static char g_mname[9][128];
static const ink2_tensor *t_get(void *ctx, const char *name) {
    (void)ctx;
    for (int k = 0; k < 9; k++) if (g_mname[k][0] && !strcmp(name, g_mname[k])) return &g_mt[k];
    return NULL;
}
// one message step (block 1, roles q/k/v or mlp) on random BF16 gates whose forget and message rows are scaled in
// thirds by 1000, 1e-6 and 1 (so their outputs land in tanh's three branches: |v| > 20, |v| < 1e-4, between), dense
// random x (shared: all roles one x, as a sliding layer passes it) and messages [T][4][H] at stride 4H: the device step
// against the host's, bit for bit. *nval the values compared; returns the values whose bits differ, -1: did not run.
static long msg_identity(int H, int r, int T, int n_roles, bool shared_x, long *nval) {
    static const char *const qkv[3] = { "q", "k", "v" }, *const mlp[1] = { "mlp" };
    const char *const *roles = n_roles == 3 ? qkv : mlp;
    static const char *const part[3] = { "down_proj", "forget_gate_proj", "message_gate_proj" };
    gpu_ink2 *h = gpu_ink2_bind();
    g_mh = h;
    long diff = -1;
    *nval = 0;
    uint16_t *wb[9] = { 0 };
    float *x = malloc(sizeof(float) * 3 * (size_t)T * H), *msg = malloc(sizeof(float) * (size_t)T * 4 * H);
    float *o1 = malloc(sizeof(float) * 3 * (size_t)T * H), *o2 = malloc(sizeof(float) * 3 * (size_t)T * H);
    uint32_t seed = 4321u + (uint32_t)(T * 7 + n_roles + (shared_x ? 100 : 0) + H);
#define RNDF() (seed = seed * 1664525u + 1013904223u, (float)((int)(seed >> 9) % 2001 - 1000) / 1000.0f)
    bool ok = h && x && msg && o1 && o2;
    memset(g_mt, 0, sizeof g_mt);
    memset(g_mname, 0, sizeof g_mname);
    gpu_ink2_msg_role ro[3];
    for (int k = 0; ok && k < n_roles; k++) {
        int idx[3];
        for (int u = 0; u < 3; u++) {
            const int n_in = u == 0 ? 2 * H : r, n_out = u == 0 ? r : H, slot = 3 * k + u;
            wb[slot] = malloc(sizeof(uint16_t) * (size_t)n_in * n_out);
            if (!wb[slot]) { ok = false; break; }
            for (int o = 0; o < n_out; o++)
                for (int i = 0; i < n_in; i++) {
                    const float sc = u == 0 ? 0.05f : o % 3 == 0 ? 50.0f : o % 3 == 1 ? 5e-8f : 0.05f;
                    const float f = sc * RNDF();
                    uint32_t bits;
                    memcpy(&bits, &f, 4);
                    wb[slot][(size_t)o * n_in + i] = (uint16_t)(bits >> 16);
                }
            idx[u] = gpu_ink2_put(h, wb[slot], sizeof(uint16_t) * (size_t)n_in * n_out, NULL, 0);
            snprintf(g_mname[slot], sizeof g_mname[slot], "model.layers.1.%s_message_gate.%s.weight", roles[k], part[u]);
            g_mt[slot] = (ink2_tensor){ g_mname[slot], NULL, 2, { n_in, n_out, 1, 1 }, T_BF16, wb[slot],
                                        sizeof(uint16_t) * (size_t)n_in, NULL, 0, &g_minst, idx[u] };
            ok = idx[u] >= 0;
        }
        ro[k] = (gpu_ink2_msg_role){ idx[0], idx[1], idx[2], T_BF16, T_BF16, T_BF16, 1.0f, 1.0f, 1.0f };
    }
    if (ok) {
        for (size_t i = 0; i < 3 * (size_t)T * H; i++) x[i] = RNDF();
        for (size_t i = 0; i < (size_t)T * 4 * H; i++) msg[i] = RNDF();
        ink2_shape s;
        memset(&s, 0, sizeof s);
        s.hidden = H; s.loop_gate_rank = r; s.eps = 1e-6f;
        ink2_weights w = { t_get, NULL, NULL };
        const float *xs[3], *ms[3];
        float *r1[3], *r2[3];
        for (int k = 0; k < n_roles; k++) {
            xs[k] = x + (shared_x ? 0 : (size_t)k * T * H); ms[k] = msg + (size_t)k * H;
            r1[k] = o1 + (size_t)k * T * H; r2[k] = o2 + (size_t)k * T * H;
        }
        ok = ink2_test_message_steps(&s, &w, 1, roles, n_roles, T, xs, ms, (size_t)4 * H, r1) == INK2_OK &&
             gpu_ink2_msg_steps(h, n_roles, T, H, r, s.eps, ro, xs, ms, (size_t)4 * H, r2);
        if (ok) {
            diff = 0;
            for (size_t i = 0; i < (size_t)n_roles * T * H; i++) diff += memcmp(o1 + i, o2 + i, 4) != 0;
            *nval = (long)n_roles * T * H;
        }
    }
#undef RNDF
    for (int k = 0; k < 9; k++) free(wb[k]);
    free(x); free(msg); free(o1); free(o2);
    gpu_ink2_free(h);
    g_mh = NULL;
    return diff;
}

// D1b B1: the device router against the host's ink2_route_one on the same inputs, bit for bit: scores, choices and
// weights. Random router rows and x, with CONSTRUCTED TIES: experts 0..K-2 get bias +10 (chosen), among them 1 and 2
// share a row (a tie inside the top K); experts K-1 and K share a row and bias 1.0 (an exact tie for the K-th place:
// the lower index must win); with near = true expert K's bias is one ulp above (the higher index wins by one ulp);
// expert K+1's row is 1000x (its score 0 or 1: the sigmoid's extremes), K+2's row zero (l = 0); the rest bias -10.
// The host reference with the CPU's FTZ / DAZ off (the sigmoid's far tail is subnormal; see D1a's tanh check).
// *nval the values compared; returns the values that differ (scores and weights by their bits), -1: did not run.
// what route_identity's last call saw: the values that differ by kind (scores, choices, weights, constructed ties
// gone the other way on the host) and the first differing value's place and values
static struct {
    long n[4], first;
    float sh, sd, wh, wd;
    unsigned char ch, cd;
} g_robs;

// D1b.1 (the second read's F3, before any kernel change): kind 0 the construction above; the special values, each on
// top of it, where a parallel argmax would part from the serial scan (ink2_route_one: `best < 0 || v > bv`, so a NaN
// in a pass's FIRST unchosen slot is chosen, a NaN anywhere else never is, ties go to the lowest index):
//   1 NANFIRST  router row 0 all NaN: expert 0's score NaN, the first slot of the first pass
//   2 NANLATE   row K + 2 NaN (not a first slot until the passes reach it) and expert K - 1's bias NaN
//   3 INF       bias +inf on expert 1 and -inf on expert K; row K + 1 x 1e38 (its logits overflow to +-inf: score 1 or 0)
//   4 ZERO      experts K - 1 and K zero rows with bias -0.5 (v = 0.5 + -0.5 = +0 exactly, a tie at +0); experts K + 1
//               and K + 2 zero rows with bias +0.0 and -0.0 (v = 0.5 both: the K-th place's tie by a signed zero).
//               (v = -0 itself cannot arise: a score is >= +0 and +0 + -0 rounds to +0.)
//   5 KEQE      K == E: every expert chosen (the constructions above skipped; they need K + 3 <= E)
// A NaN score or weight compares equal to a NaN on the other side, whatever its payload (x86 keeps a NaN's payload,
// CUDA returns its canonical NaN); every other value by its bits.
// (NaN by its bits: this test builds with -ffast-math, whose finite-math assumption folds isnan() to false)
static bool nan_bits(float v) { uint32_t u; memcpy(&u, &v, 4); return (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu); }
static bool same_f(float a, float b) { return memcmp(&a, &b, 4) == 0 || (nan_bits(a) && nan_bits(b)); }

static long route_identity_k(int E, int K, int H, int T, bool near, int kind, long *nval);
static long route_identity(int E, int K, int H, int T, bool near, long *nval) {
    return route_identity_k(E, K, H, T, near, 0, nval);
}
static long route_identity_k(int E, int K, int H, int T, bool near, int kind, long *nval) {
    memset(&g_robs, 0, sizeof g_robs);
    g_robs.first = -1;
    float *wr = malloc(sizeof(float) * (size_t)E * H), *br = malloc(sizeof(float) * (size_t)E);
    float *x = malloc(sizeof(float) * (size_t)T * H), *sh = malloc(sizeof(float) * (size_t)T * E);
    float *sd = malloc(sizeof(float) * (size_t)T * E), *wh = malloc(sizeof(float) * (size_t)T * E);
    float *wd = malloc(sizeof(float) * (size_t)T * E);
    unsigned char *ch = malloc((size_t)T * E), *cd = malloc((size_t)T * E);
    long diff = -1;
    *nval = 0;
    if (wr && br && x && sh && sd && wh && wd && ch && cd &&
        (kind == 5 ? K == E : kind == 6 ? K + 32 <= E && K + 3 <= E : K + 3 <= E)) {
        uint32_t seed = 2468u + (uint32_t)(E * 3 + T + (near ? 1 : 0) + 7 * kind);
#define RNDF() (seed = seed * 1664525u + 1013904223u, (float)((int)(seed >> 9) % 2001 - 1000) / 1000.0f)
        for (size_t i = 0; i < (size_t)E * H; i++) wr[i] = 0.02f * RNDF();
        for (size_t i = 0; i < (size_t)T * H; i++) x[i] = RNDF();
#undef RNDF
        for (int e = 0; e < E; e++) br[e] = e < K - 1 ? 10.0f : -10.0f;
        if (kind == 5) goto constructed;
        if (K >= 3) memcpy(wr + 2 * (size_t)H, wr + 1 * (size_t)H, sizeof(float) * H);    // a tie inside the top K
        memcpy(wr + (size_t)K * H, wr + (size_t)(K - 1) * H, sizeof(float) * H);           // the K-th place's tie
        // near: a one-ulp gap in the ranked value v = score + bias needs the score exact, or the two sums can round to
        // one float (v = sc + 1 at a round-to-even tie: a one-ulp gap in the bias alone collapsed on 2 of 17 positions,
        // on the host as on the device). Zero rows give l = 0, sc = sigmoid(0) = 0.5 exactly: v = 1.5 and 1.5 + 2^-23.
        if (near) {
            memset(wr + (size_t)(K - 1) * H, 0, sizeof(float) * H);
            memset(wr + (size_t)K * H, 0, sizeof(float) * H);
        }
        br[K - 1] = 1.0f;
        br[K] = near ? nextafterf(1.0f, 2.0f) : 1.0f;
        for (int i = 0; i < H; i++) wr[(size_t)(K + 1) * H + i] *= 1000.0f;                 // the sigmoid's extremes
        memset(wr + (size_t)(K + 2) * H, 0, sizeof(float) * H);                            // l = 0
        if (kind == 1) for (int i = 0; i < H; i++) wr[i] = NAN;
        if (kind == 2) { for (int i = 0; i < H; i++) wr[(size_t)(K + 2) * H + i] = NAN; br[K - 1] = NAN; }
        if (kind == 3) {
            br[1] = INFINITY; br[K] = -INFINITY;
            for (int i = 0; i < H; i++) wr[(size_t)(K + 1) * H + i] = (i % 2 ? -1e38f : 1e38f);
        }
        if (kind == 4) {
            for (int k = K - 1; k <= K + 2; k++) memset(wr + (size_t)k * H, 0, sizeof(float) * H);
            br[K - 1] = -0.5f; br[K] = -0.5f; br[K + 1] = 0.0f; br[K + 2] = -0.0f;
        }
        // 6 LANE (D1b.1: the warp top-k scans experts lane, lane + 32, ... in a lane): the K-th place's tie three ways,
        // K - 1, K and K - 1 + 32 (the same lane as K - 1) identical rows and biases; the lowest index, K - 1, wins
        if (kind == 6) {
            memcpy(wr + (size_t)(K - 1 + 32) * H, wr + (size_t)(K - 1) * H, sizeof(float) * H);
            br[K - 1 + 32] = br[K - 1];
        }
    constructed:;
        ink2_shape s;
        memset(&s, 0, sizeof s);
        s.hidden = H; s.n_expert = E; s.n_used = K; s.route_scale = 2.5f;
        gpu_ink2 *h = gpu_ink2_bind();
        const int ir = h ? gpu_ink2_put(h, wr, sizeof(float) * (size_t)E * H, NULL, 0) : -1;
        const bool ran = ir >= 0 && gpu_ink2_test_route(h, ir, br, s.route_scale, K, E, H, T, x, sd, cd, wd);
#if defined(__x86_64__) || defined(__i386__)
        const unsigned csr = _mm_getcsr();
        _mm_setcsr(csr & ~0x8040u);
#endif
        ink2_test_route(&s, wr, br, T, x, sh, ch, wh);
#if defined(__x86_64__) || defined(__i386__)
        _mm_setcsr(csr);
#endif
        if (ran) {
            diff = 0;
            for (size_t i = 0; i < (size_t)T * E; i++)
            {
                const int ds = !same_f(sh[i], sd[i]), dc = ch[i] != cd[i], dw = !same_f(wh[i], wd[i]);
                g_robs.n[0] += ds; g_robs.n[1] += dc; g_robs.n[2] += dw;
                if ((ds || dc || dw) && g_robs.first < 0) {
                    g_robs.first = (long)i; g_robs.sh = sh[i]; g_robs.sd = sd[i]; g_robs.wh = wh[i]; g_robs.wd = wd[i];
                    g_robs.ch = ch[i]; g_robs.cd = cd[i];
                }
                diff += ds + dc + dw;
            }
            *nval = 3L * T * E;
            // the constructed ties went the host's way (the lowest index; with near, the higher by one ulp)
            for (int t = 0; kind == 0 && t < T; t++) {
                const int bad = ch[(size_t)t * E + (near ? K : K - 1)] != 1;
                g_robs.n[3] += bad;
                diff += bad;
            }
            // the special constructions did what they claim, on the host (else the case tests nothing): NANFIRST
            // chose expert 0; ZERO gave the K-th place to K + 1 (bias +0.0) over K + 2 (-0.0), the lower index; KEQE
            // chose all
            for (int t = 0; t < T; t++) {
                const unsigned char *c = ch + (size_t)t * E;
                int bad = 0;
                if (kind == 1) bad = c[0] != 1;
                if (kind == 4) bad = c[K + 1] != 1 || c[K + 2] != 0;
                if (kind == 5) for (int e = 0; e < E; e++) bad |= c[e] != 1;
                if (kind == 6) bad = c[K - 1] != 1 || c[K] != 0 || c[K - 1 + 32] != 0;   // the lowest of the three
                g_robs.n[3] += bad;
                diff += bad;
            }
        }
        gpu_ink2_free(h);
    }
    free(wr); free(br); free(x); free(sh); free(sd); free(wh); free(wd); free(ch); free(cd);
    return diff;
}

// (sw), R4.48.9.2: tests/test_inkling2_vmath.c's SwiGLU reference and control, for the device's kernels. pmath.h's
// double forms: p_tanhf's body before its float rounding, and the exp in double. The softcap divides as the kernel
// does, a correctly rounded float32 quotient, then takes the tanh of it in double.
static const double SW_U = 5.9604644775390625e-08;   // 2^-24
static double sw_ref_tanh(float x) {
    double xd = (double)x;
    if (xd > 20.0) return 1.0;
    if (xd < -20.0) return -1.0;
    if (xd < 1e-4 && xd > -1e-4) return xd * (1.0 - xd * xd * (1.0 / 3.0));
    double e = pm_exp_d(2.0 * xd);
    return (e - 1.0) / (e + 1.0);
}
static double sw_ref(float g, float u, float gc, float uc) {
    const double sg = sw_ref_tanh((float)((double)g / gc)) * gc, su = sw_ref_tanh((float)((double)u / uc)) * uc;
    return sg * (1.0 / (1.0 + pm_exp_d(-(double)g))) * su;
}
// THE CONTROL: R4.48.20's cancelling tanh, (1 - e^-2|x|) / (1 + e^-2|x|) in float32, one lane
static float sw_tanh_cancel(float x) {
    float ax = fabsf(x);
    if (ax < 1e-3f) return x * (1.0f - x * x * (1.0f / 3.0f));
    if (ax >= 10.0f) return copysignf(1.0f, x);
    float e = p_expf(-2.0f * ax);
    return copysignf((1.0f - e) / (1.0f + e), x);
}
// The worst relative error in u of the device's SwiGLU (bounded: k_ink2_swiglu_n; ctl: the control on the host,
// through the kernel's own float32 statements) over every (g, u) pair of 0 and +-1e-6 .. 1e4 at 41 magnitudes; -1 if
// the hook did not run. *wg / *wu: the worst pair.
static double sw_worst(gpu_ink2 *h, float gc, float uc, int F, int bounded, int ctl, float *wg, float *wu) {
    enum { NMAG = 41 };
    float vals[1 + 2 * NMAG];
    int nv = 0;
    vals[nv++] = 0.0f;
    for (int m = 0; m < NMAG; m++) {
        const float a = (float)pow(10.0, -6.0 + 10.0 * m / (NMAG - 1));
        vals[nv++] = a;
        vals[nv++] = -a;
    }
    const int npairs = nv * nv, cols = (npairs + F - 1) / F;
    float *act = calloc((size_t)cols * 2 * F, sizeof(float));
    float *gi = calloc((size_t)cols * F, sizeof(float)), *ui = calloc((size_t)cols * F, sizeof(float));
    if (!act || !gi || !ui) { free(act); free(gi); free(ui); return -1.0; }
    for (int p = 0; p < cols * F; p++) {
        const int q = p % npairs, c = p / F, j = p % F;   // the last column repeats the first pairs
        gi[p] = vals[q / nv];
        ui[p] = vals[q % nv];
        act[(size_t)c * 2 * F + j] = gi[p];
        act[(size_t)c * 2 * F + F + j] = ui[p];
    }
    bool ran = true;
    if (ctl) {
        for (int p = 0; p < cols * F; p++) {
            const float g = gi[p], u = ui[p];
            const float sg = sw_tanh_cancel(g / gc) * gc, sig = 1.0f / (1.0f + p_expf(-g));
            const float su = sw_tanh_cancel(u / uc) * uc;
            act[(size_t)(p / F) * 2 * F + p % F] = sg * sig * su;
        }
    } else {
        ran = gpu_ink2_test_swiglu(h, act, F, cols, gc, uc, bounded);
    }
    const double floor_abs = (double)gc * uc * FLT_MIN;
    double worst = ran ? 0.0 : -1.0;
    for (int p = 0; ran && p < cols * F; p++) {
        const double r = sw_ref(gi[p], ui[p], gc, uc);
        const float y = act[(size_t)(p / F) * 2 * F + p % F];
        double e;
        uint32_t yb;
        memcpy(&yb, &y, 4);
        if ((yb & 0x7f800000u) == 0x7f800000u) e = INFINITY;   // not finite, by its bits (-ffast-math)
        else if (r == 0.0) e = y == 0.0f ? 0.0 : INFINITY;
        else if (fabs(y - r) <= floor_abs) e = 0.0;
        else e = fabs(y - r) / fabs(r) / SW_U;
        if (e > worst) { worst = e; *wg = gi[p]; *wu = ui[p]; }
    }
    free(act); free(gi); free(ui);
    return worst;
}

#ifdef RUNNER_GPU_CUDA
static void test_dense_group_case(const int *types, const int *ni, const int *no, const char *label) {
    gpu_ink2 *h = gpu_ink2_bind();
    int ids[5] = { -1, -1, -1, -1, -1 };
    const float *inputs[5];
    float x[5][2304];
    uint32_t seed = 93759;
    bool ok = h != NULL;
    for (int j = 0; ok && j < 5; j++) {
        const size_t rb = ggml_row_size(types[j], ni[j]);
        unsigned char *w = malloc(rb * (size_t)no[j]);
        if (!w) { ok = false; break; }
        if (types[j] == T_BF16) {
            for (int i = 0; i < ni[j] * no[j]; i++) {
                seed = seed * 1664525u + 1013904223u;
                ((uint16_t *)w)[i] = (uint16_t)(0x3e00 + (seed >> 24));
            }
        } else {
            qs_fill(types[j], w, (size_t)no[j], rb, &seed);
        }
        for (int i = 0; i < ni[j]; i++) {
            seed = seed * 1664525u + 1013904223u;
            x[j][i] = (float)((int)((seed >> 9) % 2001) - 1000) / 1000.0f;
        }
        inputs[j] = x[j];
        ids[j] = gpu_ink2_put(h, w, rb * (size_t)no[j], NULL, 0);
        free(w);
        ok = ids[j] >= 0;
    }
    long diffs[5] = { -1, -1, -1, -1, -1 };
    ok = ok && gpu_ink2_test_dense_group(h, ids, types, ni, no, inputs, diffs);
    for (int j = 0; j < 5; j++)
        CHECK(ok && diffs[j] == 0, "(dense group) %s product %d, %s: %ld of %d rows differ", label, j, ggml_type_name(types[j]), diffs[j], no[j]);
    gpu_ink2_free(h);
}

static void test_dense_group(void) {
    static const int types[5] = { T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0, T_BF16 };
    static const int short_in[5] = { 256, 512, 768, 416, 257 }, short_out[5] = { 13, 37, 9, 28, 17 };
    static const int real_in[5] = { 2304, 2304, 2304, 2304, 2304 };
    static const int real_out[5] = { 3072, 1024, 1024, 384, 3072 };
    static const int q4[5] = { T_Q4_K, T_Q4_K, T_Q4_K, T_Q4_K, T_Q4_K };
    static const int q6[5] = { T_Q6_K, T_Q6_K, T_Q6_K, T_Q6_K, T_Q6_K };
    test_dense_group_case(types, short_in, short_out, "mixed");
    test_dense_group_case(types, real_in, real_out, "real mixed");
    test_dense_group_case(q4, real_in, real_out, "real Q4_K");
    test_dense_group_case(q6, real_in, real_out, "real Q6_K");
}
#endif

#include "test_stdout.h"

// R4.48.71 (S2 step 1): the device handle's own surface on either backend, before any model loads. (hb) a handle binds;
// (hp) each type Inkling's files store, put then got back: the rows byte for byte and, decoded by dequant_row on both
// sides, bit for bit; the scaled stacks' per-expert factors byte for byte; (hc) the handle's count and bytes; (hr) a
// put of no rows or no bytes is refused and changes neither; (hv) a released view holds nothing, its index kept; (ho)
// a put at an odd offset reads back the same and is not even, at 0 it is; (hk) the Metal library's contraction check:
// the Inkling library equals the host's unfused arithmetic on every element, fma equals fmaf, and the CONTROL (the
// same source without its contract(off) pragma) must differ. CUDA's kernels are built without fast math: SKIP there.
static float ink2_unfused_madd(float a, float b, float c) { volatile float p = a * b; return p + c; }   // one rounding each,
static float ink2_unfused_msub(float a, float b, float c, float d) {                                  // under fast math too
    volatile float p = a * b, q = c * d;
    return p - q;
}
static void test_handle_api(void) {
    gpu_ink2 *h = gpu_ink2_bind();
    CHECK(h != NULL, "(hb) the device handle binds");
    if (!h) return;
    // the types the M5's first file stores (F32, BF16, Q6_K, IQ3_XXS, IQ4_NL, NVFP4), the last three also scaled
    const int types[6] = { T_F32, T_BF16, T_Q6_K, T_IQ3_XXS, T_IQ4_NL, T_NVFP4 };
    const char *tn[6] = { "F32", "BF16", "Q6_K", "IQ3_XXS", "IQ4_NL", "NVFP4" };
    const int n = 256, rows = 3;
    uint32_t seed = 0x4b1d;
    size_t want_bytes = 0;
    int want_n = 0;
    for (int k = 0; k < 6; k++)
        for (int sc = 0; sc < (k >= 3 ? 2 : 1); sc++) {
            const int t = types[k];
            const size_t rb = t == T_F32 ? sizeof(float) * (size_t)n : qs_row_bytes(t, n), bytes = rb * (size_t)rows;
            unsigned char *w = malloc(bytes), *back = malloc(bytes);
            float scale[4] = { 0.5f, 1.25f, -2.0f, 0x1p-20f }, sback[4] = { 0 };
            float *dw = malloc(sizeof(float) * (size_t)n), *db = malloc(sizeof(float) * (size_t)n);
            if (!w || !back || !dw || !db) { CHECK(0, "(hp) %s: memory", tn[k]); free(w); free(back); free(dw); free(db); continue; }
            if (t == T_F32 || t == T_BF16)
                for (size_t i = 0; i < bytes; i++) { seed = seed * 1664525u + 1013904223u; w[i] = (unsigned char)(seed >> 8); }
            else
                qs_fill(t, w, (size_t)rows, rb, &seed);
            const int ns = sc ? 4 : 0;
            const int i = gpu_ink2_put(h, w, bytes, sc ? scale : NULL, ns);
            bool got = i >= 0 && gpu_ink2_get(h, i, back, bytes, sc ? sback : NULL, ns);
            int dec_bad = 0;
            for (int r = 0; got && r < rows; r++) {
                dequant_row(t, w + (size_t)r * rb, dw, n);
                dequant_row(t, back + (size_t)r * rb, db, n);
                dec_bad += memcmp(dw, db, sizeof(float) * (size_t)n) != 0;
            }
            CHECK(got && !memcmp(w, back, bytes) && dec_bad == 0 && (!sc || !memcmp(scale, sback, sizeof scale)),
                  "(hp) %s%s: %zu bytes put (index %d) and got back byte for byte, %d of %d rows decode differently%s",
                  tn[k], sc ? " with 4 per-expert factors" : "", bytes, i, dec_bad, rows,
                  sc ? (got && !memcmp(scale, sback, sizeof scale) ? ", the factors equal" : ", the factors DIFFER") : "");
            if (i >= 0) { want_bytes += bytes + sizeof(float) * (size_t)ns; want_n++; }
            free(w); free(back); free(dw); free(db);
        }
    CHECK(gpu_ink2_count(h) == want_n && gpu_ink2_bytes(h) == want_bytes,
          "(hc) the handle counts %d tensors (want %d) and %zu bytes (want %zu)", gpu_ink2_count(h), want_n,
          gpu_ink2_bytes(h), want_bytes);
    {
        unsigned char one = 7;
        const int a = gpu_ink2_put(h, NULL, 64, NULL, 0), b = gpu_ink2_put(h, &one, 0, NULL, 0);
        CHECK(a == -1 && b == -1 && gpu_ink2_count(h) == want_n && gpu_ink2_bytes(h) == want_bytes,
              "(hr) a put of no rows (%d) or no bytes (%d) is refused, the count and bytes unchanged", a, b);
    }
    {
        unsigned char v[64], back[64];
        for (int i = 0; i < 64; i++) v[i] = (unsigned char)(i * 37 + 11);
        gpu_ink2_test_put_offset(h, 1);
        const int odd = gpu_ink2_put(h, v, sizeof v, NULL, 0);
        gpu_ink2_test_put_offset(h, 0);
        const int even = gpu_ink2_put(h, v, sizeof v, NULL, 0);
        const bool odd_back = odd >= 0 && gpu_ink2_get(h, odd, back, sizeof back, NULL, 0) && !memcmp(v, back, sizeof v);
        CHECK(odd >= 0 && even >= 0 && odd_back && !gpu_ink2_even(h, odd) && gpu_ink2_even(h, even),
              "(ho) rows put 1 byte past their buffer's start read back the same (%d) and are not even (%d); at 0 they "
              "are (%d)", odd_back, gpu_ink2_even(h, odd), gpu_ink2_even(h, even));
        const int before = gpu_ink2_count(h);
        gpu_ink2_release_view(h, even);
        CHECK(!gpu_ink2_get(h, even, back, sizeof back, NULL, 0) && gpu_ink2_count(h) == before && !gpu_ink2_even(h, even),
              "(hv) a released view gets nothing back and is not even, its index kept (%d tensors)", gpu_ink2_count(h));
    }
    {
        // (hk) 2^16 elements, the first 1024 the crafted ties (a = b = 1 + 2^-12, b scaled by 2^k, c = -(1 + 2^-11) 2^k:
        // unfused 0, fused 2^-24 2^k), the rest of either sign over a few binades
        const int N = 1 << 16, NC = 1024;
        float *a = malloc(sizeof(float) * 7 * (size_t)N);
        if (!a) { CHECK(0, "(hk) memory"); gpu_ink2_free(h); return; }
        float *b = a + N, *c = b + N, *d = c + N, *y0 = d + N, *y1 = y0 + N, *y2 = y1 + N;
        uint32_t r = 0x12345678u;
        for (int i = 0; i < N; i++) {
            if (i < NC) {
                const float s2 = ldexpf(1.0f, (i % 32) - 16);
                a[i] = 1.0f + 0x1p-12f; b[i] = a[i] * s2; c[i] = -(1.0f + 0x1p-11f) * s2; d[i] = 1.0f;
                if (i & 1) { c[i] = 1.0f + 0x1p-12f; d[i] = (1.0f + 0x1p-12f) * s2; }
            } else {
                float *v[4] = { a + i, b + i, c + i, d + i };
                for (int k = 0; k < 4; k++) {
                    r = r * 1664525u + 1013904223u;
                    const uint32_t u = ((r & 1u) << 31) | ((120u + ((r >> 3) & 15u)) << 23) | (r >> 9);
                    memcpy(v[k], &u, 4);
                }
            }
        }
        if (!gpu_ink2_test_contract(h, false, a, b, c, d, y0, y1, y2, N)) {
            SKIPC("(hk) the contraction check is the Metal library's: this backend's kernels are built without fast math");
        } else {
            long d0 = 0, d1 = 0, d2 = 0;
            for (int i = 0; i < N; i++) {
                const float e0 = ink2_unfused_madd(a[i], b[i], c[i]), e1 = ink2_unfused_msub(a[i], b[i], c[i], d[i]);
                const float e2 = fmaf(a[i], b[i], c[i]);
                d0 += memcmp(&y0[i], &e0, 4) != 0; d1 += memcmp(&y1[i], &e1, 4) != 0; d2 += memcmp(&y2[i], &e2, 4) != 0;
            }
            CHECK(d0 == 0 && d1 == 0 && d2 == 0, "(hk) the Inkling library over %d elements: a*b+c differs from the host's "
                  "unfused bits on %ld, a*b-c*d on %ld, fma from fmaf on %ld (want 0, 0, 0)", N, d0, d1, d2);
            long c0 = -1;
            if (gpu_ink2_test_contract(h, true, a, b, c, d, y0, y1, y2, N)) {
                c0 = 0;
                for (int i = 0; i < NC; i++) { const float e0 = ink2_unfused_madd(a[i], b[i], c[i]); c0 += memcmp(&y0[i], &e0, 4) != 0; }
            }
            CHECK(c0 > 0, "(hk) CONTROL: the same source without its contract(off) pragma fuses: a*b+c differs on %ld of the "
                  "%d crafted ties (want > 0; -1: it did not run)", c0, NC);
        }
        free(a);
    }
    gpu_ink2_free(h);
}

#ifdef RUNNER_GPU_METAL
// The tiny Q8 fixture has 4 blocks, the 2 middle ones visited 3 times (8 applications),
// and 2 active experts. At each application 2 gate_up + 2 down products need only 2 submissions.
static void test_metal_groups(const char *file) {
    model_t *m = load_route(file, true, false, 8, "fast");
    CHECK(m && !strcmp(model_backend_name(m), "metal"), "group test is on Metal");
    if (!m) return;
    ink2_set_decode_fuse(0);
    unsigned long p = gpu_metal_product_dispatches(), b = gpu_metal_product_buffers();
    float *single = rows_steps(m);
    unsigned long logical = gpu_metal_product_dispatches() - p;
    CHECK(single && logical && gpu_metal_product_buffers() - b == logical,
          "ungrouped: %lu logical products, one buffer each", logical);
    ink2_set_decode_fuse(1);
    p = gpu_metal_product_dispatches(); b = gpu_metal_product_buffers();
    float *group = rows_steps(m);
    unsigned long buffers = gpu_metal_product_buffers() - b;
    // Per token: 8 pairs of expert groups save 16 waits. Four full and four sliding
    // attention groups save 4*(7+5). Four message updates fuse dp->fp (QKV saves 8, MLP saves 2).
    const int saved = 8 * 2 + 4 * (7 + 5) + 4 * (8 + 2);
    CHECK(group && single && !memcmp(group, single, sizeof(float) * (size_t)N_TOK * m->n_vocab) &&
          logical == gpu_metal_product_dispatches() - p && buffers + N_TOK * saved == logical,
          "grouped: %lu products, %lu buffers, %d waits saved per token with identical logits", logical, buffers, saved);
    free(single); free(group);
    // Batched T > 1 prefill: ungrouped vs grouped (wave-batched experts + attention + message chain) must agree bit for bit.
    ink2_set_decode_fuse(0);
    p = gpu_metal_product_dispatches(); b = gpu_metal_product_buffers();
    float *bsingle = rows(m);
    unsigned long blogical = gpu_metal_product_dispatches() - p;
    unsigned long bbuf_single = gpu_metal_product_buffers() - b;
    ink2_set_decode_fuse(1);
    p = gpu_metal_product_dispatches(); b = gpu_metal_product_buffers();
    float *bgroup = rows(m);
    unsigned long bbuf_group = gpu_metal_product_buffers() - b;
    CHECK(bgroup && bsingle && !memcmp(bgroup, bsingle, sizeof(float) * (size_t)N_TOK * m->n_vocab) &&
          blogical == gpu_metal_product_dispatches() - p && bbuf_group < bbuf_single,
          "batched grouped T=%d: %lu products, %lu->%lu buffers with identical logits",
          N_TOK, blogical, bbuf_single, bbuf_group);
    free(bsingle); free(bgroup);
    // Single chunk (T=8, last-row logits): pre-reserved K*T disjoint staging packs all active experts
    // of every application into 1 gate_up CB and 1 down CB (no multi-wave expert splitting).
    b = gpu_metal_product_buffers();
    float *c8 = model_inkling2_forward(m, PROMPT, 8, 0, true, false);
    unsigned long bbuf_c8 = gpu_metal_product_buffers() - b;
    CHECK(c8 && bbuf_c8 <= buffers / N_TOK + 8 && bbuf_c8 < bbuf_single / 3,
          "single T=8 chunk runs in %lu buffers (T=1 floor %lu, ungrouped/3 %lu)",
          bbuf_c8, buffers / N_TOK, bbuf_single / 3);
    plat_setenv("RUNNER_METAL_INJECT_FAILURE", "always");
    float *row = model_inkling2_forward(m, PROMPT, 1, 0, true, true);
    plat_setenv("RUNNER_METAL_INJECT_FAILURE", "");
    CHECK(!row && !model_inkling2_last_ok(m) && !strcmp(model_backend_name(m), "metal") &&
          !model_inkling2_forward(m, PROMPT, 1, 0, true, true), "failed submission poisons the device forward");
    drop(m);
    // Also verify injected failure during T > 1 batched forward latches refusal cleanly.
    model_t *m2 = load_route(file, true, false, 8, "fast");
    CHECK(m2 && !strcmp(model_backend_name(m2), "metal"), "batched failure fixture is on Metal");
    if (m2) {
        plat_setenv("RUNNER_METAL_INJECT_FAILURE", "always");
        float *brow = model_inkling2_forward(m2, PROMPT, 4, 0, true, true);
        plat_setenv("RUNNER_METAL_INJECT_FAILURE", "");
        CHECK(!brow && !model_inkling2_last_ok(m2) && !model_inkling2_forward(m2, PROMPT, 4, 0, true, true),
              "failed T>1 grouped submission poisons and latches refusal");
        drop(m2);
    }
}

// A single matrix on the two basis vectors. Exactly one input and output row fit at first.
static void test_metal_group_scratch(gpu_ink2 *h, int i, const float x[6], const float want[4]) {
    ink2_tensor w = { .dev = h, .dev_i = i, .qtype = T_F32, .q_row_bytes = 3 * sizeof(float) };
    float y[4] = { 7, 7, 7, 7 };
    ink2_lin_ctx parts[] = { { &w, 0, 2, 3, 1, x, 3, y, 2, 1 },
                             { &w, 0, 2, 3, 1, x + 3, 3, y + 2, 2, 1 } };
    unsigned long b = gpu_metal_product_buffers(), p = gpu_metal_product_dispatches();
    CHECK(gpu_ink2_lin_group(h, parts, 2) == 1 && gpu_metal_product_buffers() == b &&
          gpu_metal_product_dispatches() == p && y[0] == 7 && y[1] == 7 && y[2] == 7 && y[3] == 7,
          "undersized staging refuses the whole group before submission");
    CHECK(gpu_ink2_lin(h, i, T_F32, w.q_row_bytes, 0, 2, 3, 2, x, y, 1) &&
          gpu_metal_product_buffers() == b + 2 && !memcmp(want, y, sizeof y),
          "two single products still give the hand-calculated columns");
    CHECK(gpu_ink2_reserve(h, 32, 32), "two aligned vector slots");
    memset(y, 0, sizeof y);
    // The slot number is valid on h, but belongs to another binder or to no device.
    ink2_tensor other = w;
    parts[1].W = &other;
    for (int foreign = 0; foreign < 2; foreign++) {
        other.dev = foreign ? &w : NULL;
        CHECK(gpu_ink2_lin_group(h, parts, 2) == 1 && gpu_metal_product_buffers() == b + 2 &&
              gpu_metal_product_dispatches() == p + 2 && !y[0] && !y[1] && !y[2] && !y[3],
              "%s part declines the whole group before submission", foreign ? "foreign" : "host");
    }
    other.dev = w.dev;
    plat_setenv("RUNNER_METAL_INJECT_FAILURE", "always");
    int rc = gpu_ink2_lin_group(h, parts, 2);
    plat_setenv("RUNNER_METAL_INJECT_FAILURE", "");
    CHECK(rc < 0 && gpu_metal_product_buffers() == b + 3 && gpu_metal_product_dispatches() == p + 2 &&
          !y[0] && !y[1] && !y[2] && !y[3], "submission failure publishes neither result");
    CHECK(gpu_ink2_lin_group(h, parts, 2) == 0 && gpu_metal_product_buffers() == b + 4 &&
          gpu_metal_product_dispatches() == p + 4 && !memcmp(want, y, sizeof y),
          "one buffer holds both hand-calculated columns");
    // T > 1 grouped calls, multi-wave splitting, single-part > scratch decline, and dp->fp chaining.
    // Reserve exactly enough for 2 parts of T=2 (each x = 24B -> 32B aligned, y = 16B -> 16B aligned).
    CHECK(gpu_ink2_reserve(h, 64, 32), "reserve staging for two T=2 parts");
    const float xt[12] = { 1, 0, 0,  0, 1, 0,  0, 0, 1,  1, 1, 0 }; // 4 rows of 3
    const float w_want[8] = { 2, 0,  -3, 7,  5, -11,  -1, 7 };      // W * xt rows
    float yt[12] = {0};
    // 1) Two T=2 parts fit in 1 wave (1 CB), with non-unit scale on part 1.
    ink2_lin_ctx tparts[3] = {
        { &w, 0, 2, 3, 2, xt, 3, yt, 2, 1.0f },
        { &w, 0, 2, 3, 2, xt + 6, 3, yt + 4, 2, 0.5f },
        { &w, 0, 2, 3, 2, xt, 3, yt + 8, 2, 1.0f },
    };
    b = gpu_metal_product_buffers(); p = gpu_metal_product_dispatches();
    CHECK(gpu_ink2_lin_group(h, tparts, 2) == 0 && gpu_metal_product_buffers() == b + 1 &&
          gpu_metal_product_dispatches() == p + 2 &&
          !memcmp(w_want, yt, 4 * sizeof(float)) &&
          yt[4] == w_want[4] * 0.5f && yt[5] == w_want[5] * 0.5f &&
          yt[6] == w_want[6] * 0.5f && yt[7] == w_want[7] * 0.5f,
          "T=2 grouped call runs in one buffer with exact scaled outputs");
    // 2) Three T=2 parts exceed y scratch (3*16=48 > 32) -> splits cleanly into 2 waves (2 CBs).
    memset(yt, 0, sizeof yt);
    b = gpu_metal_product_buffers(); p = gpu_metal_product_dispatches();
    CHECK(gpu_ink2_lin_group(h, tparts, 3) == 0 && gpu_metal_product_buffers() == b + 2 &&
          gpu_metal_product_dispatches() == p + 3 &&
          !memcmp(w_want, yt, 4 * sizeof(float)) &&
          yt[4] == w_want[4] * 0.5f && yt[7] == w_want[7] * 0.5f &&
          !memcmp(w_want, yt + 8, 4 * sizeof(float)),
          "three T=2 parts split cleanly into two waves when sum exceeds scratch");
    // 3) Single part exceeding y scratch (T=5 -> 40B > 32B) declines with rc=1 before submission.
    float big_x[15] = {0}, big_y[10];
    for (int k = 0; k < 10; k++) big_y[k] = 9.0f;
    ink2_lin_ctx big_parts[2] = {
        { &w, 0, 2, 3, 5, big_x, 3, big_y, 2, 1.0f },
        { &w, 0, 2, 3, 1, xt, 3, yt, 2, 1.0f },
    };
    b = gpu_metal_product_buffers(); p = gpu_metal_product_dispatches();
    CHECK(gpu_ink2_lin_group(h, big_parts, 2) == 1 && gpu_metal_product_buffers() == b &&
          gpu_metal_product_dispatches() == p && big_y[0] == 9.0f && big_y[9] == 9.0f,
          "single T>1 part exceeding scratch declines with rc=1 before submission");
    // 4) Two-stage dependent chain: stage A (2x3) -> stage B (2x2 reading A's output) in 1 CB.
    const float w2_data[4] = { 1, 2,  -1, 3 };
    int i2 = gpu_ink2_put(h, w2_data, sizeof w2_data, NULL, 0);
    CHECK(i2 >= 0, "put second F32 matrix for chain test");
    if (i2 >= 0) {
        ink2_tensor w2 = { .dev = h, .dev_i = i2, .qtype = T_F32, .q_row_bytes = 2 * sizeof(float) };
        float mid[4] = {0}, z_chain[4] = {0}, z_ref[4] = {0}, mid_ref[4] = {0};
        CHECK(gpu_ink2_lin(h, i, T_F32, w.q_row_bytes, 0, 2, 3, 2, xt, mid_ref, 1.0f) &&
              gpu_ink2_lin(h, i2, T_F32, w2.q_row_bytes, 0, 2, 2, 2, mid_ref, z_ref, 1.0f),
              "reference two-step chain products succeed");
        ink2_lin_ctx ca[1] = { { &w, 0, 2, 3, 2, xt, 3, mid, 2, 1.0f } };
        ink2_lin_ctx cb[1] = { { &w2, 0, 2, 2, 2, mid, 2, z_chain, 2, 1.0f } };
        // Combined y = 16B (mid) + 16B (z) = 32B fits in reserved 32B.
        b = gpu_metal_product_buffers(); p = gpu_metal_product_dispatches();
        CHECK(gpu_ink2_lin_chain(h, ca, 1, cb, 1) == 0 && gpu_metal_product_buffers() == b + 1 &&
              gpu_metal_product_dispatches() == p + 2 &&
              !memcmp(mid_ref, mid, sizeof mid) && !memcmp(z_ref, z_chain, sizeof z_chain),
              "two-stage dependent chain runs in one buffer with bit-identical outputs");
        // Injected failure leaves outputs untouched and returns < 0.
        memset(z_chain, 0, sizeof z_chain);
        plat_setenv("RUNNER_METAL_INJECT_FAILURE", "always");
        int crc = gpu_ink2_lin_chain(h, ca, 1, cb, 1);
        plat_setenv("RUNNER_METAL_INJECT_FAILURE", "");
        CHECK(crc < 0 && !z_chain[0] && !z_chain[1] && !z_chain[2] && !z_chain[3],
              "chain submission failure publishes no result");
        // Undersized chain declines with rc=1 before submission (3 outputs * 16B = 48B > 32B).
        ink2_lin_ctx cb2[2] = { cb[0], { &w2, 0, 2, 2, 2, mid, 2, z_chain, 2, 1.0f } };
        b = gpu_metal_product_buffers(); p = gpu_metal_product_dispatches();
        CHECK(gpu_ink2_lin_chain(h, ca, 1, cb2, 2) == 1 && gpu_metal_product_buffers() == b &&
              gpu_metal_product_dispatches() == p,
              "undersized chain declines with rc=1 before submission");
        // Non-unit producer scale or unmatched stage-B input must decline with rc=1 before encoding
        // even when scratch has ample room (prevents stale host copy of a stage-A output).
        CHECK(gpu_ink2_reserve(h, 128, 128), "reserve 128/128 staging for chain decline check");
        memset(mid, 0, sizeof mid);
        memset(z_chain, 0, sizeof z_chain);
        ink2_lin_ctx ca_scaled[1] = { { &w, 0, 2, 3, 2, xt, 3, mid, 2, 2.0f } };
        b = gpu_metal_product_buffers(); p = gpu_metal_product_dispatches();
        CHECK(gpu_ink2_lin_chain(h, ca_scaled, 1, cb, 1) == 1 && gpu_metal_product_buffers() == b &&
              gpu_metal_product_dispatches() == p &&
              !mid[0] && !mid[3] && !z_chain[0] && !z_chain[3],
              "non-unit producer scale declines with rc=1 without submission or writes");
        // Serial fallback path produces exact scaled outputs: mid=[4,0,-6,14], z=[4,-4,22,48].
        const float mid_want2[4] = { 4, 0, -6, 14 };
        const float z_want2[4]   = { 4, -4, 22, 48 };
        CHECK(gpu_ink2_lin_group(h, ca_scaled, 1) == 0 && gpu_ink2_lin_group(h, cb, 1) == 0 &&
              !memcmp(mid_want2, mid, sizeof mid_want2) && !memcmp(z_want2, z_chain, sizeof z_want2),
              "serial fallback after chain decline produces exact scaled output [4,-4,22,48]");
        memset(mid, 0, sizeof mid);
        memset(z_chain, 0, sizeof z_chain);
        ink2_lin_ctx cb_unmatched[1] = { { &w2, 0, 2, 2, 2, xt, 2, z_chain, 2, 1.0f } };
        b = gpu_metal_product_buffers(); p = gpu_metal_product_dispatches();
        CHECK(gpu_ink2_lin_chain(h, ca, 1, cb_unmatched, 1) == 1 && gpu_metal_product_buffers() == b &&
              gpu_metal_product_dispatches() == p &&
              !mid[0] && !z_chain[0],
              "unmatched stage-B input declines with rc=1 without submission or writes");
    }
}

static void test_metal_extended_quants(gpu_ink2 *h) {
    unsigned char q2[18] = { 0x00, 0x3c, 0xe4 };  // fp16 1 and codes -1, 0, +1, +2
    float x[64] = { 1, 2, 4, 8 }, out = 0;
    int i = gpu_ink2_put(h, q2, sizeof q2, NULL, 0);
    CHECK(i >= 0 && gpu_ink2_lin(h, i, T_Q2_0, sizeof q2, 0, 1, 64, 1, x, &out, 1) && out == 19,
          "Metal Q2_0 projects the four signed codes with their fp16 scale");

    unsigned char nv[36] = { 0x38, 0x7e, 0x01, 0x7f };  // UE4M3 scales 1, 448, 1/512, and zero
    for (int sub = 0; sub < 4; sub++) nv[4 + sub * 8] = 0x7f;  // E2M1 low -6, high +6
    memset(x, 0, sizeof x);
    x[0] = 1; x[8] = 2; x[16] = 1; x[32] = -1; x[48] = 1;
    const float want = (6 - 2688 + 6.0f / 512) * 0.5f;
    i = gpu_ink2_put(h, nv, sizeof nv, NULL, 0);
    CHECK(i >= 0 && gpu_ink2_lin(h, i, T_NVFP4, sizeof nv, 0, 1, 64, 1, x, &out, 0.5f) && out == want,
          "Metal NVFP4 applies E2M1 extremes, UE4M3 scale extremes and the expert factor");
}

static float ref_nvfp4_ue4m3(unsigned char bits) {
    int exp = (bits >> 3) & 15, mant = bits & 7;
    if (bits == 127) return 0.0f;
    return exp == 0 ? ldexpf((float)mant, -9) : ldexpf(1.0f + (float)mant / 8.0f, exp - 7);
}

static void test_metal_nvfp4_lut_and_cols(gpu_ink2 *h) {
    static const float kv_e2m1[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    // 1) All 256 UE4M3 scale bytes (64 rows x 4 sub-blocks = 256 bytes), 0-ULP bit-exact vs host reference.
    unsigned char w256[64 * 36];
    memset(w256, 0, sizeof w256);
    for (int r = 0; r < 64; r++) {
        unsigned char *blk = w256 + (size_t)r * 36;
        for (int s = 0; s < 4; s++) {
            blk[s] = (unsigned char)(r * 4 + s);
            blk[4 + s * 8] = 0x02;  // element 0 of sub-block s = +1.0f
        }
    }
    int idx256 = gpu_ink2_put(h, w256, sizeof w256, NULL, 0);
    float x4[4 * 64] = {0}, y4[4 * 64] = {0};
    for (int c = 0; c < 4; c++) x4[c * 64 + c * 16] = 1.0f;
    bool ok256 = idx256 >= 0 && gpu_ink2_lin(h, idx256, T_NVFP4, 36, 0, 64, 64, 4, x4, y4, 1.0f);
    int bad_lut = 0;
    for (int r = 0; ok256 && r < 64; r++) {
        for (int s = 0; s < 4; s++) {
            float want = ref_nvfp4_ue4m3((unsigned char)(r * 4 + s));
            float got = y4[s * 64 + r];
            uint32_t uw, ug;
            memcpy(&uw, &want, sizeof uw);
            memcpy(&ug, &got, sizeof ug);
            if (uw != ug) bad_lut++;
        }
    }
    CHECK(ok256 && bad_lut == 0, "Metal NVFP4 matches all 256 UE4M3 scale byte values 0-ULP (%d bad)", bad_lut);

    // 2) Multi-column T = 1, 3, 4, 7, 17: exact-dyadic 0-ULP vs host scalar reference AND arbitrary-x 0-ULP vs T=1.
    enum { NO = 9, NI = 256, NB = NI / 64, TMAX = 17 };
    unsigned char wmat[NO * NB * 36];
    uint32_t st = 0x51a7c3u;
    // Keep scales in [0x20..0x48] (2^-3..2^2) for exact-dyadic host comparison, plus include 0x00 and 0x7F.
    for (int r = 0; r < NO; r++) {
        for (int b = 0; b < NB; b++) {
            unsigned char *blk = wmat + ((size_t)r * NB + (size_t)b) * 36;
            for (int s = 0; s < 4; s++) {
                st = st * 1664525u + 1013904223u;
                unsigned char sc = (unsigned char)(0x20 + ((st >> 24) % 40));
                if ((r + b + s) == 0) sc = 0x7F;
                if ((r + b + s) == 1) sc = 0x00;
                blk[s] = sc;
            }
            for (int k = 0; k < 32; k++) {
                st = st * 1664525u + 1013904223u;
                blk[4 + k] = (unsigned char)(st >> 24);
            }
        }
    }
    int idxm = gpu_ink2_put(h, wmat, sizeof wmat, NULL, 0);
    float x_exact[TMAX * NI], x_frac[TMAX * NI];
    for (int i = 0; i < TMAX * NI; i++) {
        st = st * 1664525u + 1013904223u;
        x_exact[i] = (float)(((int)((st >> 24) % 5)) - 2);  // integers in [-2, 2]: exact dyadic sums
        st = st * 1664525u + 1013904223u;
        x_frac[i] = ((float)((int)((st >> 16) % 2001) - 1000)) / 1000.0f;
    }
    float ref_exact[TMAX * NO] = {0}, ref_t1_frac[TMAX * NO] = {0};
    double ref_f64_frac[TMAX * NO] = {0};
    for (int c = 0; c < TMAX; c++) {
        for (int r = 0; r < NO; r++) {
            float acc_e = 0.0f;
            double acc_d = 0.0;
            for (int b = 0; b < NB; b++) {
                const unsigned char *blk = wmat + ((size_t)r * NB + (size_t)b) * 36;
                for (int j = 0; j < 64; j++) {
                    int sub = j / 16, k = j % 16;
                    float wv = ref_nvfp4_ue4m3(blk[sub]) * kv_e2m1[(blk[4 + sub * 8 + (k & 7)] >> (k >= 8 ? 4 : 0)) & 15];
                    acc_e += wv * x_exact[c * NI + b * 64 + j];
                    acc_d += (double)wv * (double)x_frac[c * NI + b * 64 + j];
                }
            }
            ref_exact[c * NO + r] = acc_e;
            ref_f64_frac[c * NO + r] = acc_d;
        }
    }
    bool ok_t1 = idxm >= 0;
    for (int c = 0; ok_t1 && c < TMAX; c++)
        ok_t1 = gpu_ink2_lin(h, idxm, T_NVFP4, NB * 36, 0, NO, NI, 1, x_frac + c * NI, ref_t1_frac + c * NO, 1.0f);
    static const int ts[5] = { 1, 3, 4, 7, 17 };
    int bad_exact = 0, bad_frac_bits = 0, bad_f64 = 0;
    bool ok_all = ok_t1;
    for (int ti = 0; ok_all && ti < 5; ti++) {
        const int T = ts[ti];
        float ye[TMAX * NO] = {0}, yf[TMAX * NO] = {0};
        ok_all = gpu_ink2_lin(h, idxm, T_NVFP4, NB * 36, 0, NO, NI, T, x_exact, ye, 1.0f) &&
                 gpu_ink2_lin(h, idxm, T_NVFP4, NB * 36, 0, NO, NI, T, x_frac, yf, 1.0f);
        for (int k = 0; ok_all && k < T * NO; k++) {
            uint32_t ua, ub;
            memcpy(&ua, ye + k, sizeof ua); memcpy(&ub, ref_exact + k, sizeof ub);
            if (ua != ub) bad_exact++;
            memcpy(&ua, yf + k, sizeof ua); memcpy(&ub, ref_t1_frac + k, sizeof ub);
            if (ua != ub) bad_frac_bits++;
            if (fabs((double)yf[k] - ref_f64_frac[k]) > 1e-4) bad_f64++;
        }
    }
    CHECK(ok_all && bad_exact == 0 && bad_frac_bits == 0 && bad_f64 == 0,
          "Metal NVFP4 T={1,3,4,7,17} 0-ULP vs host exact (%d) and T=1 (%d), f64 (%d)",
          bad_exact, bad_frac_bits, bad_f64);
}

static void test_metal_moe_tiles(gpu_ink2 *h) {
    // Verify cross-expert single-dispatch tile kernels (NVFP4, IQ3_XXS, IQ4_NL) against
    // per-expert gpu_ink2_lin across mixed column counts {1, 2, 3, 4, 9} and non-unit scales.
    enum { NE = 5, NI = 256, NO = 12, TMAX = 19 };
    const int ts[NE] = { 1, 2, 3, 4, 9 };
    const float sc[NE] = { 1.0f, 0.5f, 1.25f, 1.0f, -0.75f };
    const int types[3] = { T_NVFP4, T_IQ3_XXS, T_IQ4_NL };
    const char *tnames[3] = { "NVFP4", "IQ3_XXS", "IQ4_NL" };
    float x[TMAX * NI];
    uint32_t seed = 0x13579bdfu;
    for (int i = 0; i < TMAX * NI; i++) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = ((float)(int32_t)(seed >> 8) / 8388608.0f) * 0.25f;
    }
    CHECK(gpu_ink2_reserve(h, sizeof x + 256, (size_t)TMAX * NO * sizeof(float) + 256), "Metal MoE tile scratch reserve");
    for (int ti = 0; ti < 3; ti++) {
        const int qt = types[ti];
        const size_t qrb = ggml_row_size(qt, NI);
        const size_t wbytes = (size_t)NE * NO * qrb;
        uint8_t *wbuf = calloc(1, wbytes);
        CHECK(wbuf != NULL, "alloc %s weights", tnames[ti]);
        for (size_t i = 0; i < wbytes; i++) {
            seed = seed * 1664525u + 1013904223u;
            wbuf[i] = (uint8_t)(seed >> 24);
        }
        if (qt == T_IQ3_XXS || qt == T_IQ4_NL) {
            // Keep finite non-NaN f16 block scales (0x3800 = 0.5).
            const size_t bsz = qt == T_IQ3_XXS ? 98 : 18;
            for (size_t off = 0; off < wbytes; off += bsz) {
                wbuf[off] = 0x00; wbuf[off + 1] = 0x38;
            }
        }
        int dev_i = gpu_ink2_put(h, wbuf, wbytes, NULL, 0);
        CHECK(dev_i >= 0, "upload %s expert stack", tnames[ti]);
        ink2_tensor wt;
        memset(&wt, 0, sizeof wt);
        wt.qtype = qt; wt.q_row_bytes = qrb; wt.dev = h; wt.dev_i = dev_i;
        float y_grp[TMAX * NO], y_ref[TMAX * NO];
        memset(y_grp, 0, sizeof y_grp);
        memset(y_ref, 0, sizeof y_ref);
        ink2_lin_ctx parts[NE];
        int off = 0;
        bool ref_ok = true;
        for (int e = 0; e < NE; e++) {
            parts[e] = (ink2_lin_ctx){ &wt, (int64_t)e * NO, NO, NI, ts[e],
                                       x + (size_t)off * NI, NI,
                                       y_grp + (size_t)off * NO, NO, sc[e] };
            ref_ok = ref_ok && gpu_ink2_lin(h, dev_i, qt, qrb, (size_t)e * NO, NO, NI, ts[e],
                                            x + (size_t)off * NI, y_ref + (size_t)off * NO, sc[e]);
            off += ts[e];
        }
        unsigned long b0 = gpu_metal_product_buffers();
        int rc = gpu_ink2_lin_group(h, parts, NE);
        unsigned long db = gpu_metal_product_buffers() - b0;
        int bad_bits = 0;
        for (int k = 0; k < TMAX * NO; k++) {
            uint32_t ua, ub;
            memcpy(&ua, y_grp + k, sizeof ua);
            memcpy(&ub, y_ref + k, sizeof ub);
            if (ua != ub) bad_bits++;
        }
        CHECK(ref_ok && rc == 0 && db == 1 && bad_bits == 0,
              "Metal cross-expert %s tile dispatch T={1,2,3,4,9} 1 CB (%lu) 0-ULP (%d bad bits)",
              tnames[ti], db, bad_bits);
        free(wbuf);
    }
}

static void test_metal_attention(gpu_ink2 *h) {
    const int width = 32, capacity = 3;
    const unsigned char pack = 1;
    const int p0[] = { 0, 1 }, p1[] = { 2, 3 };
    float q[64] = {0}, k[64] = {0}, v[64] = {0};
    float rel[2] = {0}, sink[2] = {0}, out[64] = {0};
    for (int kind = 0; kind <= 1; kind++) {
        gpu_ink2_kv *kv = gpu_ink2_kv_new(h, 1, &capacity, &width, 0, kind, &pack);
        v[0] = 127; v[32] = 254;
        bool ok = kv && gpu_ink2_reserve_attn(h, 2, width, 1, 1, capacity) &&
                  gpu_ink2_attn(h, kv, 0, 2, p0, q, k, v, rel, sink, out, 1, 1, width, 2, 0, 1, 1);
        CHECK(ok && out[0] == 63.5f && fabsf(out[32] - 127.0f) < 1e-4f,
              "Metal %s attention includes a zero-valued sink and masks future tokens", kind ? "q8" : "f32");
        size_t n = gpu_ink2_kv_journal_bytes(kv, 0);
        unsigned char *snapshot = n ? malloc(n) : NULL, *replay = n ? malloc(n) : NULL;
        v[0] = 381; v[32] = 508;
        ok = ok && snapshot && replay && gpu_ink2_kv_journal(kv, 0, 0, snapshot, false) &&
             gpu_ink2_attn(h, kv, 0, 2, p1, q, k, v, rel, sink, out, 1, 1, width, 2, 0, 1, 1);
        CHECK(ok && fabsf(out[0] - 635.0f / 3) < 1e-4f && fabsf(out[32] - 889.0f / 3) < 1e-4f,
              "Metal %s attention keeps the causal window across a ring wrap", kind ? "q8" : "f32");
        CHECK(ok && gpu_ink2_kv_journal(kv, 0, 0, snapshot, true) &&
              gpu_ink2_kv_journal(kv, 0, 0, replay, false) && !memcmp(snapshot, replay, n),
              "Metal %s ring restores its saved state", kind ? "q8" : "f32");
        free(snapshot); free(replay);
        gpu_ink2_kv_free(kv);
    }
}
#endif

int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc < 6) {
        fprintf(stderr, "usage: %s TINY_F32.gguf TINY_BF16.gguf TINY_Q8_0.gguf TINY_F16.gguf TINY_LORA.gguf\n", argv[0]);
        return 2;
    }
    // The default per-op decode is the baseline. Step-specific cases opt in for their instances.
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
    // R4.48.47 stage A: the resident prompt likewise: off for the file, on for (an) to (as)'s own instances
    plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV", "1");
#if !defined(RUNNER_GPU_CUDA) && !defined(RUNNER_GPU_METAL)
    printf("SKIP: this build has neither the CUDA nor the Metal backend (not a pass)\n");
    return 77;
#endif
#ifdef RUNNER_GPU_CUDA
    test_dense_group();
#endif
    // the checker's own check (the second read's P1): a row of NaN must score as a failure, never 0
    {
        float nanrow[4], ref4[4] = { 1, -2, 3, -4 };
        uint32_t qnan = 0x7fc00000u;
        for (int i = 0; i < 4; i++) memcpy(nanrow + i, &qnan, sizeof qnan);
        const double dn = rel_diff(nanrow, ref4, 4);
        CHECK(!(dn <= 1e-4), "(0) the row checker scores a NaN row %.2e, not within 1e-4", dn);
        float one[4] = { 1, -2, 3, -4 };   // one NaN among values equal to the reference
        memcpy(one + 1, &qnan, sizeof qnan);
        const double d1 = rel_diff(one, ref4, 4);
        CHECK(!(d1 <= 1e-4), "(0) the row checker scores a row with one NaN %.2e, not within 1e-4", d1);
    }
    char dev[160] = "";
    if (!gpu_available(dev, sizeof dev)) { printf("SKIP: no GPU device on this host (not a pass)\n"); return 77; }
#ifdef RUNNER_GPU_METAL
    if (__builtin_available(macOS 15.0, *)) {
        // The strict Metal library is available.
    } else {
        printf("SKIP: the Inkling 2 Metal library requires macOS 15 or later\n");
        return 0;
    }
#endif
    test_handle_api();   // R4.48.71: the handle's own surface, on either backend
#ifdef RUNNER_GPU_METAL
    {
        gpu_ink2 *h = gpu_ink2_bind();
        const float w[6] = { 2, -3, 5, 0, 7, -11 };
        const float x[6] = { 1, 0, 0, 0, 1, 0 };
        const float want[4] = { 2, 0, -3, 7 };
        float got[4] = {0};
        int i = gpu_ink2_put(h, w, sizeof w, NULL, 0);
        CHECK(i >= 0 && gpu_ink2_runs(h, T_F32) &&
              gpu_ink2_reserve(h, 3 * sizeof(float), 2 * sizeof(float)) &&
              gpu_ink2_lin(h, i, T_F32, 3 * sizeof(float), 0, 2, 3, 2, x, got, 1) &&
              !memcmp(want, got, sizeof got),
              "Metal maps each basis vector to the corresponding matrix column, even when scratch holds one column");
        test_metal_group_scratch(h, i, x, want);
        test_metal_extended_quants(h);
    test_metal_moe_tiles(h);
        test_metal_nvfp4_lut_and_cols(h);
        test_metal_attention(h);
        gpu_ink2_free(h);
        unsetenv("RUNNER_INKLING2_METAL");  // portability: ok (Metal builds are macOS-only)
        unsetenv("RUNNER_INKLING2_CUDA");   // portability: ok (Metal builds are macOS-only)
        if (argc > 3) test_metal_groups(argv[3]);
        for (int f = 1; f < argc; f++) {
            if (f == 5 || f == 6) continue;  // adapter-only and duplicate context fixture
            model_t *g = load_route(argv[f], true, false, 8, "fast");
            model_t *c = load_route(argv[f], false, false, 8, "reference");
            bool metal = g && !strcmp(model_backend_name(g), "metal");
            unsigned long before = gpu_metal_product_dispatches();
            float *batch = metal ? rows(g) : NULL;
            float *solo = metal ? rows_steps(g) : NULL;
            float *ref = c ? rows(c) : NULL;
            const size_t n = g ? (size_t)N_TOK * g->n_vocab : 0;
            const double delta = batch && ref ? rel_diff(batch, ref, n) : 1;
            CHECK(batch && solo && ref && delta <= 1e-4 &&
                  !memcmp(batch, solo, n * sizeof(float)) && gpu_metal_product_dispatches() > before,
                  "%s: Metal prefill and decode agree, max scaled publisher-order delta %.3g", argv[f], delta);
            free(batch); free(solo); free(ref);
            drop(g); drop(c);
        }
        if (!fails) printf("PASS (%d skipped)\n", skips);
        return fails ? 1 : 0;
    }
#endif
    size_t fr = 0, tot = 0;
    gpu_mem_info(&fr, &tot);
    printf("device %s: %zu of %zu bytes free\n", dev, fr, tot);
    const char *kind[3] = { "F32", "BF16", "Q8_0" };
    for (int f = 0; f < 3; f++) {
        model_t *g = load(argv[1 + f], true, false, 64), *r = load(argv[1 + f], false, false, 64);
        if (!g || !r) { CHECK(0, "%s: the file loads on the GPU and on the reference route", kind[f]); drop(g); drop(r); continue; }
        // G1 (a)
        CHECK(model_inkling2_cuda(g) && !model_inkling2_cuda(r), "(a) %s: the GPU-allowed load runs on CUDA (%d), the GPU-off one "
              "on the CPU (%d)", kind[f], model_inkling2_cuda(g), model_inkling2_cuda(r));
        // G1 (b)
        int n_t = 0, n_bad = 0;
        char bad[160] = "";
        CHECK(model_inkling2_cuda_readback(g, &n_t, &n_bad, bad, sizeof bad) && n_t > 0 && n_bad == 0,
              "(b) %s: %d device tensors read back, %d differ from the host decode%s%s", kind[f], n_t, n_bad,
              *bad ? ", first " : "", bad);
        // G2 (g): the embedding stays on the host, the head goes up
        CHECK(!model_inkling2_cuda_holds(g, "model.embed_tokens.weight") && model_inkling2_cuda_holds(g, "lm_head.weight"),
              "(g) %s: the token embedding stays on the host (%d on the device), the head goes up (%d)", kind[f],
              model_inkling2_cuda_holds(g, "model.embed_tokens.weight"), model_inkling2_cuda_holds(g, "lm_head.weight"));
        // G2 (c): only rows a CUDA instance computed count (a CPU fallback's rows would pass (c) and (d) for nothing)
        const bool on_cuda = model_inkling2_cuda(g);
        const size_t n = (size_t)N_TOK * (size_t)g->n_vocab;
        const void *sp = NULL;
        model_inkling2_parts(g, &sp, NULL);
        memset(&obs, 0, sizeof obs);
        obs.want_used = sp ? ((const ink2_shape *)sp)->n_used : -1;
        ink2_set_sel_observer(obs_fn, NULL);
        const long hc0 = ink2_attn_host_core_calls(), hg0 = ink2_attn_host_glue_calls();
        float *a = rows(g);
        const long hc1 = ink2_attn_host_core_calls(), hg1 = ink2_attn_host_glue_calls();
        ink2_set_sel_observer(NULL, NULL);
        {   // G2b 2b (r): each application's whole attention block on the device, no host q/k/v/bank work for it
            const int n_app_r = sp ? ((const ink2_shape *)sp)->n_app : -1;
            const long nb = model_inkling2_cuda_block_calls(g);
            CHECK(on_cuda && a && nb == n_app_r && hg1 - hg0 == 0, "(r) %s: %ld device attention-block calls for one forward "
                  "of %d applications, the host's block work %ld times (want 0)", kind[f], nb, n_app_r, hg1 - hg0);
        }
        {   // G2b 2a (m): each application's attention core on the device, the host core not run
            const int n_app_m = sp ? ((const ink2_shape *)sp)->n_app : -1;
            size_t kvb = 0;
            const long na = model_inkling2_cuda_attn_calls(g, &kvb);
            CHECK(on_cuda && a && na == n_app_m && hc1 - hc0 == 0 && kvb > 0, "(m) %s: %ld device attention-core calls for one "
                  "forward of %d applications, the host core %ld times (want 0), the K/V rings %zu bytes on the device",
                  kind[f], na, n_app_m, hc1 - hc0, kvb);
        }
        float *b = rows(r);
        // G2b (j): the one-chunk forward above ran each application's expert body as one device call, and each
        // distinct expert of a call is two single products fewer than the per-product path (TEST-ONLY NO_EXP baseline)
        {
            long n_lin = 0, n_exp = 0, b_lin = 0, b_exp = -1;
            model_inkling2_cuda_calls(g, &n_lin, &n_exp);
            const int n_app = sp ? ((const ink2_shape *)sp)->n_app : -1;
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_EXP", "1");
            model_t *gb = load(argv[1 + f], true, false, 64);
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_EXP", "");
            float *ab = gb ? rows(gb) : NULL;
            if (gb) model_inkling2_cuda_calls(gb, &b_lin, &b_exp);
            CHECK(on_cuda && a && n_exp == n_app && ab && b_exp == 0 && b_lin - n_lin == 2 * obs.distinct,
                  "(j) %s: %ld device expert-body calls for one forward of %d applications; single products %ld, the "
                  "per-product path's %ld (%ld body calls): %ld fewer, want 2 x %ld distinct experts", kind[f], n_exp, n_app,
                  n_lin, b_lin, b_exp, b_lin - n_lin, obs.distinct);
            // the observer's own check: one call per application, n_used experts at every position, margins >= 0
            CHECK(obs.calls == n_app && obs.positions == (long)n_app * N_TOK && obs.bad_count == 0 && obs.bad_margin == 0,
                  "(j) %s: the selection observer saw %ld calls, %ld positions, %ld without %d experts, %ld negative margins",
                  kind[f], obs.calls, obs.positions, obs.bad_count, obs.want_used, obs.bad_margin);
            free(ab);
            drop(gb);
        }
        const double rd = a && b ? rel_diff(a, b, n) : 1;
        const size_t nf = a ? n_nonfinite(a, n) : 0;
        CHECK(on_cuda && a && b && nf == 0 && rd <= 1e-4, "(c) %s: CUDA rows within %.2e of the reference rows, want <= 1e-4; %zu "
              "values not finite, want 0", kind[f], rd, nf);
        CHECK(on_cuda && a && b && memcmp(a, b, sizeof(float) * n), "(c) %s: the CUDA rows are not the reference rows byte for byte",
              kind[f]);
        {   // (d) and (e) on each file
            model_t *g8 = load(argv[1 + f], true, false, 8), *g2 = load(argv[1 + f], true, false, 64);
            model_t *gq = load(argv[1 + f], true, true, 64);
            float *x8 = g8 ? rows(g8) : NULL, *x2 = g2 ? rows(g2) : NULL, *xq = gq ? rows(gq) : NULL;
            CHECK(on_cuda && a && nf == 0 && x8 && !memcmp(a, x8, sizeof(float) * n), "(d) %s: the CUDA rows are byte-identical at -b 64 "
                  "and -b 8", kind[f]);
            CHECK(on_cuda && a && nf == 0 && x2 && !memcmp(a, x2, sizeof(float) * n), "(d) %s: the CUDA rows are byte-identical across two "
                  "loads", kind[f]);
            const double qe = xq && b && !n_nonfinite(xq, n) ? rel_diff(xq, b, n) : 0;   // NaN rows are no control
            CHECK(on_cuda && qe >= 10 * rd && qe > 0 && qe < 1e30, "(e) %s: control: the factor left out %.2e from the reference, CUDA "
                  "%.2e, want >= 10x", kind[f], qe, rd);
            free(x8); free(x2); free(xq); drop(g8); drop(g2); drop(gq);
        }
        {   // G2b 2b (s): -b 1, every chunk after the first a continuation (the K/V convolutions read the device
            // history at each step, the sliding window of 8 wraps over the 24 positions): byte-identical to -b 64,
            // within 1e-4 of the reference engine's rows
            model_t *g1 = load(argv[1 + f], true, false, 1);
            float *x1 = g1 ? rows(g1) : NULL;
            const double d1 = x1 && b ? rel_diff(x1, b, n) : 1;
            // (D1d.3b: the file runs with the step off, so this is the block path's own -b 1 and the step is absent)
            CHECK(on_cuda && g1 && model_inkling2_cuda_block_calls(g1) > 0 && model_inkling2_cuda_step_calls(g1) == -1 && x1 &&
                  a && !memcmp(a, x1, sizeof(float) * n) &&
                  d1 <= 1e-4, "(s) %s: at -b 1 (the history read at every step) the device block's rows equal -b 64's byte "
                  "for byte, %.2e from the reference, want <= 1e-4", kind[f], d1);
            free(x1); drop(g1);
        }
        {   // (v) the CPU route's decode fusion (RUNNER_INK2_DECODE_FUSE, T = 1: the fused projections, the fused expert
            // body, the fused attention branch) never takes a device view's work: at -b 1 (every chunk T = 1), on the
            // block path and on 2a's (test-only NO_BLOCK), with the fusion on and off: one device call per application
            // and position, no host product over a device view, no host core, and the same rows byte for byte
            const int n_app_v = sp ? ((const ink2_shape *)sp)->n_app : -1;
            const long want = (long)n_app_v * N_TOK;
            const char *fe = getenv("RUNNER_INK2_DECODE_FUSE");   // the run's own setting, restored after (v)
            char fu_run[8] = "";
            if (fe) snprintf(fu_run, sizeof fu_run, "%s", fe);
            for (int path = 0; path < 2; path++) {
                float *xv[2] = { NULL, NULL };
                for (int fu = 0; fu < 2; fu++) {
                    plat_setenv("RUNNER_INK2_DECODE_FUSE", fu ? "1" : "0");
                    plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_BLOCK", path ? "1" : "");
                    model_t *gv = load(argv[1 + f], true, false, 1);
                    plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_BLOCK", "");
                    const long hp0 = ink2_host_dev_products(), hc0v = ink2_attn_host_core_calls();
                    xv[fu] = gv ? rows(gv) : NULL;
                    const long hp = ink2_host_dev_products() - hp0, hcv = ink2_attn_host_core_calls() - hc0v;
                    plat_setenv("RUNNER_INK2_DECODE_FUSE", fu_run);
                    long nl = 0, ne = 0;
                    size_t kvb = 0;
                    if (gv) model_inkling2_cuda_calls(gv, &nl, &ne);
                    const long nattn = gv ? (path ? model_inkling2_cuda_attn_calls(gv, &kvb) : model_inkling2_cuda_block_calls(gv)) : -1;
                    CHECK(on_cuda && gv && model_inkling2_cuda(gv) && xv[fu] && nattn == want && ne == want && hp == 0 && hcv == 0,
                          "(v) %s, %s, fusion %s, -b 1: %ld device %s calls and %ld expert-body calls (want %ld each), %ld host "
                          "products over device views and %ld host cores (want 0)", kind[f], path ? "2a's path" : "the block path",
                          fu ? "on" : "off", nattn, path ? "attention-core" : "attention-block", ne, want, hp, hcv);
                    drop(gv);
                }
                const double dv = xv[1] && b ? rel_diff(xv[1], b, n) : 1;
                CHECK(xv[0] && xv[1] && !memcmp(xv[0], xv[1], sizeof(float) * n) && dv <= 1e-4, "(v) %s, %s: the rows with the "
                      "fusion on equal its rows with it off byte for byte, %.2e from the reference, want <= 1e-4", kind[f],
                      path ? "2a's path" : "the block path", dv);
                free(xv[0]); free(xv[1]);
            }
        }
        {   // (w) the default chunk (256 since the CPU route's R4.48.20) on CUDA, at -c 384 over 280 tokens (a chunk
            // boundary inside: 256 + 24): -b 0 resolves to 256; the rows at -b 256, 64 and 8 byte-identical and within
            // 1e-4 of the reference engine's; the chunk boundaries live (a test-only bump at each chunk's first position
            // past 0 moves -b 256's rows away from -b 64's); every sliding K/V ring window - 1 + 256 rows (a full one
            // -c); the products' output buffer T = 256 rows of the widest product but the head and one head row, and a
            // keep-all forward's head (260 rows, T = 256) leaves it at that size (its columns in groups)
            enum { NL = 280, CL = 384 };
            int32_t *lp = malloc(sizeof(int32_t) * NL);
            for (int i = 0; lp && i < NL; i++) lp[i] = (int32_t)((i * 37 + 11) % 256);
            const size_t nl = (size_t)NL * (size_t)g->n_vocab;
            ctx_len = CL;
            model_t *w0 = load(argv[1 + f], true, false, 0), *w64 = load(argv[1 + f], true, false, 64);
            model_t *w8 = load(argv[1 + f], true, false, 8), *wr = load(argv[1 + f], false, false, 0);
            ctx_len = 0;
            const void *wsp = NULL;
            if (w0) model_inkling2_parts(w0, &wsp, NULL);
            const ink2_shape *ws = wsp;
            const size_t y0 = model_inkling2_cuda_lin_out_bytes(w0);
            float *l0 = w0 && lp ? rows_n(w0, lp, NL) : NULL, *l64 = w64 && lp ? rows_n(w64, lp, NL) : NULL;
            float *l8 = w8 && lp ? rows_n(w8, lp, NL) : NULL, *lr = wr && lp ? rows_n(wr, lp, NL) : NULL;
            const size_t y1 = model_inkling2_cuda_lin_out_bytes(w0);
            const double dl = l0 && lr ? rel_diff(l0, lr, nl) : 1;
            const size_t nfl = l0 ? n_nonfinite(l0, nl) : 0;
            CHECK(w0 && w0->n_batch == 256 && model_inkling2_cuda(w0) && l0 && l64 && l8 && lr && nfl == 0 &&
                  !memcmp(l0, l64, sizeof(float) * nl) && !memcmp(l0, l8, sizeof(float) * nl) && dl <= 1e-4,
                  "(w) %s, %d tokens at -c %d: -b 0 is -b %d (want 256); the CUDA rows at -b 256, 64 and 8 byte-identical, "
                  "%.2e from the reference, want <= 1e-4; %zu not finite", kind[f], NL, CL, w0 ? w0->n_batch : -1, dl, nfl);
            // the control: the bump at each chunk's first position past 0 (256 at -b 256; 64, 128, ... at -b 64)
            ink2_set_test_chunk_bump(1e-2f);
            ctx_len = CL;
            model_t *c0 = load(argv[1 + f], true, false, 0), *c64 = load(argv[1 + f], true, false, 64);
            ctx_len = 0;
            float *k0 = c0 && lp ? rows_n(c0, lp, NL) : NULL, *k64 = c64 && lp ? rows_n(c64, lp, NL) : NULL;
            ink2_set_test_chunk_bump(0.0f);
            CHECK(k0 && k64 && memcmp(k0, k64, sizeof(float) * nl), "(w) %s: control: a bump at each chunk's start moves "
                  "-b 256's rows away from -b 64's (the boundaries are live)", kind[f]);
            // the sliding rings: window - 1 + 256 rows; a full layer's -c; plus each layer's two histories (conv_k - 1).
            // R4.48.8.5: the want is the slot layout's own rule (model_inkling2_dev_slot_alloc_bytes: full rings alone,
            // the sliding ones packed at 256-byte offsets per side, histories alone; the bytes asked of the driver),
            // not a sum re-derived here: a sum of unpadded rings went stale when the sliding rings were packed
            size_t kvb = 0;
            const size_t want_kv = ws ? (size_t)model_inkling2_dev_slot_alloc_bytes(ws, CL, 256, INK2_KV_F32, true,
                                                                                    ws->conv_k - 1, false) : 0;
            if (w0) model_inkling2_cuda_attn_calls(w0, &kvb);
            CHECK(ws && kvb == want_kv && want_kv > 0, "(w) %s: the device K/V rings and histories at -b 256: %zu bytes, want "
                  "%zu (each sliding ring window %d - 1 + 256 rows)", kind[f], kvb, want_kv, ws ? ws->window : -1);
            // the output buffer: 256 rows of the tiny file's widest product but the head (one expert's gate_up, 2 x ff
            // = 128) beside one head row (260): 256 x 128 floats; the keep-all head over 256 positions did not grow it
            const size_t want_y = ws ? sizeof(float) * (256 * (size_t)(2 * ws->ff) > (size_t)ws->vocab_used
                                                            ? 256 * (size_t)(2 * ws->ff) : (size_t)ws->vocab_used) : 0;
            CHECK(ws && y0 == want_y && y1 == y0, "(w) %s: the products' output buffer at -b 256 %zu bytes (want %zu: T rows "
                  "of the widest product but the head, at least one head row; T x the head's %d rows would be %zu), %zu "
                  "after a keep-all forward (want unchanged)", kind[f], y0, want_y, ws ? ws->vocab_used : -1,
                  ws ? sizeof(float) * 256 * (size_t)ws->vocab_used : 0, y1);
            free(l0); free(l64); free(l8); free(lr); free(k0); free(k64); free(lp);
            drop(w0); drop(w64); drop(w8); drop(wr); drop(c0); drop(c64);
        }
        free(a); free(b); drop(g); drop(r);
    }
    // G2 (g): the F16 file (its projections stay on the host), and --cpu-moe on the BF16 file (its stacks stay)
    for (int k = 0; k < 2; k++) {
        const char *path = k ? argv[2] : argv[4], *what = k ? "BF16 --cpu-moe" : "F16";
        const char *stack = "model.layers.0.mlp.experts.gate_up_proj", *proj = "model.layers.0.self_attn.q_proj.linear.weight";
        cpu_moe = k == 1;
        model_t *g = load(path, true, false, 64);
        cpu_moe = false;
        model_t *r = load(path, false, false, 64);
        if (!g || !r) { CHECK(0, "(g) %s: the file loads on the GPU and on the reference route", what); drop(g); drop(r); continue; }
        const size_t n = (size_t)N_TOK * (size_t)g->n_vocab;
        float *a = rows(g), *b = rows(r);
        const double rd = a && b ? rel_diff(a, b, n) : 1;
        const size_t nf = a ? n_nonfinite(a, n) : 0;
        const bool held = k ? model_inkling2_cuda_holds(g, stack) : model_inkling2_cuda_holds(g, proj);
        CHECK(model_inkling2_cuda(g) && !held && a && b && nf == 0 && rd <= 1e-4,
              "(g) %s: on CUDA (%d) with %s on the host (%d on the device); rows %s, within %.2e of the reference, want "
              "<= 1e-4; %zu not finite", what, model_inkling2_cuda(g), k ? "the expert stacks" : "the F16 projections",
              held, a ? "given" : "refused", rd, nf);
        if (k == 1) {   // G2b (l): --cpu-moe runs no device expert body
            long n_exp = -1;
            model_inkling2_cuda_calls(g, NULL, &n_exp);
            CHECK(a && n_exp == 0, "(l) --cpu-moe: %ld device expert-body calls, want 0", n_exp);
        }
        free(a); free(b); drop(g); drop(r);
    }
    // G2 (f), on the BF16 file: a bind that succeeds first, so the process's device hook is set, then partial uploads
    {
        model_t *ok = load(argv[2], true, false, 64), *cpu = load_route(argv[2], false, false, 64, "");
        int n_t = 0, n_bad = 0;
        const bool bound = ok && model_inkling2_cuda(ok) && model_inkling2_cuda_readback(ok, &n_t, &n_bad, NULL, 0) && n_t > 1;
        float *want = cpu ? rows(cpu) : NULL;
        CHECK(bound && want, "(f) a first bind succeeds in this process (%d device tensors) and the fast CPU route gives rows", n_t);
        const int at[4] = { 0, 1, n_t / 2, n_t - 1 };
        for (int k = 0; bound && want && k < 4; k++) {
            char v[32];
            snprintf(v, sizeof v, "%d", at[k]);
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_PUT_FAIL", v);
            model_t *pf = load(argv[2], true, false, 64);
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_PUT_FAIL", "");
            const size_t n = pf ? (size_t)N_TOK * (size_t)pf->n_vocab : 0;
            float *got = pf ? rows(pf) : NULL;
            const size_t bad = got ? n_nonfinite(got, n) : 0;
            const bool same = got && !memcmp(got, want, sizeof(float) * n);
            CHECK(pf && !model_inkling2_cuda(pf) && (!got || (bad == 0 && same)),
                  "(f) the put of tensor %d of %d fails: CPU fallback (%d), rows %s, %zu not finite, %s the fast CPU rows",
                  at[k], n_t, pf ? !model_inkling2_cuda(pf) : -1, got ? "given" : "refused", bad, same ? "equal to" : "not");
            free(got);
            drop(pf);
        }
        free(want);
        drop(ok);
        drop(cpu);
    }
    // G2 (h), on the BF16 file: the first device product fails; that forward and the next refuse. (Since D1a the
    // message gates' products run inside the device message step, so a forward of the tiny file makes one product
    // through the product hook, the head's: the injection takes the first; (y) injects a failed message step.)
    {
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_LIN_FAIL", "0");
        model_t *g = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_LIN_FAIL", "");
        const bool on = g && model_inkling2_cuda(g);
        // the thread's pool binding before the forward (ink2_set_tpool returns the one it replaces)
        struct tpool *tp0 = ink2_set_tpool(NULL);
        ink2_set_tpool(tp0);
        const float *first = on ? model_inkling2_forward(g, PROMPT, N_TOK, 0, true, true) : NULL;
        struct tpool *tp1 = ink2_set_tpool(tp0);
        const float *again = on ? model_inkling2_forward(g, PROMPT, 1, 0, true, true) : NULL;
        CHECK(on && !first && !again, "(h) a failed device product: on CUDA (%d), that forward %s, the next %s", on,
              first ? "gave rows" : "refused", again ? "gave rows" : "refused");
        // the rebase onto 317a128c: the forward that fails on the device gives the thread back its pool binding, as
        // every other return of the forward does (left bound, the thread kept this instance's pool past its life)
        CHECK(on && tp1 == tp0, "(h) after the forward that failed on the device, the thread's pool binding is the one "
              "it had before (%s)", tp1 == tp0 ? "restored" : "LEFT BOUND to the instance's pool");
        drop(g);
        // the same inside the expert body (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_EXP_FAIL=k: the k-th body call fails)
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_EXP_FAIL", "2");
        g = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_EXP_FAIL", "");
        long ne = 0;
        const bool on2 = g && model_inkling2_cuda(g);
        const float *f2 = on2 ? model_inkling2_forward(g, PROMPT, N_TOK, 0, true, true) : NULL;
        const float *a2 = on2 ? model_inkling2_forward(g, PROMPT, 1, 0, true, true) : NULL;
        if (g) model_inkling2_cuda_calls(g, NULL, &ne);
        CHECK(on2 && ne >= 3 && !f2 && !a2, "(h) a failed device expert body (call %ld reached): that forward %s, the next %s",
              ne, f2 ? "gave rows" : "refused", a2 ? "gave rows" : "refused");
        drop(g);
    }
    // G2 (i): each device kernel through gpu.h, against float64 sums over dequant_row's decode
    {
        CHECK(ggml_type_size(T_Q8_0) == 34 && ggml_block_size(T_Q8_0) == 32 && ggml_type_size(T_NVFP4) == 36 &&
              ggml_block_size(T_NVFP4) == 64 && ggml_type_size(T_IQ3_XXS) == 98 && ggml_block_size(T_IQ3_XXS) == 256,
              "(i) the block layouts written here: Q8_0 34 bytes a 32-value block, NVFP4 36 a 64, IQ3_XXS 98 a 256");
        enum { NI = 512, NR = 40, R0 = 5, NO = 24, NT = 3 };   // 24 rows: several blocks of every launch shape
        const struct { int type; const char *name; float scale; } ty[] = {
            { T_F32, "F32", 1.0f }, { T_BF16, "BF16", 1.0f }, { T_Q8_0, "Q8_0", 1.0f }, { T_NVFP4, "NVFP4", 1.0f },
            { T_NVFP4, "NVFP4 factor 0.75", 0.75f }, { T_IQ3_XXS, "IQ3_XXS", 1.0f },
            // R4.48.39 stage 2: the K rungs as dense products (qs_fill's rows: sane scales and its boundary blocks)
            { T_Q4_K, "Q4_K", 1.0f }, { T_Q5_K, "Q5_K", 1.0f }, { T_Q6_K, "Q6_K", 1.0f },
            // R4.48.39 stage 2, experts (1): IQ3_S, its decode body k_mv_iq3_s (the expert stacks' per-column reference)
            { T_IQ3_S, "IQ3_S", 1.0f },
            // R4.48.39 stage 2, experts (2): IQ4_NL, its decode body k_mv_iq4_nl
            { T_IQ4_NL, "IQ4_NL", 1.0f },
            // R4.48.39 stage 2, experts (3): IQ4_XS, the house's GEMV k_gemv_iq4_xs (qs_fill's rows)
            { T_IQ4_XS, "IQ4_XS", 1.0f },
            // R4.48.39 stage 2, experts (5): Q5_0, its decode body k_mv_q5_0 (the stacks' per-column reference)
            { T_Q5_0, "Q5_0", 1.0f },
        };
        uint32_t seed = 12345u;
#define RND() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        float x[NT * NI];
        for (int i = 0; i < NT * NI; i++) x[i] = (float)((int)(RND() % 2001u) - 1000) / 1000.0f;
        gpu_ink2 *h = gpu_ink2_bind();
        CHECK(h && !gpu_ink2_runs(h, T_F16), "(i) a handle binds, and its products take no F16 (the F16 file's premise)");
        // R4.48.39 stage 2, experts (4) and (5), red first: a Q4_K stack (k_mvseg_q4_K) and a Q5_0 stack (k_mvseg_q5_0)
        // run on the device now, unscaled only: no kernel of either type takes factors, so a scaled stack stays on the
        // host (the placement's dev_wanted asks gpu_ink2_seg_scaled). The other K rungs stay dense products only
        CHECK(h && gpu_ink2_runs(h, T_Q4_K) && gpu_ink2_seg_runs(h, T_Q4_K) && !gpu_ink2_seg_scaled(h, T_Q4_K) &&
              gpu_ink2_seg_runs(h, T_Q8_0),
              "(i) Q4_K runs as a dense product (%d) and as an expert stack (%d), not a scaled one (%d); a Q8_0 stack "
              "does (%d)", h ? gpu_ink2_runs(h, T_Q4_K) : -1, h ? gpu_ink2_seg_runs(h, T_Q4_K) : -1,
              h ? gpu_ink2_seg_scaled(h, T_Q4_K) : -1, h ? gpu_ink2_seg_runs(h, T_Q8_0) : -1);
        CHECK(h && gpu_ink2_runs(h, T_Q5_0) && gpu_ink2_seg_runs(h, T_Q5_0) && !gpu_ink2_seg_scaled(h, T_Q5_0),
              "(i) Q5_0 runs as a product (%d) and as an expert stack (%d), not a scaled one (%d)",
              h ? gpu_ink2_runs(h, T_Q5_0) : -1, h ? gpu_ink2_seg_runs(h, T_Q5_0) : -1,
              h ? gpu_ink2_seg_scaled(h, T_Q5_0) : -1);
        CHECK(h && gpu_ink2_runs(h, T_Q5_K) && !gpu_ink2_seg_runs(h, T_Q5_K),
              "(i) Q5_K runs as a dense product (%d) and not as an expert stack (%d)", h ? gpu_ink2_runs(h, T_Q5_K) : -1,
              h ? gpu_ink2_seg_runs(h, T_Q5_K) : -1);
        CHECK(h && gpu_ink2_runs(h, T_Q6_K) && !gpu_ink2_seg_runs(h, T_Q6_K),
              "(i) Q6_K runs as a dense product (%d) and not as an expert stack (%d)", h ? gpu_ink2_runs(h, T_Q6_K) : -1,
              h ? gpu_ink2_seg_runs(h, T_Q6_K) : -1);
        for (size_t k = 0; h && k < sizeof ty / sizeof *ty; k++) {
            const int type = ty[k].type;
            const size_t rb = (size_t)NI / (size_t)ggml_block_size(type) * ggml_type_size(type);
            unsigned char *w = calloc(NR, rb);
            for (int r = 0; w && r < NR; r++) {
                unsigned char *row = w + (size_t)r * rb;
                for (size_t b = 0; b < rb; b++) row[b] = (unsigned char)RND();
                if (type == T_F32 || type == T_BF16)
                    for (int i = 0; i < NI; i++) {
                        const float v = (float)((int)(RND() % 2001u) - 1000) / 4000.0f;
                        uint32_t u;
                        memcpy(&u, &v, sizeof u);
                        if (type == T_F32) memcpy(row + 4 * (size_t)i, &u, 4);
                        else { const uint16_t hb = (uint16_t)(u >> 16); memcpy(row + 2 * (size_t)i, &hb, 2); }
                    }
                else if (type == T_Q8_0)
                    for (size_t b = 0; b < rb; b += 34) { row[b] = 0x1f; row[b + 1] = 0x21; }   // d = f16 0x211f (0.01)
                else if (type == T_NVFP4)
                    for (size_t b = 0; b < rb; b += 36) memset(row + b, 0x30, 4);   // each sub-block's UE4M3 scale 0.5
                else if (type == T_IQ3_XXS || type == T_IQ3_S || type == T_IQ4_NL || type == T_Q5_0)   // d = 0.01 at each block's start
                    for (size_t b = 0; b < rb; b += ggml_type_size(type)) { row[b] = 0x1f; row[b + 1] = 0x21; }
            }
            if (w && (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K || type == T_IQ4_XS)) qs_fill(type, w, NR, rb, &seed);
            double ref[NT * NO], top = 0;
            float dq[NI], y[NT * NO];
            for (int o = 0; w && o < NO; o++) {
                dequant_row(type, w + (size_t)(R0 + o) * rb, dq, NI);
                for (int t = 0; t < NT; t++) {
                    double s = 0;
                    for (int i = 0; i < NI; i++) s += (double)dq[i] * x[t * NI + i];
                    ref[t * NO + o] = s * ty[k].scale;
                    if (fabs(ref[t * NO + o]) > top) top = fabs(ref[t * NO + o]);
                }
            }
            const int idx = w ? gpu_ink2_put(h, w, (size_t)NR * rb, NULL, 0) : -1;
            const bool ran = idx >= 0 && gpu_ink2_runs(h, type) &&
                             gpu_ink2_lin(h, idx, type, rb, R0, NO, NI, NT, x, y, ty[k].scale);
            double d = 0;
            for (int i = 0; ran && i < NT * NO; i++)
                if (fabs(y[i] - ref[i]) > d) d = fabs(y[i] - ref[i]);
            const size_t nf = ran ? n_nonfinite(y, NT * NO) : 0;
            const double rel = top > 0 ? d / top : d;
            CHECK(ran && nf == 0 && top > 0 && rel <= 1e-4, "(i) %s: the device product of rows %d..%d over %d columns %s, within "
                  "%.2e of the float64 sums (largest %.3g), want <= 1e-4; %zu not finite", ty[k].name, R0, R0 + NO - 1, NT,
                  ran ? "ran" : "failed", rel, top, nf);
            free(w);
        }
#undef RND
        gpu_ink2_free(h);
    }
    // (q): LoRA on the CUDA route, against the CPU fast route with the same adapter
    {
        // An active non-zero adapter keeps 2a's path (RUNNER_INKLING2_CUDA_TEST_NO_BLOCK=1), while a scale-0
        // adapter bypasses the adapter callback so it runs the full default device-block path identically to an
        // unadapted load. Check byte-for-byte scale-0 identity on BOTH routes.
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_BLOCK", "1");
        model_t *gb = load(argv[2], true, false, 64);
        model_t *g0_nb = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_BLOCK", "");
        model_t *gd = load(argv[2], true, false, 64);
        model_t *gl = load(argv[2], true, false, 64);
        model_t *g0 = load(argv[2], true, false, 64), *cl = load_route(argv[2], false, false, 64, "");
        const bool l1 = gl && model_lora_load(gl, argv[5], 1.0f);
        const bool l0 = g0 && model_lora_load(g0, argv[5], 0.0f);
        const bool l0_nb = g0_nb && model_lora_load(g0_nb, argv[5], 0.0f);
        const bool lc = cl && model_lora_load(cl, argv[5], 1.0f);
        const bool on = gb && gd && gl && g0 && g0_nb &&
                        model_inkling2_cuda(gb) && model_inkling2_cuda(gd) &&
                        model_inkling2_cuda(gl) && model_inkling2_cuda(g0) && model_inkling2_cuda(g0_nb);
        const size_t n = gb ? (size_t)N_TOK * (size_t)gb->n_vocab : 0;
        float *rb = on ? rows(gb) : NULL, *rd = on ? rows(gd) : NULL;
        float *rl = on && l1 ? rows(gl) : NULL, *r0 = on && l0 ? rows(g0) : NULL;
        float *r0_nb = on && l0_nb ? rows(g0_nb) : NULL;
        float *rc = lc ? rows(cl) : NULL;
        const double dq = rl && rc ? rel_diff(rl, rc, n) : 1, mv = rl && rb ? rel_diff(rl, rb, n) : 0;
        const size_t nf = rl ? n_nonfinite(rl, n) : 0;
        CHECK(on && l1 && lc && rl && rc && nf == 0 && dq <= 1e-4, "(q) the adapter on CUDA (loaded %d, CPU %d): rows within "
              "%.2e of the CPU fast route's with the same adapter, want <= 1e-4; %zu not finite", l1, lc, dq, nf);
        CHECK(rl && rb && mv >= 10 * dq && mv > 0 && mv < 1e30, "(q) the adapter moves the CUDA rows %.2e, want >= 10x %.2e", mv, dq);
        CHECK(r0 && rd && r0_nb && rb && !memcmp(r0, rd, sizeof(float) * n) && !memcmp(r0_nb, rb, sizeof(float) * n),
              "(q) the adapter at scale 0 (loaded %d/%d): the CUDA rows equal the base CUDA rows byte for byte on default and non-block routes",
              l0, l0_nb);
        free(rb); free(rd); free(rl); free(r0); free(r0_nb); free(rc);
        drop(gb); drop(gd); drop(gl); drop(g0); drop(g0_nb); drop(cl);
    }
    // G2b (k): gpu_ink2_experts against float64 on the host, SwiGLU's boundary inputs reached through one-hot x
    {
        // the real model's widths (H 2304, F 1152: every kernel runs more than one block in x), a fifth expert no
        // position chooses (n = 0), and gate rows unlike their up rows (independent random codes; the scale class
        // cycles by 7, which F does not divide), so a kernel that swaps or mixes up gate and up cannot pass
        enum { KH = 2304, KF = 1152, KE = 5, KT = 6 };
        const size_t rb13 = (size_t)KH / 64 * 36, rb2 = (size_t)KF / 64 * 36;
        const float s13[KE] = { 1e-3f, 1.0f, 10.0f, 0.05f, 1.0f }, s2[KE] = { 1.0f, 0.5f, 2.0f, 1.0f, 1.0f };
        const float gcap = 4.0f, ucap = 8.0f;
        unsigned char *w13 = calloc((size_t)KE * 2 * KF, rb13), *w2 = calloc((size_t)KE * KH, rb2);
        uint32_t seed = 777u;
#define RND() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (int r = 0; w13 && r < KE * 2 * KF; r++) {   // gate_up: all 16 codes at random, the scales' extremes
            unsigned char *row = w13 + (size_t)r * rb13;
            const int cls = r % 7;
            const unsigned char sc = cls == 0 ? 0x7e : cls == 1 ? 0x01 : 0x38;   // 448, the smallest, 1.0
            for (size_t b = 0; b < rb13; b += 36) {
                memset(row + b, sc, 4);
                for (int j = 0; j < 32; j++) row[b + 4 + j] = cls == 2 ? 0 : (unsigned char)RND();   // class 2: zero block
            }
        }
        for (int r = 0; w2 && r < KE * KH; r++) {   // down: scale 1.0, codes from the generator
            unsigned char *row = w2 + (size_t)r * rb2;
            for (size_t b = 0; b < rb2; b += 36) {
                memset(row + b, 0x38, 4);
                for (int j = 0; j < 32; j++) row[b + 4 + j] = (unsigned char)RND();
            }
        }
#undef RND
        static float x[KT * KH], out[KT * KH];
        float wt[KT * KE];
        unsigned char ch[KT * KE];
        memset(x, 0, sizeof x); memset(wt, 0, sizeof wt); memset(ch, 0, sizeof ch);
        for (int t = 0; t < KT; t++) {
            x[t * KH + (7 * t + 1) % KH] = 1.0f;   // one-hot: each gate value is one decoded weight times the factor
            for (int j = 0; j < 2; j++) {
                const int e = (t + j) % 4;   // experts 0..3; expert 4 has no positions
                ch[t * KE + e] = 1;
                wt[t * KE + e] = 0.25f + 0.1f * (float)e;
            }
        }
        // the reference, float64 over dequant_row's decode, experts in ascending index
        static double ref[KT * KH], act[KF];
        static float row[KH], gu[2 * KF];
        memset(ref, 0, sizeof ref);
        for (int t = 0; w13 && w2 && t < KT; t++)
            for (int e = 0; e < KE; e++) {
                if (!ch[t * KE + e]) continue;
                for (int r = 0; r < 2 * KF; r++) {
                    dequant_row(T_NVFP4, w13 + ((size_t)e * 2 * KF + r) * rb13, row, KH);
                    double s = 0;
                    for (int i = 0; i < KH; i++) s += (double)row[i] * x[t * KH + i];
                    gu[r] = (float)(s * s13[e]);
                }
                for (int j = 0; j < KF; j++) {
                    const double g = gu[j], u = gu[KF + j];
                    act[j] = tanh(g / gcap) * gcap * (1.0 / (1.0 + exp(-g))) * tanh(u / ucap) * ucap;
                }
                for (int o = 0; o < KH; o++) {
                    dequant_row(T_NVFP4, w2 + ((size_t)e * KH + o) * rb2, row, KF);
                    double s = 0;
                    for (int j = 0; j < KF; j++) s += (double)row[j] * act[j];
                    ref[t * KH + o] += wt[t * KE + e] * s * s2[e];
                }
            }
        gpu_ink2 *h = gpu_ink2_bind();
        const int i13 = h && w13 ? gpu_ink2_put(h, w13, (size_t)KE * 2 * KF * rb13, s13, KE) : -1;
        const int i2 = h && w2 ? gpu_ink2_put(h, w2, (size_t)KE * KH * rb2, s2, KE) : -1;
        const bool ran = i13 >= 0 && i2 >= 0 && gpu_ink2_experts_ok(h) &&
                         gpu_ink2_experts(h, i13, i2, T_NVFP4, T_NVFP4, rb13, rb2, KH, KF, KE, KT, x, ch, wt, s13, s2,
                                          gcap, ucap, out);
        double worst = 0, least_top = 1e30;
        size_t nf = 0;
        for (int t = 0; ran && t < KT; t++) {
            double top = 0, d = 0;
            for (int o = 0; o < KH; o++) {
                if (fabs(ref[t * KH + o]) > top) top = fabs(ref[t * KH + o]);
                if (fabs(out[t * KH + o] - ref[t * KH + o]) > d) d = fabs(out[t * KH + o] - ref[t * KH + o]);
            }
            const double rel = top > 0 ? d / top : 1e30;
            if (rel > worst) worst = rel;
            if (top < least_top) least_top = top;
        }
        if (ran) nf = n_nonfinite(out, KT * KH);
        CHECK(ran && nf == 0 && worst <= 1e-4 && least_top > 1e-6, "(k) the device expert body %s (kernels in the module: %d), "
              "within %.2e of the float64 sums at its worst position, want <= 1e-4; the smallest position's largest "
              "reference value %.3g, want > 1e-6; %zu not finite", ran ? "ran" : "did not run", gpu_ink2_experts_ok(h), worst,
              least_top, nf);
        // the scatter's uniqueness guard (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_DUP_IDX=1 repeats a position in one list)
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_DUP_IDX", "1");
        const bool dup_ran = i13 >= 0 && i2 >= 0 &&
                             gpu_ink2_experts(h, i13, i2, T_NVFP4, T_NVFP4, rb13, rb2, KH, KF, KE, KT, x, ch, wt, s13, s2,
                                              gcap, ucap, out);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_DUP_IDX", "");
        CHECK(i13 >= 0 && !dup_ran, "(k) a launch's position list with a repeat: the call %s", dup_ran ? "RAN" : "refused");
        gpu_ink2_free(h);
        free(w13); free(w2);
    }
    // R4.48.39 stage 2, experts (1): a SCALED IQ3_XXS stack (a per-expert .scale on both stacks, as a re-rounded
    // community file's) on the device's expert body against float64 sums over dequant_row's decode, each product's
    // factor after its dot as the host route applies it. Dense random x. T = 1 (a decode step: one column an expert)
    // and T = 6 (a prompt: experts of up to 6 columns, which must not take the unscaled IQ3_XXS tile). IQ3_S the same
    // R4.48.39 stage 2, experts (4) and (5): Q4_K and Q5_0 stacks the same, UNSCALED (no factors given: none of their
    // kernels takes one), against the same float64 sums with factors of 1, and the same prompt-against-decode guard;
    // given factors, the device refuses them (such a stack stays on the host)
    static const struct { int type; bool scaled; } sq_types[] = { { T_IQ3_XXS, true }, { T_IQ3_S, true },
                                                                   { T_IQ4_NL, true }, { T_IQ4_XS, true },
                                                                   { T_Q4_K, false }, { T_Q5_0, false } };
    for (size_t sq = 0; sq < sizeof sq_types / sizeof *sq_types; sq++) {
        const int sty = sq_types[sq].type;
        const bool scaled = sq_types[sq].scaled;
        const size_t sbs = (size_t)ggml_type_size(sty);
        enum { SH = 512, SF = 256, SE = 5, STM = 6 };
        const size_t bv = (size_t)ggml_block_size(sty), rb13 = (size_t)SH / bv * sbs, rb2 = (size_t)SF / bv * sbs;
        unsigned char *w13 = malloc((size_t)SE * 2 * SF * rb13), *w2 = malloc((size_t)SE * SH * rb2);
        const float gcap = 4.0f, ucap = 8.0f;
        float s13v[SE], s2v[SE];
        for (int e = 0; e < SE; e++) {
            s13v[e] = scaled ? 0.5f + 0.25f * (float)e : 1.0f;
            s2v[e] = scaled ? 1.5f - 0.2f * (float)e : 1.0f;
        }
        const float *s13 = scaled ? s13v : NULL, *s2 = scaled ? s2v : NULL;   // the factors the device is given
        uint32_t seed = 3913u + 17u * (uint32_t)sq;
#define RND() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (int st = 0; w13 && w2 && st < 2; st++) {   // random codes, signs and scales; d a normal f16 near 0.01
            unsigned char *w = st ? w2 : w13;
            const size_t rows = st ? (size_t)SE * SH : (size_t)SE * 2 * SF, rb = st ? rb2 : rb13;
            for (size_t i = 0; i < rows * rb; i++) w[i] = (unsigned char)RND();
            for (size_t r = 0; r < rows; r++)
                for (size_t b = 0; b < rb; b += sbs) {
                    w[r * rb + b] = (unsigned char)RND(); w[r * rb + b + 1] = (unsigned char)(0x1c + RND() % 8);
                    if (sty == T_Q4_K) { w[r * rb + b + 2] = (unsigned char)RND(); w[r * rb + b + 3] = (unsigned char)(0x1c + RND() % 8); }
                }
        }
        static float x[STM * SH], out[STM * SH], row[SH], gu[2 * SF];
        static double ref[STM * SH], act[SF];
        for (int i = 0; i < STM * SH; i++) x[i] = (float)((int)(RND() % 2001u) - 1000) / 1000.0f;
#undef RND
        gpu_ink2 *h = gpu_ink2_bind();
        const int i13 = h && w13 ? gpu_ink2_put(h, w13, (size_t)SE * 2 * SF * rb13, s13, s13 ? SE : 0) : -1;
        const int i2 = h && w2 ? gpu_ink2_put(h, w2, (size_t)SE * SH * rb2, s2, s2 ? SE : 0) : -1;
        static const int Tk[] = { 1, STM };
        for (size_t k = 0; k < sizeof Tk / sizeof *Tk; k++) {
            const int T = Tk[k];
            float wt[STM * SE];
            unsigned char ch[STM * SE];
            memset(wt, 0, sizeof wt); memset(ch, 0, sizeof ch);
            for (int t = 0; t < T; t++)   // experts 0 and 1 at every position (6 columns each at T = 6), one more rotating
                for (int j = 0; j < 3; j++) {
                    const int e = j < 2 ? j : 2 + t % 3;
                    ch[t * SE + e] = 1;
                    wt[t * SE + e] = 0.2f + 0.1f * (float)j;
                }
            memset(ref, 0, sizeof ref);
            for (int t = 0; w13 && w2 && t < T; t++)
                for (int e = 0; e < SE; e++) {
                    if (!ch[t * SE + e]) continue;
                    for (int r = 0; r < 2 * SF; r++) {
                        dequant_row(sty, w13 + ((size_t)e * 2 * SF + r) * rb13, row, SH);
                        double s = 0;
                        for (int i = 0; i < SH; i++) s += (double)row[i] * x[t * SH + i];
                        gu[r] = (float)(s * s13v[e]);
                    }
                    for (int j = 0; j < SF; j++) {
                        const double g = gu[j], u = gu[SF + j];
                        act[j] = tanh(g / gcap) * gcap * (1.0 / (1.0 + exp(-g))) * tanh(u / ucap) * ucap;
                    }
                    for (int o = 0; o < SH; o++) {
                        dequant_row(sty, w2 + ((size_t)e * SH + o) * rb2, row, SF);
                        double s = 0;
                        for (int j = 0; j < SF; j++) s += (double)row[j] * act[j];
                        ref[t * SH + o] += wt[t * SE + e] * s * s2v[e];
                    }
                }
            const bool ran = i13 >= 0 && i2 >= 0 && gpu_ink2_experts_ok(h) &&
                             gpu_ink2_experts(h, i13, i2, sty, sty, rb13, rb2, SH, SF, SE, T, x, ch, wt, s13,
                                              s2, gcap, ucap, out);
            double worst = 0;
            for (int t = 0; ran && t < T; t++) {
                double top = 0, d = 0;
                for (int o = 0; o < SH; o++) {
                    if (fabs(ref[t * SH + o]) > top) top = fabs(ref[t * SH + o]);
                    if (fabs(out[t * SH + o] - ref[t * SH + o]) > d) d = fabs(out[t * SH + o] - ref[t * SH + o]);
                }
                const double rel = top > 0 ? d / top : 1e30;
                if (rel > worst) worst = rel;
            }
            CHECK(ran && n_nonfinite(out, T * SH) == 0 && worst <= 1e-4, "(k) a %s %s expert stack on the "
                  "device at T = %d: %s, within %.2e of the float64 sums (each factor after its dot) at its worst "
                  "position, want <= 1e-4", scaled ? "scaled" : "unscaled", ggml_type_name(sty), T,
                  ran ? "ran" : "did not run", worst);
        }
        // The advisor's condition: the stack's PROMPT rows equal its DECODE rows bit for bit, and a prompt takes no
        // tile. A prompt of STM positions (experts 0 and 1 at every one: STM columns each, past the tile threshold)
        // against the same positions one call each. The IQ3_XXS tile takes no factors: a scaled stack sent through it
        // drops them in a prompt, its rows differ from the decode rows and its tiled launches count above 0
        {
            static float outp[STM * SH], outd[STM * SH];
            float wt[STM * SE];
            unsigned char ch[STM * SE];
            memset(wt, 0, sizeof wt); memset(ch, 0, sizeof ch);
            for (int t = 0; t < STM; t++)
                for (int j = 0; j < 3; j++) {
                    const int e = j < 2 ? j : 2 + t % 3;
                    ch[t * SE + e] = 1;
                    wt[t * SE + e] = 0.2f + 0.1f * (float)j;
                }
            const long nb0 = gpu_ink2_test_stats(h, NULL);
            bool ran = i13 >= 0 && i2 >= 0 &&
                       gpu_ink2_experts(h, i13, i2, sty, sty, rb13, rb2, SH, SF, SE, STM, x, ch, wt, s13, s2,
                                        gcap, ucap, outp);
            const long ntiled = gpu_ink2_test_stats(h, NULL) - nb0;
            for (int t = 0; ran && t < STM; t++)
                ran = gpu_ink2_experts(h, i13, i2, sty, sty, rb13, rb2, SH, SF, SE, 1, x + (size_t)t * SH,
                                       ch + (size_t)t * SE, wt + (size_t)t * SE, s13, s2, gcap, ucap,
                                       outd + (size_t)t * SH);
            long nd = 0;
            for (int i = 0; ran && i < STM * SH; i++) {
                uint32_t p, q;
                memcpy(&p, outp + i, 4); memcpy(&q, outd + i, 4);
                nd += p != q;
            }
            CHECK(ran && nd == 0 && ntiled == 0, "(k) a %s %s stack's prompt rows (T = %d) against its decode "
                  "rows (T = 1 a position): %s, %ld of %d values differ in their bits (want 0); %ld tiled launches "
                  "(want 0: %s)", scaled ? "scaled" : "unscaled", ggml_type_name(sty), STM, ran ? "ran" : "did not run",
                  nd, STM * SH, ntiled, scaled ? "no tile of this type takes factors" : "no tile of this type");
        }
        // R4.48.39 stage 2, experts (4) and (5): given factors, a Q4_K or Q5_0 stack is refused on the device (no kernel
        // of either type takes them), so such a stack stays on the host
        if (!scaled) {
            float f13[SE], f2[SE], o1[SH], wt1[SE];
            unsigned char ch1[SE];
            for (int e = 0; e < SE; e++) { f13[e] = 0.5f + 0.25f * (float)e; f2[e] = 1.5f - 0.2f * (float)e; wt1[e] = e < 2 ? 0.5f : 0.0f; ch1[e] = e < 2; }
            const bool took = i13 >= 0 && i2 >= 0 &&
                              gpu_ink2_experts(h, i13, i2, sty, sty, rb13, rb2, SH, SF, SE, 1, x, ch1, wt1, f13, f2,
                                               gcap, ucap, o1);
            CHECK(i13 >= 0 && i2 >= 0 && !took && !gpu_ink2_seg_scaled(h, sty), "(k) a %s stack given factors on the "
                  "device: %s (want refused: it stays on the host)", ggml_type_name(sty), took ? "RAN" : "refused");
        }
        gpu_ink2_free(h);
        free(w13); free(w2);
    }
    // R4.48.39 stage 2, experts (1): the DEVICE-ROUTED expert body (gpu_ink2_route_experts, the route a real file takes
    // with the device router) on a scaled IQ3_XXS stack. It runs. At T = 6 its rows equal the same positions routed one
    // at a time (T = 1) bit for bit, with 0 tiled launches. Factors of 1.0 give the unscaled stack's rows bit for bit,
    // and the real factors do not (the factor is applied on this path too). Two experts biased into every position: 6
    // columns each, past the tile threshold
    {
        enum { RH = 512, RF = 256, RE = 8, RK = 2, RT = 6 };
        const size_t rb13 = (size_t)RH / 256 * 98, rb2 = (size_t)RF / 256 * 98;
        unsigned char *w13 = malloc((size_t)RE * 2 * RF * rb13), *w2 = malloc((size_t)RE * RH * rb2);
        static float wr[RE * RH], x[RT * RH], op[RT * RH], od[RT * RH], o1[RT * RH], o0[RT * RH], mg[RT];
        static unsigned char ch[RT * RE];
        float br[RE], s13[RE], s2[RE], one[RE];
        uint32_t seed = 7717u;
#define RND() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (int st = 0; w13 && w2 && st < 2; st++) {
            unsigned char *w = st ? w2 : w13;
            const size_t rows = st ? (size_t)RE * RH : (size_t)RE * 2 * RF, rb = st ? rb2 : rb13;
            for (size_t i = 0; i < rows * rb; i++) w[i] = (unsigned char)RND();
            for (size_t r = 0; r < rows; r++)
                for (size_t b = 0; b < rb; b += 98) { w[r * rb + b] = (unsigned char)RND(); w[r * rb + b + 1] = (unsigned char)(0x1c + RND() % 8); }
        }
        for (int i = 0; i < RE * RH; i++) wr[i] = 0.05f * ((float)((int)(RND() % 2001u) - 1000) / 1000.0f);
        for (int i = 0; i < RT * RH; i++) x[i] = (float)((int)(RND() % 2001u) - 1000) / 1000.0f;
#undef RND
        for (int e = 0; e < RE; e++) { br[e] = e < 2 ? 5.0f : 0.0f; s13[e] = 0.5f + 0.25f * (float)(e % 5); s2[e] = 1.5f - 0.125f * (float)(e % 7); one[e] = 1.0f; }
        gpu_ink2 *h = gpu_ink2_bind();
        const int ir = h ? gpu_ink2_put(h, wr, sizeof wr, NULL, 0) : -1;
        const int i13 = h && w13 ? gpu_ink2_put(h, w13, (size_t)RE * 2 * RF * rb13, s13, RE) : -1;
        const int i2 = h && w2 ? gpu_ink2_put(h, w2, (size_t)RE * RH * rb2, s2, RE) : -1;
        const long nb0 = gpu_ink2_test_stats(h, NULL);
        bool ran = ir >= 0 && i13 >= 0 && i2 >= 0 &&
                   gpu_ink2_route_experts(h, ir, br, 2.5f, RK, i13, i2, T_IQ3_XXS, T_IQ3_XXS, rb13, rb2, RH, RF, RE, RT,
                                          x, s13, s2, 4.0f, 8.0f, op, ch, mg);
        const long ntiled = gpu_ink2_test_stats(h, NULL) - nb0;
        for (int t = 0; ran && t < RT; t++)
            ran = gpu_ink2_route_experts(h, ir, br, 2.5f, RK, i13, i2, T_IQ3_XXS, T_IQ3_XXS, rb13, rb2, RH, RF, RE, 1,
                                         x + (size_t)t * RH, s13, s2, 4.0f, 8.0f, od + (size_t)t * RH, ch, mg);
        ran = ran && gpu_ink2_route_experts(h, ir, br, 2.5f, RK, i13, i2, T_IQ3_XXS, T_IQ3_XXS, rb13, rb2, RH, RF, RE,
                                            RT, x, one, one, 4.0f, 8.0f, o1, ch, mg) &&
              gpu_ink2_route_experts(h, ir, br, 2.5f, RK, i13, i2, T_IQ3_XXS, T_IQ3_XXS, rb13, rb2, RH, RF, RE, RT, x,
                                     NULL, NULL, 4.0f, 8.0f, o0, ch, mg);
        long nd = 0, n1 = 0, ns = 0;
        for (int i = 0; ran && i < RT * RH; i++) {
            uint32_t a, b, c, d;
            memcpy(&a, op + i, 4); memcpy(&b, od + i, 4); memcpy(&c, o1 + i, 4); memcpy(&d, o0 + i, 4);
            nd += a != b; n1 += c != d; ns += a != d;
        }
        CHECK(ran && nd == 0 && ntiled == 0 && n1 == 0 && ns > 0, "(k) the device-routed body on a scaled IQ3_XXS "
              "stack: %s; prompt (T = %d) against decode rows: %ld differ (want 0), %ld tiled launches (want 0); "
              "factors 1.0 against the unscaled stack: %ld differ (want 0); the real factors against it: %ld differ "
              "(want > 0)", ran ? "ran" : "did not run", RT, nd, ntiled, n1, ns);
        gpu_ink2_free(h);
        free(w13); free(w2);
    }
    // R4.48.39.1 (i), red first: an F32 product (the loop-control matrices of a file that stores them in F32) runs as one
    // batched launch from 16 columns (k_mv_f32_b) and equals its per-column launches (k_mv_f32) bit for bit, at the
    // loop-control widths (ctrl down 4608 -> 64, forget / gain 64 -> 2304) and at 15 columns (per column: no batch)
    {
        static const struct { int n_in, n_out, T; long nb; } fc[] = {
            { 4608, 64, 16, 1 }, { 4608, 64, 256, 1 }, { 64, 2304, 48, 1 }, { 64, 2304, 256, 1 }, { 512, 384, 15, 0 },
            { 512, 384, 17, 1 }, { 512, 384, 33, 1 },
        };
        for (size_t k = 0; k < sizeof fc / sizeof *fc; k++) {
            long nv = 0;
            const long d = lin_identity(T_F32, fc[k].n_in, fc[k].n_out, fc[k].T, &nv);
            CHECK(d == 0 && nv > 0 && g_obs.nb == fc[k].nb, "(i) an F32 product (%d -> %d) at %d columns: %ld batched "
                  "dispatches (want %ld), %ld of %ld values differ in their bits from the per-column launches' (want 0)",
                  fc[k].n_in, fc[k].n_out, fc[k].T, g_obs.nb, fc[k].nb, d, nv);
        }
    }
    // P1a/P1b (i): a BF16 or NVFP4 product batched from 16 columns equals its per-column launches bit for bit
    {
        static const int Ts[] = { 1, 15, 16, 17, 31, 33, 64, 100 };
        static const struct { int type; const char *name; } ty[] = { { T_BF16, "BF16" }, { T_NVFP4, "NVFP4 (factor 0.75)" } };
        for (size_t u = 0; u < 2; u++)
            for (size_t k = 0; k < sizeof Ts / sizeof *Ts; k++) {
                long nv = 0;
                const long d = lin_identity(ty[u].type, 512, 384, Ts[k], &nv);
                CHECK(d == 0 && nv > 0, "(i) a %s product (512 -> 384) at %d columns, batched from 16: %ld of %ld values "
                      "differ in their bits from the per-column launches' (want 0)", ty[u].name, Ts[k], d, nv);
            }
        long nv = 0;
        long d = lin_identity(T_BF16, 2304, 3072, 48, &nv);
        CHECK(d == 0 && nv > 0, "(i) a BF16 product at q_proj's widths (2304 -> 3072), 48 columns: %ld of %ld values "
              "differ in their bits from the per-column launches' (want 0)", d, nv);
        d = lin_identity(T_NVFP4, 2304, 2304, 48, &nv);
        CHECK(d == 0 && nv > 0, "(i) an NVFP4 product at gate_up's widths (2304 -> 2304), 48 columns: %ld of %ld values "
              "differ in their bits from the per-column launches' (want 0)", d, nv);
    }
    // D1a (y): the loop's message gates on the device. First the ported tanh against pmath.h's p_tanhf over its three
    // branches and their edges (|x| > 20, |x| < 1e-4 and the boundaries' neighbours), the signed zeros, subnormals,
    // the infinities and 4000 random values; a NaN in gives a NaN out on both (their payloads are the hardware's, not
    // compared)
    {
        enum { NV = 4096 };
        static float xv[NV], yd[NV];
        int n = 0;
        const float edges[] = { 0.0f, -0.0f, 20.0f, -20.0f, 1e-4f, -1e-4f, 1e-30f, -1e-30f, 1e-45f, -1e-45f, 0.5f,
                                -0.5f, 1.0f, -1.0f, 9.0f, -9.0f, 19.99f, -19.99f, 1e10f, -1e10f, INFINITY, -INFINITY, NAN };
        for (size_t k = 0; k < sizeof edges / sizeof *edges; k++) xv[n++] = edges[k];
        const float near[] = { 20.0f, -20.0f, 1e-4f, -1e-4f };
        for (size_t k = 0; k < 4; k++) { xv[n++] = nextafterf(near[k], 0.0f); xv[n++] = nextafterf(near[k], near[k] * 2.0f); }
        uint32_t seed = 99u;
        while (n < NV) {
            seed = seed * 1664525u + 1013904223u;
            const float u = (float)((int)(seed >> 9) % 2000001 - 1000000) / 1000000.0f;
            xv[n] = (n % 3 == 0) ? u * 25.0f : (n % 3 == 1) ? u * 2e-4f : u * 3.0f;
            n++;
        }
        gpu_ink2 *h = gpu_ink2_bind();
        const bool ran = h && gpu_ink2_test_ptanh(h, xv, yd, NV);
        long nd = 0;
        // the reference with the CPU's flush-to-zero and denormals-are-zero modes OFF: a binary linked with -ffast-math
        // (this test, and the default build's runner) starts with them on (crtfastmath), which flushes a subnormal
        // operand even in inkling2.o's strictly compiled p_tanhf; the device kernels (-ftz=false) and the strict T3
        // build do not flush. NaN by its bits (-ffast-math folds x != x).
#if defined(__x86_64__) || defined(__i386__)
        const unsigned csr = _mm_getcsr();
        _mm_setcsr(csr & ~0x8040u);   // FTZ (bit 15) and DAZ (bit 6) off
#endif
        for (int i = 0; ran && i < NV; i++) {
            const float yh = ink2_test_p_tanhf(xv[i]);   // the engine's own build of it (this file has -ffast-math)
            uint32_t bh, bd;
            memcpy(&bh, &yh, 4); memcpy(&bd, yd + i, 4);
            const bool nh = (bh & 0x7f800000u) == 0x7f800000u && (bh & 0x007fffffu), nd_ = (bd & 0x7f800000u) == 0x7f800000u && (bd & 0x007fffffu);
            if (nh || nd_) { nd += nh != nd_; continue; }
            nd += bh != bd;
        }
#if defined(__x86_64__) || defined(__i386__)
        _mm_setcsr(csr);
#endif
        CHECK(ran && nd == 0, "(y) the device's p_tanhf over %d values (its three branches, their edges, zeros, "
              "subnormals, infinities, NaN): %ld differ in their bits from pmath.h's (want 0)", NV, nd);
        gpu_ink2_free(h);
    }
    // R4.48.9.2 (sw): the expert body's own SwiGLU on the device, k_ink2_swiglu and the fused body's k_ink2_swiglu_n,
    // within 20 u of pmath.h's double forms (tests/test_inkling2_vmath.c's rule: two softcaps of a correctly rounded
    // division, a tanh and a multiply, 6 u each; the sigmoid's exp, add and division, 6 u; two multiplies; with a
    // transcendental at 4 u, the CUDA C Programming Guide's 2 ulp for tanhf and expf), at Inkling's caps and the tiny
    // files', F 64 and 67 (the columns past F); then the control, the cancelling float32 tanh, past the bound
    {
        gpu_ink2 *h = gpu_ink2_bind();
        const float caps[][2] = { { 4.0f, 25.0f }, { 1.0f, 2.0f } };   // Inkling 2 Mini's, the tiny files'
        for (int bounded = 0; bounded < 2; bounded++)
            for (int c = 0; c < 2; c++)
                for (int F = 64; F <= 67; F += 3) {
                    float wg = 0, wu = 0;
                    const double w = sw_worst(h, caps[c][0], caps[c][1], F, bounded, 0, &wg, &wu);
                    CHECK(w >= 0.0 && w <= 20.0, "(sw) the device's %s, caps %g/%g, F %d, 6889 (g, u) pairs: worst "
                          "%.2f u (g %.3g u %.3g) <= 20 u of pmath.h's double forms",
                          bounded ? "k_ink2_swiglu_n" : "k_ink2_swiglu", caps[c][0], caps[c][1], F, w, wg, wu);
                }
        float wg = 0, wu = 0;
        const double w = sw_worst(h, 4.0f, 25.0f, 64, 0, 1, &wg, &wu);
        CHECK(w > 20.0, "(sw) CONTROL: the kernel's statements with the cancelling float32 tanh fail the sweep (worst "
              "%.2f u, g %.3g u %.3g)", w, wg, wu);
        gpu_ink2_free(h);
    }
    {
        static const struct { const char *what; int H, r, T, n_roles; bool shared; } mc[] = {
            { "q/k/v (a full layer's three reads), 1 position", 256, 64, 1, 3, false },
            { "q/k/v on one read (a sliding layer), 1 position", 256, 64, 1, 3, true },
            { "mlp, 5 positions", 256, 64, 5, 1, false },
            { "q/k/v, 20 positions (the products batched)", 256, 64, 20, 3, false },
            { "mlp, 20 positions", 256, 64, 20, 1, false },
            { "q/k/v at the real widths (H 2304, rank 64), 1 position", 2304, 64, 1, 3, false },
        };
        for (size_t k = 0; k < sizeof mc / sizeof *mc; k++) {
            long nv = 0;
            const long d = msg_identity(mc[k].H, mc[k].r, mc[k].T, mc[k].n_roles, mc[k].shared, &nv);
            CHECK(d == 0 && nv > 0, "(y) the device message step, %s: %ld of %ld values differ in their bits from the "
                  "host's ink2_message_steps_c (its products on the device, as the route runs it; want 0)", mc[k].what, d, nv);
        }
    }
    // (y) the model: the loop's message steps on the device give the rows of the host message steps byte for byte
    // (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_MSG=1, the baseline), at -b 64 and -b 1; two device steps for every
    // application with messages (the loop's later passes) a forward; the host message path 0 times
    {
        model_t *gm = load(argv[2], true, false, 64), *gm1 = load(argv[2], true, false, 1);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_MSG", "1");
        model_t *gh = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_MSG", "");
        const void *ysp = NULL;
        if (gm) model_inkling2_parts(gm, &ysp, NULL);
        const ink2_shape *ys = ysp;
        int n_msg_app = 0;
        for (int a = 0; ys && a < ys->n_app; a++) {
            const int b = ys->app_block[a];
            n_msg_app += b >= ys->loop_start && b < ys->loop_end && ys->app_pass[a] > 0;
        }
        const long hm0 = ink2_msg_host_calls();
        float *rm = gm ? rows(gm) : NULL, *rm1 = gm1 ? rows(gm1) : NULL;
        const long hm1 = ink2_msg_host_calls();
        float *rh = gh ? rows(gh) : NULL;
        const size_t n = gm ? (size_t)N_TOK * (size_t)gm->n_vocab : 0;
        const long c64 = model_inkling2_cuda_msg_calls(gm), c1 = model_inkling2_cuda_msg_calls(gm1);
        CHECK(rm && rm1 && rh && n_msg_app > 0 && !memcmp(rm, rh, sizeof(float) * n) && !memcmp(rm1, rh, sizeof(float) * n) &&
              c64 == 2L * n_msg_app && c1 == 2L * n_msg_app * N_TOK && hm1 - hm0 == 0,
              "(y) the model's message steps on the device: rows equal the host steps' byte for byte at -b 64 and -b 1; "
              "%ld and %ld device steps (want %d and %d: two for each of the %d applications with messages a forward); "
              "the host message path %ld times (want 0)", c64, c1, 2 * n_msg_app, 2 * n_msg_app * N_TOK, n_msg_app,
              hm1 - hm0);
        free(rm); free(rm1); free(rh);
        drop(gm); drop(gm1); drop(gh);
        // R4.48.47 stage A (an), red first: the prompt at -b 16 (24 positions: two chunks of 16 and 8, both T > 1) on the
        // device instance runs NO host stage at T > 1 (ink2_prompt_host_stages: block reads, the loop messages' read,
        // RMS norm rows, post convolutions, residual adds, block-state packs). Today's route runs them on the host.
        {
            model_t *gp = load_pd(argv[1], 16, true, NULL, NULL, NULL);
            const long hp0 = ink2_prompt_host_stages();
            float *rp = gp ? rows(gp) : NULL;
            const long hp1 = ink2_prompt_host_stages();
            CHECK(rp && hp1 - hp0 == 0, "(an) the prompt at -b 16 (two chunks, 16 and 8 positions) on the device: %ld host "
                  "stages at T > 1 (want 0: every one on the device, the activations kept there)", hp1 - hp0);
            free(rp); drop(gp);
        }
        // R4.48.47 stage A (ao)-(as) and the rulings' proofs: the resident prompt's rows against today's prompt route
        // (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1), byte for byte; no tolerance stands in for a memcmp
        {
            // (ao) the prompt (20 positions at -b 16: chunks of 16 and 4) then the per-op decode (the step off, the
            // file's setting), every row of the 24
            model_t *on = load_pd(argv[1], 16, true, NULL, NULL, NULL), *off = load_pd(argv[1], 16, false, NULL, NULL, NULL);
            float *ron = on ? prompt_then_steps(on, 20) : NULL, *roff = off ? prompt_then_steps(off, 20) : NULL;
            const size_t nf = on ? (size_t)N_TOK * (size_t)on->n_vocab : 0;
            const long pc = on ? model_inkling2_cuda_prompt_calls(on) : -2, po = off ? model_inkling2_cuda_prompt_calls(off) : -2;
            CHECK(ron && roff && !memcmp(ron, roff, sizeof(float) * nf) && pc == 2 && po == -1,
                  "(ao) the resident prompt (chunks of 16 and 4) then 4 per-op decodes: every row equal to today's prompt "
                  "route byte for byte (%s); prompt calls %ld / %ld (want 2 / -1)",
                  ron && roff && !memcmp(ron, roff, sizeof(float) * nf) ? "yes" : "NO", pc, po);
            // the same prompt with only its last row wanted (INK2_LOGITS_LAST: the head on one row)
            float *lon = on ? last_row(on, PROMPT, N_TOK) : NULL, *loff = off ? last_row(off, PROMPT, N_TOK) : NULL;
            const size_t V = on ? (size_t)on->n_vocab : 0;
            CHECK(lon && loff && !memcmp(lon, loff, sizeof(float) * V),
                  "(ao) the last row alone (INK2_LOGITS_LAST) equals today's route's byte for byte (%s)",
                  lon && loff && !memcmp(lon, loff, sizeof(float) * V) ? "yes" : "NO");
            // the hand-over costs a prompt, not a token (oracle's stop check (iii)): the 4 per-op decodes after the prompt
            // send no history up (the host's copies are newer only until a program reads them); a prompt that continues
            // the sequence (2 positions at 24) sends them up once, and its rows are today's route's
            {
                model_t *q1 = load_pd(argv[1], 16, true, NULL, NULL, NULL), *q0 = load_pd(argv[1], 16, false, NULL, NULL, NULL);
                float *a1 = q1 ? prompt_then_steps(q1, 20) : NULL, *a0 = q0 ? prompt_then_steps(q0, 20) : NULL;
                const long up_dec = q1 ? model_inkling2_cuda_post_ups(q1) : -2;
                const size_t V1 = q1 ? (size_t)q1->n_vocab : 0;
                const bool f1 = a1 && model_inkling2_forward(q1, PROMPT_L, 2, N_TOK, true, true),
                           f0 = a0 && model_inkling2_forward(q0, PROMPT_L, 2, N_TOK, true, true);
                const bool same = f1 && f0 && !memcmp(model_inkling2_row(q1, 0), model_inkling2_row(q0, 0), sizeof(float) * V1) &&
                                  !memcmp(model_inkling2_row(q1, 1), model_inkling2_row(q0, 1), sizeof(float) * V1);
                const long up_all = q1 ? model_inkling2_cuda_post_ups(q1) : -2, qpc = q1 ? model_inkling2_cuda_prompt_calls(q1) : -2;
                CHECK(up_dec == 0 && up_all == 1 && qpc == 3 && same,
                      "(ao) the post histories go up %ld times over 4 per-op decodes (want 0) and %ld times after a prompt "
                      "continuing at 24 (want 1); prompt calls %ld (want 3); the continuation's rows equal today's: %s",
                      up_dec, up_all, qpc, same ? "yes" : "NO");
                free(a1); free(a0);
                drop(q1); drop(q0);
            }
            // the program's bytes as allocated against the fit's charge (within 16 MiB; the same function sizes both)
            size_t pb[2] = { 0, 0 };
            const bool hb = on && model_inkling2_cuda_prompt_bytes(on, pb);
            CHECK(hb && pb[1] <= pb[0] && pb[0] - pb[1] <= ((size_t)16 << 20) && model_inkling2_cuda_prompt_width(on) == 16,
                  "(ao) the resident prompt's device bytes as allocated %zu against the fit's %zu (within 16 MiB); width "
                  "%d (want 16)", pb[1], pb[0], on ? model_inkling2_cuda_prompt_width(on) : -1);
            free(ron); free(roff); free(lon); free(loff);
            drop(on); drop(off);
        }
        {
            // (ap) the prompt then the resident decode STEP (explicitly enabled; BF16 dense): every row of the 24
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "1");
            model_t *on = load_pd(argv[2], 16, true, NULL, NULL, NULL), *off = load_pd(argv[2], 16, false, NULL, NULL, NULL);
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
            float *ron = on ? prompt_then_steps(on, 20) : NULL, *roff = off ? prompt_then_steps(off, 20) : NULL;
            const size_t nf = on ? (size_t)N_TOK * (size_t)on->n_vocab : 0;
            const long sc = on ? model_inkling2_cuda_step_calls(on) : -2, pc = on ? model_inkling2_cuda_prompt_calls(on) : -2;
            CHECK(ron && roff && !memcmp(ron, roff, sizeof(float) * nf) && sc == N_TOK - 20 && pc == 2,
                  "(ap) the resident prompt then the resident decode step: every row equal to today's prompt route's "
                  "byte for byte (%s); steps %ld (want %d), prompt calls %ld (want 2)",
                  ron && roff && !memcmp(ron, roff, sizeof(float) * nf) ? "yes" : "NO", sc, N_TOK - 20, pc);
            free(ron); free(roff);
            drop(on); drop(off);
        }
        {
            // (ar) the chunk boundaries at -b 16: prompts of 16, 17 (a T = 1 tail, today's route) and 31 positions,
            // every row; prompt calls 1 + 1 + 2
            model_t *on = load_pd(argv[1], 16, true, NULL, NULL, NULL), *off = load_pd(argv[1], 16, false, NULL, NULL, NULL);
            static const int lens[3] = { 16, 17, 31 };
            int same = 0;
            for (int k = 0; k < 3; k++) {
                float *a = on ? rows_n(on, PROMPT_L, lens[k]) : NULL, *b = off ? rows_n(off, PROMPT_L, lens[k]) : NULL;
                same += a && b && !memcmp(a, b, sizeof(float) * (size_t)lens[k] * (size_t)on->n_vocab);
                free(a); free(b);
            }
            const long pc = on ? model_inkling2_cuda_prompt_calls(on) : -2;
            CHECK(same == 3 && pc == 4, "(ar) prompts of 16, 17 and 31 positions at -b 16: %d of 3 row sets equal to "
                  "today's route byte for byte (want 3); prompt calls %ld (want 4: the 17th position's T = 1 chunk declined)",
                  same, pc);
            drop(on); drop(off);
        }
        {
            // the ruling's (1): a chunk wider than the program runs in pieces as equal as they come, never one row (a
            // TEST-ONLY width of 8 at -b 16: 9 -> 4 + 5, 15 -> 7 + 8, 24 -> 8 + 8 and 8), every row equal to the
            // unsplit program's and to today's route's
            model_t *sp = load_pd(argv[1], 16, true, "8", NULL, NULL), *un = load_pd(argv[1], 16, true, NULL, NULL, NULL),
                    *off = load_pd(argv[1], 16, false, NULL, NULL, NULL);
            static const int lens[3] = { 9, 15, 24 };
            int same = 0;
            for (int k = 0; k < 3; k++) {
                float *a = sp ? rows_n(sp, PROMPT_L, lens[k]) : NULL, *b = un ? rows_n(un, PROMPT_L, lens[k]) : NULL,
                      *c = off ? rows_n(off, PROMPT_L, lens[k]) : NULL;
                const size_t bytes = sp ? sizeof(float) * (size_t)lens[k] * (size_t)sp->n_vocab : 0;
                same += a && b && c && !memcmp(a, b, bytes) && !memcmp(a, c, bytes);
                free(a); free(b); free(c);
            }
            size_t pb[2] = { 0, 0 };
            const bool hb = sp && model_inkling2_cuda_prompt_bytes(sp, pb);
            const int w = sp ? model_inkling2_cuda_prompt_width(sp) : -1, mp = sp ? model_inkling2_cuda_prompt_min_piece(sp) : -1;
            CHECK(same == 3 && w == 8 && mp == 4 && hb && pb[1] <= pb[0] && pb[0] - pb[1] <= ((size_t)16 << 20),
                  "(ar) a program of width 8 (TEST-ONLY) at -b 16, prompts of 9, 15 and 24: %d of 3 row sets equal to the "
                  "unsplit program's and today's route's (want 3); width %d (want 8); the fewest positions a piece %d "
                  "(want 4: 9 = 4 + 5); bytes as allocated %zu against the fit's %zu", same, w, mp, pb[1], pb[0]);
            drop(sp); drop(un); drop(off);
        }
        {
            // the ruling's (2): the program's bytes as allocated against the fit's charge at each width the loader can
            // take at -b 256 (256, then 128 and 64 halved; 4 the TEST-ONLY floor), every one within 16 MiB
            static const char *const caps[4] = { NULL, "128", "64", "4" };
            static const int want[4] = { 256, 128, 64, 4 };
            int ok_n = 0;
            char seen[160] = "";
            const int keep_ctx = ctx_len;
            ctx_len = 512;   // the tiny files' context: a chunk of 256 fits
            for (int k = 0; k < 4; k++) {
                model_t *w = load_pd(argv[1], 256, true, caps[k], NULL, NULL);
                size_t pbw[2] = { 0, 0 };
                const bool hw = w && model_inkling2_cuda_prompt_bytes(w, pbw);
                const int ww = w ? model_inkling2_cuda_prompt_width(w) : -1;
                ok_n += hw && ww == want[k] && pbw[1] <= pbw[0] && pbw[0] - pbw[1] <= ((size_t)16 << 20);
                const size_t ls = strlen(seen);
                snprintf(seen + ls, sizeof seen - ls, "%s%d: %zu/%zu", k ? ", " : "", ww, pbw[1], pbw[0]);
                drop(w);
            }
            ctx_len = keep_ctx;
            CHECK(ok_n == 4, "(ar) the program's bytes as allocated against the fit's at each width (width: allocated / "
                  "fit) %s: %d of 4 within 16 MiB at the width wanted", seen, ok_n);
        }
        {
            // the ruling's (4): a keep-all prompt's head in pieces of 3 columns (TEST-ONLY), not the column count today's
            // route takes; and the ruling's (3) on these files: the scratch poisoned when its core returns (TEST-ONLY;
            // the tiny files' regions are the program's own, so the aliases themselves are proved on a real file)
            model_t *hc = load_pd(argv[1], 16, true, NULL, "3", NULL), *ps1 = load_pd(argv[1], 16, true, NULL, NULL, "1"),
                    *ps2 = load_pd(argv[2], 16, true, NULL, NULL, "1"), *off1 = load_pd(argv[1], 16, false, NULL, NULL, NULL),
                    *off2 = load_pd(argv[2], 16, false, NULL, NULL, NULL);
            float *rhc = hc ? rows(hc) : NULL, *r1 = ps1 ? rows(ps1) : NULL, *r2 = ps2 ? rows(ps2) : NULL,
                  *o1 = off1 ? rows(off1) : NULL, *o2 = off2 ? rows(off2) : NULL;
            const size_t nf = hc ? (size_t)N_TOK * (size_t)hc->n_vocab : 0;
            const bool eh = rhc && o1 && !memcmp(rhc, o1, sizeof(float) * nf), e1 = r1 && o1 && !memcmp(r1, o1, sizeof(float) * nf),
                       e2 = r2 && o2 && !memcmp(r2, o2, sizeof(float) * nf);
            CHECK(eh && e1 && e2 && model_inkling2_cuda_prompt_calls(hc) == 2 && model_inkling2_cuda_prompt_calls(ps1) == 2,
                  "(ar) the head in pieces of 3 columns: rows equal to today's route's byte for byte (%s); with the "
                  "scratch poisoned at its cores' return: F32 %s, BF16 %s", eh ? "yes" : "NO", e1 ? "yes" : "NO",
                  e2 ? "yes" : "NO");
            free(rhc); free(r1); free(r2); free(o1); free(o2);
            drop(hc); drop(ps1); drop(ps2); drop(off1); drop(off2);
        }
        {
            // (as) two slots on one copy: each alone first, then both at once from two threads, 4 sequences each; every
            // row set equal to its alone run (the handle's lock held for a whole program call) and to today's route
            model_t *a = load_pd(argv[1], 16, true, NULL, NULL, NULL), *b = load_pd(argv[1], 16, true, NULL, NULL, NULL),
                    *off = load_pd(argv[1], 16, false, NULL, NULL, NULL);
            float *ra = a ? rows(a) : NULL, *rb = b ? rows(b) : NULL, *ro = off ? rows(off) : NULL;
            par_job ja = { a, { 0 } }, jb = { b, { 0 } };
            pthread_t ta, tb;
            const bool st = ra && rb && ro && !pthread_create(&ta, NULL, par_run, &ja) && !pthread_create(&tb, NULL, par_run, &jb);
            if (st) { pthread_join(ta, NULL); pthread_join(tb, NULL); }
            const size_t nf = a ? (size_t)N_TOK * (size_t)a->n_vocab : 0;
            int same = 0;
            for (int k = 0; st && k < 4; k++) {
                same += ja.out[k] && !memcmp(ja.out[k], ra, sizeof(float) * nf);
                same += jb.out[k] && !memcmp(jb.out[k], rb, sizeof(float) * nf);
            }
            const void *ha = NULL, *hbh = NULL;
            char pl = 0;
            size_t need = 0;
            if (a) model_inkling2_cuda_placement(a, &pl, &need, &ha);
            if (b) model_inkling2_cuda_placement(b, &pl, &need, &hbh);
            CHECK(st && same == 8 && !memcmp(ra, ro, sizeof(float) * nf) && ha && ha == hbh,
                  "(as) two slots' resident prompts on one copy, alone then at once: %d of 8 row sets equal to their "
                  "alone runs (want 8); the alone runs equal today's route's: %s; one handle: %s", same,
                  st && !memcmp(ra, ro, sizeof(float) * nf) ? "yes" : "NO", ha && ha == hbh ? "yes" : "NO");
            for (int k = 0; k < 4; k++) { free(ja.out[k]); free(jb.out[k]); }
            free(ra); free(rb); free(ro);
            drop(a); drop(b); drop(off);
        }
        // R4.48.47 attention: the model's rows with the logits by query tiles equal the per-key kernels' (TEST-ONLY
        // RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE=1), byte for byte, at -b 16 on both dense files: 24 and 40 positions (the
        // tiny file's window of 8 wraps), the resident prompt on
        {
            int same = 0;
            const long t0 = gpu_ink2_test_attn_tiles(NULL);
            for (int f = 1; f <= 2; f++) {
                model_t *tl = load_pd(argv[f], 16, true, NULL, NULL, NULL);
                plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE", "1");
                model_t *pk = load_pd(argv[f], 16, true, NULL, NULL, NULL);
                plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE", "");
                for (int len = 24; len <= 40; len += 16) {
                    float *a = tl ? rows_n(tl, PROMPT_L, len) : NULL, *b = pk ? rows_n(pk, PROMPT_L, len) : NULL;
                    same += a && b && !memcmp(a, b, sizeof(float) * (size_t)len * (size_t)tl->n_vocab);
                    free(a); free(b);
                }
                drop(tl); drop(pk);
            }
            const long t1 = gpu_ink2_test_attn_tiles(NULL);
            CHECK(same == 4 && t1 - t0 > 0, "(n) the attention logits by query tiles in the model: %d of 4 row sets (F32 and "
                  "BF16 dense, 24 and 40 positions at -b 16) equal the per-key kernels' byte for byte (want 4); %ld tiled "
                  "launches (want > 0)", same, t1 - t0);
        }
        // R4.48.64.20 (dc): the model's rows at one position a call (-b 1: every attention call at T = 1) with the
        // one-query core by K/V head equal the per-(query, head) pair's (TEST-ONLY
        // RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1), byte for byte, on both dense files, the K/V rings in float32 and
        // in q8, the per-op route and the resident step: 40 positions (the tiny file's window of 8 wraps its rings)
        {
            int same = 0, sets = 0;
            const long d0 = gpu_ink2_test_attn_dcores(NULL);
            const char *nst = getenv("RUNNER_INKLING2_CUDA_TEST_STEP");
            char keep[8];
            snprintf(keep, sizeof keep, "%s", nst ? nst : "");
            for (int f = 1; f <= 2; f++)
                for (int q8 = 0; q8 < 2; q8++)
                    for (int st = 0; st < 2; st++) {
                        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", st ? "1" : "0");
                        kv_q8_on = q8;
                        model_t *dc = load(argv[f], true, false, 1);
                        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE", "1");
                        model_t *pr = load(argv[f], true, false, 1);
                        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE", "");
                        kv_q8_on = false;
                        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", keep);
                        float *a = dc ? rows_n(dc, PROMPT_L, 40) : NULL, *b = pr ? rows_n(pr, PROMPT_L, 40) : NULL;
                        const long dc_steps = dc ? model_inkling2_cuda_step_calls(dc) : -1;
                        const long ref_steps = pr ? model_inkling2_cuda_step_calls(pr) : -1;
                        CHECK(dc && pr && (st ? dc_steps > 0 && ref_steps > 0 : dc_steps < 0 && ref_steps < 0),
                              "(dc) %s dense, %s ring, step %s: %ld production and %ld reference resident steps",
                              f == 1 ? "f32" : "bf16", q8 ? "q8" : "f32", st ? "on" : "off", dc_steps, ref_steps);
                        same += a && b && !memcmp(a, b, sizeof(float) * 40 * (size_t)dc->n_vocab);
                        sets++;
                        free(a); free(b);
                        drop(dc); drop(pr);
                    }
            const long d1 = gpu_ink2_test_attn_dcores(NULL);
            CHECK(same == sets && d1 - d0 > 0, "(dc) the one-query core by K/V head in the model: %d of %d row sets (F32 and "
                  "BF16 dense, f32 and q8 rings, the per-op route and the resident step, 40 positions at -b 1) equal the "
                  "pair's byte for byte (want all); %ld one-query cores launched (want > 0)", same, sets, d1 - d0);
        }
        // R4.48.64.22.10.1 (um): the model's rows with a decode step's uploads merged (RUNNER_INKLING2_CUDA_UPLOAD_MERGE=1)
        // equal the separate copies' byte for byte on both dense files, the K/V rings in float32 and in q8, the per-op
        // route: the prompt one position a call (every call at T = 1, where the merges apply) at -b 64, whose reserved
        // buffers hold each merge as a real run's do (at -b 1 the three input rows and the expert row do not fit, and the
        // copies stay separate). N_TOK positions: the tiny file's window of 8 wraps its rings, its loop's later passes
        // carry messages. Each of the three merges is seen to happen with the switch on and not off, and the switch moves
        // no buffer: the fit's 'dev buffers' term and the handle's buffers after the run are the same on and off, and
        // equal to each other
        {
            int same = 0, sets = 0, fit_same = 0;
            long mon[3] = { 0, 0, 0 }, moff[3] = { 0, 0, 0 };
            char *um_kept = env_keep("RUNNER_INKLING2_CUDA_UPLOAD_MERGE");   // R4.48.64.22.6.1: the arms set here
            for (int f = 1; f <= 2; f++)
                for (int q8 = 0; q8 < 2; q8++) {
                    long u0[3], u1[3], u2[3];
                    kv_q8_on = q8;
                    gpu_ink2_test_upload_merges(NULL, u0);
                    plat_setenv("RUNNER_INKLING2_CUDA_UPLOAD_MERGE", "0");   // the separate copies' arm: "0" is off
                    model_t *sep = load(argv[f], true, false, 64);
                    float *a = sep ? rows_steps(sep) : NULL;
                    gpu_ink2_test_upload_merges(NULL, u1);
                    plat_setenv("RUNNER_INKLING2_CUDA_UPLOAD_MERGE", "1");
                    model_t *mg = load(argv[f], true, false, 64);
                    float *b = mg ? rows_steps(mg) : NULL;
                    gpu_ink2_test_upload_merges(NULL, u2);
                    kv_q8_on = false;
                    for (int k = 0; k < 3; k++) { moff[k] += u1[k] - u0[k]; mon[k] += u2[k] - u1[k]; }
                    same += a && b && !memcmp(a, b, sizeof(float) * N_TOK * (size_t)sep->n_vocab);
                    size_t fc0 = 0, fn0 = 1, fc1 = 0, fn1 = 1;
                    fit_same += sep && mg && model_inkling2_cuda_test_buffers(sep, &fc0, &fn0) &&
                                model_inkling2_cuda_test_buffers(mg, &fc1, &fn1) && fc0 == fc1 && fn0 == fn1 && fc0 == fn0;
                    sets++;
                    free(a); free(b);
                    drop(sep); drop(mg);
                }
            env_put_back("RUNNER_INKLING2_CUDA_UPLOAD_MERGE", um_kept);
            CHECK(same == sets && fit_same == sets && moff[0] == 0 && moff[1] == 0 && moff[2] == 0 && mon[0] > 0 &&
                  mon[1] > 0 && mon[2] > 0,
                  "(um) the merged uploads in the model: %d of %d row sets (F32 and BF16 dense, f32 and q8 rings, the "
                  "prompt one position a call at -b 64) equal the separate copies' byte for byte (want all); the fit's buffers and the "
                  "handle's the same on and off in %d of %d; merged uploads off %ld / %ld / %ld (want 0), on %ld attention "
                  "inputs, %ld message rows, %ld expert rows (want > 0 each)",
                  same, sets, fit_same, sets, moff[0], moff[1], moff[2], mon[0], mon[1], mon[2]);
        }
        // a failed device message step (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_MSG_FAIL=0: the first) refuses that forward
        // and the next, as a failed product does
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_MSG_FAIL", "0");
        model_t *gf = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_MSG_FAIL", "");
        const bool onf = gf && model_inkling2_cuda_msg_calls(gf) >= 0;
        const float *f1 = onf ? model_inkling2_forward(gf, PROMPT, N_TOK, 0, true, true) : NULL;
        const float *f2 = onf ? model_inkling2_forward(gf, PROMPT, 1, 0, true, true) : NULL;
        CHECK(onf && !f1 && !f2, "(y) a failed device message step: that forward %s, the next %s",
              f1 ? "gave rows" : "refused", f2 ? "gave rows" : "refused");
        drop(gf);
    }
    // D1b (z) B1: the device router bit for bit against the host's, its p_expf port first (the engine's own build of
    // p_expf, FTZ / DAZ off, over its clamps, their neighbours, zeros, subnormals, infinities, NaN and random values)
    {
        enum { NV = 4096 };
        static float xv[NV], yd[NV];
        int n = 0;
        const float edges[] = { 0.0f, -0.0f, 89.0f, -104.0f, 88.72f, -87.3f, -103.9f, 100.0f, -200.0f, 1e-30f, -1e-45f,
                                1.0f, -1.0f, INFINITY, -INFINITY, NAN };
        for (size_t k = 0; k < sizeof edges / sizeof *edges; k++) xv[n++] = edges[k];
        xv[n++] = nextafterf(89.0f, 0.0f); xv[n++] = nextafterf(89.0f, 100.0f);
        xv[n++] = nextafterf(-104.0f, 0.0f); xv[n++] = nextafterf(-104.0f, -200.0f);
        uint32_t seed = 77u;
        while (n < NV) {
            seed = seed * 1664525u + 1013904223u;
            xv[n] = (float)((int)(seed >> 9) % 2000001 - 1000000) / 1000000.0f * (n % 2 ? 110.0f : 5.0f);
            n++;
        }
        gpu_ink2 *h = gpu_ink2_bind();
        const bool ran = h && gpu_ink2_test_pexpf(h, xv, yd, NV);
        long nd = 0;
#if defined(__x86_64__) || defined(__i386__)
        const unsigned csr = _mm_getcsr();
        _mm_setcsr(csr & ~0x8040u);
#endif
        for (int i = 0; ran && i < NV; i++) {
            const float yh = ink2_test_p_expf(xv[i]);
            uint32_t bh, bd;
            memcpy(&bh, &yh, 4); memcpy(&bd, yd + i, 4);
            const bool nh = (bh & 0x7f800000u) == 0x7f800000u && (bh & 0x007fffffu), nd_ = (bd & 0x7f800000u) == 0x7f800000u && (bd & 0x007fffffu);
            if (nh || nd_) { nd += nh != nd_; continue; }
            nd += bh != bd;
        }
#if defined(__x86_64__) || defined(__i386__)
        _mm_setcsr(csr);
#endif
        CHECK(ran && nd == 0, "(z) the device's p_expf over %d values (its clamps and their neighbours, zeros, "
              "subnormals, infinities, NaN): %ld differ in their bits from pmath.h's (want 0)", NV, nd);
        gpu_ink2_free(h);
    }
    {
        static const struct { const char *what; int E, K, H, T; bool near; } rc[] = {
            { "the file's widths (128 experts, 8 used, H 2304), 1 position, exact ties", 128, 8, 2304, 1, false },
            { "the file's widths, 17 positions, a near tie (one ulp)", 128, 8, 2304, 17, true },
            { "the file's widths, 512 positions, exact ties", 128, 8, 2304, 512, false },
            { "6 experts, 2 used (the tiny file's 2 used; its 4 experts leave no room for the constructions), H 64, 17 "
              "positions", 6, 2, 64, 17, false },
            { "6 experts, 2 used, H 64, 1 position, a near tie", 6, 2, 64, 1, true },
            // D1b.1 (the second read's F1): the scores' grid is 1-D: 600000 positions are 75000 blocks of 8, past
            // grid.y's 65535 even with 8 positions a block (70000 positions, 8750 blocks, would not tell)
            { "6 experts, 2 used, H 16, 600000 positions (75000 blocks of 8: past grid.y's 65535)", 6, 2, 16, 600000, false },
        };
        for (size_t k = 0; k < sizeof rc / sizeof *rc; k++) {
            long nv = 0;
            const long d = route_identity(rc[k].E, rc[k].K, rc[k].H, rc[k].T, rc[k].near, &nv);
            CHECK(d == 0 && nv > 0, "(z) B1 the device router, %s: %ld of %ld scores, choices and weights differ from the "
                  "host's ink2_route_one, or a constructed tie went the other way (want 0) [scores %ld, choices %ld, "
                  "weights %ld, ties %ld; first at %ld: score %a / %a, chosen %d / %d, weight %a / %a (host / device)]",
                  rc[k].what, d, nv, g_robs.n[0], g_robs.n[1], g_robs.n[2], g_robs.n[3], g_robs.first, g_robs.sh,
                  g_robs.sd, (int)g_robs.ch, (int)g_robs.cd, g_robs.wh, g_robs.wd);
        }
        // D1b.1 (the second read's F3): the special values, where a parallel argmax would part from the serial scan
        static const struct { const char *what; int E, K, H, T, kind; } sc_[] = {
            { "a NaN score in the first slot (router row 0 NaN), the file's widths, 17 positions", 128, 8, 2304, 17, 1 },
            { "a NaN score in the first slot, 6 experts, 2 used", 6, 2, 64, 17, 1 },
            { "a NaN score later and a NaN bias, the file's widths, 17 positions", 128, 8, 2304, 17, 2 },
            { "a NaN score later and a NaN bias, 6 experts, 2 used", 6, 2, 64, 17, 2 },
            { "biases +inf and -inf, logits overflowing to +-inf, the file's widths, 17 positions", 128, 8, 2304, 17, 3 },
            { "biases +inf and -inf, logits overflowing, 6 experts, 2 used", 6, 2, 64, 17, 3 },
            { "ties at v = +0 and by a signed-zero bias, the file's widths, 17 positions", 128, 8, 2304, 17, 4 },
            { "ties at v = +0 and by a signed-zero bias, 6 experts, 2 used", 6, 2, 64, 17, 4 },
            { "K == E (8 of 8), H 64, 17 positions", 8, 8, 64, 17, 5 },
            { "K == E (128 of 128), the file's H, 3 positions", 128, 128, 2304, 3, 5 },
            { "a three-way tie for the K-th place in one lane and across lanes (K - 1, K, K - 1 + 32), the file's "
              "widths, 17 positions", 128, 8, 2304, 17, 6 },
            { "the same lane tie, 512 positions", 128, 8, 2304, 512, 6 },
        };
        for (size_t k = 0; k < sizeof sc_ / sizeof *sc_; k++) {
            long nv = 0;
            const long d = route_identity_k(sc_[k].E, sc_[k].K, sc_[k].H, sc_[k].T, false, sc_[k].kind, &nv);
            CHECK(d == 0 && nv > 0, "(z) B1 the device router, %s: %ld of %ld scores, choices and weights differ from the "
                  "host's (NaN = NaN), or the construction failed on the host (want 0) [scores %ld, choices %ld, weights "
                  "%ld, constructions %ld; first at %ld: score %a / %a, chosen %d / %d, weight %a / %a (host / device)]",
                  sc_[k].what, d, nv, g_robs.n[0], g_robs.n[1], g_robs.n[2], g_robs.n[3], g_robs.first, g_robs.sh,
                  g_robs.sd, (int)g_robs.ch, (int)g_robs.cd, g_robs.wh, g_robs.wd);
        }
    }
    // (z) B2: the model's rows with the device router equal the host router's (TEST-ONLY ..._NO_ROUTER=1) byte for byte
    // at -b 64 and -b 1 on each dense file. D1b.1's split: at -b 64 (T > 1) the device router runs, once an
    // application a forward, and the host router 0 times; at -b 1 (T == 1, a decode step's shape) the HOST router runs,
    // once an application a position, and the device router 0 times
    for (int f = 0; f < 3; f++) {
        static const char *kn[3] = { "F32", "BF16", "Q8_0" };
        model_t *gr = load(argv[1 + f], true, false, 64), *gr1 = load(argv[1 + f], true, false, 1);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_ROUTER", "1");
        model_t *gn = load(argv[1 + f], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_NO_ROUTER", "");
        const void *zsp = NULL;
        if (gr) model_inkling2_parts(gr, &zsp, NULL);
        const int napp = zsp ? ((const ink2_shape *)zsp)->n_app : -1;
        const long hr0 = ink2_route_host_calls();
        float *a = gr ? rows(gr) : NULL;
        const long hr1 = ink2_route_host_calls();
        float *a1 = gr1 ? rows(gr1) : NULL;
        const long hr2 = ink2_route_host_calls();
        float *b = gn ? rows(gn) : NULL;
        const size_t n = gr ? (size_t)N_TOK * (size_t)gr->n_vocab : 0;
        const long c64 = model_inkling2_cuda_route_calls(gr), c1 = model_inkling2_cuda_route_calls(gr1);
        CHECK(a && a1 && b && !memcmp(a, b, sizeof(float) * n) && !memcmp(a1, b, sizeof(float) * n) && c64 == napp &&
              hr1 - hr0 == 0 && c1 == 0 && hr2 - hr1 == (long)napp * N_TOK,
              "(z) B2 %s: the rows equal the host router's byte for byte at -b 64 and -b 1; at -b 64 %ld device router "
              "calls (want %d) and the host router %ld times (want 0); at -b 1 %ld device router calls (want 0) and the "
              "host router %ld times (want %d)", kn[f], c64, napp, hr1 - hr0, c1, hr2 - hr1, napp * N_TOK);
        free(a); free(a1); free(b);
        drop(gr); drop(gr1); drop(gn);
    }
    // R4.48.9 D1d.2b (ah), the second read's F4 and F3: the device-pointer cores (the attention block, the expert
    // body, the message steps) called on PRIVATE device scratch (RUNNER_INKLING2_CUDA_TEST_DEVFORM=1: the host forms
    // upload there, not into the handle's buffers; a sliding layer's shared q / k / v input as one pointer): on each
    // dense tiny file at -b 64 (the device router) and -b 1 (one position: the host router's body), the rows
    // byte-identical to the normal path; the seam's calls on its handle equal the block / message-step calls the
    // instance ran and the body's are > 0; none on the normal handle. F3: at levels 2 / 3 / 4 one core at a time sees
    // a short buffer and must REFUSE it (the forward fails), never run or grow it.
    {
        static const int bs[2] = { 64, 1 };
        static const char *const fname[5] = { "", "F32", "BF16", "Q8_0", "F16" };
        for (int f = 1; f <= 4; f++)
            for (int k = 0; k < 2; k++) {
                model_t *g = load(argv[f], true, false, bs[k]);
                const void *hv = NULL;
                char pl = 0;
                size_t need = 0;
                long c0[3] = { -1, -1, -1 }, c1[3] = { -1, -1, -1 };
                float *a = g ? rows(g) : NULL;
                const int l0 = g && model_inkling2_cuda_placement(g, &pl, &need, &hv) ? gpu_ink2_test_devform((gpu_ink2 *)(uintptr_t)hv, c0) : -9;
                drop(g);
                plat_setenv("RUNNER_INKLING2_CUDA_TEST_DEVFORM", "1");
                model_t *d = load(argv[f], true, false, bs[k]);
                plat_setenv("RUNNER_INKLING2_CUDA_TEST_DEVFORM", "");
                float *b = d ? rows(d) : NULL;
                hv = NULL;
                const int l1 = d && model_inkling2_cuda_placement(d, &pl, &need, &hv) ? gpu_ink2_test_devform((gpu_ink2 *)(uintptr_t)hv, c1) : -9;
                const long nblk = d ? model_inkling2_cuda_block_calls(d) : -1, nmsg = d ? model_inkling2_cuda_msg_calls(d) : -1;
                const size_t n = d ? (size_t)N_TOK * (size_t)d->n_vocab : 0;
                const bool same = a && b && !memcmp(a, b, sizeof(float) * n);
                // (the F16 file runs 2a's path, no block calls (-1), and no device message steps: its counts 0; the
                // other three files run every kind)
                const bool every = f != 4;
                CHECK(same && l0 == 0 && c0[0] == 0 && c0[1] == 0 && c0[2] == 0 && l1 == 1 && c1[1] > 0 &&
                      c1[0] == (nblk > 0 ? nblk : 0) && c1[2] == (nmsg > 0 ? nmsg : 0) && (!every || (nblk > 0 && nmsg > 0)),
                      "(ah) the device-pointer cores on private scratch, %s at -b %d: rows byte-identical to the normal "
                      "path (%s); seam level %d / %d (want 0 / 1); its calls block %ld (of %ld), body %ld, message steps "
                      "%ld (of %ld); on the normal handle %ld / %ld / %ld (want 0)", fname[f], bs[k], same ? "yes" : "no",
                      l0, l1, c1[0], nblk, c1[1], c1[2], nmsg, c0[0], c0[1], c0[2]);
                free(a); free(b);
                drop(d);
            }
        static const char *const lvn[3] = { "the block's aq", "the expert body's exe", "the message steps' mgh" };
        for (int lv = 2; lv <= 4; lv++) {
            char v[2] = { (char)('0' + lv), 0 };
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_DEVFORM", v);
            model_t *d = load(argv[2], true, false, 64);
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_DEVFORM", "");
            float *r = d ? rows(d) : NULL;
            CHECK(d && !r, "(ah) F3: with %s short for its core (level %d), the forward is refused (%s)", lvn[lv - 2], lv,
                  !d ? "the load FAILED" : r ? "it RAN" : "refused");
            free(r);
            drop(d);
        }
    }
    // R4.48.9 D1d.3b (aj): the test-enabled RESIDENT decode step against the same
    // file's instance without it, over one sequence that crosses between the two forms: a prefill of 10, 8 decode
    // steps, a chunk of 4 (the post convolutions' histories down to the host first, up after), a step (they went up
    // right), then a step the step must decline (the selection observer is on: the device's histories down first). Every
    // row returned byte-identical to the control's; the step counter 9; the handle's host transfers 3 a step (the
    // embedding row and the position up, the logits row down) and 0 inside the applications' loop. The F16 file runs
    // 2a's path (no block calls): its instance has no step (counter -1), its rows unchanged.
    {
        static const struct { int p0, n; bool obs; } seq[] = {
            { 0, 10, false }, { 10, 1, false }, { 11, 1, false }, { 12, 1, false }, { 13, 1, false }, { 14, 1, false },
            { 15, 1, false }, { 16, 1, false }, { 17, 1, false }, { 18, 4, false }, { 22, 1, false }, { 23, 1, true } };
        const int ns = (int)(sizeof seq / sizeof *seq);
        static const char *const fname[5] = { "", "F32", "BF16", "Q8_0", "F16" };
        for (int f = 1; f <= 4; f++) {
            model_t *c0 = load(argv[f], true, false, 64);   // the control: no resident step (the file's setting)
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "1");
            model_t *rs = load(argv[f], true, false, 64);   // the test-enabled step
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
            const size_t V = c0 ? (size_t)c0->n_vocab : 0;
            long nd = 0, bad = 0;
            int first = -1;
            for (int k = 0; c0 && rs && k < ns; k++) {
                if (seq[k].obs) ink2_set_sel_observer(obs_fn, NULL);
                const float *a = model_inkling2_forward(c0, PROMPT + seq[k].p0, seq[k].n, seq[k].p0, true, false);
                float *ac = a ? malloc(sizeof(float) * V) : NULL;
                if (ac) memcpy(ac, a, sizeof(float) * V);
                const float *b = model_inkling2_forward(rs, PROMPT + seq[k].p0, seq[k].n, seq[k].p0, true, false);
                if (seq[k].obs) ink2_set_sel_observer(NULL, NULL);
                if (!ac || !b) bad++;
                else if (memcmp(ac, b, sizeof(float) * V)) { nd++; if (first < 0) first = k; }
                free(ac);
            }
            const long steps = rs ? model_inkling2_cuda_step_calls(rs) : -2;
            const void *hv = NULL;
            char pl = 0;
            size_t need = 0;
            long st[3] = { -1, -1, -1 };
            if (rs && model_inkling2_cuda_placement(rs, &pl, &need, &hv)) gpu_ink2_test_step_stats((gpu_ink2 *)(uintptr_t)hv, st);
            const bool has = f != 4;
            CHECK(c0 && rs && bad == 0 && nd == 0 && (has ? steps == 9 && st[0] == 9 && st[1] == 27 && st[2] == 0 : steps == -1),
                  "(aj) the resident decode step, %s: %d forwards (a prefill, 8 steps, a chunk, a step, a declined step) "
                  "byte-identical to the control's (%ld differ, the first at forward %d; %ld failed); steps %ld (want %s); "
                  "host transfers %ld (want 27: 3 a step), inside the applications' loop %ld (want 0)", fname[f], ns, nd,
                  first, bad, steps, has ? "9" : "-1: no step", st[1], st[2]);
            // and a sequence of single steps FROM POSITION 0 (the step begins the sequence itself: the case -b 1 takes)
            long nd0 = 0, bad0 = 0;
            int first0 = -1;
            for (int p = 0; c0 && rs && p < N_TOK; p++) {
                const float *a = model_inkling2_forward(c0, PROMPT + p, 1, p, true, false);
                float *ac = a ? malloc(sizeof(float) * V) : NULL;
                if (ac) memcpy(ac, a, sizeof(float) * V);
                const float *b = model_inkling2_forward(rs, PROMPT + p, 1, p, true, false);
                if (!ac || !b) bad0++;
                else if (memcmp(ac, b, sizeof(float) * V)) { nd0++; if (first0 < 0) first0 = p; }
                free(ac);
            }
            CHECK(c0 && rs && nd0 == 0 && bad0 == 0, "(aj) the resident decode step, %s, single steps from position 0: %ld of "
                  "%d positions differ from the control's (the first at position %d; %ld failed; want 0)", fname[f], nd0,
                  N_TOK, first0, bad0);
            drop(c0); drop(rs);
        }
    }
    // R4.48.9 D1d.3b (ak), the second read's F1: the step holds the shared handle's lock for the WHOLE step, so two
    // instances of one file (one device copy, its scratch shared) stepping at once from two threads each get their own
    // rows: at -b 1 every position is a resident step; a control instance of the same copy runs alone first; then two
    // instances run 4 sequences each concurrently. Every one of their 8 row sets byte-identical to the control's, the
    // three on one handle, and each concurrent instance's step counter 4 x 24.
    {
        model_t *nr = load(argv[2], true, false, 1);   // -b 1 WITHOUT the step (the file's setting): the bytes to match
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "1");
        model_t *c = load(argv[2], true, false, 1), *a = load(argv[2], true, false, 1), *b = load(argv[2], true, false, 1);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
        float *ref = c ? rows(c) : NULL, *nref = nr ? rows(nr) : NULL;
        CHECK(ref && nref && !memcmp(ref, nref, sizeof(float) * (size_t)N_TOK * (size_t)c->n_vocab) &&
              model_inkling2_cuda_step_calls(c) == N_TOK && model_inkling2_cuda_step_calls(nr) == -1,
              "(ak) at -b 1 the resident step's rows (every position a step from 0) equal the non-resident route's byte for "
              "byte (%s); steps %ld / %ld (want %d / -1)", ref && nref && !memcmp(ref, nref, sizeof(float) * (size_t)N_TOK *
              (size_t)c->n_vocab) ? "yes" : "NO", c ? model_inkling2_cuda_step_calls(c) : -2,
              nr ? model_inkling2_cuda_step_calls(nr) : -2, N_TOK);
        free(nref); drop(nr);
        par_job ja = { a, { 0 } }, jb = { b, { 0 } };
        pthread_t ta, tb;
        const bool st = ref && a && b && !pthread_create(&ta, NULL, par_run, &ja) && !pthread_create(&tb, NULL, par_run, &jb);
        if (st) { pthread_join(ta, NULL); pthread_join(tb, NULL); }
        const size_t n = c ? (size_t)N_TOK * (size_t)c->n_vocab : 0;
        int same = 0;
        for (int k = 0; st && k < 4; k++) {
            same += ja.out[k] && !memcmp(ja.out[k], ref, sizeof(float) * n);
            same += jb.out[k] && !memcmp(jb.out[k], ref, sizeof(float) * n);
        }
        const void *hc = NULL, *ha = NULL, *hb = NULL;
        char pl = 0;
        size_t need = 0;
        if (c) model_inkling2_cuda_placement(c, &pl, &need, &hc);
        if (a) model_inkling2_cuda_placement(a, &pl, &need, &ha);
        if (b) model_inkling2_cuda_placement(b, &pl, &need, &hb);
        const long sa = a ? model_inkling2_cuda_step_calls(a) : -2, sb = b ? model_inkling2_cuda_step_calls(b) : -2;
        CHECK(st && same == 8 && hc && hc == ha && ha == hb && sa == 4 * N_TOK && sb == 4 * N_TOK,
              "(ak) two instances stepping at once on one device copy (BF16, -b 1): %d of 8 row sets byte-identical to "
              "the control's (want 8); one handle: %s; steps %ld / %ld (want %d each)", same,
              hc && hc == ha && ha == hb ? "yes" : "NO", sa, sb, 4 * N_TOK);
        for (int k = 0; k < 4; k++) { free(ja.out[k]); free(jb.out[k]); }
        free(ref);
        drop(a); drop(b); drop(c);
    }
    // R4.48.9 D1d.3b (ak2), the stage-3 read's F3: one slot's PREFILL (its non-resident chunks, then the post
    // convolutions' host-to-device sync) interleaved with another slot's resident STEPS on ONE device copy (both at
    // -b 64: a server's slots share their -b). Slot A runs the prompt as one chunk (rows); slot B runs it one position a
    // call (every position a step); each alone first, then both at once from two threads, 4 sequences each. Every row
    // set byte-identical to its slot's alone run; one handle; B's steps 5 x 24, A's 0.
    {
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "1");
        model_t *a = load(argv[2], true, false, 64), *b = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
        float *ra = a ? rows(a) : NULL, *rb = b ? rows_steps(b) : NULL;
        par_job ja = { a, { 0 } }, jb = { b, { 0 } };
        pthread_t ta, tb;
        const bool st = ra && rb && !pthread_create(&ta, NULL, par_run, &ja) && !pthread_create(&tb, NULL, par_run_steps, &jb);
        if (st) { pthread_join(ta, NULL); pthread_join(tb, NULL); }
        const size_t n = a ? (size_t)N_TOK * (size_t)a->n_vocab : 0;
        int sa = 0, sb = 0;
        for (int k = 0; st && k < 4; k++) {
            sa += ja.out[k] && !memcmp(ja.out[k], ra, sizeof(float) * n);
            sb += jb.out[k] && !memcmp(jb.out[k], rb, sizeof(float) * n);
        }
        const void *ha = NULL, *hb = NULL;
        char pl = 0;
        size_t need = 0;
        if (a) model_inkling2_cuda_placement(a, &pl, &need, &ha);
        if (b) model_inkling2_cuda_placement(b, &pl, &need, &hb);
        const long na = a ? model_inkling2_cuda_step_calls(a) : -2, nb = b ? model_inkling2_cuda_step_calls(b) : -2;
        CHECK(st && sa == 4 && sb == 4 && ha && ha == hb && na == 0 && nb == 5 * N_TOK,
              "(ak2) one slot's prefill (chunks + the post-convolution sync) beside another's resident steps on one copy "
              "(BF16, -b 64): A %d / 4, B %d / 4 row sets byte-identical to each alone (want 4 / 4); one handle: %s; steps "
              "A %ld (want 0), B %ld (want %d)", sa, sb, ha && ha == hb ? "yes" : "NO", na, nb, 5 * N_TOK);
        for (int k = 0; k < 4; k++) { free(ja.out[k]); free(jb.out[k]); }
        free(ra); free(rb);
        drop(a); drop(b);
    }
    // R4.48.9 D1d.3b (al), the stage-3 read's F2: the resident step's FAILURE path with the step on (every other op's
    // injection runs step-off, and at T == 1 the step replaces those ops): RUNNER_INKLING2_CUDA_TEST_STEP_FAIL=2 fails
    // the third step attempt. Single steps from 0: positions 0 and 1 give rows, position 2's forward is refused, and the
    // instance refuses every forward after (its device failed: never a CPU row in its place)
    {
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "1");
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP_FAIL", "2");
        model_t *g = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP_FAIL", "");
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
        const bool on = g && model_inkling2_cuda_step_calls(g) >= 0;
        const float *s0 = on ? model_inkling2_forward(g, PROMPT, 1, 0, true, false) : NULL;
        const float *s1 = s0 ? model_inkling2_forward(g, PROMPT + 1, 1, 1, true, false) : NULL;
        const float *s2 = s1 ? model_inkling2_forward(g, PROMPT + 2, 1, 2, true, false) : NULL;
        const float *s3 = s1 ? model_inkling2_forward(g, PROMPT, 4, 0, true, false) : NULL;   // a chunk: refused too
        CHECK(on && s0 && s1 && !s2 && !s3 && model_inkling2_cuda_step_calls(g) == 2,
              "(al) a failed resident step (step on, the third attempt injected): positions 0 / 1 %s / %s, position 2 %s, "
              "the next forward (a chunk from 0) %s; steps %ld (want 2)", s0 ? "rows" : "REFUSED", s1 ? "rows" : "REFUSED",
              s2 ? "GAVE ROWS" : "refused", s3 ? "GAVE ROWS" : "refused", g ? model_inkling2_cuda_step_calls(g) : -2);
        drop(g);
    }
    // R4.48.9 D1d.1 (af): the decode step's remaining ops on the device, each against the host function the forward
    // runs (inkling2.c's own, through its TEST-ONLY wrappers) on the same inputs, BIT FOR BIT (NaN by its bits), the
    // host with the CPU's FTZ / DAZ off (the device never flushes; D1a's tanh check): the RMS norm rows (weighted and
    // not; a zero row, a row of huge values, subnormals), the depth attention (the block reads' 1 and 3 queries and
    // the message input's 4, 1 to 26 states, a zero state), the short convolution with its history and store (a
    // prefill without history, chunks continuing a sequence, decode steps around the ring), the residual add and the
    // head's softcap (huge, small, zero, signed).
    {
        uint32_t seed = 4211u;
#define RNDF() (seed = seed * 1664525u + 1013904223u, (float)((int)(seed >> 9) % 2001 - 1000) / 1000.0f)
        gpu_ink2 *h = gpu_ink2_bind();
#if defined(__x86_64__) || defined(__i386__)
        const unsigned csr = _mm_getcsr();
#define FTZ_OFF() _mm_setcsr(csr & ~0x8040u)
#define FTZ_BACK() _mm_setcsr(csr)
#else
#define FTZ_OFF() ((void)0)
#define FTZ_BACK() ((void)0)
#endif
        // the norm rows (R4.48.9.3: one block a row, the row staged in tiles of INK2_NORM_TILE = 1024 by a block of
        // 256 threads: the lengths around one block's width and around the tile, beside the real width 2304)
        static const int nh[] = { 64, 255, 256, 257, 1023, 1024, 1025, 2304 };
        for (size_t hk = 0; hk < sizeof nh / sizeof *nh; hk++) {
            const int H = nh[hk], R = 6;
            float *x = malloc(sizeof(float) * (size_t)R * H), *wt = malloc(sizeof(float) * (size_t)H);
            float *yd = malloc(sizeof(float) * (size_t)R * H), *yh = malloc(sizeof(float) * (size_t)R * H);
            for (int i = 0; i < R * H; i++) x[i] = RNDF();
            for (int i = 0; i < H; i++) { x[i] = 0.0f; x[H + i] = 3.0e18f * RNDF(); x[2 * H + i] = 1e-39f * RNDF(); wt[i] = RNDF(); }
            for (int wk = 0; wk < 2; wk++) {
                const float *wp = wk ? wt : NULL;
                const float eps = wk ? 1e-5f : 1e-6f;
                const bool ran = h && gpu_ink2_test_rms_rows(h, x, wp, yd, R, H, eps);
                FTZ_OFF();
                for (int r = 0; r < R; r++) ink2_test_rms_norm(x + (size_t)r * H, H, eps, wp, yh + (size_t)r * H);
                FTZ_BACK();
                long nd = 0;
                for (int i = 0; ran && i < R * H; i++) nd += !same_f(yd[i], yh[i]);
                CHECK(ran && nd == 0, "(af) the RMS norm rows (%s, H %d, 6 rows: zero, huge, subnormal, random): %ld of %d "
                      "differ from the host's (want 0)", wk ? "weighted" : "unweighted", H, nd, R * H);
            }
            free(x); free(wt); free(yd); free(yh);
        }
        // the depth attention
        // (D1d.2b, the second read's F6: lay 1 the [T][nq][H] output layout beside [nq][T][H]; qs 60 spreads a query's
        // scores past 104, so some weights underflow to subnormals and to 0, each checked by the scores' spread)
        static const struct { int nq, n_kv, H, T, lay; float qs; } dc[] = {
            { 1, 1, 2304, 1, 0, 0.1f }, { 3, 7, 2304, 1, 0, 0.1f }, { 4, 26, 2304, 3, 0, 0.1f }, { 1, 13, 64, 5, 0, 0.1f },
            { 4, 2, 64, 1, 0, 0.1f }, { 3, 7, 2304, 2, 1, 0.1f }, { 4, 26, 2304, 3, 0, 60.0f }, { 1, 13, 64, 5, 1, 60.0f } };
        for (size_t k = 0; k < sizeof dc / sizeof *dc; k++) {
            const int nq = dc[k].nq, nkv = dc[k].n_kv, H = dc[k].H, T = dc[k].T, lay = dc[k].lay;
            float *q = malloc(sizeof(float) * (size_t)nq * H), *st = malloc(sizeof(float) * (size_t)T * nkv * H);
            float *od = malloc(sizeof(float) * (size_t)nq * T * H), *oh = malloc(sizeof(float) * (size_t)nq * T * H);
            for (int i = 0; i < nq * H; i++) q[i] = dc[k].qs * RNDF();
            for (int i = 0; i < T * nkv * H; i++) st[i] = RNDF();
            if (nkv > 1) memset(st, 0, sizeof(float) * (size_t)H);   // a zero state (its norm 0 / sqrt(eps))
            const float scale = ink2_inv_sqrt(H);
            // the widest spread of one query's scores at one position (float64, the states normed as the op does)
            double spread = 0;
            for (int t = 0; t < T; t++)
                for (int i = 0; i < nq; i++) {
                    double lo = 1e300, hi = -1e300;
                    for (int j = 0; j < nkv; j++) {
                        const float *sj = st + ((size_t)t * nkv + j) * H;
                        double ss = 0, d = 0;
                        for (int u = 0; u < H; u++) { ss += (double)sj[u] * sj[u]; d += (double)q[(size_t)i * H + u] * sj[u]; }
                        const double s_ = scale * d / sqrt(ss / H + 1e-6);
                        if (s_ < lo) lo = s_;
                        if (s_ > hi) hi = s_;
                    }
                    if (hi - lo > spread) spread = hi - lo;
                }
            const int ois = lay ? H : T * H, ots = lay ? nq * H : H;
            const bool ran = h && gpu_ink2_test_depth_attn(h, q, nq, st, nkv, H, T, scale, od, ois, ots);
            int hb = 0;
            FTZ_OFF();
            for (int t = 0; t < T; t++) {
                float *tmp = malloc(sizeof(float) * (size_t)nq * H);
                hb |= !tmp || ink2_test_depth_attn(q, nq, st + (size_t)t * nkv * H, nkv, H, tmp);
                for (int i = 0; tmp && i < nq; i++)
                    memcpy(oh + (size_t)i * ois + (size_t)t * ots, tmp + (size_t)i * H, sizeof(float) * H);
                free(tmp);
            }
            FTZ_BACK();
            long nd = 0;
            for (int i = 0; ran && !hb && i < nq * T * H; i++) nd += !same_f(od[i], oh[i]);
            const bool spread_ok = dc[k].qs < 1.0f || spread > 104.0;
            CHECK(ran && !hb && nd == 0 && spread_ok, "(af) the depth attention (%d queries, %d states, H %d, %d positions, "
                  "layout %s, scores spread %.1f%s): %ld of %d differ from the host's (want 0)", nq, nkv, H, T,
                  lay ? "[T][nq][H]" : "[nq][T][H]", spread, dc[k].qs < 1.0f ? "" : " (want > 104: weights underflow)", nd,
                  nq * T * H);
            free(q); free(st); free(od); free(oh);
        }
        // (am) R4.48.9.3: the resident step's INDEXED depth read (k_ink2_depth_attn_ix, its scores through shared memory
        // in tiles sized by the state count) against the host's depth attention over the same states in the list's
        // order, bit for bit: one tile, a tile and a one-element tail, several tiles with a tail, the floor tile of 32
        // (257 states), a list that skips and repeats pool rows, a zero state, and the spread whose weights underflow.
        // A lone state's weight is 1 and 0.1-scaled queries leave too little spread for a score's last bits to reach the
        // output, so the one-element tail and the single tile also run with several states at qs 0.9 (R4.48.9.3 F1)
        static const struct { int nq, n_kv, n_pool, H; float qs; } ic[] = {
            { 1, 1, 3, 1025, 0.1f }, { 1, 5, 5, 1024, 0.1f }, { 3, 12, 12, 1023, 0.1f }, { 3, 7, 9, 2304, 0.1f },
            { 4, 26, 30, 2304, 0.1f }, { 4, 40, 41, 4096, 0.1f }, { 1, 257, 260, 64, 0.1f }, { 4, 26, 30, 2304, 60.0f },
            { 1, 3, 4, 1025, 0.9f }, { 1, 5, 5, 1024, 0.9f } };
        for (size_t k = 0; k < sizeof ic / sizeof *ic; k++) {
            const int nq = ic[k].nq, nkv = ic[k].n_kv, np = ic[k].n_pool, H = ic[k].H;
            float *q = malloc(sizeof(float) * (size_t)nq * H), *pool = malloc(sizeof(float) * (size_t)np * H);
            float *sg = malloc(sizeof(float) * (size_t)nkv * H), *od = malloc(sizeof(float) * (size_t)nq * H);
            float *oh = malloc(sizeof(float) * (size_t)nq * H);
            int *ix = malloc(sizeof(int) * (size_t)nkv);
            for (int i = 0; i < nq * H; i++) q[i] = ic[k].qs * RNDF();
            for (int i = 0; i < np * H; i++) pool[i] = RNDF();
            memset(pool, 0, sizeof(float) * (size_t)H);   // pool row 0: a zero state
            for (int j = 0; j < nkv; j++) ix[j] = (int)(((size_t)j * 7 + (size_t)(np - 1)) % (size_t)np);   // skips, wraps
            if (nkv > 2) ix[nkv - 1] = ix[0];   // a repeated row
            for (int j = 0; j < nkv; j++) memcpy(sg + (size_t)j * H, pool + (size_t)ix[j] * H, sizeof(float) * H);
            bool zero = false;
            for (int j = 0; j < nkv; j++) zero |= ix[j] == 0;
            const float scale = ink2_inv_sqrt(H);
            double spread = 0;
            for (int i = 0; i < nq; i++) {
                double lo = 1e300, hi = -1e300;
                for (int j = 0; j < nkv; j++) {
                    const float *sj = sg + (size_t)j * H;
                    double ss = 0, d = 0;
                    for (int u = 0; u < H; u++) { ss += (double)sj[u] * sj[u]; d += (double)q[(size_t)i * H + u] * sj[u]; }
                    const double s_ = scale * d / sqrt(ss / H + 1e-6);
                    if (s_ < lo) lo = s_;
                    if (s_ > hi) hi = s_;
                }
                if (hi - lo > spread) spread = hi - lo;
            }
            const bool ran = h && gpu_ink2_test_depth_attn_ix(h, q, nq, pool, np, ix, nkv, H, scale, od);
            FTZ_OFF();
            const int hb = ink2_test_depth_attn(q, nq, sg, nkv, H, oh);
            FTZ_BACK();
            long nd = 0;
            for (int i = 0; ran && !hb && i < nq * H; i++) nd += !same_f(od[i], oh[i]);
            const bool spread_ok = ic[k].qs < 1.0f || spread > 104.0;
            const bool zero_ok = nkv < 3 || zero || ic[k].qs > 0.5f;   // the qs 0.9 cases are the score path's, not the zero state's
            CHECK(ran && !hb && nd == 0 && spread_ok && zero_ok, "(am) the step's indexed depth read (%d queries, "
                  "%d of %d pool states%s, H %d, scores spread %.1f%s): %ld of %d differ from the host's (want 0)", nq, nkv,
                  np, zero ? " with the zero state" : "", H, spread, ic[k].qs < 1.0f ? "" : " (want > 104: weights underflow)",
                  nd, nq * H);
            free(q); free(pool); free(sg); free(od); free(oh); free(ix);
        }
        // the short convolution with its history: one sequence through chunks (a prefill, a chunk, decode steps
        // around the ring), the device's history carried between calls as the host's is
        {
            const int C = 2304, K = 4;
            float *cw = malloc(sizeof(float) * (size_t)C * K), *hd = calloc((size_t)(K - 1) * C, sizeof(float));
            float *hh = calloc((size_t)(K - 1) * C, sizeof(float));
            for (int i = 0; i < C * K; i++) cw[i] = RNDF();
            static const int chunks[] = { 5, 2, 1, 1, 1, 1, 3 };
            int p0 = 0;
            long nd = 0, nv = 0;
            bool ran = h != NULL;
            for (size_t c = 0; ran && c < sizeof chunks / sizeof *chunks; c++) {
                const int T = chunks[c];
                float *lin = malloc(sizeof(float) * (size_t)T * C), *od = malloc(sizeof(float) * (size_t)T * C);
                float *oh = malloc(sizeof(float) * (size_t)T * C);
                for (int i = 0; i < T * C; i++) lin[i] = RNDF();
                const float div = (float)sqrt((double)(K + 1));
                ran = gpu_ink2_test_short_conv(h, cw, C, K, T, lin, od, p0, hd, div);
                FTZ_OFF();
                ink2_test_short_conv(cw, C, K, T, lin, oh, p0, hh);
                FTZ_BACK();
                for (int i = 0; ran && i < T * C; i++) nd += !same_f(od[i], oh[i]);
                for (int i = 0; ran && i < (K - 1) * C; i++) nd += !same_f(hd[i], hh[i]);
                nv += (long)T * C + (long)(K - 1) * C;
                p0 += T;
                free(lin); free(od); free(oh);
            }
            CHECK(ran && nd == 0, "(af) the short convolution with its history (C %d, K %d; chunks 5, 2, then decode steps "
                  "around the ring, then 3): %ld of %ld outputs and history values differ from the host's (want 0)", C, K, nd, nv);
            // F6: a prefill without history (hist NULL: p0 taken as 0, no store), at a nonzero p0 and at K 4 and 1
            for (int kk = 0; kk < 2; kk++) {
                const int K1 = kk ? 1 : K, T = 6;
                float *lin = malloc(sizeof(float) * (size_t)T * C), *od = malloc(sizeof(float) * (size_t)T * C);
                float *oh = malloc(sizeof(float) * (size_t)T * C);
                for (int i = 0; i < T * C; i++) lin[i] = RNDF();
                const float div = (float)sqrt((double)(K1 + 1));
                const bool r1 = h && gpu_ink2_test_short_conv(h, cw, C, K1, T, lin, od, 9, NULL, div);
                FTZ_OFF();
                ink2_test_short_conv(cw, C, K1, T, lin, oh, 9, NULL);
                FTZ_BACK();
                long n1 = 0;
                for (int i = 0; r1 && i < T * C; i++) n1 += !same_f(od[i], oh[i]);
                CHECK(r1 && n1 == 0, "(af) the short convolution without history (a prefill; C %d, K %d, T %d, p0 9 taken "
                      "as 0): %ld of %d differ from the host's (want 0)", C, K1, T, n1, T * C);
                free(lin); free(od); free(oh);
            }
            free(cw); free(hd); free(hh);
        }
        // the residual add and the softcap
        {
            enum { N = 4096 };
            static float a[N], b[N], sd[N], vd[N], vh[N];
            for (int i = 0; i < N; i++) { a[i] = RNDF(); b[i] = 1e-3f * RNDF(); vd[i] = vh[i] = 60.0f * RNDF(); }
            vd[0] = vh[0] = 0.0f; vd[1] = vh[1] = -0.0f; vd[2] = vh[2] = 1e30f; vd[3] = vh[3] = -1e30f; vd[4] = vh[4] = 1e-30f;
            // F6: subnormal inputs (the device never flushes; the host checked with FTZ / DAZ off)
            vd[5] = vh[5] = 1e-40f; vd[6] = vh[6] = -3e-42f; vd[7] = vh[7] = 1.4e-45f; a[8] = 2e-39f; b[8] = -1e-39f;
            const float cap = 30.0f;
            const bool ran = h && gpu_ink2_test_add_softcap(h, a, b, sd, vd, N, cap);
            long nd = 0;
            FTZ_OFF();
            for (int i = 0; ran && i < N; i++) {
                const float s_ = a[i] + b[i], c_ = ink2_test_softcap(vh[i], cap);
                nd += !same_f(sd[i], s_) + !same_f(vd[i], c_);
            }
            FTZ_BACK();
            CHECK(ran && nd == 0, "(af) the residual add and the softcap (cap 30, %d values; 0, -0, +-1e30, 1e-30, subnormals): %ld "
                  "differ from the host's (want 0)", N, nd);
        }
#undef FTZ_OFF
#undef FTZ_BACK
#undef RNDF
        gpu_ink2_free(h);
    }
    // D2 (k): the fused expert body equals the former per-expert launches bit for bit
    {
        static const struct { const char *what; int type, H, F, E, T, used, all, none; } xc[] = {
            { "NVFP4 at the real widths, one position, 8 of 16 experts (a decode step)", T_NVFP4, 2304, 1152, 16, 1, 8, -1, -1 },
            { "NVFP4, 37 positions, 4 experts each plus expert 1 at every position, expert 2 never", T_NVFP4, 256, 128, 16, 37, 4, 1, 2 },
            { "NVFP4, 300 positions, 8 of 16 each (2400 columns)", T_NVFP4, 256, 128, 16, 300, 8, -1, -1 },
            { "BF16 (no factors), 6 positions, 2 of 8 each", T_BF16, 256, 128, 8, 6, 2, -1, -1 },
            { "BF16 at the real widths, one position, 8 of 16 experts", T_BF16, 2304, 1152, 16, 1, 8, -1, -1 },
            // BF16 experts run per column whatever their column count (P1a's BF16 tile measured slower and went): these
            // hold that path to the reference at the counts where an NVFP4 expert tiles
            { "BF16, 300 positions, 8 of 16 each (~150 columns an expert)", T_BF16, 256, 128, 16, 300, 8, -1, -1 },
            { "BF16, 20 positions, 8 of 16 each plus expert 1 at every position", T_BF16, 256, 128, 16, 20, 8, 1, -1 },
            { "BF16, 16 positions, expert 3 at every position (16 columns)", T_BF16, 256, 128, 16, 16, 2, 3, -1 },
            { "BF16, 17 positions, expert 3 at every position (17 columns)", T_BF16, 256, 128, 16, 17, 2, 3, -1 },
            { "BF16 at the real widths, 64 positions, 8 of 16 each", T_BF16, 2304, 1152, 16, 64, 8, -1, -1 },
            // P1b: NVFP4 experts with at least 16 columns run as batched tiles too
            { "NVFP4, 16 positions, expert 3 at every position (exactly one full tile)", T_NVFP4, 256, 128, 16, 16, 2, 3, -1 },
            { "NVFP4, 17 positions, expert 3 at every position (a tile of 16 and one of 1)", T_NVFP4, 256, 128, 16, 17, 2, 3, -1 },
            { "NVFP4 at the real widths, 64 positions, 8 of 16 each", T_NVFP4, 2304, 1152, 16, 64, 8, -1, -1 },
            // R4.48.39 stage 2, experts (1): IQ3_S stacks (k_mvseg_iq3_s), per column at every count
            { "IQ3_S, 6 positions, 2 of 8 each", T_IQ3_S, 512, 256, 8, 6, 2, -1, -1 },
            { "IQ3_S, 20 positions, 4 of 8 each plus expert 1 at every position", T_IQ3_S, 512, 256, 8, 20, 4, 1, -1 },
            { "IQ3_S at gate_up's real width (H 2304; F 1280, as 1,152 is no IQ3_S row), one position, 8 of 16", T_IQ3_S,
              2304, 1280, 16, 1, 8, -1, -1 },
            // R4.48.39 stage 2, experts (2): IQ4_NL stacks (k_mvseg_iq4_nl), per column at every count
            { "IQ4_NL, 6 positions, 2 of 8 each", T_IQ4_NL, 512, 256, 8, 6, 2, -1, -1 },
            { "IQ4_NL, 20 positions, 4 of 8 each plus expert 1 at every position", T_IQ4_NL, 512, 256, 8, 20, 4, 1, -1 },
            { "IQ4_NL at the real widths (2304 -> 1152), one position, 8 of 16 experts", T_IQ4_NL, 2304, 1152, 16, 1, 8,
              -1, -1 },
            // R4.48.39 stage 2, experts (3): IQ4_XS stacks (k_mvseg_iq4_xs, k_gemv_iq4_xs's twin), per column
            { "IQ4_XS, 6 positions, 2 of 8 each", T_IQ4_XS, 512, 256, 8, 6, 2, -1, -1 },
            { "IQ4_XS, 20 positions, 4 of 8 each plus expert 1 at every position", T_IQ4_XS, 512, 256, 8, 20, 4, 1, -1 },
            { "IQ4_XS at gate_up's real width (H 2304; F 1280, as 1,152 is no IQ4_XS row), one position, 8 of 16",
              T_IQ4_XS, 2304, 1280, 16, 1, 8, -1, -1 },
            // R4.48.39 stage 2, experts (4): Q4_K stacks (k_mvseg_q4_K, k_gemv_q4_K's twin), per column
            { "Q4_K, 6 positions, 2 of 8 each", T_Q4_K, 512, 256, 8, 6, 2, -1, -1 },
            { "Q4_K at gate_up's real width (H 2304; F 1280, as 1,152 is no Q4_K row), one position, 8 of 16",
              T_Q4_K, 2304, 1280, 16, 1, 8, -1, -1 },
            // R4.48.39 stage 2, experts (5): Q5_0 stacks (k_mvseg_q5_0, k_mv_q5_0's twin), per column
            { "Q5_0, 6 positions, 2 of 8 each", T_Q5_0, 512, 256, 8, 6, 2, -1, -1 },
            { "Q5_0, 20 positions, 4 of 8 each plus expert 1 at every position", T_Q5_0, 512, 256, 8, 20, 4, 1, -1 },
            { "Q5_0 at the real widths (2304 -> 1152, down's real width), one position, 8 of 16 experts", T_Q5_0, 2304,
              1152, 16, 1, 8, -1, -1 },
        };
        for (size_t k = 0; k < sizeof xc / sizeof *xc; k++) {
            long nv = 0;
            const long d = exp_identity(xc[k].type, xc[k].H, xc[k].F, xc[k].E, xc[k].T, xc[k].used, xc[k].all, xc[k].none, &nv);
            CHECK(d == 0 && nv > 0, "(k) the fused expert body, %s: %ld of %ld values differ in their bits from the former "
                  "per-expert launches' (want 0)", xc[k].what, d, nv);
        }
    }
    // R4.48.47 stage B (x1), red first: the re-blocked NVFP4 expert tile (k_mvsegt_nvfp4) against the decode body
    // (k_mvseg_nvfp4, one launch a column) on the same inputs, every output bit for bit. Both of Inkling's NVFP4 stack
    // shapes (down 1152 -> 2304, gate_up 2304 -> 2304), a partial tile of rows (100) and a width of three rounds of
    // the decode's 32 lanes with a tail (4160: 65 blocks); seven experts of 1, 2, 7, 15, 16, 17 and 32 columns (full
    // and partial tiles); R4.48.33's hard inputs: rows of nibble 8 (this codebook's +0.0), all-zero blocks, the scale
    // codes 0x00 and 0x7F (both 0), subnormal scales; columns of zeros, of -0.0, of huge and subnormal values mixed;
    // the experts' factors given and not.
    {
        static const struct { int n_in, n_out; } sh[] = { { 1152, 2304 }, { 2304, 2304 }, { 1152, 100 }, { 4160, 72 } };
        static const int cnt[7] = { 1, 2, 7, 15, 16, 17, 32 };
        const int E = 7, ncol = 90;
        uint32_t seed = 4747u;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (size_t k = 0; k < sizeof sh / sizeof *sh; k++) {
            const int n_in = sh[k].n_in, n_out = sh[k].n_out, nb = n_in / 64;
            const size_t rb = (size_t)nb * 36, wn = (size_t)E * n_out * rb, yn = (size_t)ncol * n_out;
            unsigned char *w = malloc(wn);
            float *x = malloc(sizeof(float) * (size_t)ncol * n_in), *yt = malloc(sizeof(float) * yn);
            float *yr = malloc(sizeof(float) * yn), esc[7];
            if (!w || !x || !yt || !yr) { CHECK(0, "(x1) out of memory"); free(w); free(x); free(yt); free(yr); break; }
            for (size_t i = 0; i < wn; i++) w[i] = (unsigned char)RNDU();
            for (int e = 0; e < E; e++)
                for (int r = 0; r < n_out; r++)
                    for (int b = 0; b < nb; b++) {
                        unsigned char *blk = w + ((size_t)e * n_out + r) * rb + (size_t)b * 36;
                        const int rk = (r + 3 * e) % 6;   // 0 random, 1 nibble 8, 2 zero blocks, 3 subnormal scales
                        if (rk == 1) memset(blk + 4, 0x88, 32);
                        if (rk == 2 && (b & 1)) memset(blk, 0, 36);
                        if (rk == 3) for (int q = 0; q < 4; q++) blk[q] = (unsigned char)(RNDU() % 8);
                        if (rk >= 4) for (int q = 0; q < 4; q++) blk[q] = (unsigned char)(0x30 + RNDU() % 16);
                        if (rk == 0 && b == 0) { blk[0] = 0x00; blk[1] = 0x7F; }
                    }
            for (int c = 0; c < ncol; c++)
                for (int i = 0; i < n_in; i++) {
                    float v = (float)((int)(RNDU() % 2001u) - 1000) / 250.0f;
                    if (c % 11 == 1) v = 0.0f;
                    if (c % 11 == 2) v = -0.0f;
                    if (c % 11 == 3) v = (i % 3 == 0) ? 3.0e37f * v : (i % 3 == 1 ? 1.0e-39f * v : v);
                    x[(size_t)c * n_in + i] = v;
                }
            for (int e = 0; e < E; e++) esc[e] = 0.5f + 0.125f * (float)e;
            for (int wf = 0; wf < 2; wf++) {
                gpu_ink2 *h = gpu_ink2_bind();
                const bool ran = h && gpu_ink2_test_segt(h, T_NVFP4, w, n_in, n_out, E, wf ? esc : NULL, cnt, x, yt, yr,
                                                         NULL);
                long nd = 0;
                for (size_t i = 0; ran && i < yn; i++) nd += memcmp(yt + i, yr + i, 4) != 0;
                CHECK(ran && nd == 0, "(x1) the NVFP4 expert tile at %d -> %d (%d blocks a row), 90 columns in 7 experts "
                      "(1 ... 32), factors %s: %s; %ld of %zu outputs differ in their bits from the decode body's "
                      "(want 0)", n_in, n_out, nb, wf ? "given" : "none", ran ? "ran" : "did NOT run (no tile kernel?)",
                      nd, yn);
                gpu_ink2_free(h);
            }
            free(w); free(x); free(yt); free(yr);
        }
#undef RNDU
    }
    // R4.48.33 (ws): NVFP4's decode body (the route's k_mvseg_nvfp4_w, its block read as words) against the SHIPPED
    // k_mvseg_nvfp4 on the same inputs, every output bit for bit: Inkling's two NVFP4 stack shapes (gate_up 2304 ->
    // 2304, down 1152 -> 2304), a partial block of rows (100) and a width of three rounds of the decode's 32 lanes
    // with a tail (4160); three experts of 1, 2 and 5 columns; (x1)'s hard inputs (nibble 8, all-zero blocks, scale
    // codes 0x00 and 0x7F, subnormal scales; columns of zeros, of -0.0, of huge and subnormal values); factors given
    // and not. Both are device kernels, so even a NaN must match bit for bit.
    {
        static const struct { int n_in, n_out; } sh[] = { { 2304, 2304 }, { 1152, 2304 }, { 1152, 100 }, { 4160, 72 } };
        static const int cnt[3] = { 1, 2, 5 };
        const int E = 3, ncol = 8;
        uint32_t seed = 5151u;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (size_t k = 0; k < sizeof sh / sizeof *sh; k++) {
            const int n_in = sh[k].n_in, n_out = sh[k].n_out, nb = n_in / 64;
            const size_t rb = (size_t)nb * 36, wn = (size_t)E * n_out * rb, yn = (size_t)ncol * n_out;
            unsigned char *w = malloc(wn);
            float *x = malloc(sizeof(float) * (size_t)ncol * n_in), *yr = malloc(sizeof(float) * yn);
            float *ys = malloc(sizeof(float) * yn), esc[3];
            if (!w || !x || !yr || !ys) { CHECK(0, "(ws) out of memory"); free(w); free(x); free(yr); free(ys); break; }
            for (size_t i = 0; i < wn; i++) w[i] = (unsigned char)RNDU();
            for (int e = 0; e < E; e++)
                for (int r = 0; r < n_out; r++)
                    for (int b = 0; b < nb; b++) {
                        unsigned char *blk = w + ((size_t)e * n_out + r) * rb + (size_t)b * 36;
                        const int rk = (r + 3 * e) % 6;   // 0 random, 1 nibble 8, 2 zero blocks, 3 subnormal scales
                        if (rk == 1) memset(blk + 4, 0x88, 32);
                        if (rk == 2 && (b & 1)) memset(blk, 0, 36);
                        if (rk == 3) for (int q = 0; q < 4; q++) blk[q] = (unsigned char)(RNDU() % 8);
                        if (rk >= 4) for (int q = 0; q < 4; q++) blk[q] = (unsigned char)(0x30 + RNDU() % 16);
                        if (rk == 0 && b == 0) { blk[0] = 0x00; blk[1] = 0x7F; }
                    }
            for (int c = 0; c < ncol; c++)
                for (int i = 0; i < n_in; i++) {
                    float v = (float)((int)(RNDU() % 2001u) - 1000) / 250.0f;
                    if (c % 4 == 1) v = 0.0f;
                    if (c == 2) v = -0.0f;
                    if (c == 3) v = (i % 3 == 0) ? 3.0e37f * v : (i % 3 == 1 ? 1.0e-39f * v : v);
                    x[(size_t)c * n_in + i] = v;
                }
            for (int e = 0; e < E; e++) esc[e] = 0.5f + 0.125f * (float)e;
            for (int wf = 0; wf < 2; wf++) {
                gpu_ink2 *h = gpu_ink2_bind();
                const bool ran = h && gpu_ink2_test_seg_vs_shipped(h, w, n_in, n_out, E, wf ? esc : NULL, cnt, x, yr, ys);
                long nd = 0;
                for (size_t i = 0; ran && i < yn; i++) nd += memcmp(yr + i, ys + i, 4) != 0;
                CHECK(ran && nd == 0, "(ws) NVFP4's decode body at %d -> %d (%d blocks a row), 8 columns in 3 experts, "
                      "factors %s: %s; %ld of %zu outputs differ in their bits from the shipped k_mvseg_nvfp4's (want 0)",
                      n_in, n_out, nb, wf ? "given" : "none", ran ? "ran" : "did NOT run", nd, yn);
                gpu_ink2_free(h);
            }
            free(w); free(x); free(yr); free(ys);
        }
#undef RNDU
    }
    // R4.48.47.4 (n4), red first: the IQ4_NL expert tile (k_mvsegt_iq4_nl) against the decode body (k_mvseg_iq4_nl),
    // every output bit for bit (gpu_ink2_test_segt: the tile over the tables' tiles, the body one launch a column). At
    // Inkling's two stack shapes, gate_up 2304 -> 2304 (72 blocks of 32 a row) and down 1152 -> 2304 (36 blocks: a
    // second pass of 4 blocks over 32 lanes); seven experts of 1, 2, 15, 16, 17, 31 and 32 columns (1 to 32, the tiles'
    // tails at 15, 17 and 31); hard inputs: nibbles 0 and 15 everywhere, all-zero blocks, f16 scales +-65504, the
    // smallest and largest subnormals, +-0; columns of zeros, of -0.0, of huge (1e18) and subnormal values. And a
    // scaled IQ4_NL stack never tiles: it keeps the per-column body (k_mvseg_iq4_nl_s), as today.
    {
        static const struct { int n_in, n_out; } sh[] = { { 2304, 2304 }, { 1152, 2304 } };
        static const int cnt[7] = { 1, 2, 15, 16, 17, 31, 32 };
        static const unsigned short dsc[] = { 0x7BFF, 0xFBFF, 0x0001, 0x03FF, 0x0000, 0x8000, 0x3C00, 0x2E66 };
        const int E = 7, ncol = 114;
        uint32_t seed = 4747u;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (size_t k = 0; k < sizeof sh / sizeof *sh; k++) {
            const int n_in = sh[k].n_in, n_out = sh[k].n_out, nb = n_in / 32;
            const size_t rb = (size_t)nb * 18, wn = (size_t)E * n_out * rb, yn = (size_t)ncol * n_out;
            unsigned char *w = malloc(wn);
            float *x = malloc(sizeof(float) * (size_t)ncol * n_in), *yt = malloc(sizeof(float) * yn);
            float *yr = malloc(sizeof(float) * yn);
            if (!w || !x || !yt || !yr) { CHECK(0, "(n4) out of memory"); free(w); free(x); free(yt); free(yr); break; }
            for (size_t i = 0; i < wn; i++) w[i] = (unsigned char)RNDU();
            for (int e = 0; e < E; e++)
                for (int r = 0; r < n_out; r++)
                    for (int b = 0; b < nb; b++) {
                        unsigned char *blk = w + ((size_t)e * n_out + r) * rb + (size_t)b * 18;
                        const int rk = (r + 5 * e + b) % 9;
                        if (rk == 0) memset(blk + 2, 0x00, 16);   // nibble 0
                        if (rk == 1) memset(blk + 2, 0xFF, 16);   // nibble 15
                        if (rk == 2) memset(blk, 0, 18);          // an all-zero block
                        if (rk >= 3) {                            // a scale from the hard list, or an ordinary one
                            const unsigned short d = rk < 3 + (int)(sizeof dsc / sizeof *dsc) - 2 ? dsc[(rk - 3 + e) % 8]
                                                                                              : (unsigned short)(0x2000 + RNDU() % 0x1800);
                            blk[0] = (unsigned char)(d & 0xFF); blk[1] = (unsigned char)(d >> 8);
                        }
                    }
            for (int c = 0; c < ncol; c++)
                for (int i = 0; i < n_in; i++) {
                    float v = (float)((int)(RNDU() % 2001u) - 1000) / 250.0f;
                    if (c % 9 == 1) v = 0.0f;
                    if (c % 9 == 2) v = -0.0f;
                    if (c % 9 == 3) v = (i % 3 == 0) ? 1e18f * v : (i % 3 == 1 ? 1.0e-39f * v : v);
                    x[(size_t)c * n_in + i] = v;
                }
            gpu_ink2 *h = gpu_ink2_bind();
            const bool ran = h && gpu_ink2_test_segt(h, T_IQ4_NL, w, n_in, n_out, E, NULL, cnt, x, yt, yr, NULL);
            long nd = 0;
            for (size_t i = 0; ran && i < yn; i++) nd += memcmp(yt + i, yr + i, 4) != 0;
            CHECK(ran && nd == 0, "(n4) the IQ4_NL tile at %d -> %d (%d blocks of 32 a row), 114 columns in 7 experts of 1 "
                  "to 32: %s; %ld of %zu outputs differ in their bits from the decode body's (want 0)", n_in, n_out, nb,
                  ran ? "ran" : "did NOT run", nd, yn);
            CHECK(h && gpu_ink2_test_tiles(h, T_IQ4_NL, false) && !gpu_ink2_test_tiles(h, T_IQ4_NL, true),
                  "(n4) an unscaled IQ4_NL stack tiles (%d, want 1); a scaled one keeps the per-column body (%d, want 0)",
                  h ? gpu_ink2_test_tiles(h, T_IQ4_NL, false) : -1, h ? gpu_ink2_test_tiles(h, T_IQ4_NL, true) : -1);
            gpu_ink2_free(h);
            free(w); free(x); free(yt); free(yr);
        }
#undef RNDU
    }
    // R4.48.47 stage C (x2), red first: the IQ3_XXS expert tile (k_mvsegt_iq3_xxs) against the decode body
    // (k_mvseg_iq3_xxs, one launch a column), every output bit for bit. Inkling's gate_up shape (2304 -> 2304), a
    // partial tile of rows (100), the staged chunks' tails (768: 3 superblocks; 2560: 10; 4096: 16); seven experts of
    // 1, 2, 9, 15, 16, 17 and 32 columns; IQ3_XXS's hard inputs: the grid's edges (indices 0 and 255), all-zero
    // superblocks, the sign patterns 0 and 127, the scale nibbles 0 and 15, d at its extremes (the smallest
    // subnormal, 65504, -1, -0) and zero, -0.0, huge and subnormal activations. And (X2's live columns, red first)
    // the tile computes only its tiles' LIVE columns: its TEST-ONLY count equals the 92 live columns, not the 9
    // tiles' 144 slots (a 9-column expert's tile is 7 slots of padding).
    {
        static const struct { int n_in, n_out; } sh[] = { { 2304, 2304 }, { 2304, 100 }, { 768, 72 }, { 2560, 64 },
                                                          { 4096, 40 } };
        static const int cnt[7] = { 1, 2, 9, 15, 16, 17, 32 };
        static const uint16_t dx[4] = { 0x0001, 0x7BFF, 0xBC00, 0x8000 };
        const int E = 7, ncol = 92;
        uint32_t seed = 4848u;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (size_t k = 0; k < sizeof sh / sizeof *sh; k++) {
            const int n_in = sh[k].n_in, n_out = sh[k].n_out, nb = n_in / 256;
            const size_t rb = (size_t)nb * 98, wn = (size_t)E * n_out * rb, yn = (size_t)ncol * n_out;
            unsigned char *w = malloc(wn);
            float *x = malloc(sizeof(float) * (size_t)ncol * n_in), *yt = malloc(sizeof(float) * yn);
            float *yr = malloc(sizeof(float) * yn);
            if (!w || !x || !yt || !yr) { CHECK(0, "(x2) out of memory"); free(w); free(x); free(yt); free(yr); break; }
            for (size_t i = 0; i < wn; i++) w[i] = (unsigned char)RNDU();
            for (int e = 0; e < E; e++)
                for (int r = 0; r < n_out; r++)
                    for (int b = 0; b < nb; b++) {
                        unsigned char *blk = w + ((size_t)e * n_out + r) * rb + (size_t)b * 98;
                        const int rk = (r + 3 * e) % 6;
                        blk[1] = (unsigned char)(0x1c + RNDU() % 8);   // d a normal f16 near 0.01 unless below
                        if (rk == 1)   // the grid's edges
                            for (int q = 0; q < 64; q++) blk[2 + q] = (q & 1) ? 0xFF : 0x00;
                        if (rk == 2 && (b & 1)) memset(blk, 0, 98);   // an all-zero superblock
                        if (rk == 3)   // sign patterns 0 and 127, the scale nibbles 0 and 15
                            for (int g = 0; g < 8; g++) {
                                const uint32_t sg = (g & 1) ? 127u : 0u, aux = sg | sg << 7 | sg << 14 | sg << 21 |
                                                                         (uint32_t)((g & 2) ? 15 : 0) << 28;
                                memcpy(blk + 66 + 4 * g, &aux, 4);
                            }
                        if (rk == 4) memcpy(blk, &dx[b % 4], 2);   // d at its extremes
                    }
            for (int c = 0; c < ncol; c++)
                for (int i = 0; i < n_in; i++) {
                    float v = (float)((int)(RNDU() % 2001u) - 1000) / 250.0f;
                    if (c % 11 == 1) v = 0.0f;
                    if (c % 11 == 2) v = -0.0f;
                    if (c % 11 == 3) v = (i % 3 == 0) ? 3.0e37f * v : (i % 3 == 1 ? 1.0e-39f * v : v);
                    x[(size_t)c * n_in + i] = v;
                }
            gpu_ink2 *h = gpu_ink2_bind();
            long tc = -1;
            const bool ran = h && gpu_ink2_test_segt(h, T_IQ3_XXS, w, n_in, n_out, E, NULL, cnt, x, yt, yr, &tc);
            long nd = 0;
            for (size_t i = 0; ran && i < yn; i++) nd += memcmp(yt + i, yr + i, 4) != 0;
            CHECK(ran && nd == 0, "(x2) the IQ3_XXS expert tile at %d -> %d (%d superblocks a row), 92 columns in "
                  "7 experts (1 ... 32): %s; %ld of %zu outputs differ in their bits from the decode body's (want 0)",
                  n_in, n_out, nb, ran ? "ran" : "did NOT run (no tile kernel?)", nd, yn);
            CHECK(ran && tc == ncol, "(x2) the IQ3_XXS expert tile at %d -> %d computes only its tiles' live columns: "
                  "%ld (want %d; 9 tiles of 16 would be 144)", n_in, n_out, tc, ncol);
            gpu_ink2_free(h);
            free(w); free(x); free(yt); free(yr);
        }
#undef RNDU
    }
    // D1d.3a (ai), ruling (i)'s red-first bar: the device-routed body's BOUNDED launches byte-identical to its SIZED
    // ones at T = 1, 17 and 64 (rows, choices, margins), NVFP4 and BF16, at the real widths and at Inkling's 128
    // experts; the bounded call reads no count back to the host (0 readbacks), the sized one reads one; at T 64 the
    // NVFP4 case's tiled launches are live (experts with 16+ columns)
    {
        static const struct { int type, H, F, E, K, T; } rc[] = {
            { T_NVFP4, 2304, 1152, 16, 8, 1 }, { T_NVFP4, 2304, 1152, 16, 8, 17 }, { T_NVFP4, 2304, 1152, 16, 8, 64 },
            { T_BF16, 2304, 1152, 16, 8, 1 }, { T_BF16, 2304, 1152, 16, 8, 17 }, { T_BF16, 2304, 1152, 16, 8, 64 },
            { T_NVFP4, 256, 128, 128, 8, 1 }, { T_NVFP4, 256, 128, 128, 8, 17 }, { T_NVFP4, 256, 128, 128, 8, 64 },
        };
        for (size_t k = 0; k < sizeof rc / sizeof *rc; k++) {
            long nv = 0, rs = -1, rbd = -1;
            int nt = 0;
            const long d = body_bounded_identity(rc[k].type, rc[k].H, rc[k].F, rc[k].E, rc[k].K, rc[k].T, &nv, &rs, &rbd, &nt);
            const bool tiles = rc[k].type == T_NVFP4 && rc[k].T == 64 && rc[k].E == 16;
            CHECK(d == 0 && nv > 0 && rs == 1 && rbd == 0 && (!tiles || nt > 0),
                  "(ai) the bounded expert body, %s H %d E %d K %d at T %d: %ld of %ld values differ from the sized "
                  "launches' (want 0); count readbacks sized %ld / bounded %ld (want 1 / 0); experts tiled %d%s",
                  rc[k].type == T_NVFP4 ? "NVFP4" : "BF16", rc[k].H, rc[k].E, rc[k].K, rc[k].T, d, nv, rs, rbd, nt,
                  tiles ? " (want > 0)" : "");
        }
    }
    // G2b 2a (n): gpu_ink2_attn against float64 on the host, by core_case below. Bar fixed before the run: 1e-4 of the
    // largest value, finite. A full layer over 1040 positions in one call (every key count 1..1040: around each
    // 32-key chunk); a sliding layer (window 40, ring 103) through chunks of 64, 8 and 64 that straddle the ring's
    // wraps at 103 and 206, then single steps; head_dim 32, 64 and 256 beside 128 (the range the kernel takes); GQA
    // (4 heads on 2 K/V heads), the bias within distance 16, sinks from -20 to +5
    {
        static const int c_full[] = { 1040 }, c_slide[] = { 64, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 64, 1, 1, 1, 1, 1, 1, 1, 1 };
        static const int c_small[] = { 70, 8, 8 }, c_mid[] = { 32, 8, 8, 8, 8, 32 }, c_wide[] = { 64, 1, 1 };
        static const int c_steps[40] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        static const int c_long[41] = { 1000, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        static const int c_long6[41] = { 600, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        static const struct { const char *what; int hd, global, window, R; const int *ch; int nch, nh, nkv; } cs[] = {
            { "a full layer, 1040 queries in one call (head_dim 128)", 128, 1, 40, 1100, c_full, 1, 0, 0 },
            { "a full layer, 40 single steps from position 0 (1..40 keys, head_dim 128)", 128, 1, 40, 64, c_steps, 40, 0, 0 },
            { "a full layer, 1000 positions then 40 single steps (1001..1040 keys, head_dim 128)", 128, 1, 40, 1100,
              c_long, 41, 0, 0 },
            { "a sliding layer (window 40, ring 103), chunks of 64, 8 and 64 across both of the ring's wraps, then single "
              "steps (head_dim 128)", 128, 0, 40, 103, c_slide, (int)(sizeof c_slide / sizeof *c_slide), 0, 0 },
            { "a full layer, head_dim 32", 32, 1, 40, 200, c_small, 3, 0, 0 },
            { "a sliding layer (window 16, ring 47), head_dim 64", 64, 0, 16, 47, c_mid, 6, 0, 0 },
            { "a full layer, head_dim 256", 256, 1, 40, 100, c_wide, 3, 0, 0 },
            // R4.48.64.20: Inkling 2 Mini's 3 heads a K/V head (6 on 2), single steps past the q8 and float32 tiles of
            // the one-query core (256 and 128 keys) and through a partial chunk; 8 on 2 (4 a K/V head, the core's
            // most); 10 on 2 (5: the pair, as before)
            { "a full layer, 6 heads on 2 K/V heads, 600 positions then 40 single steps (601..640 keys, head_dim 128)", 128,
              1, 40, 700, c_long6, 41, 6, 2 },
            { "a sliding layer (window 40, ring 103), 6 heads on 2 K/V heads, across the ring's wraps then single steps "
              "(head_dim 128)", 128, 0, 40, 103, c_slide, (int)(sizeof c_slide / sizeof *c_slide), 6, 2 },
            { "a full layer, 8 heads on 2 K/V heads, 40 single steps (head_dim 64)", 64, 1, 40, 64, c_steps, 40, 8, 2 },
            { "a full layer, 10 heads on 2 K/V heads, 64 positions then single steps (head_dim 32)", 32, 1, 40, 100, c_wide, 3,
              10, 2 },
        };
        const long tl0 = gpu_ink2_test_attn_tiles(NULL), dc0 = gpu_ink2_test_attn_dcores(NULL);
        for (size_t k = 0; k < sizeof cs / sizeof *cs; k++) {
            size_t nf = 0;
            long cmp = 0, nd = 0;
            core_nh = cs[k].nh ? cs[k].nh : 4;
            core_nkv = cs[k].nkv ? cs[k].nkv : 2;
            const double w = core_case(cs[k].hd, cs[k].global, cs[k].window, cs[k].R, cs[k].ch, cs[k].nch, &nf, &cmp, &nd);
            core_nh = 4;
            core_nkv = 2;
            CHECK(w <= 1e-4 && nf == 0 && cmp > 0, "(n) the device core, %s: within %.2e of the float64 sums, want <= 1e-4; "
                  "%zu not finite (%ld values)", cs[k].what, w, nf, cmp);
            CHECK(cmp > 0 && nd == 0, "(n) the device core, %s: %ld of %ld values differ in their bits from the reference "
                  "kernel's (the core before the decode fix; want 0)", cs[k].what, nd, cmp);
        }
        // R4.48.47 attention, red first: at T > 1 (head_dim <= 128) the logits run by query tiles, and the cases above
        // hold their bits to the reference kernel's
        const long tl1 = gpu_ink2_test_attn_tiles(NULL), dc1 = gpu_ink2_test_attn_dcores(NULL);
        CHECK(tl1 - tl0 > 0, "(n) the logits at T > 1 by query tiles: %ld tiled launches over the cases above (want > 0)",
              tl1 - tl0);
        // R4.48.64.20, red first: the single steps above (head_dim up to 128) run the one-query core by K/V head, and
        // the cases hold its bits to the reference kernel's
        CHECK(dc1 - dc0 > 0, "(n) the one-query core by K/V head: %ld launches over the cases above (want > 0)", dc1 - dc0);
    }
    // R4.48.8.5 (n8): the q8 rings' cores against the float32 ones over the round-tripped rows, bit for bit, on the
    // full and sliding cases above (the ring's wraps included), the production pair and the reference kernels both
    {
        static const int c_slide8[] = { 64, 8, 8, 8, 8, 8, 8, 8, 8, 64, 1, 1, 1, 1 }, c_full8[] = { 70, 8, 8, 1, 1 };
        static const int c_long8[] = { 300, 1, 1, 1, 1, 1, 1, 1, 1 };
        // R4.48.64.24 (the review's edges): single steps at 1,001, 1,002 and 1,003 keys (a partial last chunk,
        // neither a multiple of 32 nor of 128), then at 1,024 (the last tile of 128 whole) and 1,025 (one key in a
        // new tile)
        static const int c_edge8[] = { 1000, 1, 1, 1, 20, 1, 1 }, c_hw8[] = { 100, 1, 1, 1 };
        static const struct { const char *what; int hd, global, window, R; const int *ch; int nch, nh, nkv; } c8[] = {
            { "a sliding layer (window 40, ring 103) across the ring's wraps (head_dim 128)", 128, 0, 40, 103, c_slide8,
              (int)(sizeof c_slide8 / sizeof *c_slide8), 0, 0 },
            { "a full layer, head_dim 32", 32, 1, 40, 200, c_full8, (int)(sizeof c_full8 / sizeof *c_full8), 0, 0 },
            { "a full layer, head_dim 256", 256, 1, 40, 200, c_full8, (int)(sizeof c_full8 / sizeof *c_full8), 0, 0 },
            // R4.48.64.20: Inkling 2 Mini's shape, single steps past the q8 core's tile of 256 keys
            { "a full layer, 6 heads on 2 K/V heads, 300 positions then 8 single steps (head_dim 128)", 128, 1, 40, 400,
              c_long8, (int)(sizeof c_long8 / sizeof *c_long8), 6, 2 },
            { "a sliding layer (window 40, ring 103), 6 heads on 2 K/V heads, across the ring's wraps (head_dim 128)", 128,
              0, 40, 103, c_slide8, (int)(sizeof c_slide8 / sizeof *c_slide8), 6, 2 },
            // R4.48.64.24 (the review's edges): Inkling 2 Mini's shape (3 heads a K/V head: the logits' second
            // head absent for half the threads) at key counts with a partial last chunk; and the logits' halfword
            // path (head_dim other than 128) on a q8 ring with 3 heads a K/V head, 96 an odd number of blocks a head
            { "a full layer, 24 heads on 8 K/V heads, single steps at 1,001, 1,002, 1,003, 1,024 and 1,025 keys "
              "(head_dim 128)", 128, 1, 40, 1100, c_edge8, (int)(sizeof c_edge8 / sizeof *c_edge8), 24, 8 },
            { "a full layer, 6 heads on 2 K/V heads, single steps at 101 to 103 keys (head_dim 64, the halfword path)", 64,
              1, 40, 200, c_hw8, (int)(sizeof c_hw8 / sizeof *c_hw8), 6, 2 },
            { "a full layer, 6 heads on 2 K/V heads, single steps at 101 to 103 keys (head_dim 96, the halfword path)", 96,
              1, 40, 200, c_hw8, (int)(sizeof c_hw8 / sizeof *c_hw8), 6, 2 },
        };
        // R4.48.64.22.7: the cases twice, the wide q8 core off (the default) and on (RUNNER_INKLING2_CUDA_DECODE_WIDE=1,
        // read when each case's handle binds)
        const long e0 = gpu_ink2_test_attn_dcores(NULL);
        long wl[2] = { 0, 0 };
        char *dw_kept = env_keep("RUNNER_INKLING2_CUDA_DECODE_WIDE");   // R4.48.64.22.6.1: the arms set here
        for (int wide = 0; wide < 2; wide++) {
        const long w0 = gpu_ink2_test_attn_dcws(NULL);
        plat_setenv("RUNNER_INKLING2_CUDA_DECODE_WIDE", wide ? "1" : "0");   // R4.48.64.22.6: "0" is off
        for (size_t k = 0; k < sizeof c8 / sizeof *c8; k++) {
            long np = 0, nr = 0, cmp = 0, npr = 0;
            core_nh = c8[k].nh ? c8[k].nh : 4;
            core_nkv = c8[k].nkv ? c8[k].nkv : 2;
            const bool ran = core_case_q8(c8[k].hd, c8[k].global, c8[k].window, c8[k].R, c8[k].ch, c8[k].nch, &np, &nr, &cmp,
                                          &npr);
            core_nh = 4;
            core_nkv = 2;
            CHECK(ran && cmp > 0 && np == 0 && nr == 0, "(n8) the q8 ring's cores, %s: %ld (production) and %ld (reference) "
                  "of %ld values differ in their bits from the float32 kernels' over the round-tripped rows (want 0)",
                  c8[k].what, np, nr, cmp);
            // R4.48.64.20: and the production q8 core's from the reference q8 kernel's on the same ring
            CHECK(ran && cmp > 0 && npr == 0, "(n8) the q8 ring's production core%s, %s: %ld of %ld values differ in their "
                  "bits from the reference q8 kernel's (want 0)", wide ? " (the wide core on)" : "", c8[k].what, npr, cmp);
        }
        wl[wide] = gpu_ink2_test_attn_dcws(NULL) - w0;
        }
        env_put_back("RUNNER_INKLING2_CUDA_DECODE_WIDE", dw_kept);
        // R4.48.64.24: the single steps above (head_dim up to 128) ran the one-query core by K/V head
        const long e1 = gpu_ink2_test_attn_dcores(NULL);
        CHECK(e1 - e0 > 0, "(n8) the one-query core by K/V head: %ld launches over the cases above (want > 0)", e1 - e0);
        // R4.48.64.22.7: the wide q8 core only with the switch on, where the ring's rows are a multiple of 4 bytes (C a
        // multiple of 64)
        CHECK(wl[0] == 0 && wl[1] > 0, "(n8) the wide q8 core: %ld launches with the switch off (want 0), %ld on (want > 0)",
              wl[0], wl[1]);
    }
    // R4.48.64.20 (n10), the review's deep case: one query over 32,768 and 98,304 keys at Inkling 2 Mini's shape, float32 and
    // q8 rings, the one-query core by K/V head against the reference kernel, byte for byte
    {
        const long d0 = gpu_ink2_test_attn_dcores(NULL);
        for (int q8 = 0; q8 < 2; q8++)
            for (int nk = 32768; nk <= 98304; nk += 65536) {
                long nd = 0, cmp = 0;
                const bool ran = deep_case(q8, nk, 1, &nd, &cmp);
                CHECK(ran && cmp == 24 * 128 && nd == 0, "(n10) one query of a full layer over %d keys, a %s ring, 24 heads on 8 "
                      "K/V heads: %ld of %ld values differ in their bits from the reference kernel's (want 0)", nk,
                      q8 ? "q8" : "float32", nd, cmp);
            }
        const long d1 = gpu_ink2_test_attn_dcores(NULL);
        CHECK(d1 - d0 >= 4, "(n10) the deep queries ran the one-query core by K/V head: %ld launches (want >= 4)", d1 - d0);
    }
    // R4.48.64.22.7 (dc8): the wide q8 core on boundary rows (dcw_case): full layers at 37 keys (one partial tile),
    // 1,003 keys (a partial last chunk) and 98,304 keys (the depth it was made for); a sliding layer (window 1,024 over
    // a ring of 1,279 rows, the model's) at position 2,999, its keys across the ring's wrap. Against the old core and the
    // reference kernel, byte for byte; and the wide core ran each time
    {
        static const struct { const char *what; int nk, R, window, global; } cw[] = {
            { "a full layer, 37 keys", 37, 64, 37, 1 },
            { "a full layer, 1,003 keys", 1003, 1100, 1003, 1 },
            { "a full layer, 98,304 keys", 98304, 98304, 98304, 1 },
            { "a sliding layer (window 1,024, ring 1,279) at position 2,999, across the ring's wrap", 3000, 1279, 1024, 0 },
        };
        const long w0 = gpu_ink2_test_attn_dcws(NULL);
        for (size_t c = 0; c < sizeof cw / sizeof *cw; c++) {
            long nd_old = 0, nd_ref = 0, cmp = 0;
            const bool ran = dcw_case(cw[c].nk, cw[c].R, cw[c].window, cw[c].global, &nd_old, &nd_ref, &cmp);
            CHECK(ran && cmp == 24 * 128 && nd_old == 0 && nd_ref == 0, "(dc8) the wide q8 core on boundary rows, %s: %ld "
                  "(the old core) and %ld (the reference kernel) of %ld values differ in their bits (want 0)", cw[c].what,
                  nd_old, nd_ref, cmp);
        }
        const long w1 = gpu_ink2_test_attn_dcws(NULL);
        CHECK(w1 - w0 == (long)(sizeof cw / sizeof *cw), "(dc8) the boundary queries ran the wide q8 core: %ld launches "
              "(want %d: each query once, set on; the old core and the reference runs not)", w1 - w0, (int)(sizeof cw / sizeof *cw));
    }
    // R4.48.64.21 (pc): the core at T > 1 in two passes (head_dim 128, 3 heads a K/V head: Inkling 2 Mini's shape)
    // against the reference kernel, byte for byte, over float32 and q8 rings. A full layer in chunks of 256, 129, 17
    // and 2 (blocks of 16 queries cut short); sliding layers whose rows' own lo, where each row's 32-key chunks start,
    // sit 0 to 15 keys into their block's first tile (a block's tiles start at its first query's lo) and at every
    // residue of 32 over the chunks, so a chunk spans two tiles: window 40 over a ring of 103 (across both wraps) and
    // the model's window 1,024 over its ring of 1,279 (window - 1 + 256), in chunks across the window's start
    {
        static const int c_full[] = { 256, 129, 17, 2 }, c_s40[] = { 64, 8, 64, 17, 2, 64, 33 };
        static const int c_win[] = { 256, 256, 256, 256, 256, 129, 17 };
        static const struct { const char *what; int global, window, R; const int *ch; int nch, nh, nkv; } pc[] = {
            { "a full layer, 24 heads on 8 K/V heads, chunks of 256, 129, 17 and 2", 1, 40, 500, c_full,
              (int)(sizeof c_full / sizeof *c_full), 24, 8 },
            { "a sliding layer (window 40, ring 103), 6 heads on 2 K/V heads, chunks of 64, 8, 64, 17, 2, 64 and 33", 0, 40,
              103, c_s40, (int)(sizeof c_s40 / sizeof *c_s40), 6, 2 },
            { "a sliding layer (window 1,024, ring 1,279), 6 heads on 2 K/V heads, chunks of 256 across the window's "
              "start, then 129 and 17", 0, 1024, 1279, c_win, (int)(sizeof c_win / sizeof *c_win), 6, 2 },
        };
        const long p0c = gpu_ink2_test_attn_pcores(NULL);
        for (size_t k = 0; k < sizeof pc / sizeof *pc; k++) {
            size_t nf = 0;
            long cmp = 0, nd = 0, np = 0, nr = 0, cmp8 = 0, npr = 0;
            core_nh = pc[k].nh;
            core_nkv = pc[k].nkv;
            const double w = core_case(128, pc[k].global, pc[k].window, pc[k].R, pc[k].ch, pc[k].nch, &nf, &cmp, &nd);
            const bool ran8 = core_case_q8(128, pc[k].global, pc[k].window, pc[k].R, pc[k].ch, pc[k].nch, &np, &nr, &cmp8,
                                           &npr);
            core_nh = 4;
            core_nkv = 2;
            CHECK(w <= 1e-4 && nf == 0 && cmp > 0 && nd == 0, "(pc) the two-pass core, %s, a float32 ring: %ld of %ld values "
                  "differ in their bits from the reference kernel's (want 0); within %.2e of the float64 sums, %zu not "
                  "finite", pc[k].what, nd, cmp, w, nf);
            CHECK(ran8 && cmp8 > 0 && np == 0 && nr == 0 && npr == 0, "(pc) the two-pass core, %s, a q8 ring: %ld "
                  "(production) and %ld (reference) of %ld values differ from the float32 kernels' over the round-tripped "
                  "rows, %ld from the reference q8 kernel's (want 0)", pc[k].what, np, nr, cmp8, npr);
        }
        // red first: the chunks above ran the two-pass core
        const long p1c = gpu_ink2_test_attn_pcores(NULL);
        CHECK(p1c - p0c > 0, "(pc) the two-pass core at T > 1: %ld launches over the cases above (want > 0)", p1c - p0c);
    }
    // R4.48.64.21 (pc10): the deep case for the two-pass core: a chunk of 256 and one of 129 queries at the end of a
    // full layer of 32,768, 98,304 and (R4.48.64.46, the anchor of correctness above 100K) 196,608 keys, float32 and
    // q8 rings, against the reference kernel, byte for byte
    {
        static const int deep_nk[] = { 32768, 98304, 196608 };
        const long c0 = gpu_ink2_test_attn_pcores(NULL);
        for (int q8 = 0; q8 < 2; q8++)
            for (size_t z = 0; z < sizeof deep_nk / sizeof *deep_nk; z++)
                for (int tq = 256, nk = deep_nk[z]; tq >= 129; tq -= 127) {
                    long nd = 0, cmp = 0;
                    const bool ran = deep_case(q8, nk, tq, &nd, &cmp);
                    CHECK(ran && cmp == (long)tq * 24 * 128 && nd == 0, "(pc10) %d queries at the end of a full layer of %d "
                          "keys, a %s ring, 24 heads on 8 K/V heads: %ld of %ld values differ in their bits from the "
                          "reference kernel's (want 0)", tq, nk, q8 ? "q8" : "float32", nd, cmp);
                }
        const long c1 = gpu_ink2_test_attn_pcores(NULL);
        CHECK(c1 - c0 >= 12, "(pc10) the deep chunks ran the two-pass core: %ld launches (want >= 12)", c1 - c0);
    }
    // R4.48.64.21 (pc11), with the logits rung retired: the pair over the stored logits stays the path wherever the
    // two-pass core cannot run (another attention shape, a card refusing its shared memory). At depth its buffer, the
    // floor, holds fewer queries than a chunk: 129 queries at the end of a full layer of 98,304 keys run in groups (one
    // query a group at this depth). One case, under the switch, against the reference kernel, byte for byte
    {
        long nd = 0, cmp = 0;
        size_t alg = 0;
        const long c0 = gpu_ink2_test_attn_pcores(NULL);
        const bool ran = deep_case_x(true, 98304, 129, true, &nd, &cmp, &alg);
        const long c1 = gpu_ink2_test_attn_pcores(NULL);
        const size_t per_q = sizeof(float) * 24 * (size_t)98304;
        CHECK(ran && cmp == 129L * 24 * 128 && nd == 0 && c1 == c0 && alg / per_q < 129,
              "(pc11) the pair under the switch, 129 queries at the end of a full layer of 98,304 keys, a q8 ring: %ld of "
              "%ld values differ from the reference kernel's (want 0); the stored logits held %zu queries a group (want "
              "fewer than 129); %ld two-pass launches (want 0)", nd, cmp, alg / per_q, c1 - c0);
    }
    // (pc12): 16 MiB apm cap sub-batching across INK2_PQ_HOST tiles when T * nh * ns * 4 > 16 MiB:
    // 3,073 queries (2,720 + 353, with a partial trailing 1-query tile) over 131,072 keys (ns = 64 splits ->
    // 18.0 MiB unbatched, split into 2 sub-launches inside <= 16 MiB apm), bit-for-bit vs k_ink2_attn_ref.
    {
        for (int q8 = 0; q8 < 2; q8++) {
            long nd = 0, cmp = 0;
            const long c0 = gpu_ink2_test_attn_pcores(NULL);
            const bool ran = deep_case(q8 != 0, 131072, 3073, &nd, &cmp);
            const long c1 = gpu_ink2_test_attn_pcores(NULL);
            // 32 fill chunks (127999 / 4096 = 31 full + 1 tail, each 1 launch) + 2 sub-batched global launches = 34
            CHECK(ran && cmp == 3073L * 24 * 128 && nd == 0 && c1 - c0 == 34,
                  "(pc12) 16 MiB apm sub-batching on 3,073 queries over 131,072 %s keys: %ld of %ld values differ from "
                  "reference (want 0), %ld pcore launches (want 34)", q8 ? "q8" : "float32", nd, cmp, c1 - c0);
        }
    }
    // R4.48.8.5 (n9): the device store (k_ink2_kv_store_q8, the block path's and the resident step's) writes the host's
    // q8_quant_row bytes, row t at ring row (s0 + t) % R, across the ring's wrap; the rows it does not reach stay zero
    {
        enum { T9 = 7, C9 = 256, R9 = 12, S9 = 9 };
        float x[T9 * C9];
        uint32_t sd = 777u;
        for (int i = 0; i < T9 * C9; i++) x[i] = (float)((int)((sd = sd * 1664525u + 1013904223u) >> 9) % 4001 - 2000) / 300.0f;
        x[5] = 0.0f; x[C9 + 3] = -0.0f;   // zeros and an all-zero block's neighbours
        for (int j = 0; j < 32; j++) x[2 * C9 + 64 + j] = 0.0f;   // one all-zero block: scale 0
        const size_t rb = (size_t)(C9 / 32) * 34;
        unsigned char *ring = calloc(R9, rb), *want = calloc(1, rb), *zero = calloc(1, rb);
        gpu_ink2 *h = gpu_ink2_bind();
        const bool ran = h && ring && want && zero && gpu_ink2_test_kv_store_q8(h, x, T9, C9, R9, S9, ring);
        long bad = 0;
        for (int r = 0; ran && r < R9; r++) {
            const int t = (r - S9 + R9) % R9;   // the chunk row this ring row holds, when t < T9
            if (t < T9) q8_quant_row(x + (size_t)t * C9, want, C9);
            bad += memcmp(ring + (size_t)r * rb, t < T9 ? want : zero, rb) != 0;
        }
        CHECK(ran && bad == 0, "(n9) the device store: %ld of %d ring rows differ from the host's q8_quant_row bytes (or "
              "from zero where no row was written), from ring row %d of %d across the wrap (want 0)", bad, R9, S9, R9);
        if (h) gpu_ink2_free(h);
        free(ring); free(want); free(zero);
    }
    // R4.48.8.5 gate (c): the model on the device with q8 rings against the CPU's q8 cache, teacher-forced, in
    // test_kv_tol.c's tolerance class (never token identity): impl = mean |q8_cuda - q8_cpu| over every logit of every
    // position, at most REASSOC_SLACK 3 times the CPU's own floor; a top-1 disagreement only at a near-tie (TIE_FRAC:
    // within 2% of the CPU row's logit range), at most DISAGREE_MAX 5% of the positions.
    // The floor is mean |q8 fast - q8 reference|, the CPU's two routes at q8: a reassociation passed through the same
    // quantizer, test_kv_tol's b = 1 against b = 64 in kind. That one is no floor here: the fast route is
    // batch-invariant (tests/test_inkling2_kv.py), so -b 1 against -b 8 is exactly 0 (printed, for the record).
    // FLOOR_EPS 1e-5 stays under it. The device's own float32 gap (its f32 cache against the CPU's f32, same -b) is
    // printed as context.
    // Both device forms: -b 8 (the block path; the sliding rings of 8 - 1 + 8 rows wrap within the 24 positions) and
    // -b 1 (the resident step). The q8 rings must engage: the device's rows differ from its float32 cache's.
    {
        kv_q8_on = true;
        model_t *c1 = load_route(argv[1], false, false, 1, "fast"), *c8 = load_route(argv[1], false, false, 8, "fast");
        model_t *cr = load_route(argv[1], false, false, 8, "reference");
        float *r1 = c1 ? rows_p(c1, PROMPT) : NULL, *r8 = c8 ? rows_p(c8, PROMPT) : NULL, *rr = cr ? rows_p(cr, PROMPT) : NULL;
        const size_t nv = c8 ? (size_t)c8->n_vocab : 0, n = (size_t)N_TOK * nv;
        const double floor_ = r8 && rr ? mean_abs(r8, rr, n) : -1, fl = floor_ > 1e-5 ? floor_ : 1e-5;
        const double batch_floor = r1 && r8 ? mean_abs(r1, r8, n) : -1;
        kv_q8_on = false;   // the CPU's float32 cache, for the device's own f32 gap (context)
        model_t *f1 = load_route(argv[1], false, false, 1, "fast"), *f8 = load_route(argv[1], false, false, 8, "fast");
        float *rf1 = f1 ? rows_p(f1, PROMPT) : NULL, *rf8 = f8 ? rows_p(f8, PROMPT) : NULL;
        printf("(c) the CPU's floors at q8: fast against reference %.3e (the gate's); -b 1 against -b 8 %.3e (want 0: the "
               "fast route is batch-invariant)\n", floor_, batch_floor);
        for (int bi = 0; bi < 2; bi++) {
            const int b = bi ? 1 : 8;
            if (b == 1) plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "1");   // the resident step for single positions
            kv_q8_on = true;
            model_t *g = load_route(argv[1], true, false, b, "");
            kv_q8_on = false;
            model_t *gf = load_route(argv[1], true, false, b, "");
            float *rg = g ? rows_p(g, PROMPT) : NULL, *rf = gf ? rows_p(gf, PROMPT) : NULL;
            const float *rc = b == 1 ? r1 : r8;
            int dis = 0, decisive = 0;
            double impl = -1;
            if (rg && rc) {
                impl = mean_abs(rg, rc, n);
                for (int t = 0; t < N_TOK; t++) {
                    const float *a = rg + (size_t)t * nv, *c = rc + (size_t)t * nv;
                    size_t ia = 0, ic = 0;
                    float lo = c[0], hi = c[0];
                    for (size_t i = 1; i < nv; i++) {
                        if (a[i] > a[ia]) ia = i;
                        if (c[i] > c[ic]) ic = i;
                        if (c[i] < lo) lo = c[i];
                        if (c[i] > hi) hi = c[i];
                    }
                    if (ia != ic) { dis++; decisive += c[ic] - c[ia] > 0.02f * (hi - lo); }
                }
            }
            const float *rcf = b == 1 ? rf1 : rf8;
            printf("(c) context at -b %d: the device's own float32 gap, mean |f32_cuda - f32_cpu| %.3e\n", b,
                   rf && rcf ? mean_abs(rf, rcf, n) : -1.0);
            CHECK(rg && rc && impl <= 3.0 * fl && decisive == 0 && dis <= (int)(0.05 * N_TOK),
                  "(c) the device's q8 rings at -b %d against the CPU's q8 cache: mean |dlogit| %.3e, at most 3 x the "
                  "CPU's floor %.3e (its fast route against its reference route at q8, floored at 1e-5); %d top-1 "
                  "disagreements, %d of them decisive (want 0, and at most 5%% of %d positions)", b, impl, floor_, dis,
                  decisive, N_TOK);
            CHECK(rg && rf && memcmp(rg, rf, sizeof(float) * n) != 0, "(c) the device's q8 rings engaged at -b %d (its rows "
                  "are not its float32 cache's)", b);
            plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
            free(rg); free(rf); drop(g); drop(gf);
        }
        free(r1); free(r8); free(rr); free(rf1); free(rf8); drop(c1); drop(c8); drop(cr); drop(f1); drop(f8);
        kv_q8_on = false;
    }
    // (ae) the second read's P2 3 (and 2): the 16-column threshold observed, not only its bits: a dense product runs
    // batched from 16 columns and per column below (one batched dispatch a product), an NVFP4 expert body tiles an
    // expert of 2+ columns since R4.48.47, 16+ before (one tiled dispatch each for gate_up and down); the padded
    // buffers hold INK2_XPAD columns past their last (x of a product, the gathered x and the activations, the
    // attention output); the wide products at partial tiles (17, 33 columns) bit for bit; and P2 2: an attention call
    // without a reservation keeps its stored logits within INK2_LOGITS_CAP (16 MiB) and still equals the reference
    // kernel bit for bit
    {
        static const int Ts[] = { 1, 15, 16, 17, 48 };
        static const struct { int type; const char *name; } ty[] = { { T_BF16, "BF16" }, { T_NVFP4, "NVFP4" } };
        for (size_t u = 0; u < 2; u++)
            for (size_t k = 0; k < sizeof Ts / sizeof *Ts; k++) {
                long nv = 0;
                const long d = lin_identity(ty[u].type, 512, 384, Ts[k], &nv);
                const long want = Ts[k] >= 16;
                const size_t xw = sizeof(float) * ((size_t)Ts[k] + 16) * 512;
                CHECK(d == 0 && nv > 0 && g_obs.nb == want && g_obs.caps[0] >= xw, "(ae) a %s product at %d columns: %ld "
                      "batched dispatches (want %ld), its x buffer %zu bytes (want >= %zu, %d columns + 16)", ty[u].name,
                      Ts[k], g_obs.nb, want, g_obs.caps[0], xw, Ts[k]);
            }
        // R4.48.39 stage 2, red first: a Q8_0 dense product runs as mainstream's GEMVB tiles from 2 columns (one batched
        // dispatch a call, every column the decode GEMV k_gemv_q8_0's bits), and one column (a decode step) as that GEMV
        static const int Tq[] = { 1, 2, 5, 9, 16, 17, 48 };
        static const struct { int type; const char *name; } dq[] = { { T_Q8_0, "Q8_0" }, { T_Q4_K, "Q4_K" },
                                                                    { T_Q5_K, "Q5_K" }, { T_Q6_K, "Q6_K" },
                                                                    { T_IQ4_XS, "IQ4_XS" } };
        for (size_t u = 0; u < sizeof dq / sizeof *dq; u++)
            for (size_t k = 0; k < sizeof Tq / sizeof *Tq; k++) {
                long nv = 0;
                const long d = lin_identity(dq[u].type, 2304, 3072, Tq[k], &nv);
                const long want = Tq[k] >= 2;
                CHECK(d == 0 && nv > 0 && g_obs.nb == want, "(ae) a %s dense product (2304 -> 3072) at %d columns: %ld "
                      "of %ld values differ from the per-column launches' (want 0); %ld batched dispatches (want %ld)",
                      dq[u].name, Tq[k], d, nv, g_obs.nb, want);
            }
        // (drb) R4.48.64.22.5: a dense Q6_K product of 2+ columns is ONE launch of the row-blocked twin (k_gemvb_q6_K_rb4:
        // 4 rows a warp, 16 columns a block over grid.y; RUNNER_INKLING2_CUDA_DENSE_RB=1) and every column is the
        // per-column launches' bits; one column stays the decode GEMV. With the switch off (the default) the 16-column
        // twin holds the same bits. The q_proj / o_proj shapes, a row tail (100 rows: 4 blocks of
        // 32 rows, the last one 4 rows) and the column tails (17, 31, 33, 257 columns)
        static const int Tr[] = { 1, 2, 5, 16, 17, 31, 33, 256, 257 };
        static const struct { int n_in, n_out; } rs[] = { { 2304, 3072 }, { 3072, 2304 }, { 512, 100 } };
        for (int mode = 1; mode <= 2; mode++) {
            g_obs.dense_rb = mode;
            for (size_t u = 0; u < sizeof rs / sizeof *rs; u++)
                for (size_t k = 0; k < sizeof Tr / sizeof *Tr; k++) {
                    long nv = 0;
                    const long d = lin_identity(T_Q6_K, rs[u].n_in, rs[u].n_out, Tr[k], &nv);
                    const long want = Tr[k] >= 2, wrb = mode == 1 ? want : 0;
                    CHECK(d == 0 && nv > 0 && g_obs.nb == want && g_obs.nrb == wrb, "(drb) a Q6_K dense product (%d -> %d) "
                          "at %d columns, the row-blocked twin %s: %ld of %ld values differ from the per-column launches' "
                          "(want 0); %ld batched, %ld row-blocked dispatches (want %ld, %ld)", rs[u].n_in, rs[u].n_out,
                          Tr[k], mode == 1 ? "on" : "off", d, nv, g_obs.nb, g_obs.nrb, want, wrb);
                }
        }
        g_obs.dense_rb = 0;
        // R4.48.39 stage 2, the Q8_0 twins' load pipeline: a guard, green on the twin before it (a speed change has
        // no red). The shapes every staging and trip path takes: the loop gates' 64-wide rows (2 blocks, the per-lane
        // tail only), 11 blocks (two trips and a 3-block tail inside a partial chunk), 33 blocks (a 1-block tail after
        // full chunks at every width's stage), ctrl_down's 4608 -> 64 (18 to 9 full chunks, 4 row blocks)
        static const struct { int n_in, n_out; } q8s[] = { { 64, 2304 }, { 352, 384 }, { 1056, 1024 }, { 4608, 64 } };
        for (size_t u = 0; u < sizeof q8s / sizeof *q8s; u++)
            for (size_t k = 0; k < sizeof Tq / sizeof *Tq; k++) {
                long nv = 0;
                const long d = lin_identity(T_Q8_0, q8s[u].n_in, q8s[u].n_out, Tq[k], &nv);
                CHECK(d == 0 && nv > 0 && g_obs.nb == (Tq[k] >= 2), "(ae) a Q8_0 dense product (%d -> %d) at %d "
                      "columns: %ld of %ld values differ from the per-column launches' (want 0)", q8s[u].n_in,
                      q8s[u].n_out, Tq[k], d, nv);
            }
        static const struct { int type, n_in, n_out, T; const char *what; } wc[] = {
            { T_BF16, 2304, 3072, 17, "BF16 at q_proj's widths (2304 -> 3072), 17 columns (a tile of 16 and one of 1)" },
            { T_NVFP4, 2304, 2304, 33, "NVFP4 at gate_up's widths (2304 -> 2304), 33 columns (two tiles and one of 1)" },
        };
        for (size_t k = 0; k < sizeof wc / sizeof *wc; k++) {
            long nv = 0;
            const long d = lin_identity(wc[k].type, wc[k].n_in, wc[k].n_out, wc[k].T, &nv);
            CHECK(d == 0 && nv > 0 && g_obs.nb == 1, "(ae) %s: %ld of %ld values differ from the per-column launches' "
                  "(want 0); %ld batched dispatches (want 1)", wc[k].what, d, nv, g_obs.nb);
        }
        // R4.48.47 stage B: an NVFP4 expert tiles from 2 columns on the sized body (it was 16): 15 columns tile now,
        // and a one-position body (every expert 1 column) still has no tile
        static const struct { int T, all, tiles; const char *what; } ec[] = {
            { 17, 3, 1, "17 positions, expert 3 at every position (17 columns: tiled)" },
            { 15, 3, 1, "15 positions, expert 3 at every position (15 columns: tiled since R4.48.47)" },
            { 1, 3, 0, "1 position, 3 experts (1 column each: no expert tiles, the decode step's shape)" },
        };
        for (size_t k = 0; k < sizeof ec / sizeof *ec; k++) {
            long nv = 0;
            const long d = exp_identity(T_NVFP4, 256, 128, 16, ec[k].T, 2, ec[k].all, -1, &nv);
            const long want = g_obs.nbig > 0 ? 2 : 0;
            const size_t we = sizeof(float) * ((size_t)g_obs.nall + 16) * 256, wa = sizeof(float) * ((size_t)g_obs.nall + 16) * (2 * 128);
            CHECK(d == 0 && nv > 0 && g_obs.nb == want && ec[k].tiles == (g_obs.nbig > 0) && g_obs.caps[2] >= we &&
                  g_obs.caps[3] >= wa, "(ae) the NVFP4 expert body, %s: %ld tiled dispatches (want %ld; %ld experts of 16+ "
                  "columns); the gathered x %zu bytes (want >= %zu) and the activations %zu (want >= %zu: %ld columns + "
                  "16)", ec[k].what, g_obs.nb, want, g_obs.nbig, g_obs.caps[2], we, g_obs.caps[3], wa, g_obs.nall);
        }
        // R4.48.47 stage C (X2), red first: A0's mix (IQ3_XXS gate_up, NVFP4 down) tiles BOTH products of an expert of
        // 2+ columns (2 tiled dispatches; before X2 only the down: 1), bit for bit against the per-expert launches; a
        // one-position body has none
        static const struct { int T, tiled; const char *what; } mc2[] = {
            { 17, 2, "17 positions, expert 3 at every position" },
            { 1, 0, "1 position (1 column an expert, the decode step's shape)" },
        };
        for (size_t k = 0; k < sizeof mc2 / sizeof *mc2; k++) {
            long nv = 0;
            const long d = exp_identity2(T_IQ3_XXS, T_NVFP4, 256, 128, 16, mc2[k].T, 2, 3, -1, &nv);
            CHECK(d == 0 && nv > 0 && g_obs.nb == mc2[k].tiled, "(ae) A0's mix (IQ3_XXS gate_up, NVFP4 down), %s: "
                  "%ld of %ld values differ from the per-expert launches' (want 0); %ld tiled dispatches (want %d)",
                  mc2[k].what, d, nv, g_obs.nb, mc2[k].tiled);
        }
        static const int c_one[1] = { 1040 };
        for (int un = 0; un < 2; un++) {
            size_t nf = 0;
            long cmp = 0, nd = 0;
            g_obs.core_unreserved = un;
            const double w = core_case(128, 1, 40, 1100, c_one, 1, &nf, &cmp, &nd);
            g_obs.core_unreserved = false;
            CHECK(cmp > 0 && nd == 0 && nf == 0 && w <= 1e-4 && g_obs.alg_max <= ((size_t)16 << 20) &&
                  g_obs.aatt_min == (size_t)-1, "(ae) the device core %s, 1040 queries x 4 heads x 1040 keys (17.3 MB "
                  "of logits at once): the stored logits' buffer %zu bytes (want <= 16 MiB); an attention output short "
                  "of T + 16 columns: %s; %ld of %ld values differ from the reference kernel's (want 0)",
                  un ? "WITHOUT a reservation" : "reserved as the fit does", g_obs.alg_max,
                  g_obs.aatt_min == (size_t)-1 ? "none" : "YES", nd, cmp);
        }
    }
    // G2b 2a (o): a failed device core refuses that forward and the next; and the REWIND path through the device
    // ring: a sequence A, then B from position 0, then HALF (A's first 12 tokens, then others) from 0 gives a fresh
    // instance's HALF rows byte for byte (nothing of A or B leaks from the ring), within 1e-4 of the CPU fast route's
    {
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_ATTN_FAIL", "2");
        model_t *g = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_ATTN_FAIL", "");
        const bool on = g && model_inkling2_cuda_attn_calls(g, NULL) >= 0;
        const float *f1 = on ? model_inkling2_forward(g, PROMPT, N_TOK, 0, true, true) : NULL;
        const float *f2 = on ? model_inkling2_forward(g, PROMPT, 1, 0, true, true) : NULL;
        CHECK(on && !f1 && !f2, "(o) a failed device attention core: that forward %s, the next %s",
              f1 ? "gave rows" : "refused", f2 ? "gave rows" : "refused");
        drop(g);
        int32_t other[N_TOK], half[N_TOK];
        for (int t = 0; t < N_TOK; t++) { other[t] = (int32_t)((PROMPT[t] * 7 + 3) % 200); half[t] = t < 12 ? PROMPT[t] : other[t]; }
        // at -b 8 (several chunks) and at -b 1 (each chunk shorter than the convolution's history, conv_k - 1 = 3: the
        // device history ring is read at every step and only partly rewritten by each)
        for (int bi = 0; bi < 2; bi++) {
            const int bt = bi ? 1 : 8;
            model_t *gs = load(argv[2], true, false, bt), *gf = load(argv[2], true, false, bt);
            model_t *cf = load_route(argv[2], false, false, bt, "");
            float *ra = gs ? rows_p(gs, PROMPT) : NULL, *rb = gs ? rows_p(gs, other) : NULL, *rh = gs ? rows_p(gs, half) : NULL;
            float *fh = gf ? rows_p(gf, half) : NULL, *ch = cf ? rows_p(cf, half) : NULL;
            const size_t n = gs ? (size_t)N_TOK * (size_t)gs->n_vocab : 0;
            const double dc = rh && ch ? rel_diff(rh, ch, n) : 1;
            // (D1d.3b: the file runs with the step off, so the step is absent here)
            CHECK(gs && model_inkling2_cuda_attn_calls(gs, NULL) + model_inkling2_cuda_block_calls(gs) > 0 &&
                  model_inkling2_cuda_step_calls(gs) == -1 && ra && rb && rh &&
                  fh && !memcmp(rh, fh, sizeof(float) * n) && dc <= 1e-4, "(o) rewind through the device ring (-b %d): A, B, "
                  "then HALF from 0 equal a fresh instance's HALF byte for byte, %.2e from the CPU fast route's, want <= 1e-4",
                  bt, dc);
            free(ra); free(rb); free(rh); free(fh); free(ch);
            drop(gs); drop(gf); drop(cf);
        }
    }
    // R4.48.54: everything the route allocates on the device is reserved at load and counted by the fit. The loop's
    // message step (D1a: mx, mm, mout, mgh, md, mfa, mga, for n_roles x T rows) had no reserve: its seven buffers grew
    // at the first prompt forward, outside the fit (54.19 MiB on the 16 GB file at -b 256). At -b 8, 256 and 2048:
    // (a) no buffer is allocated across a full-chunk prompt forward and one decode (gpu_ink2_test_grow_count);
    // (b) the 'dev buffers' term the placement counted equals the term over the handle's buffers after both, and it
    //     holds the message step's seven buffers at 3 roles x the chunk (the tiny file: H 64, rank 4), each as the
    //     driver takes it.
    {
        static int32_t toks[2048];
        for (int t = 0; t < 2048; t++) toks[t] = PROMPT[t % N_TOK];
        static const int Bk[] = { 8, 256, 2048 };
        const int cl = ctx_len;
        for (size_t k = 0; k < sizeof Bk / sizeof *Bk; k++) {
            const int B = Bk[k], H = 64, R = 4;
            ctx_len = B + 64;   // the chunk and one decode: past the tiny file's 512 at 2048, so that one is the
                                // same file at a 4096 training context (argv[6], test-inkling2-ctx4k.gguf)
            const char *tf = B + 64 > 512 ? (argc > 6 ? argv[6] : NULL) : argv[2];
            CHECK(tf, "(a) R4.48.54 -b %d: the file for it is given (argv[6], the 4096-context tiny file)", B);
            if (!tf) continue;
            model_t *g = load(tf, true, false, B);
            size_t c0 = 0, n0 = 0, c1 = 0, n1 = 0;
            const bool on = g && model_inkling2_cuda_msg_calls(g) >= 0 && model_inkling2_cuda_test_buffers(g, &c0, &n0);
            const unsigned long g0 = gpu_ink2_test_grow_count();
            const float *f1 = on ? model_inkling2_forward(g, toks, B, 0, true, false) : NULL;
            const float *f2 = f1 ? model_inkling2_forward(g, toks, 1, B, true, false) : NULL;
            const unsigned long g1 = gpu_ink2_test_grow_count();
            const long nm = g ? model_inkling2_cuda_msg_calls(g) : -1;
            const bool got = f2 && model_inkling2_cuda_test_buffers(g, &c1, &n1);
            // the message step's buffers at rows = 3 x B, each rounded as dev_alloc_bytes rounds it
            const size_t rows = 3 * (size_t)B, fb = sizeof(float), xp = 16;
            const size_t need[7] = { fb * rows * H, fb * rows * H, fb * rows * H, fb * (rows + xp) * 2 * H,
                                     fb * (rows + xp) * R, fb * rows * H, fb * rows * H };
            size_t msg = 0;
            for (int i = 0; i < 7; i++) {
                const size_t gr = need[i] >= ((size_t)1 << 20) ? (size_t)2 << 20 : 512;
                msg += (need[i] + gr - 1) / gr * gr;
            }
            CHECK(got && nm > 0 && g1 == g0, "(a) R4.48.54 -b %d: a full-chunk prompt forward and one decode allocated %lu "
                  "device buffers (want 0; the message step ran %ld times, want > 0)", B, g1 - g0, nm);
            CHECK(got && c0 == n1 && c0 >= msg, "(b) R4.48.54 -b %d: the fit's 'dev buffers' term %zu, the same term over the "
                  "buffers after the forwards %zu (want equal), the message step's seven buffers at 3 x %d rows %zu (want "
                  "<= the term)", B, c0, n1, B, msg);
            drop(g);
        }
        ctx_len = cl;
    }
    // (x2) the stage-3 read's F1: the fit's resident-step terms with the step ON, against the bytes actually allocated,
    // each by the driver's rounding: the copy's part (the step's small tensors + its program's 16 allocations, each
    // equal to the fit's term in order, the index list at most its bound) and one slot's post-convolution copies
    {
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "1");
        model_t *g = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_STEP", "0");
        const float *f = g ? model_inkling2_forward(g, PROMPT, 1, 0, true, false) : NULL;   // one step: the program is up
        size_t sb[5] = { 0 };
        const bool on = f && model_inkling2_cuda_step_calls(g) == 1 && model_inkling2_cuda_step_bytes(g, sb);
        CHECK(on && sb[4] == 1 && sb[1] <= sb[0] && sb[1] > 0 && sb[2] == sb[3] && sb[3] > 0,
              "(x2) the fit's step terms with the step on: the copy's part counted %zu, allocated %zu (want <= and > 0); the "
              "16 allocations each the fit's term: %s; one slot's post copies counted %zu, allocated %zu (want equal, > 0)",
              sb[0], sb[1], sb[4] ? "yes" : "NO", sb[2], sb[3]);
        drop(g);
    }
    // (x5) R4.48.45, red first: the fit's buffers term ('dev buffers') is what the driver takes for the handle's
    // reserved buffers, each through dev_alloc_bytes (2 MiB pages from 1 MiB up, 512 bytes below) as the weights are.
    // It was their bytes as asked: on the 16 GB file the allocation trace found 21,346,268 bytes taken and not counted.
    {
        model_t *g = load(argv[2], true, false, 64);
        size_t bb[2] = { 0, 0 };
        const bool on = g && model_inkling2_cuda_buffer_bytes(g, bb);
        CHECK(on && bb[1] > 0 && bb[0] == bb[1], "(x5) the fit's buffers term: counted %zu, the driver takes %zu (want "
              "equal, > 0)", bb[0], bb[1]);
        drop(g);
    }
    // (x) the second read of 2b's P2: the fit counts what a slot and the block allocate; the block refuses an adapter
    // in the middle of a sequence it began and leaves the slot where it was
    {
        model_t *g = load(argv[2], true, false, 64);
        const void *xsp = NULL;
        if (g) model_inkling2_parts(g, &xsp, NULL);
        const ink2_shape *xs = xsp;
        // one slot (rows: -c 64, a sliding ring's window - 1 + 64 = 71 capped there; histories of conv_k - 1 = 3 rows;
        // every row 32 values on the tiny file). R4.48.8.5: the want is the slot layout's own rule,
        // model_inkling2_dev_slot_bytes (full rings alone, the sliding ones packed at 256-byte offsets per side,
        // histories alone, the driver's rounding once per allocation), not each ring rounded as its own allocation.
        // That hand sum agreed only while every ring was a multiple of 512 bytes (a float32 ring of 64 rows, 8,192);
        // the q8 shape below is not (2,176 bytes a ring).
        const size_t want = xs ? (size_t)model_inkling2_dev_slot_bytes(xs, 64, 64, INK2_KV_F32, true, xs->conv_k - 1, false) : 0;
        const size_t slot = model_inkling2_cuda_slot_fit_bytes(g);
        CHECK(g && model_inkling2_cuda_block_calls(g) >= 0 && slot == want && want > 0, "(x) the fit counts one slot's K/V "
              "rings and convolution histories: %zu bytes, want %zu", slot, want);
        {   // the q8 shape: the fit's count and the allocation itself (the bytes asked of the driver) are the layout's,
            // and the layout differs from each ring rounded alone (the case the shape exists for)
            kv_q8_on = true;
            model_t *g8 = load(argv[2], true, false, 64);
            kv_q8_on = false;
            size_t kv8 = 0, alone = 0;
            if (g8) model_inkling2_cuda_attn_calls(g8, &kv8);
            for (int ap = 0; xs && ap < xs->n_app; ap++) {   // each ring (and history) rounded as its own allocation
                const size_t C = (size_t)ink2_app_kv_width(xs, ap);
                const size_t b2[2] = { ink2_kv_row_bytes((int)C, INK2_KV_Q8) * (size_t)ink2_kv_app_rows(xs, ap, 64, 64),
                                       sizeof(float) * (size_t)(xs->conv_k - 1) * C };
                for (int k = 0; k < 2; k++) {
                    const size_t gr = b2[k] >= ((size_t)1 << 20) ? (size_t)2 << 20 : 512;
                    alone += 2 * ((b2[k] + gr - 1) / gr * gr);
                }
            }
            const size_t w8 = xs ? (size_t)model_inkling2_dev_slot_bytes(xs, 64, 64, INK2_KV_Q8, true, xs->conv_k - 1, false) : 0;
            const size_t a8 = xs ? (size_t)model_inkling2_dev_slot_alloc_bytes(xs, 64, 64, INK2_KV_Q8, true, xs->conv_k - 1, false) : 0;
            const size_t s8 = model_inkling2_cuda_slot_fit_bytes(g8);
            CHECK(g8 && s8 == w8 && kv8 == a8 && w8 > 0 && w8 != alone, "(x) the q8 shape: the fit counts %zu bytes (want %zu, "
                  "the layout's), the slot allocated %zu (want %zu); each ring rounded alone would be %zu (want it to differ, "
                  "or the shape tests nothing)", s8, w8, kv8, a8, alone);
            drop(g8);
        }
        // the block's ten buffers reserved before the fit read the free memory: their bytes before any forward are
        // T = 64 x (4 H + 3 C + nkv K + nh dr + Q) floats, and a forward does not grow them
        const size_t bb0 = model_inkling2_cuda_block_buf_bytes(g);
        float *r0 = g ? rows(g) : NULL;
        const size_t bb1 = model_inkling2_cuda_block_buf_bytes(g);
        // (the three inputs q, k, v with P1a's 16 columns of padding the batched BF16 product reads)
        const size_t want_b = xs ? sizeof(float) * ((64 + 16) * (size_t)(3 * xs->hidden) +
                                                    64 * (size_t)(xs->hidden + 3 * xs->n_kv * xs->head_dim +
                                                                  xs->n_kv * xs->conv_k + xs->n_head * xs->d_rel +
                                                                  xs->n_head * xs->head_dim)) : 0;
        CHECK(g && r0 && bb0 == want_b && bb1 == bb0 && want_b > 0, "(x) the attention block's buffers before the first "
              "forward %zu bytes (want %zu, reserved with the fit), %zu after it (want unchanged)", bb0, want_b, bb1);
        // THE CONTRACT: an adapter active at a position past 0 of a sequence the device block began is refused (a
        // sentence on stderr: "start it again from position 0"), because the host holds no convolution history for that
        // sequence; the slot stays at that position, so without the adapter the sequence continues there, and with it a
        // sequence begun again at 0 runs (2a's path, its terms on the host)
        const size_t nv = g ? (size_t)g->n_vocab : 0;
        const float *p1 = g ? model_inkling2_forward(g, PROMPT, 12, 0, true, true) : NULL;
        const bool lo = p1 && model_lora_load(g, argv[5], 1.0f);
        const float *p2 = lo ? model_inkling2_forward(g, PROMPT + 12, 12, 12, true, true) : NULL;
        if (lo) model_lora_free(g);
        const float *p3 = g ? model_inkling2_forward(g, PROMPT + 12, 12, 12, true, true) : NULL;
        const bool same = p3 && r0 && !memcmp(model_inkling2_row(g, 11), r0 + 23 * nv, sizeof(float) * nv) &&
                          !memcmp(model_inkling2_row(g, 0), r0 + 12 * nv, sizeof(float) * nv);
        CHECK(p1 && lo && !p2 && same, "(x) an adapter at position 12 of a sequence the device block began: %s (want "
              "refused); without it the sequence %s at 12, rows %s the one-call forward's", p2 ? "ran" : "refused",
              p3 ? "continues" : "does not continue", same ? "equal to" : "not equal to");
        const bool l2 = g && model_lora_load(g, argv[5], 1.0f);
        model_t *gl = load(argv[2], true, false, 64);
        const bool l3 = gl && model_lora_load(gl, argv[5], 1.0f);
        float *ra = l2 ? rows(g) : NULL, *rf = l3 ? rows(gl) : NULL;
        const size_t n = (size_t)N_TOK * nv;
        CHECK(ra && rf && !n_nonfinite(ra, n) && !memcmp(ra, rf, sizeof(float) * n), "(x) the same instance with the adapter "
              "from position 0: rows equal a fresh instance's with it byte for byte (not refused, not failed)");
        free(r0); free(ra); free(rf);
        drop(g); drop(gl);
    }
    // G2b 2a (p) at N slots: each slot holds its own K/V rings, so the fit counts them N times. With the free figure
    // capped at the whole need + 2 rings + the reserve: one slot takes every weight (W); three slots do not.
    {
        model_t *one = load(argv[2], true, false, 64);
        char p1 = 0;
        size_t n1 = 0, ring = 0;
        model_inkling2_cuda_placement(one, &p1, &n1, NULL);
        model_inkling2_cuda_attn_calls(one, &ring);
        drop(one);
        char v[32];
        snprintf(v, sizeof v, "%zu", model_inkling2_cuda_kept() + n1 + 2 * ring);   // R4.48.53.1: the build's figure
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_FREE", v);
        n_seq = 1;
        model_t *s1 = load(argv[2], true, false, 64);
        n_seq = 3;
        model_t *s3a = load(argv[2], true, false, 64), *s3b = load(argv[2], true, false, 64);
        n_seq = 0;
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_FREE", "");
        char q1 = 0, q3a = 0, q3b = 0;
        model_inkling2_cuda_placement(s1, &q1, NULL, NULL);
        model_inkling2_cuda_placement(s3a, &q3a, NULL, NULL);
        model_inkling2_cuda_placement(s3b, &q3b, NULL, NULL);
        CHECK(p1 == 'W' && ring > 0 && q1 == 'W' && q3a != 'W' && q3a == q3b && q3a != 0,
              "(p) N slots in the fit (rings %zu bytes a slot, the whole need %zu): 1 slot %c (want W), 3 slots %c %c (want "
              "not W, the same for both)", ring, n1, q1 ? q1 : '-', q3a ? q3a : '-', q3b ? q3b : '-');
        drop(s1); drop(s3a); drop(s3b);
    }
    // G2b step 2's B (p): one device copy of the weights per file and placement, shared and refcounted; the fit's
    // outcome (W whole, M expert stacks on the host, C the CPU) the same for every instance, never mixed. Bars fixed
    // before the run: the free memory back within 2 MiB once both are freed; the M rows within 1e-4 of the reference.
    {
        const size_t RES = model_inkling2_cuda_kept();   // the fit's kept memory (R4.48.53.1: the build's figure)
        size_t f0 = 0, tt = 0;
        gpu_mem_info(&f0, &tt);
        model_t *a = load(argv[2], true, false, 64), *b = load(argv[2], true, false, 64);
        char pa = 0, pb = 0;
        size_t na = 0, nb = 0;
        const void *ha = NULL, *hb = NULL;
        model_inkling2_cuda_placement(a, &pa, &na, &ha);
        model_inkling2_cuda_placement(b, &pb, &nb, &hb);
        size_t ring_b = 0;   // one slot's K/V rings (step 2a), which the fit adds to every placement's need
        model_inkling2_cuda_attn_calls(a, &ring_b);
        const size_t n = b ? (size_t)N_TOK * (size_t)b->n_vocab : 0;
        float *ra = a ? rows(a) : NULL, *rb = b ? rows(b) : NULL;
        CHECK(pa == 'W' && pb == 'W' && ha && ha == hb, "(p) two loads of one file: placements %c %c, %s device copy",
              pa ? pa : '-', pb ? pb : '-', ha && ha == hb ? "ONE shared" : "two");
        CHECK(ra && rb && !memcmp(ra, rb, sizeof(float) * n), "(p) the second instance's rows equal the first's byte for byte");
        {   // both instances forwarding at once on the shared copy (its buffers are used under its lock)
            par_job ja = { a, { 0 } }, jb = { b, { 0 } };
            pthread_t ta, tb;
            const bool st = a && b && !pthread_create(&ta, NULL, par_run, &ja) && !pthread_create(&tb, NULL, par_run, &jb);
            if (st) { pthread_join(ta, NULL); pthread_join(tb, NULL); }
            int bad = 0;
            for (int k = 0; k < 4; k++) {
                bad += !ja.out[k] || memcmp(ja.out[k], ra, sizeof(float) * n);
                bad += !jb.out[k] || memcmp(jb.out[k], ra, sizeof(float) * n);
                free(ja.out[k]); free(jb.out[k]);
            }
            CHECK(st && bad == 0, "(p) two instances forwarding at once on one device copy, 4 forwards each: %d of 8 differ "
                  "from the sequential rows", bad);
        }
        {   // a bind in other instances while one forwards (the second read of 2a: the device hooks must be the
            // instances' own, never a process-wide pointer a bind writes while another instance's forward reads it;
            // functionally the old race was benign, so ThreadSanitizer over this case is its red)
            par_job jc = { a, { 0 } };
            pthread_t tc;
            const bool st = a && !pthread_create(&tc, NULL, par_run, &jc);
            for (int k = 0; st && k < 3; k++) drop(load(argv[2], true, false, 64));
            if (st) pthread_join(tc, NULL);
            int bad = 0;
            for (int k = 0; k < 4; k++) { bad += !jc.out[k] || memcmp(jc.out[k], ra, sizeof(float) * n); free(jc.out[k]); }
            CHECK(st && bad == 0, "(p) three binds while another instance forwards 4 times: %d of 4 differ from its sequential "
                  "rows", bad);
        }
        drop(a);
        float *rb2 = b ? rows(b) : NULL;
        CHECK(rb && rb2 && !memcmp(rb, rb2, sizeof(float) * n), "(p) the first instance freed: the second's rows unchanged");
        drop(b);
        size_t f1 = 0;
        gpu_mem_info(&f1, &tt);
        const long long df = (long long)f0 - (long long)f1;
        CHECK(df <= (2ll << 20) && df >= -(2ll << 20), "(p) both freed: the device's free memory %zu, before the first bind %zu "
              "(want within 2 MiB)", f1, f0);
        free(ra); free(rb); free(rb2);
        // the --cpu-moe placement's need, then a cap between it and the whole need: both loads take M and share
        cpu_moe = true;
        model_t *mm = load(argv[2], true, false, 64);
        cpu_moe = false;
        char pm = 0;
        size_t nm = 0;
        model_inkling2_cuda_placement(mm, &pm, &nm, NULL);
        drop(mm);
        CHECK(pm == 'M' && nm > 0 && na > nm, "(p) the needs: whole %zu bytes, the stacks on the host %zu bytes", na, nm);
        char v[32];
        snprintf(v, sizeof v, "%zu", RES + (na + nm) / 2 + ring_b);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_FREE", v);
        model_t *c1 = load(argv[2], true, false, 64), *c2 = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_FREE", "");
        model_t *ref = load(argv[2], false, false, 64);
        char p1 = 0, p2 = 0;
        const void *h1 = NULL, *h2 = NULL;
        model_inkling2_cuda_placement(c1, &p1, NULL, &h1);
        model_inkling2_cuda_placement(c2, &p2, NULL, &h2);
        float *r1 = c1 ? rows(c1) : NULL, *rr = ref ? rows(ref) : NULL;
        const double d1 = r1 && rr ? rel_diff(r1, rr, n) : 1;
        // R4.48.59: between the two needs the ladder gives up the least: some stacks on the host, the first of its order
        // (layer 3's gate_up: outside the loop, the larger) among them, the rest on the device; a second instance joins
        // the same copy with the same ladder
        int tot1 = 0;
        const int hs1 = c1 ? model_inkling2_cuda_host_stacks(c1, &tot1) : -1, hs2 = c2 ? model_inkling2_cuda_host_stacks(c2, NULL) : -1;
        CHECK(p1 == 'W' && p2 == 'W' && h1 && h1 == h2 && hs1 > 0 && hs1 < tot1 && hs2 == hs1 &&
              !model_inkling2_cuda_holds(c1, "model.layers.3.mlp.experts.gate_up_proj") &&
              model_inkling2_cuda_holds(c1, "model.layers.1.mlp.experts.down_proj") && d1 <= 1e-4,
              "(p) free between the two needs: placements %c %c (want W W, the ladder), %s copy, %d and %d of %d stacks on the "
              "host (want the same, some, not all; layer 3's gate_up among them, layer 1's down not), rows within %.2e of "
              "the reference; the deciding fit read %zu bytes free (the cap %s)", p1 ? p1 : '-', p2 ? p2 : '-',
              h1 && h1 == h2 ? "one shared" : "not one", hs1, hs2, tot1, d1, model_inkling2_cuda_fit_free(c1), v);
        free(r1); free(rr);
        drop(c1); drop(c2); drop(ref);
        // (the ladder exhausted, --cpu-moe's placement: tests/test_inkling2_ladder.py)
        // a cap below the --cpu-moe need: the CPU for every instance
        snprintf(v, sizeof v, "%zu", RES + nm / 2);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_FREE", v);
        model_t *c3 = load(argv[2], true, false, 64), *c4 = load(argv[2], true, false, 64);
        plat_setenv("RUNNER_INKLING2_CUDA_TEST_FREE", "");
        char p3 = 0, p4 = 0;
        model_inkling2_cuda_placement(c3, &p3, NULL, NULL);
        model_inkling2_cuda_placement(c4, &p4, NULL, NULL);
        CHECK(p3 == 'C' && p4 == 'C' && c3 && c4 && !model_inkling2_cuda(c3) && !model_inkling2_cuda(c4),
              "(p) free below both needs: placements %c %c (want C C), neither on the device", p3 ? p3 : '-', p4 ? p4 : '-');
        // R4.48.32: route_collect / model_route_json / model_route_receipt_json / model_route_hash on 'W', 'M', and 'C'
        if (c3) {
            char j_c[6144];
            model_route_json(c3, j_c, sizeof j_c);
            const int nblk = model_inkling2_n_block(c3);
            char want_l[64];
            snprintf(want_l, sizeof want_l, "\"gpu_layers\":0,\"layers\":%d,\"experts_on_host\":0,\"moe_layers\":%d", nblk, nblk);
            CHECK(!model_uses_gpu(c3) && !strcmp(model_backend_name(c3), "cpu") &&
                  model_layer_count(c3) == nblk && model_gpu_layer_count(c3) == 0 &&
                  strstr(j_c, "\"backend\":\"cpu\"") && strstr(j_c, want_l) &&
                  strstr(j_c, "not with its expert stacks on the host either") != NULL,
                  "(r4.48.32) CPU fallback route reports backend=cpu, 0/%d gpu_layers, full fallback sentence: %.400s", nblk, j_c);
        }
        drop(c3); drop(c4);
        model_t *rw = load(argv[2], true, false, 64);
        cpu_moe = true;
        model_t *rm = load(argv[2], true, false, 64);
        cpu_moe = false;
        model_t *rc = load(argv[2], false, false, 64);
        if (rw && rm && rc) {
            const int nblk = model_inkling2_n_block(rw);
            char jw[6144], jm[6144], recw[MODEL_ROUTE_RECEIPT_CAP], want_w[96], want_m[96];
            model_route_json(rw, jw, sizeof jw);
            model_route_json(rm, jm, sizeof jm);
            model_route_receipt_json(rw, recw, sizeof recw);
            snprintf(want_w, sizeof want_w, "\"gpu_layers\":%d,\"layers\":%d,\"experts_on_host\":0,\"moe_layers\":%d", nblk, nblk, nblk);
            snprintf(want_m, sizeof want_m, "\"gpu_layers\":%d,\"layers\":%d,\"experts_on_host\":%d,\"moe_layers\":%d", nblk, nblk, nblk, nblk);
            const uint64_t hw = model_route_hash(rw), hm = model_route_hash(rm), hc = model_route_hash(rc);
            CHECK(model_uses_gpu(rw) && !strcmp(model_backend_name(rw), "cuda") &&
                  model_layer_count(rw) == nblk && model_gpu_layer_count(rw) == nblk &&
                  strstr(jw, "\"backend\":\"cuda\"") && !strstr(jw, "\"device\":\"\"") &&
                  strstr(jw, want_w) && strstr(jw, "placed=W") &&
                  strstr(recw, "\"backend\":\"cuda\"") && strstr(recw, "\"tc_types\":\"\""),
                  "(r4.48.32) CUDA whole route reports backend=cuda, device, %d/%d layers, placed=W, empty tc_types: %.300s | %.200s",
                  nblk, nblk, jw, recw);
            CHECK(model_uses_gpu(rm) && !strcmp(model_backend_name(rm), "cuda") &&
                  strstr(jm, want_m) && strstr(jm, "placed=M") && strstr(jm, "exp=off"),
                  "(r4.48.32) CUDA --cpu-moe route reports experts_on_host=%d and placed=M: %.300s", nblk, jm);
            CHECK(hw != hc && hw != hm && hm != hc,
                  "(r4.48.32) model_route_hash separates W (%llx), M (%llx) and CPU (%llx)",
                  (unsigned long long)hw, (unsigned long long)hm, (unsigned long long)hc);
        }
        drop(rw); drop(rm); drop(rc);
    }
    // R4.48.47.3 (a1) (sc): the expert body reads each stack's per-expert factors from the device copy made at load
    // instead of uploading the host's array every call; those copies equal the host's arrays byte for byte (the tiny
    // files' NVFP4 stacks carry factors)
    for (int f = 0; f < 2; f++) {
        model_t *g = load(argv[2 + f], true, false, 64);
        int ns = 0, nd = 0;
        const bool ran = g && model_inkling2_cuda_test_factors(g, &ns, &nd);
        CHECK(ran && ns > 0 && nd == 0, "(sc) %s: %d stacks' per-expert factors on the device, %d differ from the host's "
              "arrays byte for byte (want > 0 and 0)", argv[2 + f], ns, nd);
        drop(g);
    }
    // R4.48.47.3 (a1) (fa): the expert body reads a stack's per-expert factors from its device copy only when the call
    // passes the very host array the copy was made from. A call with a DIFFERENT array gets that array's values: its
    // answer equals, byte for byte, a handle whose copies were made from that array, and differs from the one the
    // handle's own factors give. A call with another array holding the same values as the copy's equals the copy's.
    {
        enum { AH = 64, AF = 64, AE = 4, AT = 1 };
        const size_t rb13 = (AH / 64) * 36, rb2 = (AF / 64) * 36;
        static unsigned char w13[AE * 2 * AF * (AH / 64) * 36], w2[AE * AH * (AF / 64) * 36];
        uint32_t seed = 9191u;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (size_t i = 0; i < sizeof w13; i++) w13[i] = (unsigned char)RNDU();
        for (size_t i = 0; i < sizeof w2; i++) w2[i] = (unsigned char)RNDU();
        for (size_t i = 0; i < sizeof w13; i += 36) memset(w13 + i, 0x38, 4);   // block scales 1.0
        for (size_t i = 0; i < sizeof w2; i += 36) memset(w2 + i, 0x38, 4);
#undef RNDU
        static const float a13[AE] = { 0.5f, 0.75f, 1.25f, 1.5f }, a2[AE] = { 1.0f, 0.5f, 2.0f, 0.25f };
        static const float b13[AE] = { 2.0f, 0.25f, 3.0f, 0.125f }, b2[AE] = { 0.75f, 1.5f, 0.5f, 3.0f };
        float c13[AE], c2[AE];   // another array, the same values as a13 / a2
        memcpy(c13, a13, sizeof c13); memcpy(c2, a2, sizeof c2);
        float x[AT * AH], wt[AT * AE], yab[AT * AH], ybb[AT * AH], yaa[AT * AH], yac[AT * AH];
        unsigned char ch[AT * AE] = { 1, 0, 1, 0 };
        for (int i = 0; i < AH; i++) x[i] = (float)((i * 37) % 17 - 8) / 8.0f;
        wt[0] = 0.6f; wt[1] = 0.0f; wt[2] = 0.4f; wt[3] = 0.0f;
        gpu_ink2 *ha = gpu_ink2_bind(), *hb = gpu_ink2_bind();
        const int a_13 = ha ? gpu_ink2_put(ha, w13, sizeof w13, a13, AE) : -1, a_2 = ha ? gpu_ink2_put(ha, w2, sizeof w2, a2, AE) : -1;
        const int b_13 = hb ? gpu_ink2_put(hb, w13, sizeof w13, b13, AE) : -1, b_2 = hb ? gpu_ink2_put(hb, w2, sizeof w2, b2, AE) : -1;
        const bool ran = a_13 >= 0 && a_2 >= 0 && b_13 >= 0 && b_2 >= 0 && gpu_ink2_experts_ok(ha) &&
            gpu_ink2_experts(ha, a_13, a_2, T_NVFP4, T_NVFP4, rb13, rb2, AH, AF, AE, AT, x, ch, wt, b13, b2, 4.0f, 8.0f, yab) &&
            gpu_ink2_experts(hb, b_13, b_2, T_NVFP4, T_NVFP4, rb13, rb2, AH, AF, AE, AT, x, ch, wt, b13, b2, 4.0f, 8.0f, ybb) &&
            gpu_ink2_experts(ha, a_13, a_2, T_NVFP4, T_NVFP4, rb13, rb2, AH, AF, AE, AT, x, ch, wt, a13, a2, 4.0f, 8.0f, yaa) &&
            gpu_ink2_experts(ha, a_13, a_2, T_NVFP4, T_NVFP4, rb13, rb2, AH, AF, AE, AT, x, ch, wt, c13, c2, 4.0f, 8.0f, yac);
        CHECK(ran && !memcmp(yab, ybb, sizeof yab) && memcmp(yab, yaa, sizeof yab) && !memcmp(yac, yaa, sizeof yac),
              "(fa) the expert body with another factor array than its stacks' copies: %s; its answer equals a handle's "
              "whose copies are that array's (%s), differs from the handle's own factors' (%s); another array with the "
              "same values equals the copies' (%s)", ran ? "ran" : "did NOT run",
              ran && !memcmp(yab, ybb, sizeof yab) ? "yes" : "NO", ran && memcmp(yab, yaa, sizeof yab) ? "yes" : "NO",
              ran && !memcmp(yac, yaa, sizeof yac) ? "yes" : "NO");
        gpu_ink2_free(ha); gpu_ink2_free(hb);
    }
    // R4.48.64.14 (sc): k_ink2_scaled_clip warp-per-head exactness across Inkling's head dims (d=128 Q, d=16 rel)
    // and general/boundary dims (d=1, 17, 31, 32, 33, 129, 160), T=1 and T=7, sliding (full=0) and full (full=1,
    // pos < floor so tau == 1.0f exactly without host/CUDA logf rounding differences), clipped and unclipped heads,
    // with adversarial magnitude ordering so non-ascending reduction order differs in the last bit.
    {
        static const struct { int T, n, d, rs, full; } cases[] = {
            { 1, 24, 128, 3072, 0 }, { 7, 24, 128, 3072, 0 }, { 3, 24, 128, 3072, 1 },
            { 1, 24,  16,  384, 0 }, { 7, 24,  16,  384, 1 },
            { 2,  5,   1,    5, 0 }, { 2,  5,  17,   85, 0 }, { 2,  5,  31,  155, 0 },
            { 2,  5,  32,  160, 0 }, { 2,  5,  33,  165, 1 }, { 2,  5, 129,  645, 0 },
            { 2,  4, 160,  640, 1 },
        };
        gpu_ink2 *h = gpu_ink2_bind();
        uint32_t seed = 486414u;
#define RNDSC() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        long total_diff = 0, total_vals = 0, order_sensitive = 0;
        bool all_ran = h != NULL;
        for (size_t ci = 0; ci < sizeof cases / sizeof *cases && all_ran; ci++) {
            const int T = cases[ci].T, n = cases[ci].n, d = cases[ci].d, rs = cases[ci].rs, full = cases[ci].full;
            const size_t ny = (size_t)T * (size_t)rs, ns = (size_t)n * (size_t)d;
            float *yg = malloc(sizeof(float) * ny), *yr = malloc(sizeof(float) * ny), *sc = malloc(sizeof(float) * ns);
            int *pos = malloc(sizeof(int) * (size_t)T);
            if (!yg || !yr || !sc || !pos) { all_ran = false; free(yg); free(yr); free(sc); free(pos); break; }
            for (int t = 0; t < T; t++) pos[t] = t * 13;   // < floor_ (8192) so tau == 1.0f bit-exact on host & CUDA
            for (size_t i = 0; i < ns; i++) sc[i] = (float)((int)(RNDSC() % 2001u) - 1000) / 137.0f;
            for (int t = 0; t < T; t++)
                for (int hd = 0; hd < n; hd++) {
                    const float mag = (hd & 1) ? 0.05f : 5.0f;   // odd heads unclipped (f == 1), even heads clipped
                    for (int i = 0; i < d; i++) {
                        // Mix small and large terms so ascending vs reverse sum differs in ULP for d >= 16
                        const float v = (i == 0 && d >= 16) ? (mag * 3.1415927f)
                                                            : (mag * ((float)((int)(RNDSC() % 2001u) - 1000) / 1000.0f) * (i < 4 ? 1.0f : 0.017f));
                        yg[(size_t)t * rs + (size_t)hd * d + i] = v;
                        yr[(size_t)t * rs + (size_t)hd * d + i] = v;
                    }
                }
            const float thr = 22.6274166f, alpha = 0.1f, floor_ = 8192.0f;
            if (!gpu_ink2_test_scaled_clip(h, yg, sc, T, n, d, rs, thr, full, alpha, floor_, pos)) {
                all_ran = false;
            } else {
                for (int t = 0; t < T; t++)
                    for (int hd = 0; hd < n; hd++) {
                        float *yh = yr + (size_t)t * rs + (size_t)hd * d;
                        const float *sh = sc + (size_t)hd * d;
                        volatile float ss = 0.0f, ss_rev = 0.0f;
                        for (int i = 0; i < d; i++) {
                            volatile float v = yh[i] * sh[i];
                            yh[i] = v;
                            volatile float sq = v * v;
                            ss = ss + sq;
                        }
                        for (int i = d - 1; i >= 0; i--) {
                            volatile float v = yh[i];
                            volatile float sq = v * v;
                            ss_rev = ss_rev + sq;
                        }
                        if (d == 128 && memcmp((const void *)&ss, (const void *)&ss_rev, 4) != 0) order_sensitive++;
                        volatile float denom = sqrtf(ss) + 1e-6f;
                        volatile float inv = 1.0f / denom;
                        volatile float f = inv * thr;
                        if (f > 1.0f) f = 1.0f;
                        volatile float tau = 1.0f;
                        for (int i = 0; i < d; i++) {
                            volatile float r = yh[i] * f;
                            if (full) r = r * tau;
                            yh[i] = r;
                        }
                    }
                for (size_t i = 0; i < ny; i++) {
                    total_vals++;
                    if (memcmp(yg + i, yr + i, 4) != 0) total_diff++;
                }
            }
            free(yg); free(yr); free(sc); free(pos);
        }
#undef RNDSC
        gpu_ink2_free(h);
        CHECK(all_ran && total_diff == 0 && order_sensitive > 0,
              "(sc) k_ink2_scaled_clip direct bit-identity across 12 shapes (d=1..160, T=1..7, full=0/1): %s; "
              "%ld of %ld floats differ (want 0); %ld order-sensitive d=128 heads tested",
              all_ran ? "ran" : "did NOT run", total_diff, total_vals, order_sensitive);
    }
    // R4.48.33 (wa): the decode body's word reads assume a 4-aligned stack (cuMemAlloc's addresses are). With the
    // stack's device address 1, 2 or 3 bytes off that boundary, the route's launch takes the shipped byte kernel:
    // its answer equals the shipped k_mvseg_nvfp4's at the same address, every output bit for bit, at both expert
    // shapes, factors given and not. (Last in this file: without the guard a word read off its boundary fails the
    // context, so nothing after it would run.)
    {
        static const struct { int n_in, n_out; } sh[] = { { 2304, 2304 }, { 1152, 2304 } };
        static const int cnt[3] = { 1, 2, 5 };
        const int E = 3, ncol = 8;
        uint32_t seed = 7171u;
#define RNDU() (seed = seed * 1664525u + 1013904223u, seed >> 8)
        for (size_t k = 0; k < sizeof sh / sizeof *sh; k++) {
            const int n_in = sh[k].n_in, n_out = sh[k].n_out;
            const size_t wn = (size_t)E * n_out * (n_in / 64) * 36, yn = (size_t)ncol * n_out;
            unsigned char *w = malloc(wn);
            float *x = malloc(sizeof(float) * (size_t)ncol * n_in), *yr = malloc(sizeof(float) * yn);
            float *ys = malloc(sizeof(float) * yn), esc[3] = { 0.5f, 0.625f, 0.75f };
            if (!w || !x || !yr || !ys) { CHECK(0, "(wa) out of memory"); free(w); free(x); free(yr); free(ys); break; }
            for (size_t i = 0; i < wn; i++) w[i] = (unsigned char)RNDU();
            for (size_t i = 0; i < wn; i += 36) w[i] = (unsigned char)(0x30 + RNDU() % 16);   // finite block scales
            for (size_t i = 0; i < (size_t)ncol * n_in; i++) x[i] = (float)((int)(RNDU() % 2001u) - 1000) / 250.0f;
            for (int off = 1; off <= 3; off++)
                for (int wf = 0; wf < 2; wf++) {
                    gpu_ink2 *h = gpu_ink2_bind();
                    const bool ran = h && gpu_ink2_test_seg_misaligned(h, w, n_in, n_out, E, wf ? esc : NULL, cnt, x,
                                                                       off, yr, ys);
                    long nd = 0;
                    for (size_t i = 0; ran && i < yn; i++) nd += memcmp(yr + i, ys + i, 4) != 0;
                    CHECK(ran && nd == 0, "(wa) the stack %d byte%s off a 4-byte boundary, %d -> %d, factors %s: %s; %ld "
                          "of %zu outputs differ from the shipped k_mvseg_nvfp4's at the same address (want 0)", off,
                          off > 1 ? "s" : "", n_in, n_out, wf ? "given" : "none", ran ? "ran" : "did NOT run", nd, yn);
                    gpu_ink2_free(h);
                }
            free(w); free(x); free(yr); free(ys);
        }
#undef RNDU
    }
    // R4.48.64.22.6.1 (wq), R4.48.64.22.6: the four Inkling CUDA switches together on a model they all reach. The wide
    // tiny file's Q6_K twin (argv[7], test-inkling2-wide-q6k.gguf: H 256, a K/V row of 128, the attention projections and
    // the head in Q6_K): every row with RUNNER_INKLING2_CUDA_DENSE_RB, _DECODE_WIDE, _DENSE_GROUP and _UPLOAD_MERGE all
    // on ("1") equals every row with all four off ("0"), byte for byte, the K/V rings in float32 and in q8. -b 8, the
    // first 16 ids as a prompt (two chunks of 8: the Q6_K products at 8 columns, where the row-blocked twin runs), then
    // the other 8 one position a call (decode: the grouped projections, the merged uploads and, on the q8 ring, the wide
    // core); the window of 8 wraps the sliding rings. Each switch is counted where it acts: the row-blocked launches,
    // the wide cores (q8 ring), the grouped projections and the merged uploads, want > 0 with all four on and 0 with all
    // four off. The four values found in the environment are put back.
    {
        static const char *const sw[4] = { "RUNNER_INKLING2_CUDA_DENSE_RB", "RUNNER_INKLING2_CUDA_DECODE_WIDE",
                                           "RUNNER_INKLING2_CUDA_DENSE_GROUP", "RUNNER_INKLING2_CUDA_UPLOAD_MERGE" };
        if (argc <= 7) {
            CHECK(0, "(wq) the wide Q6_K tiny file is given (argv[7], test-inkling2-wide-q6k.gguf)");
        } else {
            char *kept[4];
            for (int k = 0; k < 4; k++) kept[k] = env_keep(sw[k]);
            int same = 0, sets = 0, q6 = 0;
            size_t V = 0;   // the file's vocabulary, from its first load
            long on_n[4] = { 0, 0, 0, 0 }, off_n[4] = { 0, 0, 0, 0 };   // DENSE_RB, DECODE_WIDE, DENSE_GROUP, UPLOAD_MERGE
            gguf_file gw;
            if (gguf_open_header(&gw, argv[7])) {   // the file's own types: the Q6_K projections DENSE_RB and the group take
                for (uint64_t i = 0; i < gw.n_tensors; i++) q6 += gw.tensors[i].type == T_Q6_K;
                gguf_close(&gw);
            }
            for (int q8 = 0; q8 < 2; q8++) {
                kv_q8_on = q8;
                float *rows[2] = { NULL, NULL };
                bool cuda[2] = { false, false };
                for (int arm = 0; arm < 2; arm++) {   // 0: all four "0" (off), 1: all four "1" (on)
                    for (int k = 0; k < 4; k++) plat_setenv(sw[k], arm ? "1" : "0");
                    long u0[3], u1[3];
                    const long rb0 = gpu_ink2_test_dense_rbs(NULL), dw0 = gpu_ink2_test_attn_dcws(NULL),
                               dg0 = gpu_ink2_test_dense_groups(NULL);
                    gpu_ink2_test_upload_merges(NULL, u0);
                    model_t *m = load(argv[7], true, false, 8);
                    rows[arm] = m ? prompt_then_steps(m, 16) : NULL;
                    if (m && !V) V = (size_t)m->n_vocab;
                    cuda[arm] = m && model_inkling2_cuda(m);
                    gpu_ink2_test_upload_merges(NULL, u1);
                    long *n = arm ? on_n : off_n;
                    n[0] += gpu_ink2_test_dense_rbs(NULL) - rb0;
                    if (q8) n[1] += gpu_ink2_test_attn_dcws(NULL) - dw0;
                    n[2] += gpu_ink2_test_dense_groups(NULL) - dg0;
                    for (int k = 0; k < 3; k++) n[3] += u1[k] - u0[k];
                    drop(m);
                }
                same += rows[0] && rows[1] && cuda[0] && cuda[1] && V && !memcmp(rows[0], rows[1], sizeof(float) * N_TOK * V);
                sets++;
                free(rows[0]); free(rows[1]);
            }
            kv_q8_on = false;
            CHECK(same == sets && q6 >= 21 && on_n[0] > 0 && on_n[1] > 0 && on_n[2] > 0 && on_n[3] > 0 &&
                  !off_n[0] && !off_n[1] && !off_n[2] && !off_n[3],
                  "(wq) the four switches on against all off on the wide Q6_K file: %d of %d row sets (f32 and q8 rings, "
                  "a 16-id prompt in two chunks of 8, then 8 decode steps) equal byte for byte (want all); %d Q6_K "
                  "tensors (want 21); on: row-blocked launches %ld, wide cores %ld (q8 ring), grouped projections %ld, "
                  "merged uploads %ld (want > 0 each); off: %ld, %ld, %ld, %ld (want 0 each)",
                  same, sets, q6, on_n[0], on_n[1], on_n[2], on_n[3], off_n[0], off_n[1], off_n[2], off_n[3]);
            // R4.48.64.22.6 (swd): each switch's value, the others left on (unset or empty, their default): "0" turns that
            // switch off (its count 0); empty and "1" leave it on (its count > 0); the rows equal across all three, byte
            // for byte. The q8 ring (where the wide core applies), the same prompt and steps as above.
            static const char *const val[3] = { "0", "", "1" };
            int sw_ok = 0, sw_same = 0;
            long cnt[4][3];
            for (int k = 0; k < 4; k++) {
                float *base = NULL;
                for (int v = 0; v < 3; v++) {
                    for (int j = 0; j < 4; j++) plat_setenv(sw[j], j == k ? val[v] : "");
                    kv_q8_on = true;
                    long u0[3], u1[3];
                    const long c0[3] = { gpu_ink2_test_dense_rbs(NULL), gpu_ink2_test_attn_dcws(NULL),
                                         gpu_ink2_test_dense_groups(NULL) };
                    gpu_ink2_test_upload_merges(NULL, u0);
                    model_t *m = load(argv[7], true, false, 8);
                    float *r = m ? prompt_then_steps(m, 16) : NULL;
                    gpu_ink2_test_upload_merges(NULL, u1);
                    kv_q8_on = false;
                    const long c1[3] = { gpu_ink2_test_dense_rbs(NULL), gpu_ink2_test_attn_dcws(NULL),
                                         gpu_ink2_test_dense_groups(NULL) };
                    cnt[k][v] = k < 3 ? c1[k] - c0[k] : (u1[0] - u0[0]) + (u1[1] - u0[1]) + (u1[2] - u0[2]);
                    sw_ok += m && model_inkling2_cuda(m) && (v == 0 ? cnt[k][v] == 0 : cnt[k][v] > 0);
                    if (!base) base = r;
                    else { sw_same += r && V && !memcmp(base, r, sizeof(float) * N_TOK * V); free(r); }
                    drop(m);
                }
                free(base);
            }
            for (int k = 0; k < 4; k++) env_put_back(sw[k], kept[k]);   // the values found, put back once
            CHECK(sw_ok == 12 && sw_same == 8,
                  "(swd) each switch's value, the others on: %d of 12 loads as wanted (\"0\" off, count 0; \"\" and \"1\" on, "
                  "count > 0); rows equal to the \"0\" load's in %d of 8 (want 8). Counts \"0\"/\"\"/\"1\": DENSE_RB "
                  "%ld/%ld/%ld, DECODE_WIDE %ld/%ld/%ld, DENSE_GROUP %ld/%ld/%ld, UPLOAD_MERGE %ld/%ld/%ld",
                  sw_ok, sw_same, cnt[0][0], cnt[0][1], cnt[0][2], cnt[1][0], cnt[1][1], cnt[1][2], cnt[2][0], cnt[2][1],
                  cnt[2][2], cnt[3][0], cnt[3][1], cnt[3][2]);
        }
    }
    // (sibq8): an explicit --kv q8 load (single-slot or same-slot) never forces a concurrent automatic load
    // onto q8 when f32 fits; only a true automatic sibling sharing the full share key inherits auto-selected q8.
    {
        if (argc <= 8) {
            CHECK(0, "(sibq8) the E=32 4096-context tiny file is given (argv[8], test-inkling2-e32.gguf)");
        } else {
            model_t a = { 0 }, b = { 0 }, c = { 0 }, b2 = { 0 }, c2 = { 0 };
            model_params p = { .n_ctx = 4096, .n_batch = 64, .n_threads = 2, .gpu_mode = GPU_AUTO, .n_seq = 2 };
            const bool oa = model_load(&a, argv[8], &p);
            const bool fa = oa && a.kv_f32 && !a.kv_q8;
            if (oa) model_free(&a);

            p.kv_q8 = true; p.kv_given = true; p.n_seq = 1;
            const bool ob = model_load(&b, argv[8], &p);
            p.kv_q8 = false; p.kv_given = false; p.n_seq = 2;
            const bool oc = model_load(&c, argv[8], &p);
            const bool fc = ob && b.kv_q8 && oc && c.kv_f32 && !c.kv_q8;
            if (oc) model_free(&c);
            if (ob) model_free(&b);

            p.kv_q8 = true; p.kv_given = true; p.n_seq = 2;
            const bool ob2 = model_load(&b2, argv[8], &p);
            p.kv_q8 = false; p.kv_given = false; p.n_seq = 2;
            const bool oc2 = model_load(&c2, argv[8], &p);
            const bool fc2 = ob2 && b2.kv_q8 && oc2 && c2.kv_f32 && !c2.kv_q8;
            if (oc2) model_free(&c2);
            if (ob2) model_free(&b2);

            CHECK(fa && fc && fc2,
                  "(sibq8) explicit --kv q8 load never contaminates concurrent automatic loads on E=32 -c 4096 "
                  "(alone f32=%d, alongside n_seq=1 explicit q8 -> f32=%d, alongside n_seq=2 explicit q8 -> f32=%d)",
                  fa, fc, fc2);
        }
    }
    // (tier0ulp) & (ink2pfx): tiered GDDR7-head + pinned-UVA-tail global K/V rings (RUNNER_TEST_INK2_TIER_ROWS=11,
    // crossed mid-chunk at positions 8..15 and decoded across 16..23) match untiered CUDA 0-ULP on both f32 and q8
    // global rings, and model_inkling2_prefix_save/load forks an exact mid-sequence prefix across two independent
    // instances (CPU and tiered CUDA) with 0-ULP continuation identity.
    if (argc > 7) {
        char *kept_tr = env_keep("RUNNER_TEST_INK2_TIER_ROWS");
        int tier_ok = 0, pfx_ok = 0;
        for (int q8 = 0; q8 < 2; q8++) {
            kv_q8_on = q8 != 0;
            plat_setenv("RUNNER_TEST_INK2_TIER_ROWS", "");
            model_t *m_base = load(argv[7], true, false, 8);
            const size_t V = m_base ? (size_t)m_base->n_vocab : 0;
            const size_t fit_base = m_base ? model_inkling2_cuda_slot_fit_bytes(m_base) : 0;
            float *r_base = m_base ? prompt_then_steps(m_base, 16) : NULL;
            const bool c_base = m_base && model_inkling2_cuda(m_base);
            drop(m_base);

            plat_setenv("RUNNER_TEST_INK2_TIER_ROWS", "11");
            model_t *m_tier = load(argv[7], true, false, 8);
            const size_t fit_tier = m_tier ? model_inkling2_cuda_slot_fit_bytes(m_tier) : 0;
            float *r_tier = m_tier ? prompt_then_steps(m_tier, 16) : NULL;
            const bool c_tier = m_tier && model_inkling2_cuda(m_tier);
            drop(m_tier);

            if (c_base && c_tier && r_base && r_tier && V > 0 && fit_tier > 0 && fit_tier <= fit_base &&
                !memcmp(r_base, r_tier, sizeof(float) * N_TOK * V))
                tier_ok++;
            free(r_base);
            free(r_tier);

            // Prefix save at 14 tokens (past the 11-row tier boundary!) on slot A, restore onto fresh slot B,
            // and verify continuation tokens 14..23 match uninterrupted slot A byte-for-byte on both CUDA and CPU.
            for (int dev_arm = 0; dev_arm < 2; dev_arm++) {
                plat_setenv("RUNNER_TEST_INK2_TIER_ROWS", dev_arm ? "11" : "");
                model_t *ma = load(argv[7], dev_arm != 0, false, 8);
                model_t *mb = load(argv[7], dev_arm != 0, false, 8);
                bool arm_ok = ma && mb && (!dev_arm || (model_inkling2_cuda(ma) && model_inkling2_cuda(mb)));
                int32_t ids[24];
                for (int t = 0; t < 24; t++) ids[t] = 1 + (t * 7) % 31;
                size_t pb = arm_ok ? model_inkling2_prefix_bytes(ma, 14) : 0;
                uint8_t *snap = pb ? malloc(pb) : NULL;
                arm_ok = arm_ok && pb > 0 && snap != NULL &&
                         model_inkling2_forward(ma, ids, 14, 0, true, false) != NULL &&
                         model_inkling2_prefix_save(ma, snap, 14) &&
                         model_inkling2_prefix_load(mb, snap, 14);
                float *la = arm_ok ? model_inkling2_forward(ma, ids + 14, 6, 14, true, false) : NULL;
                float *lb = arm_ok ? model_inkling2_forward(mb, ids + 14, 6, 14, true, false) : NULL;
                arm_ok = arm_ok && la && lb && !memcmp(la, lb, sizeof(float) * (size_t)ma->n_vocab);
                for (int s = 20; arm_ok && s < 24; s++) {
                    la = model_inkling2_forward(ma, ids + s, 1, s, true, false);
                    lb = model_inkling2_forward(mb, ids + s, 1, s, true, false);
                    arm_ok = la && lb && !memcmp(la, lb, sizeof(float) * (size_t)ma->n_vocab);
                }
                if (arm_ok) pfx_ok++;
                free(snap);
                drop(ma);
                drop(mb);
            }
        }
        kv_q8_on = false;
        env_put_back("RUNNER_TEST_INK2_TIER_ROWS", kept_tr);
        CHECK(tier_ok == 2,
              "(tier0ulp) tiered GDDR7-head (11 rows) + UVA-tail global rings match untiered CUDA 0-ULP across "
              "prefill chunk boundary crossing and decode on f32 and q8 (%d/2)", tier_ok);
        CHECK(pfx_ok == 4,
              "(ink2pfx) model_inkling2_prefix_save/load across independent slots matches uninterrupted continuation "
              "0-ULP on CPU and tiered CUDA for f32 and q8 (%d/4)", pfx_ok);
    }
    if (skips && fails) printf("FAIL %d (%d skipped)\n", fails, skips);
    else if (skips) printf("PASS (%d skipped, not passes)\n", skips);
    else printf(fails ? "FAIL %d\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
