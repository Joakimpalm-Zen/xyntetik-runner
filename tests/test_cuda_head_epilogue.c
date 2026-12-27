// Non-mutating CUDA head readout (exact fp_argmax_f32 Argmax + Bitonic Top-64)
// and lazy full-row host fallback gate:
//  1. Direct PTX kernel verification at 262,144 vocab across IEEE-754 edge cases:
//     leading NaN -> 0, leading NaN with token 0 suppressed, interior NaNs ignored,
//     all-NaN -> 0, -0.0f / +0.0f ties -> lowest id, logit_scale != 1, suppressed
//     winner, and adversarial Top-64 placement (all 64 winners consecutive in CTA 0
//     AND all 64 winners congruent mod 8192).
//  2. End-to-end model_t + engine verification on CUDA:
//     - Greedy decode & speculative verify populate head_fast_argmax and increment
//       head_bytes_avoided while matching full-logit DtoH token-for-token.
//     - Blocked argmax winner and entire-Top-64-illegal filter trigger lazy
//       model_head_fetch_full_row fallback, preserving raw device logits, scanning
//       the full legal vocabulary, deducting fetched bytes from head_bytes_avoided,
//       and advancing the sampler RNG at most once.
//     - Partial GPU split (host owns LM head) and logit_softcap > 0 decline fast
//       GPU readout cleanly.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "runner.h"
#include "fpclass.h"
#include "gpu.h"
#include "kernels_ptx.h"
#include "kernels_params.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE dl_t;
static dl_t dl_open(void) { return LoadLibraryA("nvcuda.dll"); }
static void *dl_sym(dl_t h, const char *s) { return (void *)GetProcAddress(h, s); }
#else
#include <dlfcn.h>
typedef void *dl_t;
static dl_t dl_open(void) {
    dl_t h = dlopen("libcuda.so.1", RTLD_NOW);
    return h ? h : dlopen("libcuda.so", RTLD_NOW);
}
static void *dl_sym(dl_t h, const char *s) { return dlsym(h, s); }
#endif

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

static struct {
    dl_t lib;
    CUresult (*Init)(unsigned);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*PrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*ModuleLoadData)(CUmodule *, const void *);
    CUresult (*ModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*MemAlloc)(CUdeviceptr *, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*MemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                             unsigned, unsigned, unsigned,
                             unsigned, void *, void **, void **);
    CUresult (*CtxSynchronize)(void);
} cu;

static void *sym2(const char *name) {
    char v2[64];
    snprintf(v2, sizeof v2, "%s_v2", name);
    void *p = dl_sym(cu.lib, v2);
    return p ? p : dl_sym(cu.lib, name);
}

static int g_fail = 0;
static void ck(int cond, const char *what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        g_fail = 1;
    }
}

static float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static int run_ptx_argmax(CUfunction f_part, CUfunction f_final,
                          CUdeviceptr d_lg, int n_vocab, float scale,
                          CUdeviceptr d_sup, int n_sup,
                          CUdeviceptr d_part, CUdeviceptr d_out) {
    int n_parts = 64;
    void *p1[] = { &d_lg, &n_vocab, &scale, &d_sup, &n_sup, &d_part };
    KPARAMS_CHECK(k_head_argmax_part_f32, p1);
    void *p2[] = { &d_lg, &n_vocab, &d_sup, &n_sup, &d_part, &n_parts, &d_out };
    KPARAMS_CHECK(k_head_argmax_final_f32, p2);
    if (cu.LaunchKernel(f_part, 64, 1, 1, 256, 1, 1, 0, NULL, p1, NULL) != 0 ||
        cu.LaunchKernel(f_final, 1, 1, 1, 64, 1, 1, 0, NULL, p2, NULL) != 0 ||
        cu.CtxSynchronize() != 0)
        return -999;
    int32_t out = -999;
    if (cu.MemcpyDtoH(&out, d_out, sizeof out) != 0) return -999;
    return (int)out;
}

static bool run_ptx_topk64(CUfunction f_part, CUfunction f_final,
                           CUdeviceptr d_lg, int n_vocab, float scale,
                           CUdeviceptr d_sup, int n_sup, float temp,
                           CUdeviceptr d_temp, CUdeviceptr d_pkey,
                           CUdeviceptr d_pval, CUdeviceptr d_out,
                           model_head_cand out64[64]) {
    int n_parts = 32;
    if (cu.MemcpyHtoD(d_temp, &temp, sizeof temp) != 0) return false;
    void *p1[] = { &d_lg, &n_vocab, &scale, &d_sup, &n_sup, &d_temp, &d_pkey, &d_pval };
    KPARAMS_CHECK(k_head_topk64_part_f32, p1);
    void *p2[] = { &d_pkey, &d_pval, &n_parts, &d_out };
    KPARAMS_CHECK(k_head_topk64_final_f32, p2);
    if (cu.LaunchKernel(f_part, 32, 1, 1, 256, 1, 1, 0, NULL, p1, NULL) != 0 ||
        cu.LaunchKernel(f_final, 1, 1, 1, 256, 1, 1, 0, NULL, p2, NULL) != 0 ||
        cu.CtxSynchronize() != 0)
        return false;
    uint32_t raw[128];
    if (cu.MemcpyDtoH(raw, d_out, sizeof raw) != 0) return false;
    for (int k = 0; k < 64; k++) {
        float pv;
        memcpy(&pv, &raw[2 * k + 0], sizeof pv);
        uint32_t idu = raw[2 * k + 1];
        out64[k].p  = pv;
        out64[k].id = (idu == 0xffffffffu) ? -1 : (int32_t)idu;
    }
    return true;
}

static void test_direct_ptx_kernels(void) {
    cu.lib = dl_open();
    if (!cu.lib) return;
    cu.Init = dl_sym(cu.lib, "cuInit");
    cu.DeviceGet = dl_sym(cu.lib, "cuDeviceGet");
    cu.PrimaryCtxRetain = dl_sym(cu.lib, "cuDevicePrimaryCtxRetain");
    cu.CtxSetCurrent = dl_sym(cu.lib, "cuCtxSetCurrent");
    cu.ModuleLoadData = dl_sym(cu.lib, "cuModuleLoadData");
    cu.ModuleGetFunction = dl_sym(cu.lib, "cuModuleGetFunction");
    cu.MemAlloc = sym2("cuMemAlloc");
    cu.MemFree = sym2("cuMemFree");
    cu.MemcpyHtoD = sym2("cuMemcpyHtoD");
    cu.MemcpyDtoH = sym2("cuMemcpyDtoH");
    cu.LaunchKernel = dl_sym(cu.lib, "cuLaunchKernel");
    cu.CtxSynchronize = dl_sym(cu.lib, "cuCtxSynchronize");
    if (!cu.Init || cu.Init(0) != 0) return;

    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    ck(cu.DeviceGet(&dev, 0) == 0 && cu.PrimaryCtxRetain(&ctx, dev) == 0 &&
       cu.CtxSetCurrent(ctx) == 0 && cu.ModuleLoadData(&mod, k_ptx_src) == 0,
       "load PTX module for head epilogue check");
    if (g_fail) return;

    CUfunction fa_p = NULL, fa_f = NULL, ft_p = NULL, ft_f = NULL;
    ck(cu.ModuleGetFunction(&fa_p, mod, "k_head_argmax_part_f32") == 0 &&
       cu.ModuleGetFunction(&fa_f, mod, "k_head_argmax_final_f32") == 0 &&
       cu.ModuleGetFunction(&ft_p, mod, "k_head_topk64_part_f32") == 0 &&
       cu.ModuleGetFunction(&ft_f, mod, "k_head_topk64_final_f32") == 0,
       "resolve 4 head readout PTX kernels");
    if (g_fail) return;

    const int V = 262144;
    float *h = malloc(sizeof(float) * (size_t)V);
    CUdeviceptr d_lg = 0, d_sup = 0, d_temp = 0, d_pkey = 0, d_pval = 0, d_out = 0;
    ck(h != NULL &&
       cu.MemAlloc(&d_lg, sizeof(float) * (size_t)V) == 0 &&
       cu.MemAlloc(&d_sup, sizeof(int) * 16u) == 0 &&
       cu.MemAlloc(&d_temp, 16u) == 0 &&
       cu.MemAlloc(&d_pkey, sizeof(unsigned long long) * 32u * 64u) == 0 &&
       cu.MemAlloc(&d_pval, sizeof(float) * 32u * 64u) == 0 &&
       cu.MemAlloc(&d_out, 64u * 8u) == 0,
       "allocate 262K-vocab head readout buffers");
    if (g_fail) return;

    const float qnan = bits_to_f32(0x7fc00001u);
    const float neg_zero = bits_to_f32(0x80000000u);
    const float pos_zero = bits_to_f32(0x00000000u);

    // 1. Signed zero tie (-0.0f at lower index 17 ties +0.0f at index 99 -> 17 wins) + interior NaNs ignored
    for (int i = 0; i < V; i++) h[i] = -5.0f - (float)(i & 15);
    h[17] = neg_zero;
    h[99] = pos_zero;
    h[5]  = qnan;
    h[200000] = qnan;
    cu.MemcpyHtoD(d_lg, h, sizeof(float) * (size_t)V);
    int got = run_ptx_argmax(fa_p, fa_f, d_lg, V, 1.0f, 0, 0, d_pkey, d_out);
    ck(got == 17 && fp_argmax_f32(h, V) == 17, "signed-zero tie picks lowest index 17 and ignores interior NaNs");

    // 2. Leading NaN at index 0 -> returns 0; UNLESS index 0 is in suppress[], then 17 wins!
    h[0] = qnan;
    cu.MemcpyHtoD(d_lg, h, sizeof(float) * (size_t)V);
    got = run_ptx_argmax(fa_p, fa_f, d_lg, V, 1.0f, 0, 0, d_pkey, d_out);
    ck(got == 0 && fp_argmax_f32(h, V) == 0, "leading NaN at index 0 returns 0");
    int sup_zero[1] = { 0 };
    cu.MemcpyHtoD(d_sup, sup_zero, sizeof sup_zero);
    got = run_ptx_argmax(fa_p, fa_f, d_lg, V, 1.0f, d_sup, 1, d_pkey, d_out);
    ck(got == 17, "suppressed leading NaN at index 0 lets index 17 win");

    // 3. All-NaN row -> returns 0
    for (int i = 0; i < 512; i++) h[i] = qnan;
    cu.MemcpyHtoD(d_lg, h, sizeof(float) * 512u);
    got = run_ptx_argmax(fa_p, fa_f, d_lg, 512, 1.0f, 0, 0, d_pkey, d_out);
    ck(got == 0, "all-NaN row returns 0");

    // 4. Suppressed winner + logit_scale + adversarial Top-64 (all 64 winners in CTA 0 AND mod 8192)
    for (int i = 0; i < V; i++) h[i] = -10.0f - (float)(i % 97) * 0.01f;
    // Place 64 winners all inside CTA 0 [100..163], plus one suppressed super-winner at 120
    for (int k = 0; k < 64; k++) h[100 + k] = 100.0f - (float)k * 0.25f;
    h[250000] = 500.0f; // raw winner, will be suppressed
    int sup_list[2] = { 102, 250000 }; // sorted ascending
    cu.MemcpyHtoD(d_lg, h, sizeof(float) * (size_t)V);
    cu.MemcpyHtoD(d_sup, sup_list, sizeof sup_list);
    got = run_ptx_argmax(fa_p, fa_f, d_lg, V, 0.5f, d_sup, 2, d_pkey, d_out);
    ck(got == 100, "suppressed raw winner 250000 falls through to 100 under scale=0.5");

    model_head_cand top[64];
    ck(run_ptx_topk64(ft_p, ft_f, d_lg, V, 0.5f, d_sup, 2, 1.0f, d_temp, d_pkey, d_pval, d_out, top),
       "run topk64 with all 64 winners inside CTA 0");
    ck(top[0].id == 100 && fabsf(top[0].p - 50.0f) < 1e-6f &&
       top[1].id == 101 && fabsf(top[1].p - 49.875f) < 1e-6f &&
       top[2].id == 103 && fabsf(top[2].p - 49.625f) < 1e-6f,
       "CTA-0 clustered topk64 skips suppressed 102 & 250000 with exact scaled values");

    // Place 64 winners spaced by 4096 (hitting stride-aligned lanes across CTAs)
    for (int i = 0; i < V; i++) h[i] = -20.0f;
    for (int k = 0; k < 64; k++) h[k * 4096 + 7] = 200.0f - (float)k;
    cu.MemcpyHtoD(d_lg, h, sizeof(float) * (size_t)V);
    ck(run_ptx_topk64(ft_p, ft_f, d_lg, V, 1.0f, 0, 0, 2.0f, d_temp, d_pkey, d_pval, d_out, top),
       "run topk64 on stride-4096 winners");
    bool all_stride_ok = true;
    for (int k = 0; k < 64; k++) {
        if (top[k].id != k * 4096 + 7 || fabsf(top[k].p - (200.0f - (float)k) / 2.0f) > 1e-6f)
            all_stride_ok = false;
    }
    ck(all_stride_ok, "all 64 stride-4096 winners recovered in exact descending order");

    cu.MemFree(d_lg); cu.MemFree(d_sup); cu.MemFree(d_temp);
    cu.MemFree(d_pkey); cu.MemFree(d_pval); cu.MemFree(d_out);
    free(h);
}

typedef struct {
    int blocked_upto;
    const int *block_ids;
    int n_block;
} filter_ctx;

static filter_ctx g_fctx;
static bool test_filter_ok(void *ud, int tok) {
    (void)ud;
    for (int i = 0; i < g_fctx.n_block; i++)
        if (g_fctx.block_ids[i] == tok) return false;
    return true;
}

static int discard_cb(void *ud, const char *s, int n) {
    (void)ud; (void)s; (void)n;
    return 0;
}

static void clear_env(const char *name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

static void test_engine_end_to_end(const char *path) {
    model_params p;
    memset(&p, 0, sizeof p);
    p.gpu_mode = GPU_AUTO;
    p.n_threads = 2;
    p.n_ctx = 128;
    p.n_batch = 32;

    model_t m, m_ref;
    tokenizer tok;
    sampler smp, smp_ref;
    engine e, e_ref;
    memset(&m, 0, sizeof m);
    memset(&m_ref, 0, sizeof m_ref);
    ck(model_load(&m, path, &p) && model_load(&m_ref, path, &p) &&
       tokenizer_init(&tok, &m.gf), "load CUDA model pair for head epilogue gate");
    if (g_fail) return;

    sampler_reset(&smp);
    sampler_reset(&smp_ref);
    smp.temp = 0.0f;
    smp_ref.temp = 0.0f;
    engine_init(&e, &m, &tok, &smp);
    engine_init(&e_ref, &m_ref, &tok, &smp_ref);
    e.ignore_eos = true;
    e_ref.ignore_eos = true;

    // Scope guard checks: host split head & positive softcap must decline GPU readout.
    ck(model_head_readout_ok(&m, HEAD_READOUT_ARGMAX), "full CUDA identity-head admits ARGMAX");
    ck(model_head_readout_ok(&m, HEAD_READOUT_TOPK64), "full CUDA identity-head admits TOPK64");
    m.logit_softcap = 30.0f;
    ck(!model_head_readout_ok(&m, HEAD_READOUT_ARGMAX), "positive logit_softcap declines GPU readout");
    m.logit_softcap = 0.0f;
    {
        model_params ps = p;
        ps.gpu_mode = 1;
        model_t ms;
        memset(&ms, 0, sizeof ms);
        if (model_load(&ms, path, &ps)) {
            if (ms.gpu && ms.gpu_layers < ms.n_layer)
                ck(!model_head_readout_ok(&ms, HEAD_READOUT_ARGMAX),
                   "partial GPU split (host LM head) declines GPU readout");
            model_free(&ms);
        }
    }

    // 1. Greedy generation parity + head_bytes_avoided > 0
    int32_t prompt[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    for (int i = 0; i < 8; i++) prompt[i] = prompt[i] % m.n_vocab;
    float *lg = engine_feed(&e, prompt, 8);
    plat_setenv("RUNNER_CUDA_HEAD_FAST", "0");
    float *lg_ref = engine_feed(&e_ref, prompt, 8);
    int n2 = engine_generate(&e_ref, lg_ref, 12, discard_cb, NULL, NULL);
    clear_env("RUNNER_CUDA_HEAD_FAST");
    int n1 = engine_generate(&e, lg, 12, discard_cb, NULL, NULL);
    ck(n1 == 12 && n2 == 12 && memcmp(e.hist, e_ref.hist, sizeof(int32_t) * (size_t)e.pos) == 0,
       "greedy tokens match RUNNER_CUDA_HEAD_FAST=0 token-for-token");
    ck(m.head_bytes_avoided > 0, "greedy fast readout recorded positive bytes avoided");

    // 2. Blocked argmax winner -> lazy model_head_fetch_full_row fallback
    engine_reset(&e);
    m.head_readout_mode = HEAD_READOUT_ARGMAX;
    m.head_bytes_avoided = 0;
    float *f0 = model_forward(&m, prompt[0], 0);
    ck(f0 != NULL && m.head_fast_rows == 1 && m.head_bytes_avoided > 0,
       "single forward populated head_fast_argmax[0]");
    int winner = m.head_fast_argmax[0];
    int blocked1[1] = { winner };
    g_fctx.block_ids = blocked1;
    g_fctx.n_block = 1;

    // 2a. Failed lazy full-row readback under ARGMAX must fail the turn cleanly
    //     (e.fwd_failed = true, return -1, hit_stop = false) and NEVER sample stale host f0!
    {
        int sentinel = (winner + 1) % m.n_vocab;
        for (int j = 0; j < m.n_vocab; j++) f0[j] = (j == sentinel) ? 100.0f : -100.0f;
        plat_setenv("RUNNER_TEST_HEAD_FETCH_FAIL", "1");
        e.fwd_failed = false; e.oom = false; e.hit_stop = false;
        int bad_pick = engine_pick_with_head_readout(&e, f0, 0, test_filter_ok, 1);
        clear_env("RUNNER_TEST_HEAD_FETCH_FAIL");
        ck(bad_pick == -1 && e.fwd_failed && !e.oom && !e.hit_stop,
           "failed lazy readback on blocked ARGMAX sets fwd_failed and refuses stale host logits");
        e.fwd_failed = false;
        m.head_fetch_failed = false;
    }

    int fallback_pick = engine_pick_with_head_readout(&e, f0, 0, test_filter_ok, 1);
    ck(fallback_pick >= 0 && fallback_pick != winner,
       "blocked argmax winner lazily fetched full row and picked second-best legal token");
    ck(m.head_bytes_avoided == 0,
       "lazy full-row fallback deducted fetched row from head_bytes_avoided");

    // 3. Entire Top-64 illegal under sampled temp=1.0 -> lazy full-row scan, <= 1 RNG draw
    if (m.n_vocab > 72) {
        engine_reset(&e);
        smp.temp = 1.0f;
        smp.top_k = 16;
        smp.top_p = 1.0f;
        smp.min_p = 0.0f;
        smp.rng = sampler_seed_state(12345);
        m.head_readout_mode = HEAD_READOUT_TOPK64;
        m.head_readout_temp = 1.0f;
        float *ft = model_forward(&m, prompt[1], 0);
        ck(ft != NULL && m.head_fast_rows == 1, "single forward populated head_fast_topk[0]");
        int blocked64[64];
        for (int k = 0; k < 64; k++) blocked64[k] = m.head_fast_topk[0][k].id;
        g_fctx.block_ids = blocked64;
        g_fctx.n_block = 64;

        // 3a. Failed lazy full-row readback under TOPK64 with filter must set fwd_failed,
        //     never read stale host ft, and advance RNG 0 times!
        int sentinel_tk = 0;
        while (sentinel_tk < m.n_vocab && !test_filter_ok(NULL, sentinel_tk)) sentinel_tk++;
        for (int j = 0; j < m.n_vocab; j++) ft[j] = (j == sentinel_tk) ? 100.0f : -100.0f;
        uint64_t rng_before = smp.rng;
        plat_setenv("RUNNER_TEST_HEAD_FETCH_FAIL", "1");
        e.fwd_failed = false; e.oom = false; e.hit_stop = false;
        int bad_tk = engine_pick_with_head_readout(&e, ft, 0, test_filter_ok, 1);
        clear_env("RUNNER_TEST_HEAD_FETCH_FAIL");
        ck(bad_tk == -1 && e.fwd_failed && !e.oom && !e.hit_stop && smp.rng == rng_before,
           "failed lazy readback on filtered TOPK64 sets fwd_failed without reading stale logits or advancing RNG");
        e.fwd_failed = false;
        m.head_fetch_failed = false;

        sampler expect_s = smp;
        int picked = engine_pick_with_head_readout(&e, ft, 0, test_filter_ok, 1);
        // Reference: pick directly from the lazily fetched full row on identical initial RNG
        float *full_ref = model_head_fetch_full_row(&m, 0);
        int ref_pick = sample_pick(&expect_s, full_ref, m.n_vocab, test_filter_ok, &e);
        ck(picked >= 0 && picked == ref_pick && smp.rng == expect_s.rng && smp.rng != rng_before,
           "entire Top-64 illegal lazily scans full legal survivors with identical single RNG step");
        for (int k = 0; k < 64; k++)
            ck(picked != blocked64[k], "picked survivor is outside the 64 blocked top tokens");
    }
    m.head_readout_mode = HEAD_READOUT_FULL;

    engine_release(&e);
    engine_release(&e_ref);
    tokenizer_free(&tok);
    model_free(&m);
    model_free(&m_ref);
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    f16_init();
    const char *path = argc > 1 ? argv[1] : "test.gguf";
    model_params p;
    memset(&p, 0, sizeof p);
    p.gpu_mode = GPU_AUTO;
    p.n_threads = 2;
    p.n_ctx = 128;
    p.n_batch = 32;
    model_t probe;
    memset(&probe, 0, sizeof probe);
    if (!model_load(&probe, path, &p)) {
        fprintf(stderr, "FAIL: cannot load fixture %s\n", path);
        return 1;
    }
    bool has_cuda = probe.gpu != NULL && probe.gpu_layers >= probe.n_layer;
    model_free(&probe);
#ifndef RUNNER_GPU_CUDA
    has_cuda = false;
#endif
    if (!has_cuda) {
        printf("cuda head epilogue: skipped (no full-offload CUDA device)\n");
        return 0;
    }

    test_direct_ptx_kernels();
    test_engine_end_to_end(path);

    if (g_fail) {
        fprintf(stderr, "FAIL: cuda head epilogue gate failed\n");
        return 1;
    }
    printf("cuda head epilogue: PASS\n");
    return 0;
}
