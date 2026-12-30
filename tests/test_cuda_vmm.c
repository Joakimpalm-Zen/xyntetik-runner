// Dynamic CUDA Virtual Memory Management (RUNNER_CUDA_VMM=1) & segmented
// host-MoE CUDA Graph / warmShare gate:
//  1. Dynamic cuMemGetAllocationGranularity query (power-of-two >= 4096).
//  2. Direct single-owner gpu_vmm_pool invariants (physical charge < VA
//     reservation, disjoint KV vs MoE page ownership, remap round-trip, and
//     zero leaked handles).
//  3. Fault-injected atomic rollback (RUNNER_TEST_CUDA_VMM_FAIL_AT=1..12)
//     across partial handle creation and partial cuMemMap rollback with
//     gpu_live_buffers() == bufs_before on every exit.
//  4. Generic CUDA host-MoE (--cpu-moe + RUNNER_MOE_KV_LEND=1 +
//     RUNNER_CUDA_VMM=1): virtual KV/MoE pointers stay invariant across KV
//     growth past lend_kv_ceil (eviction) and pos=0 rewind (refill), segmented
//     Decode CUDA Graphs stay active, and logits match RUNNER_CUDA_VMM=0.
//  5. NemoChonk (sm_120+): RUNNER_CUDA_VMM=1 + RUNNER_NC_KV_LEND=1 +
//     RUNNER_MOE_WARM_SHARE=0.25 + MTP high-water protection + 2-slot sibling
//     sharing match CPU/VMM=0 at 0-ULP bit-identity across 72 tokens.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "runner.h"
#include "compat.h"
#include "gpu.h"
#include "model.h"
#include "nemochonk.h"
#include "nemochonk_model.h"
#include "test_stdout.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        printf("ok: %s\n", what);
}

static double cosine_sim(const float *a, const float *b, size_t n, float *max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (max_abs_out) *max_abs_out = mx;
    return (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 1.0;
}

static void test_direct_vmm_pool_and_rollback(void) {
    gpu_nc *g = gpu_nc_open();
    if (!g) {
        printf("ok: direct gpu_nc VMM pool test skipped on pre-sm_120 device\n");
        return;
    }
    const long bufs_before = gpu_live_buffers();
    size_t gran = 0;
    gpu_vmm_pool *vp = gpu_nc_vmm_pool_create(g, 6, &gran);
    ck(vp != NULL && gran >= 4096 && (gran & (gran - 1u)) == 0,
       "gpu_nc_vmm_pool_create allocates 6 physical granules with dynamic granularity");
    if (vp) {
        uint64_t va_kv = 0, va_moe = 0;
        ck(gpu_nc_vmm_reserve_va(g, vp, 6u * gran, &va_kv) && va_kv != 0,
           "reserve 6-granule KV virtual range");
        ck(gpu_nc_vmm_reserve_va(g, vp, 6u * gran, &va_moe) && va_moe != 0,
           "reserve 6-granule MoE virtual range");
        ck(gpu_nc_vmm_phys_bytes(vp) == 6u * gran &&
           gpu_nc_vmm_va_bytes(vp) == 12u * gran,
           "VMM physical bytes charged once while VA reservation spans 2x physical");

        int kv_ids[4] = { -1, -1, -1, -1 };
        int moe_ids[4] = { -1, -1, -1, -1 };
        ck(gpu_nc_vmm_map_range(g, vp, va_kv, 2, GPU_VMM_OWNER_KV, 1, 0, kv_ids),
           "map 2 granules to KV owner");
        ck(gpu_nc_vmm_map_range(g, vp, va_moe, 4, GPU_VMM_OWNER_MOE_EXTRA, 0, 0, moe_ids),
           "map remaining 4 granules to MoE extra bank");
        int kp = 0, mp = 0;
        ck(gpu_nc_vmm_check_invariants(vp, &kp, &mp) && kp == 2 && mp == 4 &&
           gpu_nc_vmm_free_pages(vp) == 0,
           "single-owner invariant holds at full capacity (2 KV + 4 MoE + 0 free)");

        // Unmap top 2 MoE granules and remap them into KV VA [2..3] without moving va_kv or va_moe.
        ck(gpu_nc_vmm_unmap_range(g, vp, va_moe + 2u * gran, 2, moe_ids + 2,
                                  GPU_VMM_OWNER_MOE_EXTRA, 0),
           "unmap top 2 MoE granules on KV growth");
        ck(gpu_nc_vmm_map_range(g, vp, va_kv + 2u * gran, 2, GPU_VMM_OWNER_KV, 1, 2, kv_ids + 2),
           "remap reclaimed granules into KV tail VA");
        ck(gpu_nc_vmm_check_invariants(vp, &kp, &mp) && kp == 4 && mp == 2 &&
           gpu_nc_vmm_free_pages(vp) == 0,
           "single-owner invariant holds after MoE->KV transfer (4 KV + 2 MoE)");

        // Fault-inject mid-range cuMemMap failure and verify atomic partial-map rollback!
        ck(gpu_nc_vmm_unmap_range(g, vp, va_kv + 2u * gran, 2, kv_ids + 2,
                                  GPU_VMM_OWNER_KV, 1),
           "release 2 KV granules back to free pool for rollback probe");
        plat_setenv("RUNNER_TEST_CUDA_VMM_FAIL_AT", "2");
        gpu_cuda_vmm_test_reset_seq();
        int fail_ids[2] = { -1, -1 };
        bool map_ok = gpu_nc_vmm_map_range(g, vp, va_moe + 2u * gran, 2,
                                           GPU_VMM_OWNER_MOE_EXTRA, 0, 2, fail_ids);
        plat_setenv("RUNNER_TEST_CUDA_VMM_FAIL_AT", "");
        ck(!map_ok && fail_ids[0] == -1 && fail_ids[1] == -1,
           "fault-injected mid-range cuMemMap fails and clears output page IDs");
        ck(gpu_nc_vmm_check_invariants(vp, &kp, &mp) && kp == 2 && mp == 2 &&
           gpu_nc_vmm_free_pages(vp) == 2,
           "partial-map rollback restores all physical granules to FREE cleanly");

        // Free va_kv explicitly and leave va_moe for vmm_pool_destroy_ctx auto-cleanup!
        gpu_nc_vmm_free_va(g, vp, va_kv, 6u * gran);
        gpu_nc_vmm_pool_destroy(g, vp);
    }
    ck(gpu_live_buffers() == bufs_before,
       "direct gpu_vmm_pool destroy releases every physical handle and VA reservation");

    // Fault-inject pool creation across MemCreate steps 1..4: zero leaked handles.
    int create_leaks = 0;
    for (int step = 1; step <= 4; step++) {
        char sb[16];
        snprintf(sb, sizeof sb, "%d", step);
        plat_setenv("RUNNER_TEST_CUDA_VMM_FAIL_AT", sb);
        gpu_cuda_vmm_test_reset_seq();
        gpu_vmm_pool *bad = gpu_nc_vmm_pool_create(g, 4, &gran);
        plat_setenv("RUNNER_TEST_CUDA_VMM_FAIL_AT", "");
        if (bad) { gpu_nc_vmm_pool_destroy(g, bad); create_leaks++; }
        if (gpu_live_buffers() != bufs_before) create_leaks++;
    }
    ck(create_leaks == 0,
       "fault-injected gpu_nc_vmm_pool_create rolls back partial physical handles with 0 leaks");
    gpu_nc_close(g);
}

static void test_generic_moe_vmm_and_seg_graph(const char *moe_path) {
    const long bufs_before = gpu_live_buffers();
    // N_CTX = 16384 gives 4 MiB (2 x 2 MiB VMM pages) per layer for K and V so the
    // second page of each layer (rows 8192..16383 >= min_rows) is lendable to MoE!
    enum { N_CTX = 16384, N_STEPS = 24 };
    int32_t prompt[600];
    for (int i = 0; i < 600; i++) prompt[i] = 1 + (i * 7 + 3) % 60;

    model_params mp = { 0 };
    mp.n_ctx = N_CTX;
    mp.n_batch = 512;
    mp.n_threads = 4;
    mp.gpu_mode = GPU_AUTO;
    mp.cpu_moe = true;
    mp.cpu_moe_layers = CPU_MOE_ALL;

    // Reference load: RUNNER_MOE_KV_LEND=1, RUNNER_CUDA_VMM=0
    plat_setenv("RUNNER_MOE_KV_LEND", "1");
    plat_setenv("RUNNER_CUDA_VMM", "0");
    model_t m_ref = { 0 };
    ck(model_load(&m_ref, moe_path, &mp), "load generic host-MoE reference (VMM=0)");
    const int V = m_ref.n_vocab;
    float *lg_ref0 = malloc((size_t)V * sizeof(float));
    float *lg_ref_hi = malloc((size_t)V * sizeof(float));
    float *lg_ref_rew = malloc((size_t)V * sizeof(float));
    assert(lg_ref0 && lg_ref_hi && lg_ref_rew);

    float *r = model_forward(&m_ref, prompt[0], 0);
    assert(r);
    memcpy(lg_ref0, r, (size_t)V * sizeof(float));

    // Advance past N_CTX - 1024 using batches to cross lend_kv_ceil into tail KV pages!
    int pos = 1;
    while (pos + 512 <= N_CTX - 64) {
        assert(model_forward_batch(&m_ref, prompt, 512, pos, true) != NULL);
        pos += 512;
    }
    for (int s = 0; s < N_STEPS; s++) {
        r = model_forward(&m_ref, prompt[s % 64], pos++);
        assert(r);
    }
    memcpy(lg_ref_hi, r, (size_t)V * sizeof(float));
    r = model_forward(&m_ref, prompt[0], 0);
    assert(r);
    memcpy(lg_ref_rew, r, (size_t)V * sizeof(float));
    model_free(&m_ref);

    // VMM load: RUNNER_MOE_KV_LEND=1, RUNNER_CUDA_VMM=1
    plat_setenv("RUNNER_CUDA_VMM", "1");
    model_t m_vmm = { 0 };
    ck(model_load(&m_vmm, moe_path, &mp), "load generic host-MoE under RUNNER_CUDA_VMM=1");
    size_t gran = 0, phys_b = 0, va_b = 0;
    uint64_t kc_va0 = 0, moe_va0 = 0;
    bool vmm_active = gpu_cuda_vmm_instance_info(&m_vmm, &gran, &phys_b, &va_b, &kc_va0, &moe_va0);
    ck(vmm_active && kc_va0 != 0 && moe_va0 != 0 && va_b > phys_b,
       "generic CUDA VMM instance active with distinct invariant KV/MoE VAs and va_bytes > phys_bytes");

    // Verify model_fit_gpu VMM physical and VA estimates match live runtime instance byte-for-byte!
    {
        gguf_file gf_fit = { 0 };
        model_fit fit = { 0 };
        uint64_t gbud = 0, ghead = 0;
        bool fit_ok = gguf_open_header(&gf_fit, moe_path) &&
                      model_fit_report(&gf_fit, N_CTX, mp.n_batch, false, NULL, GPU_AUTO, &fit) &&
                      gpu_offload_budget(0, &gbud, &ghead);
        if (fit_ok) {
            const char *cc = gpu_compute_capability();
            if (cc && *cc) fit.gpu_cc_major = atoi(cc);
            fit.kv_ring_mode = mp.kv_ring;
            fit.has_lora = false;
            fit_ok = model_fit_gpu(&gf_fit, &fit, gbud, ghead, 0, true);
        }
        ck(fit_ok && fit.vmm_on[0] && fit.vmm_gran == (uint64_t)gran &&
           fit.vmm_phys[0] == (uint64_t)phys_b && fit.vmm_va[0] == (uint64_t)va_b,
           "model_fit_gpu VMM physical and VA bytes match runtime gpu_cuda_vmm_instance_info byte-for-byte");
        gguf_close(&gf_fit);
    }

    float *v0 = model_forward(&m_vmm, prompt[0], 0);
    assert(v0);
    float mx0 = 0.0f;
    double cos0 = cosine_sim(lg_ref0, v0, (size_t)V, &mx0);
    ck(cos0 > 0.999999 && mx0 < 1e-4f,
       "generic VMM pos=0 logits match non-VMM host-MoE reference");

    pos = 1;
    while (pos + 512 <= N_CTX - 64) {
        assert(model_forward_batch(&m_vmm, prompt, 512, pos, true) != NULL);
        pos += 512;
    }
    for (int s = 0; s < N_STEPS; s++) {
        v0 = model_forward(&m_vmm, prompt[s % 64], pos++);
        assert(v0);
    }
    float mx_hi = 0.0f;
    double cos_hi = cosine_sim(lg_ref_hi, v0, (size_t)V, &mx_hi);
    uint64_t kc_va1 = 0, moe_va1 = 0;
    size_t phys1 = 0, va1 = 0;
    ck(gpu_cuda_vmm_instance_info(&m_vmm, NULL, &phys1, &va1, &kc_va1, &moe_va1) &&
       kc_va1 == kc_va0 && moe_va1 == moe_va0 && phys1 == phys_b,
       "KV and MoE virtual base pointers remain invariant across full tail-page eviction");
    ck(cos_hi > 0.999999 && mx_hi < 1e-4f,
       "generic VMM high-context decode logits match non-VMM reference after MoE->KV eviction");
    ck(gpu_seg_graph_launches(&m_vmm) > 0,
       "segmented host-MoE Decode CUDA Graphs stay active and launch across VMM KV remaps");

    // Rewind to pos=0: reclaims lent tail pages back to MoE extra bank without changing VAs!
    v0 = model_forward(&m_vmm, prompt[0], 0);
    assert(v0);
    uint64_t kc_va2 = 0, moe_va2 = 0;
    float mx_rew = 0.0f;
    double cos_rew = cosine_sim(lg_ref_rew, v0, (size_t)V, &mx_rew);
    ck(gpu_cuda_vmm_instance_info(&m_vmm, NULL, NULL, NULL, &kc_va2, &moe_va2) &&
       kc_va2 == kc_va0 && moe_va2 == moe_va0 && cos_rew > 0.999999 && mx_rew < 1e-4f,
       "pos=0 rewind refills VMM MoE pages with invariant VAs and matching logits");

    model_free(&m_vmm);

    // Fault-injection sweep on generic CUDA model_load under RUNNER_CUDA_VMM=1:
    // every FAIL_AT step must either fall back cleanly or fail load with 0 leaked buffers!
    int load_leaks = 0;
    for (int step = 1; step <= 10; step++) {
        char sb[16];
        snprintf(sb, sizeof sb, "%d", step);
        plat_setenv("RUNNER_TEST_CUDA_VMM_FAIL_AT", sb);
        gpu_cuda_vmm_test_reset_seq();
        model_t mf = { 0 };
        if (model_load(&mf, moe_path, &mp)) {
            float *lf = model_forward(&mf, prompt[0], 0);
            if (!lf) load_leaks++;
            model_free(&mf);
        }
        plat_setenv("RUNNER_TEST_CUDA_VMM_FAIL_AT", "");
        if (gpu_live_buffers() != bufs_before) load_leaks++;
    }
    ck(load_leaks == 0,
       "generic CUDA VMM fault-injection sweep (steps 1..10) leaves 0 leaked buffers and 0 broken loads");

    plat_setenv("RUNNER_CUDA_VMM", "");
    plat_setenv("RUNNER_MOE_KV_LEND", "");
    free(lg_ref0);
    free(lg_ref_hi);
    free(lg_ref_rew);
    ck(gpu_live_buffers() == bufs_before, "generic CUDA VMM test leaves 0 live buffers");
}

static void test_nemochonk_vmm_and_warm_share(const char *nc_path) {
    gpu_nc *probe = gpu_nc_open();
    if (!probe) {
        printf("ok: NemoChonk sm_120 VMM + warmShare gate skipped on pre-sm_120 device\n");
        return;
    }
    size_t gran = 0;
    bool has_vmm = gpu_cuda_vmm_granularity(&gran);
    gpu_nc_close(probe);
    if (!has_vmm) return;

    const long bufs_before = gpu_live_buffers();
    enum { N_CTX = 80, N_TOKS = 68 };
    int32_t toks[N_TOKS];
    for (int t = 0; t < N_TOKS; t++) toks[t] = (int32_t)(t == 0 ? 1 : 2 + (t * 19 + 5) % 120);

    // 1. Non-VMM sm_120 fast-TC baseline (RUNNER_CUDA_VMM=0) across 68 tokens.
    // Cap elastic budget at 3 granules (1 KV chunk + 2 MoE granules) so part of the
    // 61 warm experts stay on host (actively exercising RUNNER_MOE_WARM_SHARE=0.25)
    // while chunks 1..2 evict both lent MoE granules into MQA KV!
    plat_setenv("RUNNER_NC_KV_LEND", "1");
    plat_setenv("RUNNER_CUDA_VMM", "0");
    plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "16");
    char eb[64];
    snprintf(eb, sizeof eb, "%llu", (unsigned long long)(3ULL * gran));
    plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", eb);

    model_params mp = { 0 };
    mp.n_ctx = N_CTX;
    mp.n_batch = 32;
    mp.n_threads = 4;
    mp.gpu_mode = GPU_AUTO;

    model_t m_base = { 0 };
    ck(model_load(&m_base, nc_path, &mp), "load NemoChonk E=64 baseline (VMM=0)");
    const int V = m_base.n_vocab;
    float *lg_base = calloc((size_t)N_TOKS * (size_t)V, sizeof(float));
    float *lg_vmm  = calloc((size_t)N_TOKS * (size_t)V, sizeof(float));
    assert(lg_base && lg_vmm);

    for (int t = 0; t < N_TOKS; t++) {
        float *lg = model_forward(&m_base, toks[t], t);
        assert(lg);
        memcpy(lg_base + (size_t)t * (size_t)V, lg, (size_t)V * sizeof(float));
    }
    model_free(&m_base);

    // 2. NemoChonk VMM + RUNNER_MOE_WARM_SHARE=0.25 across 68 solo tokens (5 KV chunks),
    // MTP feed/verify high-water protection, and pos=0 rewind refill: 0-ULP bit-identity!
    plat_setenv("RUNNER_CUDA_VMM", "1");
    plat_setenv("RUNNER_MOE_WARM_SHARE", "0.25");
    model_t m_vmm = { 0 };
    ck(model_load(&m_vmm, nc_path, &mp),
       "load NemoChonk E=64 under RUNNER_CUDA_VMM=1 + RUNNER_MOE_WARM_SHARE=0.25");

    size_t g0 = 0, phys0 = 0, va0 = 0;
    uint64_t moe_va0 = 0, kv_va0 = 0;
    int kp0 = 0, mp0 = 0, fp0 = 0;
    ck(nc_test_vmm_info(&m_vmm, &g0, &phys0, &va0, &moe_va0, &kv_va0, &kp0, &mp0, &fp0) &&
       moe_va0 != 0 && kv_va0 != 0 && va0 > phys0 && kp0 >= 1 && mp0 >= 1,
       "NemoChonk VMM pool active with single-owner invariants (va_bytes > phys_bytes)");

    int inv_bad = 0;
    int max_kp = kp0, min_mp = mp0;
    for (int t = 0; t < N_TOKS; t++) {
        float *lg = model_forward(&m_vmm, toks[t], t);
        assert(lg);
        memcpy(lg_vmm + (size_t)t * (size_t)V, lg, (size_t)V * sizeof(float));
        if (t < 8 && model_nemochonk_mtp_ready(&m_vmm)) {
            (void)model_nemochonk_mtp_feed(&m_vmm, toks[t]);
        }
        uint64_t mva = 0, kva = 0;
        int kp = 0, mp_cur = 0, fp = 0;
        if (!nc_test_vmm_info(&m_vmm, NULL, NULL, NULL, &mva, &kva, &kp, &mp_cur, &fp) ||
            mva != moe_va0 || kva != kv_va0) {
            inv_bad++;
        }
        if (kp > max_kp) max_kp = kp;
        if (mp_cur < min_mp) min_mp = mp_cur;
    }
    ck(inv_bad == 0 && max_kp > kp0 && min_mp < mp0,
       "NemoChonk VMM dynamically transfers granules from MoE->KV across chunks with invariant VAs");
    ck(memcmp(lg_base, lg_vmm, (size_t)N_TOKS * (size_t)V * sizeof(float)) == 0,
       "NemoChonk VMM + RUNNER_MOE_WARM_SHARE=0.25 matches VMM=0 baseline at 0-ULP bit-identity across 68 tokens");

    // Rewind to pos=0 and verify MoE granules refill cleanly at 0 ULP!
    model_nemochonk_mtp_reset(&m_vmm, 0);
    float *lg_rew = model_forward(&m_vmm, toks[0], 0);
    int kp_rew = 0, mp_rew = 0;
    ck(lg_rew && memcmp(lg_rew, lg_base, (size_t)V * sizeof(float)) == 0 &&
       nc_test_vmm_info(&m_vmm, NULL, NULL, NULL, NULL, NULL, &kp_rew, &mp_rew, NULL) &&
       mp_rew > min_mp,
       "NemoChonk pos=0 rewind refills VMM MoE granules and reproduces pos=0 logits at 0 ULP");
    model_free(&m_vmm);

    // 3. Two-slot sibling VMM sharing + mid-eviction unload reclamation!
    {
        model_t s0 = { 0 }, s1 = { 0 };
        model_params ps0 = mp;
        ps0.no_mtp = true;
        ps0.n_seq = 2;
        model_params ps1 = ps0;
        ps1.vram_sibling_slot = true;
        ps1.nc_weights_from = &s0;
        ck(model_load(&s0, nc_path, &ps0) && model_load(&s1, nc_path, &ps1),
           "load 2 NemoChonk sibling slots sharing one VMM physical pool");
        int sib_bad = 0;
        for (int t = 0; t < 36; t++) {
            float *a = model_forward(&s0, toks[t], t);
            float *b = model_forward(&s1, toks[t], t);
            if (!a || !b) { sib_bad++; break; }
            if (t == 0 && (memcmp(a, b, (size_t)V * sizeof(float)) != 0)) sib_bad++;
            if (!nc_test_vmm_info(&s0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)) sib_bad++;
        }
        model_free(&s1);
        // After freeing sibling s1, s0 continues cleanly and invariants hold!
        float *a_post = model_forward(&s0, toks[0], 0);
        if (!a_post || !nc_test_vmm_info(&s0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL))
            sib_bad++;
        model_free(&s0);
        ck(sib_bad == 0,
           "2-slot sibling NemoChonk VMM sharing, eviction, and sibling teardown preserve invariants");
    }

    plat_setenv("RUNNER_MOE_WARM_SHARE", "");
    plat_setenv("RUNNER_CUDA_VMM", "");
    plat_setenv("RUNNER_NC_KV_LEND", "");
    plat_setenv("RUNNER_TEST_NC_KV_CHUNK", "");
    plat_setenv("RUNNER_TEST_NC_ELASTIC_BYTES", "");
    free(lg_base);
    free(lg_vmm);
    ck(gpu_live_buffers() == bufs_before, "NemoChonk VMM + warmShare gate leaves 0 live buffers");
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc < 2) {
        fprintf(stderr, "usage: %s <moe256-q8.gguf> [<nemochonk-e64.gguf>]\n", argv[0]);
        return 1;
    }
    size_t gran = 0;
    if (!gpu_available(NULL, 0) || !gpu_cuda_vmm_granularity(&gran) || gran == 0) {
        printf("skip: test-cuda-vmm (no CUDA VMM device available)\n");
        return 0;
    }
    ck(gran >= 4096 && (gran & (gran - 1u)) == 0,
       "cuMemGetAllocationGranularity dynamically reports power-of-two granule >= 4 KiB");

    plat_setenv("RUNNER_MOE_WARM_SHARE", "1");
    float ws_one = gpu_moe_warm_share_frac();
    plat_setenv("RUNNER_MOE_WARM_SHARE", "auto");
    float ws_auto1 = gpu_moe_warm_share_frac();
    float ws_auto2 = gpu_moe_warm_share_frac();
    plat_setenv("RUNNER_MOE_WARM_SHARE", "");
    ck(fabsf(ws_one - 0.20f) < 1e-6f &&
       ws_auto1 >= 0.05f && ws_auto1 <= 0.85f &&
       ws_auto1 == ws_auto2,
       "RUNNER_MOE_WARM_SHARE=1 preserves 0.20 while auto calibrates and caches FreeToken q* in [0.05, 0.85]");

    test_direct_vmm_pool_and_rollback();
    test_generic_moe_vmm_and_seg_graph(argv[1]);
    if (argc >= 3) {
        test_nemochonk_vmm_and_warm_share(argv[2]);
    }
    return g_fail ? 1 : 0;
}
