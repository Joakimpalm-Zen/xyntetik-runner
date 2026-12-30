// Unit gate for:
//   1. FreeToken closed-form q* = clamp(B_PCIe / (B_PCIe + B_Host), 0.05, 0.85)
//      analytical anchors, clamping bounds, and invalid-input 0.20 fallback.
//   2. uring_io 4 KiB-aligned cold-expert batch reads across both native
//      io_uring (+ O_DIRECT where supported) and stateless pread fallback.
//   3. inkling2_ecache LRU eviction + recycled anonymous-mapping slab pool
//      (steady-state misses reuse slabs without mmap/munmap churn, total
//      resident entry + slab bytes never exceed budget_bytes, and clear/free
//      drain the slab pool cleanly).
#include "uring_io.h"
#include "inkling2_ecache.h"
#include "gpu.h"
#include "test_stdout.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        printf("ok: %s\n", what);
}

#if defined(__linux__) && defined(__NR_io_uring_enter)
typedef struct { int step; } short_enter_ctx;

static int short_enter_cb(int ring_fd, unsigned to_submit,
                          unsigned min_complete, unsigned flags, void *ud) {
    short_enter_ctx *sc = (short_enter_ctx *)ud;
    sc->step++;
    if (sc->step == 1) {
        unsigned one = to_submit > 1u ? 1u : to_submit;
        return (int)syscall(__NR_io_uring_enter, ring_fd, one, min_complete, flags, NULL, 0UL);
    }
    if (sc->step == 2) {
        errno = EAGAIN;
        return -1;
    }
    unsigned chunk = to_submit > 2u ? 2u : to_submit;
    return (int)syscall(__NR_io_uring_enter, ring_fd, chunk, min_complete, flags, NULL, 0UL);
}
#endif

static void test_freetoken_qstar_math(void) {
    // Analytical anchor 1: PCIe 5.0 x8 (26.2 GB/s) + DDR5 (56.0 GB/s) -> 26.2 / 82.2 = 0.31873479...
    float q5 = gpu_moe_warm_share_qstar(26.2, 56.0);
    ck(fabsf(q5 - (float)(26.2 / 82.2)) < 1e-6f,
       "FreeToken q* matches PCIe 5.0 x8 / DDR5 analytical ratio 26.2 / 82.2");

    // Analytical anchor 2: PCIe 4.0 x8 (12.8 GB/s) + DDR5 (56.0 GB/s) -> 12.8 / 68.8 = 0.18604651...
    float q4 = gpu_moe_warm_share_qstar(12.8, 56.0);
    ck(fabsf(q4 - (float)(12.8 / 68.8)) < 1e-6f,
       "FreeToken q* matches PCIe 4.0 x8 / DDR5 analytical ratio 12.8 / 68.8");

    // Bounds & fallback checks.
    ck(fabsf(gpu_moe_warm_share_qstar(1.0, 100.0) - 0.05f) < 1e-6f,
       "FreeToken q* clamps lower bound to 0.05");
    ck(fabsf(gpu_moe_warm_share_qstar(100.0, 1.0) - 0.85f) < 1e-6f,
       "FreeToken q* clamps upper bound to 0.85");
    ck(fabsf(gpu_moe_warm_share_qstar(0.0, 56.0) - 0.20f) < 1e-6f &&
       fabsf(gpu_moe_warm_share_qstar(26.2, -1.0) - 0.20f) < 1e-6f,
       "FreeToken q* falls back to 0.20 on non-positive bandwidth inputs");
}

static void test_uring_io_scattered_aligned_reads(void) {
    const char *path = ".build/test_uring_io_arena.bin";
    enum { N_BLOCKS = 24, BLK_SZ = 8192 };
    uint8_t *gold = (uint8_t *)uring_alloc_aligned4k((size_t)N_BLOCKS * BLK_SZ);
    ck(gold != NULL && (((uintptr_t)gold & 4095u) == 0u),
       "uring_alloc_aligned4k returns 4096-aligned memory");
    if (!gold) return;

    for (size_t i = 0; i < (size_t)N_BLOCKS * BLK_SZ; i++)
        gold[i] = (uint8_t)((i * 131u + (i >> 9) * 17u + 0x5au) & 0xffu);

    FILE *fp = fopen(path, "wb");
    ck(fp != NULL, "open temporary 4 KiB-aligned arena file for writing");
    if (!fp) { uring_free_aligned4k(gold); return; }
    size_t wr = fwrite(gold, 1, (size_t)N_BLOCKS * BLK_SZ, fp);
    fclose(fp);
    ck(wr == (size_t)N_BLOCKS * BLK_SZ, "populate 192 KiB test arena");

    const int order[6] = { 19, 3, 14, 0, 23, 7 };
    uint8_t *buf_native = (uint8_t *)uring_alloc_aligned4k(6u * BLK_SZ);
    uint8_t *buf_pread  = (uint8_t *)uring_alloc_aligned4k(6u * BLK_SZ);
    ck(buf_native != NULL && buf_pread != NULL, "allocate aligned destination slabs");
    if (!buf_native || !buf_pread) {
        uring_free_aligned4k(buf_native);
        uring_free_aligned4k(buf_pread);
        uring_free_aligned4k(gold);
        remove(path);
        return;
    }

    for (int mode = 0; mode < 2; mode++) {
        bool force_pread = (mode == 1);
        uint8_t *dst_base = force_pread ? buf_pread : buf_native;
        memset(dst_base, 0, 6u * BLK_SZ);
        uring_io *u = uring_io_open(path, 16, !force_pread, force_pread);
        ck(u != NULL, force_pread ? "uring_io_open (force_pread=true)" : "uring_io_open (native)");
        if (!u) continue;
        if (force_pread)
            ck(strcmp(uring_io_backend(u), "pread") == 0 ||
               strcmp(uring_io_backend(u), "win32_readfile") == 0,
               "force_pread selects synchronous fallback backend");

        uring_io_req reqs[6];
        for (int i = 0; i < 6; i++) {
            reqs[i].offset   = (uint64_t)order[i] * BLK_SZ;
            reqs[i].dst      = dst_base + (size_t)i * BLK_SZ;
            reqs[i].len      = BLK_SZ;
            reqs[i].user_tag = (uint32_t)(100 + i);
        }
        int sub = uring_io_submit_reads(u, reqs, 6);
        ck(sub == 6, "submit 6 scattered 8 KiB reads in one batch");

        uring_io_cqe cqes[6];
        int got = 0;
        while (got < 6) {
            int h = uring_io_harvest(u, cqes + got, 6 - got, 6 - got);
            if (h <= 0) break;
            got += h;
        }
        ck(got == 6 && uring_io_inflight(u) == 0, "harvest all 6 completions with 0 left in-flight");
        uint32_t seen_mask = 0;
        bool res_ok = true;
        for (int i = 0; i < got; i++) {
            if (cqes[i].res != BLK_SZ || cqes[i].user_tag < 100u || cqes[i].user_tag >= 106u)
                res_ok = false;
            else
                seen_mask |= (1u << (cqes[i].user_tag - 100u));
        }
        ck(res_ok && seen_mask == 0x3fu, "every completion reports exact byte count and unique user_tag");
        uring_io_close(u);
    }

    bool match_gold = true;
    for (int i = 0; i < 6; i++) {
        if (memcmp(buf_native + (size_t)i * BLK_SZ,
                   gold + (size_t)order[i] * BLK_SZ, BLK_SZ) != 0)
            match_gold = false;
    }
    ck(match_gold && memcmp(buf_native, buf_pread, 6u * BLK_SZ) == 0,
       "scattered reads match ground-truth bytes and native/pread parity bit for bit");

#if defined(__linux__) && defined(__NR_io_uring_enter)
    // Test short io_uring_enter & error reconciliation for exact once-only completion!
    {
        uring_io *us = uring_io_open(path, 16, false, false);
        if (us && strcmp(uring_io_backend(us), "io_uring") == 0) {
            memset(buf_native, 0, 4u * BLK_SZ);
            uring_io_req r4[4];
            for (int i = 0; i < 4; i++) {
                r4[i].offset   = (uint64_t)order[i] * BLK_SZ;
                r4[i].dst      = buf_native + (size_t)i * BLK_SZ;
                r4[i].len      = BLK_SZ;
                r4[i].user_tag = (uint32_t)(200 + i);
            }
            short_enter_ctx sc = { 0 };
            uring_io_test_set_enter_fn(us, short_enter_cb, &sc);
            int s1 = uring_io_submit_reads(us, r4, 4);
            ck(s1 == 1, "short+EAGAIN io_uring_enter reconciles sq_tail and returns 1 consumed");
            // Resubmit the unsubmitted suffix r4[1..3] (3 requests, driven in 2+1 chunks by step 3 & 4)
            int s2 = uring_io_submit_reads(us, r4 + s1, 4 - s1);
            ck(s2 == 3 && sc.step == 4, "resubmitted suffix completes across multi-step partial io_uring_enter");

            uring_io_cqe c4[6];
            int got4 = 0;
            while (got4 < 4) {
                int h = uring_io_harvest(us, c4 + got4, 6 - got4, 4 - got4);
                if (h <= 0) break;
                got4 += h;
            }
            // Non-blocking poll must see 0 duplicate/orphaned completions!
            int extra = uring_io_harvest(us, c4 + 4, 2, 0);
            uint32_t mask4 = 0;
            bool ok4 = (got4 == 4 && extra == 0 && uring_io_inflight(us) == 0);
            for (int i = 0; ok4 && i < 4; i++) {
                if (c4[i].res != BLK_SZ || c4[i].user_tag < 200u || c4[i].user_tag >= 204u) ok4 = false;
                else mask4 |= (1u << (c4[i].user_tag - 200u));
                if (memcmp(buf_native + (size_t)i * BLK_SZ,
                           gold + (size_t)order[i] * BLK_SZ, BLK_SZ) != 0)
                    ok4 = false;
            }
            ck(ok4 && mask4 == 0x0fu, "short io_uring_enter + suffix resubmit yields exact once-only completions");
        }
        if (us) uring_io_close(us);
    }
#endif

    uring_free_aligned4k(buf_native);
    uring_free_aligned4k(buf_pread);
    uring_free_aligned4k(gold);
    remove(path);
}

static const ink2_tensor *dummy_get(void *ctx, const char *name) {
    (void)ctx; (void)name;
    return NULL;
}

static int synth_fill(void *fctx, const char *stack, int e, float *dst, int64_t *rows, int64_t *cols) {
    int *fill_calls = (int *)fctx;
    int is_down = (strstr(stack, "down_proj") != NULL);
    *rows = is_down ? 32 : 64;
    *cols = 32;
    if (!dst) return 0;
    (*fill_calls)++;
    int64_t n = (*rows) * (*cols);
    for (int64_t i = 0; i < n; i++)
        dst[i] = (float)(e * 1024 + (int)i + (is_down ? 17 : 3));
    return 0;
}

static void test_ecache_recycled_slab_pool(void) {
    int fill_calls = 0;
    ink2_weights inner = { .get = dummy_get, .get_expert = NULL, .ctx = NULL };
    // Each gate_up_proj entry is 64*32*4 = 8192 bytes (2 x 4 KiB pages; on 16 KiB-page hosts 16384 B).
    // Bound by max_entries = 4 and budget_bytes = 4 * 65536 (ample for 4 entries on 4K/16K/64K pages,
    // plus tight budget check below).
    ink2_ec_cfg cfg = { .enabled = 1, .budget_bytes = 4u * 65536u, .max_entries = 4, .check_every = 1 };
    ink2_ecache *c = ink2_ec_new(&inner, synth_fill, &fill_calls, cfg);
    ck(c != NULL, "ink2_ec_new initializes cache with check_every=1");
    if (!c) return;

    ink2_weights w;
    ink2_ec_weights(c, &w);
    const char *gu = "model.layers.0.mlp.experts.gate_up_proj";

    // Warm 4 distinct experts, then stream 20 rotating cold misses + hits.
    for (int step = 0; step < 24; step++) {
        int e = step % 8;
        const ink2_tensor *t = w.get_expert(w.ctx, gu, e);
        if (!t || t->data[0] != (float)(e * 1024 + 3)) {
            ck(0, "ecache returned wrong decoded expert payload");
            ink2_ec_free(c);
            return;
        }
        // Hit the just-fetched expert immediately to exercise check_every=1 memcmp verification!
        const ink2_tensor *t2 = w.get_expert(w.ctx, gu, e);
        if (!t2 || t2->data != t->data) {
            ck(0, "immediate repeat lookup missed cached entry");
            ink2_ec_free(c);
            return;
        }
    }

    ink2_ec_stats st;
    ink2_ec_get_stats(c, &st);
    ck(st.entries == 4 && st.peak_entries == 4, "cache respects max_entries = 4 ceiling");
    ck(st.evictions == 20 && st.slab_reuses == 20,
       "all 20 steady-state evictions recycled existing anonymous slabs (0 fresh mmap churn)");
    ck(st.checks == 24, "every hit passed bit-for-bit memcmp verification");

    // Tight byte-budget invariant: entry_bytes + slab_bytes must never exceed budget_bytes.
    size_t one_mapped = st.entry_bytes / 4u;
    ink2_ec_free(c);

    ink2_ec_cfg tight = { .enabled = 1, .budget_bytes = 3u * one_mapped, .max_entries = 0, .check_every = 1 };
    c = ink2_ec_new(&inner, synth_fill, &fill_calls, tight);
    ink2_ec_weights(c, &w);
    bool budget_held = true;
    for (int step = 0; step < 18; step++) {
        const ink2_tensor *t = w.get_expert(w.ctx, gu, step % 7);
        if (!t) { budget_held = false; break; }
        ink2_ec_get_stats(c, &st);
        if (st.entry_bytes + st.slab_bytes > tight.budget_bytes) budget_held = false;
    }
    ck(budget_held && st.slab_reuses >= 12,
       "tight byte-budget cache recycles slabs without ever exceeding budget_bytes");

    ink2_ec_clear(c);
    ink2_ec_get_stats(c, &st);
    ck(st.entries == 0 && st.entry_bytes == 0 && st.slab_entries == 0 && st.slab_bytes == 0,
       "ink2_ec_clear drains active entries and recycled slab pool to 0 bytes");
    ink2_ec_free(c);
}

int main(void) {
    test_stdout_by_line();
    test_freetoken_qstar_math();
    test_uring_io_scattered_aligned_reads();
    test_ecache_recycled_slab_pool();
    return g_fail;
}
