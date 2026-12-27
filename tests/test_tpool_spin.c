// Bounded intra-forward thread-pool spin (RUNNER_TPOOL_SPIN) gate:
//  1. 1-thread / NULL pool no-op safety.
//  2. RUNNER_TPOOL_SPIN=0 disables spinning completely even inside [begin, end).
//  3. Outside tpool_forward_begin / tpool_forward_end (fwd_active == 0), workers
//     never spin-wake even when RUNNER_TPOOL_SPIN > 0.
//  4. Inside tpool_forward_begin / tpool_forward_end, back-to-back dispatches
//     avoid condvar futex parking (spin_wakes > 0) and park immediately when
//     the outermost tpool_forward_end returns fwd_active to 0 (zero idle burn).
//  5. Multi-thread shared-pool retain + concurrent forward scopes under TSan.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "compat.h"
#include "tpool.h"
#include "test_stdout.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        printf("ok: %s\n", what);
}

typedef struct {
    long long *sum;
} sum_ctx;

static void sum_range(void *ctx, int i0, int i1) {
    sum_ctx *c = (sum_ctx *)ctx;
    long long s = 0;
    for (int i = i0; i < i1; i++) s += (long long)(i + 1);
    __atomic_add_fetch(c->sum, s, __ATOMIC_RELAXED);
}

typedef struct {
    tpool *tp;
    int    bad;
} shared_caller;

static void *run_shared_caller(void *arg) {
    shared_caller *sc = (shared_caller *)arg;
    const int N = 256;
    const long long want = (long long)N * (long long)(N + 1) / 2;
    for (int r = 0; r < 120; r++) {
        tpool_forward_begin(sc->tp);
        for (int k = 0; k < 3; k++) {
            long long got = 0;
            sum_ctx c = { &got };
            tpool_run(sc->tp, sum_range, &c, N);
            if (got != want) sc->bad++;
        }
        tpool_forward_end(sc->tp);
    }
    return NULL;
}

int main(void) {
    test_stdout_by_line();

    // 1. NULL / 1-thread pool no-ops cleanly.
    {
        tpool_forward_begin(NULL);
        tpool_forward_end(NULL);
        ck(tpool_spin_wake_count(NULL) == 0 && tpool_park_count(NULL) == 0,
           "NULL pool spin/park telemetry returns 0");
        tpool *tp1 = tpool_create(1);
        ck(tp1 != NULL && tpool_size(tp1) == 1, "1-thread tpool_create allocates inline 0-worker pool");
        if (tp1) {
            long long got = 0;
            sum_ctx c = { &got };
            tpool_forward_begin(tp1);
            tpool_run(tp1, sum_range, &c, 64);
            tpool_forward_end(tp1);
            ck(got == 64LL * 65LL / 2 && tpool_spin_wake_count(tp1) == 0,
               "1-thread pool executes inline inside forward scope with 0 spin wakes");
            tpool_destroy(tp1);
        }
    }

    // 2. Explicit RUNNER_TPOOL_SPIN=0 disables spinning inside [begin, end).
    {
        plat_setenv("RUNNER_TPOOL_SPIN", "0");
        tpool *tp = tpool_create(4);
        ck(tp != NULL, "tpool_create(4) under RUNNER_TPOOL_SPIN=0");
        if (tp) {
            const int N = 512;
            const long long want = (long long)N * (long long)(N + 1) / 2;
            int bad = 0;
            tpool_forward_begin(tp);
            for (int r = 0; r < 80; r++) {
                long long got = 0;
                sum_ctx c = { &got };
                tpool_run(tp, sum_range, &c, N);
                if (got != want) bad++;
            }
            tpool_forward_end(tp);
            ck(bad == 0, "exact sums under RUNNER_TPOOL_SPIN=0");
            ck(tpool_spin_wake_count(tp) == 0, "RUNNER_TPOOL_SPIN=0 records 0 spin wakes");
            tpool_destroy(tp);
        }
    }

    // 3 & 4. Scoped RUNNER_TPOOL_SPIN=8000: 0 spin wakes outside forward scope,
    // positive spin wakes inside forward scope, nested depth support, and
    // immediate parking on outermost tpool_forward_end.
    {
        plat_setenv("RUNNER_TPOOL_SPIN", "8000");
        tpool *tp = tpool_create(4);
        ck(tp != NULL, "tpool_create(4) under RUNNER_TPOOL_SPIN=8000");
        if (tp) {
            const int N = 512;
            const long long want = (long long)N * (long long)(N + 1) / 2;
            int bad = 0;

            for (int r = 0; r < 80; r++) {
                long long got = 0;
                sum_ctx c = { &got };
                tpool_run(tp, sum_range, &c, N);
                if (got != want) bad++;
            }
            ck(bad == 0, "exact sums outside forward scope");
            ck(tpool_spin_wake_count(tp) == 0,
               "0 spin wakes when dispatching outside tpool_forward_begin/end");

            // Nested forward scope: depth 1 -> 2 -> 1 -> 0.
            tpool_forward_begin(tp);
            tpool_forward_begin(tp);
            for (int r = 0; r < 120; r++) {
                long long got = 0;
                sum_ctx c = { &got };
                tpool_run(tp, sum_range, &c, N);
                if (got != want) bad++;
            }
            tpool_forward_end(tp);
            uint64_t wakes_mid = tpool_spin_wake_count(tp);
            for (int r = 0; r < 80; r++) {
                long long got = 0;
                sum_ctx c = { &got };
                tpool_run(tp, sum_range, &c, N);
                if (got != want) bad++;
            }
            uint64_t wakes_end = tpool_spin_wake_count(tp);
            tpool_forward_end(tp);

            ck(bad == 0, "exact sums inside nested forward scope");
            ck(wakes_mid > 0 && wakes_end > wakes_mid,
               "spin wakes accrue inside forward scope and across nested depth");

            // Once fwd_active returns to 0, workers exit spin immediately and park.
            plat_sleep_ms(15);
            uint64_t wakes_parked = tpool_spin_wake_count(tp);
            uint64_t parks_parked = tpool_park_count(tp);
            plat_sleep_ms(15);
            ck(tpool_spin_wake_count(tp) == wakes_parked &&
               tpool_park_count(tp) == parks_parked,
               "workers park immediately after outermost tpool_forward_end with 0 idle spin");

            tpool_destroy(tp);
        }
    }

    // 5. Concurrent multi-slot callers sharing one retained pool (TSan gate).
    {
        plat_setenv("RUNNER_TPOOL_SPIN", "2000");
        tpool *tp = tpool_create(4);
        ck(tp != NULL, "shared pool created for concurrent scope test");
        if (tp) {
            enum { N_CALLERS = 4 };
            pthread_t th[N_CALLERS];
            shared_caller sc[N_CALLERS];
            for (int i = 0; i < N_CALLERS; i++) {
                tpool_retain(tp);
                sc[i].tp = tp;
                sc[i].bad = 0;
                ck(pthread_create(&th[i], NULL, run_shared_caller, &sc[i]) == 0,
                   "spawn concurrent shared-pool caller");
            }
            int total_bad = 0;
            for (int i = 0; i < N_CALLERS; i++) {
                pthread_join(th[i], NULL);
                total_bad += sc[i].bad;
                tpool_destroy(tp);
            }
            ck(total_bad == 0, "concurrent shared-pool forward scopes produce exact sums");
            tpool_destroy(tp);
        }
        plat_setenv("RUNNER_TPOOL_SPIN", "");
    }

    return g_fail ? 1 : 0;
}
