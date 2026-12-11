// R4.48.50: the sampler's ranked order, and what it costs.
//
// 1. The unfiltered sampler (temp 1, top-p 1, top-k 0: what the file defaults ask for) on a 200,058-entry vocabulary
//    whose head overflows HEAD_CAP must not sort the whole vocabulary with qsort. That fallback cost ~18 ms a token
//    on the RTX 5060 Ti box (2.4 to 5.0% of decode tokens on Inkling 2 Mini; ~/origin reports, 2026-11-28 stalls).
//    sample_test_full_sorts counts comparison sorts of the full vocabulary (TEST-ONLY).
// 2. The same sampled token as the sampler before R4.48.50, for every seed: each pick against the same pick with the
//    full vocabulary ranked by qsort as before (sample_test_force_qsort, TEST-ONLY), in this build. A table of picks
//    recorded on one compiler does not hold on another: -ffast-math lets each order pick_scaled's float sums its own
//    way, so Apple Clang's picks differ from GCC's before any change. Three vocabulary sizes (a 32K, a 150K and a
//    200K one), six logit shapes (flat: the head overflows; peaked; exact ties; -inf entries; NaN entries; all equal)
//    and seven settings (the file defaults, top-p, top-k, min-p, two temperatures, the generic preset), 10 seeds.
// 3. The radix rank against qsort with cand_cmp on the float classes the compiler or the FPU treats specially.
#include "sample.h"

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern _Atomic unsigned long sample_test_full_sorts;   // TEST-ONLY (sample.c)
extern int sample_test_force_qsort;            // TEST-ONLY (sample.c)
int sample_test_rank_check(const float *x, int n);   // TEST-ONLY (sample.c): -1 when the radix rank is qsort's

static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); fails++; } \
                           else { printf("ok: " __VA_ARGS__); printf("\n"); } } while (0)

// Special values from their bit patterns, never INFINITY / NAN / a -0.0 literal: under -ffast-math those macros are
// undefined behavior (Apple Clang's -Wnan-infinity-disabled, an error under -Werror) and a -0.0 literal may fold to
// +0.0 (no-signed-zeros). The values are the macros' own on IEEE 754: -inf 0xFF800000, the quiet NaN 0x7FC00000.
static float f32(uint32_t b) { float f; memcpy(&f, &b, sizeof f); return f; }
#define F_PINF  f32(0x7F800000u)
#define F_NINF  f32(0xFF800000u)
#define F_NAN   f32(0x7FC00000u)
#define F_NNAN  f32(0xFFC00000u)
#define F_NZERO f32(0x80000000u)
#define F_SUB   f32(0x000116C2u)   /* 1e-40, a subnormal */
#define F_NSUB  f32(0x800116C2u)
#define F_TINY  f32(0x00000001u)   /* the least subnormal */
#define F_NTINY f32(0x80000001u)

static uint64_t prng;
static double u01(void) { prng = prng * 6364136223846793005ull + 1442695040888963407ull; return (prng >> 11) * 0x1.0p-53; }

static const int VOCABS[3] = { 32000, 151936, 200058 };
enum { SHAPES = 6, SETTINGS = 7, SEEDS = 10 };

// the logits of (vocabulary, shape), deterministic
static void make_logits(float *x, int V, int shape) {
    prng = 0x9E3779B97F4A7C15ull ^ (uint64_t)(V * 7 + shape);
    for (int i = 0; i < V; i++) {
        double g = u01();
        switch (shape) {
        case 0: x[i] = (float)(g * 0.5); break;                                   // flat: every logit within 0.5
        case 1: x[i] = (float)(g * 4.0 - 2.0); if (i % 997 == 0) x[i] += 12.0f; break;   // peaked
        case 2: x[i] = (float)((int)(g * 8.0)) * 0.25f; break;                    // exact ties: 8 values
        case 3: x[i] = g < 0.3 ? F_NINF : (float)(g * 3.0); break;                // -inf entries
        case 4: x[i] = (i % 1009 == 7) ? F_NAN : (float)(g * 2.0); break;         // NaN entries
        default: x[i] = 1.0f; break;                                              // all equal
        }
        if (shape == 2 && i % 13 == 0) x[i] = F_NZERO;                            // -0.0 beside +0.0 ties
    }
}

static sampler setting(int k, uint64_t seed) {
    sampler s;
    memset(&s, 0, sizeof s);
    s.repeat_penalty = 1.0f;
    s.temp = 1.0f; s.top_p = 1.0f; s.top_k = 0; s.min_p = 0.0f;
    switch (k) {
    case 0: break;                                           // the file defaults: nothing filters
    case 1: s.top_p = 0.9f; break;
    case 2: s.top_k = 40; break;
    case 3: s.min_p = 0.05f; break;
    case 4: s.temp = 0.7f; break;
    case 5: s.temp = 1.5f; break;
    default: s.temp = 0.8f; s.top_p = 0.95f; s.top_k = 40; s.min_p = 0.05f; break;   // the generic preset
    }
    s.rng = sampler_seed_state(seed);
    return s;
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    float *base = malloc(sizeof(float) * 200058), *x = malloc(sizeof(float) * 200058);
    if (!base || !x) return 2;
    // 1. the overflow case must not sort the whole vocabulary
    make_logits(base, 200058, 0);
    unsigned long before = atomic_load(&sample_test_full_sorts);
    for (uint64_t seed = 1; seed <= 4; seed++) {
        sampler s = setting(0, seed);
        memcpy(x, base, sizeof(float) * 200058);
        sample_pick(&s, x, 200058, NULL, NULL);
    }
    unsigned long sorts = atomic_load(&sample_test_full_sorts) - before;
    CHECK(sorts == 0, "1. the unfiltered sampler on a 200,058 vocabulary whose head overflows sorts the whole "
          "vocabulary %lu times in 4 picks (want 0)", sorts);
    // 3. the radix rank against qsort with cand_cmp, on the float classes a compiler or the FPU may treat specially:
    // interleaved -0.0 and +0.0 (cand_cmp ties them, so ids order them; under -ffast-math's no-signed-zeros a
    // `p == 0.0f` branch can be deleted, ranking -0.0 apart: Apple Clang does, and GCC does in some contexts),
    // subnormals of both signs (a -ffast-math binary flushes them, so cand_cmp ties them with zero), +inf, -inf, NaNs
    // of both signs, ordinary values
    {
        float z[64];
        const float cls[16] = { 0.0f, F_NZERO, F_SUB, F_NSUB, F_TINY, F_NTINY, F_PINF, F_NINF,
                                F_NAN, F_NNAN, 1.0f, -1.0f, 0.0f, F_NZERO, 1e-38f, -1e-38f };
        for (int i = 0; i < 64; i++) z[i] = cls[(i * 7) % 16];
        int r1 = sample_test_rank_check(z, 64);
        float zz[32];
        for (int i = 0; i < 32; i++) zz[i] = (i & 1) ? F_NZERO : 0.0f;   // only zeros, alternating signs: one tie
        int r2 = sample_test_rank_check(zz, 32);
        make_logits(base, 200058, 2);   // the ties shape: -0.0 beside +0.0 across a 200K vocabulary
        int r3 = sample_test_rank_check(base, 200058);
        CHECK(r1 == -1 && r2 == -1 && r3 == -1,
              "3. the radix rank equals qsort with cand_cmp on +-0, subnormals, +-inf and NaN (first difference at "
              "%d), on alternating +-0 alone (%d), and on a 200,058 vocabulary of ties (%d); -1 = none", r1, r2, r3);
    }
    // 2. the same token as the sampler before R4.48.50 (the full vocabulary ranked by qsort), everywhere
    int diff = 0, total = 0;
    for (int v = 0; v < 3; v++)
        for (int sh = 0; sh < SHAPES; sh++) {
            make_logits(base, VOCABS[v], sh);
            for (int k = 0; k < SETTINGS; k++)
                for (int sd = 0; sd < SEEDS; sd++) {
                    int pick[2];
                    for (int q = 0; q < 2; q++) {
                        sample_test_force_qsort = q;
                        sampler s = setting(k, (uint64_t)(sd + 1) * 7919);
                        memcpy(x, base, sizeof(float) * (size_t)VOCABS[v]);
                        pick[q] = sample_pick(&s, x, VOCABS[v], NULL, NULL);
                    }
                    sample_test_force_qsort = 0;
                    total++;
                    if (pick[0] != pick[1]) {
                        if (diff < 10) printf("  differs: vocab %d shape %d setting %d seed %d: %d, by qsort %d\n",
                                              VOCABS[v], sh, k, sd, pick[0], pick[1]);
                        diff++;
                    }
                }
        }
    CHECK(diff == 0, "2. %d of %d picks (3 vocabularies x %d shapes x %d settings x %d seeds) equal the picks with the "
          "vocabulary ranked by qsort, as before R4.48.50 (%d differ)", total - diff, total, SHAPES, SETTINGS, SEEDS,
          diff);
    printf(fails ? "FAIL %d\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
