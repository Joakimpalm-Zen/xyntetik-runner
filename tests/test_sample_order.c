// R4.48.50: the sampler's ranked order, and what it costs.
//
// 1. The unfiltered sampler (temp 1, top-p 1, top-k 0: what the file defaults ask for) on a 200,058-entry vocabulary
//    whose head overflows HEAD_CAP must not sort the whole vocabulary with qsort. That fallback cost ~18 ms a token
//    on the RTX 5060 Ti box (2.4 to 5.0% of decode tokens on Inkling 2 Mini; ~/origin reports, 2026-11-28 stalls).
//    sample_test_full_sorts counts comparison sorts of the full vocabulary (TEST-ONLY).
// 2. The same sampled token as today's sampler, for every seed: a golden table recorded from the sampler as it was
//    before R4.48.50 (main ed8cc606, `test-sample-order --goldens`), over three vocabulary sizes (a 32K, a 150K and a
//    200K one), six logit shapes (flat: the head overflows; peaked; exact ties; -inf entries; NaN entries; all
//    equal) and seven settings (the file defaults, top-p, top-k, min-p, two temperatures, the generic preset), 10
//    seeds each.
#include "sample.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern unsigned long sample_test_full_sorts;   // TEST-ONLY (sample.c)

static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); fails++; } \
                           else { printf("ok: " __VA_ARGS__); printf("\n"); } } while (0)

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
        case 3: x[i] = g < 0.3 ? -INFINITY : (float)(g * 3.0); break;             // -inf entries
        case 4: x[i] = (i % 1009 == 7) ? NAN : (float)(g * 2.0); break;           // NaN entries
        default: x[i] = 1.0f; break;                                              // all equal
        }
        if (shape == 2 && i % 13 == 0) x[i] = -0.0f;                              // -0.0 beside +0.0 ties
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

#include "test_sample_order_goldens.h"   // static const int GOLDEN[3][SHAPES][SETTINGS][SEEDS]

int main(int argc, char **argv) {
    const bool record = argc > 1 && !strcmp(argv[1], "--goldens");
    float *base = malloc(sizeof(float) * 200058), *x = malloc(sizeof(float) * 200058);
    if (!base || !x) return 2;
    if (record) printf("// recorded by `test-sample-order --goldens` from the sampler before R4.48.50\n"
                       "static const int GOLDEN[3][%d][%d][%d] = {\n", SHAPES, SETTINGS, SEEDS);
    // 1. the overflow case must not sort the whole vocabulary
    if (!record) {
        make_logits(base, 200058, 0);
        unsigned long before = sample_test_full_sorts;
        for (uint64_t seed = 1; seed <= 4; seed++) {
            sampler s = setting(0, seed);
            memcpy(x, base, sizeof(float) * 200058);
            sample_pick(&s, x, 200058, NULL, NULL);
        }
        CHECK(sample_test_full_sorts == before,
              "1. the unfiltered sampler on a 200,058 vocabulary whose head overflows sorts the whole vocabulary %lu "
              "times in 4 picks (want 0)", sample_test_full_sorts - before);
    }
    // 2. the same token as before, everywhere
    int diff = 0, total = 0;
    for (int v = 0; v < 3; v++) {
        if (record) printf(" {\n");
        for (int sh = 0; sh < SHAPES; sh++) {
            make_logits(base, VOCABS[v], sh);
            if (record) printf("  {");
            for (int k = 0; k < SETTINGS; k++) {
                if (record) printf("{");
                for (int sd = 0; sd < SEEDS; sd++) {
                    sampler s = setting(k, (uint64_t)(sd + 1) * 7919);
                    memcpy(x, base, sizeof(float) * (size_t)VOCABS[v]);
                    int pick = sample_pick(&s, x, VOCABS[v], NULL, NULL);
                    if (record) printf("%d%s", pick, sd + 1 < SEEDS ? "," : "");
                    else {
                        total++;
                        if (pick != GOLDEN[v][sh][k][sd]) {
                            if (diff < 10) printf("  differs: vocab %d shape %d setting %d seed %d: %d, before %d\n",
                                                  VOCABS[v], sh, k, sd, pick, GOLDEN[v][sh][k][sd]);
                            diff++;
                        }
                    }
                }
                if (record) printf("}%s", k + 1 < SETTINGS ? "," : "");
            }
            if (record) printf("}%s\n", sh + 1 < SHAPES ? "," : "");
        }
        if (record) printf(" }%s\n", v + 1 < 3 ? "," : "");
    }
    if (record) { printf("};\n"); return 0; }
    CHECK(diff == 0, "2. %d of %d picks (3 vocabularies x %d shapes x %d settings x %d seeds) equal the sampler's "
          "before R4.48.50 (%d differ)", total - diff, total, SHAPES, SETTINGS, SEEDS, diff);
    printf(fails ? "FAIL %d\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
