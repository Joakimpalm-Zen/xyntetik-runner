// The absolute bound and the named-kernel check shared by the Metal tolerance
// gates (tests/test_mv_tol.c, tests/test_attn_tol.c), R6.149.
//
// Why an absolute bound. The gates' first bound is a fraction of the logit
// range (0.005). On the committed toy fixtures that is about three orders of
// magnitude looser than the fast routes' own noise there: a scratch build in
// which ONE output row of the fast Q8_0 matvec read the next row's weights
// read 0.00481 of the range on test-q8.gguf and passed, while the same fault
// failed at once on a real model. The range bound stays (it is the promotion
// bar); beside it, each (file, kernel, cache) arm carries the largest
// |dlogit| its clean fast route was measured to produce, and a headroom.
//
// How the headroom is chosen: 100 times the clean maximum, on every arm. It
// drops to 10 only on an arm where a fault proven there (a scratch build of
// the kernel with one row or block reading its neighbour, or one term
// dropped) lies under 100 times the clean maximum; if even 10 does not
// separate a proven fault from the clean route, tolerance cannot see that
// fault and the arm needs another kind of check, so it gets no bound here.
// The bound comes from the clean noise and is proven by the faults. It is
// never raised to make a run pass: a clean run on another Apple GPU that
// exceeds a bound is reported with its figures.
//
// The clean maxima were measured on an Apple M1 (macOS 27.0.1, Apple clang 21),
// with the fault table in the pull request that added this. The kernels' sums
// are fixed in order within a simdgroup, so another Apple GPU is expected to
// read the same; the headroom also covers a small drift. A table entry is
// keyed by the file's base name AND its vocabulary size, so a different file
// of the same name does not inherit a bound.
#ifndef RUNNER_TOL_BOUND_H
#define RUNNER_TOL_BOUND_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gpu.h"

typedef struct {
    const char *file;      // base name of the model file
    int         n_vocab;   // and its vocabulary, so a renamed file does not match
    const char *kernel;    // the kernel the arm names
    const char *cache;     // "f16", "q8", or "-" where the arm has no KV cache choice
    double      clean_max; // largest |dlogit| fast vs scalar, measured clean
    double      headroom;  // power of ten, >= 10, below every proven fault
} tol_abs_bound;

static inline const char *tol_base(const char *path) {
    const char *b = strrchr(path, '/');
    return b ? b + 1 : path;
}

static inline const tol_abs_bound *tol_abs_find(const tol_abs_bound *t, int n,
                                                const char *path, int n_vocab,
                                                const char *kernel, const char *cache) {
    for (int i = 0; i < n; i++)
        if (!strcmp(t[i].file, tol_base(path)) && t[i].n_vocab == n_vocab &&
            !strcmp(t[i].kernel, kernel) && !strcmp(t[i].cache, cache))
            return &t[i];
    return NULL;
}

// The largest |a - b| over n floats, and whether the two arrays are the same
// bits (the scalar rerun is; a fast route that reorders a sum is not).
static inline double tol_max_abs_diff(const float *a, const float *b, size_t n,
                                      bool *bit_identical) {
    double mx = 0.0;
    *bit_identical = memcmp(a, b, n * sizeof(float)) == 0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx || d != d) mx = d;   // a NaN poisons the maximum, never hides
    }
    return mx;
}

#endif
