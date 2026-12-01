// The Gemma 4 fixture exercises the actual decode head on CPU. Compare all
// row bytes across thread counts, and anchor softcapping to the uncapped row
// and the scalar formula. On Linux, also observe the pool submission so a
// serial head cannot accidentally pass the identity check.
#include "runner.h"
#include "tpool.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef TEST_WRAP_TPOOL
static int row_jobs, row_width;
void __real_tpool_run(tpool *, tp_fn, void *, int);
void __wrap_tpool_run(tpool *tp, tp_fn fn, void *ctx, int n) {
    if (n == row_width) row_jobs++;
    __real_tpool_run(tp, fn, ctx, n);
}
#endif

static float *decode(const char *path, int threads, bool capped, float scale, int *width) {
    model_t m = {0};
    model_params p = { .gpu_mode = GPU_OFF, .n_threads = threads ? threads : 1, .n_ctx = 64 };
    if (!model_load(&m, path, &p)) return NULL;
    float *copy = NULL;
    if (m.logit_softcap != 30.0f || m.n_vocab <= 0 ||
        (*width && *width != m.n_vocab) || tpool_size(m.tp) != p.n_threads) goto done;
    *width = m.n_vocab;
    if (!capped) m.logit_softcap = 0;
    m.logit_scale = scale;
#ifdef TEST_WRAP_TPOOL
    row_width = m.n_vocab;
    row_jobs = 0;
#endif
    tpool *pool = m.tp;
    if (!threads) m.tp = NULL;
    float *row = model_forward(&m, 42, 0);
    m.tp = pool;
    if (row && (copy = malloc((size_t)*width * sizeof(*copy))))
        memcpy(copy, row, (size_t)*width * sizeof(*copy));
done:
    model_free(&m);
    return copy;
}

static bool compare_rows(const char *path, float scale) {
    int width = 0;
    float *raw = decode(path, 0, false, 1.0f, &width);
    float *serial = decode(path, 0, true, scale, &width);
    bool ok = raw && serial;
    bool changed = false;
    for (int i = 0; ok && i < width; i++) {
        if (raw[i] == -1e30f) {
            ok = serial[i] == raw[i];
        } else {
            double expected = 30.0 * tanh((double)raw[i] * scale / 30.0);
            ok = fabs(serial[i] - expected) <= 2e-6 * (1.0 + fabs(expected));
            changed |= serial[i] != raw[i];
        }
    }
    if (!ok || !changed) fprintf(stderr, "softcap did not match the scalar formula\n");
    ok &= changed;
    const int counts[] = {1, 4, 8, 16};
    for (size_t i = 0; ok && i < sizeof(counts) / sizeof(counts[0]); i++) {
        int threads = counts[i];
#ifdef TEST_WRAP_TPOOL
        float *uncapped = decode(path, threads, false, 1.0f, &width);
        int uncapped_jobs = row_jobs;
        ok = uncapped != NULL;
        free(uncapped);
#endif
        float *row = decode(path, threads, true, scale, &width);
        ok = ok && row && memcmp(row, serial, (size_t)width * sizeof(*row)) == 0;
        if (!ok) fprintf(stderr, "softcapped row differs at %d threads\n", threads);
        free(row);
#ifdef TEST_WRAP_TPOOL
        if (row_jobs != uncapped_jobs + 1) {
            fprintf(stderr, "softcap did not submit one vocabulary job at %d threads\n", threads);
            ok = false;
        }
#endif
    }
    free(raw);
    free(serial);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    f16_init();
    if (!compare_rows(argv[1], 1.0f) || !compare_rows(argv[1], 1.5f)) return 1;
    puts("head pool: serial and pooled rows identical at 1, 4, 8 and 16 threads");
    return 0;
}
