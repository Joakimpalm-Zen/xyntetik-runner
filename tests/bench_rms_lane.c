// The lane-order calibration (a branch only): the host time of Inkling's sum of squares over one 2,304-wide row, in
// today's serial order (inkling2.c ink2_unweighted_norm) and in the lane order (ink2_test_rms_norm_lane), both as
// those functions compute it. Build strict, as inkling2.c is:
//     cc -O2 -fno-fast-math -ffp-contract=off -o bench-rms-lane tests/bench_rms_lane.c -lm && ./bench-rms-lane
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static float ss_serial(const float *x, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    return ss;
}
static float ss_lane(const float *x, int n) {
    float p[256], w8[32];
    for (int t = 0; t < 256; t++) {
        float s = 0.0f;
        for (int i = t; i < n; i += 256) s = s + x[i] * x[i];
        p[t] = s;
    }
    for (int w = 0; w < 8; w++) {
        float *v = p + 32 * w;
        for (int off = 16; off > 0; off >>= 1)
            for (int l = 0; l < off; l++) v[l] = v[l] + v[l + off];
        w8[w] = v[0];
    }
    for (int l = 8; l < 32; l++) w8[l] = 0.0f;
    for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; l++) w8[l] = w8[l] + w8[l + off];
    return w8[0];
}
static double now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }

int main(void) {
    enum { H = 2304, N = 200000 };
    float *x = malloc(sizeof(float) * H);
    unsigned s = 1u;
    for (int i = 0; i < H; i++) { s = s * 1664525u + 1013904223u; x[i] = (float)((int)(s >> 9) % 2001 - 1000) / 1000.0f; }
    volatile float sink = 0.0f;
    for (int pass = 0; pass < 2; pass++) {   // the first pass warms up
        double t0 = now_ns();
        for (int k = 0; k < N; k++) { x[k % H] += 0.0f; sink += ss_serial(x, H); }
        double t1 = now_ns();
        for (int k = 0; k < N; k++) { x[k % H] += 0.0f; sink += ss_lane(x, H); }
        double t2 = now_ns();
        if (pass) printf("H %d: serial %.1f ns a row, lane %.1f ns a row (%.2fx)\n", H, (t1 - t0) / N, (t2 - t1) / N,
                         (t1 - t0) / (t2 - t1));
    }
    free(x);
    return sink == 12345.0f;
}
