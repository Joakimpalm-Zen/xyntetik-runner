// Qwen4's indexer scores and selection in one fixed arithmetic: the tree and the rules are written down in
// qsa_score.h. This file is built on its own with fast math and contraction off (QSA_SCORE_CFLAGS in the Makefile,
// checked by test-makefile-sane), whatever the rest of the binary is built with: model.c is a fast-math unit,
// where a dot product's summation order is the compiler's and differs between builds (R22.11 PR 3b).
#include "qsa_score.h"

#include <math.h>
#include <float.h>
#include <stddef.h>
#include <string.h>

float qsa_dot(const float *q, const float *k, int D) {
    float a[8] = {0}, b[8] = {0}, c[8] = {0}, d[8] = {0};
    int i = 0;
    for (; i + 32 <= D; i += 32)
        for (int l = 0; l < 8; l++) {
            a[l] = fmaf(q[i + l],      k[i + l],      a[l]);
            b[l] = fmaf(q[i + 8 + l],  k[i + 8 + l],  b[l]);
            c[l] = fmaf(q[i + 16 + l], k[i + 16 + l], c[l]);
            d[l] = fmaf(q[i + 24 + l], k[i + 24 + l], d[l]);
        }
    float v[8];
    for (int l = 0; l < 8; l++) {
        float ab = a[l] + b[l], cd = c[l] + d[l];
        v[l] = ab + cd;
    }
    // ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7)), spelled out so no compiler picks another association
    float e0 = v[0] + v[4], e1 = v[1] + v[5], e2 = v[2] + v[6], e3 = v[3] + v[7];
    float f0 = e0 + e2, f1 = e1 + e3;
    float s = f0 + f1;
    for (; i < D; i++) {
        float p = q[i] * k[i];
        s = s + p;
    }
    return s;
}

float qsa_group_score(const float *q, const float *k, int H, int D) {
    float s = 0;
    for (int h = 0; h < H; h++) {
        float t = qsa_dot(q + (size_t)h * (size_t)D, k, D);
        s = s + (t > 0 ? t : 0.0f);
    }
    return s / sqrtf((float)D);
}

// The k-th largest of a[0, n) (k from 1), reordering a: a quickselect. Comparisons only.
static float kth_largest(float *a, int n, int k) {
    int lo = 0, hi = n - 1, want = k - 1;
    while (lo < hi) {
        float piv = a[lo + (hi - lo) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] > piv) i++;
            while (a[j] < piv) j--;
            if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (want <= j) hi = j;
        else if (want >= i) lo = i;
        else return a[want];
    }
    return a[want];
}

float qsa_cut(const float *sc, int cg, int gb, float *work) {
    memcpy(work, sc, sizeof(float) * (size_t)cg);
    return kth_largest(work, cg, gb);
}

float qsa_select_row(const float *q, const float *keys, int H, int D, int cg, int gb,
                     float *sc, float *work, uint8_t *keep) {
    for (int g = 0; g < cg; g++) sc[g] = qsa_group_score(q, keys + (size_t)g * (size_t)D, H, D);
    float cut = qsa_cut(sc, cg, gb, work);
    int above = 0;
    for (int g = 0; g < cg; g++) above += sc[g] > cut;
    int at_cut = gb - above;   // groups equal to the cut that are kept: the lowest
    float dropped = -FLT_MAX;
    for (int g = 0; g < cg; g++) {
        int kept = sc[g] > cut;
        if (!kept && sc[g] == cut && at_cut > 0) { kept = 1; at_cut--; }
        keep[g] = (uint8_t)kept;
        if (!kept && sc[g] > dropped) dropped = sc[g];
    }
    return cut - dropped;
}
