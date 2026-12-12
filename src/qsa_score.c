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

// A query can use its own slab and all of the spill. Even a completely
// different keep set fits, while the other layers' tags stay resident.
int qsa_stage_quota(int stage_rows, int ratio, int layers, int selected_groups) {
    // At ratio >= 3, the old stage_rows-entry touched array can hold one
    // tag per group plus two selected_groups-entry lists during decode.
    if (ratio < 3 || layers <= 0 || selected_groups <= 0) return 0;
    int slots = stage_rows / ratio - 1;
    if (slots < selected_groups) return 0;
    if (layers == 1) return slots;
    int quota = (slots - selected_groups) / (layers - 1);
    int share = slots / layers;
    return quota < share ? quota : share;
}

void qsa_stage_invalidate(int *tags, int count, int first_group, int end_group) {
    for (int i = 0; i < count; i++)
        if (tags[i] >= first_group && tags[i] < end_group) tags[i] = -1;
}

static int qsa_stage_wanted(const uint8_t *keep, int first, int complete, int group) {
    return group >= first && group < complete && keep[group];
}

int qsa_stage_select(qsa_stage_slab slab, int *tags, const uint8_t *keep,
                     int first, int complete, int selected_groups,
                     int *group_slot, int *picked, int *misses, qsa_stage_delta *out) {
    *out = (qsa_stage_delta){ .spill_next = slab.spill };
    // Mark all hits before placing any miss. A late keep cannot lose its
    // slot to an earlier miss, regardless of the order of the bitmap.
    for (int i = 0; i < slab.count; i++) {
        int group = tags[i];
        if (qsa_stage_wanted(keep, first, complete, group)) group_slot[group] = slab.first + i;
    }
    int next = 0;
    for (int group = first; group < complete; group++) {
        if (!keep[group]) continue;
        if (out->count >= selected_groups) goto bad;
        picked[out->count++] = group;
        if (group_slot[group] >= 0) continue;
        while (next < slab.count && qsa_stage_wanted(keep, first, complete, tags[next])) next++;
        if (next < slab.count) {
            tags[next] = group;
            group_slot[group] = slab.first + next++;
        } else {
            if (out->spill_next >= slab.tail) goto bad;
            group_slot[group] = out->spill_next++;
        }
        misses[out->missed++] = group;
    }
    return 1;
bad:
    // Some original hits may not yet be in picked[].
    for (int group = first; group < complete; group++)
        if (keep[group]) group_slot[group] = -1;
    out->count = 0;
    return 0;
}

size_t qsa_stage_pack(uint8_t *frame, const uint8_t *k, const uint8_t *v,
                      size_t k_row, size_t v_row, int ratio,
                      const int *misses, int n_misses, const int *group_slot,
                      int tail_pos, int tail_slot, int tail_rows) {
    const int rows = n_misses * ratio + tail_rows;
    if (!rows) return 0;
    uint32_t *dst = (uint32_t *)frame;
    uint8_t *pk = frame + (size_t)rows * sizeof(*dst);
    uint8_t *pv = pk + (size_t)rows * k_row;
    int next = 0;
    for (int i = 0; i < n_misses + (tail_rows > 0); i++) {
        int src = i < n_misses ? misses[i] * ratio : tail_pos;
        int slot = i < n_misses ? group_slot[misses[i]] * ratio : tail_slot;
        int nr = i < n_misses ? ratio : tail_rows;
        for (int r = 0; r < nr; r++) dst[next + r] = (uint32_t)(slot + r);
        memcpy(pk + (size_t)next * k_row, k + (size_t)src * k_row, (size_t)nr * k_row);
        if (v_row)
            memcpy(pv + (size_t)next * v_row, v + (size_t)src * v_row, (size_t)nr * v_row);
        next += nr;
    }
    return (size_t)rows * (sizeof(*dst) + k_row + v_row);
}
