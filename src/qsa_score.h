// Qwen4's sparse attention (QSA): the indexer's group scores and the selection they make, in ONE fixed arithmetic
// (R22.11 PR 3b). This is the canonical function every route's selection is held to: src/qsa_score.c is its only
// copy, built as its own object with fast math and contraction off on every build (default, release, T3), so the
// same q and group keys give the same scores, cut, keep bitmap and gap bit for bit on every CPU build and on every
// conforming IEEE-754 target. A device kernel that selects for this model computes the tree below and is checked
// against qsa_select_row on identical inputs.
//
// THE TREE (written down here once; the device kernel names this comment):
//   dot(q, k) over D floats, D a multiple of 32 in every admitted geometry:
//     eight lanes l = 0..7 in each of four accumulators a, b, c, d, every lane starting at +0. For each 32-wide step
//     i = 0, 32, 64, ...:  a[l] = fmaf(q[i+l], k[i+l], a[l]);      b[l] = fmaf(q[i+8+l],  k[i+8+l],  b[l]);
//                          c[l] = fmaf(q[i+16+l], k[i+16+l], c[l]); d[l] = fmaf(q[i+24+l], k[i+24+l], d[l]).
//     Then v[l] = (a[l] + b[l]) + (c[l] + d[l]), and dot = ((v0+v4) + (v2+v6)) + ((v1+v5) + (v3+v7)).
//     A tail past the last full step (none at D = 128) adds q[i]*k[i], a product then a sum, in index order.
//     This is the canonical kernels' f32 dot (src/quants.c, canon_dot_f32 and canon_tree8).
//   score(g) = s / sqrtf(D), where s starts at +0 and adds max(dot(q_h, k_g), +0) for h = 0..H-1 in order
//     (a dot of -0 or below adds +0). Division, not a multiply by a reciprocal.
//   Selection over the cg complete groups with budget gb groups (cg > gb): the cut is the gb-th largest score; a
//     group above the cut is kept, and of the groups equal to it the lowest indices are kept until gb are; the gap is
//     the cut minus the largest score not kept. Comparisons only, so no rounding is involved past the scores.
//
// FOR A DEVICE KERNEL (R22.11 PR 3c and after): every fmaf step above is ONE fused multiply-add (fmaf, __fmaf_rn,
// fma), and every other operation is a single unfused IEEE operation: the per-lane and tree additions, the tail's
// product and its sum, the head sum and the division. No contraction of a product into a following add, no other
// association, no reciprocal, no approximate division or square root. sqrtf(D) is the correctly rounded root.
#ifndef QSA_SCORE_H
#define QSA_SCORE_H

#include <stdint.h>

// The tree above for one pair of D-float vectors.
float qsa_dot(const float *q, const float *k, int D);

// One group's score: H query heads of D floats each (q, head-major) against the group key k.
float qsa_group_score(const float *q, const float *k, int H, int D);

// The cut of a row's scores: the gb-th largest of sc[0, cg) (0 < gb <= cg). work holds cg floats of scratch.
float qsa_cut(const float *sc, int cg, int gb, float *work);

// One row's selection over cg complete groups (keys: cg rows of D floats), keeping gb of them (0 < gb < cg).
// Writes sc[0, cg) (the scores) and keep[0, cg) (1 kept, 0 not); work holds cg floats of scratch. Returns the gap.
float qsa_select_row(const float *q, const float *keys, int H, int D, int cg, int gb,
                     float *sc, float *work, uint8_t *keep);

#endif
