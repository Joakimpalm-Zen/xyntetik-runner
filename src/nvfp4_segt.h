// The NVFP4 expert tile's order (R4.48.47 stage B), shared by the CUDA kernel (kernels.cu k_mvsegt_nvfp4) and
// tests/test_nvfp4_segt.c, the way iq_decode.h and kq_stage.h are shared. nvcc compiles this file into the kernel;
// the C compiler, -ffp-contract=off, into the test.
//
// The tile's rows are the decode body's (k_mvseg_nvfp4) bit for bit. That kernel gives lane l of a warp the 64-value
// blocks l, l + 32, ... of a row and folds each block's four 16-value sub-blocks into the lane's partial s_l
// (nvt_sub: its PTX's 16 fma.rn.f32 a sub-block and the fold's one); then warp_sum's shfl_down tree adds the 32
// partials (offsets 16, 8, 4, 2, 1) and one multiply applies the expert's factor. Lane 0's sum is a fixed binary
// tree: its pairs are (l, l + 16), then those pairs' pairs at distance 8, and so on. Walking the lanes in that tree's
// post-order, which is the 5-bit reversal of the step (nvt_leaf: 0, 16, 8, 24, 4, ...), each finished subtree is the
// next one's left operand, as a binary counter carries (nvt_fold). So one thread can compute all 32 partials of an
// output and add them exactly as the shuffles do; a lane with no block (a row shorter than 32 blocks) is the +0.0 an
// idle lane holds, added like any other.
#ifndef RUNNER_NVFP4_SEGT_H
#define RUNNER_NVFP4_SEGT_H

#if defined(__CUDACC__)
#define NVT_FN static __device__ __forceinline__
#define NVT_FMA(a, b, c) __fmaf_rn((a), (b), (c))
#define NVT_ADD(a, b) __fadd_rn((a), (b))
#else
#include <math.h>
#define NVT_FN static inline
#define NVT_FMA(a, b, c) fmaf((a), (b), (c))
#define NVT_ADD(a, b) ((a) + (b))   // the test is built -ffp-contract=off
#endif

// the lane whose partial is the j-th of the tree's post-order: the 5-bit reversal of j
NVT_FN int nvt_leaf(int j) {
    return ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
}

// the pending subtrees of one output: n_k holds a finished subtree of 2^k partials; root the whole sum
typedef struct { float n0, n1, n2, n3, n4, root; } nvt_tree;

// fold the j-th partial (j = 0 .. 31, in nvt_leaf's order) into t: while the count j + 1 carries, the pending
// subtree is the left operand and the new one the right, as lane l adds what lane l + off sends it
NVT_FN void nvt_fold(nvt_tree *t, int j, float v) {
    const int m = j + 1;
    if (m & 1) { t->n0 = v; return; }
    v = NVT_ADD(t->n0, v);
    if (m & 2) { t->n1 = v; return; }
    v = NVT_ADD(t->n1, v);
    if (m & 4) { t->n2 = v; return; }
    v = NVT_ADD(t->n2, v);
    if (m & 8) { t->n3 = v; return; }
    v = NVT_ADD(t->n3, v);
    if (m & 16) { t->n4 = v; return; }
    t->root = NVT_ADD(t->n4, v);
}

// one 16-value sub-block folded into the partial s: w[j] the low nibble of byte j (element j) and w[8 + j] its high
// nibble (element j + 8), decoded; x the sub-block's 16 activations; d its scale. t over (j, j + 8) for j ascending,
// then s = fma(d, t, s)
NVT_FN float nvt_sub(float s, float d, const float *w, const float *x) {
    float t = 0.0f;
    for (int j = 0; j < 8; j++) {
        t = NVT_FMA(w[j], x[j], t);
        t = NVT_FMA(w[8 + j], x[8 + j], t);
    }
    return NVT_FMA(d, t, s);
}

#endif // RUNNER_NVFP4_SEGT_H
