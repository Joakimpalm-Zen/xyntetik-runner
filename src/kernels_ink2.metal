#pragma METAL fp contract(off)
// Inkling 2 Mini's Metal library (R4.48.71), its own library beside metal.m's main one. The line above must stay the
// source's FIRST line: under it the compiler fuses no product into a following add (a fused multiply-add happens only
// where a kernel writes fma()). metal.m compiles this source with MTLMathModeSafe, precise math functions and Metal
// 3.2 (ink2_library); MTLMathModeSafe alone does fuse a*b + c, measured on two Apple GPU generations. The pragma and
// those options belong to this library alone: metal.m's main library (kernels.metal, options:nil) is untouched, so no
// other model's kernels change. gpu_ink2_test_contract checks it every run, against a control built from this same
// source without its first line, which must differ.
#include <metal_stdlib>
using namespace metal;

// The contraction check's probe (gpu_ink2_test_contract): per element y0 = a*b + c and y1 = a*b - c*d as written, and
// y2 = fma(a, b, c) explicitly. The host's unfused arithmetic is y0's and y1's reference, fmaf y2's.
kernel void k_ink2_contract_probe(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                                  device const float *c [[buffer(2)]], device const float *d [[buffer(3)]],
                                  device float *y0 [[buffer(4)]], device float *y1 [[buffer(5)]],
                                  device float *y2 [[buffer(6)]], constant uint &n [[buffer(7)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float x = a[i], w = b[i], z = c[i], v = d[i];
    y0[i] = x * w + z;
    y1[i] = x * w - z * v;
    y2[i] = fma(x, w, z);
}
