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

// Stored formats whose projections are only used by the Metal hybrid routes.
// Q2_0 has 64 consecutive two-bit codes and one fp16 scale per block.
kernel void k_mv_q2_0(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 64;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 18;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        device const uchar *blk = rw + (ulong)b * 18;
        ushort scale = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(scale);
        for (int j = (int)tiisg; j < 64; j += 32) {
            int code = ((blk[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
            s += d * (float)code * x[b * 64 + j];
        }
    }
    MV_TAIL;
}

// NVFP4 uses one UE4M3 scale per sixteen E2M1 values. The per-expert
// factor is applied to the completed dot by the caller.
kernel void k_mv_nvfp4(MV_PARAMS) {
    MV_HEAD;
    int nb = a.n_in / 64;
    device const uchar *rw = wb + a.w_off + (ulong)row * nb * 36;
    float s = 0;
    for (int b = 0; b < nb; b++) {
        device const uchar *blk = rw + (ulong)b * 36;
        for (int j = (int)tiisg; j < 64; j += 32) {
            int sub = j / 16, k = j % 16;
            int bits = blk[sub], exp = (bits >> 3) & 15, mant = bits & 7;
            float d = bits == 127 ? 0.0f : exp == 0 ? ldexp((float)mant, -9)
                                      : ldexp(1.0f + (float)mant / 8.0f, exp - 7);
            int packed = blk[4 + sub * 8 + k % 8];
            int code = (packed >> (k >= 8 ? 4 : 0)) & 15;
            s += d * kv_mxfp4[code] * x[b * 64 + j];
        }
    }
    MV_TAIL;
}
