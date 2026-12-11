// The Metal KV store kernel against the CPU encoders, byte for byte: the
// cache layout contract says a row quantised on any backend is identical to
// the CPU's fp4_quant_row / q8_quant_row, which is what lets one host buffer
// serve both paths and lets the tolerance gate attribute any drift to
// accumulation order rather than to the stored values. Random rows across
// magnitudes, plus the exact ties each encoder's rounding sits on: the E2M1
// thresholds, and q8 elements whose x * (127 / amax) is exactly k + 0.5 in
// the CPU's arithmetic (a tie rounds away from zero). Until R6.161.1 the
// shader took 1 / d under fast math, 2 ulp off on Apple GPUs, so a q8 tie
// stored one code toward zero (two blocks of SmolLM2-135M's k8v4 cache).
#import <Metal/Metal.h>
#include "../src/kernels_metal.h"
#include "../src/quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int kv_dim, q8, stride, pos, kv_rows; uint64_t off, row_b;
                 int vq8; uint64_t voff, vrow_b;
                 int tap, tap_stride, tap_npos, tap_pad; uint64_t tap_base; } store_args_host;

static uint32_t st = 0x9E3779B9u;
static float rnd(void) { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return (float)(int32_t)st / 2147483648.0f; }

// two real q8 blocks whose ties the fast-math reciprocal stored toward zero
static const float REAL_TIES[2][32] = {
    { 1.94442427f, -2.94801855f, 0.246566817f, 0.14813447f, -0.167373821f, -0.707378745f, -0.766542792f,
      -3.20105481f, -0.958808362f, -0.649028778f, -2.26705551f, -0.555940568f, -8.11681271f, -2.81283832f,
      -3.7236166f, 2.44646835f, 1.14580607f, 3.65512729f, 0.645692587f, 0.0403689295f, -1.76797092f,
      -4.46599627f, -2.82591915f, -3.61667275f, 2.8763926f, 2.64810729f, -3.04794836f, -2.07713699f,
      -1.24036288f, -3.80085421f, -0.689560592f, -0.743372738f },
    { -0.059959922f, 0.0403585583f, 0.0103729926f, -0.231211245f, 0.399843246f, 0.246482715f, 0.0872778296f,
      0.364434481f, 0.675345957f, 0.235622644f, 0.370799005f, 0.279741198f, 0.236624554f, 0.557381213f,
      0.159962714f, -0.944325447f, 0.415044248f, 0.947272122f, -0.967778742f, -0.177069768f, 1.16434813f,
      -0.91432327f, 0.750049889f, -0.846518159f, -0.847871661f, -0.1718674f, -1.57229972f, -0.219140038f,
      1.12699628f, -2.06567907f, -0.0562309958f, -0.786985159f },
};

// a 32-value q8 block with amax `am` (element 0) whose other elements sit on
// exact ties of the CPU's arithmetic where one is found near (k + 0.5) * d
static int q8_tie_block(float *x, float am) {
    x[0] = am;
    volatile float d = am / 127.0f;
    volatile float id = 1.0f / d;
    int ties = 0;
    for (int j = 1; j < 32; j++) {
        float k = (float)((j * 37) % 126 - 63) + 0.5f;   // -62.5 .. 62.5
        float t = k * d, best = t;
        for (int n = 0; n < 64; n++) {
            volatile float p = t * id;
            if (p == k) { best = t; ties++; break; }
            t = p < k ? nextafterf(t, k > 0 ? INFINITY : -INFINITY) : nextafterf(t, k > 0 ? -INFINITY : INFINITY);
            if (k < 0) t = p < k ? nextafterf(best, INFINITY) : t;
            best = t;
        }
        x[j] = best;
    }
    return ties;
}

static int run_store(id<MTLDevice> dev, id<MTLComputePipelineState> pso, id<MTLCommandQueue> q, int kind,
                     const float *k, const float *v, int kv_dim, int cols) {
    int bel = kind == 2 ? 16 : 32;
    size_t bb = kind == 2 ? 9 : 34, row_b = (size_t)kv_dim / bel * bb;
    id<MTLBuffer> kb = [dev newBufferWithBytes:k length:sizeof(float) * kv_dim * cols options:MTLResourceStorageModeShared];
    id<MTLBuffer> vb = [dev newBufferWithBytes:v length:sizeof(float) * kv_dim * cols options:MTLResourceStorageModeShared];
    id<MTLBuffer> kc = [dev newBufferWithLength:row_b * cols options:MTLResourceStorageModeShared];
    id<MTLBuffer> vc = [dev newBufferWithLength:row_b * cols options:MTLResourceStorageModeShared];
    id<MTLBuffer> none = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset(kc.contents, 0xAB, row_b * cols); memset(vc.contents, 0xAB, row_b * cols);
    store_args_host a = { kv_dim, kind, kv_dim, 0, 0, 0, row_b, kind, 0, row_b, 0, 0, 0, 0, 0 };
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:vb offset:0 atIndex:1];
    [e setBuffer:kc offset:0 atIndex:2]; [e setBuffer:vc offset:0 atIndex:3];
    [e setBytes:&a length:sizeof a atIndex:4];
    [e setBuffer:none offset:0 atIndex:5];   // the tap (off)
    [e dispatchThreads:MTLSizeMake(kv_dim / bel, cols, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    uint8_t *ref = malloc(row_b);
    int bad = 0;
    for (int c = 0; c < cols; c++)
        for (int side = 0; side < 2; side++) {
            const float *src = (side ? v : k) + (size_t)c * kv_dim;
            const uint8_t *got = (uint8_t *)(side ? vc : kc).contents + c * row_b;
            if (kind == 2) fp4_quant_row(src, ref, kv_dim); else q8_quant_row(src, ref, kv_dim);
            if (!memcmp(ref, got, row_b)) continue;
            if (bad < 3)
                for (size_t i = 0; i < row_b; i++) if (ref[i] != got[i]) {
                    fprintf(stderr, "%s %c col %d byte %zu: cpu %02x metal %02x (block %zu)\n", kind == 2 ? "fp4" : "q8",
                            side ? 'V' : 'K', c, i, ref[i], got[i], i / bb); break; }
            bad++;
        }
    free(ref);
    return bad;
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("metal kv store: skipped (no Metal device)\n"); return 0; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:k_metal_src] options:nil error:&err];
        if (!lib) { fprintf(stderr, "FAIL: library: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"k_store_kv"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "FAIL: pipeline: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const int kv_dim = 256, cols = 64;
        float *k = malloc(sizeof(float) * kv_dim * cols), *v = malloc(sizeof(float) * kv_dim * cols);
        for (int c = 0; c < cols; c++) {
            float mag = c % 4 == 0 ? 1e-3f : c % 4 == 1 ? 300.0f : c % 4 == 2 ? 8.0f : 1.0f;
            for (int i = 0; i < kv_dim; i++) { k[c * kv_dim + i] = rnd() * mag; v[c * kv_dim + i] = rnd() * mag; }
            if (c == 5) { memset(k + c * kv_dim, 0, sizeof(float) * kv_dim); }
            if (c == 6) { for (int i = 0; i < kv_dim; i++) k[c * kv_dim + i] = (i % 8 - 4) * 0.25f * 1.5f; } // exact E2M1 ties
        }
        int bad = run_store(dev, pso, q, 2, k, v, kv_dim, cols);
        if (bad) { fprintf(stderr, "metal kv fp4 store: %d of %d rows differ from the CPU encoder\n", bad, 2 * cols); return 1; }
        printf("metal kv fp4 store: %d rows byte-identical to fp4_quant_row (kv_dim %d, four magnitude bands, zero row, E2M1 ties)\n", 2 * cols, kv_dim);

        // q8: the same bands, the zero row, then rows of exact ties (8 blocks a row, amax across
        // magnitudes) and the two real blocks
        int ties = 0;
        for (int c = 0; c < cols; c++) {
            float mag = c % 4 == 0 ? 1e-3f : c % 4 == 1 ? 300.0f : c % 4 == 2 ? 8.0f : 1.0f;
            for (int i = 0; i < kv_dim; i++) { k[c * kv_dim + i] = rnd() * mag; v[c * kv_dim + i] = rnd() * mag; }
            if (c == 5) memset(k + c * kv_dim, 0, sizeof(float) * kv_dim);
            if (c >= 8 && c < 40)
                for (int b = 0; b < kv_dim / 32; b++)
                    ties += q8_tie_block(k + c * kv_dim + b * 32, (0.5f + rnd() * rnd()) * (c % 3 == 0 ? 0.05f : c % 3 == 1 ? 3.0f : 90.0f));
        }
        memcpy(k + 6 * kv_dim, REAL_TIES[0], sizeof REAL_TIES[0]);
        memcpy(k + 6 * kv_dim + 32, REAL_TIES[1], sizeof REAL_TIES[1]);
        if (ties < 32 * 8 * 31 / 2) { fprintf(stderr, "FAIL: only %d q8 ties were constructed\n", ties); return 1; }
        bad = run_store(dev, pso, q, 1, k, v, kv_dim, cols);
        if (bad) { fprintf(stderr, "metal kv q8 store: %d of %d rows differ from the CPU encoder\n", bad, 2 * cols); return 1; }
        printf("metal kv q8 store: %d rows byte-identical to q8_quant_row (kv_dim %d, four magnitude bands, zero row, "
               "%d exact ties and two real tie blocks)\n", 2 * cols, kv_dim, ties);
    }
    return 0;
}
