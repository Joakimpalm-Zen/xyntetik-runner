// Direct Metal matvec/GEMM parity against the CPU dequantizer.
// Identity columns reconstruct every weight, so an index error cannot hide in
// a dot-product sum. Additional shapes cover grid tails and superblock strides.
//
// The sweep covers q4_0, q8_0, q4_K, q6_K, f16 and f32 as well as q2_K/q3_K,
// and (since their tiled GEMMs, 2026-10-21) q5_K, q4_1, q5_0 and q5_1.
// Only the last two had a direct parity test; the rest were covered solely by
// end-to-end CPU-vs-GPU runs, which cannot say WHICH kernel drifted and cannot
// reach a shape a shipped model does not happen to have. Every n_out below is
// deliberately not a multiple of the rows one threadgroup covers, so each case
// lands on a partial last threadgroup.
#import <Metal/Metal.h>

#include "../src/fp16.h"
#include "../src/kernels_metal.h"
#include "../src/quants.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n_in, n_out;
    uint64_t w_off;
    int has_bias, n_col, x_stride, y_stride, col_tile;
} mv_args_host;

typedef struct {
    int n_in, n_out, n_col;
    uint64_t w_off;
    int has_bias, x_stride, y_stride;
} mm_args_host;

typedef struct {
    int n_in, n_out;
    uint64_t w_off, estride;
    int xs, ys, has_bias, bias_stride, slots_per_token;
} moe_args_host;

typedef struct { int type; const char *suffix; } moe_kind;

_Static_assert(sizeof(mv_args_host) == 40, "mv_args host/Metal layout drift");
_Static_assert(sizeof(mm_args_host) == 40, "mm_args host/Metal layout drift");
_Static_assert(sizeof(moe_args_host) == 48, "moe_args host/Metal layout drift");

// The matvec dispatch geometry src/metal.m uses, restated here because a
// Metal source embedded as a C string shares no header with its callers: one
// output row per simdgroup, 128 threads = 4 simdgroups per threadgroup. Get
// this wrong and the last threadgroup stops short of n_out, the tail rows are
// never written, and they keep the sentinel this test fills the output with.
#define MV_TG 128
#define MV_ROWS_PER_TG (MV_TG / 32)

static int failures;
static uint32_t rng_state = 0x9e3779b9u;

#define CHECK(cond, ...) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); failures++; \
} } while (0)

static uint32_t rnd32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float rnd_float(void) {
    return (float)(int32_t)rnd32() / 2147483648.0f;
}

// Random payload bytes, then real scales written back over them: a random f16
// scale is as likely to be inf or NaN as anything else, and the reference sum
// would then agree with the kernel on garbage.
static void make_weights(int type, uint8_t *weights, int n_in, int n_out) {
    size_t row_size = ggml_row_size(type, n_in);
    size_t block_size = ggml_type_size(type);
    int per_block = (type == T_Q4_0 || type == T_Q8_0 || type == T_Q4_1 ||
                     type == T_Q5_0 || type == T_Q5_1) ? 32 : 256;
    if (type == T_NVFP4) per_block = 64;
    int n_block = n_in / per_block;
    for (int row = 0; row < n_out; row++) {
        uint8_t *row_data = weights + (size_t)row * row_size;
        if (type == T_F32) {
            float *f = (float *)row_data;
            for (int i = 0; i < n_in; i++) f[i] = rnd_float();
            continue;
        }
        if (type == T_F16) {
            f16_t *h = (f16_t *)row_data;
            for (int i = 0; i < n_in; i++) h[i] = f32_to_f16(rnd_float());
            continue;
        }
        for (size_t i = 0; i < row_size; i++) row_data[i] = (uint8_t)rnd32();
        for (int block = 0; block < n_block; block++) {
            uint8_t *b = row_data + (size_t)block * block_size;
            f16_t d = f32_to_f16(0.015625f * (1 + (row + block) % 4));
            f16_t dmin = f32_to_f16(0.0078125f * (1 + (row + 2 * block) % 4));
            switch (type) {
            case T_NVFP4:
                // The identity sweep covers all 256 scale bytes. Every
                // sub-block contains all 16 E2M1 codes in nibble order.
                for (int sub = 0; sub < 4; sub++) {
                    b[sub] = (uint8_t)((row * n_block + block) * 4 + sub);
                    for (int i = 0; i < 8; i++) b[4 + sub * 8 + i] = (uint8_t)(i | ((8 + i) << 4));
                }
                break;
            case T_Q2_K:
                memcpy(b + 80, &d, sizeof d);
                memcpy(b + 82, &dmin, sizeof dmin);
                break;
            case T_Q3_K: memcpy(b + 108, &d, sizeof d); break;
            case T_Q6_K: memcpy(b + 208, &d, sizeof d); break;
            case T_Q4_K: case T_Q5_K: case T_Q4_1: case T_Q5_1:
                memcpy(b + 0, &d, sizeof d);
                memcpy(b + 2, &dmin, sizeof dmin);
                break;
            case T_Q4_0: case T_Q5_0:
            case T_Q8_0: memcpy(b + 0, &d, sizeof d); break;
            // codebook i-quants: the half scale leads the block (every grid
            // index is bounded by construction, so the random payload is a
            // valid block); IQ1_M scatters its half across the top nibbles
            // of the four trailing scale words (src/iq_decode.h iq1m_stage64)
            case T_IQ1_S: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
            case T_IQ3_XXS: case T_IQ3_S:
                memcpy(b + 0, &d, sizeof d); break;
            case T_IQ1_M: {
                uint16_t hd;
                memcpy(&hd, &d, sizeof hd);
                for (int w = 0; w < 4; w++) {
                    uint16_t sw;
                    memcpy(&sw, b + 48 + 2 * w, sizeof sw);
                    sw = (uint16_t)((sw & 0x0fff) | (((hd >> (4 * w)) & 0xF) << 12));
                    memcpy(b + 48 + 2 * w, &sw, sizeof sw);
                }
                break;
            }
            default: break;
            }
        }
    }
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev,
                                                  id<MTLLibrary> lib,
                                                  const char *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        CHECK(false, "missing Metal function %s", name);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pipeline =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    if (!pipeline)
        CHECK(false, "pipeline %s: %s", name,
              err ? err.localizedDescription.UTF8String : "unknown error");
    return pipeline;
}

static bool submit(id<MTLCommandQueue> queue,
                   id<MTLComputePipelineState> pipeline,
                   id<MTLBuffer> weights, id<MTLBuffer> x, id<MTLBuffer> y,
                   id<MTLBuffer> bias, const void *args, size_t args_size,
                   bool mm, int n_out, int n_col, int col_tile) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:weights offset:0 atIndex:0];
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:args length:args_size atIndex:3];
    [enc setBuffer:bias offset:0 atIndex:4];
    // The tiled GEMMs take the per-column max|x| (buffer 5), which the
    // engine computes with k_colabsmax right before the tile; here it is
    // computed on the host from the same x, so the kernel under test is the
    // GEMM alone. The floor at 1 mirrors the kernel's.
    id<MTLBuffer> xscb = nil;
    if (mm) {
        const mm_args_host *ma = (const mm_args_host *)args;
        const float *xh = (const float *)x.contents;
        float *sc = calloc((size_t)ma->n_col, sizeof *sc);
        for (int c = 0; c < ma->n_col; c++) {
            float mx = 0;
            for (int k = 0; k < ma->n_in; k++) {
                float v = fabsf(xh[(size_t)c * ma->x_stride + k]);
                if (v > mx) mx = v;
            }
            sc[c] = mx > 1e-30f ? mx : 1.0f;
        }
        xscb = [x.device newBufferWithBytes:sc length:(size_t)ma->n_col * sizeof *sc
                                    options:MTLResourceStorageModeShared];
        free(sc);
        [enc setBuffer:xscb offset:0 atIndex:5];
    }
    // MM_TILE_M/MM_TILE_N mirror MM_TM/MM_TN in kernels.metal -- see the
    // matching comment in src/metal.m's enc_mv_n.
    enum { MM_TILE_M = 64, MM_TILE_N = 32 };
    MTLSize grid = mm
        // union of the two 2026-08-12 reworks: the GEMM branch's 64x32
        // tile geometry AND the matvec branch's row-group dispatch
        ? MTLSizeMake((n_out + MM_TILE_M - 1) / MM_TILE_M,
                      (n_col + MM_TILE_N - 1) / MM_TILE_N, 1)
        : MTLSizeMake((n_out + MV_ROWS_PER_TG - 1) / MV_ROWS_PER_TG,
                      (n_col + col_tile - 1) / col_tile, 1);
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(mm ? 128 : MV_TG, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    [xscb release];
    if (cb.status == MTLCommandBufferStatusError) {
        CHECK(false, "Metal dispatch failed: %s",
              cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
        return false;
    }
    return true;
}

static void run_case(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                     id<MTLComputePipelineState> pipeline, int type, bool mm,
                     int n_in, int n_out, int n_col, bool identity) {
    const size_t w_off = 32;
    size_t row_size = ggml_row_size(type, n_in);
    size_t weights_size = row_size * (size_t)n_out;
    int x_stride = n_in + 3, y_stride = n_out + 5;
    size_t x_count = (size_t)n_col * x_stride;
    size_t y_count = (size_t)n_col * y_stride;
    uint8_t *weights_host = calloc(1, w_off + weights_size);
    float *x_host = calloc(x_count, sizeof(float));
    float *y_host = malloc(y_count * sizeof(float));
    float *bias_host = calloc((size_t)n_out, sizeof(float));
    float *decoded = malloc((size_t)n_in * sizeof(float));
    CHECK(weights_host && x_host && y_host && bias_host && decoded,
          "host allocation for %s", ggml_type_name(type));
    if (!weights_host || !x_host || !y_host || !bias_host || !decoded) goto done;

    make_weights(type, weights_host + w_off, n_in, n_out);
    for (size_t i = 0; i < y_count; i++) y_host[i] = 123456.0f;
    if (identity) {
        CHECK(n_col == n_in, "identity case needs n_col == n_in");
        for (int col = 0; col < n_col; col++) x_host[(size_t)col * x_stride + col] = 1.0f;
    } else {
        for (int col = 0; col < n_col; col++)
            for (int k = 0; k < n_in; k++)
                x_host[(size_t)col * x_stride + k] = rnd_float();
    }

    id<MTLBuffer> wb = [dev newBufferWithBytes:weights_host
                                        length:w_off + weights_size
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> xb = [dev newBufferWithBytes:x_host
                                        length:x_count * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb = [dev newBufferWithBytes:y_host
                                        length:y_count * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithBytes:bias_host
                                        length:(size_t)n_out * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    CHECK(wb && xb && yb && bb, "Metal buffer allocation for %s", ggml_type_name(type));
    if (!wb || !xb || !yb || !bb) {
        [wb release]; [xb release]; [yb release]; [bb release];
        goto done;
    }

    bool submitted;
    if (mm) {
        mm_args_host args = { n_in, n_out, n_col, w_off, 0, x_stride, y_stride };
        submitted = submit(queue, pipeline, wb, xb, yb, bb, &args, sizeof args,
                           true, n_out, n_col, 1);
    } else {
        int col_tile = n_col < 8 ? n_col : 8;
        mv_args_host args = { n_in, n_out, w_off, 0, n_col,
                              x_stride, y_stride, col_tile };
        submitted = submit(queue, pipeline, wb, xb, yb, bb, &args, sizeof args,
                           false, n_out, n_col, col_tile);
    }

    if (submitted) {
        const float *got = yb.contents;
        for (int row = 0; row < n_out; row++) {
            const uint8_t *row_data = weights_host + w_off + (size_t)row * row_size;
            dequant_row(type, row_data, decoded, n_in);
            for (int col = 0; col < n_col; col++) {
                double ref = 0.0, mag = 0.0;
                const float *xc = x_host + (size_t)col * x_stride;
                for (int k = 0; k < n_in; k++) {
                    double term = (double)decoded[k] * xc[k];
                    ref += term;
                    mag += fabs(term);
                }
                double actual = got[(size_t)col * y_stride + row];
                // Two bars, because the two paths make two promises. The
                // matvec is the byte-identity route: f32 end to end, so the
                // tight bar holds. The tiled GEMM stages through threadgroup
                // HALF (the 2026-08-12 prefill rework) and is tolerance-gated
                // at model level by test-tc-tol; against an f64 reference its
                // per-value error is ~1e-3 of magnitude by construction. The
                // wider bar still fails loudly on the defect class this sweep
                // exists for — host/shader row disagreement is orders of
                // magnitude, not fractions of a percent.
                double tol = mm ? 2e-3 * mag + 2e-4 : 5e-5 * mag + 2e-5;
                if (!isfinite(actual) || fabs(actual - ref) > tol) {
                    CHECK(false,
                          "%s %s n_in=%d n_out=%d n_col=%d row=%d col=%d: "
                          "got %.9g ref %.9g tol %.3g",
                          ggml_type_name(type), mm ? "mm" : "mv", n_in, n_out,
                          n_col, row, col, actual, ref, tol);
                    if (failures > 20) break;
                }
            }
            if (failures > 20) break;
        }
    }
    [wb release]; [xb release]; [yb release]; [bb release];

done:
    free(weights_host); free(x_host); free(y_host); free(bias_host); free(decoded);
}

// Q4_1's boundary blocks over random ones (flint's experts): block k % 6 takes every code 0, every code 15 (the
// top code), a zero block (d and m 0), the largest fp16 d and m (65504, either sign of m), or the smallest (2^-24)
static void q4_1_edges(uint8_t *w, int n_in, int n_out) {
    size_t row_size = ggml_row_size(T_Q4_1, n_in);
    for (int row = 0; row < n_out; row++)
        for (int k = 0; k < n_in / 32; k++) {
            uint8_t *b = w + (size_t)row * row_size + (size_t)k * 20;
            uint16_t big = 0x7BFF, nbig = 0xFBFF, tiny = 0x0001, zero = 0;
            switch ((row + k) % 6) {
            case 1: memset(b + 4, 0x00, 16); break;
            case 2: memset(b + 4, 0xFF, 16); break;
            case 3: memcpy(b, &zero, 2); memcpy(b + 2, &zero, 2); break;
            case 4: memcpy(b, &big, 2); memcpy(b + 2, k & 1 ? &nbig : &big, 2); break;
            case 5: memcpy(b, &tiny, 2); memcpy(b + 2, &tiny, 2); break;
            default: break;
            }
        }
}

// Q5_0's and Q5_1's boundary blocks (Mellum's expert down banks): block k % 7 takes every code 0 (low nibbles and
// fifth bits clear), every code 31, the fifth bits alone (code 16: Q5_0's zero point), a zero scale (and minimum),
// the largest fp16 d (and m, either sign), or the smallest (2^-24)
static void q5_edges(int type, uint8_t *w, int n_in, int n_out) {
    const bool one = type == T_Q5_1;
    const size_t bs = one ? 24 : 22, qh = one ? 4 : 2;
    size_t row_size = ggml_row_size(type, n_in);
    for (int row = 0; row < n_out; row++)
        for (int k = 0; k < n_in / 32; k++) {
            uint8_t *b = w + (size_t)row * row_size + (size_t)k * bs;
            uint16_t big = 0x7BFF, nbig = 0xFBFF, tiny = 0x0001, zero = 0;
            switch ((row + k) % 7) {
            case 1: memset(b + qh, 0x00, 20); break;
            case 2: memset(b + qh, 0xFF, 20); break;
            case 3: memset(b + qh, 0xFF, 4); memset(b + qh + 4, 0x00, 16); break;
            case 4: memcpy(b, &zero, 2); if (one) memcpy(b + 2, &zero, 2); break;
            case 5: memcpy(b, &big, 2); if (one) memcpy(b + 2, k & 1 ? &nbig : &big, 2); break;
            case 6: memcpy(b, &tiny, 2); if (one) memcpy(b + 2, &tiny, 2); break;
            default: break;
            }
        }
}

static void run_moe_case_edges(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                               id<MTLComputePipelineState> pipeline, int type, bool edges);
static void run_moe_case(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                         id<MTLComputePipelineState> pipeline, int type) {
    run_moe_case_edges(dev, queue, pipeline, type, false);
    if (type == T_Q4_1 || type == T_Q5_0 || type == T_Q5_1) run_moe_case_edges(dev, queue, pipeline, type, true);
}

static void run_moe_case_edges(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                               id<MTLComputePipelineState> pipeline, int type, bool edges) {
    // Five IQ2_XXS blocks exercise a second lane iteration and alternate
    // the row alignment by two bytes (66 bytes per block).
    const int n_in = type == T_IQ2_XXS ? 5 * 256 : 512, n_out = 13;
    const size_t w_off = 32, row_size = ggml_row_size(type, n_in);
    const size_t expert_size = row_size * n_out;
    uint8_t *weights = calloc(1, w_off + 2 * expert_size);
    float *x = calloc(n_in, sizeof(float));
    float *decoded = malloc((size_t)n_in * sizeof(float));
    float zero_bias[13] = {0};
    int selected = 1;
    CHECK(weights && x && decoded, "host MoE allocation for %s", ggml_type_name(type));
    if (!weights || !x || !decoded) goto done;
    make_weights(type, weights + w_off, n_in, n_out);
    make_weights(type, weights + w_off + expert_size, n_in, n_out);
    if (edges && type == T_Q4_1) {
        q4_1_edges(weights + w_off, n_in, n_out);
        q4_1_edges(weights + w_off + expert_size, n_in, n_out);
    } else if (edges) {
        q5_edges(type, weights + w_off, n_in, n_out);
        q5_edges(type, weights + w_off + expert_size, n_in, n_out);
    }
    for (int i = 0; i < n_in; i++) x[i] = rnd_float();

    id<MTLBuffer> wb = [dev newBufferWithBytes:weights length:w_off + 2 * expert_size
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> xb = [dev newBufferWithBytes:x length:sizeof(float) * n_in
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb = [dev newBufferWithLength:sizeof(float) * n_out
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb = [dev newBufferWithBytes:&selected length:sizeof selected
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithBytes:zero_bias length:sizeof zero_bias
                                        options:MTLResourceStorageModeShared];
    CHECK(wb && xb && yb && sb && bb, "Metal MoE buffers for %s", ggml_type_name(type));
    if (wb && xb && yb && sb && bb) {
        moe_args_host args = { n_in, n_out, w_off, expert_size,
                               n_in, n_out, 0, n_out, 0 };
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:wb offset:0 atIndex:0];
        [enc setBuffer:xb offset:0 atIndex:1];
        [enc setBuffer:yb offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof args atIndex:3];
        [enc setBuffer:sb offset:0 atIndex:4];
        [enc setBuffer:bb offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_out + 3) / 4, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status != MTLCommandBufferStatusError, "Metal MoE dispatch for %s",
              ggml_type_name(type));
        const float *got = yb.contents;
        for (int row = 0; row < n_out; row++) {
            dequant_row(type, weights + w_off + expert_size + (size_t)row * row_size,
                        decoded, n_in);
            double ref = 0, mag = 0;
            for (int k = 0; k < n_in; k++) {
                double term = (double)decoded[k] * x[k];
                ref += term; mag += fabs(term);
            }
            double tol = 5e-5 * mag + 2e-5;
            CHECK(isfinite(got[row]) && fabs(got[row] - ref) <= tol,
                  "%s moe row=%d got %.9g ref %.9g tol %.3g",
                  ggml_type_name(type), row, got[row], ref, tol);
        }
    }
    [wb release]; [xb release]; [yb release]; [sb release]; [bb release];
done:
    free(weights); free(x); free(decoded);
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    @autoreleasepool {
        f16_init();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("metal kquant kernels: skipped (no Metal device)\n");
            return 0;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:
                                  [NSString stringWithUTF8String:k_metal_src]
                                              options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "FAIL: Metal library compile: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            [dev release];
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        // n_in granularity: superblock types index 256 weights at a time, the
        // 32-block types 32, and the raw float types nothing.
        const struct { int type; const char *suffix; int step; } kinds[] = {
            { T_Q2_K, "q2_K", 256 }, { T_Q3_K, "q3_K", 256 },
            { T_Q4_K, "q4_K", 256 }, { T_Q6_K, "q6_K", 256 },
            { T_Q4_0, "q4_0",  32 }, { T_Q8_0, "q8_0",  32 },
            { T_F16,  "f16",    1 }, { T_F32,  "f32",    1 },
            { T_IQ1_S, "iq1_s", 256 }, { T_IQ1_M, "iq1_m", 256 },
            { T_IQ2_XXS, "iq2_xxs", 256 }, { T_IQ2_XS, "iq2_xs", 256 },
            { T_IQ2_S, "iq2_s", 256 }, { T_IQ3_XXS, "iq3_xxs", 256 },
            { T_IQ3_S, "iq3_s", 256 },
            { T_Q5_K, "q5_K", 256 }, { T_Q4_1, "q4_1", 32 },
            { T_Q5_0, "q5_0", 32 }, { T_Q5_1, "q5_1", 32 },
        };
        for (size_t i = 0; i < sizeof kinds / sizeof *kinds; i++) {
            int type = kinds[i].type, step = kinds[i].step;
            char mv_name[32], mm_name[32];
            snprintf(mv_name, sizeof mv_name, "k_mv_%s", kinds[i].suffix);
            snprintf(mm_name, sizeof mm_name, "k_mm_%s", kinds[i].suffix);
            id<MTLComputePipelineState> mv = make_pipeline(dev, lib, mv_name);
            id<MTLComputePipelineState> mm = make_pipeline(dev, lib, mm_name);
            if (mv && mm) {
                run_case(dev, queue, mv, type, false, 512, 3, 512, true);
                run_case(dev, queue, mm, type, true, 512, 3, 512, true);
                const int shapes[][3] = {
                    { 256, 1, 2 }, { 512, 33, 7 }, { 768, 35, 17 },
                    { 288, 13, 3 },   // n_in not a whole number of superblocks
                    { 258, 21, 5 },   // and not even a whole float4
                };
                for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++) {
                    if (shapes[s][0] % step) continue;
                    run_case(dev, queue, mv, type, false,
                             shapes[s][0], shapes[s][1], shapes[s][2], false);
                    // The GEMM kernels index whole k-steps of 32.
                    if (shapes[s][0] % 32) continue;
                    run_case(dev, queue, mm, type, true,
                             shapes[s][0], shapes[s][1], shapes[s][2], false);
                }
            }
            [mv release]; [mm release];
        }
        // NVFP4 uses the same matvec for decode and multi-column prefill.
        id<MTLComputePipelineState> nv = make_pipeline(dev, lib, "k_mv_nvfp4");
        if (nv) {
            run_case(dev, queue, nv, T_NVFP4, false, 512, 8, 512, true);
            run_case(dev, queue, nv, T_NVFP4, false, 320, 13, 17, false);
        }
        [nv release];
        const moe_kind moe_kinds[] = {
            { T_Q2_K, "q2_K" }, { T_Q3_K, "q3_K" }, { T_Q4_1, "q4_1" },
            { T_Q5_0, "q5_0" }, { T_Q5_1, "q5_1" }, { T_IQ2_XXS, "iq2_xxs" },
        };
        for (size_t i = 0; i < sizeof moe_kinds / sizeof *moe_kinds; i++) {
            const moe_kind *k = &moe_kinds[i];
            char name[32];
            snprintf(name, sizeof name, "k_moe_mv_%s", k->suffix);
            id<MTLComputePipelineState> moe = make_pipeline(dev, lib, name);
            if (moe) run_moe_case(dev, queue, moe, k->type);
            [moe release];
        }
        [queue release];
        [lib release];
        [dev release];
    }
    if (failures) {
        fprintf(stderr, "metal kquant kernels: %d failures\n", failures);
        return 1;
    }
    printf("metal kernels: q2_K/q3_K/q4_K/q5_K/q6_K/q4_0/q4_1/q5_0/q5_1/q8_0/f16/f32 "
           "+ the seven codebook i-quants, mv+mm shape sweep; NVFP4 matvec; q2_K/q3_K/q4_1/q5_0/q5_1/iq2_xxs MoE "
           "expert-offset parity (q4_1/q5_0/q5_1 with their boundary blocks) ok\n");
    return 0;
}
