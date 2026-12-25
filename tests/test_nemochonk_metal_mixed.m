// Deterministic boundary and random equivalence tests for NemoChonk mixed-precision Metal
// kernels: Q4_K, Q5_K and Q6_K embeddings and dense projections (0-ULP reference, fast
// coalesced multi-column GEMV, and Apple M5 Metal 4 TensorOps GEMM), plus IQ3_XXS and IQ3_S
// routed expert W1 (with clamped ReLU^2) and W2 projections (0-ULP reference, fast subwarp
// GEMV, and Apple M5 Metal 4 INT8 TensorOps grouped MoE tiles).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "compat.h"
#include "fp16.h"
#include "gpu.h"
#include "metal_library.h"
#include "pmath.h"
#include "quants.h"
#include "test_stdout.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
#ifdef RUNNER_GPU_METAL

static int g_fail = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fail++; \
    } \
} while (0)

typedef struct { float d; int32_t sum_q; int8_t qs[32]; } test_nc_q8_block;
typedef struct { int32_t tok_idx, pick_k, slot, pad; } test_nc_task;
typedef struct { int32_t slot, task0, n_cols, pad; } test_nc_tile;

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static uint16_t f32_to_f16_bits(float v) {
    return f32_to_f16(v);
}

static float nc_f16_bits_ref(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp_b = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    union { uint32_t u; float f; } v;
    if (exp_b == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp_b--; }
        exp_b++;
        mant &= ~0x0400u;
        v.u = sign | ((exp_b + (127u - 15u)) << 23) | (mant << 13);
        return v.f;
    }
    if (exp_b == 31u) {
        v.u = mant ? (sign | 0x7FC00000u | (mant << 13)) : (sign | 0x7F800000u);
        return v.f;
    }
    v.u = sign | ((exp_b + (127u - 15u)) << 23) | (mant << 13);
    return v.f;
}

static float nc_reduce8_ref(const float acc[8]) {
    float s0 = acc[0] + acc[4];
    float s1 = acc[1] + acc[5];
    float s2 = acc[2] + acc[6];
    float s3 = acc[3] + acc[7];
    return (s0 + s2) + (s1 + s3);
}

static float nc_crelu2_ref(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float t = p_tanhf(x * 0.0625f);
    float c = 16.0f * t;
    return c > 0.0f ? (c * c) : 0.0f;
}

static int8_t nc_round_i8_ref(float v) {
    float a = fabsf(v);
    int iv = (int)(a + 0.5f);
    if ((float)iv - a > 0.5f) iv--;
    if (iv > 127) iv = 127;
    return (int8_t)(v < 0.0f ? -iv : iv);
}

static void quantize_q8_ref(const float *x, test_nc_q8_block *out, int n_cols, int n_rows) {
    int total = n_rows * (n_cols >> 5);
    for (int b = 0; b < total; b++) {
        const float *xp = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabsf(xp[j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        int32_t sq = 0;
        for (int j = 0; j < 32; j++) {
            int8_t q = nc_round_i8_ref(xp[j] * id);
            out[b].qs[j] = q;
            sq += (int32_t)q;
        }
        out[b].d = d;
        out[b].sum_q = sq;
    }
}

// Deterministic boundary + random block builders for Q4_K (144 B), Q5_K (176 B), Q6_K (210 B)
static void fill_kquant_blocks(int type, uint8_t *dst, int n_sb, uint32_t *rng) {
    size_t sb_b = ggml_type_size(type);
    memset(dst, 0, (size_t)n_sb * sb_b);
    for (int sb = 0; sb < n_sb; sb++) {
        uint8_t *b = dst + (size_t)sb * sb_b;
        if (sb == 0) {
            // Boundary 0: all-zero superblock
            continue;
        }
        if (type == T_Q4_K || type == T_Q5_K) {
            uint16_t d = (sb == 1) ? 0x0001u : f32_to_f16_bits(0.015625f * (float)(1 + (sb % 7)));
            uint16_t dm = (sb == 2) ? 0x0000u : f32_to_f16_bits(0.0078125f * (float)(1 + (sb % 5)));
            memcpy(b + 0, &d, 2);
            memcpy(b + 2, &dm, 2);
            for (int i = 0; i < 12; i++)
                b[4 + i] = (sb == 3) ? 0xFFu : (uint8_t)(xorshift32(rng) & 0xFFu);
            size_t qoff = (type == T_Q5_K) ? 48u : 16u;
            if (type == T_Q5_K) {
                for (int i = 0; i < 32; i++)
                    b[16 + i] = (sb == 3) ? 0xFFu : (uint8_t)(xorshift32(rng) & 0xFFu);
            }
            for (int i = 0; i < 128; i++)
                b[qoff + i] = (sb == 3) ? 0xF0u : (uint8_t)(xorshift32(rng) & 0xFFu);
        } else if (type == T_Q6_K) {
            uint16_t d = (sb == 1) ? 0x0001u : f32_to_f16_bits(0.015625f * (float)(1 + (sb % 7)));
            memcpy(b + 208, &d, 2);
            for (int i = 0; i < 128; i++)
                b[i] = (sb == 3) ? 0xFFu : (uint8_t)(xorshift32(rng) & 0xFFu);
            for (int i = 0; i < 64; i++)
                b[128 + i] = (sb == 3) ? 0xFFu : (uint8_t)(xorshift32(rng) & 0xFFu);
            for (int i = 0; i < 16; i++)
                b[192 + i] = (sb == 3) ? (uint8_t)(int8_t)((i & 1) ? 127 : -128)
                                       : (uint8_t)(int8_t)((int)(xorshift32(rng) % 63u) - 31);
        }
    }
}

// Deterministic boundary + random block builders for IQ3_XXS (98 B) and IQ3_S (110 B)
static void fill_iq3_blocks(int type, uint8_t *dst, int n_sb, uint32_t *rng) {
    size_t sb_b = ggml_type_size(type);
    memset(dst, 0, (size_t)n_sb * sb_b);
    for (int sb = 0; sb < n_sb; sb++) {
        uint8_t *b = dst + (size_t)sb * sb_b;
        if (sb == 0) continue; // Boundary 0: zero block
        uint16_t d = (sb == 1) ? 0x0001u : f32_to_f16_bits(0.0125f * (float)(1 + (sb % 6)));
        memcpy(b, &d, 2);
        if (type == T_IQ3_XXS) {
            for (int i = 0; i < 64; i++)
                b[2 + i] = (sb == 2) ? (uint8_t)((i & 1) ? 255u : 0u) : (uint8_t)(xorshift32(rng) & 0xFFu);
            for (int ib = 0; ib < 8; ib++) {
                uint32_t aux = (sb == 2) ? ((ib & 1) ? 0xFFFFFFFFu : 0x00000000u) : xorshift32(rng);
                memcpy(b + 66 + 4 * ib, &aux, 4);
            }
        } else {
            for (int i = 0; i < 64; i++)
                b[2 + i] = (sb == 2) ? (uint8_t)((i & 1) ? 255u : 0u) : (uint8_t)(xorshift32(rng) & 0xFFu);
            for (int i = 0; i < 8; i++)
                b[66 + i] = (sb == 2) ? (uint8_t)((i & 1) ? 0xFFu : 0x00u) : (uint8_t)(xorshift32(rng) & 0xFFu);
            for (int i = 0; i < 32; i++)
                b[74 + i] = (sb == 2) ? (uint8_t)((i & 1) ? 0xFFu : 0xAAu) : (uint8_t)(xorshift32(rng) & 0xFFu);
            for (int i = 0; i < 4; i++)
                b[106 + i] = (sb == 2) ? 0xF0u : (uint8_t)(xorshift32(rng) & 0xFFu);
        }
    }
}

// Exact CPU reference for IQ3_XXS and IQ3_S x nc_q8_block integer dot + 8-lane tree
static void cpu_iq3_expert_ref(int type, const uint8_t *w_slices, const test_nc_q8_block *xq,
                               const test_nc_task *tasks, float *out,
                               int n_in, int n_out, int K_used, int n_tasks, bool is_w1) {
    const int n_blocks = n_in >> 5;
    const int n_sb = n_in >> 8;
    const size_t sb_b = ggml_type_size(type);
    const size_t row_b = (size_t)n_sb * sb_b;
    const size_t slice_b = (size_t)n_out * row_b;
    float *deq = malloc(sizeof(float) * (size_t)n_in);

    for (int ti = 0; ti < n_tasks; ti++) {
        test_nc_task tk = tasks[ti];
        const uint8_t *slice = w_slices + (size_t)tk.slot * slice_b;
        const test_nc_q8_block *xrow = xq + (size_t)(is_w1 ? tk.tok_idx : ti) * (size_t)n_blocks;
        for (int r = 0; r < n_out; r++) {
            const uint8_t *wrow = slice + (size_t)r * row_b;
            dequant_row(type, wrow, deq, n_in);
            float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int b = 0; b < n_blocks; b++) {
                const uint8_t *blk = wrow + (size_t)(b >> 3) * sb_b;
                int ib = b & 7;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float d = nc_f16_bits_ref(dh);
                float db;
                if (type == T_IQ3_XXS) {
                    uint32_t aux;
                    memcpy(&aux, blk + 66 + 4 * ib, 4);
                    db = (d * (0.5f + (float)(aux >> 28))) * 0.5f;
                } else {
                    int p = ib >> 1, h = ib & 1;
                    uint8_t scb = blk[106 + p];
                    db = d * (float)(1 + 2 * (int)(h ? (scb >> 4) : (scb & 0xFu)));
                }
                int32_t idot = 0;
                if (db != 0.0f) {
                    float inv_db = 1.0f / db;
                    for (int j = 0; j < 32; j++) {
                        int m = (int)roundf(deq[b * 32 + j] * inv_db);
                        idot += m * (int32_t)xrow[b].qs[j];
                    }
                }
                float sc = db * xrow[b].d;
                acc[b & 7] = acc[b & 7] + ((float)idot * sc);
            }
            float val = nc_reduce8_ref(acc);
            if (is_w1) {
                out[(size_t)ti * (size_t)n_out + (size_t)r] = nc_crelu2_ref(val);
            } else {
                out[((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)n_out + (size_t)r] = val;
            }
        }
    }
    free(deq);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) return nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    return ps;
}

static void test_kquant_embeddings(void) {
    gpu_nc *g = gpu_nc_open();
    CHECK(g != NULL, "gpu_nc_open failed");
    if (!g) return;

    const int types[3] = { T_Q4_K, T_Q5_K, T_Q6_K };
    const int D = 512, V = 6, T = 3;
    uint32_t rng = 0x12345678u;

    for (int ti = 0; ti < 3; ti++) {
        int et = types[ti];
        size_t rb = ggml_row_size(et, D);
        uint8_t *emb = malloc((size_t)V * rb);
        fill_kquant_blocks(et, emb, V * (D / 256), &rng);

        int32_t ids[3] = { 0, 3, 5 };
        float got_H[3 * 3 * 512], ref_row[512];
        uint64_t d_tok = 0, d_emb = 0, d_H = 0;
        CHECK(gpu_nc_alloc(g, &d_tok, sizeof ids) &&
              gpu_nc_alloc(g, &d_emb, (size_t)V * rb) &&
              gpu_nc_alloc(g, &d_H, sizeof got_H), "embed alloc %s", ggml_type_name(et));
        CHECK(gpu_nc_htod(g, d_tok, ids, sizeof ids) &&
              gpu_nc_htod(g, d_emb, emb, (size_t)V * rb), "embed upload %s", ggml_type_name(et));

        int d_arg = D, t_arg = T;
        void *ae[] = { &d_tok, &d_emb, &et, &d_H, &d_arg, &t_arg };
        CHECK(gpu_nc_launch(g, GPU_NC_K_EMBED, (unsigned)(D / 256), (unsigned)T, 1, 256, 1, 1, 0, 0, ae) &&
              gpu_nc_sync(g) && gpu_nc_dtoh(g, got_H, d_H, sizeof got_H),
              "GPU_NC_K_EMBED launch %s", ggml_type_name(et));

        for (int t = 0; t < T; t++) {
            dequant_row(et, emb + (size_t)ids[t] * rb, ref_row, D);
            for (int s = 0; s < 3; s++) {
                CHECK(memcmp(got_H + ((size_t)t * 3u + (size_t)s) * (size_t)D,
                             ref_row, sizeof(float) * (size_t)D) == 0,
                      "0-ULP embed stream %d mismatch on %s tok %d", s, ggml_type_name(et), ids[t]);
            }
        }

        // Non-multiple of 256 must be refused by nc_launch_contract
        int bad_D = 288;
        void *abad[] = { &d_tok, &d_emb, &et, &d_H, &bad_D, &t_arg };
        CHECK(!gpu_nc_launch(g, GPU_NC_K_EMBED, 2, (unsigned)T, 1, 256, 1, 1, 0, 0, abad),
              "non-256 K-quant embed width accepted for %s", ggml_type_name(et));

        // MTP prep concat (GPU_NC_K_MTP_PREP) with K-quant embeddings
        int32_t h_rows[3] = { 0, -1, -2 };
        float th_src[3 * 512], ph_src[512], ch_src[512], cat_got[3 * 2 * 512];
        uint16_t enorm[512], hnorm[512];
        for (int i = 0; i < D; i++) {
            ph_src[i] = 0.25f;
            ch_src[i] = -0.5f;
            enorm[i]  = 0x3F80u; // 1.0 in BF16
            hnorm[i]  = 0x4000u; // 2.0 in BF16
        }
        for (int i = 0; i < T * D; i++) th_src[i] = 0.125f * (float)(1 + (i % 5));
        uint64_t d_hr = 0, d_th = 0, d_ph = 0, d_ch = 0, d_en = 0, d_hn = 0, d_cat = 0;
        CHECK(gpu_nc_alloc(g, &d_hr, sizeof h_rows) &&
              gpu_nc_alloc(g, &d_th, sizeof th_src) &&
              gpu_nc_alloc(g, &d_ph, sizeof ph_src) &&
              gpu_nc_alloc(g, &d_ch, sizeof ch_src) &&
              gpu_nc_alloc(g, &d_en, sizeof enorm) &&
              gpu_nc_alloc(g, &d_hn, sizeof hnorm) &&
              gpu_nc_alloc(g, &d_cat, sizeof cat_got), "mtp_prep alloc %s", ggml_type_name(et));
        CHECK(gpu_nc_htod(g, d_hr, h_rows, sizeof h_rows) &&
              gpu_nc_htod(g, d_th, th_src, sizeof th_src) &&
              gpu_nc_htod(g, d_ph, ph_src, sizeof ph_src) &&
              gpu_nc_htod(g, d_ch, ch_src, sizeof ch_src) &&
              gpu_nc_htod(g, d_en, enorm, sizeof enorm) &&
              gpu_nc_htod(g, d_hn, hnorm, sizeof hnorm), "mtp_prep upload %s", ggml_type_name(et));
        float eps = 1e-5f;
        void *amtp[] = { &d_tok, &d_hr, &d_emb, &et, &d_th, &d_ph, &d_ch, &d_en, &d_hn, &d_cat, &eps, &d_arg, &t_arg };
        CHECK(gpu_nc_launch(g, GPU_NC_K_MTP_PREP, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, amtp) &&
              gpu_nc_sync(g) && gpu_nc_dtoh(g, cat_got, d_cat, sizeof cat_got),
              "GPU_NC_K_MTP_PREP launch %s", ggml_type_name(et));
        for (int t = 0; t < T; t++) {
            dequant_row(et, emb + (size_t)ids[t] * rb, ref_row, D);
            double ss = 0.0;
            for (int d = 0; d < D; d++) ss += (double)ref_row[d] * (double)ref_row[d];
            float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
            for (int d = 0; d < D; d++) {
                float exp_v = ref_row[d] * inv;
                CHECK(fabsf(cat_got[(size_t)t * 2u * (size_t)D + (size_t)d] - exp_v) <= 1e-5f,
                      "mtp_prep embed norm mismatch on %s", ggml_type_name(et));
            }
        }
        void *amtp_bad[] = { &d_tok, &d_hr, &d_emb, &et, &d_th, &d_ph, &d_ch, &d_en, &d_hn, &d_cat, &eps, &bad_D, &t_arg };
        CHECK(!gpu_nc_launch(g, GPU_NC_K_MTP_PREP, (unsigned)T, 1, 1, 256, 1, 1, 0, 0, amtp_bad),
              "non-256 K-quant mtp_prep width accepted for %s", ggml_type_name(et));
        gpu_nc_free_ptr(g, d_hr);
        gpu_nc_free_ptr(g, d_th);
        gpu_nc_free_ptr(g, d_ph);
        gpu_nc_free_ptr(g, d_ch);
        gpu_nc_free_ptr(g, d_en);
        gpu_nc_free_ptr(g, d_hn);
        gpu_nc_free_ptr(g, d_cat);

        gpu_nc_free_ptr(g, d_tok);
        gpu_nc_free_ptr(g, d_emb);
        gpu_nc_free_ptr(g, d_H);
        free(emb);
    }
    gpu_nc_close(g);
}

static void test_kquant_matvecs_and_gemms(id<MTLDevice> dev, id<MTLLibrary> nc_lib, id<MTLLibrary> mpp_lib) {
    const struct {
        int type;
        const char *ref_fn;
        const char *gemv_fn;
        const char *gemm_fn;
    } cases[3] = {
        { T_Q4_K, "nc_matvec_q4_K", "k_mpp_nc_gemv_q4k_fast", "k_mpp_nc_gemm_q4k_fast" },
        { T_Q5_K, "nc_matvec_q5_K", "k_mpp_nc_gemv_q5k_fast", "k_mpp_nc_gemm_q5k_fast" },
        { T_Q6_K, "nc_matvec_q6_K", "k_mpp_nc_gemv_q6k_fast", "k_mpp_nc_gemm_q6k_fast" },
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    const int n_in = 512, n_out = 67, T_max = 35;
    uint32_t rng = 0xCAFEBABEu;
    float *X = malloc(sizeof(float) * (size_t)T_max * (size_t)n_in);
    for (int i = 0; i < T_max * n_in; i++) {
        int v = (int)(xorshift32(&rng) % 257u) - 128;
        X[i] = (float)v * 0.03125f;
    }
    id<MTLBuffer> bX = [dev newBufferWithBytes:X length:sizeof(float) * (size_t)T_max * (size_t)n_in options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY = [dev newBufferWithLength:sizeof(float) * (size_t)T_max * (size_t)n_out options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY1 = [dev newBufferWithLength:sizeof(float) * (size_t)n_out options:MTLResourceStorageModeShared];

    for (int ci = 0; ci < 3; ci++) {
        int tp = cases[ci].type;
        size_t rb = ggml_row_size(tp, n_in);
        uint8_t *W = malloc((size_t)n_out * rb);
        fill_kquant_blocks(tp, W, n_out * (n_in / 256), &rng);
        id<MTLBuffer> bW = [dev newBufferWithBytes:W length:(size_t)n_out * rb options:MTLResourceStorageModeShared];

        // CPU 0-ULP reference (8-lane 32-element slices) + L1 dot norm for FP16 TensorOps bound
        float *ref = malloc(sizeof(float) * (size_t)T_max * (size_t)n_out);
        float *l1  = malloc(sizeof(float) * (size_t)T_max * (size_t)n_out);
        float *deq = malloc(sizeof(float) * (size_t)n_in);
        for (int r = 0; r < n_out; r++) {
            dequant_row(tp, W + (size_t)r * rb, deq, n_in);
            for (int t = 0; t < T_max; t++) {
                float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                float asum = 0.0f;
                const float *xt = X + (size_t)t * (size_t)n_in;
                for (int b = 0; b < (n_in >> 5); b++) {
                    float s = 0.0f;
                    for (int j = 0; j < 32; j++) {
                        float p = deq[b * 32 + j] * xt[b * 32 + j];
                        s = s + p;
                        asum += fabsf(p);
                    }
                    acc[b & 7] = acc[b & 7] + s;
                }
                ref[(size_t)t * (size_t)n_out + (size_t)r] = nc_reduce8_ref(acc);
                l1[(size_t)t * (size_t)n_out + (size_t)r]  = asum;
            }
        }
        free(deq);

        // 1. Reference 0-ULP check at T = 1, 4, 9
        id<MTLComputePipelineState> ps_ref = make_pso(dev, nc_lib, cases[ci].ref_fn);
        CHECK(ps_ref != nil, "missing pipeline %s", cases[ci].ref_fn);
        const int t_list[3] = { 1, 4, 9 };
        for (int k = 0; ps_ref && k < 3; k++) {
            int T = t_list[k];
            memset(bY.contents, 0, sizeof(float) * (size_t)T * (size_t)n_out);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps_ref];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bX offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBytes:&n_in length:4 atIndex:3];
            [enc setBytes:&n_out length:4 atIndex:4];
            [enc setBytes:&T length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 31) / 32), (NSUInteger)((T + 7) / 8), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(memcmp(bY.contents, ref, sizeof(float) * (size_t)T * (size_t)n_out) == 0,
                  "%s T=%d not 0-ULP identical to CPU reference", cases[ci].ref_fn, T);
        }
        [ps_ref release];

        if (mpp_lib) {
            // 2. Fast coalesced GEMV: verify T=4 == T=1 bit-identity per column and < 1e-4 accuracy vs CPU
            id<MTLComputePipelineState> ps_gv = make_pso(dev, mpp_lib, cases[ci].gemv_fn);
            CHECK(ps_gv != nil, "missing pipeline %s", cases[ci].gemv_fn);
            if (ps_gv) {
                int T4 = 4, T1 = 1;
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps_gv];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBytes:&n_in length:4 atIndex:3];
                [enc setBytes:&n_out length:4 atIndex:4];
                [enc setBytes:&T4 length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 3) / 4), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const float *y4 = (const float *)bY.contents;
                for (int c = 0; c < 4; c++) {
                    id<MTLCommandBuffer> cb1 = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                    [enc1 setComputePipelineState:ps_gv];
                    [enc1 setBuffer:bW offset:0 atIndex:0];
                    [enc1 setBuffer:bX offset:(NSUInteger)c * (NSUInteger)n_in * 4u atIndex:1];
                    [enc1 setBuffer:bY1 offset:0 atIndex:2];
                    [enc1 setBytes:&n_in length:4 atIndex:3];
                    [enc1 setBytes:&n_out length:4 atIndex:4];
                    [enc1 setBytes:&T1 length:4 atIndex:5];
                    [enc1 dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 3) / 4), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc1 endEncoding];
                    [cb1 commit];
                    [cb1 waitUntilCompleted];
                    CHECK(memcmp(y4 + (size_t)c * (size_t)n_out, bY1.contents, sizeof(float) * (size_t)n_out) == 0,
                          "%s W=4 col %d != W=1 solo", cases[ci].gemv_fn, c);
                    for (int r = 0; r < n_out; r++) {
                        float diff = fabsf(y4[c * n_out + r] - ref[c * n_out + r]);
                        float tol = 1e-4f + 1e-5f * fabsf(ref[c * n_out + r]);
                        CHECK(diff <= tol, "%s mismatch at (%d,%d): got %g ref %g",
                              cases[ci].gemv_fn, c, r, y4[c * n_out + r], ref[c * n_out + r]);
                    }
                }
            }
            [ps_gv release];

            // 3. Fast TensorOps GEMM at T = 35 (partial row & column tiles)
            id<MTLComputePipelineState> ps_gm = make_pso(dev, mpp_lib, cases[ci].gemm_fn);
            CHECK(ps_gm != nil, "missing pipeline %s", cases[ci].gemm_fn);
            if (ps_gm) {
                int T = T_max;
                memset(bY.contents, 0, sizeof(float) * (size_t)T * (size_t)n_out);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps_gm];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bX offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBytes:&n_in length:4 atIndex:3];
                [enc setBytes:&n_out length:4 atIndex:4];
                [enc setBytes:&T length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 63) / 64), (NSUInteger)((T + 31) / 32), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const float *yg = (const float *)bY.contents;
                for (int i = 0; i < T * n_out; i++) {
                    float diff = fabsf(yg[i] - ref[i]);
                    float tol = 1e-4f + 1.5e-3f * l1[i];
                    CHECK(diff <= tol, "%s mismatch at %d: got %g ref %g (l1=%g)", cases[ci].gemm_fn, i, yg[i], ref[i], l1[i]);
                }
            }
            [ps_gm release];
        }

        [bW release];
        free(W);
        free(ref);
        free(l1);
    }

    [bX release];
    [bY release];
    [bY1 release];
    [q release];
    free(X);
}

static void test_iq3_experts(id<MTLDevice> dev, id<MTLLibrary> nc_lib, id<MTLLibrary> mpp_lib) {
    const struct {
        int type;
        const char *ref_w1, *ref_w2;
        const char *fast_w1, *fast_w2;
        const char *tc_w1, *tc_w2;
    } cases[2] = {
        { T_IQ3_XXS, "nc_iq3_xxs_hot_w1_act", "nc_iq3_xxs_hot_w2",
          "k_mpp_nc_iq3_xxs_w1_fast", "k_mpp_nc_iq3_xxs_w2_fast",
          "k_mpp_nc_iq3_xxs_tc_w1", "k_mpp_nc_iq3_xxs_tc_w2" },
        { T_IQ3_S, "nc_iq3_s_hot_w1_act", "nc_iq3_s_hot_w2",
          "k_mpp_nc_iq3_s_w1_fast", "k_mpp_nc_iq3_s_w2_fast",
          "k_mpp_nc_iq3_s_tc_w1", "k_mpp_nc_iq3_s_tc_w2" },
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    const int lat = 256, n_ff = 292, n_slots = 3, T = 6, K_u = 3, n_tasks = 18;
    uint32_t rng = 0x55AA33CCu;

    float *z_f = malloc(sizeof(float) * (size_t)T * (size_t)lat);
    for (int i = 0; i < T * lat; i++) z_f[i] = ((float)((int)(xorshift32(&rng) % 201u) - 100)) * 0.05f;
    test_nc_q8_block *zq = malloc(sizeof(test_nc_q8_block) * (size_t)T * (size_t)(lat >> 5));
    quantize_q8_ref(z_f, zq, lat, T);

    // Pre-sorted tasks across 3 expert slots: slot 0 gets 1 task, slot 1 gets 17 tasks (2 tiles: 16 + 1!)
    test_nc_task tasks[18];
    for (int i = 0; i < n_tasks; i++) {
        int t = i / K_u, k = i % K_u;
        int sl = (i == 0) ? 0 : 1;
        tasks[i] = (test_nc_task){ t, k, sl, 0 };
    }
    test_nc_tile tiles[3] = {
        { 0, 0, 1, 0 },
        { 1, 1, 16, 0 },
        { 1, 17, 1, 0 },
    };
    const int n_tiles = 3;

    id<MTLBuffer> bZQ = [dev newBufferWithBytes:zq length:sizeof(test_nc_q8_block) * (size_t)T * (size_t)(lat >> 5) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTasks = [dev newBufferWithBytes:tasks length:sizeof tasks options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTiles = [dev newBufferWithBytes:tiles length:sizeof tiles options:MTLResourceStorageModeShared];
    id<MTLBuffer> bH = [dev newBufferWithLength:sizeof(float) * (size_t)n_tasks * (size_t)n_ff options:MTLResourceStorageModeShared];
    id<MTLBuffer> bExp = [dev newBufferWithLength:sizeof(float) * (size_t)n_tasks * (size_t)lat options:MTLResourceStorageModeShared];

    for (int ci = 0; ci < 2; ci++) {
        int tp = cases[ci].type;
        size_t w1_rb = ggml_row_size(tp, lat), w2_rb = ggml_row_size(tp, 512);
        const int n_ff_w2 = 512; // whole 256-superblocks for W2 input
        uint8_t *w1 = malloc((size_t)n_slots * (size_t)n_ff * w1_rb);
        uint8_t *w2 = malloc((size_t)n_slots * (size_t)lat * w2_rb);
        fill_iq3_blocks(tp, w1, n_slots * n_ff * (lat / 256), &rng);
        fill_iq3_blocks(tp, w2, n_slots * lat * (n_ff_w2 / 256), &rng);

        float *ref_h = malloc(sizeof(float) * (size_t)n_tasks * (size_t)n_ff);
        cpu_iq3_expert_ref(tp, w1, zq, tasks, ref_h, lat, n_ff, K_u, n_tasks, true);

        float *hq_src = malloc(sizeof(float) * (size_t)n_tasks * (size_t)n_ff_w2);
        for (int i = 0; i < n_tasks * n_ff_w2; i++)
            hq_src[i] = ((float)((int)(xorshift32(&rng) % 121u) - 60)) * 0.0625f;
        test_nc_q8_block *hq = malloc(sizeof(test_nc_q8_block) * (size_t)n_tasks * (size_t)(n_ff_w2 >> 5));
        quantize_q8_ref(hq_src, hq, n_ff_w2, n_tasks);
        float *ref_e = calloc((size_t)n_tasks * (size_t)lat, sizeof(float));
        cpu_iq3_expert_ref(tp, w2, hq, tasks, ref_e, n_ff_w2, lat, K_u, n_tasks, false);

        id<MTLBuffer> bW1 = [dev newBufferWithBytes:w1 length:(size_t)n_slots * (size_t)n_ff * w1_rb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2 = [dev newBufferWithBytes:w2 length:(size_t)n_slots * (size_t)lat * w2_rb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bHQ = [dev newBufferWithBytes:hq length:sizeof(test_nc_q8_block) * (size_t)n_tasks * (size_t)(n_ff_w2 >> 5) options:MTLResourceStorageModeShared];

        // 1. 0-ULP reference W1 & W2
        id<MTLComputePipelineState> ps_rw1 = make_pso(dev, nc_lib, cases[ci].ref_w1);
        id<MTLComputePipelineState> ps_rw2 = make_pso(dev, nc_lib, cases[ci].ref_w2);
        CHECK(ps_rw1 && ps_rw2, "missing ref IQ3 pipelines for %s", ggml_type_name(tp));
        if (ps_rw1 && ps_rw2) {
            memset(bH.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)n_ff);
            memset(bExp.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)lat);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps_rw1];
            [enc setBuffer:bW1 offset:0 atIndex:0];
            [enc setBuffer:bZQ offset:0 atIndex:1];
            [enc setBuffer:bTasks offset:0 atIndex:2];
            [enc setBuffer:bH offset:0 atIndex:3];
            [enc setBytes:&lat length:4 atIndex:4];
            [enc setBytes:&n_ff length:4 atIndex:5];
            [enc setBytes:&n_tasks length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_ff + 31) / 32), (NSUInteger)n_tasks, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ps_rw2];
            [enc setBuffer:bW2 offset:0 atIndex:0];
            [enc setBuffer:bHQ offset:0 atIndex:1];
            [enc setBuffer:bTasks offset:0 atIndex:2];
            [enc setBuffer:bExp offset:0 atIndex:3];
            [enc setBytes:&n_ff_w2 length:4 atIndex:4];
            [enc setBytes:&lat length:4 atIndex:5];
            [enc setBytes:&K_u length:4 atIndex:6];
            [enc setBytes:&n_tasks length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((lat + 31) / 32), (NSUInteger)n_tasks, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            CHECK(memcmp(bH.contents, ref_h, sizeof(float) * (size_t)n_tasks * (size_t)n_ff) == 0,
                  "%s not 0-ULP identical to CPU reference", cases[ci].ref_w1);
            CHECK(memcmp(bExp.contents, ref_e, sizeof(float) * (size_t)n_tasks * (size_t)lat) == 0,
                  "%s not 0-ULP identical to CPU reference", cases[ci].ref_w2);
        }
        [ps_rw1 release];
        [ps_rw2 release];

        if (mpp_lib) {
            // 2. Fast subwarp GEMV W1 & W2
            id<MTLComputePipelineState> ps_fw1 = make_pso(dev, mpp_lib, cases[ci].fast_w1);
            id<MTLComputePipelineState> ps_fw2 = make_pso(dev, mpp_lib, cases[ci].fast_w2);
            CHECK(ps_fw1 && ps_fw2, "missing fast IQ3 GEMV pipelines for %s", ggml_type_name(tp));
            if (ps_fw1 && ps_fw2) {
                memset(bH.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)n_ff);
                memset(bExp.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)lat);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps_fw1];
                [enc setBuffer:bW1 offset:0 atIndex:0];
                [enc setBuffer:bZQ offset:0 atIndex:1];
                [enc setBuffer:bTasks offset:0 atIndex:2];
                [enc setBuffer:bH offset:0 atIndex:3];
                [enc setBytes:&lat length:4 atIndex:4];
                [enc setBytes:&n_ff length:4 atIndex:5];
                [enc setBytes:&n_tasks length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_ff + 31) / 32), (NSUInteger)n_tasks, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setComputePipelineState:ps_fw2];
                [enc setBuffer:bW2 offset:0 atIndex:0];
                [enc setBuffer:bHQ offset:0 atIndex:1];
                [enc setBuffer:bTasks offset:0 atIndex:2];
                [enc setBuffer:bExp offset:0 atIndex:3];
                [enc setBytes:&n_ff_w2 length:4 atIndex:4];
                [enc setBytes:&lat length:4 atIndex:5];
                [enc setBytes:&K_u length:4 atIndex:6];
                [enc setBytes:&n_tasks length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((lat + 31) / 32), (NSUInteger)n_tasks, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const float *gh = (const float *)bH.contents, *ge = (const float *)bExp.contents;
                for (int i = 0; i < n_tasks * n_ff; i++) {
                    float d = fabsf(gh[i] - ref_h[i]), tol = 1e-4f + 1e-4f * fabsf(ref_h[i]);
                    CHECK(d <= tol, "%s mismatch at %d: got %g ref %g", cases[ci].fast_w1, i, gh[i], ref_h[i]);
                }
                for (int i = 0; i < n_tasks * lat; i++) {
                    float d = fabsf(ge[i] - ref_e[i]), tol = 1e-4f + 1e-4f * fabsf(ref_e[i]);
                    CHECK(d <= tol, "%s mismatch at %d: got %g ref %g", cases[ci].fast_w2, i, ge[i], ref_e[i]);
                }
            }
            [ps_fw1 release];
            [ps_fw2 release];

            // 3. Fast INT8 TensorOps grouped MoE tiles W1 & W2 (1 + 16 + 1 column tiles + partial row tile 292!)
            id<MTLComputePipelineState> ps_tw1 = make_pso(dev, mpp_lib, cases[ci].tc_w1);
            id<MTLComputePipelineState> ps_tw2 = make_pso(dev, mpp_lib, cases[ci].tc_w2);
            CHECK(ps_tw1 && ps_tw2, "missing TensorOps IQ3 pipelines for %s", ggml_type_name(tp));
            if (ps_tw1 && ps_tw2) {
                memset(bH.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)n_ff);
                memset(bExp.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)lat);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps_tw1];
                [enc setBuffer:bW1 offset:0 atIndex:0];
                [enc setBuffer:bZQ offset:0 atIndex:1];
                [enc setBuffer:bTasks offset:0 atIndex:2];
                [enc setBuffer:bTiles offset:0 atIndex:3];
                [enc setBuffer:bH offset:0 atIndex:4];
                [enc setBytes:&lat length:4 atIndex:5];
                [enc setBytes:&n_ff length:4 atIndex:6];
                [enc setBytes:&n_tiles length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_ff + 63) / 64), (NSUInteger)n_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:ps_tw2];
                [enc setBuffer:bW2 offset:0 atIndex:0];
                [enc setBuffer:bHQ offset:0 atIndex:1];
                [enc setBuffer:bTasks offset:0 atIndex:2];
                [enc setBuffer:bTiles offset:0 atIndex:3];
                [enc setBuffer:bExp offset:0 atIndex:4];
                [enc setBytes:&n_ff_w2 length:4 atIndex:5];
                [enc setBytes:&lat length:4 atIndex:6];
                [enc setBytes:&K_u length:4 atIndex:7];
                [enc setBytes:&n_tiles length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((lat + 63) / 64), (NSUInteger)n_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const float *gh = (const float *)bH.contents, *ge = (const float *)bExp.contents;
                for (int i = 0; i < n_tasks * n_ff; i++) {
                    float d = fabsf(gh[i] - ref_h[i]), tol = 1e-4f + 1e-4f * fabsf(ref_h[i]);
                    CHECK(d <= tol, "%s mismatch at %d: got %g ref %g", cases[ci].tc_w1, i, gh[i], ref_h[i]);
                }
                for (int i = 0; i < n_tasks * lat; i++) {
                    float d = fabsf(ge[i] - ref_e[i]), tol = 1e-4f + 1e-4f * fabsf(ref_e[i]);
                    CHECK(d <= tol, "%s mismatch at %d: got %g ref %g", cases[ci].tc_w2, i, ge[i], ref_e[i]);
                }
            }
            [ps_tw1 release];
            [ps_tw2 release];
        }

        [bW1 release];
        [bW2 release];
        [bHQ release];
        free(w1);
        free(w2);
        free(ref_h);
        free(hq_src);
        free(hq);
        free(ref_e);
    }

    [bZQ release];
    [bTasks release];
    [bTiles release];
    [bH release];
    [bExp release];
    [q release];
    free(z_f);
    free(zq);
}

static void test_q8_t1_t4_and_mxfp4_grp(id<MTLDevice> dev, id<MTLLibrary> mpp_lib) {
    if (!mpp_lib) return;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    uint32_t rng = 0x9E3779B9u;

    // 1. k_mpp_nc_gemv_q8_t1 vs k_mpp_nc_gemv_q8_t4: T=4 must be 0-ULP identical to 4 solo T=1 launches
    const int n_in = 512, n_out = 71, T4 = 4;
    const size_t q8_rb = (size_t)(n_in >> 5) * 34u;
    uint8_t *wq8 = malloc((size_t)n_out * q8_rb);
    for (int r = 0; r < n_out; r++) {
        for (int b = 0; b < (n_in >> 5); b++) {
            uint8_t *blk = wq8 + (size_t)r * q8_rb + (size_t)b * 34u;
            uint16_t d = f32_to_f16_bits(0.015625f * (float)(1 + ((r + b) % 7)));
            memcpy(blk, &d, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(xorshift32(&rng) % 256u) - 128);
        }
    }
    float *x_f = malloc(sizeof(float) * (size_t)T4 * (size_t)n_in);
    for (int i = 0; i < T4 * n_in; i++) x_f[i] = ((float)((int)(xorshift32(&rng) % 241u) - 120)) * 0.03125f;
    test_nc_q8_block *xq = malloc(sizeof(test_nc_q8_block) * (size_t)T4 * (size_t)(n_in >> 5));
    quantize_q8_ref(x_f, xq, n_in, T4);

    id<MTLBuffer> bWQ8 = [dev newBufferWithBytes:wq8 length:(size_t)n_out * q8_rb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bXQ  = [dev newBufferWithBytes:xq length:sizeof(test_nc_q8_block) * (size_t)T4 * (size_t)(n_in >> 5) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY4  = [dev newBufferWithLength:sizeof(float) * (size_t)T4 * (size_t)n_out options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY1  = [dev newBufferWithLength:sizeof(float) * (size_t)T4 * (size_t)n_out options:MTLResourceStorageModeShared];

    id<MTLComputePipelineState> ps_t1 = make_pso(dev, mpp_lib, "k_mpp_nc_gemv_q8_t1");
    id<MTLComputePipelineState> ps_t4 = make_pso(dev, mpp_lib, "k_mpp_nc_gemv_q8_t4");
    CHECK(ps_t1 && ps_t4, "missing k_mpp_nc_gemv_q8_t1/t4 pipelines");
    if (ps_t1 && ps_t4) {
        const int t_sub = 4;
        {
            memset(bY4.contents, 0, sizeof(float) * (size_t)T4 * (size_t)n_out);
            memset(bY1.contents, 0, sizeof(float) * (size_t)T4 * (size_t)n_out);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps_t4];
            [enc setBuffer:bWQ8 offset:0 atIndex:0];
            [enc setBuffer:bXQ offset:0 atIndex:1];
            [enc setBuffer:bY4 offset:0 atIndex:2];
            [enc setBytes:&n_in length:4 atIndex:3];
            [enc setBytes:&n_out length:4 atIndex:4];
            [enc setBytes:&t_sub length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 7) / 8), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            int one = 1;
            [enc setComputePipelineState:ps_t1];
            for (int c = 0; c < t_sub; c++) {
                [enc setBuffer:bWQ8 offset:0 atIndex:0];
                [enc setBuffer:bXQ offset:sizeof(test_nc_q8_block) * (size_t)c * (size_t)(n_in >> 5) atIndex:1];
                [enc setBuffer:bY1 offset:sizeof(float) * (size_t)c * (size_t)n_out atIndex:2];
                [enc setBytes:&n_in length:4 atIndex:3];
                [enc setBytes:&n_out length:4 atIndex:4];
                [enc setBytes:&one length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_out + 7) / 8), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(memcmp(bY4.contents, bY1.contents, sizeof(float) * (size_t)t_sub * (size_t)n_out) == 0,
                  "k_mpp_nc_gemv_q8_t4 (T=%d) not 0-ULP identical to k_mpp_nc_gemv_q8_t1", t_sub);
        }
    }
    [ps_t1 release];
    [ps_t4 release];
    [bWQ8 release];
    [bXQ release];
    [bY4 release];
    [bY1 release];
    free(wq8);
    free(x_f);
    free(xq);

    // 2. k_mpp_nc_mxfp4_grp_w{1,2}_fast vs k_mpp_nc_mxfp4_w{1,2}_fast: 0-ULP across 1-, 3- and 4-column expert tiles
    const int lat = 256, n_ff = 288, n_slots = 3, K_u = 2, n_tasks = 8, n_tiles = 4;
    const size_t w1_rb = (size_t)(lat >> 5) * 17u, w2_rb = (size_t)(n_ff >> 5) * 17u;
    uint8_t *w1 = malloc((size_t)n_slots * (size_t)n_ff * w1_rb);
    uint8_t *w2 = malloc((size_t)n_slots * (size_t)lat * w2_rb);
    for (size_t i = 0; i < (size_t)n_slots * (size_t)n_ff * (size_t)(lat >> 5); i++) {
        w1[i * 17u] = (uint8_t)(124u + (xorshift32(&rng) % 7u));
        for (int j = 0; j < 16; j++) w1[i * 17u + 1u + (size_t)j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    }
    for (size_t i = 0; i < (size_t)n_slots * (size_t)lat * (size_t)(n_ff >> 5); i++) {
        w2[i * 17u] = (uint8_t)(124u + (xorshift32(&rng) % 7u));
        for (int j = 0; j < 16; j++) w2[i * 17u + 1u + (size_t)j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    }
    float *zf = malloc(sizeof(float) * 4u * (size_t)lat);
    float *hf = malloc(sizeof(float) * (size_t)n_tasks * (size_t)n_ff);
    for (int i = 0; i < 4 * lat; i++) zf[i] = ((float)((int)(xorshift32(&rng) % 201u) - 100)) * 0.05f;
    for (int i = 0; i < n_tasks * n_ff; i++) hf[i] = ((float)((int)(xorshift32(&rng) % 121u) - 60)) * 0.0625f;
    test_nc_q8_block *zq = malloc(sizeof(test_nc_q8_block) * 4u * (size_t)(lat >> 5));
    test_nc_q8_block *hq = malloc(sizeof(test_nc_q8_block) * (size_t)n_tasks * (size_t)(n_ff >> 5));
    quantize_q8_ref(zf, zq, lat, 4);
    quantize_q8_ref(hf, hq, n_ff, n_tasks);

    // 8 tasks sorted across 3 slots + 1 empty padding tile: slot 0 (4 cols), slot 1 (1 col), slot 2 (3 cols), empty (0 cols)
    test_nc_task tasks[8] = {
        { 0, 0, 0, 0 }, { 1, 0, 0, 0 }, { 2, 0, 0, 0 }, { 3, 0, 0, 0 },
        { 0, 1, 1, 0 },
        { 1, 1, 2, 0 }, { 2, 1, 2, 0 }, { 3, 1, 2, 0 },
    };
    test_nc_tile tiles[4] = {
        { 0, 0, 4, 0 },
        { 1, 4, 1, 0 },
        { 2, 5, 3, 0 },
        { 0, 0, 0, 0 },
    };

    id<MTLBuffer> bW1 = [dev newBufferWithBytes:w1 length:(size_t)n_slots * (size_t)n_ff * w1_rb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bW2 = [dev newBufferWithBytes:w2 length:(size_t)n_slots * (size_t)lat * w2_rb options:MTLResourceStorageModeShared];
    id<MTLBuffer> bZQ = [dev newBufferWithBytes:zq length:sizeof(test_nc_q8_block) * 4u * (size_t)(lat >> 5) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bHQ = [dev newBufferWithBytes:hq length:sizeof(test_nc_q8_block) * (size_t)n_tasks * (size_t)(n_ff >> 5) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTk = [dev newBufferWithBytes:tasks length:sizeof tasks options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTl = [dev newBufferWithBytes:tiles length:sizeof tiles options:MTLResourceStorageModeShared];
    id<MTLBuffer> bH1 = [dev newBufferWithLength:sizeof(float) * (size_t)n_tasks * (size_t)n_ff options:MTLResourceStorageModeShared];
    id<MTLBuffer> bHG = [dev newBufferWithLength:sizeof(float) * (size_t)n_tasks * (size_t)n_ff options:MTLResourceStorageModeShared];
    id<MTLBuffer> bE1 = [dev newBufferWithLength:sizeof(float) * (size_t)n_tasks * (size_t)lat options:MTLResourceStorageModeShared];
    id<MTLBuffer> bEG = [dev newBufferWithLength:sizeof(float) * (size_t)n_tasks * (size_t)lat options:MTLResourceStorageModeShared];

    id<MTLComputePipelineState> ps_w1 = make_pso(dev, mpp_lib, "k_mpp_nc_mxfp4_w1_fast");
    id<MTLComputePipelineState> ps_w2 = make_pso(dev, mpp_lib, "k_mpp_nc_mxfp4_w2_fast");
    id<MTLComputePipelineState> ps_gw1 = make_pso(dev, mpp_lib, "k_mpp_nc_mxfp4_grp_w1_fast");
    id<MTLComputePipelineState> ps_gw2 = make_pso(dev, mpp_lib, "k_mpp_nc_mxfp4_grp_w2_fast");
    CHECK(ps_w1 && ps_w2 && ps_gw1 && ps_gw2, "missing MXFP4 grouped/solo fast pipelines");
    if (ps_w1 && ps_w2 && ps_gw1 && ps_gw2) {
        memset(bH1.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)n_ff);
        memset(bHG.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)n_ff);
        memset(bE1.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)lat);
        memset(bEG.contents, 0, sizeof(float) * (size_t)n_tasks * (size_t)lat);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps_w1];
        [enc setBuffer:bW1 offset:0 atIndex:0];
        [enc setBuffer:bZQ offset:0 atIndex:1];
        [enc setBuffer:bTk offset:0 atIndex:2];
        [enc setBuffer:bH1 offset:0 atIndex:3];
        [enc setBytes:&lat length:4 atIndex:4];
        [enc setBytes:&n_ff length:4 atIndex:5];
        [enc setBytes:&n_tasks length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_ff + 31) / 32), (NSUInteger)n_tasks, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:ps_gw1];
        [enc setBuffer:bW1 offset:0 atIndex:0];
        [enc setBuffer:bZQ offset:0 atIndex:1];
        [enc setBuffer:bTk offset:0 atIndex:2];
        [enc setBuffer:bTl offset:0 atIndex:3];
        [enc setBuffer:bHG offset:0 atIndex:4];
        [enc setBytes:&lat length:4 atIndex:5];
        [enc setBytes:&n_ff length:4 atIndex:6];
        [enc setBytes:&n_tiles length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_ff + 31) / 32), (NSUInteger)n_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:ps_w2];
        [enc setBuffer:bW2 offset:0 atIndex:0];
        [enc setBuffer:bHQ offset:0 atIndex:1];
        [enc setBuffer:bTk offset:0 atIndex:2];
        [enc setBuffer:bE1 offset:0 atIndex:3];
        [enc setBytes:&n_ff length:4 atIndex:4];
        [enc setBytes:&lat length:4 atIndex:5];
        [enc setBytes:&K_u length:4 atIndex:6];
        [enc setBytes:&n_tasks length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((lat + 31) / 32), (NSUInteger)n_tasks, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:ps_gw2];
        [enc setBuffer:bW2 offset:0 atIndex:0];
        [enc setBuffer:bHQ offset:0 atIndex:1];
        [enc setBuffer:bTk offset:0 atIndex:2];
        [enc setBuffer:bTl offset:0 atIndex:3];
        [enc setBuffer:bEG offset:0 atIndex:4];
        [enc setBytes:&n_ff length:4 atIndex:5];
        [enc setBytes:&lat length:4 atIndex:6];
        [enc setBytes:&K_u length:4 atIndex:7];
        [enc setBytes:&n_tiles length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((lat + 31) / 32), (NSUInteger)n_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        CHECK(memcmp(bH1.contents, bHG.contents, sizeof(float) * (size_t)n_tasks * (size_t)n_ff) == 0,
              "k_mpp_nc_mxfp4_grp_w1_fast not 0-ULP identical to k_mpp_nc_mxfp4_w1_fast");
        CHECK(memcmp(bE1.contents, bEG.contents, sizeof(float) * (size_t)n_tasks * (size_t)lat) == 0,
              "k_mpp_nc_mxfp4_grp_w2_fast not 0-ULP identical to k_mpp_nc_mxfp4_w2_fast");
    }

    [ps_w1 release]; [ps_w2 release]; [ps_gw1 release]; [ps_gw2 release];
    [bW1 release]; [bW2 release]; [bZQ release]; [bHQ release]; [bTk release]; [bTl release];
    [bH1 release]; [bHG release]; [bE1 release]; [bEG release];
    [q release];
    free(w1); free(w2); free(zf); free(hf); free(zq); free(hq);
}

#ifdef GPU_NC_HAS_MIXED_QUANTS
static void test_gpu_nc_mixed_dispatch(void) {
    gpu_nc *g = gpu_nc_open();
    CHECK(g != NULL, "gpu_nc_open failed with GPU_NC_HAS_MIXED_QUANTS");
    if (!g) return;
    const bool fok = gpu_nc_fast_ok(g);

    uint32_t rng = 0x771199AAu;
    const int n_in = 512, n_out = 68, T_max = 12;
    float *X = malloc(sizeof(float) * (size_t)T_max * (size_t)n_in);
    float *Y = malloc(sizeof(float) * (size_t)T_max * (size_t)n_out);
    float *ref = malloc(sizeof(float) * (size_t)T_max * (size_t)n_out);
    float *l1 = malloc(sizeof(float) * (size_t)T_max * (size_t)n_out);
    for (int i = 0; i < T_max * n_in; i++) X[i] = ((float)((int)(xorshift32(&rng) % 201u) - 100)) * 0.03125f;

    uint64_t dX = 0, dY = 0;
    CHECK(gpu_nc_alloc(g, &dX, sizeof(float) * (size_t)T_max * (size_t)n_in), "alloc dX");
    CHECK(gpu_nc_alloc(g, &dY, sizeof(float) * (size_t)T_max * (size_t)n_out), "alloc dY");
    CHECK(gpu_nc_htod(g, dX, X, sizeof(float) * (size_t)T_max * (size_t)n_in), "htod dX");

    const struct { int tp, ref_kid, gv_kid, gm_kid; } kq[3] = {
        { T_Q4_K, GPU_NC_K_MV_Q4K, GPU_NC_K_GEMV_Q4K_FAST, GPU_NC_K_GEMM_Q4K_FAST },
        { T_Q5_K, GPU_NC_K_MV_Q5K, GPU_NC_K_GEMV_Q5K_FAST, GPU_NC_K_GEMM_Q5K_FAST },
        { T_Q6_K, GPU_NC_K_MV_Q6K, GPU_NC_K_GEMV_Q6K_FAST, GPU_NC_K_GEMM_Q6K_FAST },
    };
    for (int ci = 0; ci < 3; ci++) {
        size_t rb = ggml_row_size(kq[ci].tp, n_in), wb = rb * (size_t)n_out;
        uint8_t *W = malloc(wb);
        fill_kquant_blocks(kq[ci].tp, W, n_out * (n_in / 256), &rng);
        float *deq = malloc(sizeof(float) * (size_t)n_in);
        for (int r = 0; r < n_out; r++) {
            dequant_row(kq[ci].tp, W + (size_t)r * rb, deq, n_in);
            for (int t = 0; t < T_max; t++) {
                const float *xt = X + (size_t)t * (size_t)n_in;
                float acc[8] = {0}, asum = 0.0f;
                for (int b = 0; b < (n_in >> 5); b++) {
                    float s = 0.0f;
                    for (int j = 0; j < 32; j++) {
                        float p = deq[b * 32 + j] * xt[b * 32 + j];
                        s = s + p;
                        asum += fabsf(p);
                    }
                    acc[b & 7] = acc[b & 7] + s;
                }
                ref[(size_t)t * (size_t)n_out + (size_t)r] = nc_reduce8_ref(acc);
                l1[(size_t)t * (size_t)n_out + (size_t)r]  = asum;
            }
        }
        free(deq);
        uint64_t dW = 0;
        CHECK(gpu_nc_alloc(g, &dW, wb) && gpu_nc_htod(g, dW, W, wb), "upload dW");

        int T = T_max, ni = n_in, no = n_out;
        void *args[] = { &dW, &dX, &dY, &ni, &no, &T };
        CHECK(gpu_nc_memset_zero(g, dY, sizeof(float) * (size_t)T * (size_t)no), "zero dY");
        CHECK(gpu_nc_launch(g, kq[ci].ref_kid, (unsigned)((no + 31) / 32), (unsigned)((T + 7) / 8), 1,
                            256, 1, 1, 0, 0, args), "launch ref kquant %d", ci);
        CHECK(gpu_nc_dtoh(g, Y, dY, sizeof(float) * (size_t)T * (size_t)no), "dtoh ref Y");
        CHECK(memcmp(Y, ref, sizeof(float) * (size_t)T * (size_t)no) == 0,
              "gpu_nc_launch ref %s not 0-ULP", ggml_type_name(kq[ci].tp));

        if (fok) {
            int T4 = 4;
            void *a4[] = { &dW, &dX, &dY, &ni, &no, &T4 };
            CHECK(gpu_nc_memset_zero(g, dY, sizeof(float) * (size_t)T * (size_t)no), "zero dY");
            CHECK(gpu_nc_launch(g, kq[ci].gv_kid, (unsigned)((no + 7) / 8), 1, 1, 256, 1, 1, 0, 0, a4),
                  "launch fast gemv %d", ci);
            CHECK(gpu_nc_dtoh(g, Y, dY, sizeof(float) * (size_t)T4 * (size_t)no), "dtoh fast gemv Y");
            for (int i = 0; i < T4 * no; i++)
                CHECK(fabsf(Y[i] - ref[i]) <= 1e-3f + 2e-3f * fabsf(ref[i]), "fast gemv diff %d", ci);

            // Also verify T=12 passed to GEMV_Q*K_FAST auto-upgrades to GEMM_Q*K_FAST without truncating at 8
            CHECK(gpu_nc_memset_zero(g, dY, sizeof(float) * (size_t)T * (size_t)no), "zero dY");
            CHECK(gpu_nc_launch(g, kq[ci].gv_kid, (unsigned)((no + 7) / 8), 1, 1, 256, 1, 1, 0, 0, args),
                  "launch fast gemv->gemm upgrade %d", ci);
            CHECK(gpu_nc_dtoh(g, Y, dY, sizeof(float) * (size_t)T * (size_t)no), "dtoh upgraded Y");
            for (int i = 0; i < T * no; i++)
                CHECK(fabsf(Y[i] - ref[i]) <= 1e-4f + 1.5e-3f * l1[i], "upgraded gemm diff %d", ci);
        }
        gpu_nc_free_ptr(g, dW);
        free(W);
    }

    // IQ3_XXS and IQ3_S via gpu_nc_launch (0-ULP ref, fast GEMV, and TC + T<32 MOE_TILE_DEV redirect)
    const int lat = 256, n_ff = 256, T_e = 2, K_u = 2, n_tasks = 4, n_tiles = 1;
    test_nc_q8_block zq[4 * 8], hq[4 * 8];
    memset(zq, 0, sizeof zq); memset(hq, 0, sizeof hq);
    for (int i = 0; i < T_e * (lat / 32); i++) { zq[i].d = 0.125f; for (int j = 0; j < 32; j++) zq[i].qs[j] = (int8_t)((j & 7) - 3); }
    for (int i = 0; i < n_tasks * (n_ff / 32); i++) { hq[i].d = 0.125f; for (int j = 0; j < 32; j++) hq[i].qs[j] = (int8_t)((j & 7) - 2); }
    int16_t slots_arr[4] = { 0, 1, 0, 1 };
    test_nc_task tasks[4] = { {0,0,0,0}, {0,1,1,0}, {1,0,0,0}, {1,1,1,0} };
    test_nc_tile tiles[2] = { {0,0,2,0}, {1,2,2,0} };
    test_nc_task tasks_sorted[4] = { {0,0,0,0}, {1,0,0,0}, {0,1,1,0}, {1,1,1,0} };
    uint64_t dZQ = 0, dHQ = 0, dTk = 0, dTkS = 0, dTl = 0, dSl = 0, dH = 0, dE = 0;
    gpu_nc_alloc(g, &dZQ, sizeof zq); gpu_nc_htod(g, dZQ, zq, sizeof zq);
    gpu_nc_alloc(g, &dHQ, sizeof hq); gpu_nc_htod(g, dHQ, hq, sizeof hq);
    gpu_nc_alloc(g, &dTk, sizeof tasks); gpu_nc_htod(g, dTk, tasks, sizeof tasks);
    gpu_nc_alloc(g, &dTkS, sizeof tasks_sorted); gpu_nc_htod(g, dTkS, tasks_sorted, sizeof tasks_sorted);
    gpu_nc_alloc(g, &dTl, sizeof tiles); gpu_nc_htod(g, dTl, tiles, sizeof tiles);
    gpu_nc_alloc(g, &dSl, sizeof slots_arr); gpu_nc_htod(g, dSl, slots_arr, sizeof slots_arr);
    gpu_nc_alloc(g, &dH, 64u * (size_t)n_ff * 4u);
    gpu_nc_alloc(g, &dE, 64u * (size_t)K_u * (size_t)lat * 4u);

    const struct { int tp, rw1, rw2, fw1, fw2, tw1, tw2; } iq[2] = {
        { T_IQ3_XXS, GPU_NC_K_IQ3XXS_W1, GPU_NC_K_IQ3XXS_W2,
          GPU_NC_K_IQ3XXS_W1_FAST, GPU_NC_K_IQ3XXS_W2_FAST,
          GPU_NC_K_IQ3XXS_TC_W1, GPU_NC_K_IQ3XXS_TC_W2 },
        { T_IQ3_S, GPU_NC_K_IQ3S_W1, GPU_NC_K_IQ3S_W2,
          GPU_NC_K_IQ3S_W1_FAST, GPU_NC_K_IQ3S_W2_FAST,
          GPU_NC_K_IQ3S_TC_W1, GPU_NC_K_IQ3S_TC_W2 },
    };
    for (int ci = 0; ci < 2; ci++) {
        size_t rb = ggml_row_size(iq[ci].tp, 256), wb = 2u * (size_t)n_ff * rb;
        uint8_t *w1 = malloc(wb), *w2 = malloc(wb);
        fill_iq3_blocks(iq[ci].tp, w1, 2 * n_ff, &rng);
        fill_iq3_blocks(iq[ci].tp, w2, 2 * lat, &rng);
        float ref_h[4 * 256], ref_e[4 * 256], got_h[4 * 256], got_e[4 * 256];
        cpu_iq3_expert_ref(iq[ci].tp, w1, zq, tasks, ref_h, lat, n_ff, K_u, n_tasks, true);
        cpu_iq3_expert_ref(iq[ci].tp, w2, hq, tasks, ref_e, n_ff, lat, K_u, n_tasks, false);

        uint64_t dW1 = 0, dW2 = 0;
        gpu_nc_alloc(g, &dW1, wb); gpu_nc_htod(g, dW1, w1, wb);
        gpu_nc_alloc(g, &dW2, wb); gpu_nc_htod(g, dW2, w2, wb);

        int l_i = lat, f_i = n_ff, ku_i = K_u, nt_i = n_tasks, ntl_i = 2, te_i = T_e, nhot = 2;
        void *aw1[] = { &dW1, &dZQ, &dTk, &dH, &l_i, &f_i, &nt_i };
        void *aw2[] = { &dW2, &dHQ, &dTk, &dE, &f_i, &l_i, &ku_i, &nt_i };
        CHECK(gpu_nc_launch(g, iq[ci].rw1, (unsigned)(n_ff / 32), (unsigned)nt_i, 1, 256, 1, 1, 0, 0, aw1), "rw1");
        CHECK(gpu_nc_launch(g, iq[ci].rw2, (unsigned)(lat / 32), (unsigned)nt_i, 1, 256, 1, 1, 0, 0, aw2), "rw2");
        gpu_nc_dtoh(g, got_h, dH, sizeof ref_h);
        gpu_nc_dtoh(g, got_e, dE, sizeof ref_e);
        CHECK(memcmp(got_h, ref_h, sizeof ref_h) == 0, "gpu_nc_launch rw1 0-ULP %d", ci);
        CHECK(memcmp(got_e, ref_e, sizeof ref_e) == 0, "gpu_nc_launch rw2 0-ULP %d", ci);

        if (fok) {
            // Direct TC (no prior MOE_TILE_DEV)
            float ref_hs[4 * 256], ref_es[4 * 256];
            cpu_iq3_expert_ref(iq[ci].tp, w1, zq, tasks_sorted, ref_hs, lat, n_ff, K_u, n_tasks, true);
            cpu_iq3_expert_ref(iq[ci].tp, w2, hq, tasks_sorted, ref_es, n_ff, lat, K_u, n_tasks, false);
            void *at1[] = { &dW1, &dZQ, &dTkS, &dTl, &dH, &l_i, &f_i, &ntl_i };
            void *at2[] = { &dW2, &dHQ, &dTkS, &dTl, &dE, &f_i, &l_i, &ku_i, &ntl_i };
            CHECK(gpu_nc_launch(g, iq[ci].tw1, (unsigned)(n_ff / 64), (unsigned)ntl_i, 1, 128, 1, 1, 0, 0, at1), "tw1");
            CHECK(gpu_nc_launch(g, iq[ci].tw2, (unsigned)(lat / 64), (unsigned)ntl_i, 1, 128, 1, 1, 0, 0, at2), "tw2");
            gpu_nc_dtoh(g, got_h, dH, sizeof ref_hs);
            gpu_nc_dtoh(g, got_e, dE, sizeof ref_es);
            for (int i = 0; i < 4 * 256; i++) {
                CHECK(fabsf(got_h[i] - ref_hs[i]) <= 1e-4f + 1e-5f * fabsf(ref_hs[i]), "tc w1 %d", ci);
                CHECK(fabsf(got_e[i] - ref_es[i]) <= 1e-4f + 1e-5f * fabsf(ref_es[i]), "tc w2 %d", ci);
            }

            // T < 32 MOE_TILE_DEV -> TC_W1/W2 redirect to W1_FAST/W2_FAST
            int mt_i = 4;
            void *amtd[] = { &dSl, &dTk, &dTl, &nhot, &ku_i, &te_i, &mt_i };
            void *ar1[]  = { &dW1, &dZQ, &dTk, &dTl, &dH, &l_i, &f_i, &mt_i };
            void *ar2[]  = { &dW2, &dHQ, &dTk, &dTl, &dE, &f_i, &l_i, &ku_i, &mt_i };
            CHECK(gpu_nc_launch(g, GPU_NC_K_MOE_TILE_DEV, 1, 1, 1, 256, 1, 1, 0, 0, amtd), "moe_tile_dev");
            CHECK(gpu_nc_launch(g, iq[ci].tw1, (unsigned)(n_ff / 64), (unsigned)mt_i, 1, 128, 1, 1, 0, 0, ar1), "redir tw1");
            CHECK(gpu_nc_launch(g, iq[ci].tw2, (unsigned)(lat / 64), (unsigned)mt_i, 1, 128, 1, 1, 0, 0, ar2), "redir tw2");
            gpu_nc_dtoh(g, got_h, dH, sizeof ref_h);
            gpu_nc_dtoh(g, got_e, dE, sizeof ref_e);
            for (int i = 0; i < 4 * 256; i++) {
                CHECK(fabsf(got_h[i] - ref_h[i]) <= 1e-4f + 1e-5f * fabsf(ref_h[i]), "redir w1 %d", ci);
                CHECK(fabsf(got_e[i] - ref_e[i]) <= 1e-4f + 1e-5f * fabsf(ref_e[i]), "redir w2 %d", ci);
            }
        }
        gpu_nc_free_ptr(g, dW1);
        gpu_nc_free_ptr(g, dW2);
        free(w1); free(w2);
    }
    (void)n_tiles;
    gpu_nc_free_ptr(g, dZQ); gpu_nc_free_ptr(g, dHQ); gpu_nc_free_ptr(g, dTk);
    gpu_nc_free_ptr(g, dTkS); gpu_nc_free_ptr(g, dTl); gpu_nc_free_ptr(g, dSl);
    gpu_nc_free_ptr(g, dH); gpu_nc_free_ptr(g, dE);
    gpu_nc_free_ptr(g, dX); gpu_nc_free_ptr(g, dY);
    gpu_nc_close(g);
    CHECK(gpu_nc_live_bytes() == 0, "gpu_nc_live_bytes leaked: %lld", gpu_nc_live_bytes());
    free(X); free(Y); free(ref); free(l1);
}
#endif

#endif // RUNNER_GPU_METAL

int main(void) {
    test_stdout_by_line();
#ifndef RUNNER_GPU_METAL
    printf("test-nemochonk-metal-mixed: skipped (not a Metal build)\n");
    return 0;
#else
    @autoreleasepool {
        f16_init();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("test-nemochonk-metal-mixed: skipped (no Metal device)\n");
            return 0;
        }
        char why[1024] = "";
        id<MTLLibrary> nc_lib = nc_library(dev, why, sizeof why);
        CHECK(nc_lib != nil, "nc_library failed: %s", why);
        id<MTLLibrary> mpp_lib = metal_device_supports_mpp(dev) ? mpp_library(dev, why, sizeof why) : nil;
        if (metal_device_supports_mpp(dev)) CHECK(mpp_lib != nil, "mpp_library failed: %s", why);

        if (nc_lib) {
            test_kquant_embeddings();
            test_kquant_matvecs_and_gemms(dev, nc_lib, mpp_lib);
            test_iq3_experts(dev, nc_lib, mpp_lib);
            test_q8_t1_t4_and_mxfp4_grp(dev, mpp_lib);
#ifdef GPU_NC_HAS_MIXED_QUANTS
            test_gpu_nc_mixed_dispatch();
#endif
        }

        [mpp_lib release];
        [nc_lib release];
        [dev release];
    }
    if (g_fail) {
        fprintf(stderr, "test-nemochonk-metal-mixed: %d failures\n", g_fail);
        return 1;
    }
    printf("test-nemochonk-metal-mixed: ok (Q4_K/Q5_K/Q6_K embed+matvec+GEMM and IQ3_XXS/IQ3_S experts == CPU 0-ULP + TensorOps)\n");
    return 0;
#endif
}
