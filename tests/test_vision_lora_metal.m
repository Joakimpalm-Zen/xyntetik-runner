// Apple Silicon Metal 4 & Metal 3 Vision LoRA & --train-gpu Test Suite
// Verifies across BOTH Metal 4 mpp::tensor_ops and Metal 3 simdgroup paths:
// 1. gpu_vision_linear_fwd and gpu_vision_linear_bwd_x parity across F32, F16,
//    and BF16 weights (with and without bias, aligned and unaligned N in
//    {1, 17, 64, 257, 1024}), LoRA delta isolation, and invalid-arg refusals.
// 2. Synthetic all-4-family Vision LoRA serving (INKLING2V, QWEN3VL, PIXTRAL,
//    MUSE15) with rank-8/rank-16 adapters on every ViT block slot (v.blk.*) and
//    projector/merger slot (mm.*), including Inkling 2 LayerScale (ls1/ls2),
//    --lora-scale 0 and B==0 0-byte identity, lora_epoch hot-swap, and 12
//    init/encode/swap/clear/free cycles with zero Metal memory growth.
// 3. When RUNNER_VISION_MMPROJ_DIR (or argv[1]) points to the 4 real
//    mmproj-*.gguf towers, verifies 0-byte identity (--lora-scale 0 and B==0),
//    full rank-8 ViT+Projector LoRA parity (cos >= 0.999999) against an
//    independent CPU float32 reference, lora_epoch hot-swap + clear, and real
//    F16/BF16 gpu_vision_linear_fwd / gpu_vision_linear_bwd_x parity.

#pragma STDC FP_CONTRACT OFF

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "vision.h"
#include "test_stdout.h"
#include "compat.h"
#include "fp16.h"
#include "gguf.h"
#include "npy.h"
#include "quants.h"
#include "kernels_metal_vision.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef RUNNER_VISION_HAS_LORA
bool gpu_vision_linear_fwd(gpu_vision_ctx *vc, const runner_vision_model *vm,
                           const gguf_tensor *W, const gguf_tensor *B,
                           const float *X, int N, int K, int O, float *Y);
bool gpu_vision_linear_bwd_x(gpu_vision_ctx *vc, const runner_vision_model *vm,
                             const gguf_tensor *W,
                             const float *dY, int N, int K, int O, float *dX);
#endif

static int g_pass = 0;
static int g_fail = 0;

static void check_cond(bool ok, const char *msg) {
    if (ok) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static uint32_t rng_u32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rng_f32(uint32_t *st, float scale) {
    return ((float)(rng_u32(st) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

static void fill_bf16_raw(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u = 0;
        memcpy(&u, &src[i], sizeof(u));
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        dst[i] = (uint16_t)(u >> 16);
    }
}

typedef struct {
    gguf_tensor t;
    void       *raw;
    float      *deq;
} synth_tensor;

static void synth_free(synth_tensor *st) {
    free(st->raw);
    free(st->deq);
    memset(st, 0, sizeof(*st));
}

static void synth_vec(synth_tensor *st, uint32_t n, uint32_t *rng, float scale, float bias) {
    memset(st, 0, sizeof(*st));
    float *f = (float *)malloc((size_t)n * sizeof(float));
    float *d = (float *)malloc((size_t)n * sizeof(float));
    for (uint32_t i = 0; i < n; i++) {
        f[i] = bias + rng_f32(rng, scale);
        d[i] = f[i];
    }
    st->raw       = f;
    st->deq       = d;
    st->t.type    = T_F32;
    st->t.n_dims  = 1;
    st->t.ne[0]   = n;
    st->t.ne[1]   = 1;
    st->t.ne[2]   = 1;
    st->t.ne[3]   = 1;
    st->t.data    = f;
    st->t.nbytes  = (size_t)n * sizeof(float);
}

static void synth_mat(synth_tensor *st, int ggml_type, uint32_t n_in, uint32_t n_out,
                      uint32_t *rng, float scale) {
    memset(st, 0, sizeof(*st));
    size_t total = (size_t)n_in * (size_t)n_out;
    size_t row_bytes = ggml_row_size(ggml_type, (int64_t)n_in);
    st->raw = calloc(n_out, row_bytes);

    if (ggml_type == T_F32) {
        float *f = (float *)st->raw;
        for (size_t i = 0; i < total; i++) f[i] = rng_f32(rng, scale);
    } else if (ggml_type == T_F16) {
        uint16_t *h = (uint16_t *)st->raw;
        for (size_t i = 0; i < total; i++) h[i] = f32_to_f16(rng_f32(rng, scale));
    } else if (ggml_type == T_BF16) {
        float *tmp = (float *)malloc(total * sizeof(float));
        for (size_t i = 0; i < total; i++) tmp[i] = rng_f32(rng, scale);
        fill_bf16_raw(tmp, (uint16_t *)st->raw, total);
        free(tmp);
    }

    st->deq = (float *)malloc(total * sizeof(float));
    for (uint32_t r = 0; r < n_out; r++) {
        dequant_row(ggml_type, (const uint8_t *)st->raw + (size_t)r * row_bytes,
                    st->deq + (size_t)r * n_in, (int)n_in);
    }

    st->t.type   = (uint32_t)ggml_type;
    st->t.n_dims = 2;
    st->t.ne[0]  = n_in;
    st->t.ne[1]  = n_out;
    st->t.ne[2]  = 1;
    st->t.ne[3]  = 1;
    st->t.data   = st->raw;
    st->t.nbytes = row_bytes * (size_t)n_out;
}

static double compare_f32(const float *got, const float *ref, size_t n,
                          double *out_max_abs, double *out_max_rel) {
    double dot = 0.0, ng = 0.0, nr = 0.0, mx_a = 0.0, mx_r = 0.0;
    double rms_ref = 0.0;
    for (size_t i = 0; i < n; i++) rms_ref += (double)ref[i] * (double)ref[i];
    rms_ref = (n > 0) ? sqrt(rms_ref / (double)n) : 1.0;
    double denom_floor = (rms_ref * 1e-2 > 1e-4) ? (rms_ref * 1e-2) : 1e-4;

    for (size_t i = 0; i < n; i++) {
        double g = (double)got[i];
        double r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *out_max_abs = INFINITY;
            *out_max_rel = INFINITY;
            return 0.0;
        }
        double d = fabs(g - r);
        double rel = d / (fabs(r) > denom_floor ? fabs(r) : denom_floor);
        if (d > mx_a) mx_a = d;
        if (rel > mx_r) mx_r = rel;
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
    }
    *out_max_abs = mx_a;
    *out_max_rel = mx_r;
    if (ng == 0.0 && nr == 0.0) return 1.0;
    if (ng == 0.0 || nr == 0.0) return 0.0;
    return dot / (sqrt(ng) * sqrt(nr));
}

// Self-contained GCD-parallel F32 GEMM helpers (no -framework Accelerate needed):
// gemm_nt: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
static void gemm_f32_nt(int M, int N, int K, float alpha,
                        const float *A, int lda, const float *B, int ldb,
                        float beta, float *C, int ldc) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)M, q, ^(size_t m) {
        const float *ar = A + m * (size_t)lda;
        float *cr = C + m * (size_t)ldc;
        for (int n = 0; n < N; n++) {
            const float *br = B + (size_t)n * (size_t)ldb;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int k = 0;
            for (; k + 3 < K; k += 4) {
                s0 += (double)ar[k]     * (double)br[k];
                s1 += (double)ar[k + 1] * (double)br[k + 1];
                s2 += (double)ar[k + 2] * (double)br[k + 2];
                s3 += (double)ar[k + 3] * (double)br[k + 3];
            }
            double sum = (s0 + s1) + (s2 + s3);
            for (; k < K; k++) sum += (double)ar[k] * (double)br[k];
            float v = (float)(sum * (double)alpha);
            cr[n] = (beta == 0.0f) ? v : (v + beta * cr[n]);
        }
    });
}

// gemm_nn: C[M, N] = A[M, K] @ B[K, N]
static void gemm_f32_nn(int M, int N, int K,
                        const float *A, int lda, const float *B, int ldb,
                        float *C, int ldc) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)M, q, ^(size_t m) {
        const float *ar = A + m * (size_t)lda;
        double *acc = (double *)calloc((size_t)N, sizeof(double));
        for (int k = 0; k < K; k++) {
            double a = (double)ar[k];
            const float *br = B + (size_t)k * (size_t)ldb;
            for (int n = 0; n < N; n++) acc[n] += a * (double)br[n];
        }
        float *cr = C + m * (size_t)ldc;
        for (int n = 0; n < N; n++) cr[n] = (float)acc[n];
        free(acc);
    });
}

// CPU reference: Y[N, O] = X[N, K] @ W[O, K]^T + (B ? B : 0)
static void cpu_ref_linear_fwd(const float *W_deq, const float *B_deq,
                               const float *X, int N, int K, int O, float *Y) {
    gemm_f32_nt(N, O, K, 1.0f, X, K, W_deq, K, 0.0f, Y, O);
    if (B_deq) {
        for (int n = 0; n < N; n++) {
            float *yr = Y + (size_t)n * O;
            for (int o = 0; o < O; o++) yr[o] += B_deq[o];
        }
    }
}

// CPU reference: dX[N, K] = dY[N, O] @ W[O, K]
static void cpu_ref_linear_bwd_x(const float *W_deq,
                                 const float *dY, int N, int K, int O, float *dX) {
    gemm_f32_nn(N, K, O, dY, O, W_deq, K, dX, K);
}

#ifdef RUNNER_VISION_HAS_LORA
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static float *deq_tensor_2d(const gguf_tensor *t, int *out_k, int *out_o) {
    if (!t || !t->data || t->n_dims < 2) return NULL;
    size_t total = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) total *= (size_t)t->ne[i];
    int n_out = (int)t->ne[t->n_dims - 1];
    int n_in  = (int)(total / (size_t)n_out);
    float *dst = (float *)malloc(total * sizeof(float));
    if (!dst) return NULL;
    size_t rb = t->nbytes / (size_t)n_out;
    for (int r = 0; r < n_out; r++) {
        dequant_row((int)t->type, (const uint8_t *)t->data + (size_t)r * rb,
                    dst + (size_t)r * n_in, n_in);
    }
    if (out_k) *out_k = n_in;
    if (out_o) *out_o = n_out;
    return dst;
}

static float *deq_tensor_1d(const gguf_tensor *t) {
    if (!t || !t->data) return NULL;
    size_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) n *= (size_t)t->ne[i];
    float *dst = (float *)malloc(n * sizeof(float));
    if (!dst) return NULL;
    dequant_row((int)t->type, t->data, dst, (int)n);
    return dst;
}
static void test_lora_free(runner_vision_model *vm) {
    if (!vm || !vm->lora) return;
    runner_vision_lora *vl = vm->lora;
    for (int i = 0; i < vl->n_sites; i++) {
        free(vl->sites[i].a);
        free(vl->sites[i].b);
    }
    free(vl);
    vm->lora = NULL;
    vm->lora_epoch++;
}

static void test_lora_add_site(runner_vision_lora *vl, const gguf_tensor *base,
                               const char *name, bool is_proj, int rank,
                               float alpha, float user_scale, uint32_t *rng,
                               float a_mag, float b_mag) {
    if (!vl || !base || vl->n_sites >= RUNNER_VISION_MAX_LORA_SITES) return;
    runner_vision_lora_w *sw = &vl->sites[vl->n_sites++];
    memset(sw, 0, sizeof(*sw));
    int n_in  = (int)base->ne[0];
    int n_out = (int)base->ne[1];
    sw->base    = base;
    snprintf(sw->name, sizeof(sw->name), "%s", name);
    sw->is_proj = is_proj;
    sw->n_in    = n_in;
    sw->n_out   = n_out;
    sw->r       = rank;
    sw->scale   = (rank > 0) ? (user_scale * (alpha / (float)rank)) : 0.0f;
    if (rank > 0) {
        size_t na = (size_t)rank * (size_t)n_in;
        size_t nb = (size_t)n_out * (size_t)rank;
        sw->a = (float *)malloc(na * sizeof(float));
        sw->b = (float *)malloc(nb * sizeof(float));
        for (size_t i = 0; i < na; i++) sw->a[i] = rng_f32(rng, a_mag);
        if (b_mag == 0.0f) {
            memset(sw->b, 0, nb * sizeof(float));
        } else {
            for (size_t i = 0; i < nb; i++) sw->b[i] = rng_f32(rng, b_mag);
        }
        vl->n_active++;
    }
}

// Populate synthetic LoRA across EVERY 2D linear site in vm (all v.blk.* + all mm.*)
static int test_lora_populate_all(runner_vision_model *vm, int rank, float alpha,
                                  float user_scale, uint32_t seed,
                                  float a_mag, float b_mag) {
    test_lora_free(vm);
    runner_vision_lora *vl = (runner_vision_lora *)calloc(1, sizeof(runner_vision_lora));
    vl->alpha      = alpha;
    vl->user_scale = user_scale;
    uint32_t rng   = seed ? seed : 1u;

    for (int l = 0; l < vm->n_layers; l++) {
        const runner_vision_block *b = &vm->blocks[l];
        char nm[96];
        #define ADD_BLK(ptr, sfx) do { \
            if (ptr) { \
                snprintf(nm, sizeof(nm), "v.blk.%d." sfx, l); \
                test_lora_add_site(vl, ptr, nm, false, rank, alpha, user_scale, &rng, a_mag, b_mag); \
            } \
        } while (0)
        ADD_BLK(b->attn_qkv_w, "attn_qkv.weight");
        ADD_BLK(b->attn_q_w,   "attn_q.weight");
        ADD_BLK(b->attn_k_w,   "attn_k.weight");
        ADD_BLK(b->attn_v_w,   "attn_v.weight");
        ADD_BLK(b->attn_out_w, "attn_out.weight");
        ADD_BLK(b->ffn_gate_w, "ffn_gate.weight");
        ADD_BLK(b->ffn_up_w,   "ffn_up.weight");
        ADD_BLK(b->ffn_down_w, "ffn_down.weight");
        #undef ADD_BLK
    }
    if (vm->mm_patch_merger_w)
        test_lora_add_site(vl, vm->mm_patch_merger_w, "mm.patch_merger.weight", true, rank, alpha, user_scale, &rng, a_mag, b_mag);
    if (vm->mm0_w)
        test_lora_add_site(vl, vm->mm0_w, "mm.0.weight", true, rank, alpha, user_scale, &rng, a_mag, b_mag);
    if (vm->mm1_w)
        test_lora_add_site(vl, vm->mm1_w, "mm.1.weight", true, rank, alpha, user_scale, &rng, a_mag, b_mag);
    if (vm->mm2_w)
        test_lora_add_site(vl, vm->mm2_w, "mm.2.weight", true, rank, alpha, user_scale, &rng, a_mag, b_mag);

    vm->lora = vl;
    vm->lora_epoch++;
    return vl->n_active;
}

static void test_lora_rescale(runner_vision_model *vm, float new_user_scale) {
    if (!vm || !vm->lora) return;
    runner_vision_lora *vl = vm->lora;
    vl->user_scale = new_user_scale;
    for (int i = 0; i < vl->n_sites; i++) {
        runner_vision_lora_w *sw = &vl->sites[i];
        if (sw->r > 0) sw->scale = new_user_scale * (vl->alpha / (float)sw->r);
    }
    vm->lora_epoch++;
}

// Independent Accelerate BLAS float32 Vision + LoRA reference encoder for all 4 families
static void cpu_ref_norm(const float *x, const gguf_tensor *wt, const gguf_tensor *bt,
                         float *y, int N, int C, bool is_rms, float eps) {
    float *w = deq_tensor_1d(wt);
    float *b = deq_tensor_1d(bt);
    for (int r = 0; r < N; r++) {
        const float *xr = x + (size_t)r * C;
        float *yr = y + (size_t)r * C;
        double mean = 0.0;
        if (!is_rms) {
            for (int c = 0; c < C; c++) mean += (double)xr[c];
            mean /= (double)C;
        }
        double s2 = 0.0;
        for (int c = 0; c < C; c++) {
            double df = (double)xr[c] - mean;
            s2 += df * df;
        }
        float inv = (float)(1.0 / sqrt(s2 / (double)C + (double)eps));
        float fmean = (float)mean;
        for (int c = 0; c < C; c++) {
            float v = (xr[c] - fmean) * inv;
            if (w) v *= w[c];
            if (b) v += b[c];
            yr[c] = v;
        }
    }
    free(w);
    free(b);
}

static void cpu_ref_linear_lora(const runner_vision_model *vm,
                                const gguf_tensor *wt, const gguf_tensor *bt,
                                const gguf_tensor *rst,
                                const float *X, int x_stride,
                                float *Y, int y_stride,
                                int N, bool accum) {
    int K = 0, O = 0;
    float *W = deq_tensor_2d(wt, &K, &O);
    float *B = deq_tensor_1d(bt);
    float *RS = deq_tensor_1d(rst);
    float *tmp = (float *)malloc((size_t)N * (size_t)O * sizeof(float));

    gemm_f32_nt(N, O, K, 1.0f, X, x_stride, W, K, 0.0f, tmp, O);
    if (B) {
        for (int n = 0; n < N; n++) {
            float *tr = tmp + (size_t)n * O;
            for (int o = 0; o < O; o++) tr[o] += B[o];
        }
    }

    const runner_vision_lora_w *lw = runner_vision_lora_find(vm, wt);
    if (lw && lw->r > 0 && lw->scale != 0.0f) {
        float *mid = (float *)malloc((size_t)N * (size_t)lw->r * sizeof(float));
        gemm_f32_nt(N, lw->r, K, 1.0f, X, x_stride, lw->a, K, 0.0f, mid, lw->r);
        gemm_f32_nt(N, O, lw->r, lw->scale, mid, lw->r, lw->b, lw->r, 1.0f, tmp, O);
        free(mid);
    }

    for (int n = 0; n < N; n++) {
        const float *tr = tmp + (size_t)n * O;
        float *yr = Y + (size_t)n * y_stride;
        for (int o = 0; o < O; o++) {
            float v = RS ? (tr[o] * RS[o]) : tr[o];
            yr[o] = accum ? (yr[o] + v) : v;
        }
    }

    free(tmp);
    free(RS);
    free(B);
    free(W);
}

static inline float ref_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

static inline float ref_gelu_tanh_f32(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * (x + 0.044715f * x * x * x)));
}

static inline float ref_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static void cpu_ref_encode_with_lora(const runner_vision_model *vm, const float *chw,
                                     int img_h, int img_w, float *out_emb) {
    const int ps = vm->patch_size;
    const int sm = vm->spatial_merge;
    const int gh = img_h / ps, gw = img_w / ps;
    const int mh = gh / sm,    mw = gw / sm;
    const int np = gh * gw;
    const int cls_n = vm->has_cls ? 1 : 0;
    const int nt = np + cls_n;
    const int n_merged = mh * mw;
    const int D = vm->n_embd, heads = vm->n_heads, hd = vm->head_dim, FF = vm->n_ff;
    const int pdim = 3 * ps * ps;
    const int merge_dim = sm * sm * D;
    const bool merge_ord = (vm->kind == RUNNER_VIS_INKLING2V || vm->kind == RUNNER_VIS_QWEN3VL);

    float *patches = (float *)malloc((size_t)np * (size_t)pdim * sizeof(float));
    int *py_arr = (int *)malloc((size_t)np * sizeof(int));
    int *px_arr = (int *)malloc((size_t)np * sizeof(int));
    for (int idx = 0; idx < np; idx++) {
        int py = 0, px = 0;
        if (merge_ord) {
            int blk = idx >> 2, sub = idx & 3;
            py = (blk / mw) * 2 + (sub >> 1);
            px = (blk % mw) * 2 + (sub & 1);
        } else {
            py = idx / gw;
            px = idx % gw;
        }
        py_arr[idx] = py;
        px_arr[idx] = px;
        float *dst = patches + (size_t)idx * pdim;
        int k = 0;
        for (int c = 0; c < 3; c++)
            for (int dy = 0; dy < ps; dy++)
                for (int dx = 0; dx < ps; dx++)
                    dst[k++] = chw[((size_t)c * img_h + (py * ps + dy)) * img_w + (px * ps + dx)];
    }

    float *h = (float *)calloc((size_t)nt * (size_t)D, sizeof(float));
    if (cls_n) {
        float *ce = deq_tensor_1d(vm->class_embd);
        float *cp = deq_tensor_1d(vm->class_pos_embd);
        for (int d = 0; d < D; d++) h[d] = ce[d] + (cp ? cp[d] : 0.0f);
        free(ce);
        free(cp);
    }

    {
        int pk = 0, po = 0;
        float *wp0 = deq_tensor_2d(vm->patch_embd_w, &pk, &po);
        if (vm->patch_embd_w1) {
            float *wp1 = deq_tensor_2d(vm->patch_embd_w1, NULL, NULL);
            for (size_t i = 0; i < (size_t)pk * (size_t)po; i++) wp0[i] += wp1[i];
            free(wp1);
        }
        float *bp = deq_tensor_1d(vm->patch_embd_b);
        cpu_ref_linear_fwd(wp0, bp, patches, np, pdim, D, h + (size_t)cls_n * D);
        free(bp);
        free(wp0);
    }

    int pos_side = 32;
    if (vm->pos_embd_w) {
        size_t n_pos = ((size_t)vm->pos_embd_w->ne[0] * (size_t)vm->pos_embd_w->ne[1]) / (size_t)D;
        pos_side = (int)(sqrt((double)n_pos) + 0.5);
        float *pe = deq_tensor_1d(vm->pos_embd_w);
        bool align_c  = (vm->kind == RUNNER_VIS_QWEN3VL);
        bool zero_pad = (vm->kind == RUNNER_VIS_MUSE15);
        for (int idx = 0; idx < np; idx++) {
            int py = py_arr[idx], px = px_arr[idx];
            float *hr = h + (size_t)(idx + cls_n) * D;
            if (gh == pos_side && gw == pos_side && !zero_pad) {
                const float *pr = pe + ((size_t)py * pos_side + px) * D;
                for (int d = 0; d < D; d++) hr[d] += pr[d];
            } else {
                float fy = (align_c && gh > 1)
                         ? ((float)py * (float)(pos_side - 1) / (float)(gh - 1))
                         : (((float)py + 0.5f) * (float)pos_side / (float)gh - 0.5f);
                float fx = (align_c && gw > 1)
                         ? ((float)px * (float)(pos_side - 1) / (float)(gw - 1))
                         : (((float)px + 0.5f) * (float)pos_side / (float)gw - 0.5f);
                float fl_y = floorf(fy), fl_x = floorf(fx);
                int ry0 = (int)fl_y, ry1 = ry0 + 1;
                int rx0 = (int)fl_x, rx1 = rx0 + 1;
                int y0 = ry0 < 0 ? 0 : (ry0 >= pos_side ? pos_side - 1 : ry0);
                int y1 = ry1 < 0 ? 0 : (ry1 >= pos_side ? pos_side - 1 : ry1);
                int x0 = rx0 < 0 ? 0 : (rx0 >= pos_side ? pos_side - 1 : rx0);
                int x1 = rx1 < 0 ? 0 : (rx1 >= pos_side ? pos_side - 1 : rx1);
                float wy1 = fy - fl_y, wy0 = 1.0f - wy1;
                float wx1 = fx - fl_x, wx0 = 1.0f - wx1;
                if (zero_pad) {
                    if (ry0 < 0 || ry0 >= pos_side) wy0 = 0.0f;
                    if (ry1 < 0 || ry1 >= pos_side) wy1 = 0.0f;
                    if (rx0 < 0 || rx0 >= pos_side) wx0 = 0.0f;
                    if (rx1 < 0 || rx1 >= pos_side) wx1 = 0.0f;
                }
                const float *p00 = pe + ((size_t)y0 * pos_side + x0) * D;
                const float *p01 = pe + ((size_t)y0 * pos_side + x1) * D;
                const float *p10 = pe + ((size_t)y1 * pos_side + x0) * D;
                const float *p11 = pe + ((size_t)y1 * pos_side + x1) * D;
                for (int d = 0; d < D; d++) {
                    hr[d] += wy0 * (wx0 * p00[d] + wx1 * p01[d]) +
                             wy1 * (wx0 * p10[d] + wx1 * p11[d]);
                }
            }
        }
        free(pe);
    }

    if (vm->pre_ln_w) {
        cpu_ref_norm(h, vm->pre_ln_w, vm->pre_ln_b, h, nt, D, vm->use_rms_norm, vm->ln_eps);
    }

    // Build 2D RoPE cos/sin/rmap and Muse-1.5 window seg_id
    const int half = hd / 2, qtr = hd / 4;
    const float theta = (vm->rope_theta > 0.0f) ? vm->rope_theta : 10000.0f;
    float *cos_t = (float *)calloc((size_t)nt * hd, sizeof(float));
    float *sin_t = (float *)calloc((size_t)nt * hd, sizeof(float));
    int   *rmap  = (int *)calloc((size_t)hd, sizeof(int));
    int   *seg   = (int *)calloc((size_t)nt, sizeof(int));
    int n_win_segs = 1;
    if (cls_n) {
        for (int d = 0; d < hd; d++) { cos_t[d] = 1.0f; sin_t[d] = 0.0f; }
    }
    if (vm->kind == RUNNER_VIS_QWEN3VL) {
        for (int d = 0; d < half; d++) { rmap[d] = -(d + half + 1); rmap[d + half] = +(d + 1); }
        for (int idx = 0; idx < np; idx++) {
            float *ct = cos_t + (size_t)idx * hd, *st = sin_t + (size_t)idx * hd;
            for (int k = 0; k < qtr; k++) {
                float freq = powf(theta, -(float)(2 * k) / (float)half);
                float ay = (float)py_arr[idx] * freq, ax = (float)px_arr[idx] * freq;
                ct[k] = ct[half + k] = cosf(ay);
                st[k] = st[half + k] = sinf(ay);
                ct[qtr + k] = ct[half + qtr + k] = cosf(ax);
                st[qtr + k] = st[half + qtr + k] = sinf(ax);
            }
        }
    } else {
        for (int k = 0; k < half; k++) { rmap[2 * k] = -(2 * k + 2); rmap[2 * k + 1] = +(2 * k + 1); }
        if (vm->kind == RUNNER_VIS_MUSE15) {
            int nwh = (gh + pos_side - 1) / pos_side;
            int nww = (gw + pos_side - 1) / pos_side;
            n_win_segs = nwh * nww;
            for (int idx = 0; idx < np; idx++)
                seg[idx] = (py_arr[idx] / pos_side) * nww + (px_arr[idx] / pos_side);
        }
        for (int idx = 0; idx < np; idx++) {
            float *ct = cos_t + (size_t)(idx + cls_n) * hd;
            float *st = sin_t + (size_t)(idx + cls_n) * hd;
            for (int k = 0; k < qtr; k++) {
                float a0 = 0.0f, a1 = 0.0f;
                if (vm->kind == RUNNER_VIS_KIMI_K3) {
                    float freq = powf(theta, -(float)(4 * k) / (float)hd);
                    float ax = (float)px_arr[idx] * freq;
                    float ay = (float)py_arr[idx] * freq;
                    ct[4 * k + 0] = ct[4 * k + 1] = cosf(ax);
                    st[4 * k + 0] = st[4 * k + 1] = sinf(ax);
                    ct[4 * k + 2] = ct[4 * k + 3] = cosf(ay);
                    st[4 * k + 2] = st[4 * k + 3] = sinf(ay);
                    continue;
                }
                if (vm->kind == RUNNER_VIS_PIXTRAL) {
                    float fh = powf(theta, -(float)(4 * k) / (float)hd);
                    float fw = powf(theta, -(float)(4 * k + 2) / (float)hd);
                    a0 = (float)py_arr[idx] * fh;
                    a1 = (float)px_arr[idx] * fw;
                } else {
                    float freq = powf(theta, -(float)(2 * k) / (float)half);
                    a0 = (float)(px_arr[idx] + 1) * freq;
                    a1 = (float)(py_arr[idx] + 1) * freq;
                }
                ct[2 * k] = ct[2 * k + 1] = cosf(a0);
                st[2 * k] = st[2 * k + 1] = sinf(a0);
                ct[half + 2 * k] = ct[half + 2 * k + 1] = cosf(a1);
                st[half + 2 * k] = st[half + 2 * k + 1] = sinf(a1);
            }
        }
    }

    const int QD  = vm->qkv_dim > 0 ? vm->qkv_dim : (heads * hd);
    float *u   = (float *)malloc((size_t)nt * D * sizeof(float));
    float *qkv = (float *)malloc((size_t)nt * 3 * QD * sizeof(float));
    float *q   = (float *)malloc((size_t)nt * QD * sizeof(float));
    float *k   = (float *)malloc((size_t)nt * QD * sizeof(float));
    float *v   = (float *)malloc((size_t)nt * QD * sizeof(float));
    float *ao  = (float *)malloc((size_t)nt * QD * sizeof(float));
    float *ff1 = (float *)malloc((size_t)nt * FF * sizeof(float));
    float *ff2 = (float *)malloc((size_t)nt * FF * sizeof(float));
    float *sc  = (float *)malloc((size_t)nt * sizeof(float));
    const float ascale = 1.0f / sqrtf((float)hd);

    for (int l = 0; l < vm->n_layers; l++) {
        const runner_vision_block *blk = &vm->blocks[l];
        bool use_seg = false;
        if (vm->kind == RUNNER_VIS_MUSE15 && n_win_segs > 1) {
            bool is_full = (((l + 1) % 4) == 0) || (l == vm->n_layers - 1);
            if (!is_full) use_seg = true;
        }
        cpu_ref_norm(h, blk->ln1_w, blk->ln1_b, u, nt, D, vm->use_rms_norm, vm->ln_eps);

        float *Qp = q, *Kp = k, *Vp = v;
        int q_stride = QD, kv_stride = QD, k_off = 0, v_off = 0;
        if (blk->attn_qkv_w) {
            cpu_ref_linear_lora(vm, blk->attn_qkv_w, blk->attn_qkv_b, NULL, u, D, qkv, 3 * QD, nt, false);
            Qp = Kp = Vp = qkv;
            q_stride = kv_stride = 3 * QD;
            k_off = QD;
            v_off = 2 * QD;
        } else {
            cpu_ref_linear_lora(vm, blk->attn_q_w, blk->attn_q_b, NULL, u, D, q, QD, nt, false);
            cpu_ref_linear_lora(vm, blk->attn_k_w, blk->attn_k_b, NULL, u, D, k, QD, nt, false);
            cpu_ref_linear_lora(vm, blk->attn_v_w, blk->attn_v_b, NULL, u, D, v, QD, nt, false);
        }

        // Apply 2D RoPE to Q and K
        float tmp_hd[128];
        for (int t = 0; t < nt; t++) {
            const float *ct = cos_t + (size_t)t * hd;
            const float *st = sin_t + (size_t)t * hd;
            for (int hh = 0; hh < heads; hh++) {
                float *qh = Qp + (size_t)t * q_stride + hh * hd;
                memcpy(tmp_hd, qh, (size_t)hd * sizeof(float));
                for (int d = 0; d < hd; d++) {
                    int rm = rmap[d];
                    if (rm > 0)      qh[d] = tmp_hd[d] * ct[d] + tmp_hd[rm - 1] * st[d];
                    else if (rm < 0) qh[d] = tmp_hd[d] * ct[d] - tmp_hd[(-rm) - 1] * st[d];
                }
                float *kh = Kp + (size_t)t * kv_stride + k_off + hh * hd;
                memcpy(tmp_hd, kh, (size_t)hd * sizeof(float));
                for (int d = 0; d < hd; d++) {
                    int rm = rmap[d];
                    if (rm > 0)      kh[d] = tmp_hd[d] * ct[d] + tmp_hd[rm - 1] * st[d];
                    else if (rm < 0) kh[d] = tmp_hd[d] * ct[d] - tmp_hd[(-rm) - 1] * st[d];
                }
            }
        }

        // Bidirectional / windowed attention
        for (int hh = 0; hh < heads; hh++) {
            for (int qi = 0; qi < nt; qi++) {
                const float *qh = Qp + (size_t)qi * q_stride + hh * hd;
                float mx = -INFINITY;
                for (int ki = 0; ki < nt; ki++) {
                    if (use_seg && seg[qi] != seg[ki]) { sc[ki] = -INFINITY; continue; }
                    const float *kh = Kp + (size_t)ki * kv_stride + k_off + hh * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
                    sc[ki] = dot * ascale;
                    if (sc[ki] > mx) mx = sc[ki];
                }
                double ssum = 0.0;
                for (int ki = 0; ki < nt; ki++) {
                    sc[ki] = (sc[ki] == -INFINITY) ? 0.0f : expf(sc[ki] - mx);
                    ssum += (double)sc[ki];
                }
                float inv_s = (ssum > 0.0) ? (float)(1.0 / ssum) : 0.0f;
                float *oh = ao + (size_t)qi * QD + hh * hd;
                memset(oh, 0, (size_t)hd * sizeof(float));
                for (int ki = 0; ki < nt; ki++) {
                    float p = sc[ki] * inv_s;
                    if (p == 0.0f) continue;
                    const float *vh = Vp + (size_t)ki * kv_stride + v_off + hh * hd;
                    for (int d = 0; d < hd; d++) oh[d] += p * vh[d];
                }
            }
        }

        cpu_ref_linear_lora(vm, blk->attn_out_w, blk->attn_out_b, blk->ls1_w, ao, QD, h, D, nt, true);
        cpu_ref_norm(h, blk->ln2_w, blk->ln2_b, u, nt, D, vm->use_rms_norm, vm->ln_eps);

        if (blk->ffn_gate_w) {
            cpu_ref_linear_lora(vm, blk->ffn_gate_w, blk->ffn_gate_b, NULL, u, D, ff1, FF, nt, false);
            cpu_ref_linear_lora(vm, blk->ffn_up_w,   blk->ffn_up_b,   NULL, u, D, ff2, FF, nt, false);
            for (size_t i = 0; i < (size_t)nt * FF; i++) ff1[i] = ref_silu_f32(ff1[i]) * ff2[i];
        } else {
            cpu_ref_linear_lora(vm, blk->ffn_up_w, blk->ffn_up_b, NULL, u, D, ff1, FF, nt, false);
            if (vm->kind == RUNNER_VIS_QWEN3VL || vm->kind == RUNNER_VIS_KIMI_K3) {
                for (size_t i = 0; i < (size_t)nt * FF; i++) ff1[i] = ref_gelu_tanh_f32(ff1[i]);
            } else {
                for (size_t i = 0; i < (size_t)nt * FF; i++) ff1[i] = ref_gelu_erf_f32(ff1[i]);
            }
        }
        cpu_ref_linear_lora(vm, blk->ffn_down_w, blk->ffn_down_b, blk->ls2_w, ff1, FF, h, D, nt, true);
    }

    // Spatial merger + projector
    if (vm->kind == RUNNER_VIS_INKLING2V) {
        int mm1_dim = (int)vm->mm1_w->ne[1];
        float *mm1 = (float *)malloc((size_t)n_merged * mm1_dim * sizeof(float));
        cpu_ref_linear_lora(vm, vm->mm1_w, vm->mm1_b, NULL, h + (size_t)cls_n * D, merge_dim, mm1, mm1_dim, n_merged, false);
        for (size_t i = 0; i < (size_t)n_merged * mm1_dim; i++) mm1[i] = ref_gelu_erf_f32(mm1[i]);
        cpu_ref_linear_lora(vm, vm->mm2_w, vm->mm2_b, NULL, mm1, mm1_dim, out_emb, vm->proj_dim, n_merged, false);
        free(mm1);
    } else if (vm->kind == RUNNER_VIS_QWEN3VL) {
        cpu_ref_norm(h, vm->post_ln_w, vm->post_ln_b, u, np, D, vm->use_rms_norm, vm->ln_eps);
        int mm0_dim = (int)vm->mm0_w->ne[1];
        float *mm0 = (float *)malloc((size_t)n_merged * mm0_dim * sizeof(float));
        cpu_ref_linear_lora(vm, vm->mm0_w, vm->mm0_b, NULL, u, merge_dim, mm0, mm0_dim, n_merged, false);
        for (size_t i = 0; i < (size_t)n_merged * mm0_dim; i++) mm0[i] = ref_gelu_erf_f32(mm0[i]);
        cpu_ref_linear_lora(vm, vm->mm2_w, vm->mm2_b, NULL, mm0, mm0_dim, out_emb, vm->proj_dim, n_merged, false);
        free(mm0);
    } else if (vm->kind == RUNNER_VIS_PIXTRAL) {
        cpu_ref_norm(h, vm->mm_input_norm_w, NULL, u, np, D, true, vm->ln_eps);
        float *merged = (float *)malloc((size_t)n_merged * merge_dim * sizeof(float));
        for (int ot = 0; ot < n_merged; ot++) {
            int my = ot / mw, mx_i = ot % mw;
            for (int d = 0; d < D; d++)
                for (int dy = 0; dy < sm; dy++)
                    for (int dx = 0; dx < sm; dx++) {
                        int sub = dy * sm + dx;
                        merged[(size_t)ot * merge_dim + d * (sm * sm) + sub] =
                            u[((size_t)(my * sm + dy) * gw + (mx_i * sm + dx)) * D + d];
                    }
        }
        int mm0_dim = (int)vm->mm_patch_merger_w->ne[1];
        int mm1_dim = (int)vm->mm1_w->ne[1];
        float *mm0 = (float *)malloc((size_t)n_merged * mm0_dim * sizeof(float));
        float *mm1 = (float *)malloc((size_t)n_merged * mm1_dim * sizeof(float));
        cpu_ref_linear_lora(vm, vm->mm_patch_merger_w, NULL, NULL, merged, merge_dim, mm0, mm0_dim, n_merged, false);
        cpu_ref_linear_lora(vm, vm->mm1_w, vm->mm1_b, NULL, mm0, mm0_dim, mm1, mm1_dim, n_merged, false);
        for (size_t i = 0; i < (size_t)n_merged * mm1_dim; i++) mm1[i] = ref_gelu_tanh_f32(mm1[i]);
        cpu_ref_linear_lora(vm, vm->mm2_w, vm->mm2_b, NULL, mm1, mm1_dim, out_emb, vm->proj_dim, n_merged, false);
        free(mm1);
        free(mm0);
        free(merged);
    } else if (vm->kind == RUNNER_VIS_MUSE15) {
        cpu_ref_norm(h, vm->post_ln_w, vm->post_ln_b, u, np, D, vm->use_rms_norm, vm->ln_eps);
        float *merged = (float *)malloc((size_t)n_merged * merge_dim * sizeof(float));
        for (int ot = 0; ot < n_merged; ot++) {
            int my = ot / mw, mx_i = ot % mw;
            for (int d = 0; d < D; d++)
                for (int dy = 0; dy < sm; dy++)
                    for (int dx = 0; dx < sm; dx++) {
                        int sub = dy * sm + dx;
                        merged[(size_t)ot * merge_dim + d * (sm * sm) + sub] =
                            u[((size_t)(my * sm + dy) * gw + (mx_i * sm + dx)) * D + d];
                    }
        }
        int mm0_dim = (int)vm->mm0_w->ne[1];
        int mm1_dim = (int)vm->mm1_w->ne[1];
        float *mm0 = (float *)malloc((size_t)n_merged * mm0_dim * sizeof(float));
        float *mm1 = (float *)malloc((size_t)n_merged * mm1_dim * sizeof(float));
        cpu_ref_linear_lora(vm, vm->mm0_w, vm->mm0_b, NULL, merged, merge_dim, mm0, mm0_dim, n_merged, false);
        for (size_t i = 0; i < (size_t)n_merged * mm0_dim; i++) mm0[i] = ref_gelu_erf_f32(mm0[i]);
        cpu_ref_linear_lora(vm, vm->mm1_w, vm->mm1_b, NULL, mm0, mm0_dim, mm1, mm1_dim, n_merged, false);
        for (size_t i = 0; i < (size_t)n_merged * mm1_dim; i++) mm1[i] = ref_gelu_erf_f32(mm1[i]);
        cpu_ref_linear_lora(vm, vm->mm2_w, vm->mm2_b, NULL, mm1, mm1_dim, out_emb, vm->proj_dim, n_merged, false);
        cpu_ref_norm(out_emb, NULL, NULL, out_emb, n_merged, vm->proj_dim, true, 1e-5f);
        free(mm1);
        free(mm0);
        free(merged);
    } else if (vm->kind == RUNNER_VIS_KIMI_K3) {
        cpu_ref_norm(h, vm->post_ln_w, vm->post_ln_b, u, np, D, vm->use_rms_norm, vm->ln_eps);
        float *merged = (float *)malloc((size_t)n_merged * merge_dim * sizeof(float));
        for (int ot = 0; ot < n_merged; ot++) {
            int my = ot / mw, mx_i = ot % mw;
            for (int dy = 0; dy < sm; dy++)
                for (int dx = 0; dx < sm; dx++) {
                    int sub = dy * sm + dx;
                    memcpy(merged + (size_t)ot * merge_dim + (size_t)sub * D,
                           u + ((size_t)(my * sm + dy) * gw + (mx_i * sm + dx)) * D,
                           (size_t)D * sizeof(float));
                }
        }
        int mm0_dim = (int)vm->mm0_w->ne[1];
        float *mm0 = (float *)malloc((size_t)n_merged * mm0_dim * sizeof(float));
        cpu_ref_linear_lora(vm, vm->mm0_w, vm->mm0_b, NULL, merged, merge_dim, mm0, mm0_dim, n_merged, false);
        for (size_t i = 0; i < (size_t)n_merged * mm0_dim; i++) mm0[i] = ref_gelu_erf_f32(mm0[i]);
        cpu_ref_linear_lora(vm, vm->mm2_w, vm->mm2_b, NULL, mm0, mm0_dim, out_emb, vm->proj_dim, n_merged, false);
        float peps = vm->proj_ln_eps > 0.0f ? vm->proj_ln_eps : 1e-5f;
        cpu_ref_norm(out_emb, vm->mm_post_norm_w, NULL, out_emb, n_merged, vm->proj_dim, true, peps);
        free(mm0);
        free(merged);
    }

    free(sc);
    free(ff2);
    free(ff1);
    free(ao);
    free(v);
    free(k);
    free(q);
    free(qkv);
    free(u);
    free(seg);
    free(rmap);
    free(sin_t);
    free(cos_t);
    free(h);
    free(px_arr);
    free(py_arr);
    free(patches);
}
#endif

// ============================================================================
// 1. Test gpu_vision_linear_fwd and gpu_vision_linear_bwd_x across F32/F16/BF16
// ============================================================================
static void test_train_gpu_gemms(const char *mode_tag) {
    const int types[3] = { T_F32, T_F16, T_BF16 };
    const char *tnames[3] = { "F32", "F16", "BF16" };
    const int Ns[5] = { 1, 17, 64, 257, 1024 };

    // Include non-multiple-of-32 shapes (K=72, O=100) and ViT shapes (K=256, O=384)
    const struct { int K, O; } shapes[2] = { { 72, 100 }, { 256, 384 } };

    uint32_t rng = 0x51A7C0DEu;
    for (int ti = 0; ti < 3; ti++) {
        for (int si = 0; si < 2; si++) {
            const int D = shapes[si].K;
            const int FF = shapes[si].O;
            const int ps = 4, sm = 2, heads = (D == 72) ? 3 : 4;

            runner_vision_model vm;
            memset(&vm, 0, sizeof(vm));
            vm.kind = RUNNER_VIS_INKLING2V;
            vm.n_layers = 1;
            vm.n_embd = D;
            vm.n_heads = heads;
            vm.head_dim = D / heads;
            vm.n_ff = FF;
            vm.proj_dim = D;
            vm.patch_size = ps;
            vm.spatial_merge = sm;
            vm.ln_eps = 1e-5f;
            vm.rope_theta = 10000.0f;
            vm.has_cls = false;

            synth_tensor w_patch, ln1_w, ln1_b, ln2_w, ln2_b;
            synth_tensor q_w, k_w, v_w, o_w, up_w, up_b, dn_w;
            synth_tensor mm1_w, mm2_w;
            synth_mat(&w_patch, types[ti], 3 * ps * ps, (uint32_t)D, &rng, 0.2f);
            synth_vec(&ln1_w, (uint32_t)D, &rng, 0.1f, 1.0f);
            synth_vec(&ln1_b, (uint32_t)D, &rng, 0.05f, 0.0f);
            synth_vec(&ln2_w, (uint32_t)D, &rng, 0.1f, 1.0f);
            synth_vec(&ln2_b, (uint32_t)D, &rng, 0.05f, 0.0f);
            synth_mat(&q_w,  types[ti], (uint32_t)D,  (uint32_t)D,  &rng, 0.3f);
            synth_mat(&k_w,  types[ti], (uint32_t)D,  (uint32_t)D,  &rng, 0.3f);
            synth_mat(&v_w,  types[ti], (uint32_t)D,  (uint32_t)D,  &rng, 0.3f);
            synth_mat(&o_w,  types[ti], (uint32_t)D,  (uint32_t)D,  &rng, 0.3f);
            synth_mat(&up_w, types[ti], (uint32_t)D,  (uint32_t)FF, &rng, 0.35f);
            synth_vec(&up_b, (uint32_t)FF, &rng, 0.2f, 0.0f);
            synth_mat(&dn_w, types[ti], (uint32_t)FF, (uint32_t)D,  &rng, 0.35f);
            synth_mat(&mm1_w, types[ti], (uint32_t)(4 * D), (uint32_t)FF, &rng, 0.2f);
            synth_mat(&mm2_w, types[ti], (uint32_t)FF, (uint32_t)D, &rng, 0.2f);

            vm.patch_embd_w = &w_patch.t;
            vm.mm1_w = &mm1_w.t;
            vm.mm2_w = &mm2_w.t;
            vm.blocks[0].ln1_w = &ln1_w.t;
            vm.blocks[0].ln1_b = &ln1_b.t;
            vm.blocks[0].ln2_w = &ln2_w.t;
            vm.blocks[0].ln2_b = &ln2_b.t;
            vm.blocks[0].attn_q_w   = &q_w.t;
            vm.blocks[0].attn_k_w   = &k_w.t;
            vm.blocks[0].attn_v_w   = &v_w.t;
            vm.blocks[0].attn_out_w = &o_w.t;
            vm.blocks[0].ffn_up_w   = &up_w.t;
            vm.blocks[0].ffn_up_b   = &up_b.t;
            vm.blocks[0].ffn_down_w = &dn_w.t;

#ifdef RUNNER_VISION_HAS_LORA
            // Attach a large non-zero LoRA to verify gpu_vision_linear_fwd/bwd_x ignore LoRA!
            test_lora_populate_all(&vm, 8, 16.0f, 3.0f, 0x9999u, 0.5f, 0.5f);
#endif

            gpu_vision_ctx *vc = gpu_vision_init(&vm);
            check_cond(vc != NULL, "gpu_vision_init for train_gpu GEMM test");

            if (ti == 0 && si == 0) {
                float dummy_x[72] = {0}, dummy_y[100] = {0};
                synth_tensor unreg_w, unreg_b;
                synth_mat(&unreg_w, T_F32, 72, 100, &rng, 0.1f);
                synth_vec(&unreg_b, 100, &rng, 0.1f, 0.0f);
                check_cond(!gpu_vision_linear_fwd(vc, &vm, &up_w.t, NULL, dummy_x, 0, D, FF, dummy_y),
                           "refuse N == 0 in fwd");
                check_cond(!gpu_vision_linear_fwd(vc, &vm, &up_w.t, NULL, dummy_x, 1, D + 1, FF, dummy_y),
                           "refuse K mismatch in fwd");
                check_cond(!gpu_vision_linear_fwd(vc, &vm, &unreg_w.t, NULL, dummy_x, 1, D, FF, dummy_y),
                           "refuse unregistered W in fwd");
                check_cond(!gpu_vision_linear_fwd(vc, &vm, &up_w.t, &unreg_b.t, dummy_x, 1, D, FF, dummy_y),
                           "refuse unregistered B in fwd");
                check_cond(!gpu_vision_linear_bwd_x(vc, &vm, &up_w.t, dummy_y, 0, D, FF, dummy_x),
                           "refuse N == 0 in bwd_x");
                check_cond(!gpu_vision_linear_bwd_x(vc, &vm, &unreg_w.t, dummy_y, 1, D, FF, dummy_x),
                           "refuse unregistered W in bwd_x");
                synth_free(&unreg_w);
                synth_free(&unreg_b);
            }

            for (int ni = 0; ni < 5; ni++) {
                int N = Ns[ni];
                float *X      = (float *)malloc((size_t)N * D * sizeof(float));
                float *Y_got  = (float *)malloc((size_t)N * FF * sizeof(float));
                float *Y_ref  = (float *)malloc((size_t)N * FF * sizeof(float));
                float *dY     = (float *)malloc((size_t)N * FF * sizeof(float));
                float *dX_got = (float *)malloc((size_t)N * D * sizeof(float));
                float *dX_ref = (float *)malloc((size_t)N * D * sizeof(float));
                for (size_t i = 0; i < (size_t)N * D; i++)  X[i]  = rng_f32(&rng, 0.8f);
                for (size_t i = 0; i < (size_t)N * FF; i++) dY[i] = rng_f32(&rng, 0.8f);

                // 1) Forward with bias
                bool ok_fb = gpu_vision_linear_fwd(vc, &vm, &up_w.t, &up_b.t, X, N, D, FF, Y_got);
                cpu_ref_linear_fwd(up_w.deq, up_b.deq, X, N, D, FF, Y_ref);
                double ma1 = 0.0, mr1 = 0.0;
                double cs1 = compare_f32(Y_got, Y_ref, (size_t)N * FF, &ma1, &mr1);

                // 2) Forward without bias
                bool ok_f0 = gpu_vision_linear_fwd(vc, &vm, &up_w.t, NULL, X, N, D, FF, Y_got);
                cpu_ref_linear_fwd(up_w.deq, NULL, X, N, D, FF, Y_ref);
                double ma2 = 0.0, mr2 = 0.0;
                double cs2 = compare_f32(Y_got, Y_ref, (size_t)N * FF, &ma2, &mr2);

                // 3) Backward-X: dX[N, D] = dY[N, FF] @ W[FF, D]
                bool ok_bx = gpu_vision_linear_bwd_x(vc, &vm, &up_w.t, dY, N, D, FF, dX_got);
                cpu_ref_linear_bwd_x(up_w.deq, dY, N, D, FF, dX_ref);
                double ma3 = 0.0, mr3 = 0.0;
                double cs3 = compare_f32(dX_got, dX_ref, (size_t)N * D, &ma3, &mr3);

                char msg[192];
                snprintf(msg, sizeof(msg), "[%s] train_gpu GEMM %s (%dx%d, N=%d) cos=(%.8f, %.8f, %.8f) rel=(%.2e, %.2e, %.2e)",
                         mode_tag, tnames[ti], D, FF, N, cs1, cs2, cs3, mr1, mr2, mr3);
                check_cond(ok_fb && ok_f0 && ok_bx &&
                           cs1 >= 0.9999999 && cs2 >= 0.9999999 && cs3 >= 0.9999999 &&
                           mr1 < 1e-3 && mr2 < 1e-3 && mr3 < 1e-3, msg);

                free(dX_ref);
                free(dX_got);
                free(dY);
                free(Y_ref);
                free(Y_got);
                free(X);
            }

            gpu_vision_free(vc);
#ifdef RUNNER_VISION_HAS_LORA
            test_lora_free(&vm);
#endif
            synth_free(&w_patch);
            synth_free(&ln1_w); synth_free(&ln1_b);
            synth_free(&ln2_w); synth_free(&ln2_b);
            synth_free(&q_w); synth_free(&k_w); synth_free(&v_w); synth_free(&o_w);
            synth_free(&up_w); synth_free(&up_b); synth_free(&dn_w);
            synth_free(&mm1_w); synth_free(&mm2_w);
        }
    }
    printf("  [%s] gpu_vision_linear_fwd & gpu_vision_linear_bwd_x (F32/F16/BF16, N=1..1024): PASS\n", mode_tag);
}

#ifdef RUNNER_VISION_HAS_LORA
// ============================================================================
// 2. Synthetic All-4-Family Vision LoRA Serving + Hot-Swap + Memory Cycles
// ============================================================================
static void test_synthetic_lora_families(const char *mode_tag) {
    const runner_vision_kind kinds[5] = {
        RUNNER_VIS_INKLING2V, RUNNER_VIS_QWEN3VL, RUNNER_VIS_PIXTRAL,
        RUNNER_VIS_MUSE15, RUNNER_VIS_KIMI_K3
    };
    const char *knames[5] = { "INKLING2V", "QWEN3VL", "PIXTRAL", "MUSE15", "KIMI_K3" };
    uint32_t rng = 0x12345678u;

    for (int ki = 0; ki < 5; ki++) {
        runner_vision_kind kind = kinds[ki];
        int wtype = (ki >= 2) ? T_BF16 : T_F16;
        int L = (kind == RUNNER_VIS_MUSE15) ? 4 : 2;
        int D = (kind == RUNNER_VIS_QWEN3VL) ? 144 : 128;
        int QD = (kind == RUNNER_VIS_KIMI_K3) ? 192 : D;
        int heads = 4;
        int FF = (kind == RUNNER_VIS_QWEN3VL) ? 288 : 256;
        int proj = 96, ps = 4, sm = 2;
        int img_h = 24, img_w = 16; // non-square: 6x4 patches -> 3x2 = 6 merged tokens

        runner_vision_model vm;
        memset(&vm, 0, sizeof(vm));
        vm.kind = kind;
        snprintf(vm.proj_type, sizeof(vm.proj_type), "%s",
                 kind == RUNNER_VIS_MUSE15 ? "muse-glimmer-1.5"
                 : kind == RUNNER_VIS_KIMI_K3 ? "kimi-k3" : "test");
        vm.n_layers = L;
        vm.n_embd = D;
        vm.qkv_dim = QD;
        vm.n_heads = heads;
        vm.head_dim = QD / heads;
        vm.n_ff = FF;
        vm.proj_dim = proj;
        vm.patch_size = ps;
        vm.spatial_merge = sm;
        vm.ln_eps = 1e-5f;
        vm.proj_ln_eps = 1e-5f;
        vm.rope_theta = 10000.0f;
        vm.use_rms_norm = (kind == RUNNER_VIS_PIXTRAL || kind == RUNNER_VIS_KIMI_K3);
        vm.has_cls = (kind == RUNNER_VIS_INKLING2V);

        synth_tensor cls_e, cls_p, wp0, wp1, bp, pos_e, post_w, post_b, mmin_w, mmpost_w;
        synth_tensor mmerg_w, mm0_w, mm0_b, mm1_w, mm1_b, mm2_w, mm2_b;
        memset(&cls_e, 0, sizeof(cls_e)); memset(&cls_p, 0, sizeof(cls_p));
        memset(&wp1, 0, sizeof(wp1));     memset(&bp, 0, sizeof(bp));
        memset(&pos_e, 0, sizeof(pos_e)); memset(&post_w, 0, sizeof(post_w));
        memset(&post_b, 0, sizeof(post_b)); memset(&mmin_w, 0, sizeof(mmin_w));
        memset(&mmpost_w, 0, sizeof(mmpost_w));
        memset(&mmerg_w, 0, sizeof(mmerg_w));
        memset(&mm0_w, 0, sizeof(mm0_w)); memset(&mm0_b, 0, sizeof(mm0_b));
        memset(&mm1_w, 0, sizeof(mm1_b)); memset(&mm1_b, 0, sizeof(mm1_b));
        memset(&mm2_w, 0, sizeof(mm2_w)); memset(&mm2_b, 0, sizeof(mm2_b));

        if (vm.has_cls) {
            synth_vec(&cls_e, (uint32_t)D, &rng, 0.2f, 0.0f);
            synth_vec(&cls_p, (uint32_t)D, &rng, 0.1f, 0.0f);
            vm.class_embd = &cls_e.t;
            vm.class_pos_embd = &cls_p.t;
        }
        synth_mat(&wp0, wtype, (uint32_t)(3 * ps * ps), (uint32_t)D, &rng, 0.2f);
        vm.patch_embd_w = &wp0.t;
        if (kind == RUNNER_VIS_QWEN3VL || kind == RUNNER_VIS_MUSE15) {
            synth_mat(&wp1, wtype, (uint32_t)(3 * ps * ps), (uint32_t)D, &rng, 0.1f);
            vm.patch_embd_w1 = &wp1.t;
            synth_vec(&pos_e, (uint32_t)(4 * 4 * D), &rng, 0.1f, 0.0f);
            pos_e.t.n_dims = 2;
            pos_e.t.ne[0] = (uint32_t)D;
            pos_e.t.ne[1] = 16u;
            vm.pos_embd_w = &pos_e.t;
            synth_vec(&post_w, (uint32_t)D, &rng, 0.1f, 1.0f);
            synth_vec(&post_b, (uint32_t)D, &rng, 0.05f, 0.0f);
            vm.post_ln_w = &post_w.t;
            vm.post_ln_b = &post_b.t;
        } else if (kind == RUNNER_VIS_KIMI_K3) {
            synth_vec(&pos_e, (uint32_t)(4 * 4 * D), &rng, 0.1f, 0.0f);
            pos_e.t.n_dims = 2;
            pos_e.t.ne[0] = (uint32_t)D;
            pos_e.t.ne[1] = 16u;
            vm.pos_embd_w = &pos_e.t;
            synth_vec(&post_w, (uint32_t)D, &rng, 0.1f, 1.0f);
            vm.post_ln_w = &post_w.t;
        }
        if (kind == RUNNER_VIS_QWEN3VL) {
            synth_vec(&bp, (uint32_t)D, &rng, 0.05f, 0.0f);
            vm.patch_embd_b = &bp.t;
        }

        if (kind == RUNNER_VIS_INKLING2V) {
            synth_mat(&mm1_w, wtype, (uint32_t)(4 * D), (uint32_t)(2 * D), &rng, 0.15f);
            synth_vec(&mm1_b, (uint32_t)(2 * D), &rng, 0.05f, 0.0f);
            synth_mat(&mm2_w, wtype, (uint32_t)(2 * D), (uint32_t)proj, &rng, 0.15f);
            synth_vec(&mm2_b, (uint32_t)proj, &rng, 0.05f, 0.0f);
            vm.mm1_w = &mm1_w.t; vm.mm1_b = &mm1_b.t;
            vm.mm2_w = &mm2_w.t; vm.mm2_b = &mm2_b.t;
        } else if (kind == RUNNER_VIS_QWEN3VL) {
            synth_mat(&mm0_w, wtype, (uint32_t)(4 * D), (uint32_t)(2 * D), &rng, 0.15f);
            synth_vec(&mm0_b, (uint32_t)(2 * D), &rng, 0.05f, 0.0f);
            synth_mat(&mm2_w, wtype, (uint32_t)(2 * D), (uint32_t)proj, &rng, 0.15f);
            synth_vec(&mm2_b, (uint32_t)proj, &rng, 0.05f, 0.0f);
            vm.mm0_w = &mm0_w.t; vm.mm0_b = &mm0_b.t;
            vm.mm2_w = &mm2_w.t; vm.mm2_b = &mm2_b.t;
        } else if (kind == RUNNER_VIS_PIXTRAL) {
            synth_vec(&mmin_w, (uint32_t)D, &rng, 0.1f, 1.0f);
            synth_mat(&mmerg_w, wtype, (uint32_t)(4 * D), (uint32_t)D, &rng, 0.15f);
            synth_mat(&mm1_w, wtype, (uint32_t)D, (uint32_t)D, &rng, 0.15f);
            synth_vec(&mm1_b, (uint32_t)D, &rng, 0.05f, 0.0f);
            synth_mat(&mm2_w, wtype, (uint32_t)D, (uint32_t)proj, &rng, 0.15f);
            synth_vec(&mm2_b, (uint32_t)proj, &rng, 0.05f, 0.0f);
            vm.mm_input_norm_w = &mmin_w.t;
            vm.mm_patch_merger_w = &mmerg_w.t;
            vm.mm1_w = &mm1_w.t; vm.mm1_b = &mm1_b.t;
            vm.mm2_w = &mm2_w.t; vm.mm2_b = &mm2_b.t;
        } else if (kind == RUNNER_VIS_KIMI_K3) {
            synth_mat(&mm0_w, wtype, (uint32_t)(4 * D), (uint32_t)(4 * D), &rng, 0.15f);
            synth_mat(&mm2_w, wtype, (uint32_t)(4 * D), (uint32_t)proj, &rng, 0.15f);
            synth_vec(&mmpost_w, (uint32_t)proj, &rng, 0.1f, 1.0f);
            vm.mm0_w = &mm0_w.t;
            vm.mm2_w = &mm2_w.t;
            vm.mm_post_norm_w = &mmpost_w.t;
        } else {
            synth_mat(&mm0_w, wtype, (uint32_t)(4 * D), (uint32_t)(2 * D), &rng, 0.15f);
            synth_vec(&mm0_b, (uint32_t)(2 * D), &rng, 0.05f, 0.0f);
            synth_mat(&mm1_w, wtype, (uint32_t)(2 * D), (uint32_t)D, &rng, 0.15f);
            synth_vec(&mm1_b, (uint32_t)D, &rng, 0.05f, 0.0f);
            synth_mat(&mm2_w, wtype, (uint32_t)D, (uint32_t)proj, &rng, 0.15f);
            synth_vec(&mm2_b, (uint32_t)proj, &rng, 0.05f, 0.0f);
            vm.mm0_w = &mm0_w.t; vm.mm0_b = &mm0_b.t;
            vm.mm1_w = &mm1_w.t; vm.mm1_b = &mm1_b.t;
            vm.mm2_w = &mm2_w.t; vm.mm2_b = &mm2_b.t;
        }

        synth_tensor blks[4][20];
        memset(blks, 0, sizeof(blks));
        for (int l = 0; l < L; l++) {
            synth_vec(&blks[l][0], (uint32_t)D, &rng, 0.1f, 1.0f);
            vm.blocks[l].ln1_w = &blks[l][0].t;
            synth_vec(&blks[l][1], (uint32_t)D, &rng, 0.1f, 1.0f);
            vm.blocks[l].ln2_w = &blks[l][1].t;
            if (!vm.use_rms_norm) {
                synth_vec(&blks[l][2], (uint32_t)D, &rng, 0.05f, 0.0f);
                synth_vec(&blks[l][3], (uint32_t)D, &rng, 0.05f, 0.0f);
                vm.blocks[l].ln1_b = &blks[l][2].t;
                vm.blocks[l].ln2_b = &blks[l][3].t;
            }
            if (kind == RUNNER_VIS_INKLING2V) {
                synth_vec(&blks[l][4], (uint32_t)D, &rng, 0.25f, 0.6f);
                synth_vec(&blks[l][5], (uint32_t)D, &rng, 0.25f, 0.6f);
                vm.blocks[l].ls1_w = &blks[l][4].t;
                vm.blocks[l].ls2_w = &blks[l][5].t;
            }
            if (kind == RUNNER_VIS_QWEN3VL || kind == RUNNER_VIS_KIMI_K3) {
                synth_mat(&blks[l][6], wtype, (uint32_t)D, (uint32_t)(3 * QD), &rng, 0.15f);
                vm.blocks[l].attn_qkv_w = &blks[l][6].t;
                if (kind == RUNNER_VIS_QWEN3VL) {
                    synth_vec(&blks[l][7], (uint32_t)(3 * QD), &rng, 0.05f, 0.0f);
                    vm.blocks[l].attn_qkv_b = &blks[l][7].t;
                }
            } else {
                synth_mat(&blks[l][6],  wtype, (uint32_t)D, (uint32_t)QD, &rng, 0.15f);
                synth_mat(&blks[l][7],  wtype, (uint32_t)D, (uint32_t)QD, &rng, 0.15f);
                synth_mat(&blks[l][8],  wtype, (uint32_t)D, (uint32_t)QD, &rng, 0.15f);
                vm.blocks[l].attn_q_w = &blks[l][6].t;
                vm.blocks[l].attn_k_w = &blks[l][7].t;
                vm.blocks[l].attn_v_w = &blks[l][8].t;
                if (!vm.use_rms_norm) {
                    synth_vec(&blks[l][9],  (uint32_t)QD, &rng, 0.05f, 0.0f);
                    synth_vec(&blks[l][10], (uint32_t)QD, &rng, 0.05f, 0.0f);
                    synth_vec(&blks[l][11], (uint32_t)QD, &rng, 0.05f, 0.0f);
                    vm.blocks[l].attn_q_b = &blks[l][9].t;
                    vm.blocks[l].attn_k_b = &blks[l][10].t;
                    vm.blocks[l].attn_v_b = &blks[l][11].t;
                }
            }
            synth_mat(&blks[l][12], wtype, (uint32_t)QD, (uint32_t)D, &rng, 0.15f);
            vm.blocks[l].attn_out_w = &blks[l][12].t;
            if (!vm.use_rms_norm) {
                synth_vec(&blks[l][13], (uint32_t)D, &rng, 0.05f, 0.0f);
                vm.blocks[l].attn_out_b = &blks[l][13].t;
            }
            if (kind == RUNNER_VIS_PIXTRAL) {
                synth_mat(&blks[l][14], wtype, (uint32_t)D, (uint32_t)FF, &rng, 0.15f);
                vm.blocks[l].ffn_gate_w = &blks[l][14].t;
            }
            synth_mat(&blks[l][15], wtype, (uint32_t)D, (uint32_t)FF, &rng, 0.15f);
            vm.blocks[l].ffn_up_w = &blks[l][15].t;
            synth_mat(&blks[l][16], wtype, (uint32_t)FF, (uint32_t)D, &rng, 0.15f);
            vm.blocks[l].ffn_down_w = &blks[l][16].t;
            if (!vm.use_rms_norm) {
                synth_vec(&blks[l][17], (uint32_t)FF, &rng, 0.05f, 0.0f);
                synth_vec(&blks[l][18], (uint32_t)D,  &rng, 0.05f, 0.0f);
                vm.blocks[l].ffn_up_b   = &blks[l][17].t;
                vm.blocks[l].ffn_down_b = &blks[l][18].t;
            }
        }

        float *chw = (float *)malloc((size_t)(3 * img_h * img_w) * sizeof(float));
        for (int i = 0; i < 3 * img_h * img_w; i++) chw[i] = rng_f32(&rng, 1.0f);

        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        check_cond(vc != NULL, knames[ki]);

        runner_vision_embed e_bare = {0}, e_s0 = {0}, e_b0 = {0}, e_l1 = {0}, e_l2 = {0}, e_clr = {0};
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_bare), "bare encode");
        size_t n_tot = (size_t)e_bare.n_tokens * (size_t)e_bare.proj_dim;
        size_t n_bytes = n_tot * sizeof(float);

        // 1) --lora-scale 0 -> 0 byte diff
        test_lora_populate_all(&vm, 8, 16.0f, 0.0f, 0xA001u + (uint32_t)ki, 0.15f, 0.15f);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_s0), "scale 0 encode");
        check_cond(memcmp(e_bare.data, e_s0.data, n_bytes) == 0, "synthetic --lora-scale 0 0-byte identity");

        // 2) B == 0 with non-zero A -> 0 byte diff
        test_lora_populate_all(&vm, 8, 16.0f, 1.5f, 0xB001u + (uint32_t)ki, 0.35f, 0.0f);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_b0), "B == 0 encode");
        check_cond(memcmp(e_bare.data, e_b0.data, n_bytes) == 0, "synthetic B == 0 0-byte identity");

        // 3) Rank-8 active LoRA across all ViT + projector slots vs CPU reference
        int n_sites = test_lora_populate_all(&vm, 8, 16.0f, 1.0f, 0xC001u + (uint32_t)ki, 0.12f, 0.12f);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_l1), "LoRA #1 encode");
        float *ref1 = (float *)malloc(n_bytes);
        cpu_ref_encode_with_lora(&vm, chw, img_h, img_w, ref1);
        double ma = 0.0, mr = 0.0, ma_b = 0.0, mr_b = 0.0;
        double cs1 = compare_f32(e_l1.data, ref1, n_tot, &ma, &mr);
        double cs_vs_bare = compare_f32(e_l1.data, e_bare.data, n_tot, &ma_b, &mr_b);
        check_cond(cs1 >= 0.999999 && cs_vs_bare < 0.999, "synthetic rank-8 LoRA #1 parity & anti-vacuity");

        // 4) Hot-swap to Rank-16 Adapter #2 via lora_epoch bump
        test_lora_populate_all(&vm, 16, 32.0f, 0.75f, 0xD001u + (uint32_t)ki, 0.10f, 0.10f);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_l2), "LoRA #2 hot-swap encode");
        float *ref2 = (float *)malloc(n_bytes);
        cpu_ref_encode_with_lora(&vm, chw, img_h, img_w, ref2);
        double cs2 = compare_f32(e_l2.data, ref2, n_tot, &ma, &mr);
        double cs_12 = compare_f32(e_l1.data, e_l2.data, n_tot, &ma_b, &mr_b);
        check_cond(cs2 >= 0.999999 && cs_12 < 0.999, "synthetic rank-16 LoRA #2 hot-swap parity");

        // 5) Clear LoRA -> 0 byte diff vs bare
        test_lora_free(&vm);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_clr), "clear LoRA encode");
        check_cond(memcmp(e_bare.data, e_clr.data, n_bytes) == 0, "synthetic clear LoRA 0-byte identity");

        printf("  [%s] %-10s (%d sites, rank 8->16->clear): cos1=%.8f cos2=%.8f (0-byte id OK)\n",
               mode_tag, knames[ki], n_sites, cs1, cs2);

        // 6) On ki == 0: 12 init/encode/swap/clear/free cycles checking zero leaked Metal bytes
        if (ki == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            uint64_t mem_warm = 0;
            for (int cyc = 0; cyc < 13; cyc++) {
                @autoreleasepool {
                    gpu_vision_ctx *c2 = gpu_vision_init(&vm);
                    runner_vision_embed ec = {0};
                    test_lora_populate_all(&vm, 8, 16.0f, 1.0f, 0xE000u + (uint32_t)cyc, 0.1f, 0.1f);
                    bool okc = gpu_vision_encode(c2, &vm, chw, img_h, img_w, &ec);
                    test_lora_rescale(&vm, 0.5f);
                    okc = okc && gpu_vision_encode(c2, &vm, chw, img_h, img_w, &ec);
                    test_lora_free(&vm);
                    okc = okc && gpu_vision_encode(c2, &vm, chw, img_h, img_w, &ec);
                    check_cond(okc, "cycle encode");
                    free(ec.data);
                    gpu_vision_free(c2);
                }
                if (cyc == 0) mem_warm = (uint64_t)[dev currentAllocatedSize];
            }
            uint64_t mem_end = (uint64_t)[dev currentAllocatedSize];
            [dev release];
            check_cond(mem_end <= mem_warm + (1024ULL * 1024ULL), "12 init/encode/swap/free cycles zero leak");
        }

        free(ref2); free(ref1);
        free(e_clr.data); free(e_l2.data); free(e_l1.data);
        free(e_b0.data);  free(e_s0.data); free(e_bare.data);
        free(chw);
        gpu_vision_free(vc);

        synth_free(&cls_e); synth_free(&cls_p);
        synth_free(&wp0);   synth_free(&wp1);   synth_free(&bp);
        synth_free(&pos_e); synth_free(&post_w); synth_free(&post_b);
        synth_free(&mmin_w); synth_free(&mmpost_w); synth_free(&mmerg_w);
        synth_free(&mm0_w); synth_free(&mm0_b);
        synth_free(&mm1_w); synth_free(&mm1_b);
        synth_free(&mm2_w); synth_free(&mm2_b);
        for (int l = 0; l < L; l++)
            for (int j = 0; j < 20; j++)
                synth_free(&blks[l][j]);
    }
}

// ============================================================================
// 3. All 4 Real mmproj-*.gguf Vision LoRA + --train-gpu Verification
// ============================================================================
static float *load_npy_f32(const char *path, npy_header *hdr) {
    FILE *f = fopen(path, "rb");
    char err[256] = {0};
    if (!f || !npy_read_header(f, hdr, err, sizeof(err)) || strcmp(hdr->descr, "<f4") != 0) {
        if (f) fclose(f);
        return NULL;
    }
    size_t n = 1;
    for (int i = 0; i < hdr->ndim; i++) n *= (size_t)hdr->shape[i];
    float *buf = (float *)malloc(n * sizeof(float));
    if (!buf) {
        fclose(f);
        return NULL;
    }
    npy_seek(f, hdr->data_offset);
    if (fread(buf, sizeof(float), n, f) != n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return buf;
}

static void populate_real_vm(runner_vision_model *vm, runner_vision_kind kind,
                             const char *proj_type,
                             int n_layers, int n_embd, int n_heads, int n_ff,
                             int proj_dim, int patch_size, int sm,
                             float eps, float theta, bool is_rms, bool has_cls) {
    vm->kind = kind;
    snprintf(vm->proj_type, sizeof(vm->proj_type), "%s", proj_type);
    vm->n_layers = n_layers;
    vm->n_embd = n_embd;
    vm->n_heads = n_heads;
    vm->head_dim = n_embd / n_heads;
    vm->n_ff = n_ff;
    vm->proj_dim = proj_dim;
    vm->patch_size = patch_size;
    vm->spatial_merge = sm;
    vm->ln_eps = eps;
    vm->rope_theta = theta;
    vm->use_rms_norm = is_rms;
    vm->has_cls = has_cls;

    vm->class_embd        = gguf_find_tensor(&vm->gf, "v.class_embd");
    vm->class_pos_embd    = gguf_find_tensor(&vm->gf, "v.class_position_embd.weight");
    vm->patch_embd_w      = gguf_find_tensor(&vm->gf, "v.patch_embd.weight");
    vm->patch_embd_w1     = gguf_find_tensor(&vm->gf, "v.patch_embd.weight.1");
    vm->patch_embd_b      = gguf_find_tensor(&vm->gf, "v.patch_embd.bias");
    vm->pos_embd_w        = gguf_find_tensor(&vm->gf, "v.position_embd.weight");
    vm->pre_ln_w          = gguf_find_tensor(&vm->gf, "v.pre_ln.weight");
    vm->pre_ln_b          = gguf_find_tensor(&vm->gf, "v.pre_ln.bias");
    vm->post_ln_w         = gguf_find_tensor(&vm->gf, "v.post_ln.weight");
    vm->post_ln_b         = gguf_find_tensor(&vm->gf, "v.post_ln.bias");
    vm->mm_input_norm_w   = gguf_find_tensor(&vm->gf, "mm.input_norm.weight");
    vm->mm_patch_merger_w = gguf_find_tensor(&vm->gf, "mm.patch_merger.weight");
    vm->mm0_w             = gguf_find_tensor(&vm->gf, "mm.0.weight");
    vm->mm0_b             = gguf_find_tensor(&vm->gf, "mm.0.bias");
    vm->mm1_w             = gguf_find_tensor(&vm->gf, "mm.1.weight");
    vm->mm1_b             = gguf_find_tensor(&vm->gf, "mm.1.bias");
    vm->mm2_w             = gguf_find_tensor(&vm->gf, "mm.2.weight");
    vm->mm2_b             = gguf_find_tensor(&vm->gf, "mm.2.bias");

    for (int l = 0; l < n_layers; l++) {
        char nm[64];
        #define FIND_BLK(fmt) (snprintf(nm, sizeof(nm), fmt, l), gguf_find_tensor(&vm->gf, nm))
        vm->blocks[l].ln1_w      = FIND_BLK("v.blk.%d.ln1.weight");
        vm->blocks[l].ln1_b      = FIND_BLK("v.blk.%d.ln1.bias");
        vm->blocks[l].ln2_w      = FIND_BLK("v.blk.%d.ln2.weight");
        vm->blocks[l].ln2_b      = FIND_BLK("v.blk.%d.ln2.bias");
        vm->blocks[l].ls1_w      = FIND_BLK("v.blk.%d.ls1.weight");
        vm->blocks[l].ls2_w      = FIND_BLK("v.blk.%d.ls2.weight");
        vm->blocks[l].attn_qkv_w = FIND_BLK("v.blk.%d.attn_qkv.weight");
        vm->blocks[l].attn_qkv_b = FIND_BLK("v.blk.%d.attn_qkv.bias");
        vm->blocks[l].attn_q_w   = FIND_BLK("v.blk.%d.attn_q.weight");
        vm->blocks[l].attn_q_b   = FIND_BLK("v.blk.%d.attn_q.bias");
        vm->blocks[l].attn_k_w   = FIND_BLK("v.blk.%d.attn_k.weight");
        vm->blocks[l].attn_k_b   = FIND_BLK("v.blk.%d.attn_k.bias");
        vm->blocks[l].attn_v_w   = FIND_BLK("v.blk.%d.attn_v.weight");
        vm->blocks[l].attn_v_b   = FIND_BLK("v.blk.%d.attn_v.bias");
        vm->blocks[l].attn_out_w = FIND_BLK("v.blk.%d.attn_out.weight");
        vm->blocks[l].attn_out_b = FIND_BLK("v.blk.%d.attn_out.bias");
        vm->blocks[l].ffn_gate_w = FIND_BLK("v.blk.%d.ffn_gate.weight");
        vm->blocks[l].ffn_gate_b = FIND_BLK("v.blk.%d.ffn_gate.bias");
        vm->blocks[l].ffn_up_w   = FIND_BLK("v.blk.%d.ffn_up.weight");
        vm->blocks[l].ffn_up_b   = FIND_BLK("v.blk.%d.ffn_up.bias");
        vm->blocks[l].ffn_down_w = FIND_BLK("v.blk.%d.ffn_down.weight");
        vm->blocks[l].ffn_down_b = FIND_BLK("v.blk.%d.ffn_down.bias");
        #undef FIND_BLK
    }
}

static void test_real_mmproj_lora(const char *dir, const char *mode_tag) {
    struct {
        const char        *label;
        const char        *gguf_name;
        const char        *chw_name;
        const char        *proj_type;
        runner_vision_kind kind;
        int                L, D, H, FF, proj, ps, sm;
        float              eps, theta, lora_mag;
        bool               rms, cls;
    } cases[4] = {
        { "Inkling-2-Mini (F16, 23L)",
          "mmproj-Inkling-2-Mini-F16.gguf", "inkling2v_chw.npy", "inkling2v",
          RUNNER_VIS_INKLING2V, 23, 1024, 16, 4096, 2304, 20, 2, 1e-5f, 10000.0f, 0.045f, false, true },
        { "Qwen4-35B-A3B (F16, 27L)",
          "mmproj-Qwen4-35B-A3B-F16.gguf", "qwen3vl_chw.npy", "qwen3vl_merger",
          RUNNER_VIS_QWEN3VL,   27, 1152, 16, 4304, 2048, 16, 2, 1e-6f, 10000.0f, 0.045f, false, false },
        { "NemoChonk-95B (BF16, 30L)",
          "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "pixtral_chw.npy", "pixtral",
          RUNNER_VIS_PIXTRAL,   30, 2048, 16, 6144, 3072, 14, 2, 1e-5f, 10000.0f, 0.035f, true,  false },
        { "Muse-Glimmer-1.5 (BF16, 50L)",
          "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", "muse15_chw.npy", "muse-glimmer-1.5",
          RUNNER_VIS_MUSE15,    50, 1536, 16, 8960, 6656, 14, 2, 1e-5f, 10000.0f, 0.030f, false, false },
    };

    for (int i = 0; i < 4; i++) {
        char p_gguf[1024], p_chw[1024];
        snprintf(p_gguf, sizeof(p_gguf), "%s/%s", dir, cases[i].gguf_name);
        snprintf(p_chw,  sizeof(p_chw),  "%s/vision-gold/%s", dir, cases[i].chw_name);

        runner_vision_model vm;
        memset(&vm, 0, sizeof(vm));
        if (!gguf_open(&vm.gf, p_gguf)) {
            fprintf(stderr, "skip real fixture %s (not found)\n", p_gguf);
            continue;
        }
        populate_real_vm(&vm, cases[i].kind, cases[i].proj_type,
                         cases[i].L, cases[i].D, cases[i].H,
                         cases[i].FF, cases[i].proj, cases[i].ps, cases[i].sm,
                         cases[i].eps, cases[i].theta, cases[i].rms, cases[i].cls);

        npy_header hc;
        float *chw = load_npy_f32(p_chw, &hc);
        check_cond(chw != NULL, cases[i].label);
        int img_h = (int)hc.shape[1], img_w = (int)hc.shape[2];

        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        check_cond(vc != NULL, cases[i].label);

        runner_vision_embed e_bare = {0}, e_s0 = {0}, e_b0 = {0}, e_l1 = {0}, e_l2 = {0}, e_clr = {0};
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_bare), cases[i].label);
        size_t n_tot = (size_t)e_bare.n_tokens * (size_t)e_bare.proj_dim;
        size_t n_bytes = n_tot * sizeof(float);

        // 1) --lora-scale 0 -> 0 byte differences vs bare
        test_lora_populate_all(&vm, 8, 16.0f, 0.0f, 0x1100u + (uint32_t)i, cases[i].lora_mag, cases[i].lora_mag);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_s0), "real mmproj --lora-scale 0");
        check_cond(memcmp(e_bare.data, e_s0.data, n_bytes) == 0, "real mmproj --lora-scale 0 0-byte identity");

        // 2) B == 0 with non-zero A -> 0 byte differences vs bare
        test_lora_populate_all(&vm, 8, 16.0f, 2.0f, 0x2200u + (uint32_t)i, 0.25f, 0.0f);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_b0), "real mmproj B == 0");
        check_cond(memcmp(e_bare.data, e_b0.data, n_bytes) == 0, "real mmproj B == 0 0-byte identity");

        // 3) Rank-8 LoRA on ALL ViT blocks + projector/merger vs CPU reference
        int n_sites = test_lora_populate_all(&vm, 8, 16.0f, 1.0f, 0x3300u + (uint32_t)i,
                                             cases[i].lora_mag, cases[i].lora_mag);
        double t0 = now_ms();
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_l1), "real mmproj LoRA #1");
        double mtl_ms = now_ms() - t0;

        float *ref1 = (float *)malloc(n_bytes);
        cpu_ref_encode_with_lora(&vm, chw, img_h, img_w, ref1);
        double ma1 = 0.0, mr1 = 0.0, mab = 0.0, mrb = 0.0;
        double cs1 = compare_f32(e_l1.data, ref1, n_tot, &ma1, &mr1);
        double cs_bare = compare_f32(e_l1.data, e_bare.data, n_tot, &mab, &mrb);
        check_cond(cs1 >= 0.999999 && cs_bare < 0.9995, cases[i].label);

        // 4) Hot-swap to Rank-8 Adapter #2, then clear back to bare 0-byte identity
        test_lora_populate_all(&vm, 8, 16.0f, 1.0f, 0x4400u + (uint32_t)i,
                               cases[i].lora_mag, cases[i].lora_mag);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_l2), "real mmproj LoRA #2");
        float *ref2 = (float *)malloc(n_bytes);
        cpu_ref_encode_with_lora(&vm, chw, img_h, img_w, ref2);
        double ma2 = 0.0, mr2 = 0.0, ma12 = 0.0, mr12 = 0.0;
        double cs2 = compare_f32(e_l2.data, ref2, n_tot, &ma2, &mr2);
        double cs12 = compare_f32(e_l1.data, e_l2.data, n_tot, &ma12, &mr12);
        check_cond(cs2 >= 0.999999 && cs12 < 0.9999, "real mmproj hot-swap parity");

        test_lora_free(&vm);
        check_cond(gpu_vision_encode(vc, &vm, chw, img_h, img_w, &e_clr), "real mmproj clear");
        check_cond(memcmp(e_bare.data, e_clr.data, n_bytes) == 0, "real mmproj clear 0-byte identity");

        // 5) Real mmproj F16/BF16 gpu_vision_linear_fwd and gpu_vision_linear_bwd_x check (N=17)
        {
            const gguf_tensor *tw = vm.mm2_w;
            const gguf_tensor *tb = vm.mm2_b;
            int K = 0, O = 0, N = 17;
            float *W_deq = deq_tensor_2d(tw, &K, &O);
            float *B_deq = deq_tensor_1d(tb);
            uint32_t r2 = 0x7777u + (uint32_t)i;
            float *X  = (float *)malloc((size_t)N * K * sizeof(float));
            float *Yg = (float *)malloc((size_t)N * O * sizeof(float));
            float *Yr = (float *)malloc((size_t)N * O * sizeof(float));
            float *dY = (float *)malloc((size_t)N * O * sizeof(float));
            float *dXg = (float *)malloc((size_t)N * K * sizeof(float));
            float *dXr = (float *)malloc((size_t)N * K * sizeof(float));
            for (size_t j = 0; j < (size_t)N * K; j++) X[j]  = rng_f32(&r2, 0.5f);
            for (size_t j = 0; j < (size_t)N * O; j++) dY[j] = rng_f32(&r2, 0.5f);

            bool okf = gpu_vision_linear_fwd(vc, &vm, tw, tb, X, N, K, O, Yg);
            cpu_ref_linear_fwd(W_deq, B_deq, X, N, K, O, Yr);
            bool okb = gpu_vision_linear_bwd_x(vc, &vm, tw, dY, N, K, O, dXg);
            cpu_ref_linear_bwd_x(W_deq, dY, N, K, O, dXr);

            double maf = 0.0, mrf = 0.0, mabx = 0.0, mrbx = 0.0;
            double csf = compare_f32(Yg, Yr, (size_t)N * O, &maf, &mrf);
            double csb = compare_f32(dXg, dXr, (size_t)N * K, &mabx, &mrbx);
            check_cond(okf && okb && csf >= 0.9999999 && csb >= 0.9999999, "real mmproj train_gpu fwd/bwd_x");

            free(dXr); free(dXg); free(dY);
            free(Yr);  free(Yg);  free(X);
            free(B_deq); free(W_deq);
        }

        printf("  [%s] [Real LoRA] %-28s %3d sites | cos1=%.9f cos2=%.9f cos_vs_bare=%.6f (%.2f ms)\n",
               mode_tag, cases[i].label, n_sites, cs1, cs2, cs_bare, mtl_ms);

        free(ref2); free(ref1);
        free(e_clr.data); free(e_l2.data); free(e_l1.data);
        free(e_b0.data);  free(e_s0.data); free(e_bare.data);
        free(chw);
        gpu_vision_free(vc);
        gguf_close(&vm.gf);
    }
}
#endif

static void run_mode(const char *mode_tag, bool disable_mpp, const char *mmproj_dir) {
    if (disable_mpp) {
        plat_setenv("RUNNER_VISION_NO_MPP", "1");
    } else {
        plat_setenv("RUNNER_VISION_NO_MPP", "");
        plat_setenv("RUNNER_TEST_METAL_NO_MPP", "");
    }

    printf("--- Mode: %s ---\n", mode_tag);
    test_train_gpu_gemms(mode_tag);
#ifdef RUNNER_VISION_HAS_LORA
    test_synthetic_lora_families(mode_tag);
    if (mmproj_dir && *mmproj_dir) {
        test_real_mmproj_lora(mmproj_dir, mode_tag);
    }
#else
    (void)mmproj_dir;
#endif
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    @autoreleasepool {
        f16_init();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("vision-lora-metal: ok (skipped: no Metal device)\n");
            return 0;
        }
        [dev release];

        check_cond(k_metal_vision_src != NULL && strlen(k_metal_vision_src) > 1000 &&
                   strstr(k_metal_vision_src, "k_vis_linear_bwd_x_f32") != NULL &&
                   k_metal_vision_sha != NULL && strlen(k_metal_vision_sha) == 64,
                   "embedded vision Metal shader carries k_vis_linear_bwd_x_f32");

        const char *mmproj_dir = (argc > 1 && argv[1][0]) ? argv[1] : getenv("RUNNER_VISION_MMPROJ_DIR");
        printf("=== Apple Metal / Metal 4 Vision LoRA & --train-gpu Suite ===\n");
        run_mode("Metal 4 MPP", false, mmproj_dir);
        run_mode("Metal 3 SIMD", true, mmproj_dir);
        plat_setenv("RUNNER_VISION_NO_MPP", "");

        printf("=== Vision LoRA Metal: %d passed, %d failed ===\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }
}
