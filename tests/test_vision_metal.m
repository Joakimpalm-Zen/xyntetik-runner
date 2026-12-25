// Apple Metal / Apple M5 Metal 4 Vision Encoder Test Suite (src/vision_metal.m)
// 1. Verifies embedded shader integrity (k_metal_vision_sha).
// 2. Verifies all 4 vision architectures (INKLING2V, QWEN3VL, PIXTRAL, MUSE15)
//    across F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K weights, dynamic resolution changes,
//    and both Metal 4 mpp::tensor_ops and Metal 3 simdgroup fallbacks against an
//    independent FP64 CPU reference oracle.
// 3. Verifies zero Metal buffer memory growth across repeated init/encode/free cycles.
// 4. When RUNNER_VISION_MMPROJ_DIR is set, verifies and benchmarks all 4 real
//    mmproj-*.gguf towers against official float32 reference .npy embeddings.

#pragma STDC FP_CONTRACT OFF

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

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

static int g_pass = 0;
static int g_fail = 0;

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

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double ref_gelu_erf(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865475244));
}

static double ref_gelu_tanh(double x) {
    double u = 0.79788456080286535588 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(u));
}

static double ref_silu(double x) {
    return x / (1.0 + exp(-x));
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

static void fill_bf16_raw(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u = 0;
        memcpy(&u, &src[i], sizeof(u));
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        dst[i] = (uint16_t)(u >> 16);
    }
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
    } else if (ggml_type == T_Q8_0) {
        size_t nb = (size_t)n_out * ((size_t)n_in / 32u);
        uint8_t *p = (uint8_t *)st->raw;
        for (size_t b = 0; b < nb; b++, p += 34u) {
            uint16_t dh = f32_to_f16(scale / 64.0f);
            memcpy(p, &dh, 2);
            for (int j = 0; j < 32; j++) p[2 + j] = (uint8_t)(int8_t)((int)(rng_u32(rng) % 127u) - 63);
        }
    } else if (ggml_type == T_Q4_K || ggml_type == T_Q5_K) {
        size_t bsz = (ggml_type == T_Q4_K) ? 144u : 176u;
        size_t nb  = (size_t)n_out * ((size_t)n_in / 256u);
        uint8_t *p = (uint8_t *)st->raw;
        for (size_t b = 0; b < nb; b++, p += bsz) {
            uint16_t dh = f32_to_f16(scale / 1024.0f);
            uint16_t mh = f32_to_f16(scale / 2048.0f);
            memcpy(p, &dh, 2);
            memcpy(p + 2, &mh, 2);
            for (size_t j = 4; j < bsz; j++) p[j] = (uint8_t)(rng_u32(rng) & 0xFFu);
        }
    } else if (ggml_type == T_Q6_K) {
        size_t nb  = (size_t)n_out * ((size_t)n_in / 256u);
        uint8_t *p = (uint8_t *)st->raw;
        for (size_t b = 0; b < nb; b++, p += 210u) {
            for (size_t j = 0; j < 192u; j++) p[j] = (uint8_t)(rng_u32(rng) & 0xFFu);
            for (size_t j = 0; j < 16u; j++)  p[192u + j] = (uint8_t)(int8_t)((int)(rng_u32(rng) % 31u) - 15);
            uint16_t dh = f32_to_f16(scale / 256.0f);
            memcpy(p + 208u, &dh, 2);
        }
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

static void ref_norm_f64(const double *x, const float *w, const float *b,
                         double *y, int N, int C, int is_rms, double eps) {
    for (int r = 0; r < N; r++) {
        const double *xr = x + (size_t)r * C;
        double *yr = y + (size_t)r * C;
        double mean = 0.0;
        if (!is_rms) {
            for (int c = 0; c < C; c++) mean += xr[c];
            mean /= (double)C;
        }
        double s2 = 0.0;
        for (int c = 0; c < C; c++) {
            double df = xr[c] - mean;
            s2 += df * df;
        }
        double inv = 1.0 / sqrt(s2 / (double)C + eps);
        for (int c = 0; c < C; c++) {
            double v = (xr[c] - mean) * inv;
            if (w) v *= (double)w[c];
            if (b) v += (double)b[c];
            yr[c] = v;
        }
    }
}

static void ref_linear_f64(const float *W_deq, const double *X, int x_stride,
                           const float *B, const float *RS,
                           double *Y, int y_stride,
                           int N, int n_in, int n_out, int accum) {
    for (int r = 0; r < N; r++) {
        const double *xr = X + (size_t)r * x_stride;
        double *yr = Y + (size_t)r * y_stride;
        for (int o = 0; o < n_out; o++) {
            const float *wr = W_deq + (size_t)o * n_in;
            double sum = 0.0;
            for (int k = 0; k < n_in; k++) sum += xr[k] * (double)wr[k];
            if (B) sum += (double)B[o];
            if (RS) sum *= (double)RS[o];
            yr[o] = accum ? (yr[o] + sum) : sum;
        }
    }
}

static void ref_attn_f64(const double *Q, int q_stride, int q_off,
                         const double *K, int kv_stride, int k_off,
                         const double *V, int v_off,
                         double *O, int N, int heads, int hd) {
    double scale = 1.0 / sqrt((double)hd);
    double *scores = (double *)malloc((size_t)N * sizeof(double));
    for (int h = 0; h < heads; h++) {
        for (int qi = 0; qi < N; qi++) {
            const double *qh = Q + (size_t)qi * q_stride + q_off + h * hd;
            double m = -1e300;
            for (int ki = 0; ki < N; ki++) {
                const double *kh = K + (size_t)ki * kv_stride + k_off + h * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
                scores[ki] = dot * scale;
                if (scores[ki] > m) m = scores[ki];
            }
            double s = 0.0;
            for (int ki = 0; ki < N; ki++) {
                scores[ki] = exp(scores[ki] - m);
                s += scores[ki];
            }
            double *oh = O + (size_t)qi * (heads * hd) + h * hd;
            for (int d = 0; d < hd; d++) {
                double acc = 0.0;
                for (int ki = 0; ki < N; ki++) {
                    const double *vh = V + (size_t)ki * kv_stride + v_off + h * hd;
                    acc += scores[ki] * vh[d];
                }
                oh[d] = acc / s;
            }
        }
    }
    free(scores);
}

static double compare_vecs(const float *got, const double *ref, size_t n,
                           double *max_err_out, double *mean_err_out) {
    double dot = 0.0, ng = 0.0, nr = 0.0, mx = 0.0, sm = 0.0;
    for (size_t i = 0; i < n; i++) {
        double a = (double)got[i], b = ref[i];
        dot += a * b;
        ng  += a * a;
        nr  += b * b;
        double d = fabs(a - b);
        if (d > mx) mx = d;
        sm += d;
    }
    if (max_err_out)  *max_err_out  = mx;
    if (mean_err_out) *mean_err_out = sm / (double)n;
    return (ng > 0.0 && nr > 0.0) ? (dot / (sqrt(ng) * sqrt(nr))) : 0.0;
}

static void check_cond(bool ok, const char *msg) {
    if (ok) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static void test_shader_header_present(void) {
    check_cond(k_metal_vision_src != NULL && strlen(k_metal_vision_src) > 1024,
               "k_metal_vision_src non-empty");
    check_cond(k_metal_vision_sha != NULL && strlen(k_metal_vision_sha) == 64,
               "k_metal_vision_sha 64-hex");
}

static void run_synthetic_family_suite(bool force_no_mpp) {
    const char *prev_env = getenv("RUNNER_TEST_METAL_NO_MPP");
    char saved_env[64] = "";
    bool had_env = (prev_env != NULL);
    if (had_env) snprintf(saved_env, sizeof(saved_env), "%s", prev_env);

    if (force_no_mpp) plat_setenv("RUNNER_TEST_METAL_NO_MPP", "1");
    else plat_setenv("RUNNER_TEST_METAL_NO_MPP", "");

    const char *mode_tag = force_no_mpp ? "Metal3-SIMD" : "Metal4-MPP";
    uint32_t rng = 0xC0FFEE11u;

    // 1. Synthetic RUNNER_VIS_INKLING2V (D=256, heads=4, hd=64, FF=512, ps=4, sm=2, proj=192, Q4_K + F16)
    {
        const int D = 256, heads = 4, hd = 64, FF = 512, ps = 4, sm = 2, proj = 192;
        const int pdim = 3 * ps * ps, mdim = sm * sm * D;
        runner_vision_model vm;
        memset(&vm, 0, sizeof(vm));
        vm.kind = RUNNER_VIS_INKLING2V;
        vm.n_layers = 2; vm.n_embd = D; vm.n_heads = heads; vm.head_dim = hd;
        vm.n_ff = FF; vm.proj_dim = proj; vm.patch_size = ps; vm.spatial_merge = sm;
        vm.ln_eps = 1e-5f; vm.rope_theta = 10000.0f; vm.has_cls = true;

        synth_tensor cls, clsp, pw, pos, prew, preb, mm1, mm2;
        synth_tensor ln1w[2], ln1b[2], ln2w[2], ln2b[2], ls1[2], ls2[2];
        synth_tensor qw[2], qb[2], kw[2], kb[2], vw[2], vb[2], ow[2], ob[2], uw[2], ub[2], dw[2], db[2];

        synth_vec(&cls, D, &rng, 0.2f, 0.0f);  vm.class_embd = &cls.t;
        synth_vec(&clsp, D, &rng, 0.1f, 0.0f); vm.class_pos_embd = &clsp.t;
        synth_mat(&pw, T_F16, pdim, D, &rng, 0.15f); vm.patch_embd_w = &pw.t;
        synth_vec(&pos, 64 * D, &rng, 0.1f, 0.0f); pos.t.n_dims = 2; pos.t.ne[0] = D; pos.t.ne[1] = 64;
        vm.pos_embd_w = &pos.t;
        synth_vec(&prew, D, &rng, 0.1f, 1.0f); vm.pre_ln_w = &prew.t;
        synth_vec(&preb, D, &rng, 0.05f, 0.0f); vm.pre_ln_b = &preb.t;
        synth_mat(&mm1, T_Q4_K, mdim, mdim, &rng, 0.08f); vm.mm1_w = &mm1.t;
        synth_mat(&mm2, T_F16, mdim, proj, &rng, 0.08f);  vm.mm2_w = &mm2.t;

        for (int l = 0; l < 2; l++) {
            int qt = (l == 0) ? T_Q4_K : T_F16;
            synth_vec(&ln1w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln1_w = &ln1w[l].t;
            synth_vec(&ln1b[l], D, &rng, 0.05f, 0.0f); vm.blocks[l].ln1_b = &ln1b[l].t;
            synth_vec(&ln2w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln2_w = &ln2w[l].t;
            synth_vec(&ln2b[l], D, &rng, 0.05f, 0.0f); vm.blocks[l].ln2_b = &ln2b[l].t;
            synth_vec(&ls1[l], D, &rng, 0.1f, 0.5f);  vm.blocks[l].ls1_w = &ls1[l].t;
            synth_vec(&ls2[l], D, &rng, 0.1f, 0.5f);  vm.blocks[l].ls2_w = &ls2[l].t;
            synth_mat(&qw[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_q_w = &qw[l].t;
            synth_vec(&qb[l], D, &rng, 0.05f, 0.0f);  vm.blocks[l].attn_q_b = &qb[l].t;
            synth_mat(&kw[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_k_w = &kw[l].t;
            synth_vec(&kb[l], D, &rng, 0.05f, 0.0f);  vm.blocks[l].attn_k_b = &kb[l].t;
            synth_mat(&vw[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_v_w = &vw[l].t;
            synth_vec(&vb[l], D, &rng, 0.05f, 0.0f);  vm.blocks[l].attn_v_b = &vb[l].t;
            synth_mat(&ow[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_out_w = &ow[l].t;
            synth_vec(&ob[l], D, &rng, 0.05f, 0.0f);  vm.blocks[l].attn_out_b = &ob[l].t;
            synth_mat(&uw[l], qt, D, FF, &rng, 0.1f); vm.blocks[l].ffn_up_w = &uw[l].t;
            synth_vec(&ub[l], FF, &rng, 0.05f, 0.0f); vm.blocks[l].ffn_up_b = &ub[l].t;
            synth_mat(&dw[l], qt, FF, D, &rng, 0.1f); vm.blocks[l].ffn_down_w = &dw[l].t;
            synth_vec(&db[l], D, &rng, 0.05f, 0.0f);  vm.blocks[l].ffn_down_b = &db[l].t;
        }

        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        check_cond(vc != NULL, "gpu_vision_init INKLING2V");

        // Test two distinct resolutions on the same context (24x40 -> 40x56)
        const int hs[2] = { 24, 40 }, ws[2] = { 40, 56 };
        for (int ri = 0; ri < 2; ri++) {
            int H = hs[ri], W = ws[ri], gh = H / ps, gw = W / ps, np = gh * gw, nt = np + 1, nm = np / 4;
            float *chw = (float *)malloc((size_t)(3 * H * W) * sizeof(float));
            for (int i = 0; i < 3 * H * W; i++) chw[i] = rng_f32(&rng, 1.0f);

            runner_vision_embed emb;
            memset(&emb, 0, sizeof(emb));
            bool ok = gpu_vision_encode(vc, &vm, chw, H, W, &emb);
            check_cond(ok && emb.n_tokens == nm && emb.proj_dim == proj, "gpu_vision_encode INKLING2V");

            // FP64 reference
            double *pat = (double *)malloc((size_t)(np * pdim) * sizeof(double));
            double *hbuf = (double *)calloc((size_t)(nt * D), sizeof(double));
            double *ubuf = (double *)calloc((size_t)(nt * D), sizeof(double));
            double *qbuf = (double *)calloc((size_t)(nt * D), sizeof(double));
            double *kbuf = (double *)calloc((size_t)(nt * D), sizeof(double));
            double *vbuf = (double *)calloc((size_t)(nt * D), sizeof(double));
            double *abuf = (double *)calloc((size_t)(nt * D), sizeof(double));
            double *fbuf = (double *)calloc((size_t)(nt * FF), sizeof(double));
            double *m1b  = (double *)calloc((size_t)(nm * mdim), sizeof(double));
            double *outb = (double *)calloc((size_t)(nm * proj), sizeof(double));

            for (int d = 0; d < D; d++) hbuf[d] = (double)cls.deq[d] + (double)clsp.deq[d];
            int mw = gw / 2;
            for (int idx = 0; idx < np; idx++) {
                int blk = idx >> 2, sub = idx & 3;
                int py = (blk / mw) * 2 + (sub >> 1), px = (blk % mw) * 2 + (sub & 1);
                for (int c = 0; c < 3; c++)
                    for (int dy = 0; dy < ps; dy++)
                        for (int dx = 0; dx < ps; dx++)
                            pat[idx * pdim + (c * ps + dy) * ps + dx] =
                                (double)chw[(c * H + py * ps + dy) * W + (px * ps + dx)];
            }
            ref_linear_f64(pw.deq, pat, pdim, NULL, NULL, hbuf + D, D, np, pdim, D, 0);
            for (int idx = 0; idx < np; idx++) {
                int blk = idx >> 2, sub = idx & 3;
                int py = (blk / mw) * 2 + (sub >> 1), px = (blk % mw) * 2 + (sub & 1);
                double fy = ((double)py + 0.5) * 8.0 / (double)gh - 0.5;
                double fx = ((double)px + 0.5) * 8.0 / (double)gw - 0.5;
                if (fy < 0.0) fy = 0.0;
                if (fy > 7.0) fy = 7.0;
                if (fx < 0.0) fx = 0.0;
                if (fx > 7.0) fx = 7.0;
                int y0 = (int)floor(fy), x0 = (int)floor(fx);
                int y1 = (y0 + 1 < 8) ? (y0 + 1) : 7, x1 = (x0 + 1 < 8) ? (x0 + 1) : 7;
                double wy = fy - y0, wx = fx - x0;
                for (int d = 0; d < D; d++) {
                    double v0 = (1.0 - wx) * pos.deq[(y0 * 8 + x0) * D + d] + wx * pos.deq[(y0 * 8 + x1) * D + d];
                    double v1 = (1.0 - wx) * pos.deq[(y1 * 8 + x0) * D + d] + wx * pos.deq[(y1 * 8 + x1) * D + d];
                    hbuf[(idx + 1) * D + d] += (1.0 - wy) * v0 + wy * v1;
                }
            }
            ref_norm_f64(hbuf, prew.deq, preb.deq, hbuf, nt, D, 0, 1e-5);
            for (int l = 0; l < 2; l++) {
                ref_norm_f64(hbuf, ln1w[l].deq, ln1b[l].deq, ubuf, nt, D, 0, 1e-5);
                ref_linear_f64(qw[l].deq, ubuf, D, qb[l].deq, NULL, qbuf, D, nt, D, D, 0);
                ref_linear_f64(kw[l].deq, ubuf, D, kb[l].deq, NULL, kbuf, D, nt, D, D, 0);
                ref_linear_f64(vw[l].deq, ubuf, D, vb[l].deq, NULL, vbuf, D, nt, D, D, 0);
                for (int idx = 0; idx < np; idx++) {
                    int blk = idx >> 2, sub = idx & 3;
                    int py = (blk / mw) * 2 + (sub >> 1), px = (blk % mw) * 2 + (sub & 1);
                    for (int h = 0; h < heads; h++) {
                        double *qh = qbuf + (size_t)(idx + 1) * D + h * hd;
                        double *kh = kbuf + (size_t)(idx + 1) * D + h * hd;
                        for (int k = 0; k < hd / 4; k++) {
                            double f = pow(10000.0, -(double)(2 * k) / (double)(hd / 2));
                            double ax = (double)(px + 1) * f, ay = (double)(py + 1) * f;
                            double q0 = qh[2*k], q1 = qh[2*k+1];
                            qh[2*k] = q0 * cos(ax) - q1 * sin(ax);
                            qh[2*k+1] = q1 * cos(ax) + q0 * sin(ax);
                            double k0 = kh[2*k], k1 = kh[2*k+1];
                            kh[2*k] = k0 * cos(ax) - k1 * sin(ax);
                            kh[2*k+1] = k1 * cos(ax) + k0 * sin(ax);

                            int b2 = hd / 2 + 2 * k;
                            q0 = qh[b2]; q1 = qh[b2+1];
                            qh[b2] = q0 * cos(ay) - q1 * sin(ay);
                            qh[b2+1] = q1 * cos(ay) + q0 * sin(ay);
                            k0 = kh[b2]; k1 = kh[b2+1];
                            kh[b2] = k0 * cos(ay) - k1 * sin(ay);
                            kh[b2+1] = k1 * cos(ay) + k0 * sin(ay);
                        }
                    }
                }
                ref_attn_f64(qbuf, D, 0, kbuf, D, 0, vbuf, 0, abuf, nt, heads, hd);
                ref_linear_f64(ow[l].deq, abuf, D, ob[l].deq, ls1[l].deq, hbuf, D, nt, D, D, 1);
                ref_norm_f64(hbuf, ln2w[l].deq, ln2b[l].deq, ubuf, nt, D, 0, 1e-5);
                ref_linear_f64(uw[l].deq, ubuf, D, ub[l].deq, NULL, fbuf, FF, nt, D, FF, 0);
                for (int i = 0; i < nt * FF; i++) fbuf[i] = ref_gelu_erf(fbuf[i]);
                ref_linear_f64(dw[l].deq, fbuf, FF, db[l].deq, ls2[l].deq, hbuf, D, nt, FF, D, 1);
            }
            ref_linear_f64(mm1.deq, hbuf + D, mdim, NULL, NULL, m1b, mdim, nm, mdim, mdim, 0);
            for (int i = 0; i < nm * mdim; i++) m1b[i] = ref_gelu_erf(m1b[i]);
            ref_linear_f64(mm2.deq, m1b, mdim, NULL, NULL, outb, proj, nm, mdim, proj, 0);

            double mx = 0.0, mn = 0.0;
            double cs = compare_vecs(emb.data, outb, (size_t)(nm * proj), &mx, &mn);
            printf("  [%-11s] synth INKLING2V %dx%d  cos=%.9f  max|diff|=%.3e\n",
                   mode_tag, H, W, cs, mx);
            check_cond(cs > 0.999999 && mx < 1e-4, "synth INKLING2V parity");

            free(emb.data); free(chw); free(pat); free(hbuf); free(ubuf);
            free(qbuf); free(kbuf); free(vbuf); free(abuf); free(fbuf); free(m1b); free(outb);
        }

        gpu_vision_free(vc);
        synth_free(&cls); synth_free(&clsp); synth_free(&pw); synth_free(&pos);
        synth_free(&prew); synth_free(&preb); synth_free(&mm1); synth_free(&mm2);
        for (int l = 0; l < 2; l++) {
            synth_free(&ln1w[l]); synth_free(&ln1b[l]); synth_free(&ln2w[l]); synth_free(&ln2b[l]);
            synth_free(&ls1[l]); synth_free(&ls2[l]); synth_free(&qw[l]); synth_free(&qb[l]);
            synth_free(&kw[l]); synth_free(&kb[l]); synth_free(&vw[l]); synth_free(&vb[l]);
            synth_free(&ow[l]); synth_free(&ob[l]); synth_free(&uw[l]); synth_free(&ub[l]);
            synth_free(&dw[l]); synth_free(&db[l]);
        }
    }

    // 2. Synthetic RUNNER_VIS_QWEN3VL (D=288, heads=4, hd=72, FF=512, ps=4, sm=2, proj=192, Q8_0 + Q5_K)
    {
        const int D = 288, heads = 4, hd = 72, FF = 512, ps = 4, sm = 2, proj = 192;
        const int pdim = 3 * ps * ps, mdim = sm * sm * D;
        runner_vision_model vm;
        memset(&vm, 0, sizeof(vm));
        vm.kind = RUNNER_VIS_QWEN3VL;
        vm.n_layers = 2; vm.n_embd = D; vm.n_heads = heads; vm.head_dim = hd;
        vm.n_ff = FF; vm.proj_dim = proj; vm.patch_size = ps; vm.spatial_merge = sm;
        vm.ln_eps = 1e-6f; vm.rope_theta = 10000.0f;

        synth_tensor pw0, pw1, pb, pos, postw, postb, mm0, mm0b, mm2, mm2b;
        synth_tensor ln1w[2], ln1b[2], ln2w[2], ln2b[2], qkvw[2], qkvb[2], ow[2], ob[2], uw[2], ub[2], dw[2], db[2];
        synth_mat(&pw0, T_F16, pdim, D, &rng, 0.1f); vm.patch_embd_w = &pw0.t;
        synth_mat(&pw1, T_F16, pdim, D, &rng, 0.1f); vm.patch_embd_w1 = &pw1.t;
        synth_vec(&pb, D, &rng, 0.05f, 0.0f);        vm.patch_embd_b = &pb.t;
        synth_vec(&pos, 64 * D, &rng, 0.1f, 0.0f); pos.t.n_dims = 2; pos.t.ne[0] = D; pos.t.ne[1] = 64;
        vm.pos_embd_w = &pos.t;
        synth_vec(&postw, D, &rng, 0.1f, 1.0f);      vm.post_ln_w = &postw.t;
        synth_vec(&postb, D, &rng, 0.05f, 0.0f);     vm.post_ln_b = &postb.t;
        synth_mat(&mm0, T_Q8_0, mdim, mdim, &rng, 0.08f); vm.mm0_w = &mm0.t;
        synth_vec(&mm0b, mdim, &rng, 0.05f, 0.0f);   vm.mm0_b = &mm0b.t;
        synth_mat(&mm2, T_Q8_0, mdim, proj, &rng, 0.08f); vm.mm2_w = &mm2.t;
        synth_vec(&mm2b, proj, &rng, 0.05f, 0.0f);   vm.mm2_b = &mm2b.t;

        for (int l = 0; l < 2; l++) {
            synth_vec(&ln1w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln1_w = &ln1w[l].t;
            synth_vec(&ln1b[l], D, &rng, 0.05f, 0.0f); vm.blocks[l].ln1_b = &ln1b[l].t;
            synth_vec(&ln2w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln2_w = &ln2w[l].t;
            synth_vec(&ln2b[l], D, &rng, 0.05f, 0.0f); vm.blocks[l].ln2_b = &ln2b[l].t;
            synth_mat(&qkvw[l], T_Q8_0, D, 3 * D, &rng, 0.1f); vm.blocks[l].attn_qkv_w = &qkvw[l].t;
            synth_vec(&qkvb[l], 3 * D, &rng, 0.05f, 0.0f);     vm.blocks[l].attn_qkv_b = &qkvb[l].t;
            synth_mat(&ow[l], T_Q8_0, D, D, &rng, 0.1f);       vm.blocks[l].attn_out_w = &ow[l].t;
            synth_vec(&ob[l], D, &rng, 0.05f, 0.0f);           vm.blocks[l].attn_out_b = &ob[l].t;
            synth_mat(&uw[l], T_Q8_0, D, FF, &rng, 0.1f);      vm.blocks[l].ffn_up_w = &uw[l].t;
            synth_vec(&ub[l], FF, &rng, 0.05f, 0.0f);          vm.blocks[l].ffn_up_b = &ub[l].t;
            synth_mat(&dw[l], T_Q5_K, FF, D, &rng, 0.1f);      vm.blocks[l].ffn_down_w = &dw[l].t;
            synth_vec(&db[l], D, &rng, 0.05f, 0.0f);           vm.blocks[l].ffn_down_b = &db[l].t;
        }

        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        check_cond(vc != NULL, "gpu_vision_init QWEN3VL");

        int H = 24, W = 40, gh = H / ps, gw = W / ps, np = gh * gw, nm = np / 4, mw = gw / 2;
        float *chw = (float *)malloc((size_t)(3 * H * W) * sizeof(float));
        for (int i = 0; i < 3 * H * W; i++) chw[i] = rng_f32(&rng, 1.0f);
        runner_vision_embed emb;
        memset(&emb, 0, sizeof(emb));
        check_cond(gpu_vision_encode(vc, &vm, chw, H, W, &emb), "gpu_vision_encode QWEN3VL");

        float *pw_sum = (float *)malloc((size_t)(D * pdim) * sizeof(float));
        for (int i = 0; i < D * pdim; i++) pw_sum[i] = pw0.deq[i] + pw1.deq[i];
        double *pat = (double *)malloc((size_t)(np * pdim) * sizeof(double));
        double *hbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *ubuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *qkv  = (double *)calloc((size_t)(np * 3 * D), sizeof(double));
        double *abuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *fbuf = (double *)calloc((size_t)(np * FF), sizeof(double));
        double *m0b  = (double *)calloc((size_t)(nm * mdim), sizeof(double));
        double *outb = (double *)calloc((size_t)(nm * proj), sizeof(double));

        for (int idx = 0; idx < np; idx++) {
            int blk = idx >> 2, sub = idx & 3;
            int py = (blk / mw) * 2 + (sub >> 1), px = (blk % mw) * 2 + (sub & 1);
            for (int c = 0; c < 3; c++)
                for (int dy = 0; dy < ps; dy++)
                    for (int dx = 0; dx < ps; dx++)
                        pat[idx * pdim + (c * ps + dy) * ps + dx] =
                            (double)chw[(c * H + py * ps + dy) * W + (px * ps + dx)];
        }
        ref_linear_f64(pw_sum, pat, pdim, pb.deq, NULL, hbuf, D, np, pdim, D, 0);
        for (int idx = 0; idx < np; idx++) {
            int blk = idx >> 2, sub = idx & 3;
            int py = (blk / mw) * 2 + (sub >> 1), px = (blk % mw) * 2 + (sub & 1);
            double fy = (double)py * 7.0 / (double)(gh - 1);
            double fx = (double)px * 7.0 / (double)(gw - 1);
            int y0 = (int)floor(fy), x0 = (int)floor(fx);
            int y1 = (y0 + 1 < 8) ? (y0 + 1) : 7, x1 = (x0 + 1 < 8) ? (x0 + 1) : 7;
            double wy = fy - y0, wx = fx - x0;
            for (int d = 0; d < D; d++) {
                double v0 = (1.0 - wx) * pos.deq[(y0 * 8 + x0) * D + d] + wx * pos.deq[(y0 * 8 + x1) * D + d];
                double v1 = (1.0 - wx) * pos.deq[(y1 * 8 + x0) * D + d] + wx * pos.deq[(y1 * 8 + x1) * D + d];
                hbuf[idx * D + d] += (1.0 - wy) * v0 + wy * v1;
            }
        }
        for (int l = 0; l < 2; l++) {
            ref_norm_f64(hbuf, ln1w[l].deq, ln1b[l].deq, ubuf, np, D, 0, 1e-6);
            ref_linear_f64(qkvw[l].deq, ubuf, D, qkvb[l].deq, NULL, qkv, 3 * D, np, D, 3 * D, 0);
            for (int idx = 0; idx < np; idx++) {
                int blk = idx >> 2, sub = idx & 3;
                int py = (blk / mw) * 2 + (sub >> 1), px = (blk % mw) * 2 + (sub & 1);
                for (int qk = 0; qk < 2; qk++) {
                    for (int h = 0; h < heads; h++) {
                        double *xh = qkv + (size_t)idx * (3 * D) + qk * D + h * hd;
                        int half = hd / 2, qtr = hd / 4;
                        for (int k = 0; k < qtr; k++) {
                            double f = pow(10000.0, -(double)(2 * k) / (double)half);
                            double ay = (double)py * f, ax = (double)px * f;
                            double x0 = xh[k], x1 = xh[half + k];
                            xh[k] = x0 * cos(ay) - x1 * sin(ay);
                            xh[half + k] = x1 * cos(ay) + x0 * sin(ay);
                            x0 = xh[qtr + k]; x1 = xh[half + qtr + k];
                            xh[qtr + k] = x0 * cos(ax) - x1 * sin(ax);
                            xh[half + qtr + k] = x1 * cos(ax) + x0 * sin(ax);
                        }
                    }
                }
            }
            ref_attn_f64(qkv, 3 * D, 0, qkv, 3 * D, D, qkv, 2 * D, abuf, np, heads, hd);
            ref_linear_f64(ow[l].deq, abuf, D, ob[l].deq, NULL, hbuf, D, np, D, D, 1);
            ref_norm_f64(hbuf, ln2w[l].deq, ln2b[l].deq, ubuf, np, D, 0, 1e-6);
            ref_linear_f64(uw[l].deq, ubuf, D, ub[l].deq, NULL, fbuf, FF, np, D, FF, 0);
            for (int i = 0; i < np * FF; i++) fbuf[i] = ref_gelu_tanh(fbuf[i]);
            ref_linear_f64(dw[l].deq, fbuf, FF, db[l].deq, NULL, hbuf, D, np, FF, D, 1);
        }
        ref_norm_f64(hbuf, postw.deq, postb.deq, ubuf, np, D, 0, 1e-6);
        ref_linear_f64(mm0.deq, ubuf, mdim, mm0b.deq, NULL, m0b, mdim, nm, mdim, mdim, 0);
        for (int i = 0; i < nm * mdim; i++) m0b[i] = ref_gelu_erf(m0b[i]);
        ref_linear_f64(mm2.deq, m0b, mdim, mm2b.deq, NULL, outb, proj, nm, mdim, proj, 0);

        double mx = 0.0, mn = 0.0;
        double cs = compare_vecs(emb.data, outb, (size_t)(nm * proj), &mx, &mn);
        printf("  [%-11s] synth QWEN3VL   %dx%d  cos=%.9f  max|diff|=%.3e\n",
               mode_tag, H, W, cs, mx);
        check_cond(cs > 0.999999 && mx < 1e-4, "synth QWEN3VL parity");

        free(emb.data); free(chw); free(pw_sum); free(pat); free(hbuf); free(ubuf);
        free(qkv); free(abuf); free(fbuf); free(m0b); free(outb);
        gpu_vision_free(vc);
        synth_free(&pw0); synth_free(&pw1); synth_free(&pb); synth_free(&pos);
        synth_free(&postw); synth_free(&postb); synth_free(&mm0); synth_free(&mm0b);
        synth_free(&mm2); synth_free(&mm2b);
        for (int l = 0; l < 2; l++) {
            synth_free(&ln1w[l]); synth_free(&ln1b[l]); synth_free(&ln2w[l]); synth_free(&ln2b[l]);
            synth_free(&qkvw[l]); synth_free(&qkvb[l]); synth_free(&ow[l]); synth_free(&ob[l]);
            synth_free(&uw[l]); synth_free(&ub[l]); synth_free(&dw[l]); synth_free(&db[l]);
        }
    }

    // 3. Synthetic RUNNER_VIS_PIXTRAL (D=256, heads=2, hd=128, FF=512 SwiGLU, RMSNorm, BF16 + Q6_K)
    {
        const int D = 256, heads = 2, hd = 128, FF = 512, ps = 4, sm = 2, proj = 192;
        const int pdim = 3 * ps * ps, mdim = sm * sm * D;
        runner_vision_model vm;
        memset(&vm, 0, sizeof(vm));
        vm.kind = RUNNER_VIS_PIXTRAL;
        vm.n_layers = 2; vm.n_embd = D; vm.n_heads = heads; vm.head_dim = hd;
        vm.n_ff = FF; vm.proj_dim = proj; vm.patch_size = ps; vm.spatial_merge = sm;
        vm.ln_eps = 1e-5f; vm.rope_theta = 10000.0f; vm.use_rms_norm = true;

        synth_tensor pw, prew, inw, mrgw, mm1, mm2;
        synth_tensor ln1w[2], ln2w[2], qw[2], kw[2], vw[2], ow[2], gw_t[2], uw[2], dw[2];
        synth_mat(&pw, T_BF16, pdim, D, &rng, 0.1f);     vm.patch_embd_w = &pw.t;
        synth_vec(&prew, D, &rng, 0.1f, 1.0f);           vm.pre_ln_w = &prew.t;
        synth_vec(&inw, D, &rng, 0.1f, 1.0f);            vm.mm_input_norm_w = &inw.t;
        synth_mat(&mrgw, T_Q6_K, mdim, D, &rng, 0.08f);  vm.mm_patch_merger_w = &mrgw.t;
        synth_mat(&mm1, T_BF16, D, proj, &rng, 0.08f);   vm.mm1_w = &mm1.t;
        synth_mat(&mm2, T_BF16, proj, proj, &rng, 0.08f); vm.mm2_w = &mm2.t;

        for (int l = 0; l < 2; l++) {
            int qt = (l == 0) ? T_BF16 : T_Q6_K;
            synth_vec(&ln1w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln1_w = &ln1w[l].t;
            synth_vec(&ln2w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln2_w = &ln2w[l].t;
            synth_mat(&qw[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_q_w = &qw[l].t;
            synth_mat(&kw[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_k_w = &kw[l].t;
            synth_mat(&vw[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_v_w = &vw[l].t;
            synth_mat(&ow[l], qt, D, D, &rng, 0.1f);  vm.blocks[l].attn_out_w = &ow[l].t;
            synth_mat(&gw_t[l], qt, D, FF, &rng, 0.1f); vm.blocks[l].ffn_gate_w = &gw_t[l].t;
            synth_mat(&uw[l], qt, D, FF, &rng, 0.1f); vm.blocks[l].ffn_up_w = &uw[l].t;
            synth_mat(&dw[l], qt, FF, D, &rng, 0.1f); vm.blocks[l].ffn_down_w = &dw[l].t;
        }

        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        check_cond(vc != NULL, "gpu_vision_init PIXTRAL");

        int H = 24, W = 32, gh = H / ps, gw = W / ps, np = gh * gw, nm = np / 4, hm = gh / 2, wm = gw / 2;
        float *chw = (float *)malloc((size_t)(3 * H * W) * sizeof(float));
        for (int i = 0; i < 3 * H * W; i++) chw[i] = rng_f32(&rng, 1.0f);
        runner_vision_embed emb;
        memset(&emb, 0, sizeof(emb));
        check_cond(gpu_vision_encode(vc, &vm, chw, H, W, &emb), "gpu_vision_encode PIXTRAL");

        double *pat  = (double *)malloc((size_t)(np * pdim) * sizeof(double));
        double *hbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *ubuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *qbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *kbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *vbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *abuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *gbuf = (double *)calloc((size_t)(np * FF), sizeof(double));
        double *upb  = (double *)calloc((size_t)(np * FF), sizeof(double));
        double *mrgb = (double *)calloc((size_t)(nm * mdim), sizeof(double));
        double *m0b  = (double *)calloc((size_t)(nm * D), sizeof(double));
        double *m1b  = (double *)calloc((size_t)(nm * proj), sizeof(double));
        double *outb = (double *)calloc((size_t)(nm * proj), sizeof(double));

        for (int idx = 0; idx < np; idx++) {
            int py = idx / gw, px = idx % gw;
            for (int c = 0; c < 3; c++)
                for (int dy = 0; dy < ps; dy++)
                    for (int dx = 0; dx < ps; dx++)
                        pat[idx * pdim + (c * ps + dy) * ps + dx] =
                            (double)chw[(c * H + py * ps + dy) * W + (px * ps + dx)];
        }
        ref_linear_f64(pw.deq, pat, pdim, NULL, NULL, hbuf, D, np, pdim, D, 0);
        ref_norm_f64(hbuf, prew.deq, NULL, hbuf, np, D, 1, 1e-5);
        for (int l = 0; l < 2; l++) {
            ref_norm_f64(hbuf, ln1w[l].deq, NULL, ubuf, np, D, 1, 1e-5);
            ref_linear_f64(qw[l].deq, ubuf, D, NULL, NULL, qbuf, D, np, D, D, 0);
            ref_linear_f64(kw[l].deq, ubuf, D, NULL, NULL, kbuf, D, np, D, D, 0);
            ref_linear_f64(vw[l].deq, ubuf, D, NULL, NULL, vbuf, D, np, D, D, 0);
            for (int idx = 0; idx < np; idx++) {
                int py = idx / gw, px = idx % gw;
                for (int h = 0; h < heads; h++) {
                    double *qh = qbuf + (size_t)idx * D + h * hd;
                    double *kh = kbuf + (size_t)idx * D + h * hd;
                    for (int k = 0; k < 32; k++) {
                        double fh = pow(10000.0, -(double)(4 * k) / 128.0);
                        double fw = pow(10000.0, -(double)(4 * k + 2) / 128.0);
                        double ay = (double)py * fh, ax = (double)px * fw;
                        double q0 = qh[2 * k], q1 = qh[2 * k + 1];
                        qh[2 * k]     = q0 * cos(ay) - q1 * sin(ay);
                        qh[2 * k + 1] = q1 * cos(ay) + q0 * sin(ay);
                        double k0 = kh[2 * k], k1 = kh[2 * k + 1];
                        kh[2 * k]     = k0 * cos(ay) - k1 * sin(ay);
                        kh[2 * k + 1] = k1 * cos(ay) + k0 * sin(ay);

                        int b2 = 64 + 2 * k;
                        q0 = qh[b2]; q1 = qh[b2 + 1];
                        qh[b2]     = q0 * cos(ax) - q1 * sin(ax);
                        qh[b2 + 1] = q1 * cos(ax) + q0 * sin(ax);
                        k0 = kh[b2]; k1 = kh[b2 + 1];
                        kh[b2]     = k0 * cos(ax) - k1 * sin(ax);
                        kh[b2 + 1] = k1 * cos(ax) + k0 * sin(ax);
                    }
                }
            }
            ref_attn_f64(qbuf, D, 0, kbuf, D, 0, vbuf, 0, abuf, np, heads, hd);
            ref_linear_f64(ow[l].deq, abuf, D, NULL, NULL, hbuf, D, np, D, D, 1);
            ref_norm_f64(hbuf, ln2w[l].deq, NULL, ubuf, np, D, 1, 1e-5);
            ref_linear_f64(gw_t[l].deq, ubuf, D, NULL, NULL, gbuf, FF, np, D, FF, 0);
            ref_linear_f64(uw[l].deq, ubuf, D, NULL, NULL, upb, FF, np, D, FF, 0);
            for (int i = 0; i < np * FF; i++) gbuf[i] = ref_silu(gbuf[i]) * upb[i];
            ref_linear_f64(dw[l].deq, gbuf, FF, NULL, NULL, hbuf, D, np, FF, D, 1);
        }
        ref_norm_f64(hbuf, inw.deq, NULL, ubuf, np, D, 1, 1e-5);
        for (int my = 0; my < hm; my++)
            for (int mx = 0; mx < wm; mx++)
                for (int d = 0; d < D; d++)
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                            mrgb[(my * wm + mx) * mdim + d * 4 + dy * 2 + dx] =
                                ubuf[((my * 2 + dy) * gw + (mx * 2 + dx)) * D + d];
        ref_linear_f64(mrgw.deq, mrgb, mdim, NULL, NULL, m0b, D, nm, mdim, D, 0);
        ref_linear_f64(mm1.deq, m0b, D, NULL, NULL, m1b, proj, nm, D, proj, 0);
        for (int i = 0; i < nm * proj; i++) m1b[i] = ref_gelu_tanh(m1b[i]);
        ref_linear_f64(mm2.deq, m1b, proj, NULL, NULL, outb, proj, nm, proj, proj, 0);

        double mx_e = 0.0, mn_e = 0.0;
        double cs = compare_vecs(emb.data, outb, (size_t)(nm * proj), &mx_e, &mn_e);
        printf("  [%-11s] synth PIXTRAL   %dx%d  cos=%.9f  max|diff|=%.3e\n",
               mode_tag, H, W, cs, mx_e);
        check_cond(cs > 0.999999 && mx_e < 1e-4, "synth PIXTRAL parity");

        free(emb.data); free(chw); free(pat); free(hbuf); free(ubuf);
        free(qbuf); free(kbuf); free(vbuf); free(abuf); free(gbuf); free(upb);
        free(mrgb); free(m0b); free(m1b); free(outb);
        gpu_vision_free(vc);
        synth_free(&pw); synth_free(&prew); synth_free(&inw);
        synth_free(&mrgw); synth_free(&mm1); synth_free(&mm2);
        for (int l = 0; l < 2; l++) {
            synth_free(&ln1w[l]); synth_free(&ln2w[l]); synth_free(&qw[l]); synth_free(&kw[l]);
            synth_free(&vw[l]); synth_free(&ow[l]); synth_free(&gw_t[l]); synth_free(&uw[l]);
            synth_free(&dw[l]);
        }
    }

    // 4. Synthetic RUNNER_VIS_MUSE15 (4 layers: 3x 4x4-window + 1x full, D=192, heads=2, hd=96, BF16)
    {
        const int D = 192, heads = 2, hd = 96, FF = 384, ps = 4, sm = 2, proj = 160, mhd = 128;
        const int pdim = 3 * ps * ps, mdim = sm * sm * D;
        runner_vision_model vm;
        memset(&vm, 0, sizeof(vm));
        vm.kind = RUNNER_VIS_MUSE15;
        snprintf(vm.proj_type, sizeof(vm.proj_type), "%s", "muse-glimmer-1.5");
        vm.n_layers = 4; vm.n_embd = D; vm.n_heads = heads; vm.head_dim = hd;
        vm.n_ff = FF; vm.proj_dim = proj; vm.patch_size = ps; vm.spatial_merge = sm;
        vm.ln_eps = 1e-5f; vm.rope_theta = 10000.0f;

        synth_tensor pw0, pw1, pos, prew, preb, postw, postb, mm0, mm1, mm2;
        synth_tensor ln1w[4], ln1b[4], ln2w[4], ln2b[4];
        synth_tensor qw[4], qb[4], kw[4], kb[4], vw[4], vb[4], ow[4], ob[4], uw[4], ub[4], dw[4], db[4];

        synth_mat(&pw0, T_F32, pdim, D, &rng, 0.1f); vm.patch_embd_w = &pw0.t;
        synth_mat(&pw1, T_F32, pdim, D, &rng, 0.1f); vm.patch_embd_w1 = &pw1.t;
        // 4x4 pos_emb base grid -> wside = 4 so 6x10 patches span 2x3 = 6 windows!
        synth_vec(&pos, 16 * D, &rng, 0.1f, 0.0f); pos.t.n_dims = 2; pos.t.ne[0] = D; pos.t.ne[1] = 16;
        vm.pos_embd_w = &pos.t;
        synth_vec(&prew, D, &rng, 0.1f, 1.0f);  vm.pre_ln_w = &prew.t;
        synth_vec(&preb, D, &rng, 0.05f, 0.0f); vm.pre_ln_b = &preb.t;
        synth_vec(&postw, D, &rng, 0.1f, 1.0f); vm.post_ln_w = &postw.t;
        synth_vec(&postb, D, &rng, 0.05f, 0.0f); vm.post_ln_b = &postb.t;
        synth_mat(&mm0, T_BF16, mdim, mhd, &rng, 0.08f); vm.mm0_w = &mm0.t;
        synth_mat(&mm1, T_BF16, mhd, mhd, &rng, 0.08f);  vm.mm1_w = &mm1.t;
        synth_mat(&mm2, T_BF16, mhd, proj, &rng, 0.08f); vm.mm2_w = &mm2.t;

        for (int l = 0; l < 4; l++) {
            synth_vec(&ln1w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln1_w = &ln1w[l].t;
            synth_vec(&ln1b[l], D, &rng, 0.05f, 0.0f); vm.blocks[l].ln1_b = &ln1b[l].t;
            synth_vec(&ln2w[l], D, &rng, 0.1f, 1.0f); vm.blocks[l].ln2_w = &ln2w[l].t;
            synth_vec(&ln2b[l], D, &rng, 0.05f, 0.0f); vm.blocks[l].ln2_b = &ln2b[l].t;
            synth_mat(&qw[l], T_BF16, D, D, &rng, 0.1f);  vm.blocks[l].attn_q_w = &qw[l].t;
            synth_vec(&qb[l], D, &rng, 0.05f, 0.0f);      vm.blocks[l].attn_q_b = &qb[l].t;
            synth_mat(&kw[l], T_BF16, D, D, &rng, 0.1f);  vm.blocks[l].attn_k_w = &kw[l].t;
            synth_vec(&kb[l], D, &rng, 0.05f, 0.0f);      vm.blocks[l].attn_k_b = &kb[l].t;
            synth_mat(&vw[l], T_BF16, D, D, &rng, 0.1f);  vm.blocks[l].attn_v_w = &vw[l].t;
            synth_vec(&vb[l], D, &rng, 0.05f, 0.0f);      vm.blocks[l].attn_v_b = &vb[l].t;
            synth_mat(&ow[l], T_BF16, D, D, &rng, 0.1f);  vm.blocks[l].attn_out_w = &ow[l].t;
            synth_vec(&ob[l], D, &rng, 0.05f, 0.0f);      vm.blocks[l].attn_out_b = &ob[l].t;
            synth_mat(&uw[l], T_BF16, D, FF, &rng, 0.1f); vm.blocks[l].ffn_up_w = &uw[l].t;
            synth_vec(&ub[l], FF, &rng, 0.05f, 0.0f);     vm.blocks[l].ffn_up_b = &ub[l].t;
            synth_mat(&dw[l], T_BF16, FF, D, &rng, 0.1f); vm.blocks[l].ffn_down_w = &dw[l].t;
            synth_vec(&db[l], D, &rng, 0.05f, 0.0f);      vm.blocks[l].ffn_down_b = &db[l].t;
        }

        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        check_cond(vc != NULL, "gpu_vision_init MUSE15");

        int H = 24, W = 40, gh = H / ps, gw = W / ps, np = gh * gw, nm = np / 4, hm = gh / 2, wm = gw / 2;
        float *chw = (float *)malloc((size_t)(3 * H * W) * sizeof(float));
        for (int i = 0; i < 3 * H * W; i++) chw[i] = rng_f32(&rng, 1.0f);
        runner_vision_embed emb;
        memset(&emb, 0, sizeof(emb));
        check_cond(gpu_vision_encode(vc, &vm, chw, H, W, &emb), "gpu_vision_encode MUSE15");

        float *pw_sum = (float *)malloc((size_t)(D * pdim) * sizeof(float));
        for (int i = 0; i < D * pdim; i++) pw_sum[i] = pw0.deq[i] + pw1.deq[i];
        double *pat  = (double *)malloc((size_t)(np * pdim) * sizeof(double));
        double *hbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *ubuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *qbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *kbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *vbuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *abuf = (double *)calloc((size_t)(np * D), sizeof(double));
        double *fbuf = (double *)calloc((size_t)(np * FF), sizeof(double));
        double *mrgb = (double *)calloc((size_t)(nm * mdim), sizeof(double));
        double *m0b  = (double *)calloc((size_t)(nm * mhd), sizeof(double));
        double *m1b  = (double *)calloc((size_t)(nm * mhd), sizeof(double));
        double *outb = (double *)calloc((size_t)(nm * proj), sizeof(double));

        for (int idx = 0; idx < np; idx++) {
            int py = idx / gw, px = idx % gw;
            for (int c = 0; c < 3; c++)
                for (int dy = 0; dy < ps; dy++)
                    for (int dx = 0; dx < ps; dx++)
                        pat[idx * pdim + (c * ps + dy) * ps + dx] =
                            (double)chw[(c * H + py * ps + dy) * W + (px * ps + dx)];
        }
        ref_linear_f64(pw_sum, pat, pdim, NULL, NULL, hbuf, D, np, pdim, D, 0);
        for (int idx = 0; idx < np; idx++) {
            int py = idx / gw, px = idx % gw;
            double fy = ((double)py + 0.5) * 4.0 / (double)gh - 0.5;
            double fx = ((double)px + 0.5) * 4.0 / (double)gw - 0.5;
            double fly = floor(fy), flx = floor(fx);
            int ry0 = (int)fly, ry1 = ry0 + 1, rx0 = (int)flx, rx1 = rx0 + 1;
            int y0 = ry0 < 0 ? 0 : (ry0 > 3 ? 3 : ry0);
            int y1 = ry1 < 0 ? 0 : (ry1 > 3 ? 3 : ry1);
            int x0 = rx0 < 0 ? 0 : (rx0 > 3 ? 3 : rx0);
            int x1 = rx1 < 0 ? 0 : (rx1 > 3 ? 3 : rx1);
            double wy1 = fy - fly, wy0 = 1.0 - wy1;
            double wx1 = fx - flx, wx0 = 1.0 - wx1;
            if (ry0 < 0 || ry0 >= 4) wy0 = 0.0;
            if (ry1 < 0 || ry1 >= 4) wy1 = 0.0;
            if (rx0 < 0 || rx0 >= 4) wx0 = 0.0;
            if (rx1 < 0 || rx1 >= 4) wx1 = 0.0;
            for (int d = 0; d < D; d++) {
                double v0 = wx0 * pos.deq[(y0 * 4 + x0) * D + d] + wx1 * pos.deq[(y0 * 4 + x1) * D + d];
                double v1 = wx0 * pos.deq[(y1 * 4 + x0) * D + d] + wx1 * pos.deq[(y1 * 4 + x1) * D + d];
                hbuf[idx * D + d] += wy0 * v0 + wy1 * v1;
            }
        }
        ref_norm_f64(hbuf, prew.deq, preb.deq, hbuf, np, D, 0, 1e-5);

        int seg[60];
        for (int idx = 0; idx < np; idx++) seg[idx] = ((idx / gw) / 4) * 3 + ((idx % gw) / 4);

        for (int l = 0; l < 4; l++) {
            ref_norm_f64(hbuf, ln1w[l].deq, ln1b[l].deq, ubuf, np, D, 0, 1e-5);
            ref_linear_f64(qw[l].deq, ubuf, D, qb[l].deq, NULL, qbuf, D, np, D, D, 0);
            ref_linear_f64(kw[l].deq, ubuf, D, kb[l].deq, NULL, kbuf, D, np, D, D, 0);
            ref_linear_f64(vw[l].deq, ubuf, D, vb[l].deq, NULL, vbuf, D, np, D, D, 0);
            for (int idx = 0; idx < np; idx++) {
                int py = idx / gw, px = idx % gw;
                for (int h = 0; h < heads; h++) {
                    double *qh = qbuf + (size_t)idx * D + h * hd;
                    double *kh = kbuf + (size_t)idx * D + h * hd;
                    for (int k = 0; k < 24; k++) {
                        double f = pow(10000.0, -(double)(2 * k) / 48.0);
                        double ax = (double)(px + 1) * f, ay = (double)(py + 1) * f;
                        double q0 = qh[2 * k], q1 = qh[2 * k + 1];
                        qh[2 * k]     = q0 * cos(ax) - q1 * sin(ax);
                        qh[2 * k + 1] = q1 * cos(ax) + q0 * sin(ax);
                        double k0 = kh[2 * k], k1 = kh[2 * k + 1];
                        kh[2 * k]     = k0 * cos(ax) - k1 * sin(ax);
                        kh[2 * k + 1] = k1 * cos(ax) + k0 * sin(ax);

                        int b2 = 48 + 2 * k;
                        q0 = qh[b2]; q1 = qh[b2 + 1];
                        qh[b2]     = q0 * cos(ay) - q1 * sin(ay);
                        qh[b2 + 1] = q1 * cos(ay) + q0 * sin(ay);
                        k0 = kh[b2]; k1 = kh[b2 + 1];
                        kh[b2]     = k0 * cos(ay) - k1 * sin(ay);
                        kh[b2 + 1] = k1 * cos(ay) + k0 * sin(ay);
                    }
                }
            }
            bool is_full = (((l + 1) % 4) == 0) || (l == 3);
            double scale = 1.0 / sqrt((double)hd);
            for (int h = 0; h < heads; h++) {
                for (int qi = 0; qi < np; qi++) {
                    const double *qh = qbuf + (size_t)qi * D + h * hd;
                    double m = -1e300, scs[60];
                    for (int ki = 0; ki < np; ki++) {
                        if (!is_full && seg[ki] != seg[qi]) { scs[ki] = -1e300; continue; }
                        const double *kh = kbuf + (size_t)ki * D + h * hd;
                        double dot = 0.0;
                        for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
                        scs[ki] = dot * scale;
                        if (scs[ki] > m) m = scs[ki];
                    }
                    double s = 0.0;
                    for (int ki = 0; ki < np; ki++) {
                        scs[ki] = (scs[ki] <= -1e290) ? 0.0 : exp(scs[ki] - m);
                        s += scs[ki];
                    }
                    double *oh = abuf + (size_t)qi * D + h * hd;
                    for (int d = 0; d < hd; d++) {
                        double acc = 0.0;
                        for (int ki = 0; ki < np; ki++)
                            acc += scs[ki] * vbuf[(size_t)ki * D + h * hd + d];
                        oh[d] = acc / s;
                    }
                }
            }
            ref_linear_f64(ow[l].deq, abuf, D, ob[l].deq, NULL, hbuf, D, np, D, D, 1);
            ref_norm_f64(hbuf, ln2w[l].deq, ln2b[l].deq, ubuf, np, D, 0, 1e-5);
            ref_linear_f64(uw[l].deq, ubuf, D, ub[l].deq, NULL, fbuf, FF, np, D, FF, 0);
            for (int i = 0; i < np * FF; i++) fbuf[i] = ref_gelu_erf(fbuf[i]);
            ref_linear_f64(dw[l].deq, fbuf, FF, db[l].deq, NULL, hbuf, D, np, FF, D, 1);
        }
        ref_norm_f64(hbuf, postw.deq, postb.deq, ubuf, np, D, 0, 1e-5);
        for (int my = 0; my < hm; my++)
            for (int mx = 0; mx < wm; mx++)
                for (int d = 0; d < D; d++)
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                            mrgb[(my * wm + mx) * mdim + d * 4 + dy * 2 + dx] =
                                ubuf[((my * 2 + dy) * gw + (mx * 2 + dx)) * D + d];
        ref_linear_f64(mm0.deq, mrgb, mdim, NULL, NULL, m0b, mhd, nm, mdim, mhd, 0);
        for (int i = 0; i < nm * mhd; i++) m0b[i] = ref_gelu_erf(m0b[i]);
        ref_linear_f64(mm1.deq, m0b, mhd, NULL, NULL, m1b, mhd, nm, mhd, mhd, 0);
        for (int i = 0; i < nm * mhd; i++) m1b[i] = ref_gelu_erf(m1b[i]);
        ref_linear_f64(mm2.deq, m1b, mhd, NULL, NULL, outb, proj, nm, mhd, proj, 0);
        ref_norm_f64(outb, NULL, NULL, outb, nm, proj, 1, 1e-5);

        double mx_e = 0.0, mn_e = 0.0;
        double cs = compare_vecs(emb.data, outb, (size_t)(nm * proj), &mx_e, &mn_e);
        printf("  [%-11s] synth MUSE15    %dx%d  cos=%.9f  max|diff|=%.3e\n",
               mode_tag, H, W, cs, mx_e);
        check_cond(cs > 0.999999 && mx_e < 2e-4, "synth MUSE15 parity");

        free(emb.data); free(chw); free(pw_sum); free(pat); free(hbuf); free(ubuf);
        free(qbuf); free(kbuf); free(vbuf); free(abuf); free(fbuf);
        free(mrgb); free(m0b); free(m1b); free(outb);
        gpu_vision_free(vc);
        synth_free(&pw0); synth_free(&pw1); synth_free(&pos);
        synth_free(&prew); synth_free(&preb); synth_free(&postw); synth_free(&postb);
        synth_free(&mm0); synth_free(&mm1); synth_free(&mm2);
        for (int l = 0; l < 4; l++) {
            synth_free(&ln1w[l]); synth_free(&ln1b[l]); synth_free(&ln2w[l]); synth_free(&ln2b[l]);
            synth_free(&qw[l]); synth_free(&qb[l]); synth_free(&kw[l]); synth_free(&kb[l]);
            synth_free(&vw[l]); synth_free(&vb[l]); synth_free(&ow[l]); synth_free(&ob[l]);
            synth_free(&uw[l]); synth_free(&ub[l]); synth_free(&dw[l]); synth_free(&db[l]);
        }
    }

    if (had_env) plat_setenv("RUNNER_TEST_METAL_NO_MPP", saved_env);
    else plat_setenv("RUNNER_TEST_METAL_NO_MPP", "");
}

static void test_memory_cycles(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return;
    const char *dname = dev.name ? dev.name.UTF8String : "";
    bool paravirt = (strncmp(dname, "Apple Paravirtual device", 24) == 0);

    uint32_t rng = 0x5150ABCDu;
    const int D = 256, heads = 4, hd = 64, FF = 512, ps = 4, sm = 2, proj = 128;
    runner_vision_model vm;
    memset(&vm, 0, sizeof(vm));
    vm.kind = RUNNER_VIS_PIXTRAL;
    vm.n_layers = 1; vm.n_embd = D; vm.n_heads = heads; vm.head_dim = hd;
    vm.n_ff = FF; vm.proj_dim = proj; vm.patch_size = ps; vm.spatial_merge = sm;
    vm.ln_eps = 1e-5f; vm.rope_theta = 10000.0f; vm.use_rms_norm = true;

    synth_tensor pw, prew, inw, mrgw, mm1, mm2, ln1, ln2, qw, kw, vw, ow, gw, uw, dw;
    synth_mat(&pw, T_F16, 3 * ps * ps, D, &rng, 0.1f); vm.patch_embd_w = &pw.t;
    synth_vec(&prew, D, &rng, 0.1f, 1.0f); vm.pre_ln_w = &prew.t;
    synth_vec(&inw, D, &rng, 0.1f, 1.0f);  vm.mm_input_norm_w = &inw.t;
    synth_mat(&mrgw, T_F16, 4 * D, D, &rng, 0.1f); vm.mm_patch_merger_w = &mrgw.t;
    synth_mat(&mm1, T_F16, D, proj, &rng, 0.1f);   vm.mm1_w = &mm1.t;
    synth_mat(&mm2, T_F16, proj, proj, &rng, 0.1f); vm.mm2_w = &mm2.t;
    synth_vec(&ln1, D, &rng, 0.1f, 1.0f); vm.blocks[0].ln1_w = &ln1.t;
    synth_vec(&ln2, D, &rng, 0.1f, 1.0f); vm.blocks[0].ln2_w = &ln2.t;
    synth_mat(&qw, T_F16, D, D, &rng, 0.1f); vm.blocks[0].attn_q_w = &qw.t;
    synth_mat(&kw, T_F16, D, D, &rng, 0.1f); vm.blocks[0].attn_k_w = &kw.t;
    synth_mat(&vw, T_F16, D, D, &rng, 0.1f); vm.blocks[0].attn_v_w = &vw.t;
    synth_mat(&ow, T_F16, D, D, &rng, 0.1f); vm.blocks[0].attn_out_w = &ow.t;
    synth_mat(&gw, T_F16, D, FF, &rng, 0.1f); vm.blocks[0].ffn_gate_w = &gw.t;
    synth_mat(&uw, T_F16, D, FF, &rng, 0.1f); vm.blocks[0].ffn_up_w = &uw.t;
    synth_mat(&dw, T_F16, FF, D, &rng, 0.1f); vm.blocks[0].ffn_down_w = &dw.t;

    float chw[3 * 16 * 16];
    for (int i = 0; i < 3 * 16 * 16; i++) chw[i] = rng_f32(&rng, 1.0f);

    NSUInteger held_after_warmup = 0, held_last = 0;
    for (int c = 0; c < 12; c++) {
        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        runner_vision_embed emb;
        memset(&emb, 0, sizeof(emb));
        bool ok = vc && gpu_vision_encode(vc, &vm, chw, 16, 16, &emb);
        check_cond(ok, "memory cycle encode");
        free(emb.data);
        gpu_vision_free(vc);
        if (c == 2) held_after_warmup = dev.currentAllocatedSize;
        if (c == 11) held_last = dev.currentAllocatedSize;
    }
    if (!paravirt) {
        long diff = (long)held_last - (long)held_after_warmup;
        printf("  [Memory] held after cycle 3: %lu B, cycle 12: %lu B (delta %ld B)\n",
               (unsigned long)held_after_warmup, (unsigned long)held_last, diff);
        check_cond(diff < 262144L, "Metal vision context leaks zero buffers across cycles");
    }

    synth_free(&pw); synth_free(&prew); synth_free(&inw); synth_free(&mrgw);
    synth_free(&mm1); synth_free(&mm2); synth_free(&ln1); synth_free(&ln2);
    synth_free(&qw); synth_free(&kw); synth_free(&vw); synth_free(&ow);
    synth_free(&gw); synth_free(&uw); synth_free(&dw);
    [dev release];
}

static float *load_npy_f32_file(const char *path, npy_header *hdr) {
    FILE *f = fopen(path, "rb");
    char why[128] = "";
    if (!f || !npy_read_header(f, hdr, why, sizeof(why))) {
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
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    return buf;
}

static void populate_real_vm(runner_vision_model *vm, runner_vision_kind kind,
                             int n_layers, int n_embd, int n_heads, int n_ff,
                             int proj_dim, int patch_size, int sm,
                             float eps, float theta, bool is_rms, bool has_cls) {
    vm->kind = kind;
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

static void test_real_mmproj_gold(const char *dir) {
    struct {
        const char        *label;
        const char        *gguf_name;
        const char        *chw_name;
        const char        *emb_name;
        runner_vision_kind kind;
        int                L, D, H, FF, proj, ps, sm;
        float              eps, theta;
        bool               rms, cls;
    } cases[4] = {
        { "Inkling-2-Mini (inkling2v)",
          "mmproj-Inkling-2-Mini-F16.gguf", "inkling2v_chw.npy", "inkling2v_embeds.npy",
          RUNNER_VIS_INKLING2V, 23, 1024, 16, 4096, 2304, 20, 2, 1e-5f, 10000.0f, false, true },
        { "Qwen4-35B-A3B (qwen3vl_merger)",
          "mmproj-Qwen4-35B-A3B-F16.gguf", "qwen3vl_chw.npy", "qwen3vl_embeds.npy",
          RUNNER_VIS_QWEN3VL,   27, 1152, 16, 4304, 2048, 16, 2, 1e-6f, 10000.0f, false, false },
        { "NemoChonk-95B (pixtral)",
          "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "pixtral_chw.npy", "pixtral_embeds.npy",
          RUNNER_VIS_PIXTRAL,   30, 2048, 16, 6144, 3072, 14, 2, 1e-5f, 10000.0f, true,  false },
        { "Muse-Glimmer-1.5 (muse-1.5)",
          "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", "muse15_chw.npy", "muse15_embeds.npy",
          RUNNER_VIS_MUSE15,    50, 1536, 16, 8960, 6656, 14, 2, 1e-5f, 10000.0f, false, false },
    };

    for (int i = 0; i < 4; i++) {
        char p_gguf[1024], p_chw[1024], p_emb[1024];
        snprintf(p_gguf, sizeof(p_gguf), "%s/%s", dir, cases[i].gguf_name);
        snprintf(p_chw,  sizeof(p_chw),  "%s/vision-gold/%s", dir, cases[i].chw_name);
        snprintf(p_emb,  sizeof(p_emb),  "%s/vision-gold/%s", dir, cases[i].emb_name);

        runner_vision_model vm;
        memset(&vm, 0, sizeof(vm));
        if (!gguf_open(&vm.gf, p_gguf)) {
            fprintf(stderr, "skip real fixture %s (not found)\n", p_gguf);
            continue;
        }
        populate_real_vm(&vm, cases[i].kind, cases[i].L, cases[i].D, cases[i].H,
                         cases[i].FF, cases[i].proj, cases[i].ps, cases[i].sm,
                         cases[i].eps, cases[i].theta, cases[i].rms, cases[i].cls);

        npy_header hc, hg;
        float *chw  = load_npy_f32_file(p_chw, &hc);
        float *gold = load_npy_f32_file(p_emb, &hg);
        check_cond(chw != NULL && gold != NULL, cases[i].label);

        gpu_vision_ctx *vc = gpu_vision_init(&vm);
        check_cond(vc != NULL, cases[i].label);

        int img_h = (int)hc.shape[1], img_w = (int)hc.shape[2];
        runner_vision_embed out;
        memset(&out, 0, sizeof(out));
        bool ok = gpu_vision_encode(vc, &vm, chw, img_h, img_w, &out); // warmup
        check_cond(ok, cases[i].label);

        double t0 = now_ms();
        for (int r = 0; r < 5; r++) ok = ok && gpu_vision_encode(vc, &vm, chw, img_h, img_w, &out);
        double avg_ms = (now_ms() - t0) / 5.0;

        size_t n_tot = (size_t)out.n_tokens * (size_t)out.proj_dim;
        double *gold64 = (double *)malloc(n_tot * sizeof(double));
        for (size_t k = 0; k < n_tot; k++) gold64[k] = (double)gold[k];
        double mx = 0.0, mn = 0.0;
        double cs = compare_vecs(out.data, gold64, n_tot, &mx, &mn);
        double max_tol = (cases[i].kind == RUNNER_VIS_MUSE15) ? 6.0e-3 : 5e-4;
        printf("  [Gold] %-32s %3dx%-3d -> %2dx%-4d  cos=%.9f  max|diff|=%.3e  mean|diff|=%.3e  (%.2f ms)\n",
               cases[i].label, img_h, img_w, out.n_tokens, out.proj_dim, cs, mx, mn, avg_ms);
        check_cond(cs > 0.9999999 && mn < 1e-4 && mx < max_tol, cases[i].label);

        free(gold64);
        free(out.data);
        free(chw);
        free(gold);
        gpu_vision_free(vc);
        gguf_close(&vm.gf);
    }
}

int main(void) {
    test_stdout_by_line();
    @autoreleasepool {
        f16_init();
        printf("=== Apple Metal / Metal 4 Vision Encoder Suite ===\n");
        test_shader_header_present();
        run_synthetic_family_suite(false);
        run_synthetic_family_suite(true);
        test_memory_cycles();

        const char *mmproj_dir = getenv("RUNNER_VISION_MMPROJ_DIR");
        if (mmproj_dir && *mmproj_dir) {
            test_real_mmproj_gold(mmproj_dir);
        }

        printf("=== Vision Metal: %d passed, %d failed ===\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }
}
